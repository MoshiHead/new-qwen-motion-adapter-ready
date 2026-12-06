"""Runtime avatar engine: 80 ms of TTS audio -> motion -> frames. PersonaPlex is not loaded.

    audio step t (1920 samples)
      -> streaming Mimi encoder latent + sub-frame energies      (features.MimiFeatureStream)
      -> stack of the last context+1 feature vectors             (features.ContextStack)
      -> CausalMotionStudent via the try19 sampler                (CUDA graph, gain, crossfade)
      -> motion [2,32] of step t-L
      -> DistilledRenderer (fp16, learned blink phase)           -> 2 frames 512x512

The student, its CUDA-graphed sampler and the renderer loader are the shipped try19 code,
imported unchanged; only the input features differ.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
NILOYS = HERE.parent
os.environ.setdefault("DESIGN_A_DIR", str(NILOYS))
for _p in (str(NILOYS), str(NILOYS / "live")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import imtalker_try19_student_live as t19                       # noqa: E402
from qwen_avatar.features import (ContextStack, MimiFeatureStream,  # noqa: E402
                                  load_mimi_encoder)
from qwen_avatar.timeline import STEP                          # noqa: E402


class AudioMotionEngine:
    def __init__(self, student_ckpt: str, renderer_path: str, mimi_path: str, device: str = "cuda",
                 motion_gain: float | None = None, blend_frames: int = 6, warmup: bool = True):
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            # "cuda" -> "cuda:N": torch.cuda.set_device() (used by the service's producer
            # thread) refuses a device without an index.
            self.device = torch.device("cuda", torch.cuda.current_device())
        if self.device.type != "cuda":
            # The CUDA-graph student path and the fp16 renderer are CUDA-only.
            t19.STUDENT_GRAPH = False
            t19.RENDER_FP16 = False
        pack = torch.load(student_ckpt, map_location="cpu", weights_only=False)
        af = pack.get("audio_features")
        if not af:
            raise SystemExit(f"{student_ckpt} is not an audio student (no 'audio_features'); "
                             "the Helium student cannot be driven by audio")
        self.k = int(af["context"])
        self.L = int(af["lookahead"])
        model, cfg = t19.load_student(student_ckpt, self.device)
        if cfg.helium_dim != int(af["feat_dim"]) * (self.k + 1):
            raise SystemExit(f"feature size mismatch: student {cfg.helium_dim} vs "
                             f"{af['feat_dim']}x{self.k + 1}")
        self.model, self.cfg = model, cfg
        self.gain = float(motion_gain) if motion_gain is not None else float(pack.get("suggested_gain", 1.0))
        self.blend_frames = int(blend_frames)
        # jump_thresh=inf: no automatic crossfades; force_blend() is used on barge-in.
        self.sampler = t19.make_student_sampler(model, cfg, blend_frames=self.blend_frames,
                                                jump_thresh=float("inf"), mouth_close=0.0,
                                                ref_x=None, motion_gain=self.gain)
        self.holder = SimpleNamespace(device=self.device, stream_state=None, abs_frame=0)
        want = af.get("mimi_sha256")
        if want:
            from qwen_avatar.extract_features import file_sha256
            have = file_sha256(mimi_path)
            if have != want:
                print(f"[qwen_avatar] WARNING: {mimi_path} (sha256 {have[:12]}) is not the Mimi the "
                      f"adapter was trained with ({want[:12]}); lip sync will be degraded", flush=True)
        self.fx = MimiFeatureStream(load_mimi_encoder(mimi_path, self.device), self.device)
        self.ctx = ContextStack(self.k, torch.tensor(af["pad"], dtype=torch.float32, device=self.device))
        self.D = t19.load_distilled_renderer(renderer_path, self.device)
        self.r_dtype = next(self.D.parameters()).dtype
        self.blink_len = int(getattr(self.D.cfg, "blink_len", 0) or 0)
        self.render_cursor = 0
        self.timing = {"feat_student_ms": 0.0, "render_ms": 0.0}
        print(f"[qwen_avatar] engine ready: context={self.k} lookahead={self.L} "
              f"({self.L * 80} ms) gain={self.gain:.2f} blend={self.blend_frames}f "
              f"blink_len={self.blink_len} device={self.device}", flush=True)
        if warmup:
            self.warmup()

    def reset(self) -> None:
        self.fx.reset()
        self.ctx.reset()
        self.holder.stream_state = None
        self.holder.abs_frame = 0

    @torch.no_grad()
    def step(self, pcm: np.ndarray) -> torch.Tensor:
        """float32 [1920] (audio step t) -> motion [2,32] of step t-L (device tensor)."""
        t0 = time.perf_counter()
        x = torch.from_numpy(np.ascontiguousarray(pcm, dtype=np.float32)).to(self.device)
        z = self.ctx.push(self.fx.step(x))
        motion, _info = self.sampler(self.holder, z, 2)
        self.timing["feat_student_ms"] = (time.perf_counter() - t0) * 1000.0
        return motion

    def force_blend(self) -> None:
        """Crossfade the next frames from the last shown pose (barge-in, discontinuity)."""
        ss = self.holder.stream_state
        if not isinstance(ss, dict) or ss.get(t19.LAST_KEY) is None or self.blend_frames <= 0:
            return
        ss = dict(ss)
        ss[t19.BLEND_FROM] = ss[t19.LAST_KEY].clone()
        ss[t19.BLEND_LEFT] = self.blend_frames
        self.holder.stream_state = ss

    @torch.no_grad()
    def render(self, motion: torch.Tensor) -> np.ndarray:
        """[n,32] motion -> uint8 RGB [n,H,W,3] (the try19 _render_motion, no server object)."""
        t0 = time.perf_counter()
        mo = motion.reshape(-1, 32).to(self.device, dtype=self.r_dtype)
        n = int(mo.shape[0])
        if self.blink_len > 0:
            ph = (torch.arange(n, device=self.device) + self.render_cursor) % self.blink_len
            img = self.D(mo, ph)
        else:
            img = self.D(mo)
        self.render_cursor += n
        out = img.float().clamp(0, 1).mul(255).to(torch.uint8).permute(0, 2, 3, 1).contiguous().cpu().numpy()
        self.timing["render_ms"] = (time.perf_counter() - t0) * 1000.0
        return out

    def warmup(self, steps: int = 40) -> None:
        """Capture the CUDA graphs (student, Mimi encoder transformer) and tune the renderer."""
        t0 = time.perf_counter()
        z = np.zeros(STEP, np.float32)
        for _ in range(steps):
            self.render(self.step(z))
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.reset()
        self.render_cursor = 0
        print(f"[qwen_avatar] warmup {steps} steps in {(time.perf_counter() - t0) * 1000:.0f} ms; "
              f"last step feat+student={self.timing['feat_student_ms']:.2f} ms "
              f"render(2 frames)={self.timing['render_ms']:.2f} ms", flush=True)

    @torch.no_grad()
    def run_clip(self, pcm: np.ndarray) -> np.ndarray:
        """Offline helper: whole clip -> motion [n_steps, 2, 32] aligned to its audio steps.

        Feeds the clip plus L steps of silence (the lookahead flush) through the exact
        streaming path, discarding the first L outputs.
        """
        n = pcm.size // STEP
        x = np.concatenate([pcm[: n * STEP].astype(np.float32), np.zeros(self.L * STEP, np.float32)])
        out = []
        for i in range(n + self.L):
            m = self.step(x[i * STEP:(i + 1) * STEP])
            if i >= self.L:
                out.append(m.float().cpu().numpy().reshape(2, 32))
        return np.stack(out) if out else np.zeros((0, 2, 32), np.float32)
