"""End-to-end check of a running avatar service, speaking the Qwen server's exact protocol.

    python -m qwen_avatar.check_service [--url ws://127.0.0.1:8999] [--wav tools/test_question.wav]

What the Qwen voice assistant does (code/duplex/avatar_sink.py), step by step:
  1. connect to /ws/agent, expect {"type":"hello"}, send {"type":"viewer","on":true}
  2. send one TTS clause:  b"QSPK" | u32 epoch | u32 seq | u32 rate | PCM16
  3. receive ADAV packets (JPEG frame + 40 ms of PCM each) until the clause's LAST flag
  4. barge-in: send a long clause, then {"type":"cancel","epoch":E}; its packets must stop
Checks: the returned audio is sample-exact, one frame per 40 ms, frames decode, epochs and
flags are right, the service keeps real time, and cancel takes effect. Exit code 0 = PASS.
"""
from __future__ import annotations

import argparse
import asyncio
import io
import json
import sys
import time

import numpy as np

from qwen_avatar import timeline as TL


def decode_ok(jpeg: bytes) -> tuple[bool, tuple]:
    try:
        from PIL import Image
        im = Image.open(io.BytesIO(jpeg))
        im.load()
        return True, im.size
    except ImportError:
        return jpeg[:2] == b"\xff\xd8" and jpeg[-2:] == b"\xff\xd9", ()
    except Exception:
        return False, ()


async def run(a) -> int:
    import aiohttp
    from qwen_avatar.features import load_audio
    pcm = load_audio(a.wav, TL.SR)[: int(a.seconds * TL.SR)]
    clause = (np.clip(pcm, -1, 1) * 32767).astype(np.int16)
    fails, notes = [], []
    async with aiohttp.ClientSession() as http:
        async with http.ws_connect(a.url.rstrip("/") + "/ws/agent", max_msg_size=0) as ws:
            hello = None
            t_end = time.time() + 30
            while hello is None and time.time() < t_end:
                msg = await ws.receive(timeout=30)
                if msg.type == aiohttp.WSMsgType.TEXT:
                    d = json.loads(msg.data)
                    if d.get("type") == "hello":
                        hello = d
            if not hello:
                print("FAIL: no hello from the service")
                return 1
            print(f"hello: lookahead {hello.get('lookahead_ms')} ms, gain {hello.get('gain')}, "
                  f"lead {hello.get('lead_steps')} steps")
            await ws.send_str(json.dumps({"type": "viewer", "on": True}))
            await asyncio.sleep(0.5)

            # ---- 1. one clause, sample-exact round trip
            epoch = 1
            t_send = time.time()
            await ws.send_bytes(TL.pack_speech(epoch, 1, clause))
            got, first_at, last_at, flags_seen, bad_jpeg, size = [], None, None, 0, 0, None
            idle_before = 0
            deadline = time.time() + a.seconds * a.realtime_tol + 15
            while time.time() < deadline:
                msg = await ws.receive(timeout=deadline - time.time())
                if msg.type != aiohttp.WSMsgType.BINARY:
                    continue
                p = TL.parse_packet(msg.data)
                if p is None:
                    fails.append("malformed packet")
                    continue
                if p["epoch"] != epoch:
                    if not got:
                        idle_before += 1
                    continue
                if first_at is None:
                    first_at = time.time()
                    if not p["flags"] & TL.FLAG_FIRST:
                        fails.append("first packet of the clause lacks FLAG_FIRST")
                ok, size = decode_ok(p["jpeg"])
                bad_jpeg += not ok
                got.append(p)
                flags_seen |= p["flags"]
                if p["flags"] & TL.FLAG_LAST:
                    last_at = time.time()
                    break
            if not got:
                print("FAIL: no packet of the clause came back")
                return 1
            audio = np.frombuffer(b"".join(p["pcm"] for p in got), dtype=np.int16)
            want = np.concatenate([clause, np.zeros((-clause.size) % TL.HALF, np.int16)])
            dur = want.size / TL.SR
            if last_at is None:
                fails.append("clause never ended (no FLAG_LAST)")
            if audio.size != want.size or not np.array_equal(audio, want):
                fails.append(f"audio not sample-exact ({audio.size} vs {want.size} samples)")
            if len(got) != want.size // TL.HALF:
                fails.append(f"{len(got)} frames for {want.size // TL.HALF} x 40 ms of audio")
            if bad_jpeg:
                fails.append(f"{bad_jpeg} frames do not decode")
            if any(p["sr"] != TL.SR for p in got):
                fails.append("wrong sample rate in packets")
            if not flags_seen & TL.FLAG_SPEECH:
                fails.append("no packet flagged as speech")
            latency = first_at - t_send
            span = (last_at or time.time()) - first_at
            rt = span / max(dur - TL.HALF / TL.SR, 1e-6)
            print(f"clause: {dur:.2f} s audio -> {len(got)} frames {size or ''}, first packet after "
                  f"{latency * 1000:.0f} ms, delivered over {span:.2f} s ({rt:.2f}x real time), "
                  f"{idle_before} idle packets before it")
            if rt > a.realtime_tol or rt < 0.5:
                fails.append(f"delivery pace {rt:.2f}x real time (want ~1.0)")
            gen = [p["gen_ms"] for p in got]
            notes.append(f"service step time median {np.median(gen):.1f} ms, p95 {np.percentile(gen, 95):.1f} ms")

            # ---- 2. barge-in: cancel a long clause after ~1 s
            epoch = 2
            long = np.tile(clause, 3)
            await ws.send_bytes(TL.pack_speech(epoch, 1, long))
            t0 = time.time()
            n_before = n_after = 0
            t_cancel = None
            while time.time() - t0 < 6.0:
                try:
                    msg = await ws.receive(timeout=0.5)
                except asyncio.TimeoutError:
                    continue
                if msg.type != aiohttp.WSMsgType.BINARY:
                    continue
                p = TL.parse_packet(msg.data)
                if p is None:
                    continue
                if t_cancel is None and p["epoch"] == epoch:
                    n_before += 1
                    if n_before >= 25:
                        await ws.send_str(json.dumps({"type": "cancel", "epoch": epoch}))
                        t_cancel = time.time()
                elif t_cancel is not None and p["epoch"] == epoch:
                    n_after += 1
            # packets already queued/in flight when cancel arrives may still come (a few at most)
            limit = int(a.cancel_slack_s / 0.04)
            print(f"barge-in: {n_before} packets before cancel, {n_after} after (allowed <= {limit})")
            if t_cancel is None:
                fails.append("long clause produced too few packets to test cancel")
            elif n_after > limit:
                fails.append(f"{n_after} packets of a cancelled reply still arrived")
            await ws.send_str(json.dumps({"type": "viewer", "on": False}))
    for n in notes:
        print(n)
    if fails:
        print("FAIL: " + "; ".join(fails))
        return 1
    print("PASS: the avatar service speaks the Qwen protocol correctly")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://127.0.0.1:8999")
    ap.add_argument("--wav", required=True)
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--realtime_tol", type=float, default=1.3,
                    help="max delivery time / audio time (raise it for CPU-only tests)")
    ap.add_argument("--cancel_slack_s", type=float, default=0.6)
    a = ap.parse_args()
    sys.exit(asyncio.run(run(a)))


if __name__ == "__main__":
    main()
