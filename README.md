# new-qwen-motion-adapter-ready

An audio → motion **adapter** that drives the IMTalker real-time talking-head avatar directly from
**Qwen3-TTS** audio, so the Qwen ("Aiden") voice assistant gets the same lip-synced avatar as the
PersonaPlex + IMTalker system, **without running PersonaPlex at runtime**.

```
runtime (one GPU, ~1-1.5 GB, a few ms per 80 ms step)
  Qwen3-TTS clause audio ──► Mimi encoder latent + 8 sub-frame energies (12.5 Hz, streaming)
                         ──► adapter (CausalMotionStudent, 36.8 M params, 160 ms lookahead)
                         ──► distilled IMTalker renderer ──► JPEG frame + its 40 ms of audio ──► browser

training data (offline only)
  user questions ──► production PersonaPlex 7B + motion student (the teacher)
                 ──► (assistant audio, displayed motion, hidden state) every 80 ms
```

## Quick start on RunPod

1. Push this folder to `https://github.com/MoshiHead/new-qwen-motion-adapter-ready`.
2. Pod: any CUDA GPU with compute capability ≥ 8.0 and ≥ 24 GB (RTX 4090/5090, A100, H100, L40S …),
   one or several GPUs, a `/workspace` network volume with ≥ 100 GB free. Set the pod environment
   variable `HF_TOKEN` (an account that accepted the
   [`nvidia/personaplex-7b-v1`](https://huggingface.co/nvidia/personaplex-7b-v1) licence).
3. Upload and run **`notebooks/01_generate_dataset.ipynb`** top to bottom → `data/teacher/`.
4. Run **`notebooks/02_train_adapter.ipynb`** (same volume) → `runs/adapter/final.pt`, verified
   against the real-time service.
5. **Stream:** run **`notebooks/03_stream_avatar_assistant.ipynb`** on a pod with one ≥ 24 GB GPU
   (or two GPUs), ≥ 80 GB volume and HTTP port 8998 exposed. It installs the Qwen ("Aiden") voice
   assistant and this project, downloads the trained adapter from Hugging Face
   (`Darknsu/qwen-motion-adapter-v1` → `final.pt`, checksum-verified), starts the avatar service,
   checks it with Aiden's own voice, starts Aiden connected to it and prints the URL: you talk, the
   avatar answers with lip-synced video. Manual wiring: `integration/qwen_duplex/README.md`.
6. **Stream fast (everyday use):** **`notebooks/04_stream_fast.ipynb`** does only what streaming needs:
   it installs and downloads what is missing (skipped on later runs on the same volume), starts the
   avatar service and Aiden at the same time, and prints the link to a page that shows **only the
   avatar** with **Start / Stop / Reconnect**. No tests or previews (use notebook 03 for diagnosis).

Notebooks 1 and 2 clone this repository, install everything, use **all GPUs** automatically, log to
`logs/` and resume after any interruption by simply running them again.

## What uses the GPUs, and how

| stage | multi-GPU strategy | resume |
|---|---|---|
| question prompts (Qwen3-TTS) | one TTS process per GPU, questions sharded | existing files kept |
| teacher generation | one PersonaPlex worker per GPU (2 on ≥ 70 GB cards), supervised, global speech-hours target | sessions written atomically; completed ones count; crashed workers restart |
| features | one extraction shard per GPU | only missing sessions |
| adapter training | DistributedDataParallel (torchrun), lr × √N, schedule in samples; a GPU-communication check first picks default NCCL, `NCCL_P2P_DISABLE=1`, gloo or 1 GPU (cloud pods often hang in NCCL P2P) | `checkpoints/latest.pt` every 1000 base steps, also across a different GPU count |
| avatar service | one GPU | – |

## Layout

```
notebooks/01_generate_dataset.ipynb   dataset generation (RunPod)
notebooks/02_train_adapter.ipynb      adapter training + verification (RunPod)
notebooks/03_stream_avatar_assistant.ipynb  Aiden voice assistant + avatar, live, with all checks (RunPod)
notebooks/04_stream_fast.ipynb        Aiden + avatar, start only (avatar-only page, Start/Stop/Reconnect)
scripts/
  setup_env.sh          Python 3.10 env in ./env (torch 2.8 / CUDA 12.8 + pinned production packages)
  prepare_teacher.sh    PersonaPlex + avatar weights, GPU probe, TensorRT decoder (needs HF_TOKEN)
  prepare_student.sh    Mimi + motion student + renderer (public; enough for training and serving)
  make_prompts.sh       user-question WAVs with Qwen3-TTS in ./env-tts (all GPUs)
  generate.sh           teacher dataset on all GPUs           (qwen_avatar.launch_gen)
  features.sh           features on all GPUs                  (qwen_avatar.launch_features)
  train.sh              adapter training on all GPUs          (torchrun + qwen_avatar.train)
  preview.sh            teacher | adapter MP4s of held-out sessions
  serve.sh              the real-time avatar service for the Qwen assistant (port 8999)
  selftest.sh           unit tests + offline-features == runtime-features check
  gpumon.sh             GPU utilisation/memory logger
  run_teacher.sh        the production PersonaPlex + IMTalker configuration (teacher / live server)
  env.sh                shared environment (DATA_DIR, RUN_DIR, LOG_DIR, ADAPTER, PYTHONPATH)
src/niloys/qwen_avatar/ the adapter: data generation, features, training, runtime engine, service
src/niloys/student/     CausalMotionStudent + DistilledRenderer (shipped architectures, unchanged)
src/niloys/live/        production try19 PersonaPlex + IMTalker server code (the teacher)
src/niloys/*.py         production fast paths (int4 trunk, parallel depformer, Mimi graph, TensorRT)
src/imtalker/           IMTalker live-pipeline code the teacher imports
src/moshi_pkg/          the PersonaPlex moshi package (also provides Mimi)
tools/                  GPU probe, TensorRT builder, prompt synthesis, test question, live-server test
tools/dev/              notebook generators (edit these, not the .ipynb): make_notebooks.py (01, 02),
                        make_stream_notebook.py (03, built from the Qwen repo's aiden_runpod.ipynb),
                        make_fast_stream_notebook.py (04, built from 03)
integration/qwen_duplex the Qwen assistant files that talk to the avatar service (+ apply script)
```

Generated (git-ignored): `env/`, `env-tts/`, `.miniforge/`, `weights/`, `assets/`, `hf/`, `models/`,
`data/teacher/`, `data/prompts/`, `runs/`, `logs/`.

## Command line (without the notebooks)

```bash
bash scripts/setup_env.sh
HF_TOKEN=hf_... bash scripts/prepare_teacher.sh
bash scripts/selftest.sh
bash scripts/make_prompts.sh
TARGET_HOURS=8 bash scripts/generate.sh          # all GPUs; re-run to resume
bash scripts/features.sh
bash scripts/prepare_student.sh                  # (already satisfied after prepare_teacher.sh)
bash scripts/train.sh                            # all GPUs; re-run to resume
bash scripts/preview.sh --sessions 3
bash scripts/serve.sh                            # then: python -m qwen_avatar.check_service --wav tools/test_question.wav
```

Locations can be changed with `DATA_DIR`, `PROMPTS_DIR`, `RUN_DIR`, `LOG_DIR`, `ADAPTER`.

## The dataset

`data/teacher/` holds one set of files per teacher session (`s<worker>_<index>`): `.audio.npy`
(int16, 24 kHz), `.motion.npy` (f32 [steps, 2, 32], what the live server shows), `.helium.npy` (f16
hidden state, for distillation), `.speech.npy`, `.user_rms.npy`, `.feats.npy` (f16 [variants, steps,
520]) and `.json` (written last = complete). `features.json` records the variants and the Mimi
checksum; `DATASET_READY.json` is written by Notebook 1 after validation. The held-out split is a
hash of the session name (5 %), stable as data grows.

## Adapter checkpoint format

`final.pt` is a regular motion-student pack (`cfg`, `model`, `eval`, `step`) plus `audio_features`
(feature kind, context, lookahead, padding vector, variants, Mimi sha256) and `suggested_gain`; it
loads with the unchanged try19 `load_student` and runs on the CUDA-graphed `make_student_sampler`.

## Real-time protocol (service ⇄ Qwen server)

* Qwen → service: `b"QSPK" | u32 epoch | u32 seq | u32 rate | PCM16` per TTS clause;
  JSON `{"type":"cancel","epoch":E}` on barge-in; `{"type":"viewer","on":bool}`.
* service → Qwen → browser: `b"ADAV" | u32 epoch | AV01 header (44 bytes) | JPEG | 960 PCM16 samples`
  every 40 ms; flags 1 first / 2 last packet of a clause / 4 speech; epoch 0 = idle motion.
* `python -m qwen_avatar.check_service` verifies a running service end to end.

## Tests run while building this project

On CPU (no GPU available while building): plumbing unit tests; offline features == streaming
features (rel. diff 3e-6); feature extraction; training with warm start, checkpoints, resume, and
2-process DDP resuming a 1-process run; learnability (held-out free-running correlation 0.96, lag 0
on a synthetic task); runtime engine + renderer + previews; the avatar service against the
protocol check (sample-exact audio, cancel) and against the Qwen server's real `AvatarSink`;
the multi-worker generation supervisor (restart, global target, resume) with stand-in workers.
The PersonaPlex teacher itself needs the GPU pod (Notebook 1 runs it).
