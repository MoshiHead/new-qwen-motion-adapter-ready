"""Audio -> motion adapter: drive the IMTalker avatar directly from Qwen3-TTS audio.

PersonaPlex is used OFFLINE only, as the teacher that generates (audio, motion) pairs.
At runtime the avatar is: Mimi encoder features -> CausalMotionStudent -> DistilledRenderer.

    dataset.py          dataset layout, stable train/val split, summaries (torch-free)
    monitor.py          GPU discovery, GPU utilisation logger, log helpers (torch-free)
    gen_dataset.py      offline teacher worker: production PersonaPlex + motion student -> dataset
    launch_gen.py       multi-GPU supervisor of the teacher workers (progress, ETA, restarts)
    augment.py          timing-preserving audio augmentation for training
    features.py         streaming Mimi-latent + sub-frame energy features (offline == runtime)
    extract_features.py dataset audio -> feature variants (one shard)
    launch_features.py  feature extraction on every GPU
    train.py            adapter training: single GPU or DDP, resumable, logged
    synthetic.py        synthetic dataset for smoke tests without the teacher
    engine.py           runtime: features + adapter + renderer (shared by service and preview)
    preview.py          teacher|adapter MP4s of held-out sessions, plus a label-free A/V lag measure
    service.py          the real-time avatar service the Qwen voice assistant connects to
    check_service.py    end-to-end protocol check of a running service (Qwen's exact messages)
    timeline.py         torch-free real-time plumbing (segment FIFO, packet format, pacer)
    test_timeline.py    unit tests of the plumbing
"""
