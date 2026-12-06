# Qwen voice assistant side of the avatar integration

These files belong to the Qwen ("Aiden") voice assistant repository, in `code/duplex/`.
They are the exact versions that talk to this project's avatar service
(`scripts/serve.sh`, `src/niloys/qwen_avatar/service.py`):

| file | role |
|---|---|
| `avatar_sink.py` | one websocket to the avatar service; sends each TTS clause (`QSPK`), relays the A/V packets (`ADAV`) to the browser unchanged, forwards barge-in (`cancel`) and viewer state; reconnects in the background and never blocks the voice demo |
| `live_session.py` | per-connection controller: sends clauses to the avatar when it is up (falls back to browser audio otherwise), cancels the avatar on barge-in; a new browser connection replaces the current session (the old page gets close code 4000) instead of being refused with 503 |
| `server.py` | `--avatar-origin` / `AVATAR_ORIGIN` option, starts and closes the sink; `AIDEN_PAGE` selects the browser page |
| `page.html` | the console page (default): transcript, metrics, debug panel, plus the browser A/V player: plays the packets on an audio clock, shows each frame when its audio is audible, acknowledges `playing`/`played` per clause exactly like browser-audio mode |
| `avatar_page.html` | the avatar-only page (`AIDEN_PAGE=avatar_page.html`, used by `notebooks/04_stream_fast.ipynb`): a large avatar and three buttons, Start / Stop / Reconnect; same player and acknowledgements, no transcript or debug output |
| `test_avatar_sink.py` | protocol and controller tests against a fake service (no GPU) |

If your Qwen repository already contains these versions, there is nothing to do. For a fresh
clone of the Qwen repository:

```bash
bash integration/apply_to_qwen_repo.sh /path/to/qwen_repo      # backs up every replaced file
cd /path/to/qwen_repo/code/duplex && ../../.venv-voice/bin/python -m unittest test_avatar_sink
```

Then start the avatar service (this project, `bash scripts/serve.sh`, port 8999) and the Qwen
server with `AVATAR_ORIGIN=ws://127.0.0.1:8999 bash scripts/run_server.sh` (in `aiden_runpod.ipynb`:
set `AVATAR_ORIGIN = "ws://127.0.0.1:8999"` in the configuration cell). The Qwen server prints
`AVATAR_CONNECTED ws://127.0.0.1:8999 lookahead=160ms ...` once connected.

Both run on the same GPU: the avatar service needs ~1-1.5 GB of VRAM and a few ms per 80 ms step.
