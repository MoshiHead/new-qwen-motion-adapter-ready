#!/usr/bin/env bash
# scripts/serve.sh -- the real-time avatar service the Qwen voice assistant connects to:
#   Qwen3-TTS clause audio -> Mimi features -> adapter -> IMTalker renderer -> A/V packets.
# The Qwen server then runs with AVATAR_ORIGIN=ws://127.0.0.1:${AVATAR_PORT:-8999}.
#
#   bash scripts/serve.sh [--motion_gain 1.2] [--device cuda:0]
set -u
. "$(dirname "${BASH_SOURCE[0]}")/env.sh"
[ -s "$ADAPTER" ] || { echo "no adapter at $ADAPTER (train first, or set ADAPTER=)"; exit 1; }
exec "$PY" -u -m qwen_avatar.service --student "$ADAPTER" --renderer "$W/renderer_narrow.pt" \
  --mimi "$W/mimi.safetensors" --host "${AVATAR_HOST:-127.0.0.1}" --port "${AVATAR_PORT:-8999}" "$@"
