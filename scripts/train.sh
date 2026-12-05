#!/usr/bin/env bash
# scripts/train.sh -- train the audio->motion adapter on every visible GPU (DDP via torchrun),
# resuming from $RUN_DIR/checkpoints/latest.pt when it exists.
#
#   bash scripts/train.sh [--steps 30000] [--batch 32] [--resume never] ...   (qwen_avatar/train.py)
#   NGPU=1 bash scripts/train.sh          force a single GPU
set -u
. "$(dirname "${BASH_SOURCE[0]}")/env.sh"
[ -s "$W/motion_student_38M.pt" ] || { echo "no $W/motion_student_38M.pt: run scripts/prepare_student.sh"; exit 1; }
N="${NGPU:-$(gpu_count)}"
mkdir -p "$RUN_DIR"
ARGS=(--data "$DATA_DIR" --out "$RUN_DIR" --init "$W/motion_student_38M.pt")
if [ "$N" -gt 1 ]; then
  echo "training on $N GPUs (DDP) -> $RUN_DIR"
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
  exec "$PY" -m torch.distributed.run --standalone --nproc_per_node="$N" -m qwen_avatar.train "${ARGS[@]}" "$@"
else
  [ "$N" -eq 1 ] && echo "training on 1 GPU -> $RUN_DIR" || echo "no GPU visible: training on the CPU (slow; testing only)"
  exec "$PY" -u -m qwen_avatar.train "${ARGS[@]}" "$@"
fi
