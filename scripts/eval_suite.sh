#!/usr/bin/env bash
# 在单张 GPU 上评测一个 policy 在一个 LIBERO suite 的成功率
# 用法: scripts/eval_suite.sh <GPU_ID> <POLICY_PATH> <SUITE> <OUT_DIR> [N_EPISODES] [BATCH] [EXTRA_ARGS...]
set -euo pipefail
cd "$(dirname "$0")/.."

GPU_ID="$1"; POLICY="$2"; SUITE="$3"; OUT="$4"
N_EP="${5:-10}"; BS="${6:-10}"
shift 6 2>/dev/null || shift $#

source scripts/env.sh "$GPU_ID"

mkdir -p "$OUT"
lerobot-eval \
  --policy.path="$POLICY" \
  --policy.device=cuda \
  --env.type=libero \
  --env.task="$SUITE" \
  --eval.n_episodes="$N_EP" \
  --eval.batch_size="$BS" \
  --env.max_parallel_tasks=1 \
  --output_dir="$OUT" \
  "$@" 2>&1 | tee "$OUT/eval.log"
