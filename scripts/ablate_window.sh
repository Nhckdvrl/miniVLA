#!/usr/bin/env bash
# 动作执行窗口 (n_action_steps) 消融：多窗口并行评测，4 卡轮转
# 用法: scripts/ablate_window.sh <POLICY_PATH> <SUITE> <OUT_ROOT> [窗口列表, 默认 "1 5 10 25 50"]
set -euo pipefail
cd "$(dirname "$0")/.."
POLICY="$1"; SUITE="$2"; OUTROOT="$3"; WINDOWS="${4:-1 5 10 25 50}"

i=0
for w in $WINDOWS; do
  gpu=$((i % 4))
  echo "[ablate] window=$w -> GPU$gpu"
  scripts/eval_suite.sh "$gpu" "$POLICY" "$SUITE" "$OUTROOT/nas$w" 10 10 \
    --policy.n_action_steps="$w" > "$OUTROOT/nas$w.nohup" 2>&1 &
  i=$((i + 1))
  if [ $((i % 4)) -eq 0 ]; then wait; fi
done
wait
echo "ABLATION_DONE $OUTROOT"
