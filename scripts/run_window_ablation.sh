#!/usr/bin/env bash
# Phase 4: 动作执行窗口 (n_action_steps) 消融 —— 对同一 policy 按窗口逐轮全量评测。
# 每轮 = 4 suite × 10 任务 × N_EP 集(分片并行)。窗口越大策略前向越少, 越靠后的轮越快。
# 用法: scripts/run_window_ablation.sh <TAG_PREFIX> <POLICY_PATH> [窗口列表] [N_EP=10]
#   环境变量: GPUS=1,2,3
set -euo pipefail
cd "$(dirname "$0")/.."
PREFIX="$1"; POLICY="$2"; WINDOWS="${3:-5 10 25 50}"; N_EP="${4:-10}"

for w in $WINDOWS; do
  echo "=== [窗口消融] n_action_steps=$w ==="
  scripts/eval_policy.sh "${PREFIX}_nas${w}" "$POLICY" "$N_EP" 2 --policy.n_action_steps="$w"
done
echo "ABLATION_ALL_DONE $PREFIX"
