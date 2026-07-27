#!/usr/bin/env bash
# 对一个 policy 跑 LIBERO 全 4 suite 评测；按任务分片并行以压缩墙钟时间。
# 用法: scripts/eval_policy.sh <TAG> <POLICY_PATH> [N_EP_PER_TASK=10] [SHARDS_PER_SUITE=2] [额外参数...]
#   环境变量: GPUS=1,2,3 (默认 0,1,2,3)  SUITES="libero_spatial ..."  BS=10
# 输出: outputs/eval/<TAG>/<suite>@<shard>/eval_info.json  (由 collect_results.py 合并回 suite 级)
# 例: GPUS=1,2,3 scripts/eval_policy.sh p3_expert_nas1 outputs/train/expert_scratchvlm/checkpoints/last/pretrained_model 10 2 --policy.n_action_steps=1
set -euo pipefail
cd "$(dirname "$0")/.."

TAG="$1"; POLICY="$2"; shift 2
N_EP="${1:-10}"; [ $# -gt 0 ] && shift || true
SHARDS="${1:-2}"; [ $# -gt 0 ] && shift || true

IFS=',' read -r -a GPU_ARR <<< "${GPUS:-0,1,2,3}"
NG=${#GPU_ARR[@]}
BS="${BS:-10}"
SUITES="${SUITES:-libero_spatial libero_object libero_goal libero_10}"
OUTROOT="outputs/eval/$TAG"
mkdir -p "$OUTROOT"

# 10 个任务按 SHARDS 均分
NTASK=10
PER=$(( (NTASK + SHARDS - 1) / SHARDS ))

i=0
pids=()
for suite in $SUITES; do
  for ((s = 0; s < SHARDS; s++)); do
    lo=$((s * PER)); hi=$((lo + PER - 1))
    [ $lo -ge $NTASK ] && continue
    [ $hi -ge $NTASK ] && hi=$((NTASK - 1))
    ids="["; for ((t = lo; t <= hi; t++)); do ids+="$t"; [ $t -lt $hi ] && ids+=","; done; ids+="]"
    gpu=${GPU_ARR[$((i % NG))]}
    out="$OUTROOT/${suite}@${lo}-${hi}"
    # 幂等: 已完成的分片默认跳过(不重跑、更不删), FORCE=1 才重算。
    # 教训: 曾因编排器 pgrep 前缀匹配(nas1 命中 nas10)重复启动, 无条件 rm -rf 抹掉了一整轮已完成结果。
    if [ -f "$out/eval_info.json" ] && [ "${FORCE:-0}" != "1" ]; then
      echo "[eval] $TAG $suite tasks$ids -> 已有结果, 跳过 ($out)"
      continue
    fi
    echo "[eval] $TAG $suite tasks$ids -> GPU$gpu -> $out"
    rm -rf "$out"
    scripts/eval_suite.sh "$gpu" "$POLICY" "$suite" "$out" "$N_EP" "$BS" \
      --env.task_ids="$ids" "$@" > "$out.nohup" 2>&1 &
    pids+=($!)
    i=$((i + 1))
  done
done

fail=0
for p in "${pids[@]}"; do wait "$p" || fail=$((fail + 1)); done
echo "EVAL_DONE $TAG shards=${#pids[@]} failed=$fail"
exit $fail
