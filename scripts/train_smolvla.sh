#!/usr/bin/env bash
# SmolVLA × LIBERO 4×A100 DDP 训练启动器
# 用法: scripts/train_smolvla.sh <RUN_TAG> <策略来源与附加参数...>
#   Phase 3  官方同源(冻结VLM训动作专家):
#     scripts/train_smolvla.sh expert_scratchvlm --policy.type=smolvla --policy.load_vlm_weights=true \
#       --policy.vlm_model_name=HuggingFaceTB/SmolVLM2-500M-Instruct
#   Phase 3b 从 smolvla_base 迁移微调:
#     scripts/train_smolvla.sh expert_ft_base --policy.path=outputs/models/smolvla_base_libero
#   Phase 5  LoRA:
#     scripts/train_smolvla.sh lora_r32 --policy.path=outputs/models/smolvla_base_libero \
#       --peft.method_type=LORA --peft.r=32 --peft.lora_alpha=64
# 公共默认: HuggingFaceVLA/libero 全 40 任务联合训练, bs=64/卡(全局256), 20k 步, bf16
set -euo pipefail
cd "$(dirname "$0")/.."
RUN="$1"; shift
source scripts/env.sh
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
NPROC=$(echo "$CUDA_VISIBLE_DEVICES" | awk -F, '{print NF}')
# 全局 batch 是跨 Phase 可比性的不变量; 每卡 batch 由可用卡数反推(向上取整)。
GLOBAL_BATCH=${GLOBAL_BATCH:-256}
BS=$(( (GLOBAL_BATCH + NPROC - 1) / NPROC ))
NUM_WORKERS=${NUM_WORKERS:-5}
echo "[train] gpus=$CUDA_VISIBLE_DEVICES nproc=$NPROC bs/gpu=$BS global=$((BS*NPROC)) workers=$NUM_WORKERS"
OUT="outputs/train/$RUN"
mkdir -p outputs/train   # 注意: 不预建 $OUT 本身，lerobot 拒绝已存在的输出目录

accelerate launch --num_processes="$NPROC" --mixed_precision=bf16 \
  "$(which lerobot-train)" \
  --policy.push_to_hub=false \
  --policy.device=cuda \
  --policy.scheduler_decay_steps="${STEPS:-10000}" \
  --dataset.repo_id=HuggingFaceVLA/libero \
  --output_dir="$OUT" \
  --job_name="$RUN" \
  --batch_size="$BS" \
  --steps="${STEPS:-10000}" \
  --save_freq="${SAVE_FREQ:-2500}" \
  --log_freq=100 \
  --num_workers="$NUM_WORKERS" \
  --seed=1000 \
  "$@" 2>&1 | tee -a "$OUT.log"
