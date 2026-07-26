#!/usr/bin/env bash
# 预下载全部模型与数据集到 HF 缓存（可反复执行，断点续传）
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh

echo "== 1/4 smolvla_base（微调起点）=="
hf download lerobot/smolvla_base

echo "== 2/4 官方 LIBERO 微调参考 ckpt =="
hf download HuggingFaceVLA/smolvla_libero

echo "== 3/4 SmolVLM2 VLM 底座（tokenizer/processor 需要）=="
hf download HuggingFaceTB/SmolVLM2-500M-Video-Instruct
hf download HuggingFaceTB/SmolVLM2-500M-Instruct

# 数据集不在此下载：LeRobotDataset 自管缓存（~/.cache/lerobot），
# 首次 LeRobotDataset('HuggingFaceVLA/libero') 会自动拉取。
echo "ALL_ASSETS_DONE"
