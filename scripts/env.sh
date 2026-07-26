# 公共环境变量 — source 此文件后再跑任何训练/评测
# 用法: source scripts/env.sh [GPU_ID]
source /home/xiang/miniconda3/etc/profile.d/conda.sh
conda activate smolvla

export MUJOCO_GL=egl                    # 无头渲染（NVIDIA EGL）
export PYOPENGL_PLATFORM=egl
export TOKENIZERS_PARALLELISM=false     # 避免 fork 后 tokenizer 警告
export HF_HOME="$HOME/.cache/huggingface"
export HF_LEROBOT_HOME="$HOME/.cache/lerobot"

if [ -n "$1" ]; then
  export CUDA_VISIBLE_DEVICES="$1"
  export MUJOCO_EGL_DEVICE_ID="$1"      # EGL 渲染绑到同一张卡
fi
