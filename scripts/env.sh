# 公共环境变量 — source 此文件后再跑任何训练/评测
# 用法: source scripts/env.sh [GPU_ID]
source /home/xiang/miniconda3/etc/profile.d/conda.sh
conda activate smolvla

export MUJOCO_GL=egl                    # 无头渲染（NVIDIA EGL）
export PYOPENGL_PLATFORM=egl
export TOKENIZERS_PARALLELISM=false     # 避免 fork 后 tokenizer 警告
export OMP_NUM_THREADS=1                # dataloader worker 线程风暴防治（16worker×16线程灾难）
export MKL_NUM_THREADS=1
export HF_HOME="$HOME/.cache/huggingface"
export HF_LEROBOT_HOME="$HOME/.cache/lerobot"

# 仅当第一个参数是纯数字/逗号列表时才当作 GPU ID（bash 的 source 会继承调用者位置参数，必须防御）
case "${1:-}" in
  *[!0-9,]*|"") ;;
  *) export CUDA_VISIBLE_DEVICES="$1"; export MUJOCO_EGL_DEVICE_ID="${1%%,*}" ;;
esac
