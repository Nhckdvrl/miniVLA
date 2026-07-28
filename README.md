# miniVLA — SmolVLA × LIBERO 完整复现与 World Model 扩展

从零复现 [lerobot](https://github.com/huggingface/lerobot) 的 **SmolVLA**（450M 视觉-语言-动作模型）
在 **LIBERO** 仿真基准上的完整链路：环境重置 → GPU 推理 → 40 任务闭环评测，
并完成**动作执行窗口消融**、**动作专家微调**、**LoRA 参数高效微调**，
最后自研并迭代三代 **World Model 辅助模块**。

全部结论基于 **400 集完整评测**（4 suite × 10 任务 × 10 集），共跑了 26 个模型配置、10,400 集。

- 📊 **[完整报告 `docs/REPORT.md`](docs/REPORT.md)** —— 结论性总结，含 VLA 背景导读，建议从这里读起
- 📝 **[复现日志 `REPRODUCTION_LOG.md`](REPRODUCTION_LOG.md)** —— 时间序全记录，含 14 个踩坑的完整定位过程

---

## 主要结果

| 模型 | 执行窗口 | spatial | object | goal | libero_10 | **平均** |
|---|---|---|---|---|---|---|
| 官方检查点 `HuggingFaceVLA/smolvla_libero` | n=1 | 68.0 | 78.0 | 67.0 | 38.0 | 62.75 |
| **本复现**（10k 步） | n=1 | 66.0 | 74.0 | 78.0 | 32.0 | **62.50** |
| 本复现（10k 步，最优窗口） | n=10 | 71.0 | 88.0 | 86.0 | 54.0 | **74.75** |
| **本复现**（25k 步 = 论文样本预算） | **n=10** | 71.0 | 89.0 | 87.0 | 57.0 | **76.00** |
| World Model v3（10k 步） | n=1 | 74.0 | 84.0 | 81.0 | 33.0 | **68.00** |

判读噪声门槛：单 suite <5pp、4-suite 平均 <2.5pp 视为噪声（由重复评测实测得出）。

## 四个核心发现

**1. 执行窗口是被低估的免费收益（+12.25pp）**

同一份权重，什么都不重训，只改推理时"执行几步再重新规划"：

| `n_action_steps` | 1 | 5 | **10** | 25 | 50 |
|---|---|---|---|---|---|
| 平均成功率 | 62.50 | 71.75 | **74.75** | 70.25 | 51.25 |

倒 U 曲线，两端劣化机制不同：n=1 每步重采一条新轨迹只用首步，块间首尾不连贯；
n=50 整块开环执行 5 秒，无法感知抓取失败。**官方检查点写死的 `n_action_steps=1` 不是最优设置**
——横向比较论文数字时，这是个不改权重却能改变 12 个百分点的隐藏变量。

**2. 达不到论文的 87.3%，且这是社区共性问题**

官方检查点在本项目评测下同样只有 62.75%。7 个 GitHub issue 报告同一现象且全部无官方回复
（[#1316](https://github.com/huggingface/lerobot/issues/1316) /
[#2294](https://github.com/huggingface/lerobot/issues/2294) /
[#3264](https://github.com/huggingface/lerobot/issues/3264) /
[#3287](https://github.com/huggingface/lerobot/issues/3287) 等）。
查到两条硬差异：官方 ckpt 的 `num_vlm_layers=0` 导致 VLM 32 层全保留、专家宽度 0.5×，
与论文描述的"取前 16 层、0.75×"不符；训练数据 256×256 而评测环境默认 360×360，
策略内部统一 resize 到 512 因此**静默错配、不报任何警告**。

**3. 世界模型：两次失败，两个可量化的根因**

自研 WM 辅助头迭代三代，全部基于先诊断后修复：

| 版本 | 问题 | 实测证据 | 修法 |
|---|---|---|---|
| v1 | 目标退化 + **梯度断路** | 平凡基线 cos=**0.9815**（输出常量即满分）；辅助损失对动作专家的梯度净贡献 **0.000000** | — |
| v2 | 修上述两点 | 净贡献升至 2.52% | 4×4 区域残差目标 + 对齐移入动作专家第 12 层 |
| v3 | 长程任务受损 | libero_10 @ n=10 从 54 掉到 45 | 多尺度视界 t+10/25/50，恢复至 52 |

沉淀出两个**通用准入判据**（各只要几分钟，可拦下数小时无效训练）：目标的**平凡基线**、
梯度的**净贡献占比**。推论：**"加了辅助损失后主损失曲线纹丝不动"不是训练稳定，是危险信号。**

**4. LoRA 默认配方失败，学习率是主因（17.00% → 55.75%）**

lerobot 对 SmolVLA 的默认 LoRA 配方只得 17.00%。仅把学习率从 1e-4 提到 1e-3 → **55.75%（+38.75pp）**。
低秩适配器的有效更新量是 `ΔW=(α/r)·B·A` 且 `B` 零初始化，需要比全量微调高一个数量级的学习率，
而训练脚本对两者用同一套默认值。

---

## 工程亮点

**数据管线 9.5× 加速**（`patches/lerobot-dataset-column-view.patch`）

`LeRobotDataset` 取 50 步 action chunk 时走 `hf_dataset[indices][key]`，
`datasets` 的行切片会物化这些行的**所有列**——对 `dtype=image` 数据集意味着
**每个样本额外解码 100 张 PNG 再全部丢弃**。改用缓存的 `select_columns` 零拷贝列视图后：

| | 修复前 | 修复后 |
|---|---|---|
| `__getitem__` | 2575 ms | **270 ms** |
| 训练步时 | 4.3 s/step | **0.74 s/step** |
| 单轮 ETA | 9.7 h | **2 h** |

输出与原实现 `torch.equal` 逐位一致；修复前后 step-100 loss 为 2.142 / 2.139。

**训练配置选型基于实测而非经验**

固定总样本量，实测 4×A100 上各 batch 的吞吐后选定 batch 256：

| global batch | 64 | **256** | 384 | 512 | 1024 |
|---|---|---|---|---|---|
| samples/s | 240 | **442** | 427 | 488 | 321 |
| 显存 | 4.0 GB | 11.4 GB | 16.4 GB | 21.3 GB | 41.1 GB |

结论：**"占满显存"是伪目标**——1024 档吃 41GB 却吞吐最低，GPU 早在 256~512 已算力饱和。
最终选 256 而非最快的 512，因为后者优化步数腰斩且必须改 lr，而 batch 256 + lr 1e-4
是已验证复现出官方数字的组合。

---

## 环境与复现

```bash
conda create -y -n smolvla python=3.12          # lerobot 要求 >= 3.12
conda install -y -c conda-forge "ffmpeg=7.*"
pip install "torch==2.8.*" "torchvision==0.23.*" --index-url https://download.pytorch.org/whl/cu128
git clone https://github.com/huggingface/lerobot third_party/lerobot   # commit 0d383d09
git -C third_party/lerobot apply ../../patches/lerobot-dataset-column-view.patch
pip install -e "third_party/lerobot[smolvla,libero,dataset,peft]"
pip install -e src/lerobot_policy_smolvla_wm                            # WM 插件
```

版本组合：python 3.12.13 / torch 2.8.0+cu128 / lerobot 0.6.1 / transformers 5.5.4 /
peft 0.19.1 / accelerate 1.14.0 / mujoco 3.8.1 / robosuite 1.4.0 / hf-libero 0.1.4。
硬件：4×A100 80GB / 16 核 / 503G 内存。

### 常用命令

```bash
# 训练（全局 batch 为跨 Phase 不变量，每卡 batch 按可用卡数反推）
GLOBAL_BATCH=256 STEPS=25000 CUDA_VISIBLE_DEVICES=0,1,2,3 scripts/train_smolvla.sh <tag> \
  --policy.type=smolvla --policy.load_vlm_weights=true \
  --policy.vlm_model_name=HuggingFaceTB/SmolVLM2-500M-Instruct

# World Model v3
GLOBAL_BATCH=256 STEPS=25000 scripts/train_smolvla.sh <tag> \
  --policy.type=smolvla_wm --policy.load_vlm_weights=true \
  --policy.vlm_model_name=HuggingFaceTB/SmolVLM2-500M-Instruct \
  --policy.wm_target=residual_region --policy.wm_feat_source=expert_layer \
  --policy.wm_readout=query --policy.wm_future_offsets='[10,25,50]' \
  --policy.wm_align_layer=12 --policy.wm_weight=0.2 --policy.wm_subsample=0.25

# 评测（400 集，任务分片并行，幂等）
GPUS=0,1,2,3 scripts/eval_policy.sh <tag> <ckpt路径> 10 2 --policy.n_action_steps=10

# 窗口消融 + 结果汇总
GPUS=0,1,2,3 scripts/run_window_ablation.sh <tag> <ckpt路径> "5 10 25 50" 10
python scripts/collect_results.py
```

## 目录结构

```
├── docs/REPORT.md                  完整报告（结论性）
├── REPRODUCTION_LOG.md             复现日志（时间序，含 14 个坑）
├── scripts/                        可复用脚本（训练/评测/消融/汇总）
├── src/lerobot_policy_smolvla_wm/  World Model 插件包（三代实现可配置切换）
├── patches/                        对上游 lerobot 的补丁
├── results/                        汇总结果 + 10,400 集逐集明细
└── outputs/                        训练与评测原始输出（不进 git）
```

## 评测协议

MuJoCo 仿真，成功判定读取仿真器内部的**精确 3D 位姿**并求值 BDDL 目标谓词
（如 `On(bowl, plate)`），非图像判断；全部谓词为真即判成功并提前终止。
每集绑定官方固定初始状态（第 i 集用状态 i），开头 10 步等待物体落稳。
`outputs/eval/` 下保留每集的 agentview 录像，`eval_info.json` 的 `successes`
与 `video_paths` 数组逐位对应，可追溯到任意单集画面。
