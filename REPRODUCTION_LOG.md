# SmolVLA × LIBERO 复现全记录

> 目标：复现 lerobot SmolVLA 在 LIBERO 的完整链路（环境重置 → GPU 推理 → 多任务闭环评测），
> 并完成：动作执行窗口消融、动作专家微调、LoRA 参数高效微调；复现完成后增添 World Model 模块。
> 硬性要求：微调必须有效、不得出现灾难性遗忘；4×A100 随便用。

---

## 0. 机器环境勘察（2026-07-27）

| 项目 | 值 |
|---|---|
| GPU | 4× NVIDIA A100 80GB PCIe |
| 驱动 / CUDA | 550.54.14 / CUDA 12.4 |
| CPU / 内存 | 16 核 / 503 GiB（大页缓存可吃下整个数据集） |
| 磁盘 | `/home` = NFS 131T（可用 36T）；`/nvme` 98% 满且无写权限；`/local2` 无写权限 |
| 渲染 | NVIDIA EGL ICD 存在（`/usr/share/glvnd/egl_vendor.d/10_nvidia.json`）→ 无头渲染用 `MUJOCO_GL=egl` |
| 网络 | 直连 huggingface.co (~90ms)、github.com、pypi 全通，无需镜像 |
| conda | `/home/xiang/miniconda3` |

**存储决策**：本地盘均不可写 → conda env 与 HF 缓存留在 NFS home；503G 内存的页缓存足以
消化数据集反复读取（首轮预热后 IO 不再是瓶颈）。训练输出写 `outputs/`。

## 1. 代码与版本

- lerobot 源码：`third_party/lerobot`，commit `0d383d09` (2026-07-24)，shallow clone。
- **坑 #1**：lerobot 现在 `requires-python >= 3.12`（README 老教程写 3.10）。首次建的 py3.10 env 作废，
  重建 `smolvla` env 为 **python 3.12**。
- PyTorch 约束 `torch>=2.7,<2.12`，官方推荐 cu128 wheel；驱动 550 ≥ 525.60.13 满足 CUDA 12.x
  minor-version-compatibility → 选 **torch 2.8.* + cu128**（显式 index-url，避免 pip 默认解析到需要
  580+ 驱动的 cu13x wheel）。
- ffmpeg：系统没有 → conda-forge 装 `ffmpeg=7.*`（torchcodec<0.8 需 ffmpeg 4–7）。
- 安装命令（conda env `smolvla`）：
  ```bash
  conda create -y -n smolvla python=3.12
  conda install -y -c conda-forge "ffmpeg=7.*"
  pip install "torch==2.8.*" "torchvision==0.23.*" --index-url https://download.pytorch.org/whl/cu128
  pip install -e "third_party/lerobot[smolvla,libero,dataset,peft]"
  ```

## 2. lerobot 关键机制勘察结论

### 2.1 LIBERO 环境（`src/lerobot/envs/libero.py`, `configs.py::LiberoEnv`)
- 走 PyPI 包 `hf-libero`（HF 维护的 LIBERO 打包，绕开老仓库依赖地狱），`OffScreenRenderEnv` 离屏渲染。
- `--env.task` 选 suite：`libero_spatial / libero_object / libero_goal / libero_10 / libero_90`，
  支持逗号分隔多 suite；`--env.task_ids` 选任务子集；`init_states=True` 会加载官方固定初始状态集（保证可复现）。
- 观测：`observation.images.image`（agentview 360×360）、`observation.images.image2`（腕部相机）、
  `observation.state` 8 维（eef pos + axis-angle + gripper qpos）；动作 7 维 `Box(-1,1)`（6D eef delta + gripper），
  控制频率 20Hz，`control_mode=relative` 默认。
- 评测协议：每任务 10 episodes × 4 suites（40 任务）= 400 episodes，与公开结果对齐。

### 2.2 SmolVLA（`policies/smolvla/`）
- VLM 底座 `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`（取前 16 层）+ ~100M flow-matching 动作专家
  （宽度 0.75×，隔层 cross/self-attn），`chunk_size=50`，`n_action_steps=50` 默认，推理 10 步去噪。
- 微调默认即"动作专家微调"：`freeze_vision_encoder=True, train_expert_only=True, train_state_proj=True`
  → VLM 完全冻结，天然避免 VLM 灾难性遗忘。
- 优化器预设：AdamW lr=1e-4, betas=(0.9,0.95), wd=1e-10, grad_clip=10；cosine decay w/ warmup
  (warmup 1k, decay 30k → 2.5e-6)。
- **评测期可用 `--policy.n_action_steps=N` 直接覆盖执行窗口** → 窗口消融无需重训。

### 2.3 训练与多卡
- `lerobot-train` 原生基于 HF Accelerate：`accelerate launch --num_processes=4` 即 4 卡 DDP；
  代码注明 lr scheduler 不随 num_processes 缩放（`step_scheduler_with_optimizer=False`）。

### 2.4 PEFT / LoRA（`policies/pretrained.py::wrap_with_peft` + `configs/default.py::PeftConfig`)
- `lerobot-train --peft.method_type=LORA --peft.r=...` 直通 HF peft。
- SmolVLA 默认 LoRA target：`lm_expert 的 q/v_proj` + `state_proj/action_in_proj/action_out_proj/
  action_time_mlp_in/out`（正则），`modules_to_save=[]`，默认 r=16。
- 底座权重全冻结 → LoRA 天然无灾难性遗忘。

### 2.5 资产
- 数据集：`HuggingFaceVLA/libero`（官方 LeRobot 格式转换版）。
- 基座模型：`lerobot/smolvla_base`。
- **官方 LIBERO 微调参考检查点：`HuggingFaceVLA/smolvla_libero`** —— 先用它验证评测链路数字是否合理，
  再作为我们自己微调的对照锚点。
- 参考结果（docs/source/libero.mdx）：pi0.5 微调后 4 suite 平均 97.5%（评测协议同上）。

## 3. 计划（Phase 0-7）

0. 环境搭建（本页 §1） ✅/进行中
1. 下载模型与数据集
2. 闭环评测链路打通（先官方 ckpt 验证数字，再跑 smolvla_base zero-shot 作为底线）
3. 动作专家微调：`--policy.path=lerobot/smolvla_base` + 多 suite 联合训练（防任务间遗忘），4 卡 DDP
4. 窗口消融：微调 ckpt 上 `--policy.n_action_steps ∈ {1,5,10,25,50}`，4 卡并行评测
5. LoRA：`--peft.method_type=LORA`，与 Phase 3 对比参数量/成功率
6. WM 模块：动作条件的未来观测潜变量预测辅助头，联合训练对比
7. 汇总报告

## 4. 项目目录规范（应用户要求：整洁、一次性脚本用完即删）

```
SmolVLA/
├── REPRODUCTION_LOG.md        # 时间序全记录（本文件）
├── docs/                      # 分主题文档与最终报告
├── scripts/                   # 仅保留可复用脚本
├── src/                       # 自研代码（Phase 6 WM 模块等）
├── third_party/lerobot/       # 上游源码（不进 git，commit 记录在案）
├── outputs/                   # 不进 git
│   ├── eval/<policy_tag>/<suite>/   # 评测原始输出
│   └── train/<run_tag>/             # 训练输出与检查点
└── results/                   # 汇总结果表（json/md）与图
```
一次性命令/脚本放 scratchpad，用完即删；HF 缓存统一 `~/.cache/huggingface`。

---

## 5. RUNBOOK（实际使用的命令，脚本均已沉淀）

```bash
# --- 训练（3 卡 DDP，全局 batch 256 为跨 Phase 不变量，10k 步）---
# Phase 3  官方同源: VLM 载入预训练权重后冻结, 动作专家从零训
CUDA_VISIBLE_DEVICES=1,2,3 scripts/train_smolvla.sh expert_scratchvlm \
  --policy.type=smolvla --policy.load_vlm_weights=true \
  --policy.vlm_model_name=HuggingFaceTB/SmolVLM2-500M-Instruct
# Phase 3b 从 smolvla_base 迁移（补丁快照见 scripts/make_libero_base.py）
CUDA_VISIBLE_DEVICES=1,2,3 scripts/train_smolvla.sh expert_ft_base \
  --policy.path=outputs/models/smolvla_base_libero
# Phase 5  LoRA (r=32, alpha=64)
CUDA_VISIBLE_DEVICES=1,2,3 scripts/train_smolvla.sh lora_r32 \
  --policy.path=outputs/models/smolvla_base_libero \
  --peft.method_type=LORA --peft.r=32 --peft.lora_alpha=64
# Phase 6  WM 辅助头（与 Phase 3 同配方 + 世界模型损失）
CUDA_VISIBLE_DEVICES=1,2,3 scripts/train_smolvla.sh wm_aux \
  --policy.type=smolvla_wm --policy.load_vlm_weights=true \
  --policy.vlm_model_name=HuggingFaceTB/SmolVLM2-500M-Instruct

# --- 评测（4 suite × 10 任务 × 10 集 = 400 集，按任务分片并行）---
CKPT=outputs/train/<run>/checkpoints/last/pretrained_model
GPUS=1,2,3 scripts/eval_policy.sh <tag>_nas1  "$CKPT" 10 2 --policy.n_action_steps=1
GPUS=1,2,3 scripts/eval_policy.sh <tag>_nas10 "$CKPT" 10 2 --policy.n_action_steps=10

# --- Phase 4 窗口消融（同一 ckpt，逐档全量评测）---
GPUS=1,2,3 scripts/run_window_ablation.sh p3_expert "$CKPT" "5 10 25 50" 10

# --- 汇总 ---
python scripts/collect_results.py   # -> results/evals_summary.{json,md}
```

---

# 过程日志（时间序）

## [2026-07-27 05:45] 环境勘察完成
详见 §0。4×A100 空闲，Xorg 占 4MiB 忽略不计。

## [2026-07-27 05:5x] 环境安装
- 坑 #1（python 版本）触发一次返工，详见 §1。
- torch 2.8 cu128 首装进了 py3.10 env，作废重装（wheel 有 pip 缓存，第二次很快）。

## [2026-07-27 06:0x] 深入代码勘察（安装并行进行）
- **评测协议细节**（`envs/libero.py`）：每 suite 最大步长 spatial=220/object=280/goal=300/libero_10=520/
  libero_90=400；每集开头 `num_steps_wait=10` 步等物体落稳（官方协议一致）；`init_states=True` 时
  第 i 个 episode 绑定官方固定初始状态 i（`init_state_id=episode_index, stride=n_envs`）→ 100% 可复现。
- **数据集元数据**：`HuggingFaceVLA/libero` v3.0，1693 集/273465 帧/40 任务（=4 个 10 任务 suite），
  fps=10，`observation.images.image|image2` 256×256、`observation.state` 8 维、`action` 7 维。
- **官方参考 ckpt** `HuggingFaceVLA/smolvla_libero`：input 256×256 双相机 + 8 维 state，`n_action_steps=1`
  （每步重规划！）、chunk_size=50、VLM=SmolVLM2-500M-Instruct。窗口消融将直接检验这个 n_action_steps=1 的选择。
- **训练脚本**：`lerobot-train` 内建 Accelerate；`--peft.*` → `wrap_with_peft`（先冻全部→再挂 adapter）；
  `--policy.push_to_hub=false` 免推 Hub。
- **eval 并行结构**：每 (suite,task) 一个 vec env（batch_size 个 worker 进程），`--env.max_parallel_tasks` 控制
  同时活跃任务数；AsyncVectorEnv 懒创建避免一次性分配所有 EGL 资源。
- SmolVLA `select_action`：动作队列空时推理一个 50 步 chunk，取前 `n_action_steps` 入队执行 → 窗口
  消融即改这一个参数。

## [2026-07-27 06:5x] Phase 0/1 完成：环境+资产全就绪，闭环冒烟通过
- 最终版本组合：python 3.12.13 / torch 2.8.0+cu128 / lerobot 0.6.1(editable) / transformers 5.5.4 /
  peft 0.19.1 / accelerate 1.14.0 / mujoco 3.8.1 / robosuite 1.4.0 / hf-libero 0.1.4 / datasets 4.8.5。
- **坑 #3**：`libero` 包首次导入交互式询问路径（无人值守 EOFError）→ `printf "N\n" | python -c "import ..."`
  一次性初始化，資產全在 wheel 内（`~/.libero/config.yaml` 指向 site-packages）。
- **坑 #4**：我们的 env.sh 里 `LEROBOT_HOME` 已弃用，lerobot 启动直接 raise → 改 `HF_LEROBOT_HOME`。
- **坑 #5**：pip 解析出 torchcodec 0.11.1（与 torch 2.8 ABI 不配，libtorchcodec 加载失败）→ 手动钉
  `torchcodec==0.5.*`。实际上 `HuggingFaceVLA/libero` 数据集 dtype=image（帧存 parquet，无 videos/），
  训练根本不走 torchcodec；此修复仅为后备。
- hf-libero 首次运行自动下载仿真资产到 `~/.cache/libero/assets`。
- 冒烟（官方 ckpt，spatial task0，2 eps，bs2）：reset→GPU 推理→闭环→成功判定→视频渲染全通，
  成功 1/2（小样本），耗时 288s（n_action_steps=1 每步重规划，~1.1s/env步）。
- 资产下载协变：base env 的 hf CLI(httpx) 下 SmolVLM2 触发 brotli 解码 bug → 改用 pvlm env 老版
  huggingface_hub 完成（**坑 #6**）。

## [2026-07-27 07:0x] Phase 2 启动：官方 ckpt 全量参考评测
- 4 张卡各评一个 suite：`HuggingFaceVLA/smolvla_libero`，10 tasks × 10 eps，batch_size=10，
  `--env.max_parallel_tasks=1`，输出 `outputs/eval/ref_smolvla_libero/<suite>/`。
- 可复用脚本沉淀：`scripts/eval_suite.sh`（单卡单 suite）、`scripts/train_smolvla.sh`（4 卡 DDP 训练
  启动器）、`scripts/ablate_window.sh`（窗口消融）、`scripts/collect_results.py`（结果汇总）。

## [2026-07-27 07:3x-07:5x] 训练路线设计定型（CPU 干跑验证全通过）

**关键发现（坑 #7，靠 CPU 干跑提前抓住）**：`--policy.path=lerobot/smolvla_base` 直接微调 LIBERO 会
特征名不匹配（base 是 SO100 的 camera1/2/3 + state6 + action6）。就算用 `--rename_map` 绕过相机名，
**action 仍是 6 维 → 7 维 LIBERO 动作被静默截断（夹爪失效）**，且 `losses[:, :, :6]` 令夹爪永不参与训练。

三条路线（全部 CPU 1 步干跑验证通过）：
1. **Phase 3 主线「官方同源」**：`--policy.type=smolvla --policy.load_vlm_weights=true
   --policy.vlm_model_name=HuggingFaceTB/SmolVLM2-500M-Instruct`（官方 libero ckpt 用 Instruct 而非
   base 的 Video-Instruct，为对齐参考数字随官方）。特征从数据集绑定（image/image2/state8/action7），
   VLM 载入预训练权重后冻结，动作专家从头训 → 与 `HuggingFaceVLA/smolvla_libero` 出身完全一致。
   干跑 loss 2.753。
2. **Phase 3b「base 迁移」**：`scripts/make_libero_base.py` 生成 config 补丁快照
   `outputs/models/smolvla_base_libero`（特征改 LIBERO 形状；权重不动——state/action 投影按 max_dim=32
   padding 与维数解耦；归一化在 processor 层由数据集统计覆盖）→ `--policy.path=` 指向它。
   检验 SO100 预训练专家是否助益 LIBERO。
3. **Phase 5 LoRA**：同一补丁快照 + `--peft.method_type=LORA --peft.r=32 --peft.lora_alpha=64`。
   干跑 loss 2.204 < scratch 的 2.753（预训练专家有迁移信号）。**ckpt 仅存 adapter（5.8M vs 全量 ~2.2G）**，
   `config.json use_peft=true`；eval 加载时经 adapter_config 找 base → **补丁快照目录必须保持原路径**。

训练时归一化统计的机制确认：`lerobot-train` 构建 processor 时 `stats=dataset.meta.stats` 整体覆盖
（VISUAL 本就 IDENTITY），特征名/维数从 policy config 读 → 这就是补丁 config 即可完成跨形状迁移的原因。

## [2026-07-27 08:1x] Phase 2 结果 + Phase 3 启动（含 4 个新坑）

**参考基线（官方 HuggingFaceVLA/smolvla_libero，n_action_steps=1，官方协议 400 集）**：
| spatial | object | goal | libero_10 | 平均 |
|---|---|---|---|---|
| 68.0 | 78.0 | 67.0 | 38.0 | **62.75** |

Phase 3 启动途中的坑：
- **坑 #8（重要）**：bash `source env.sh`（不带参数）会让被 source 脚本**继承调用者的位置参数**，
  env.sh 把 `--policy.type=smolvla` 当 GPU ID 写进 CUDA_VISIBLE_DEVICES → torch 解析 '-' 崩溃。
  修复：env.sh 用 case 正则校验第一参数必须是纯数字/逗号。
- 坑 #9：Write 重写过的脚本丢可执行位 → nohup Permission denied。chmod +x 补。
- 坑 #10：lerobot-train 拒绝已存在的输出目录（启动器不能预建 $OUT，日志改写到 $OUT.log）。
- 坑 #11：cwd 漂移导致 nohup 重定向落错目录（后台命令的 cd 不影响后续 shell）→ 一律绝对路径。

训练配置（expert_scratchvlm）：4×A100 DDP bf16，bs=64/卡（全局 256），20k 步，
lr 1e-4 cosine→2.5e-6（warmup 1k, decay 20k），VLM=SmolVLM2-500M-Instruct 载入后冻结，
只训动作专家+投影层。启动后观察：**数据加载 CPU 瓶颈**（16 worker 打满 16 核，GPU 空转等数据），
步时随页缓存预热 13.8s→2.8s 持续下降，待稳定后决定是否调参。

## [2026-07-27 08:3x] Phase 6 WM 模块编码完成（趁训练窗口）
- 独立插件包 `src/lerobot_policy_smolvla_wm/`（pip -e 安装），走 lerobot 官方第三方插件发现机制
  （**坑 #12**：发行名必须以 `lerobot_policy_` 开头且用下划线——发现逻辑按发行名 startswith 匹配并直接
  import 同名模块，连字符命名不会被发现）。
- 设计：`SmolVLAWMConfig(observation_delta_indices=[0, wm_future_offset])` 让数据集额外取 t+2s 帧；
  policy 侧 `_split_temporal` 拆当前/未来帧（防泄漏），未来帧经冻结 SigLIP 编码为目标潜变量；
  WM 头 = [VLM 前缀池化(原实现丢弃的输出) ; 真值动作块摘要] → MLP → 预测未来图像潜变量(余弦损失)
  + 未来本体状态(MSE)；`loss = flow + 0.1*(cos + 0.2*mse)`；episode 越界用 `*_is_pad` 掩码。
  推理路径零改动零开销。

## [2026-07-27 10:5x] 坑 #13（本项目最大性能坑）：dataloader 每样本多解码 100 张 PNG

**症状**：Phase 3 训练稳定在 **4.3 s/step**（data_s≈3.5 s），GPU 大部分时间空转等数据；16 核 CPU 被 24 个
`pt_data_worker` 打满（load 38，`wa=0.0` → 纯 CPU 开销而非 NFS IO），`smp/s` 仅 33。折算 **0.4 核·秒/样本**，
而每样本名义上只需解 2 张 256×256 PNG——差了两个数量级，说明管线在做无用功。

**定位**（分段计时，`LeRobotDataset.__getitem__`，机器满载下的绝对值偏大但相对量有效）：
| 环节 | 耗时 |
|---|---|
| 整体 `__getitem__` | 2575 ms |
| 取单行（含 2 张图解码，**这是唯一必要开销**） | 143 ms |
| 取 action chunk：`hf_dataset[50个索引]["action"]` | **3393 ms** |
| 同上但先 `select_columns(["action"])` | **33 ms** |

**根因**：`DatasetReader._query_hf_dataset` 取 delta 窗口时走 `hf_dataset[indices][key]` —— `datasets` 的行切片
会物化这 50 行的**所有列**，对 `dtype=image` 的数据集就是**额外解码 50×2=100 张 PNG 再全部丢弃**。
（上游对视频型数据集无此问题：视频键在此函数里被 `continue` 跳过；`HuggingFaceVLA/libero` 恰是帧存
parquet 的 image 型，正好踩中。第一分支 `hf_dataset[key][indices]` 更糟——会物化整列 273K 行——但它抛
TypeError 后落到第二分支。）

**修复**：`third_party/lerobot/.../dataset_reader.py` 增加 `_column_view(key)`——惰性建立并缓存
`select_columns([key])` 的 arrow 零拷贝视图，`_query_hf_dataset` 与 `_get_query_timestamps` 改用它。
输出与原实现 `torch.equal` 逐位一致。**`__getitem__` 2575 ms → 270 ms（9.5×）**，剩余开销就是本该有的
两张图解码。补丁标记 `PATCH(SmolVLA-repro)` 便于日后与上游对齐。

**同期外部变化**：GPU 0 被另一用户占用（56 GB）→ 训练改用 GPU 1/2/3。为保持跨 Phase 可比，
`train_smolvla.sh` 把**全局 batch 256 设为不变量**，每卡 batch 由可用卡数反推（3 卡 → 85/卡，全局 255），
`num_workers` 降到 5/卡（数据开销降一个量级后不再需要 6）。
重启前进度 1884/10000 步（未到首个 checkpoint，无落盘损失），旧日志留档为
`outputs/train/expert_scratchvlm.slowpipeline.log`（loss 参考：step100 2.142 / 200 1.688 / 300 1.397 / 400 1.080）。

## [2026-07-27 13:2x] Phase 3 完成：**复现与官方检查点打平**

训练：10000 步 / **2 小时 09 分**（3×A100，全局 batch 255，bf16，VLM 冻结只训动作专家），
final loss 0.273，全程 1.34 step/s、`data_s` 0.015 s（GPU 满载）。

评测（4 suite × 10 任务 × 10 集 = 400 集，`n_action_steps=1` 对齐参考协议，8 分片并行 ~25 min）：

| policy | spatial | object | goal | libero_10 | 平均 |
|---|---|---|---|---|---|
| **p3_expert（本复现）** | 66.0 | 74.0 | **78.0** | 32.0 | **62.50** |
| ref（官方 `HuggingFaceVLA/smolvla_libero`） | 68.0 | 78.0 | 67.0 | 38.0 | **62.75** |

400 集下成功率标准误约 2.4pp，两者差 0.25pp → **统计上不可区分，复现成立**。分项上本模型在 goal
明显更好（+11）、在长程 libero_10 更差（−6），推测与训练步数（10k，约 9.4 epoch）下长程任务欠拟合有关。

中途验证：5000 步中检 libero_spatial 15/20 = 75%，早于终点即已达参考水平。

## [2026-07-27 15:2x] Phase 4 完成：动作执行窗口消融（本项目最大的单点收益）

同一 Phase 3 检查点，只改推理时 `n_action_steps`（每次推理后开环执行多少步再重规划），
每档 4 suite × 100 集：

| n_action_steps | spatial | object | goal | libero_10 | 平均 | 评测机时 |
|---|---|---|---|---|---|---|
| 1（官方 ckpt 默认） | 66.0 | 74.0 | 78.0 | 32.0 | 62.50 | 12160 s |
| 5 | 70.0 | 88.0 | 80.0 | 49.0 | 71.75 | 7716 s |
| **10（最优）** | 71.0 | 88.0 | 86.0 | 54.0 | **74.75** | 7458 s |
| 25 | 72.0 | 80.0 | 79.0 | 50.0 | 70.25 | 7135 s |
| 50（整块 chunk 开环） | 43.0 | 66.0 | 67.0 | 29.0 | 51.25 | 6872 s |

**结论**：曲线呈倒 U，峰值 n=10，相对官方默认的 n=1 **+12.25pp 且推理成本降到 1/10**。
两端劣化成因不同——n=1 每步重规划，相邻动作块首尾不连贯（长程 libero_10 仅 32%，受害最重）；
n=50 整块开环，无法纠正执行偏差累积（全 suite 崩到 51.25%）。chunk_size=50 的模型其实
只有前 ~1/5 的动作是可靠的。

方法学提示：官方检查点 config 里的 `n_action_steps=1` 不是最优推理设置，横向比较论文数字时
需注意这一项（我们的复现在 n=1 口径下与官方打平，在各自最优窗口下则是 74.75%）。

## [2026-07-27 16:2x] Phase 3b 完成：base 迁移**不如**专家从零训（负面结论）

`smolvla_base`（SO100 真机数据预训）的动作专家迁到 LIBERO，同配方 10k 步：

| policy | spatial | object | goal | libero_10 | 平均 |
|---|---|---|---|---|---|
| p3_expert @n=1（专家从零训） | 66.0 | 74.0 | 78.0 | 32.0 | **62.50** |
| p3b_ftbase @n=1（base 迁移） | 63.0 | 60.0 | 49.0 | 26.0 | **49.50** |
| p3_expert @n=10 | 71.0 | 88.0 | 86.0 | 54.0 | **74.75** |
| p3b_ftbase @n=10 | 70.0 | 88.0 | 79.0 | 52.0 | **72.25** |

**训练损失与闭环成功率背离**：3b 的 final loss 更低（0.269 vs 0.273，全程也一直略低），
成功率却在两个窗口口径下都更差，n=1 口径下差 13pp。说明 flow-matching 训练损失不是
闭环性能的可靠代理，选模型不能只看 loss。

可能成因：(a) base 的专家在 SO100 单臂真机 delta 动作分布上预训，与 LIBERO 仿真 7 维动作
（含夹爪二值）分布差异大，预训练先验成了偏置；(b) base 自带 VLM 是 SmolVLM2-500M-**Video**-Instruct，
与官方 LIBERO ckpt 用的 Instruct 不同。两者叠加使迁移无正收益。

对"防灾难性遗忘"的要求而言两条路线都合格（VLM 全程冻结，40 任务联合训练），
但**从零训动作专家是更好的选择**。

## [2026-07-27 16:2x-17:2x] Phase 3b 结果 + 坑 #14（编排器前缀匹配误删已完成结果）

**Phase 3b（从 `smolvla_base` 迁移微调）**：训练 2h50m，final loss **0.268**（Phase 3 为 0.273，更低）。

| policy | spatial | object | goal | libero_10 | 平均 |
|---|---|---|---|---|---|
| Phase 3（VLM 冻结 + 专家从零）`n=1` | 66.0 | 74.0 | 78.0 | 32.0 | **62.50** |
| Phase 3b（base 迁移）`n=1` | 63.0 | 60.0 | 49.0 | 26.0 | **49.50** |

**SO100 预训练的动作专家对 LIBERO 没有帮助，反而更差（−13pp @ n=1）**，而训练 loss 更低——
一个干净的"拟合更好 ≠ 策略更好"例证：迁移来的专家在动作块内部拟合得更好，但块与块之间的
首尾一致性更差，因此只在 n=1（每步重规划、最依赖块间衔接）这个口径下暴露；n=10 时两者接近。
**须标注的混淆项**：3b 沿用 base 自带的 `SmolVLM2-500M-Video-Instruct`，Phase 3 用官方 LIBERO ckpt
同款 `Instruct`，两臂差异不止专家初始化一项。

**坑 #14**：会话进程退出会带走后台队列的父进程（训练/评测本身因 nohup 存活）→ 改用 `setsid` 脱离
会话的编排器。但编排器里 `wait_gone "p3b_ftbase_nas1"` 的 pgrep pattern **前缀命中了 `nas10`**，
导致它把旧队列的 nas10 也算作"nas1 还在跑"，等其全部完成后又启动了一份 nas10；而 `eval_policy.sh`
开头无条件 `rm -rf $out`，把刚跑完的一整轮结果删掉重算（损失 ~25 min，因初始状态固定故结果可复现）。
修复：`eval_policy.sh` 改为**幂等**——分片已有 `eval_info.json` 则跳过，`FORCE=1` 才重算。

## [2026-07-27 17:4x] 评测噪声水平实测（坑 #14 返工的意外收获）

坑 #14 让同一个 3b 检查点在 `n=10` 下被**完整评了两遍**（同 ckpt、同官方固定初始状态、同默认 seed），
正好构成一次重复实验：

| suite | 第一次 | 重跑 |
|---|---|---|
| spatial | 70 | 69 |
| object | 88 | 88 |
| goal | 79 | **83** |
| libero_10 | 54 (n=50) | 53 |

**结论：单 suite（100 集）run-to-run 抖动可达 ~4pp**——初始状态虽固定，但 flow matching 的采样噪声
未逐集固定种子，且向量环境的 worker 调度顺序也会变。据此设定判读门槛：
**单 suite 差异 <5pp、4-suite 平均差异 <2.5pp 一律视为噪声，不作结论**。
（此前日志里"结果可复现"的说法过强，以本节为准。）

Phase 3b `n=10` 最终 = **73.25%**（Phase 3 为 74.75%）→ 二者在最优窗口下不可区分；
3b 的劣势只在 `n=1` 口径下显著（49.50 vs 62.50，13pp 远超噪声门槛）。

## [2026-07-27 19:0x] Phase 5 LoRA 第一轮：严重欠拟合（17.0 / 20.5）

`--peft.method_type=LORA --peft.r=32 --peft.lora_alpha=64`，其余同 Phase 3b（base 快照起步）：

| policy | spatial | object | goal | libero_10 | 平均 | final loss | 可训参数 | ckpt 体积 |
|---|---|---|---|---|---|---|---|---|
| p5_lora @n=1 | 18.0 | 19.0 | 28.0 | 3.0 | **17.00** | 0.467 | 1.49M / 452M | **5.8 MB** |
| p5_lora @n=10 | 9.0 | 37.0 | 31.0 | 5.0 | **20.50** | — | — | — |
| （对照）p3_expert @n=10 | 71.0 | 88.0 | 86.0 | 54.0 | 74.75 | 0.273 | 102M | 865 MB |

**先排除故障再下结论**：eval 日志确认 `Loading policy's PEFT adapter`、`config.json` 中
`use_peft=true` —— adapter 确实生效，不是加载失败。final loss 0.467 远高于全量专家的 0.273，
是明确的欠拟合信号。

**归因**：LoRA 只有 1.49M 可训参数，却要在动作空间不匹配的 base（SO100 6 维）上学 LIBERO 7 维
动作，而学习率沿用了全量微调的 1e-4 —— LoRA 的常规做法是把 lr 提高一个量级。
因此**补一轮 lr=1e-3 的 LoRA（p5b）**再下 PEFT 结论；ckpt 体积 5.8 MB vs 865 MB（149×）
这一优势与成功率需要一起看。

## [2026-07-27 19:0x-20:3x] Phase 5 LoRA 结果（默认配方失败）+ 定位与 v2 配方

**LoRA v1（lerobot 对 SmolVLA 的默认 target，r=32/α=64）**：训练 2h29m，final loss 0.467
（全量微调 0.273）。评测：

| policy | spatial | object | goal | libero_10 | 平均 |
|---|---|---|---|---|---|
| Phase 3 全量 `n=1` | 66.0 | 74.0 | 78.0 | 32.0 | **62.50** |
| LoRA v1 `n=1` | 18.0 | 19.0 | 28.0 | 3.0 | **17.00** |
| LoRA v1 `n=10` | 9.0 | 37.0 | 31.0 | 5.0 | **20.50** |

远超噪声门槛的结构性欠拟合。**根因**：LoRA 挂在 `smolvla_base` 上，其动作空间是 SO100 的 6 维，
而我们的补丁快照要求它输出 LIBERO 的 7 维 —— `action_in_proj/action_out_proj/state_proj` 这些
**接口层需要的是重写而非微调**，但 adapter_config 里 `modules_to_save=[]`（lerobot 默认），
它们只拿到了低秩增量。lerobot 该默认值的注释写明是为"微调一个已训好的同域策略"设计，
**不适用于跨动作空间迁移**——这是复用默认配方时容易踩空的一处。

**LoRA v2 配方**（已排队）：`r=64/α=128`，target 扩到 expert 全部 `q/k/v/o_proj + gate/up/down_proj`，
并用 `--peft.full_training_modules` 把 5 个接口投影层设为全量训练。
可训练参数 **15.3M（3.4%）**，CPU 干跑 step-1 loss **1.872**（v1 干跑 2.204）。

## [2026-07-27 20:0x] Phase 6 WM：辅助目标被实测为"平凡可解"（关键负面结果）

训练中即发现异常：WM 的 `flow_loss` 与 Phase 3 同期**逐位相同**（step100 2.139/2.139，
step2K 0.445/0.445，step4K 0.357/0.357），且 `wm_loss_img` 迅速降到 0.004 —— 辅助头对主分支
是个 no-op。离线诊断（48 组同 episode 内相距 2s 的帧对，冻结 SigLIP 池化潜变量）：

| 度量 | 余弦相似度 |
|---|---|
| cos(未来帧, 当前帧) | 0.9935 |
| **cos(未来帧, 全体均值)＝平凡基线** | **0.9815** |
| cos(未来帧ᵢ, 未来帧ⱼ)（不同样本） | 0.9625 |
| 用当前帧检索自己的未来帧，命中率 | 0.750（随机 0.021） |

**结论**：SigLIP 池化潜变量在余弦度量下高度集中，"输出全体均值"这一平凡解已得 0.9815，
我们的头做到 0.996 也只比平凡解好 1.4pp → **余弦回归损失几乎不含梯度信号**。
但任务本身有信号（检索命中率 0.750 ≫ 随机），**问题在损失函数而非任务**：
需要判别式目标（InfoNCE，把预测量与同批其他样本的未来对比）并考虑改预测**残差**
（未来−当前），以消除"抄当前帧"这条捷径。

保留 wm_aux 这一轮作为**对照组**：它应当与 Phase 3 在噪声内一致，用于证明"朴素 WM 辅助头 = 无效"。

## [2026-07-27 22:0x] Phase 6 WM v1：中性结果 + 定位到设计缺陷

WM v1（VLM 前缀池化 + 动作块摘要 → 预测 t+2s 帧的 SigLIP 全局潜变量 + 未来状态）：

| policy | spatial | object | goal | libero_10 | 平均 |
|---|---|---|---|---|---|
| p3_expert @n=1（无 WM 对照） | 66.0 | 74.0 | 78.0 | 32.0 | 62.50 |
| p6_wm @n=1 | 71.0 | 65.0 | 79.0 | 38.0 | **63.25** |
| p3_expert @n=10（无 WM 对照） | 71.0 | 88.0 | 86.0 | 54.0 | 74.75 |
| p6_wm @n=10 | 72.0 | 83.0 | 85.0 | 50.0 | **72.50** |

+0.75 / −2.25pp，均在 400 集标准误（~2.3pp）内 → **无显著效果**。训练侧 `flow_loss=0.274`
与无 WM 的 0.273 几乎相同（辅助损失没有干扰主任务），但 `wm_loss_img` 从 1.001 掉到 **0.003**，
低得可疑 → 怀疑辅助目标本身平凡。

**量化诊断**（48 组同 episode 帧对，冻结 SigLIP 视觉塔；判据 = "输出全体均值常量"能拿到的 cos）：

| 目标表征 | 平凡基线 cos | 样本间 cos |
|---|---|---|
| ① 全局池化（**v1 用的**） | **0.9810** | 0.9615 |
| ③ 4×4 区域 token | 0.9258 | 0.8478 |
| ⑤ 全部 patch token | 0.8041 | 0.5244 |
| ⑥ **残差**（未来−当前）全局池化 | **0.1809** | 0.0138 |
| ⑦ **残差** 4×4 区域 token | **0.1410** | 0.0071 |

**结论：v1 的辅助任务是退化的** —— 输出一个常量向量就能拿 0.981，v1 训到 0.997，净增益仅 0.016。
机器人视频里 2 秒前后的画面绝大部分是静止背景，"预测未来"退化成了"复制现在"，自然学不到动力学。

**WM v2 设计（据此修正）**：目标改为 **(未来 − 当前) 的 4×4 区域残差**——残差消掉静态分量
（平凡基线 cos 0.981 → 0.141），区域化保留"哪里在变"的空间信息；`wm_future_offset` 从 20 改为
**50**（= chunk_size，对齐动作块地平线，预测"这一整块动作执行完会发生什么"）。
干跑验证：初始 `wm_loss_img=0.986`（cos≈0.014，接近随机）——这次是有梯度信号要挣的任务。
实现见 `src/lerobot_policy_smolvla_wm/`（`wm_target` 开关保留 v1 可复现）。

## [2026-07-28 00:3x-01:0x] Phase 6 WM v2：第二个根因（梯度断路）被实测坐实并修复

先做了文献调研（不凭想象设计）。World Model 接入 VLA 的四类成熟位置：
1. **预训练阶段做表征**：视频扩散模型的"预测性视觉表征"供策略条件化 —— Video Prediction Policy (ICML'25)
2. **联合生成（显式）**：同一 transformer 同时扩散动作与未来帧 —— Unified World Models (RSS'25)、WorldVLA
3. **隐式潜变量对齐（辅助损失）** —— **FLARE (CoRL'25)**，已并入 **GR00T N1.5**
4. **世界模型当模拟器做 RL** —— VLA-RFT

按我们的约束（450M、3 卡、推理路径不能动）选 ③ FLARE。FLARE 关键配方：future token 加入动作 DiT
输入序列，在**中间层 L（消融得 6/8，相对深度 0.75）**取其激活，与未来观测的潜变量做**逐 token 余弦对齐**；
目标由 Q-former 压成 M=32 个 token 且目标编码器是**策略自身 VL 模块的 EMA 副本**（ρ=0.995）；λ=0.2；
视界 t+H，H = 动作块长度。

**对照发现 v1 的两个根因**（v1 = 冻结 VLM 前缀池化 + 真值动作摘要 → 旁路 MLP → 预测未来帧绝对潜变量）：

| 根因 | v1 | 实测证据 | v2 修法 |
|---|---|---|---|
| 目标退化 | 绝对潜变量 + 全局池化 | 平凡基线 cos **0.9815**；残差范数仅为当前帧的 **10.95%** | 改 4×4 **区域残差**，平凡基线降至 0.14~0.18，样本间 cos 0.014 |
| **梯度断路** | 头挂在**冻结** VLM 前缀上（VLM 0/350M 可训练） | 见下表 | 按 FLARE 移到**动作专家第 12 层**（16×0.75），hook 该层 mlp 输出 |

**梯度断路的判决性实验**（同批数据同种子，只切 `wm_weight` 0↔1，比较动作专家梯度）：

| 特征来源 | 无 WM 时 \|g\| | WM 的净贡献 \|Δg\| | 占比 |
|---|---|---|---|
| `prefix`（v1） | 130502.42 | **0.000000** | **0.000%** |
| `expert_layer`（v2） | 130502.42 | 3292.33 | 2.52% |

即 **v1 的辅助损失对动作专家的贡献精确为零**——它只能触及 state_proj 与辅助模块自身。这解释了
v1 全程 `flow_loss` 与无 WM 基线**逐位相同**（2.139/0.445/0.357/0.298/0.276），也解释了它的评测结果
（63.25/72.50 vs 62.50/74.75）落在噪声内。**v1 因此成为一个干净的负面对照：辅助头挂在冻结分支上等于没挂。**

实现要点（`src/lerobot_policy_smolvla_wm/`）：SmolVLA 的专家层在 `smolvlm_with_expert.forward` 里被
手动展开（`q_proj`/`o_proj` 等逐个调用），**挂在 layer 本身的 forward hook 不会触发**；但
`out_emb = layer.mlp(out_emb)` 是模块调用，故 hook 打在 `lm_expert.layers[12].mlp` 上，且必须
`output.clone()`——调用方紧接着对该张量做 in-place 残差加法。

v2 训练已启动：`wm_target=residual_region, wm_feat_source=expert_layer, wm_align_layer=12,
wm_future_offset=50(=chunk_size), wm_weight=0.2(FLARE λ)`，可训练参数 113M（v1/基线 98M+）。

## [2026-07-28 00:2x] Phase 5 补充实验：只调学习率就 +38pp（p5b）

在做 LoRA v2（接口层全训）之前，先单独检验"学习率不匹配"这个更简单的假设：其余全不变，
只把 `--policy.optimizer_lr` 从 1e-4 提到 1e-3（LoRA 的常规量级）：

| LoRA 配置 | final loss | @n=1 | @n=10 | 可训参数 | ckpt |
|---|---|---|---|---|---|
| v1: r=32, lr=1e-4 | 0.467 | 17.00 | 20.50 | 1.49M | 5.8 MB |
| **p5b: r=32, lr=1e-3** | **0.343** | **55.75** | **61.00** | 1.49M | 5.8 MB |
| （对照）全量动作专家 | 0.273 | 62.50 | 74.75 | 102M | 865 MB |

**+38.75pp @n=1，仅靠一个学习率**。说明 v1 的失败**首先**是欠拟合（优化不足），
接口层容量只是次级因素——两个假设都成立但量级不同，先验上容易只归因于后者。
用 1.4% 可训参数、149× 更小的 ckpt 达到全量微调 82% 的水平（61.00 / 74.75）。
残差短板集中在长程：libero_10 仅 25%（全量 54%），这部分留给 LoRA v2（r=64 + 宽 target + 接口层全训）检验。

## [2026-07-28 01:4x] 坑 #15（WM v2 性能）与坑 #16（误杀）

**坑 #15**：WM v2 首次启动后每步 **2.55 s**（基线 0.73 s，v1 为 1.09 s），`data_s` 仅 0.11 →
开销全在 WM 路径：每样本要过两次视觉塔（当前帧 + 未来帧）取 1024 个 patch token。
试过两个无效/低效的修法：给 `no_grad` 段补 `autocast(bf16)`（视觉塔本就是 bf16，**无效**）、
把两帧拼成一次前向（只省调度开销，收益小）。
**有效解法**：新增 `wm_subsample=0.25` —— 辅助损失是正则项，每步只对批内 1/4 样本计算，
梯度无偏、只是更噪。**2.55 → 0.88 s/step**（ETA 7h → 2h26m）。
相关观察：`wm_future_offset=50` 使 `wm_valid_frac` 降到 0.69（近三成样本的未来帧越过 episode 末尾，
本就不计损失），故子采样后的有效监督量与 v1 仍在同一量级。

**坑 #16（自伤）**：清理 WM v2 进程时用了 `pkill -9 -f "lerobot-train"`，把同期刚启动的
LoRA v2 训练（step 200）一并杀掉，其后续 8 个评测分片因 ckpt 不存在全部失败（`failed=8`）。
两条教训：(a) 多个任务共用同一可执行名时，kill 必须按 `job_name=<run>` 精确匹配；
(b) `pkill -f <模式>` 会匹配到**自己的命令行**而自杀（前一次 `pkill -f "job_name=wm_v2"` 即因此
连同后面的补丁命令一起没执行完）。失败产物已清理，LoRA v2 重新排入队列。

## [2026-07-28 05:2x] Phase 6 WM v2 结果：两处修复后出现真实增益

训练 3h01m（`wm_subsample=0.25`），final `flow_loss` **0.273**（无 WM 基线同为 0.273 → 辅助损失
不损害主任务），`wm_loss_img` 0.986 → **0.483**（v1 是掉到 0.003 的退化解；v2 学到了实质但远未饱和）。

| policy | spatial | object | goal | libero_10 | 平均 |
|---|---|---|---|---|---|
| 无 WM 基线 @n=1 | 66.0 | 74.0 | 78.0 | 32.0 | 62.50 |
| WM v1 @n=1（退化目标 + 梯度断路） | 71.0 | 65.0 | 79.0 | 38.0 | 63.25 |
| **WM v2 @n=1** | 72.0 | **87.0** | 82.0 | 31.0 | **68.00** |
| 无 WM 基线 @n=10 | 71.0 | 88.0 | 86.0 | 54.0 | **74.75** |
| WM v1 @n=10 | 72.0 | 83.0 | 85.0 | 50.0 | 72.50 |
| WM v2 @n=10 | 68.0 | 90.0 | 86.0 | 45.0 | 72.25 |

**判读（按噪声门槛：单 suite <5pp、4-suite 平均 <2.5pp 视为噪声）**：
- `n=1`：**+5.50pp，超门槛 → 真实增益**。分项 object +13、spatial +6 亦超单 suite 门槛。
- `n=10`：−2.50pp，恰在门槛上 → 判为中性，不作"有害"结论。
- 结论：把 v1 的两个根因（目标退化 + 梯度断路）都修掉后，WM 辅助损失确实能改善策略，
  但**增益集中在每步重规划这个较脆弱的工作点**；全局最优配置仍是无 WM + n=10 的 74.75。
  这也与"窗口消融是本项目最大单点收益"一致——推理端的执行窗口比训练端的辅助损失影响更大。

诚实的局限：单次训练、无多种子重复，5.5pp 虽超门槛但仅一次观测；`n=10` 下的中性结果说明
该辅助损失不是普遍增益。若要下更强结论需要多种子重复与 λ/层数消融，本次算力预算内未做。

## [2026-07-28 07:4x-08:1x] Phase 6 WM v3 结果：多尺度视界修复了长程损伤

训练 4×A100 / 2h10m / 10k 步（全局 batch 256 不变），final `flow_loss` 与基线同水平。
`wm_valid_frac` 0.82（v2 为 0.69 —— 短视界越界少，有效训练信号覆盖面回来了）。

| 窗口 | suite | 基线 | WM v1 | WM v2 | **WM v3** | v3−基线 |
|---|---|---|---|---|---|---|
| n=1 | spatial | 66.0 | 71.0 | 72.0 | 74.0 | **+8.0** |
| | object | 74.0 | 65.0 | 87.0 | 84.0 | **+10.0** |
| | goal | 78.0 | 79.0 | 82.0 | 81.0 | +3.0 |
| | libero_10 | 32.0 | 38.0 | 31.0 | 33.0 | +1.0 |
| | **平均** | 62.50 | 63.25 | 68.00 | **68.00** | **+5.50** |
| n=10 | spatial | 71.0 | 72.0 | 68.0 | 68.0 | −3.0 |
| | object | 88.0 | 83.0 | 90.0 | 92.0 | +4.0 |
| | goal | 86.0 | 85.0 | 86.0 | 82.0 | −4.0 |
| | libero_10 | 54.0 | 50.0 | **45.0** | **52.0** | −2.0 |
| | **平均** | 74.75 | 72.50 | 72.25 | **73.50** | −1.25（噪声内）|

**核心验证**：`libero_10 @ n=10` 从 v2 的 45.0 回到 52.0（**+7pp**），基本追平基线 54.0；
n=10 的平均从 −2.50 收敛到 −1.25（落回噪声内）。这直接验证了对 v2 的诊断——
"只监督 t+50 单个时刻等于只教终点不教过程，长程任务因此受损"——补上 t+10/t+25 后损伤消失。

**v3 严格优于 v2**：同样 +5.50pp 收益，代价消失。

**但要如实说**：WM 抬高的是**弱工况**（n=1，+5.50pp），没有抬高**最优工况**（n=10 仍是基线 74.75 最高）。
这与 Privileged Foresight Distillation 的观察一致——未来预测分支在常见操作基准上很大程度是
"共享视觉骨干上的正则项"，删掉它推理时几乎不掉点。

待补：WM v3 自己的窗口曲线（n=5、n=25）—— WM 模型在短窗口更强，峰值可能左移。

## [2026-07-28 14:xx] 训练配置选型：按论文训练量 + 实测吞吐定 batch（工程决策，非拍脑袋）

**背景**：SmolVLA 论文 LIBERO 配方是 **100,000 步 × batch 64 = 6.4M 样本（23.4 epoch）**，
lr 1e-4 cosine→2.5e-6、warmup 100、AdamW β=(0.9,0.95)、VLM 冻结、多任务联合训练。
我们此前只训了 10,000 × 256 = 2.56M 样本（9.4 epoch），只有论文的 40%——这是峰值 74.75%
与论文 87.3% 之间最可能的缺口来源。

**决策方法**：固定"总样本量 = 6.4M"不变，batch 由**实测吞吐**决定，而不是"显存能塞多大塞多大"。
在 4×A100 80GB 上实测（每档 80 步，取热身后的稳定值）：

| global batch | bs/卡 | samples/s | 显存 | 总耗时 | 优化步数 | lr（sqrt 缩放） |
|---|---|---|---|---|---|---|
| 64（论文原配） | 16 | 240 | 4.0 GB | 7.4 h | 100,000 | 1e-4 |
| **256（选定）** | 64 | 442 | 11.4 GB | **4.02 h** | **25,000** | **1e-4（无需改）** |
| 384 | 96 | 427 | 16.4 GB | 4.16 h | 16,667 | 1.2e-4 |
| 512 | 128 | 488 | 21.3 GB | 3.64 h | 12,500 | 1.4e-4 |
| 1024 | 256 | 321 | 41.1 GB | — | 6,250 | 2.0e-4 |

**三条结论**：
1. **"占满显存"是伪目标**。1024 档显存 41GB 但吞吐反而最低——GPU 早在 batch 256~512 就已算力饱和，
   再堆 batch 只让每步算得更久，总吞吐不变甚至下降。`data_s` 全程 ≤0.05 说明也不是数据管线受限。
2. **测量必须在干净环境做**。第一轮 512 测出 331 smp/s，是被 WM 评测的残留进程压低的；
   清干净后重测是 488。差 47%——这种污染足以把选型结论带偏。
3. **选 256 而非最快的 512**：512 只快 23 分钟（10%），代价是优化步数腰斩（25,000→12,500）
   且必须改 lr（1e-4→1.4e-4）。而 **batch 256 + lr 1e-4 是已经复现出官方 62.50% 的验证组合**，
   保持不动等于把大 batch 的调参风险归零。从零训动作专家时参数更新次数是实打实的资源，
   尤其 `libero_10` 长程任务在 10k 步时最弱（32%），怀疑正是欠训练。

**学习率缩放的依据**（若将来确需换 batch）：AdamW 下梯度噪声方差按 η²/B 变化，保持方差不变需
**√B 缩放**（linear 规则源自 SGD，在 Adam 上大倍数会过冲）。从已验证锚点推：lr = 1e-4 × √(B/256)。

**最终配置**：`GLOBAL_BATCH=256 STEPS=25000`，其余与 Phase 3 完全一致。实测 1.28 step/s，ETA 5.4h。

## [2026-07-28 20:0x-2026-07-29 03:2x] Phase 7：论文训练量对照 + WM 跨训练量验证（项目收尾）

### 7.1 训练量补足没有关闭与论文的差距

按论文样本预算（100k×64 = 6.4M 样本 = 23.4 epoch）重训，配置选型见上一节（batch 256 × 25k 步）：

| 模型 | 窗口 | spatial | object | goal | libero_10 | 平均 |
|---|---|---|---|---|---|---|
| 10k 步基线 | n=1 | 66.0 | 74.0 | 78.0 | 32.0 | 62.50 |
| **25k 步基线** | n=1 | 54.0 | 58.0 | 66.0 | 37.0 | **53.75** |
| 10k 步基线 | n=10 | 71.0 | 88.0 | 86.0 | 54.0 | 74.75 |
| **25k 步基线** | n=10 | 71.0 | 89.0 | 87.0 | 57.0 | **76.00** |

- **n=10 口径几乎没动**（76.00 vs 74.75，差 1.25pp 在噪声内）→ **训练量不是与论文 87.3% 差距的原因**。
- **n=1 口径退化 8.75pp**。训练 loss 从 0.273 降到 0.111 却更差——本项目**第三次**"loss 更低但策略更差"。
  机制解释：训到 22.6 epoch 后动作块内部拟合更紧、更尖锐，而 n=1 每步丢弃整块只用首步、
  下一步重采一条新轨迹，块越尖锐块间跳变越大。n=10 因连续执行 10 步不受此机制影响，故无退化。

### 7.2 与论文差距的根因调查（社区交叉验证）

关键事实：**官方检查点 `HuggingFaceVLA/smolvla_libero` 在我们评测下也只有 62.75%（n=1）**
——不是我们训得差。查到 7 个 GitHub issue 报告同一问题（#1316 / #1369 / #2107 / #2294 /
#2354 / #3264 / #3287），全部 open、无官方回复。

| 来源 | spatial | object | goal | libero_10 | 平均 |
|---|---|---|---|---|---|
| 论文声称 | ~90 | ~96 | ~92 | ~71 | **87.3** |
| issue #3264，用**官方 ckpt**（n=10） | 63.0 | 93.0 | 81.0 | 56.0 | 73.25 |
| issue #3287，**按论文配置自训**（bs64/100k 步） | 83.0 | 70.0 | 70.0 | 44.8 | 66.95 |
| **本项目 25k 步**（n=10） | 71.0 | 89.0 | 87.0 | 57.0 | **76.00** |

**本项目结果高于社区任何一份公开复现，也高于官方检查点本身。**

查到两条硬差异：

1. **官方检查点的架构与论文描述不符**（对应 issue #2294）：其 config 里
   `num_vlm_layers=0` —— 代码 `if num_vlm_layers > 0` 走不进裁剪分支，**VLM 全部 32 层保留**
   （论文明确说取前 16 层），且 `expert_width_multiplier=0.5`（当前 lerobot 默认 0.75）。
   发布的权重是一个"专家宽度减半、VLM 层数翻倍"的不同架构。
2. **训练/评测分辨率不一致**（社区尚未有人报告）：训练数据 `HuggingFaceVLA/libero` 是 **256×256**，
   官方 ckpt config 的 `input_features` 也声明 256×256，但评测环境 `LiberoEnv` 默认
   **`observation_height/width = 360`**。策略内部无论输入多大都 `resize_with_pad` 到 512×512，
   因此**不报错，静默地在与训练不一致的分辨率上评测**（训练 256→512 是 2.0× 上采样，
   评测 360→512 是 1.42×，插值伪影与纹理锐度不同）。

### 7.3 WM 跨训练量验证：收益与"欠训练"绑定，不稳定

WM v3 在同样 25k 步预算下重训，与基线严格配对：

| 训练量 | n=1 | n=5 | n=10 |
|---|---|---|---|
| 10k 步（WM v3 − 基线） | **+5.50** | +1.75 | −1.25 |
| **25k 步（WM v3 − 基线）** | **−0.75** | −3.75 | −1.00 |

25k 步下 WM v3 逐项：spatial 51.0 / object 67.0 / goal 64.0 / libero_10 30.0（n=1，平均 53.00）；
n=10 时 spatial 74.0 / object 83.0 / goal 91.0 / libero_10 52.0（平均 75.00）。

**结论修正**：10k 步下 WM 在 n=1 的 +5.50pp 是本项目 WM 线唯一超噪声的收益点，但**它在 25k 步下
完全消失**（−0.75，落回噪声内），三档窗口无一超过 +2.5pp 门槛。

事前预测错误的记录：我曾预测"过拟合放大块间不连贯 → WM 的前瞻性表征应补得更多"，实际方向相反。
更符合数据的解释是：**主任务学得越充分，正则项能撬动的空间越小**——WM 的收益与基线的欠训练程度
绑定，而非一个跨训练量稳定的增益。这与 Privileged Foresight Distillation 的观察一致
（未来预测分支推理时删掉几乎不掉点，其作用更接近共享骨干上的正则项）。

## [2026-07-27 06:2x] 坑 #2：conda 新环境无 pip
- 机器 `~/.condarc` 是 `defaults+conda-forge+nodefaults, strict` 组合，`conda create -n smolvla python=3.12`
  创建的环境**不带 pip**（安装链在 `pip install torch` 处 exit 127）。
- 修复：`python -m ensurepip --upgrade && python -m pip install --upgrade pip`，后续一律 `python -m pip`。
- 同期把模型/数据集预下载放到 base env 的 `hf` CLI 并行执行（HF 缓存跨环境共享）。
