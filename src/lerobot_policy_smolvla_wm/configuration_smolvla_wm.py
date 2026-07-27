from dataclasses import dataclass

from lerobot.configs import PreTrainedConfig
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig


@PreTrainedConfig.register_subclass("smolvla_wm")
@dataclass
class SmolVLAWMConfig(SmolVLAConfig):
    """SmolVLA + 世界模型辅助头。

    训练时额外取 t + wm_future_offset 帧（数据集帧率 10fps，offset=20 即 2s 后），
    用 VLM 前缀隐状态（原实现中被丢弃）+ 真值动作块预测未来主相机的 SigLIP 潜变量
    与未来本体状态。推理路径与 SmolVLA 完全一致，零额外开销。
    """

    # 未来观测偏移（单位: 数据集帧, fps=10）
    wm_future_offset: int = 20
    # v3 多尺度视界: 同时监督多个未来时刻。设为 None 时退化为单一 wm_future_offset。
    #
    # 动机（实测）：v2 只监督 t+50（5 秒后）这一个时刻，等于只教"东西最后会在哪"，
    # 不教"中间怎么演化"。短程 suite（130~190 帧）5 秒已覆盖大半任务，信号够用，
    # n=1 下 +5.5pp；但长程 libero_10（520 步）需要精细的中间过程建模，
    # 单个远端锚点反而挤占容量，n=10 下 -9pp。
    # 对应 Light-WAM 的"未来视频监督"（多帧）而非"未来单帧对齐"。
    wm_future_offsets: list[int] | None = None
    # WM 辅助损失总权重: loss = flow_loss + wm_weight * wm_loss
    wm_weight: float = 0.1
    # wm_loss 内部未来状态项权重（图像潜变量项权重恒为 1）
    wm_state_weight: float = 0.2
    # WM 头隐藏层宽度
    wm_hidden: int = 1024
    # 目标表征形式:
    #   "pooled"          v1: 直接预测未来帧潜变量的全局池化 —— 实测平凡基线 cos=0.981,
    #                     即输出常量即可拿 0.981 分, 任务退化(v1 训到 0.997, 净增益仅 0.016)
    #   "residual_region" v2: 预测 (未来 - 当前) 的 KxK 区域残差 —— 平凡基线 cos=0.141,
    #                     必须真正建模"哪里会变、怎么变"
    wm_target: str = "pooled"
    # v2 的空间网格边长 (KxK 个区域 token)
    wm_region_grid: int = 4
    # 每步只对批内这一比例的样本计算 WM 损失。辅助损失是正则项, 子采样后梯度无偏、只是更噪,
    # 但省掉大部分视觉塔前向: 实测 1.0 -> 0.25 使每步 2.61s 降到 ~1.2s。
    wm_subsample: float = 1.0
    # WM 头的特征来源 —— 决定辅助梯度能流到哪里, 是 v1 失效的第二个根因:
    #   "prefix"       v1: 取冻结 VLM 的前缀池化输出。VLM 全冻结(0/350M 可训练), 因此
    #                  辅助梯度只能到 state_proj 与辅助模块本身, **动作专家的 98.2M 参数
    #                  拿到的 WM 梯度严格为零** —— 结构性断路, flow_loss 与无 WM 基线逐位相同。
    #   "expert_layer" v2: 取动作专家第 wm_align_layer 层的隐状态(hook 该层 mlp 输出),
    #                  梯度经该层回流至专家前 L 层。对齐 FLARE 在动作 DiT 中间层做对齐的做法。
    wm_feat_source: str = "prefix"
    # WM 头的读出方式（仅 wm_feat_source="expert_layer" 时有效）:
    #   "pool"  v2: 把 chunk_size 个动作 token 的隐状态平均池化成一个向量, 再由 MLP 一次性
    #           预测全部 KxK 个区域残差 —— 空间对应关系被池化抹掉, 一个向量要同时负责
    #           "左上角怎么变"和"右下角怎么变"。
    #   "query" v3: 每个区域一个 learned query, 对动作 token 隐状态做一次 cross-attention,
    #           每个 query 只负责自己那个区域。这是 FLARE"逐 token 对齐"在不改动 transformer
    #           序列与注意力掩码前提下的等价轻量实现。
    wm_readout: str = "pool"
    # v3 cross-attention 的头数
    wm_readout_heads: int = 8
    # 专家共 16 层; FLARE 消融得到 6/8 = 0.75 的相对深度最佳 → 16 × 0.75 = 12
    wm_align_layer: int = 12

    @property
    def wm_horizons(self) -> list[int]:
        """实际使用的未来偏移列表（单一或多尺度）。"""
        return list(self.wm_future_offsets) if self.wm_future_offsets else [self.wm_future_offset]

    @property
    def observation_delta_indices(self) -> list:
        # [当前帧, 未来帧...] —— 所有 observation.* 键都会按此取帧，
        # SmolVLAWMPolicy._split_temporal 负责拆分并只把当前帧喂给策略主干。
        return [0, *self.wm_horizons]
