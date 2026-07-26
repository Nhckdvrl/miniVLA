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
    # WM 辅助损失总权重: loss = flow_loss + wm_weight * wm_loss
    wm_weight: float = 0.1
    # wm_loss 内部未来状态项权重（图像潜变量项权重恒为 1）
    wm_state_weight: float = 0.2
    # WM 头隐藏层宽度
    wm_hidden: int = 1024

    @property
    def observation_delta_indices(self) -> list:
        # [当前帧, 未来帧] —— 所有 observation.* 键都会按此取帧，
        # SmolVLAWMPolicy._split_temporal 负责拆分并只把当前帧喂给策略主干。
        return [0, self.wm_future_offset]
