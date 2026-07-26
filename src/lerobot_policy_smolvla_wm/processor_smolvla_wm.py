"""smolvla_wm 的 pre/post processor 工厂。

工厂解析按命名约定：configuration_* → processor_* 模块中的
make_{type}_pre_post_processors。WM 版的观测/动作处理与 SmolVLA 完全一致
（未来帧的拆分在 SmolVLAWMPolicy.forward 内部完成），直接委托。
"""
from typing import Any

import torch

from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors

from .configuration_smolvla_wm import SmolVLAWMConfig


def make_smolvla_wm_pre_post_processors(
    config: SmolVLAWMConfig,
    dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
    **kwargs: Any,
):
    return make_smolvla_pre_post_processors(config, dataset_stats, **kwargs)
