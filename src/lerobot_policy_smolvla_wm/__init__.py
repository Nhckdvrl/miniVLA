# lerobot 第三方策略插件：包名以 lerobot_policy_ 开头会被
# lerobot.utils.import_utils.register_third_party_plugins 自动导入，
# 从而完成 "smolvla_wm" 的注册（train 与 eval 入口都会调用该发现机制）。
from .configuration_smolvla_wm import SmolVLAWMConfig
from .modeling_smolvla_wm import SmolVLAWMPolicy

__all__ = ["SmolVLAWMConfig", "SmolVLAWMPolicy"]
