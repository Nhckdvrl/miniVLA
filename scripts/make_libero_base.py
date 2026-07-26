#!/usr/bin/env python
"""生成 LIBERO 形状适配的 smolvla_base 快照 → outputs/models/smolvla_base_libero/

背景: lerobot/smolvla_base 的 config 是 SO100 形状(camera1/2/3, state6, action6)。直接
--policy.path 微调会把 7 维 LIBERO 动作截成 6 维(夹爪失效)。本脚本复制官方快照并把
input/output_features 补丁成 LIBERO 形状(image/image2, state8, action7)；权重无需改动
(state/action 投影均按 max_dim=32 padding, 与特征名/维数解耦; 归一化统计在 processor 层,
训练时由数据集统计覆盖)。供 Phase 3b(迁移微调)与 Phase 5(LoRA) 使用。
"""
import glob
import json
import shutil
from pathlib import Path

SRC = sorted(glob.glob(str(Path.home() / ".cache/huggingface/hub/models--lerobot--smolvla_base/snapshots/*")))[-1]
DST = Path(__file__).resolve().parent.parent / "outputs" / "models" / "smolvla_base_libero"

LIBERO_INPUT = {
    "observation.images.image": {"type": "VISUAL", "shape": [3, 256, 256]},
    "observation.images.image2": {"type": "VISUAL", "shape": [3, 256, 256]},
    "observation.state": {"type": "STATE", "shape": [8]},
}
LIBERO_OUTPUT = {"action": {"type": "ACTION", "shape": [7]}}


def main():
    if DST.exists():
        shutil.rmtree(DST)
    shutil.copytree(SRC, DST, symlinks=False)
    cfg_path = DST / "config.json"
    cfg = json.loads(cfg_path.read_text())
    cfg["input_features"] = LIBERO_INPUT
    cfg["output_features"] = LIBERO_OUTPUT
    cfg_path.write_text(json.dumps(cfg, indent=2))
    print("已生成:", DST)
    print("files:", sorted(p.name for p in DST.iterdir()))


if __name__ == "__main__":
    main()
