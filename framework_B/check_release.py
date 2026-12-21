"""Check the four published inference packages without a video, camera or wristband."""
import json
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / "wxc-HFUT-B" / "challenge"))

import torch
import pipeline

FIELDS = set(
    "version names window fs features architecture heads fc dropout weights settings "
    "mode seed epoch threshold scale validation_ok role policy tag note".split()
)
ROLES = {
    "active": "independent",
    "qk": "qk_research",
    "paper_pose": "brow_research",
    "all": "all",
}


def main():
    if (pipeline.ROOT.resolve() != (BASE / "run").resolve()
            or not (pipeline.PANEL / "studio.py").is_file()):
        raise RuntimeError("请从完整仓库运行检查，并清除 HFUT_B_RUN_DIR 覆盖。")
    if {p.parent.name for p in pipeline.CHOICES.values()} != set(ROLES):
        raise RuntimeError("模型列表不完整。")
    for title, path in pipeline.CHOICES.items():
        role = path.parent.name
        net, digest = pipeline.load_model(path)
        raw = torch.load(path, map_location="cpu", weights_only=True)
        manifest = json.loads(path.with_name("selected.json").read_text("utf-8"))
        expected = {"tag", "sha256"}
        if role == "paper_pose":
            expected.add("protocol")
            if set(manifest["protocol"]) != {"version"}:
                raise ValueError(f"{role} 的头姿登记字段不正确。")
        if (set(raw) != FIELDS or set(manifest) != expected
                or raw["role"] != ROLES[role] or net.tag != manifest["tag"]
                or net.cfg.readout != "step" or net.reliable):
            raise ValueError(f"{role} 的版本或字段与发布约定不一致。")
        print(f"PASS  {title}  {net.tag}  SHA-256 {digest[:12]}")
    print("四套推理权重检查通过。此检查不评估分类准确率。")


if __name__ == "__main__":
    main()
