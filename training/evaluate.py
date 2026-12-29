# -*- coding: utf-8 -*-
"""Evaluate a trained LSTM-MHA model and optionally verify platform compatibility.

--platform-check imports FacePhys_Panel/fatigue.py Predictor through a
temporary fatigue_model.json and checks that its probability equals the
training-side probability (same state_dict, same per-window MinMax, sigmoid
applied exactly once).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from dataset import (
    FEATURE_COLUMNS, MODEL_SPEC, PLATFORM_DIR, ROOT, DEFAULT_FRAMES, DEFAULT_STRIDE,
    resolve_path, load_config, save_json, load_windows, split_masks, split_subjects,
    normalize_windows, binary_metrics, platform_model_class, window_minmax,
)


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_state_dict(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("model_state_dict", "state_dict"):
        if isinstance(state, dict) and key in state:
            state = state[key]
            break
    return state


def evaluate(model, loader, device, threshold):
    model.eval()
    probs, labels = [], []
    with torch.inference_mode():
        for xb, yb in loader:
            xb = xb.to(device)
            logits = model(xb).squeeze(-1)
            probs.append(torch.sigmoid(logits).cpu().numpy())
            labels.append(yb.numpy())
    probs = np.concatenate(probs) if probs else np.empty(0)
    labels = np.concatenate(labels) if labels else np.empty(0)
    return binary_metrics(labels, probs, threshold), probs, labels


def platform_expectations():
    return {k: v for k, v in MODEL_SPEC.items() if k not in ("fc",)}


def main():
    parser = argparse.ArgumentParser(description="评估训练好的十维 LSTM-MHA 并检查与平台推理一致")
    parser.add_argument("--config", default=str(ROOT / "training" / "config.json"))
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--model-dir", default=str(ROOT / "training" / "model_release"))
    parser.add_argument("--split", default="test", choices=["train", "val", "test", "all"])
    parser.add_argument("--out", default=None, help="评估结果 JSON 路径；默认 <model-dir>/evaluation_metrics.json")
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--platform-check", action="store_true", help="额外校验与 FacePhys_Panel/fatigue.py Predictor 的分数一致")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    model_dir = resolve_path(args.model_dir)
    config_path = Path(args.config)
    if not config_path.is_file():
        raise SystemExit("找不到训练配置 %s" % config_path)
    cfg = load_config(config_path)
    model_cfg = json.loads((model_dir / "fatigue_model.json").read_text(encoding="utf-8-sig"))
    if sorted(model_cfg["columns"]) != sorted(FEATURE_COLUMNS) or model_cfg.get("positive") != "疲劳" or model_cfg.get("normalization") != "window_minmax":
        raise SystemExit("fatigue_model.json 与平台要求不一致：%s" % model_cfg)
    if model_cfg["columns"] != FEATURE_COLUMNS:
        raise SystemExit("fatigue_model.json 列顺序必须与平台 NAMES 完全一致: %s" % FEATURE_COLUMNS)
    frames = int(model_cfg.get("frames", DEFAULT_FRAMES))
    if frames != int(cfg.get("frames", DEFAULT_FRAMES)):
        print("警告: 模型 config frames=%d 与培训配置 frames=%s 不同，按模型 frames 读取数据窗口" % (frames, cfg.get("frames")))
    stride = int(cfg.get("window_stride", DEFAULT_STRIDE))
    train_cfg = json.loads((model_dir / "training_config.json").read_text(encoding="utf-8-sig")) if (model_dir / "training_config.json").is_file() else {}
    if train_cfg:
        saved_model = train_cfg.get("model", {})
        for key, expected in platform_expectations().items():
            if key in saved_model and saved_model[key] != expected:
                raise SystemExit("training_config.json 模型结构与平台不一致: %s" % key)
        threshold = float(train_cfg.get("training", {}).get("threshold", 0.5))
    else:
        threshold = float((cfg.get("training", {}) or {}).get("threshold", 0.5))
    if abs(threshold - 0.5) > 1e-12:
        raise SystemExit("平台固定使用 0.5 阈值")
    data_dir = resolve_path(args.data_dir or cfg.get("extract_dir", "training/extracted_features"))
    bundle = load_windows(data_dir, frames, stride, cfg.get("labels"), cfg.get("missing_values"))
    if len(bundle["windows"]) == 0:
        raise SystemExit("没有可用窗口，请先运行 extract_features.py")

    if train_cfg.get("split", {}).get("subjects"):
        names = {k: set(v) for k, v in train_cfg["split"]["subjects"].items()}
        subjects = np.asarray([str(s) for s in bundle["subjects"]], dtype=object)
        masks = {k: np.asarray([s in n for s in subjects], dtype=bool) for k, n in names.items()}
    else:
        masks, _ = split_masks(bundle["subjects"], cfg.get("split"))

    if args.split == "all":
        mask = np.ones(len(bundle["windows"]), dtype=bool)
    else:
        mask = masks[args.split]
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        raise SystemExit("划分 %s 没有窗口" % args.split)
    X = normalize_windows(bundle["windows"][idx])
    y = bundle["labels"][idx]
    loader = DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(y)), batch_size=32, shuffle=False)
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    ModelClass = platform_model_class()
    model = ModelClass(10, lstm_units=64, attention_heads=4, dropout_rate=0.3).to(device)
    state = load_state_dict(model_dir / model_cfg["weights"])
    model.load_state_dict(state, strict=True)
    model.eval()
    metrics, probs, labels = evaluate(model, loader, device, threshold)
    result = {
        "split": args.split, "split_window_count": int(len(idx)), "threshold": threshold,
        "metrics": metrics, "model_dir": str(model_dir), "weights": model_cfg["weights"],
        "weights_sha256": sha256_file(model_dir / model_cfg["weights"]),
        "frames": frames, "feature_columns": FEATURE_COLUMNS,
        "normalization": "window_minmax", "sigmoid_applied_once": True,
    }

    if args.platform_check:
        # Import the actual platform module and use its Predictor on the same raw windows.
        if str(PLATFORM_DIR) not in sys.path:
            sys.path.insert(0, str(PLATFORM_DIR))
        import fatigue as platform_fatigue  # noqa: E402
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            shutil.copy2(model_dir / model_cfg["weights"], tmp / model_cfg["weights"])
            shutil.copy2(model_dir / "fatigue_model.json", tmp / "fatigue_model.json")
            predictor = platform_fatigue.Predictor(tmp / "fatigue_model.json")
            if predictor.file.name != model_cfg["weights"]:
                raise RuntimeError("平台 Predictor 权重文件名不一致")
            max_diff = 0.0
            sample_idx = idx[:min(5, len(idx))]
            for i in sample_idx:
                raw = bundle["windows"][i]
                # training side: same window_minmax + the same model class, sigmoid once
                x = torch.from_numpy(window_minmax(raw)[None]).to(device)
                with torch.inference_mode():
                    side = float(torch.sigmoid(model(x).squeeze(-1)).cpu().item())
                other = float(predictor.score(raw))
                max_diff = max(max_diff, abs(side - other))
            result["platform_check"] = {
                "checked_windows": int(len(sample_idx)), "max_abs_diff": float(max_diff),
                "passed": bool(max_diff < 1e-5), "predictor_model": "FacePhys_Panel/fatigue.py Predictor",
            }
            if max_diff >= 1e-5:
                raise SystemExit("平台推理与训练端不一致，max_abs_diff=%g" % max_diff)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not args.no_save:
        out = resolve_path(args.out) if args.out else model_dir / "evaluation_metrics.json"
        save_json(out, result)
        print("已写入", out)


if __name__ == "__main__":
    main()
