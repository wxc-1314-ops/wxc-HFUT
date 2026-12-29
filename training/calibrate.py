# -*- coding: utf-8 -*-
"""按验证集校准输出偏置，使平台固定阈值 0.5 对应验证集最优 F1 工作点。

平台 FacePhys_Panel/fatigue.py 固定使用 score > 0.5。这里先比较训练好的
原始 logit 在不同阈值下的 F1，取验证集 F1 最大的阈值 t*，再把偏置
    delta = -log(t* / (1 - t*))
加到模型最后一层全连接层的 bias 上：
    sigmoid(logit + delta) > 0.5  <=>  logit > log(t* / (1 - t*))
这样不修改平台代码，也不需要改变模型结构。

校准和评估都使用任务原始标签：0/5 -> 非疲劳，10 -> 疲劳（包含 state 5），
即使训练阶段为降低标签噪声排除了 state 5，阈值校准仍会把 state 5 的误报计入。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np
import torch
from torch import nn

from dataset import (
    FEATURE_COLUMNS, ROOT, load_config, save_json, load_windows,
    normalize_windows, binary_metrics, platform_model_class,
)

EVAL_LABELS = {"non_fatigue_states": [0, 5], "fatigue_states": [10], "exclude_states": []}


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


def predict(model, X, batch_size=32):
    probs = []
    with torch.inference_mode():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[i:i + batch_size])
            probs.append(torch.sigmoid(model(xb).squeeze(-1)).numpy())
    return np.concatenate(probs) if probs else np.empty(0)


def best_f1_threshold(labels, probs, states, max_alert_fpr=None, lo=0.05, hi=0.95, step=0.005):
    """返回满足约束的验证集 F1 最优阈值；约束为 state 0 误报率不超过 max_alert_fpr。"""
    best = None
    alert = np.asarray(states) == 0
    for th in np.arange(lo, hi + 1e-12, step):
        if max_alert_fpr is not None and alert.any():
            alert_fpr = float((np.asarray(probs)[alert] > th).mean())
            if alert_fpr > max_alert_fpr + 1e-12:
                continue
        metrics = binary_metrics(labels, probs, float(th))
        if best is None or metrics["f1"] > best[0]:
            best = (metrics["f1"], float(th))
    if best is None:
        raise SystemExit("没有阈值满足 max_alert_fpr=%r 的约束" % (max_alert_fpr,))
    return best[1], best[0]


def main():
    parser = argparse.ArgumentParser(description="校准 LSTM-MHA 输出偏置并生成可部署模型目录")
    parser.add_argument("--config", default=str(ROOT / "training" / "config.json"))
    parser.add_argument("--run-dir", default=str(ROOT / "training" / "runs" / "ten64_300_no5"))
    parser.add_argument("--out", default=str(ROOT / "training" / "runs" / "ten64_300_no5_calibrated"))
    parser.add_argument("--max-alert-fpr", type=float, default=None,
                        help="可选：限制验证集 state 0(Alert) 误报率上限，再在该约束下最大化 F1")
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    run_dir = Path(args.run_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_cfg = json.loads((run_dir / "training_config.json").read_text(encoding="utf-8-sig"))
    model_cfg = json.loads((run_dir / "fatigue_model.json").read_text(encoding="utf-8-sig"))

    frames = int(model_cfg["frames"])
    stride = int(train_cfg.get("window_stride", frames))
    bundle = load_windows(
        train_cfg.get("extract_dir", str(ROOT / "training" / "extracted_features")),
        frames, stride, EVAL_LABELS, cfg.get("missing_values"),
    )
    X = normalize_windows(bundle["windows"])
    y = bundle["labels"]
    subjects = np.asarray([str(s) for s in bundle["subjects"]], dtype=object)
    states = np.asarray([int(info["state_label"]) for info in bundle["window_info"]], dtype=int)
    split_subjects = {k: set(v) for k, v in train_cfg["split"]["subjects"].items()}
    masks = {k: np.asarray([s in names for s in subjects], dtype=bool)
             for k, names in split_subjects.items()}

    ModelClass = platform_model_class()
    model = ModelClass(10, lstm_units=64, attention_heads=4, dropout_rate=0.3)
    state = load_state_dict(run_dir / model_cfg["weights"])
    model.load_state_dict(state, strict=True)
    model.eval()
    val_mask = masks["val"]
    test_mask = masks["test"]
    val_probs = predict(model, X[val_mask])
    val_states = states[val_mask]
    if args.max_alert_fpr is not None and not (0 <= args.max_alert_fpr <= 1):
        raise SystemExit("--max-alert-fpr 必须在 0 到 1 之间")
    val_threshold, val_f1 = best_f1_threshold(
        y[val_mask], val_probs, val_states, max_alert_fpr=args.max_alert_fpr)
    val_alert_mask = val_states == 0
    val_alert_fpr = (float((val_probs[val_alert_mask] > val_threshold).mean())
                     if val_alert_mask.any() else float("nan"))
    delta = -math.log(val_threshold / (1.0 - val_threshold))

    linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
    if not linears:
        raise SystemExit("模型中未找到最后一层全连接层")
    last = linears[-1]
    if last.bias is None:
        raise SystemExit("最后一层全连接层没有 bias，无法写入阈值偏移")
    old_bias = float(last.bias.detach().cpu().item())
    with torch.no_grad():
        last.bias.add_(delta)
    new_bias = float(last.bias.detach().cpu().item())

    # 保存校准后权重与模型配置
    weights_name = model_cfg["weights"]
    calibrated_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save(calibrated_state, out_dir / weights_name)
    model_cfg_out = dict(model_cfg)
    model_cfg_out["bias_calibration"] = {
        "validation_f1_threshold": val_threshold,
        "validation_f1_at_threshold": val_f1,
        "validation_alert_fpr_at_threshold": val_alert_fpr,
        "max_alert_fpr_constraint": args.max_alert_fpr,
        "logit_bias_shift": delta,
        "original_final_bias": old_bias,
        "calibrated_final_bias": new_bias,
        "note": "平台仍按 score>0.5 判疲劳；偏置已并入最后一层 Linear.bias",
    }
    save_json(out_dir / "fatigue_model.json", model_cfg_out)
    for name in ("training_config.json", "training_metrics.json"):
        src = run_dir / name
        if src.is_file():
            shutil.copy2(src, out_dir / name)

    def report(split_name, mask):
        p = predict(model, X[mask])
        metrics = binary_metrics(y[mask], p, 0.5)
        subset = mask & (states != 5)
        sub_metrics = binary_metrics(y[subset], predict(model, X[subset]), 0.5)
        by_state = {}
        for st in (0, 5, 10):
            ms = mask & (states == st)
            if ms.sum():
                ps = predict(model, X[ms])
                by_state[str(st)] = {
                    "windows": int(ms.sum()),
                    "pred_positive_rate": float((ps > 0.5).mean()),
                    "mean_score": float(ps.mean()),
                }
        return {"all_states_metrics": metrics, "alert_vs_drowsy_metrics": sub_metrics, "by_state": by_state}

    calib_report = {
        "run_dir": str(run_dir),
        "out_dir": str(out_dir),
        "frames": frames,
        "window_stride": stride,
        "evaluation_label_mapping": EVAL_LABELS,
        "bias_calibration": model_cfg_out["bias_calibration"],
        "validation": report("val", val_mask),
        "test": report("test", test_mask),
        "weights_sha256": sha256_file(out_dir / weights_name),
    }
    save_json(out_dir / "calibration_report.json", calib_report)
    print(json.dumps(calib_report, ensure_ascii=False, indent=2))
    print("校准模型输出目录:", out_dir)


if __name__ == "__main__":
    main()