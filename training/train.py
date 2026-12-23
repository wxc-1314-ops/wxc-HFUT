# -*- coding: utf-8 -*-
"""Subject-independent training of the original 64-unit LSTM-MHA (10 channels).

* Network definition is imported from POS_D2_Panel12.23/lstm_mha_ten.py (same
  class the platform's Predictor loads); it is never duplicated here.
* Only complete 900-frame windows produced by extract_features.py are used;
  normalisation is per-window, per-column MinMax exactly as the platform.
* Best weights are selected on the validation split and written as a plain
  state_dict (lstm_mha_ten.pt) compatible with the platform Predictor.
* No test-set information is used for model selection or normalisation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from dataset import (
    FEATURE_COLUMNS, MODEL_SPEC, PLATFORM_DIR, ROOT, DEFAULT_FRAMES, DEFAULT_STRIDE,
    resolve_path, load_config, save_json, load_windows, split_masks, normalize_windows,
    binary_metrics, platform_model_class,
)


def build_args():
    parser = argparse.ArgumentParser(description="训练 POS_D2_Panel12.23 十维 LSTM-MHA 疲劳模型")
    parser.add_argument("--config", default=str(ROOT / "training" / "config.json"), help="训练配置（复制 config.example.json 为 config.json 后修改）")
    parser.add_argument("--data-dir", default=None, help="extract_features.py 输出目录；默认取 config.extract_dir")
    parser.add_argument("--out", default=None, help="模型输出目录；默认 training/runs/<时间戳>")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None, choices=[None, "auto", "cpu", "cuda"])
    parser.add_argument("--selection", default=None, choices=[None, "val_auc", "val_loss", "val_accuracy"])
    return parser.parse_args()


def validate_model_config(cfg):
    model_cfg = cfg.get("model", {}) or {}
    for key, expected in MODEL_SPEC.items():
        if key == "fc":
            continue
        if key in model_cfg and model_cfg[key] != expected:
            raise ValueError("模型结构必须保持原始 64 单元/4 头/0.3 dropout/单向 LSTM，"
                             "平台 Predictor 无法重建被修改的结构：%s=%r (应为 %r)" % (key, model_cfg[key], expected))
    training_cfg = cfg.get("training", {}) or {}
    threshold = float(training_cfg.get("threshold", 0.5))
    if abs(threshold - 0.5) > 1e-12:
        raise ValueError("平台固定按 score>0.5 判疲劳，训练阈值必须为 0.5")
    return threshold


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def evaluate_loader(model, loader, device, threshold):
    model.eval()
    probs, labels = [], []
    total_loss = 0.0
    criterion = nn.BCEWithLogitsLoss()
    with torch.inference_mode():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb).squeeze(-1)
            total_loss += float(criterion(logits, yb).item()) * len(yb)
            probs.append(torch.sigmoid(logits).cpu().numpy())
            labels.append(yb.cpu().numpy())
    probs = np.concatenate(probs) if probs else np.empty(0)
    labels = np.concatenate(labels) if labels else np.empty(0)
    loss = total_loss / max(1, len(labels))
    return loss, binary_metrics(labels, probs, threshold), probs, labels


def main():
    args = build_args()
    config_path = Path(args.config)
    if not config_path.is_file():
        raise SystemExit("找不到训练配置 %s。请先复制 training/config.example.json 为 training/config.json 并填写路径。" % config_path)
    cfg = load_config(config_path)
    threshold = validate_model_config(cfg)
    training_cfg = cfg.get("training", {}) or {}
    data_dir = resolve_path(args.data_dir or cfg.get("extract_dir", "training/extracted_features"))
    frames = int(cfg.get("frames", DEFAULT_FRAMES))
    stride = int(cfg.get("window_stride", DEFAULT_STRIDE))
    seed = int(args.seed if args.seed is not None else training_cfg.get("seed", 42))
    epochs = int(args.epochs if args.epochs is not None else training_cfg.get("epochs", 80))
    batch_size = int(args.batch_size if args.batch_size is not None else training_cfg.get("batch_size", 32))
    lr = float(args.lr if args.lr is not None else training_cfg.get("learning_rate", 0.001))
    selection = args.selection or training_cfg.get("selection", "val_auc")
    device_arg = args.device or training_cfg.get("device", "auto")
    if epochs < 1 or batch_size < 1 or lr <= 0:
        raise SystemExit("epochs/batch_size 必须为正，learning_rate 必须大于 0")
    device = torch.device("cuda" if device_arg == "auto" and torch.cuda.is_available() else
                          "cpu" if device_arg == "auto" else device_arg)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    bundle = load_windows(data_dir, frames, stride, cfg.get("labels"))
    if bundle["stats"]["videos_used"] == 0:
        raise SystemExit("在 %s 中没有找到可用的提取结果。请先运行 training/extract_features.py。" % data_dir)
    masks, split = split_masks(bundle["subjects"], cfg.get("split"))
    labels = bundle["labels"]
    if masks["train"].sum() == 0:
        raise SystemExit("训练集没有任何窗口，请检查数据划分和有效窗口总数。")
    if masks["val"].sum() == 0:
        raise SystemExit("验证集没有任何窗口，请检查 split 配置或增加受试者数据。")
    if masks["test"].sum() == 0:
        raise SystemExit("测试集没有任何窗口，请检查 split 配置或增加受试者数据。")
    X = normalize_windows(bundle["windows"])
    X_tensor = torch.from_numpy(X)
    y_tensor = torch.from_numpy(labels)
    loaders = {}
    sizes = {}
    for key in ("train", "val", "test"):
        mask = masks[key]
        numpy_idx = np.flatnonzero(mask)
        dataset = TensorDataset(X_tensor[numpy_idx], y_tensor[numpy_idx])
        generator = torch.Generator()
        generator.manual_seed(seed)
        loaders[key] = DataLoader(dataset, batch_size=min(batch_size, len(numpy_idx)),
                                  shuffle=(key == "train"), generator=generator, num_workers=0)
        sizes[key] = int(len(numpy_idx))

    ModelClass = platform_model_class()
    model = ModelClass(10, lstm_units=64, attention_heads=4, dropout_rate=0.3).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    out_dir = resolve_path(args.out) if args.out else ROOT / "training" / "runs" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("训练窗口: train=%d val=%d test=%d；受试者划分: train=%d val=%d test=%d；设备: %s" % (
        sizes["train"], sizes["val"], sizes["test"], len(split["subjects"]["train"]),
        len(split["subjects"]["val"]), len(split["subjects"]["test"]), device))
    print("标签统计: 总正例=%d 总负例=%d；筛选统计: %s" % (
        int(np.sum(labels[masks["train"] | masks["val"] | masks["test"]] == 1)),
        int(np.sum(labels[masks["train"] | masks["val"] | masks["test"]] == 0)), bundle["stats"]))

    history = []
    best_score = -float("inf")
    best_state = None
    best_epoch = 0
    best_val_metrics = None
    best_val_loss = None
    started = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        probs, ys = [], []
        for xb, yb in loaders["train"]:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb).squeeze(-1)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(yb)
            probs.append(torch.sigmoid(logits.detach()).cpu().numpy())
            ys.append(yb.detach().cpu().numpy())
        train_loss = running_loss / max(1, sizes["train"])
        probs = np.concatenate(probs); ys = np.concatenate(ys)
        train_metrics = binary_metrics(ys, probs, threshold)
        val_loss, val_metrics, val_probs, val_ys = evaluate_loader(model, loaders["val"], device, threshold)
        if selection == "val_auc":
            score = val_metrics["auc"] if np.isfinite(val_metrics["auc"]) else -val_loss
        elif selection == "val_accuracy":
            score = val_metrics["accuracy"]
        else:
            score = -val_loss
        if best_state is None or score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_metrics = deepcopy(val_metrics)
            best_val_loss = val_loss
        history.append({
            "epoch": epoch, "train_loss": train_loss, "train_metrics": train_metrics,
            "val_loss": val_loss, "val_metrics": val_metrics,
            "val_auc_probs_sample_count": int(len(val_probs)),
        })
        print("Epoch %d/%d  train_loss=%.4f  train_f1=%.4f  val_loss=%.4f  val_auc=%s  val_f1=%.4f" % (
            epoch, epochs, train_loss, train_metrics["f1"], val_loss,
            ("nan" if not np.isfinite(val_metrics["auc"]) else "%.4f" % val_metrics["auc"]),
            val_metrics["f1"]), flush=True)

    # Reload best state into a fresh instance for test-set evaluation.
    eval_model = ModelClass(10, lstm_units=64, attention_heads=4, dropout_rate=0.3).to(device)
    eval_model.load_state_dict(best_state, strict=True)
    test_loss, test_metrics, _, _ = evaluate_loader(eval_model, loaders["test"], device, threshold)
    val_loss_check, val_metrics_check, _, _ = evaluate_loader(eval_model, loaders["val"], device, threshold)

    weights_path = out_dir / "lstm_mha_ten.pt"
    torch.save(best_state, weights_path)
    weight_sha = sha256_file(weights_path)
    model_config = {
        "weights": "lstm_mha_ten.pt",
        "columns": FEATURE_COLUMNS,
        "frames": frames,
        "positive": "疲劳",
        "normalization": "window_minmax",
    }
    save_json(out_dir / "fatigue_model.json", model_config)
    platform_model_file = PLATFORM_DIR / "lstm_mha_ten.py"
    training_config = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "this_is_formal_training": True,
        "extract_dir": str(data_dir),
        "frames": frames,
        "window_stride": stride,
        "feature_columns": FEATURE_COLUMNS,
        "label_cfg": cfg.get("labels", {}),
        "label_mapping": bundle["label_mapping"],
        "excluded_states": bundle["excluded_states"],
        "split": {"cfg": cfg.get("split", {}), "seed": split["seed"],
                  "subjects": {k: sorted(v) for k, v in split["subjects"].items()},
                  "sizes": split["sizes"], "window_counts": sizes,
                  "subject_split_note": "按受试者划分；同一受试者的所有视频/窗口只进入一个划分"},
        "model": dict(MODEL_SPEC, file="POS_D2_Panel12.23/lstm_mha_ten.py",
                      file_sha256=sha256_file(platform_model_file),
                      sigmoid="在平台推理/评估时施于模型原始 logit 一次；训练损失为 BCEWithLogitsLoss"),
        "normalization": "window_minmax (per-window per-column MinMax; span<10*eps 时 span=1)",
        "missing_value_handling": "仅使用 900 个连续完整帧窗口（十维全有限、同一面部片段、相邻帧间隔<=0.6s）；缺失帧清空窗口，不填零、不前向填充、不跨片段、不伪造",
        "sampling": "每个源视频帧一行；不重采样到 15 Hz；不同源帧率下 900 帧对应时长不同（12.5fps=72s，15fps=60s，30fps=30s）",
        "training": {"epochs": epochs, "batch_size": batch_size, "learning_rate": lr, "seed": seed,
                     "device": str(device), "threshold": threshold, "selection": selection,
                     "optimizer": "Adam", "loss": "BCEWithLogitsLoss",
                     "early_stopping": False},
        "dataset_stats": bundle["stats"],
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "torch": torch.__version__},
    }
    save_json(out_dir / "training_config.json", training_config)
    metrics = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "best_epoch": best_epoch,
        "selection": selection,
        "best_validation_score": best_score,
        "best_validation_loss": best_val_loss,
        "best_validation_metrics": best_val_metrics,
        "validation_metrics_recomputed": val_metrics_check,
        "test_loss": test_loss,
        "test_metrics": test_metrics,
        "weight_sha256": weight_sha,
        "window_counts": sizes,
        "history": history,
        "elapsed_seconds": round(time.time() - started, 2),
        "warning": "这是用实际提取特征正式训练得到的模型（非随机初始化模型）；请仅将本目录生成的权重与 fatigue_model.json 接入平台。",
    }
    save_json(out_dir / "training_metrics.json", metrics)
    print("最佳 epoch=%d；验证集指标: %s" % (best_epoch, json.dumps(best_val_metrics, ensure_ascii=False)))
    print("测试集指标: %s" % json.dumps(test_metrics, ensure_ascii=False))
    print("权重: %s  SHA-256=%s" % (weights_path, weight_sha))
    print("输出目录: %s" % out_dir)


if __name__ == "__main__":
    main()
