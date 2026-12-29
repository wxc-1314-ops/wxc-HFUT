# -*- coding: utf-8 -*-
"""按受试者独立训练十维 LSTM-MHA 疲劳模型（支持分批/断点续训）。

参考硕士论文《基于视频面部特征和生理特征的非接触式疲劳检测》的训练思路：
  * 标签：UTA-RLDD 0(Alert)/5(Low Vigilant) -> 非疲劳 0，10(Drowsy) -> 疲劳 1
  * 样本：300 帧不重叠窗口，标签继承原视频；窗口内逐通道 MinMax 归一化
  * 划分：按受试者划分 train/val/test，同一受试者的所有视频只进入一个划分
  * 模型：FacePhys_Panel/lstm_mha_ten.py 的 FatigueDetectionModel
          （单层 LSTM 64 -> 4 头多头自注意力 -> Dropout 0.3 -> FC 64->32->1）
  * 训练：BCEWithLogitsLoss（auto pos_weight 处理类别不平衡）+ AdamW + 早停
  * 指标：Accuracy / Precision / Recall / F1 / AUC，阈值固定 0.5

分批次训练：
  * 每个 epoch 用 DataLoader 按 batch_size 小批量前向/反向传播，打印批次进度
  * 可用 --accum-steps 做梯度累积（等效更大 batch）
  * 每个 epoch 保存 checkpoint_last.pt；中断后加 --resume 继续
  * 支持 --init-weights 从上一批数据训练出的权重继续微调（增量训练）
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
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
    parser = argparse.ArgumentParser(description="训练 FacePhys_Panel 十维 LSTM-MHA 疲劳模型（分批训练）")
    parser.add_argument("--config", default=str(ROOT / "training" / "config.json"),
                        help="训练配置（默认 training/config.json）")
    parser.add_argument("--data-dir", default=None, help="extract_features.py 输出目录；默认取 config.extract_dir")
    parser.add_argument("--out", default=None, help="模型输出目录；默认 training/runs/<时间戳>")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None, help="DataLoader 小批量大小（默认 32）")
    parser.add_argument("--accum-steps", type=int, default=None, help="梯度累积步数（默认 1）")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--pos-weight", default=None, help="auto / none / 正数；默认取 config.training.pos_weight")
    parser.add_argument("--neg-weight", default=None,
                        help="state 0 负样本权重（>1 加大对清醒误报的惩罚）")
    parser.add_argument("--hard-neg-gamma", default=None,
                        help="清醒难例权重系数：负样本权重额外加 gamma * prob^2")
    parser.add_argument("--neg-margin", default=None,
                        help="清醒样本 logit 软约束边界，默认 0（对应概率 0.5）")
    parser.add_argument("--neg-margin-weight", default=None,
                        help="清醒样本 logit 超过 margin 的平方惩罚权重，0 表示关闭")
    parser.add_argument("--max-fp-per-zero-video", type=int, default=None,
                        help="每个 state 0 视频允许的高分窗口配额，默认取 config.training.max_fp_per_zero_video（2）")
    parser.add_argument("--zero-video-constraint-weight", type=float, default=None,
                        help="state 0 视频超出允许误报配额窗口的额外惩罚权重")
    parser.add_argument("--patience", type=int, default=None, help="早停耐心轮数；默认取 config.training.early_stopping_patience")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None, choices=[None, "auto", "cpu", "cuda"])
    parser.add_argument("--selection", default=None, choices=[None, "val_auc", "val_loss", "val_accuracy", "val_f1"])
    parser.add_argument("--log-every", type=int, default=10, help="每多少个 batch 打印一次进度")
    parser.add_argument("--resume", default=None, help="checkpoint 路径，或填 auto 从 <out>/checkpoint_last.pt 恢复")
    parser.add_argument("--init-weights", default=None, help="从已有权重（state_dict）初始化，做增量/微调训练")
    parser.add_argument("--split-file", default=None,
                        help="可选：JSON 文件指定 train/val/test 受试者列表，用于交叉验证固定折划分")
    return parser.parse_args()


def validate_model_config(cfg):
    model_cfg = cfg.get("model", {}) or {}
    for key, expected in MODEL_SPEC.items():
        if key == "fc":
            continue
        if key in model_cfg and model_cfg[key] != expected:
            raise ValueError(
                "模型结构必须保持 FacePhys_Panel/lstm_mha_ten.py 的 64 单元/4 头/0.3 dropout/单向 LSTM，"
                "否则平台 Predictor 无法加载：%s=%r (应为 %r)" % (key, model_cfg[key], expected)
            )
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


def choose_valid_split(subjects, labels, split_cfg):
    """按受试者划分，并确保 train/val/test 均含正负样本（否则尝试后续 seed）。"""
    base_seed = int((split_cfg or {}).get("seed", 42))
    last_masks = None
    last_split = None
    for offset in range(200):
        cfg = dict(split_cfg or {})
        cfg["seed"] = base_seed + offset
        masks, split = split_masks(subjects, cfg)
        last_masks, last_split = masks, split
        ok = True
        for key in ("train", "val", "test"):
            m = masks[key]
            if int(m.sum()) == 0:
                ok = False
                break
            y = labels[m]
            if not np.any(y == 1) or not np.any(y == 0):
                ok = False
                break
        if ok:
            return masks, split
    raise SystemExit(
        "按当前受试者划分比例，找不到 train/val/test 都同时包含正负样本的划分；"
        "请增加有效窗口或调整 split 比例/划分种子。最后一次划分窗口数: %s" % {
            k: int(v.sum()) for k, v in last_masks.items()
        }
    )


def training_loss(logits, targets, pos_weight_value, neg_weight, hard_neg_gamma,
                  neg_margin, neg_margin_weight, sample_weights=None):
    """BCE + 清醒负类加权 + 高概率负样本难例加权 + state0 视频误报配额约束。"""
    pos_w = torch.tensor([pos_weight_value], dtype=logits.dtype, device=logits.device)
    bce = nn.functional.binary_cross_entropy_with_logits(
        logits, targets, pos_weight=pos_w, reduction="none")
    neg = targets < 0.5
    with torch.no_grad():
        probs = torch.sigmoid(logits)
        weights = torch.ones_like(targets)
        if neg_weight != 1.0 or hard_neg_gamma > 0:
            weights[neg] = neg_weight + hard_neg_gamma * probs[neg].pow(2)
        if sample_weights is not None:
            weights = weights * sample_weights
    loss = (bce * weights).sum() / weights.sum().clamp_min(1e-8)
    if neg_margin_weight > 0 and bool(neg.any()):
        penalty = torch.relu(logits[neg] - neg_margin).pow(2).mean()
        loss = loss + neg_margin_weight * penalty
    return loss


def zero_video_constraint_weights(model, X_tensor, y_tensor, video_ids, train_idx,
                                  device, max_fp, penalty_weight, batch=128):
    """每个 state 0 视频最多放行 max_fp 个高分窗口，其余窗口额外加权惩罚。

    依据上一轮模型在训练集上的概率，对每个 state 0 视频只保留分数最高的
    max_fp 个窗口不额外加权，其余 state 0 窗口乘上 (1 + penalty_weight)，
    从而在优化中把“每个清醒视频最多误报 2 次”作为视频级硬约束。
    """
    base_weights = np.ones(len(train_idx), dtype=np.float32)
    if max_fp < 0 or penalty_weight <= 0 or len(train_idx) == 0:
        return base_weights
    model.eval()
    probs = []
    with torch.inference_mode():
        for i in range(0, len(train_idx), batch):
            idx = train_idx[i:i + batch]
            xb = X_tensor[idx].to(device)
            probs.append(torch.sigmoid(model(xb).squeeze(-1)).cpu().numpy())
    probs = np.concatenate(probs) if probs else np.empty(0)
    train_labels = y_tensor[train_idx].numpy()
    train_vids = np.asarray([str(video_ids[i]) for i in train_idx], dtype=object)
    neg_mask = train_labels < 0.5
    for vid in np.unique(train_vids[neg_mask]):
        idx = np.flatnonzero(neg_mask & (train_vids == vid))
        if len(idx) <= max_fp:
            continue
        order = idx[np.argsort(-probs[idx])]
        extra = order[max_fp:]
        base_weights[extra] = 1.0 + float(penalty_weight)
    return base_weights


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


def save_checkpoint(path, payload):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def main():
    args = build_args()
    config_path = Path(args.config)
    if not config_path.is_file():
        raise SystemExit("找不到训练配置 %s。请先检查 training/config.json。" % config_path)
    cfg = load_config(config_path)
    threshold = validate_model_config(cfg)
    training_cfg = cfg.get("training", {}) or {}
    data_dir = resolve_path(args.data_dir or cfg.get("extract_dir", "training/extracted_features"))
    frames = int(cfg.get("frames", DEFAULT_FRAMES))
    stride = int(cfg.get("window_stride", DEFAULT_STRIDE))
    seed = int(args.seed if args.seed is not None else training_cfg.get("seed", 42))
    epochs = int(args.epochs if args.epochs is not None else training_cfg.get("epochs", 80))
    batch_size = int(args.batch_size if args.batch_size is not None else training_cfg.get("batch_size", 32))
    accum_steps = int(args.accum_steps if args.accum_steps is not None
                      else training_cfg.get("gradient_accumulation_steps", 1))
    lr = float(args.lr if args.lr is not None else training_cfg.get("learning_rate", 0.001))
    weight_decay = float(args.weight_decay if args.weight_decay is not None
                         else training_cfg.get("weight_decay", 0.0001))
    neg_weight = float(args.neg_weight if args.neg_weight is not None
                       else training_cfg.get("neg_weight", 1.0))
    hard_neg_gamma = float(args.hard_neg_gamma if args.hard_neg_gamma is not None
                           else training_cfg.get("hard_negative_gamma", 0.0))
    neg_margin = float(args.neg_margin if args.neg_margin is not None
                       else training_cfg.get("neg_margin", 0.0))
    neg_margin_weight = float(args.neg_margin_weight if args.neg_margin_weight is not None
                              else training_cfg.get("neg_margin_weight", 0.0))
    max_fp_per_zero_video = int(args.max_fp_per_zero_video if args.max_fp_per_zero_video is not None
                                else training_cfg.get("max_fp_per_zero_video", 2))
    zero_video_constraint_weight = float(
        args.zero_video_constraint_weight if args.zero_video_constraint_weight is not None
        else training_cfg.get("zero_video_constraint_weight", 3.0))
    if neg_weight <= 0 or hard_neg_gamma < 0 or neg_margin_weight < 0:
        raise SystemExit("neg_weight 必须>0，hard_neg_gamma/neg_margin_weight 必须>=0")
    if zero_video_constraint_weight < 0:
        raise SystemExit("zero_video_constraint_weight 不能为负")
    pos_weight_spec = args.pos_weight if args.pos_weight is not None else training_cfg.get("pos_weight", "auto")
    patience = int(args.patience if args.patience is not None
                   else training_cfg.get("early_stopping_patience", 12))
    min_delta = float(training_cfg.get("early_stopping_min_delta", 0.001))
    selection = args.selection or training_cfg.get("selection", "val_f1")
    device_arg = args.device or training_cfg.get("device", "auto")
    if epochs < 1 or batch_size < 1 or accum_steps < 1 or lr <= 0:
        raise SystemExit("epochs/batch_size/accum_steps 必须为正，learning_rate 必须大于 0")
    if weight_decay < 0 or patience < 1:
        raise SystemExit("weight_decay 不能为负，early_stopping_patience 必须为正")

    device = torch.device(
        "cuda" if device_arg == "auto" and torch.cuda.is_available() else
        "cpu" if device_arg == "auto" else device_arg
    )
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    print("读取特征窗口: %s" % data_dir, flush=True)
    bundle = load_windows(data_dir, frames, stride, cfg.get("labels"), cfg.get("missing_values"))
    if bundle["stats"]["videos_used"] == 0:
        raise SystemExit("在 %s 中没有找到可用的提取结果。请先运行 training/extract_features.py。" % data_dir)
    if args.split_file:
        split_path = Path(args.split_file)
        if not split_path.is_file():
            raise SystemExit("--split-file 不存在: %s" % split_path)
        spec = json.loads(split_path.read_text(encoding="utf-8-sig"))
        names = {k: set(str(x) for x in spec[k]) for k in ("train", "val", "test")}
        subj_arr = np.asarray([str(s) for s in bundle["subjects"]], dtype=object)
        masks = {k: np.asarray([s in names[k] for s in subj_arr], dtype=bool) for k in names}
        split = {"subjects": names, "sizes": {k: len(v) for k, v in names.items()}, "seed": None}
        for key in ("train", "val", "test"):
            if int(masks[key].sum()) == 0:
                raise SystemExit("--split-file 中 %s 没有窗口" % key)
            yy = bundle["labels"][masks[key]]
            if not np.any(yy == 1) or not np.any(yy == 0):
                raise SystemExit("--split-file 中 %s 不同时包含正负样本" % key)
    else:
        masks, split = choose_valid_split(bundle["subjects"], bundle["labels"], cfg.get("split"))
    labels = bundle["labels"]

    # 只保留参与训练的窗口，减少内存占用
    keep = masks["train"] | masks["val"] | masks["test"]
    windows = bundle["windows"][keep]
    labels = labels[keep]
    subjects_kept = bundle["subjects"][keep]
    video_ids = bundle["video_ids"][keep]
    masks = {k: masks[k][keep] for k in masks}

    print("有效窗口: 总 %d（其中 %d 个含短缺口插值，缺失策略=%s）；视频 %d/%d，无窗口视频 %d；受试者: train=%d val=%d test=%d" % (
        int(keep.sum()), int(bundle["stats"].get("windows_interpolated", 0)),
        bundle["stats"].get("missing_mode", "strict"),
        bundle["stats"]["videos_used"], bundle["stats"]["videos"],
        bundle["stats"]["videos_no_window"],
        len(split["subjects"]["train"]), len(split["subjects"]["val"]), len(split["subjects"]["test"])
    ), flush=True)
    print("窗口数: train=%d val=%d test=%d；正例=%d 负例=%d" % (
        int(masks["train"].sum()), int(masks["val"].sum()), int(masks["test"].sum()),
        int((labels == 1).sum()), int((labels == 0).sum())
    ), flush=True)

    X = normalize_windows(windows)
    del windows
    X_tensor = torch.from_numpy(X)
    y_tensor = torch.from_numpy(labels)
    loaders = {}
    sizes = {}
    for key in ("train", "val", "test"):
        idx = np.flatnonzero(masks[key])
        dataset = TensorDataset(X_tensor[idx], y_tensor[idx])
        generator = torch.Generator()
        generator.manual_seed(seed)
        loaders[key] = DataLoader(
            dataset, batch_size=min(batch_size, len(idx)),
            shuffle=(key == "train"), generator=generator, num_workers=0,
            pin_memory=False,
        )
        sizes[key] = int(len(idx))

    ModelClass = platform_model_class()
    model = ModelClass(10, lstm_units=64, attention_heads=4, dropout_rate=0.3).to(device)
    train_y = labels[masks["train"]]
    n_pos = int(np.sum(train_y == 1))
    n_neg = int(np.sum(train_y == 0))
    if str(pos_weight_spec).lower() == "auto":
        if n_pos == 0:
            raise SystemExit("训练集没有正样本，无法计算 pos_weight")
        pos_weight_value = float(n_neg) / max(1, n_pos)
    elif pos_weight_spec in (None, "", "none", "None", 1, 1.0, "1", "1.0"):
        pos_weight_value = 1.0
    else:
        pos_weight_value = float(pos_weight_spec)
    if not np.isfinite(pos_weight_value) or pos_weight_value <= 0:
        raise SystemExit("pos_weight 必须为正数或 auto")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    print("训练集正例=%d 负例=%d，pos_weight=%.4f，neg_weight=%.3f，hard_neg_gamma=%.3f，"
          "neg_margin_weight=%.3f（margin=%.3f），state0 每视频最多误报=%d（超额窗口权重+%.1f），"
          "weight_decay=%g，early_stopping_patience=%d，selection=%s" % (
              n_pos, n_neg, pos_weight_value, neg_weight, hard_neg_gamma,
              neg_margin_weight, neg_margin, max_fp_per_zero_video,
              zero_video_constraint_weight, weight_decay, patience, selection), flush=True)
    train_indices = np.flatnonzero(masks["train"])
    train_video_ids = video_ids
    # 先把 X/y 张量准备好；每个 epoch 根据上一轮模型概率重新计算 state0 视频配额权重
    X_train_tensor = X_tensor[train_indices]
    y_train_tensor = y_tensor[train_indices]

    out_dir = resolve_path(args.out) if args.out else (
        ROOT / "training" / "runs" / datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    start_epoch = 1
    history = []
    best_score = -float("inf")
    best_state = None
    best_epoch = 0
    best_val_metrics = None
    best_val_loss = None
    epochs_no_improve = 0
    stopped_early = False
    checkpoint_path = out_dir / "checkpoint_last.pt"

    # 可选：从上一批数据的模型权重继续训练（增量训练）
    if args.init_weights:
        init_path = Path(args.init_weights)
        if not init_path.is_file():
            raise SystemExit("--init-weights 文件不存在: %s" % init_path)
        state = torch.load(init_path, map_location="cpu", weights_only=True)
        for key in ("model_state_dict", "state_dict"):
            if isinstance(state, dict) and key in state:
                state = state[key]
                break
        model.load_state_dict(state, strict=True)
        print("已从初始权重初始化: %s" % init_path, flush=True)

    # 可选：断点续训
    resume_path = None
    if args.resume:
        resume_path = checkpoint_path if str(args.resume).lower() == "auto" else resolve_path(args.resume)
        if not resume_path.is_file():
            raise SystemExit("--resume 文件不存在: %s" % resume_path)
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        history = ckpt.get("history", [])
        best_score = float(ckpt.get("best_score", -float("inf")))
        best_epoch = int(ckpt.get("best_epoch", 0))
        best_state = ckpt.get("best_state")
        best_val_metrics = ckpt.get("best_val_metrics")
        best_val_loss = ckpt.get("best_val_loss")
        epochs_no_improve = int(ckpt.get("epochs_no_improve", 0))
        print("断点续训: 从 epoch %d 继续（已完成 %d 轮）" % (start_epoch, start_epoch - 1), flush=True)

    started = time.time()
    if start_epoch > epochs:
        print("已完成所有 %d 个 epoch，无需继续训练；将用最佳模型做评估。" % epochs, flush=True)

    for epoch in range(start_epoch, epochs + 1):
        # 每个 epoch 用上一轮模型在训练集上的概率，计算每个 state0 视频的误报配额权重
        sample_weights = zero_video_constraint_weights(
            model, X_tensor, y_tensor, train_video_ids, train_indices, device,
            max_fp_per_zero_video, zero_video_constraint_weight)
        train_dataset = TensorDataset(
            X_train_tensor, y_train_tensor,
            torch.from_numpy(sample_weights.astype(np.float32)))
        train_generator = torch.Generator()
        train_generator.manual_seed(seed + epoch)
        train_loader = DataLoader(
            train_dataset, batch_size=min(batch_size, len(train_indices)),
            shuffle=True, generator=train_generator, num_workers=0,
            pin_memory=False,
        )
        constrained_count = int(np.sum(sample_weights > 1.0))
        if max_fp_per_zero_video >= 0 and zero_video_constraint_weight > 0:
            print("Epoch %d 状态：state0 超配额窗口 %d 个获得额外惩罚权重" % (
                epoch, constrained_count), flush=True)
        model.train()
        running_loss = 0.0
        seen = 0
        optimizer.zero_grad()
        steps = len(train_loader)
        for step, (xb, yb, wb) in enumerate(train_loader, 1):
            xb, yb, wb = xb.to(device), yb.to(device), wb.to(device)
            logits = model(xb).squeeze(-1)
            raw_loss = training_loss(logits, yb, pos_weight_value, neg_weight,
                                     hard_neg_gamma, neg_margin, neg_margin_weight,
                                     sample_weights=wb)
            loss = raw_loss / accum_steps
            loss.backward()
            if step % accum_steps == 0 or step == steps:
                optimizer.step()
                optimizer.zero_grad()
            running_loss += float(raw_loss.item()) * len(yb)
            seen += len(yb)
            if args.log_every > 0 and (step % args.log_every == 0 or step == steps):
                print("  Epoch %d/%d  批次 %d/%d  batch_loss=%.4f" % (
                    epoch, epochs, step, steps, float(raw_loss.item())), flush=True)
        train_loss = running_loss / max(1, seen)
        val_loss, val_metrics, _, _ = evaluate_loader(model, loaders["val"], device, threshold)
        if selection == "val_auc":
            score = val_metrics["auc"] if np.isfinite(val_metrics["auc"]) else -val_loss
        elif selection == "val_accuracy":
            score = val_metrics["accuracy"]
        elif selection == "val_f1":
            score = val_metrics["f1"]
        else:
            score = -val_loss
        improved = best_state is None or score > best_score + min_delta
        if improved:
            best_score = score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_metrics = deepcopy(val_metrics)
            best_val_loss = val_loss
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
        history.append({
            "epoch": epoch, "train_loss": train_loss,
            "val_loss": val_loss, "val_metrics": val_metrics,
        })
        print("Epoch %d/%d  train_loss=%.4f  val_loss=%.4f  val_auc=%s  val_f1=%.4f  val_recall=%.4f%s" % (
            epoch, epochs, train_loss, val_loss,
            ("nan" if not np.isfinite(val_metrics["auc"]) else "%.4f" % val_metrics["auc"]),
            val_metrics["f1"], val_metrics["recall"], "  *best*" if improved else ""
        ), flush=True)
        save_checkpoint(checkpoint_path, {
            "epoch": epoch, "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(), "history": history,
            "best_score": best_score, "best_epoch": best_epoch, "best_state": best_state,
            "best_val_metrics": best_val_metrics, "best_val_loss": best_val_loss,
            "epochs_no_improve": epochs_no_improve, "pos_weight": pos_weight_value,
            "weight_decay": weight_decay, "selection": selection,
        })
        if epochs_no_improve >= patience:
            stopped_early = True
            print("早停：连续 %d 轮验证指标没有提升，停止于 epoch %d，最佳 epoch=%d" % (
                epochs_no_improve, epoch, best_epoch), flush=True)
            break

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_epoch = epochs
        best_val_metrics = {}
        best_val_loss = None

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
        "missing_policy": bundle.get("missing_policy", {}),
    }
    save_json(out_dir / "fatigue_model.json", model_config)
    platform_model_file = PLATFORM_DIR / "lstm_mha_ten.py"
    training_config = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "this_is_formal_training": True,
        "reference": "刘佳佳硕士论文《基于视频面部特征和生理特征的非接触式疲劳检测》训练思路",
        "extract_dir": str(data_dir),
        "frames": frames,
        "window_stride": stride,
        "feature_columns": FEATURE_COLUMNS,
        "label_cfg": cfg.get("labels", {}),
        "label_mapping": bundle["label_mapping"],
        "excluded_states": bundle["excluded_states"],
        "split": {
            "cfg": cfg.get("split", {}), "seed": split["seed"],
            "subjects": {k: sorted(v) for k, v in split["subjects"].items()},
            "sizes": split["sizes"], "window_counts": sizes,
            "subject_split_note": "按受试者划分；同一受试者的所有视频/窗口只进入一个划分",
        },
        "model": dict(MODEL_SPEC, file="FacePhys_Panel/lstm_mha_ten.py",
                      file_sha256=sha256_file(platform_model_file),
                      sigmoid="在平台推理/评估时施于模型原始 logit 一次；训练损失为 BCEWithLogitsLoss"),
        "normalization": "window_minmax (per-window per-column MinMax; span<10*eps 时 span=1)",
        "missing_value_handling": (
            "按 training/config.json 的 missing_values 策略构建 %d 帧窗口；要求同一面部片段、"
            "相邻帧间隔<=0.6s；bounded_interp 模式下行为五维必须完整，生理五维仅对连续片段内"
            "<=max_gap_seconds 的短缺口沿用上一有效值，并限制整窗/单通道原始缺失比例，不外推、不跨片段、不填零"
        ) % frames,
        "missing_policy": bundle.get("missing_policy", {}),
        "sampling": "每个源视频帧一行；不重采样到 15 Hz；不同源帧率下 %d 帧对应时长不同（12.5fps=%.1fs，15fps=%.1fs，30fps=%.1fs）" % (
            frames, frames / 12.5, frames / 15.0, frames / 30.0),
        "training": {
            "epochs": epochs, "batch_size": batch_size, "accum_steps": accum_steps,
            "learning_rate": lr, "weight_decay": weight_decay,
            "pos_weight": pos_weight_value, "pos_weight_spec": pos_weight_spec,
            "neg_weight": neg_weight, "hard_negative_gamma": hard_neg_gamma,
            "neg_margin": neg_margin, "neg_margin_weight": neg_margin_weight,
            "max_fp_per_zero_video": max_fp_per_zero_video,
            "zero_video_constraint_weight": zero_video_constraint_weight,
            "early_stopping": True, "early_stopping_patience": patience,
            "early_stopping_min_delta": min_delta, "stopped_early": stopped_early,
            "seed": seed, "device": str(device),
            "threshold": threshold, "selection": selection,
            "optimizer": "AdamW",
            "loss": "BCEWithLogitsLoss + state0 negative/hard-negative weighting + optional margin penalty",
            "checkpoint_resume": bool(args.resume),
            "init_weights": args.init_weights,
        },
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