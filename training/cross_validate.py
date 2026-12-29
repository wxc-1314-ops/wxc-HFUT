# -*- coding: utf-8 -*-
"""受试者级 5 折交叉验证：逐折训练、保存每折模型，并汇总折外指标。

固定折划分：按受试者分组（同一受试者的所有视频/窗口只在一个折中）。
每折：1 折作为 test，1 折作为 val（早停用），其余 3 折作为 train。
每折训练结束后，用该折模型对 test 受试者的全部窗口（含 state 5）推理，
便于按完整标签（0/5 非疲劳，10 疲劳）统计折外指标和清醒误报率。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from dataset import (
    ROOT, load_config, save_json, load_windows, normalize_windows,
    binary_metrics, platform_model_class,
)

EVAL_LABELS = {"non_fatigue_states": [0, 5], "fatigue_states": [10], "exclude_states": []}


def balanced_folds(subjects, bundle, k):
    """按受试者窗口总数从大到小轮流分配到 k 折，尽量让各折窗口数均衡。"""
    subjects = sorted(set(str(s) for s in subjects), key=lambda x: int(x))
    totals = {}
    for s in subjects:
        totals[s] = int(np.sum(bundle["subjects"] == s)) if len(bundle["subjects"]) else 0
    order = sorted(subjects, key=lambda s: (-totals.get(s, 0), int(s)))
    folds = [[] for _ in range(k)]
    for i, s in enumerate(order):
        folds[i % k].append(s)
    return [sorted(f, key=lambda x: int(x)) for f in folds]


def load_state(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("model_state_dict", "state_dict"):
        if isinstance(state, dict) and key in state:
            state = state[key]
            break
    return state


def main():
    parser = argparse.ArgumentParser(description="300 帧 LSTM-MHA 受试者级 5 折交叉验证")
    parser.add_argument("--config", default=str(ROOT / "training" / "config.json"))
    parser.add_argument("--out", default=str(ROOT / "training" / "runs" / "cv300_no5"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    data_dir = cfg.get("extract_dir", "training/extracted_features")
    if not Path(data_dir).is_absolute():
        data_dir = str(ROOT / data_dir)
    frames = int(cfg.get("frames", 300))
    stride = int(cfg.get("window_stride", 300))

    train_bundle = load_windows(data_dir, frames, stride, cfg.get("labels"), cfg.get("missing_values"))
    eval_bundle = load_windows(data_dir, frames, stride, EVAL_LABELS, cfg.get("missing_values"))
    X_eval = normalize_windows(eval_bundle["windows"])
    y_eval = eval_bundle["labels"]
    subj_eval = np.asarray([str(s) for s in eval_bundle["subjects"]], dtype=object)
    states = np.asarray([int(info["state_label"]) for info in eval_bundle["window_info"]], dtype=int)

    folds = balanced_folds(train_bundle["subjects"], train_bundle, args.folds)
    print("折数=%d；各折受试者=%s" % (args.folds, [len(f) for f in folds]), flush=True)
    save_json(out_root / "folds.json", {"folds": folds, "eval_labels": EVAL_LABELS})

    oof_prob = np.full(len(y_eval), np.nan, dtype=np.float64)
    fold_names = [f"fold{i + 1}" for i in range(args.folds)]
    fold_results = []
    ModelClass = platform_model_class()

    for k, test_names in enumerate(folds):
        val_names = folds[(k + 1) % args.folds]
        train_names = []
        for j, f in enumerate(folds):
            if j not in (k, (k + 1) % args.folds):
                train_names.extend(f)
        split = {
            "train": sorted(train_names, key=lambda x: int(x)),
            "val": sorted(val_names, key=lambda x: int(x)),
            "test": sorted(test_names, key=lambda x: int(x)),
        }
        fold_dir = out_root / fold_names[k]
        fold_dir.mkdir(parents=True, exist_ok=True)
        split_file = fold_dir / "split.json"
        save_json(split_file, split)
        log_file = fold_dir / "train.log"
        cmd = [sys.executable, "-u", str(ROOT / "training" / "train.py"),
               "--config", str(Path(args.config).resolve()),
               "--out", str(fold_dir),
               "--split-file", str(split_file)]
        if args.epochs is not None:
            cmd += ["--epochs", str(args.epochs)]
        if args.patience is not None:
            cmd += ["--patience", str(args.patience)]
        print("\n[%s] train=%d val=%d test=%d，开始训练 ..." % (
            fold_names[k], len(split["train"]), len(split["val"]), len(split["test"])), flush=True)
        started = time.time()
        with log_file.open("w", encoding="utf-8") as handle:
            proc = subprocess.run(cmd, cwd=str(ROOT), stdout=handle, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            tail = "\n".join(log_file.read_text(encoding="utf-8", errors="replace").splitlines()[-20:])
            raise SystemExit("第 %s 折训练失败，日志末尾:\n%s" % (fold_names[k], tail))

        model = ModelClass(10, lstm_units=64, attention_heads=4, dropout_rate=0.3)
        model.load_state_dict(load_state(fold_dir / "lstm_mha_ten.pt"), strict=True)
        model.eval()
        test_mask = np.asarray([s in set(test_names) for s in subj_eval], dtype=bool)
        idx = np.flatnonzero(test_mask)
        probs = []
        with torch.inference_mode():
            for i in range(0, len(idx), 32):
                xb = torch.from_numpy(X_eval[idx[i:i + 32]])
                probs.append(torch.sigmoid(model(xb).squeeze(-1)).numpy())
        probs = np.concatenate(probs) if probs else np.empty(0)
        oof_prob[idx] = probs
        metrics = binary_metrics(y_eval[idx], probs, 0.5)
        s0 = states[idx] == 0
        s5 = states[idx] == 5
        s10 = states[idx] == 10
        res = {
            "fold": fold_names[k],
            "subjects": split,
            "windows_all": int(len(idx)),
            "metrics_all_states": metrics,
            "state0_pred_positive_rate": float((probs[s0] > 0.5).mean()) if s0.any() else None,
            "state5_pred_positive_rate": float((probs[s5] > 0.5).mean()) if s5.any() else None,
            "state10_recall": float((probs[s10] > 0.5).mean()) if s10.any() else None,
            "elapsed_seconds": round(time.time() - started, 2),
        }
        fold_results.append(res)
        print("[%s] 完成：AUC=%.4f  F1=%.4f  Recall=%.4f  state0_FPR=%.4f" % (
            fold_names[k], metrics["auc"], metrics["f1"], metrics["recall"],
            res["state0_pred_positive_rate"] or 0.0), flush=True)

    valid = np.isfinite(oof_prob)
    y = y_eval[valid]
    p = oof_prob[valid]
    st = states[valid]
    oof_all = binary_metrics(y, p, 0.5)
    best = None
    for th in np.arange(0.05, 0.95 + 1e-12, 0.005):
        if st.shape and (st == 0).any():
            fpr0 = float((p[st == 0] > th).mean())
            if fpr0 > 0.10 + 1e-12:
                continue
        mt = binary_metrics(y, p, float(th))
        if best is None or mt["f1"] > best[0]:
            best = (mt["f1"], float(th), mt)
    oof_cal = best[2] if best else None
    state_report = {}
    for state in (0, 5, 10):
        m = st == state
        if m.any():
            state_report[str(state)] = {
                "windows": int(m.sum()),
                "pred_positive_rate": float((p[m] > 0.5).mean()),
                "mean_score": float(p[m].mean()),
            }
    summary = {
        "folds": fold_results,
        "oof_windows": int(valid.sum()),
        "oof_all_states_at_0.5": oof_all,
        "oof_best_threshold_with_alert_fpr_le_0.10": best[1] if best else None,
        "oof_metrics_at_calibrated_threshold": oof_cal,
        "oof_by_state_at_0.5": state_report,
    }
    save_json(out_root / "cv_metrics.json", summary)
    np.savez(out_root / "oof_predictions.npz", prob=oof_prob, labels=y_eval,
             states=states, subjects=subj_eval)
    print("\n===== 5 折汇总 =====", flush=True)
    for r in fold_results:
        print("%s: AUC=%.4f F1=%.4f Recall=%.4f state0_FPR=%.4f" % (
            r["fold"], r["metrics_all_states"]["auc"], r["metrics_all_states"]["f1"],
            r["metrics_all_states"]["recall"], r["state0_pred_positive_rate"] or 0.0), flush=True)
    print("OOF(0.5):", json.dumps(oof_all, ensure_ascii=False), flush=True)
    if best:
        print("OOF 约束阈值=%.3f（state0 FPR<=10%%）:" % best[1],
              json.dumps(oof_cal, ensure_ascii=False), flush=True)
    print("结果目录:", out_root, flush=True)


if __name__ == "__main__":
    main()