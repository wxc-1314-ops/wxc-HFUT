# -*- coding: utf-8 -*-
"""按平台视频级报警率约束校准模型偏置。

与 calibrate.py 的窗口级 FPR 约束不同，本脚本直接复刻平台实时逻辑：
300 帧窗口 + 每 2 秒推理 + 连续 score>0.45 达到 5 秒确认报警。
在验证集上扫描最终层 bias 偏移，使 state 0 触发报警的视频数不超过
--max-state0-alarm-videos（默认 2 个），并优先保留 state 10 检出率。
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from collections import deque
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / "training"
sys.path.insert(0, str(TRAINING))
sys.path.insert(0, str(ROOT / "FacePhys_Panel"))

from dataset import save_json, platform_model_class  # noqa: E402
from fatigue import Predictor  # noqa: E402


def logit_of(predictor, window):
    x = np.asarray(window, dtype=float)[:, predictor.order]
    span = np.ptp(x, axis=0)
    span[span < 10 * np.finfo(float).eps] = 1
    x = ((x - x.min(0)) / span).astype("float32")
    with predictor.torch.inference_mode():
        out = predictor.model(predictor.torch.from_numpy(x[None])).squeeze().item()
    return float(out)


def precompute_logits(predictor, features, time_s, segment_id):
    size = predictor.size
    relax = predictor.relax_missing
    max_gap = predictor.max_gap
    max_missing = predictor.max_missing
    max_channel_missing = predictor.max_channel_missing

    n_frames = len(time_s)
    out_logit = np.full(n_frames, np.nan, dtype=np.float32)
    window = deque(maxlen=size)
    missing_counts = deque(maxlen=size)
    last_phys_val = [None] * 5
    last_phys_t = [None] * 5
    current_seg = None
    previous_t = None
    last_score_t = -1e9
    last_logit = None
    has_pred = False

    def reset_window(clear_phys=False):
        nonlocal last_score_t
        window.clear()
        missing_counts.clear()
        last_score_t = -1e9
        if clear_phys:
            for j in range(5):
                last_phys_val[j] = None
                last_phys_t[j] = None

    def window_missing_ok():
        if not relax:
            return True
        n = len(window)
        if n == 0:
            return False
        counts = np.asarray(missing_counts, dtype=float)
        total_missing = float(counts.sum()) / (n * 10.0)
        channel_missing = counts.mean(axis=0)
        return (total_missing <= max_missing + 1e-12
                and bool(np.all(channel_missing <= max_channel_missing + 1e-12)))

    for i in range(n_frames):
        t = float(time_s[i])
        seg = int(segment_id[i])
        raw = [float(v) if np.isfinite(v) else None for v in features[i]]
        if seg != current_seg or (previous_t is not None and t - previous_t > 0.6):
            reset_window(clear_phys=True)
        previous_t = t
        current_seg = seg

        if relax:
            vals = list(raw)
            flags = [False] * 5
            for j in range(5):
                v = raw[5 + j]
                if v is None:
                    flags[j] = True
                    lv = last_phys_val[j]
                    lt = last_phys_t[j]
                    if lv is not None and lt is not None and (t - lt) <= max_gap + 1e-9:
                        vals[5 + j] = float(lv)
                    else:
                        vals[5 + j] = None
                else:
                    last_phys_val[j] = v
                    last_phys_t[j] = t
            phys_missing = tuple(flags)
        else:
            vals = raw
            phys_missing = (False,) * 5

        if any(v is None for v in vals):
            reset_window(clear_phys=True)
            continue
        window.append(tuple(vals))
        if relax:
            missing_counts.append(tuple(1 if x else 0 for x in phys_missing))
        else:
            missing_counts.append((0, 0, 0, 0, 0))
        if len(window) < size or not window_missing_ok():
            if len(window) >= size:
                last_score_t = -1e9
            continue

        fresh = not (t - last_score_t < 2.0 and has_pred)
        if fresh:
            value = logit_of(predictor, window)
            last_score_t = t
            last_logit = value
            has_pred = True
        else:
            value = last_logit
        out_logit[i] = value
    return out_logit


def video_alarm_stats(times_all, logits_all, states_all, threshold, confirm_seconds):
    threshold_logit = math.log(threshold / (1.0 - threshold))
    stats = {}
    per_video = []
    for state in (0, 5, 10):
        idxs = [i for i, s in enumerate(states_all) if s == state]
        trig = 0
        fractions = []
        for idx in idxs:
            times = times_all[idx]
            logits = logits_all[idx]
            valid = np.isfinite(logits)
            above = valid & (logits > threshold_logit)
            triggered = False
            alarm_frames = 0
            if above.any():
                padded = np.concatenate(([False], above, [False]))
                diff = np.diff(padded.astype(np.int8))
                starts = np.flatnonzero(diff == 1)
                ends = np.flatnonzero(diff == -1)
                for s, e in zip(starts, ends):
                    if float(times[e - 1] - times[s]) >= confirm_seconds:
                        triggered = True
                        # 统计从达到确认时刻起的报警帧数
                        confirmed_at = times[s] + confirm_seconds
                        mask = (times[s:e] >= confirmed_at)
                        alarm_frames += int(mask.sum())
            trig += int(triggered)
            fractions.append(alarm_frames / max(1, len(times)))
            per_video.append({"video_index": int(idx), "state": int(state), "triggered": bool(triggered)})
        n = len(idxs)
        stats[str(state)] = {
            "videos": n,
            "alarm_videos": int(trig),
            "alarm_rate": float(trig / n) if n else None,
            "mean_alarm_fraction": float(np.mean(fractions)) if fractions else None,
        }
    return stats, per_video


def load_split_cache(predictor, model_dir, features_dir, split):
    tcfg = json.loads((model_dir / "training_config.json").read_text(encoding="utf-8-sig"))
    subjects = set(str(x) for x in tcfg["split"]["subjects"][split])
    times_all, logits_all, states_all, metas = [], [], [], []
    for jp in sorted((features_dir / "videos").glob("*.json")):
        try:
            rec = json.loads(jp.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        if rec.get("completed") is not True or str(rec.get("subject_id")) not in subjects:
            continue
        data = np.load(features_dir / "videos" / rec["array_file"], allow_pickle=True)
        times_all.append(data["time_s"].astype(float))
        logits_all.append(precompute_logits(predictor, data["features"], data["time_s"], data["segment_id"]))
        states_all.append(int(rec["state_label"]))
        metas.append({"video_id": rec["video_id"], "subject_id": str(rec.get("subject_id")),
                      "source_rel": rec.get("source_rel"), "state_label": int(rec["state_label"])})
    return times_all, logits_all, states_all, metas


def main():
    ap = argparse.ArgumentParser(description="按视频级报警率约束校准偏置")
    ap.add_argument("--run-dir", default=str(TRAINING / "runs" / "ten64_300_no5_sqi04_hardFP2"))
    ap.add_argument("--features-dir", default=str(TRAINING / "extracted_features_sqi04"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--threshold", type=float, default=0.45)
    ap.add_argument("--confirm-seconds", type=float, default=5.0)
    ap.add_argument("--max-state0-alarm-videos", type=int, default=2)
    ap.add_argument("--delta-min", type=float, default=-4.0)
    ap.add_argument("--delta-max", type=float, default=2.0)
    ap.add_argument("--delta-step", type=float, default=0.05)
    args = ap.parse_args()

    model_dir = Path(args.run_dir)
    features_dir = Path(args.features_dir)
    out_dir = Path(args.out) if args.out else model_dir.with_name(model_dir.name + "_video_calibrated")
    out_dir.mkdir(parents=True, exist_ok=True)
    predictor = Predictor(model_dir / "fatigue_model.json")
    print("加载原始权重: %s（threshold=%.2f, confirm=%.1fs）" % (
        model_dir, args.threshold, args.confirm_seconds), flush=True)

    val_t, val_l, val_s, val_m = load_split_cache(predictor, model_dir, features_dir, "val")
    test_t, test_l, test_s, test_m = load_split_cache(predictor, model_dir, features_dir, "test")
    print("val 视频=%d，test 视频=%d；开始扫描 bias 偏移..." % (len(val_s), len(test_s)), flush=True)

    deltas = np.arange(args.delta_min, args.delta_max + 1e-9, args.delta_step)
    # 对缓存 logits 加 delta 等价于修改最终层 bias；按视频级指标扫描
    def apply_delta(logits_all, delta):
        return [np.where(np.isfinite(x), x + delta, np.nan).astype(np.float32) for x in logits_all]

    grid = []
    for delta in deltas:
        v_stats, _ = video_alarm_stats(val_t, apply_delta(val_l, float(delta)), val_s,
                                       args.threshold, args.confirm_seconds)
        s0 = v_stats["0"]["alarm_videos"]
        s10 = v_stats["10"]["alarm_videos"]
        grid.append({"delta": round(float(delta), 3), "val": v_stats,
                     "val_state0_alarm_videos": int(s0), "val_state10_alarm_videos": int(s10)})

    feasible = [g for g in grid if g["val_state0_alarm_videos"] <= args.max_state0_alarm_videos]
    if feasible:
        feasible.sort(key=lambda g: (g["val_state10_alarm_videos"], -g["val_state0_alarm_videos"],
                                     abs(g["delta"])), reverse=True)
        pick = feasible[0]
        reason = "满足验证集 state0 报警视频数<=%d，且 state10 检出视频数最多" % args.max_state0_alarm_videos
    else:
        grid.sort(key=lambda g: (g["val_state10_alarm_videos"] - g["val_state0_alarm_videos"],
                                 -g["val_state0_alarm_videos"]), reverse=True)
        pick = grid[0]
        reason = "没有组合满足 state0 视频数约束，取验证集 TPR10-FPR0 最高"
    delta = pick["delta"]
    test_stats, _ = video_alarm_stats(test_t, apply_delta(test_l, delta), test_s,
                                      args.threshold, args.confirm_seconds)
    test_per_video = []
    for i, meta in enumerate(test_m):
        times = test_t[i]
        logits = apply_delta([test_l[i]], delta)[0]
        st, _ = video_alarm_stats([times], [logits], [test_s[i]], args.threshold, args.confirm_seconds)
        test_per_video.append({"state": test_s[i], "triggered": bool(st[str(test_s[i])]["alarm_videos"])})

    # 将选中的 delta 写入最终层 bias，并输出平台可加载的权重和配置
    raw_weights = model_dir / "lstm_mha_ten.pt"
    state = torch.load(raw_weights, map_location="cpu", weights_only=True)
    for key in ("model_state_dict", "state_dict"):
        if isinstance(state, dict) and key in state:
            state = state[key]
            break
    state = {k: v.clone() if torch.is_tensor(v) else copy.deepcopy(v) for k, v in state.items()}
    if "fc2.bias" not in state:
        raise SystemExit("权重中没有 fc2.bias，无法校准偏置")
    original_bias = float(state["fc2.bias"].item())
    state["fc2.bias"] = state["fc2.bias"] + float(delta)
    torch.save(state, out_dir / "lstm_mha_ten.pt")

    model_cfg = json.loads((model_dir / "fatigue_model.json").read_text(encoding="utf-8-sig"))
    model_cfg["bias_calibration"] = {
        "method": "video_level_platform_events",
        "threshold": args.threshold,
        "confirm_seconds": args.confirm_seconds,
        "max_state0_alarm_videos": args.max_state0_alarm_videos,
        "validation_state0_alarm_videos": pick["val_state0_alarm_videos"],
        "validation_state10_alarm_videos": pick["val_state10_alarm_videos"],
        "logit_bias_shift": float(delta),
        "original_final_bias": original_bias,
        "calibrated_final_bias": original_bias + float(delta),
        "note": "bias 已并入最后一层 Linear.bias；按平台同款视频级报警率约束选择",
    }
    save_json(out_dir / "fatigue_model.json", model_cfg)
    for name in ("training_config.json", "training_metrics.json"):
        src = model_dir / name
        if src.is_file():
            (out_dir / name).write_text(src.read_text(encoding="utf-8-sig"), encoding="utf-8")

    report = {
        "run_dir": str(model_dir),
        "out_dir": str(out_dir),
        "platform_rule": {"threshold": args.threshold, "confirm_seconds": args.confirm_seconds,
                          "window_frames": predictor.size, "inference_refresh_seconds": 2.0},
        "max_state0_alarm_videos": args.max_state0_alarm_videos,
        "selected": {"delta": delta, **pick, "reason": reason},
        "test": {"stats": test_stats, "videos": test_m, "per_video": test_per_video},
        "grid": grid,
    }
    save_json(out_dir / "video_event_calibration_report.json", report)
    print("\n选中 bias 偏移 delta=%.3f（%s）" % (delta, reason), flush=True)
    print("val :", json.dumps(pick["val"], ensure_ascii=False), flush=True)
    print("test:", json.dumps(test_stats, ensure_ascii=False), flush=True)
    print("权重已写入:", out_dir / "lstm_mha_ten.pt", flush=True)
    print("配置已写入:", out_dir / "fatigue_model.json", flush=True)


if __name__ == "__main__":
    main()