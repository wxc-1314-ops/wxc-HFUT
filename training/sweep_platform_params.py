# -*- coding: utf-8 -*-
"""扫描平台后处理参数：阈值 × 连续确认秒数。

在验证集上选择工作点（state 0 报警率尽量低、state 10 检出率尽量高），
然后在测试集上报告同一个工作点的表现，避免直接在测试集上调参。
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / "training"
sys.path.insert(0, str(TRAINING))
sys.path.insert(0, str(ROOT / "FacePhys_Panel"))

from dataset import save_json  # noqa: E402
from fatigue import Predictor  # noqa: E402


def precompute_video(predictor, features, time_s, segment_id):
    """复刻平台窗口/缺失/2 秒刷新逻辑，返回逐帧模型分数（无效帧为 NaN）。"""
    size = predictor.size
    relax = predictor.relax_missing
    max_gap = predictor.max_gap
    max_missing = predictor.max_missing
    max_channel_missing = predictor.max_channel_missing

    n_frames = len(time_s)
    out_score = np.full(n_frames, np.nan, dtype=np.float32)
    window = deque(maxlen=size)
    missing_counts = deque(maxlen=size)
    last_phys_val = [None] * 5
    last_phys_t = [None] * 5
    current_seg = None
    previous_t = None
    last_score_t = -1e9
    last_pred_score = None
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
            score = float(predictor.score(window))
            last_score_t = t
            last_pred_score = score
            has_pred = True
        else:
            score = last_pred_score
        out_score[i] = score
    return out_score


def eval_params(times_all, scores_all, states_all, threshold, confirm_s):
    """对缓存分数按阈值+连续确认秒数统计视频级报警率。"""
    stats = {}
    for state in (0, 5, 10):
        idxs = [i for i, s in enumerate(states_all) if s == state]
        trig = 0
        fractions = []
        episodes_list = []
        for idx in idxs:
            t = times_all[idx]
            scores = scores_all[idx]
            pos_since = None
            triggered = False
            alarm_frames = 0
            episodes = 0
            in_episode = False
            for ti, si in zip(t, scores):
                if not np.isfinite(si):
                    pos_since = None
                    in_episode = False
                    continue
                if si > threshold:
                    if pos_since is None:
                        pos_since = float(ti)
                    if float(ti) - pos_since >= confirm_s:
                        if not in_episode:
                            episodes += 1
                            in_episode = True
                        alarm_frames += 1
                        triggered = True
                    else:
                        in_episode = False
                else:
                    pos_since = None
                    in_episode = False
            trig += int(triggered)
            fractions.append(alarm_frames / max(1, len(t)))
            episodes_list.append(episodes)
        n = len(idxs)
        stats[str(state)] = {
            "videos": n,
            "alarm_videos": trig,
            "alarm_rate": float(trig / n) if n else None,
            "mean_alarm_fraction": float(np.mean(fractions)) if fractions else None,
            "mean_episodes": float(np.mean(episodes_list)) if episodes_list else None,
        }
    return stats


def load_split_videos(features_dir, split_subjects):
    out = []
    for jp in sorted((features_dir / "videos").glob("*.json")):
        try:
            rec = json.loads(jp.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        if rec.get("completed") is True and str(rec.get("subject_id")) in split_subjects:
            out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser(description="扫描平台阈值×连续确认秒数")
    ap.add_argument("--model-dir", default=str(TRAINING / "runs" / "ten64_300_no5_sqi04_conservative"))
    ap.add_argument("--features-dir", default=str(TRAINING / "extracted_features_sqi04"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--thresholds", default="0.45:0.90:0.025")
    ap.add_argument("--confirms", default="3,5,8,10,15,20,30")
    ap.add_argument("--max-val-fpr", type=float, default=0.20,
                    help="验证集 state0 报警率约束，默认 <= 0.20")
    args = ap.parse_args()

    start, stop, step = [float(x) for x in args.thresholds.split(":")]
    thresholds = np.arange(start, stop + 1e-9, step)
    confirms = [float(x) for x in args.confirms.split(",")]

    model_dir = Path(args.model_dir)
    features_dir = Path(args.features_dir)
    tcfg = json.loads((model_dir / "training_config.json").read_text(encoding="utf-8-sig"))
    predictor = Predictor(model_dir / "fatigue_model.json")

    cached = {}
    for split in ("val", "test"):
        subjects = set(str(x) for x in tcfg["split"]["subjects"][split])
        records = load_split_videos(features_dir, subjects)
        times_all, scores_all, states_all, metas = [], [], [], []
        for rec in records:
            data = np.load(features_dir / "videos" / rec["array_file"], allow_pickle=True)
            times_all.append(data["time_s"].astype(float))
            scores_all.append(precompute_video(predictor, data["features"], data["time_s"], data["segment_id"]))
            states_all.append(int(rec["state_label"]))
            metas.append({"video_id": rec["video_id"], "subject_id": str(rec.get("subject_id")),
                          "state_label": int(rec["state_label"]), "source_rel": rec.get("source_rel")})
        cached[split] = (times_all, scores_all, states_all, metas)
        print("%s: 视频=%d（state0=%d state5=%d state10=%d）" % (
            split, len(records), sum(1 for s in states_all if s == 0),
            sum(1 for s in states_all if s == 5), sum(1 for s in states_all if s == 10)), flush=True)

    grid = []
    for th in thresholds:
        for cf in confirms:
            t_v, s_v, st_v, _ = cached["val"]
            val = eval_params(t_v, s_v, st_v, float(th), cf)
            r0 = val["0"]["alarm_rate"] or 0.0
            r10 = val["10"]["alarm_rate"] or 0.0
            j = r10 - r0
            grid.append({"threshold": round(float(th), 3), "confirm_seconds": cf,
                         "val_state0_alarm_rate": r0, "val_state5_alarm_rate": val["5"]["alarm_rate"],
                         "val_state10_alarm_rate": r10, "val_youden": j, "val": val})
    feasible = [g for g in grid if g["val_state0_alarm_rate"] <= args.max_val_fpr + 1e-12]
    if feasible:
        feasible.sort(key=lambda g: (g["val_state10_alarm_rate"], -g["val_state0_alarm_rate"]), reverse=True)
        pick = feasible[0]
        pick_reason = "满足验证集 state0 报警率<=%.2f，且 state10 检出率最高" % args.max_val_fpr
    else:
        grid.sort(key=lambda g: (g["val_youden"], -g["val_state0_alarm_rate"]), reverse=True)
        pick = grid[0]
        pick_reason = "无满足约束组合，取验证集 Youden J=TPR10-FPR0 最高"
    t_t, s_t, st_t, _ = cached["test"]
    pick_test = eval_params(t_t, s_t, st_t, pick["threshold"], pick["confirm_seconds"])

    # 同时报告当前线上参数 0.5 / 3s 作为对照
    base_val = eval_params(*cached["val"][:3], 0.5, 3.0)
    base_test = eval_params(*cached["test"][:3], 0.5, 3.0)

    summary = {
        "model_dir": str(model_dir),
        "grid_size": len(grid),
        "max_val_fpr": args.max_val_fpr,
        "selected": pick,
        "selected_reason": pick_reason,
        "selected_test": pick_test,
        "baseline_0.5_3s": {"val": base_val, "test": base_test},
        "grid": grid,
    }
    out = Path(args.out) if args.out else model_dir / "platform_param_sweep.json"
    save_json(out, summary)

    print("\n当前参数 0.5 / 3s：")
    print("  val :", json.dumps(base_val, ensure_ascii=False))
    print("  test:", json.dumps(base_test, ensure_ascii=False))
    print("\n选中参数：threshold=%.3f, confirm=%gs（%s）" % (
        pick["threshold"], pick["confirm_seconds"], pick_reason))
    print("  val :", json.dumps(pick["val"], ensure_ascii=False))
    print("  test:", json.dumps(pick_test, ensure_ascii=False))
    print("结果已保存:", out)


if __name__ == "__main__":
    main()