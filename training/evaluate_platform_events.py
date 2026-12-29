# -*- coding: utf-8 -*-
"""按平台实时判定逻辑统计测试集事件级指标。

复刻 FacePhys_Panel/fatigue.py 的 Fusion：
- 维护 300 帧滑动窗口（行为缺失重置窗口，生理短缺口 15s 内沿用上一有效值）
- 每 2 秒以内复用上次模型分数，超过 2 秒重新推理
- 连续 score>0.5 达到 3 秒才由“疑似疲劳”升级为“疲劳”报警
在测试集受试者的完整逐帧序列上跑一遍，统计视频级报警率。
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

from dataset import load_config, save_json  # noqa: E402
from fatigue import Predictor, FATIGUE_THRESHOLD, FATIGUE_CONFIRM_SECONDS  # noqa: E402


def simulate_video(predictor, features, time_s, segment_id):
    """按 Fusion.append 的逐帧逻辑模拟一个视频，返回是否触发报警及统计。"""
    size = predictor.size
    relax = predictor.relax_missing
    max_gap = predictor.max_gap
    max_missing = predictor.max_missing
    max_channel_missing = predictor.max_channel_missing

    window = deque(maxlen=size)
    missing_counts = deque(maxlen=size)
    last_phys_val = [None] * 5
    last_phys_t = [None] * 5
    current_seg = None
    previous_t = None
    last_score_t = -1e9
    last_pred_score = None
    has_pred = False
    pos_since = None
    alarm = False
    triggered = False
    first_alarm_t = None
    alarm_frames = 0
    suspicious_frames = 0
    alarm_episodes = 0
    in_alarm_episode = False
    total_frames = len(time_s)
    pred_count = 0

    def reset_window(clear_phys=False):
        nonlocal window, missing_counts, last_score_t, pos_since, alarm
        window.clear()
        missing_counts.clear()
        last_score_t = -1e9
        pos_since = None
        alarm = False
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

    for i in range(total_frames):
        t = float(time_s[i])
        seg = int(segment_id[i])
        row = features[i]
        raw = [float(v) if np.isfinite(v) else None for v in row]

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

        missing = any(v is None for v in vals)
        if missing:
            reset_window(clear_phys=True)
            continue

        window.append(tuple(vals))
        if relax:
            missing_counts.append(tuple(1 if x else 0 for x in phys_missing))
        else:
            missing_counts.append((0, 0, 0, 0, 0))

        if len(window) < size:
            continue
        if not window_missing_ok():
            reset_window(clear_phys=False)
            continue

        fresh = not (t - last_score_t < 2.0 and has_pred)
        if fresh:
            score = float(predictor.score(window))
            last_score_t = t
            last_pred_score = score
            has_pred = True
            pred_count += 1
        else:
            score = last_pred_score

        if score > FATIGUE_THRESHOLD:
            if pos_since is None:
                pos_since = t
            elapsed = t - pos_since
            positive = elapsed >= FATIGUE_CONFIRM_SECONDS
            alarm = positive
            if positive:
                suspicious_frames += 1
                alarm_frames += 1
                if not in_alarm_episode:
                    in_alarm_episode = True
                    alarm_episodes += 1
                if not triggered:
                    triggered = True
                    first_alarm_t = t
            else:
                suspicious_frames += 1
                in_alarm_episode = False
        else:
            pos_since = None
            alarm = False
            in_alarm_episode = False

    return {
        "total_frames": int(total_frames),
        "pred_count": int(pred_count),
        "triggered": bool(triggered),
        "first_alarm_t": float(first_alarm_t) if first_alarm_t is not None else None,
        "alarm_frames": int(alarm_frames),
        "alarm_episodes": int(alarm_episodes),
        "alarm_fraction": float(alarm_frames / total_frames) if total_frames else 0.0,
        "suspicious_fraction": float(suspicious_frames / total_frames) if total_frames else 0.0,
    }


def main():
    ap = argparse.ArgumentParser(description="按平台 3 秒确认逻辑统计测试集报警率")
    ap.add_argument("--model-dir", default=str(TRAINING / "runs" / "ten64_300_no5_sqi04_conservative"))
    ap.add_argument("--features-dir", default=str(TRAINING / "extracted_features_sqi04"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    model_dir = Path(args.model_dir)
    features_dir = Path(args.features_dir)
    tcfg = json.loads((model_dir / "training_config.json").read_text(encoding="utf-8-sig"))
    test_subjects = set(str(x) for x in tcfg["split"]["subjects"][args.split])
    print("测试受试者(%d): %s" % (len(test_subjects), sorted(test_subjects, key=lambda s: int(s))))
    predictor = Predictor(model_dir / "fatigue_model.json")
    print("模型: %s；窗口=%d；SQI 缺失策略=%s（max_gap=%.1fs, max_missing=%.2f, max_channel=%.2f）" % (
        predictor.file.name, predictor.size, "relax" if predictor.relax_missing else "strict",
        predictor.max_gap, predictor.max_missing, predictor.max_channel_missing))

    records = []
    for jp in sorted((features_dir / "videos").glob("*.json")):
        try:
            rec = json.loads(jp.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        if rec.get("completed") is True and str(rec.get("subject_id")) in test_subjects:
            records.append(rec)

    print("测试视频数: %d" % len(records))
    rows = []
    for rec in records:
        vid = rec["video_id"]
        state = int(rec["state_label"])
        npz_path = features_dir / "videos" / rec["array_file"]
        data = np.load(npz_path, allow_pickle=True)
        features = data["features"]
        time_s = data["time_s"]
        segment_id = data["segment_id"]
        result = simulate_video(predictor, features, time_s, segment_id)
        result.update({"video_id": vid, "subject_id": str(rec.get("subject_id")),
                       "state_label": state, "source_rel": rec.get("source_rel")})
        rows.append(result)
        print("  %-35s state=%-2d frames=%-5d pred=%-3d alarm=%-5s first_t=%s" % (
            rec.get("source_rel", vid), state, result["total_frames"], result["pred_count"],
            str(result["triggered"]), ("%.1fs" % result["first_alarm_t"]) if result["first_alarm_t"] is not None else "-"))

    by_state = {}
    for state in (0, 5, 10):
        subset = [r for r in rows if r["state_label"] == state]
        n = len(subset)
        trig = sum(1 for r in subset if r["triggered"])
        by_state[str(state)] = {
            "videos": n,
            "alarm_videos": trig,
            "alarm_rate": float(trig / n) if n else None,
            "mean_alarm_fraction": float(np.mean([r["alarm_fraction"] for r in subset])) if subset else None,
            "mean_suspicious_fraction": float(np.mean([r["suspicious_fraction"] for r in subset])) if subset else None,
            "mean_alarm_episodes": float(np.mean([r["alarm_episodes"] for r in subset])) if subset else None,
            "total_alarm_episodes": int(sum(r["alarm_episodes"] for r in subset)),
        }
    summary = {
        "model_dir": str(model_dir),
        "features_dir": str(features_dir),
        "split": args.split,
        "platform_rule": {
            "window_frames": predictor.size,
            "threshold": FATIGUE_THRESHOLD,
            "confirm_seconds": FATIGUE_CONFIRM_SECONDS,
            "inference_refresh_seconds": 2.0,
        },
        "by_state": by_state,
        "videos": rows,
    }
    out = Path(args.out) if args.out else model_dir / "platform_event_metrics.json"
    save_json(out, summary)
    print("\n===== 平台 3 秒确认规则下的视频级报警率 =====")
    for state, info in by_state.items():
        print("state %-2s: %d/%d 个视频触发报警，报警率=%s，平均报警时长占比=%s" % (
            state, info["alarm_videos"], info["videos"],
            ("%.2f%%" % (100 * info["alarm_rate"])) if info["alarm_rate"] is not None else "-",
            ("%.4f" % info["mean_alarm_fraction"]) if info["mean_alarm_fraction"] is not None else "-"))
    print("结果已保存:", out)


if __name__ == "__main__":
    main()