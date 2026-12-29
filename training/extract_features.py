# -*- coding: utf-8 -*-
"""Batch ten-dimensional feature extraction with the 12.23 platform algorithms.

Uses, unchanged:
  * FacePhys_Panel/engine.py      (video/camera input, face ROI, D2 adapter)
  * FacePhys_Panel/behavior.py    (MediaPipe + P70 individual EAR threshold)
  * FacePhys_Panel/fatigue.py     (one row per frame; ten-value fusion)
  * POS_45/POS_D2/*                  (MRA-POS D2 physiology)

It writes one .npz + one .json per video under <out>/videos, plus index.csv and
errors.csv.  Labels and subject IDs live only in the JSON metadata / index.csv,
never inside the (frames, 10) feature array.  No training is started here.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np

from dataset import (
    FEATURE_COLUMNS, PLATFORM_DIR, ROOT, DEFAULT_FRAMES, DEFAULT_STRIDE,
    resolve_path, load_config, save_json, parse_video_metadata, discover_videos,
    safe_video_id, complete_blocks, window_starts,
)

CORE_DIR = ROOT / "POS_45" / "POS_D2"
for path in (str(PLATFORM_DIR), str(CORE_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

import engine  # noqa: E402  (imports POS_45/POS_D2 through engine.py)
from behavior import Behavior  # noqa: E402
from fatigue import Fusion, NAMES  # noqa: E402

if list(NAMES) != FEATURE_COLUMNS:
    raise RuntimeError("平台十维字段顺序与训练定义不一致: %r" % (NAMES,))

VIDEO_KEYS = ["video_id", "source_rel", "subject_id", "state_label", "clip", "fold", "fps", "frames",
              "duration_s", "behavior_locked", "ear_p70", "threshold", "valid_seconds",
              "complete_rows", "complete_row_fraction", "valid_windows", "valid_window_count",
              "valid_EAR", "valid_MAR", "valid_PERCLOS", "valid_Pitch", "valid_Roll",
              "valid_HR", "valid_AVNN", "valid_SDNN", "valid_RMSSD", "valid_LF_HF",
              "extraction_version"]
ERROR_KEYS = ["time", "video", "subject_id", "state_label", "error"]


def algorithm_version():
    """Stable version hash of the platform/core algorithm files (LF-normalised)."""
    files = [
        PLATFORM_DIR / "engine.py", PLATFORM_DIR / "behavior.py", PLATFORM_DIR / "fatigue.py",
        PLATFORM_DIR / "lstm_mha_ten.py",
        CORE_DIR / "d2.py", CORE_DIR / "beats.py", CORE_DIR / "prv.py", CORE_DIR / "video.py",
        CORE_DIR / "unsupervised_methods" / "utils.py",
    ]
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode("utf-8"))
        digest.update(hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest().encode("ascii"))
    return digest.hexdigest()


def _append_error(out_dir, meta, error):
    path = Path(out_dir) / "errors.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ERROR_KEYS)
        if new:
            writer.writeheader()
        writer.writerow({"time": datetime.now().isoformat(timespec="seconds"),
                         "video": meta.get("rel_path") or meta.get("path", ""),
                         "subject_id": meta.get("subject_id", ""),
                         "state_label": meta.get("state_label", ""),
                         "error": repr(error)})


def extract_video(video_path, rotation=None, limit_seconds=0):
    """Run the real platform pipeline headless on one video; return arrays and objects."""
    video_path = Path(video_path)
    stop, pause, speed = threading.Event(), threading.Event(), [0]
    tracker, fusion = Behavior(), Fusion()
    session = None
    with tracker:
        if limit_seconds and limit_seconds > 0:
            original_append = fusion.append

            def limited_append(tr, seg, t, _original=original_append, _stop=stop, _limit=float(limit_seconds)):
                _original(tr, seg, t)
                if t >= _limit:
                    _stop.set()

            fusion.append = limited_append
        try:
            session = engine.run(str(video_path), rotation, None, stop, pause, speed,
                                 behavior=tracker, fusion=fusion)
            tracker.finish(session.fps)
        except Exception:
            raise
    # ------------------------------------------------------------------
    # Convert Fusion rows ((frame, t, d2_end, *10 values)) to arrays.
    # ------------------------------------------------------------------
    rows = fusion.rows
    if len(rows) != len(session.frames):
        raise RuntimeError("融合行数 %d 与输入帧数 %d 不一致" % (len(rows), len(session.frames)))
    total = len(rows)
    features = np.full((total, 10), np.nan, dtype="float32")
    time_s = np.full(total, np.nan, dtype="float32")
    d2_end_s = np.full(total, np.nan, dtype="float32")
    segment_id = np.zeros(total, dtype="int32")
    for i, row in enumerate(rows):
        frame, t, d2_end, *values = row
        time_s[i] = float(t)
        if d2_end is not None and np.isfinite(d2_end):
            d2_end_s[i] = float(d2_end)
        for j, value in enumerate(values[:10]):
            if value is not None and np.isfinite(value):
                features[i, j] = float(value)
    for i, frame in enumerate(session.frames):
        segment_id[i] = int(frame[1]) if len(frame) > 1 else 0
    # Behaviour rows: Time,EAR,MAR,Pitch,Yaw,Roll,LeftEAR,RightEAR,CalibValid,Threshold,Closed,PERCLOS
    behavior = np.full((len(tracker.rows), 12), np.nan, dtype="float32")
    for i, row in enumerate(tracker.rows):
        for j, value in enumerate(row[:12]):
            if value is not None and np.isfinite(value):
                behavior[i, j] = float(value)
    return {
        "features": features, "time_s": time_s, "d2_end_s": d2_end_s,
        "segment_id": segment_id, "behavior": behavior,
    }, session, tracker, fusion


def summarize(meta, arrays, session, tracker, frames, stride, extract_dir, xlsx_path=None):
    features = arrays["features"]
    time_s = arrays["time_s"]
    segment_id = arrays["segment_id"]
    blocks = complete_blocks(features, time_s, segment_id)
    starts = window_starts(blocks, frames, stride)
    valid_fraction = [float(np.isfinite(features[:, i]).mean()) if len(features) else 0.0 for i in range(10)]
    complete = np.isfinite(features).all(axis=1)
    first_valid = {}
    for i, name in enumerate(FEATURE_COLUMNS):
        idx = np.flatnonzero(np.isfinite(features[:, i]))
        first_valid[name] = float(time_s[idx[0]]) if len(idx) else None
    meta.update({
        "schema": "pos-d2-ten-v1",
        "completed": True,
        "created": datetime.now().isoformat(timespec="seconds"),
        "feature_columns": FEATURE_COLUMNS,
        "frames": int(frames), "window_stride": int(stride),
        "fps": float(session.fps),
        "n_frames": int(len(features)),
        "duration_s": float(time_s[-1]) if len(time_s) else 0.0,
        "segment_count": int(len(session.segments)),
        "rotation_used": session.rotation,
        "input_warning": session.warning or "",
        "behavior": {
            "locked": bool(tracker.locked), "ear_p70": tracker.base, "threshold": tracker.cut,
            "valid_seconds": float(tracker.cover or 0.0), "rows": int(len(tracker.rows)),
            "columns": ["Time_s", "EAR", "MAR", "Pitch", "Yaw", "Roll", "LeftEAR", "RightEAR",
                        "CalibrationValid", "Threshold", "Closed", "PERCLOS_pct"],
        },
        "features": {
            "names": FEATURE_COLUMNS,
            "valid_fraction": dict(zip(FEATURE_COLUMNS, valid_fraction)),
            "valid_fraction_all": float(complete.mean()) if len(complete) else 0.0,
            "complete_rows": int(complete.sum()),
            "first_valid_time_s": first_valid,
            "complete_blocks": [[int(a), int(b)] for a, b in blocks],
            "complete_block_count": len(blocks),
            "valid_windows": int(len(starts)),
            "valid_window_starts": [int(x) for x in starts],
            "valid_window_count": int(len(starts)),
            "valid_window_seconds": float(len(starts) * frames / session.fps) if session.fps else None,
            "window_length_s": float(frames / session.fps) if session.fps else None,
        },
        "extraction_version": algorithm_version(),
        "notes": "One row per source video frame; no resampling to 15 Hz. Labels are metadata only. "
                 "Windows require 900 consecutive finite rows in one face segment with dt<=0.6 s, "
                 "matching FacePhys_Panel/fatigue.py.",
    })
    meta["valid_windows"] = int(len(starts))
    meta["valid_window_count"] = int(len(starts))
    return meta


def write_xlsx(path, arrays, meta):
    from openpyxl import Workbook
    book = Workbook(write_only=True)
    info = book.create_sheet("说明")
    info.append(["项目", "说明与数值"])
    for key in ("video_id", "source_rel", "subject_id", "state_label", "clip", "fold", "fps",
                "n_frames", "duration_s", "rotation_used", "extraction_version", "frames",
                "window_stride", "valid_windows", "window_length_s"):
        value = meta.get(key)
        if key in ("valid_windows", "window_length_s"):
            value = meta["features"].get(key if key == "valid_windows" else "window_length_s")
        info.append([key, value])
    info.append(["模型十维字段（严格顺序）", ", ".join(meta["feature_columns"])])
    info.append(["说明", "Frame 为源视频逐帧序号；Time_s 为视频时间；D2截止秒为当时最近已提交生理块的分析截止时间；缺失值留空。"])
    info.append(["行为标定", json.dumps(meta["behavior"], ensure_ascii=False)])
    info.append(["特征有效率", json.dumps(meta["features"]["valid_fraction"], ensure_ascii=False)])
    info.append(["首有效时间(s)", json.dumps(meta["features"]["first_valid_time_s"], ensure_ascii=False)])
    sheet = book.create_sheet("十维特征")
    sheet.freeze_panes = "D2"
    sheet.append(["Frame", "Time_s", "D2截止秒", *FEATURE_COLUMNS])
    arrays = arrays
    time_s, d2_end, features = arrays["time_s"], arrays["d2_end_s"], arrays["features"]
    def cell(value):
        return None if not np.isfinite(value) else float(value)
    for i in range(len(features)):
        sheet.append([i + 1, cell(time_s[i]), cell(d2_end[i]), *[cell(v) for v in features[i]]])
    sheet2 = book.create_sheet("行为辅助（非模型输入）")
    sheet2.append(["Frame", "Time_s", "EAR", "MAR", "Pitch", "Yaw", "Roll", "LeftEAR", "RightEAR",
                   "CalibrationValid", "Threshold", "Closed", "PERCLOS_pct"])
    behavior = arrays["behavior"]
    for i in range(len(behavior)):
        sheet2.append([i + 1, *[cell(v) for v in behavior[i]]])
    book.save(path)


def read_index_row(meta):
    feat = meta.get("features", {})
    valid = feat.get("valid_fraction", {})
    row = {
        "video_id": meta.get("video_id"), "source_rel": meta.get("source_rel"),
        "subject_id": meta.get("subject_id"), "state_label": meta.get("state_label"),
        "clip": meta.get("clip", ""), "fold": meta.get("fold", ""),
        "fps": meta.get("fps"), "frames": meta.get("n_frames"), "duration_s": meta.get("duration_s"),
        "behavior_locked": meta.get("behavior", {}).get("locked"),
        "ear_p70": meta.get("behavior", {}).get("ear_p70"),
        "threshold": meta.get("behavior", {}).get("threshold"),
        "valid_seconds": meta.get("behavior", {}).get("valid_seconds"),
        "complete_rows": feat.get("complete_rows"),
        "complete_row_fraction": feat.get("valid_fraction_all"),
        "valid_windows": feat.get("valid_windows"), "valid_window_count": feat.get("valid_window_count"),
        "extraction_version": meta.get("extraction_version"),
    }
    for i, name in enumerate(FEATURE_COLUMNS):
        row["valid_" + name] = valid.get(name)
    return row


def refresh_index(out_dir):
    videos = Path(out_dir) / "videos"
    rows = []
    if videos.is_dir():
        for path in sorted(videos.glob("*.json")):
            try:
                meta = json.loads(path.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError):
                continue
            if meta.get("completed") is True:
                rows.append(read_index_row(meta))
    path = Path(out_dir) / "index.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=VIDEO_KEYS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description="FacePhys_Panel 十维特征批量提取")
    parser.add_argument("--config", default=None, help="training/config.json；默认读取仓库根 training/config.json（若存在）")
    parser.add_argument("--dataset-root", default=None, help="UTA-RLDD 根目录（含 FoldX_partY/受试者/状态视频）")
    parser.add_argument("--video", default=None, help="单个视频模式（仅用于单视频提取/调试）")
    parser.add_argument("--subject-id", default=None, help="单视频模式：受试者编号")
    parser.add_argument("--state-label", type=int, choices=[0, 5, 10], default=None, help="单视频模式：状态标签 0/5/10")
    parser.add_argument("--out", default=None, help="输出目录；相对路径按仓库根目录解析")
    parser.add_argument("--frames", type=int, default=None, help="训练窗口帧数（默认 900）")
    parser.add_argument("--window-stride", type=int, default=None, help="窗口步长帧数（默认 900）")
    parser.add_argument("--rotation", default=None, help="auto（默认）或 0/90/180/270")
    parser.add_argument("--limit-seconds", type=float, default=0.0, help="仅用于短时调试：每种视频最多分析的秒数")
    parser.add_argument("--xlsx", action="store_true", help="同时为每段视频写十维特征 Excel（小规模/单视频推荐）")
    parser.add_argument("--force", action="store_true", help="覆盖已完成输出")
    parser.add_argument("--max-videos", type=int, default=0, help="仅处理前 N 个视频（调试）")
    parser.add_argument("--batch-size", type=int, default=0, help="分批次提取：每批视频数量（0=不分批）")
    parser.add_argument("--batch-index", type=int, default=1, help="分批次提取：处理第几批（从 1 开始）")
    args = parser.parse_args()

    config_path = args.config or (ROOT / "training" / "config.json")
    cfg = load_config(config_path) if Path(config_path).is_file() else {}
    out_dir = resolve_path(args.out or cfg.get("extract_dir", "training/extracted_features"))
    frames = int(args.frames or cfg.get("frames", DEFAULT_FRAMES))
    stride = int(args.window_stride or cfg.get("window_stride", DEFAULT_STRIDE))
    if frames < 1 or stride < 1:
        parser.error("frames / window_stride 必须为正整数")
    rotation = None
    rotation_arg = args.rotation if args.rotation is not None else cfg.get("rotation", "auto")
    if str(rotation_arg).lower() not in ("auto", "0", "90", "180", "270"):
        parser.error("rotation 仅支持 auto/0/90/180/270")
    if str(rotation_arg).lower() != "auto":
        rotation = int(rotation_arg)
    root_value = args.dataset_root or cfg.get("dataset_root")
    dataset_root = resolve_path(root_value) if root_value else None
    if not args.video and dataset_root is None:
        parser.error("缺少 --dataset-root 或 config 中的 dataset_root")
    videos = []
    skipped = []
    if args.video:
        video = Path(args.video).expanduser().resolve()
        if not video.is_file():
            parser.error("视频不存在: %s" % video)
        try:
            meta = parse_video_metadata(video, dataset_root if dataset_root else None)
        except ValueError:
            meta = {"subject_id": None, "state_label": None, "state_name": None, "clip": "", "fold": "", "rel_path": video.name}
        if args.subject_id is not None:
            meta["subject_id"] = str(args.subject_id)
        if args.state_label is not None:
            meta["state_label"] = int(args.state_label)
            meta["state_name"] = str(args.state_label)
        if meta.get("subject_id") is None or meta.get("state_label") is None:
            parser.error("单视频模式请在文件名/路径中体现受试者和 0/5/10，或显式提供 --subject-id 与 --state-label")
        meta.update({"path": video, "name": video.name})
        videos = [meta]
    else:
        videos, skipped = discover_videos(dataset_root)
        videos = sorted(videos, key=lambda m: str(m.get("rel_path") or m.get("path")))
    if args.batch_size and args.batch_size > 0:
        if args.batch_index < 1:
            parser.error("--batch-index 必须从 1 开始")
        total_videos = len(videos)
        total_batches = (total_videos + args.batch_size - 1) // args.batch_size
        if args.batch_index > total_batches:
            parser.error("--batch-index=%d 超出总批次数 %d" % (args.batch_index, total_batches))
        start = (args.batch_index - 1) * args.batch_size
        videos = videos[start:start + args.batch_size]
        print("分批次提取: 第 %d/%d 批，视频 %d-%d / 共 %d 个" % (
            args.batch_index, total_batches, start + 1, start + len(videos), total_videos), flush=True)
    if args.max_videos and args.max_videos > 0:
        videos = videos[:args.max_videos]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "videos").mkdir(parents=True, exist_ok=True)
    if skipped:
        path = out_dir / "skipped.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["path", "reason"])
            writer.writeheader()
            for row in skipped:
                writer.writerow(row)
        print("跳过不符合 UTA-RLDD 命名的视频 %d 个，见 %s" % (len(skipped), path))
    # deterministic unique ids
    used, video_ids = {}, []
    for meta in sorted(videos, key=lambda m: str(m.get("rel_path") or m.get("path"))):
        rel = str(meta.get("rel_path") or meta.get("path"))
        vid = safe_video_id(rel)
        if vid in used and used[vid] != rel:
            vid = vid + "__" + hashlib.md5(rel.encode("utf-8")).hexdigest()[:8]
        used[vid] = rel
        meta["_video_id"] = vid
        video_ids.append(vid)
    version = algorithm_version()
    print("平台/算法版本: %s；输出目录: %s；窗口: %d 帧 / 步长 %d" % (version[:16], out_dir, frames, stride))
    done = failed = 0
    started = time.time()
    for index, meta in enumerate(videos, 1):
        vid = meta["_video_id"]
        source = Path(meta["path"]).resolve()
        rel = str(meta.get("rel_path") or source.name)
        npz_path = out_dir / "videos" / (vid + ".npz")
        json_path = out_dir / "videos" / (vid + ".json")
        if not args.force and npz_path.is_file() and json_path.is_file():
            try:
                old = json.loads(json_path.read_text(encoding="utf-8-sig"))
                if old.get("completed") is True and old.get("source_rel") == rel and old.get("frames") == frames and old.get("window_stride") == stride:
                    print("[%d/%d] 已完成，跳过 %s" % (index, len(videos), rel))
                    done += 1
                    continue
            except (OSError, ValueError):
                pass
        print("[%d/%d] 提取 %s" % (index, len(videos), rel), flush=True)
        try:
            arrays, session, tracker, fusion = extract_video(source, rotation=rotation, limit_seconds=args.limit_seconds)
            record = {
                "video_id": vid, "source_rel": rel, "source_name": source.name,
                "subject_id": str(meta["subject_id"]), "state_label": int(meta["state_label"]),
                "state_name": str(meta["state_label"]), "clip": meta.get("clip", ""), "fold": meta.get("fold", ""),
                "label_value": int(meta["state_label"]), "array_file": vid + ".npz",
            }
            record = summarize(record, arrays, session, tracker, frames, stride, out_dir)
            tmp_npz = npz_path.with_name(npz_path.name + ".tmp")
            with tmp_npz.open("wb") as handle:
                np.savez_compressed(handle, features=arrays["features"], time_s=arrays["time_s"],
                                    d2_end_s=arrays["d2_end_s"], segment_id=arrays["segment_id"],
                                    behavior=arrays["behavior"])
            os.replace(tmp_npz, npz_path)
            if args.xlsx:
                write_xlsx(out_dir / "videos" / (vid + ".xlsx"), arrays, record)
            save_json(json_path, record)
            info = record["features"]
            print("    完成 帧=%d 完整行=%d 有效率=%.1f%% 行为锁定=%s 阈值=%s 有效900帧窗口=%d 耗时=%.1fs" % (
                record["n_frames"], info["complete_rows"], 100 * info["valid_fraction_all"],
                record["behavior"]["locked"], record["behavior"]["threshold"], info["valid_windows"],
                time.time() - started), flush=True)
            done += 1
        except Exception as exc:  # keep batch going, record and continue
            traceback.print_exc()
            _append_error(out_dir, meta, exc)
            failed += 1
            print("    失败: %r" % (exc,), flush=True)
        # refresh index periodically/at the end; cheap enough after each video
        refresh_index(out_dir)
    count = refresh_index(out_dir)
    print("结束: 成功/已存在 %d，失败 %d；index.csv 共 %d 条记录；输出目录 %s" % (done, failed, count, out_dir))


if __name__ == "__main__":
    main()
