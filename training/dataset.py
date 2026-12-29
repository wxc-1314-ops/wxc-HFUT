# -*- coding: utf-8 -*-
"""Shared dataset utilities for FacePhys_Panel ten-dimensional training data.

The ten model inputs are, in this exact order:
    EAR, MAR, PERCLOS, Pitch, Roll, HR, AVNN, SDNN, RMSSD, LF/HF

Labels and subject identifiers are kept in metadata only and are never part of
the feature array.  A training window is 900 consecutive source frames with no
missing value, exactly following FacePhys_Panel/fatigue.py Fusion.append():
missing rows, a new face segment or a frame gap > 0.6 s clear the complete
window.  Windows are NOT resampled to 15 Hz.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PLATFORM_DIR = ROOT / "FacePhys_Panel"
FEATURE_COLUMNS = ["EAR", "MAR", "PERCLOS", "Pitch", "Roll", "HR", "AVNN", "SDNN", "RMSSD", "LF/HF"]
VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}
DEFAULT_FRAMES = 300
DEFAULT_STRIDE = 300
MAX_GAP_S = 0.6
MODEL_SPEC = {
    "input_dim": 10,
    "lstm_units": 64,
    "attention_heads": 4,
    "head_dim": 16,
    "dropout_rate": 0.3,
    "bidirectional": False,
    "fc": [64, 32, 1],
    "threshold": 0.5,
}

_STATE_RE = re.compile(r"^(\d+)(?:[_-](\d+))?$")
_SUBJECT_RE = re.compile(r"^(?:p|s|subj|subject)?(\d+)$", re.I)
_FOLD_RE = re.compile(r"^Fold\d+(?:_part\d+)?$", re.I)


def resolve_path(value):
    """Resolve a config path relative to the repository root (or keep absolute)."""
    if value is None or str(value).strip() == "":
        return None
    path = Path(str(value).strip().strip('"'))
    if not path.is_absolute():
        path = ROOT / path
    return path


def load_config(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def parse_state_label(stem):
    """Return (int_state_label, clip_suffix) or (None, None).

    Only explicit UTA-RLDD state names 0 / 5 / 10 (optionally with a numeric
    split suffix such as 10_1 or 10_2) are accepted.  The old training script
    used ``int(file[0])``, which mislabels 10_*.xlsx and is not used here.
    """
    match = _STATE_RE.match(str(stem))
    if not match:
        return None, None
    return int(match.group(1)), (match.group(2) or "")


def parse_video_metadata(video_path, dataset_root=None):
    video_path = Path(video_path)
    state, clip = parse_state_label(video_path.stem)
    if state is None:
        raise ValueError("文件名不是 UTA-RLDD 状态 0/5/10 或带数字后缀的片段: %s" % video_path.name)
    root = Path(dataset_root).resolve() if dataset_root is not None else None
    chain = []
    cur = video_path.parent
    while True:
        chain.append(cur)
        if root is not None and cur == root:
            break
        if cur.parent == cur:
            break
        cur = cur.parent
    subject = None
    for directory in chain:
        match = _SUBJECT_RE.match(directory.name)
        if match:
            subject = str(int(match.group(1)))
            break
    if subject is None and root is not None:
        match = _SUBJECT_RE.match(root.name)
        if match:
            subject = str(int(match.group(1)))
    if subject is None:
        raise ValueError("无法从路径识别受试者编号: %s" % video_path)
    fold = ""
    for directory in chain:
        if _FOLD_RE.match(directory.name):
            fold = directory.name
            break
    rel_path = video_path.name
    if root is not None:
        try:
            rel_path = video_path.resolve().relative_to(root).as_posix()
        except ValueError:
            pass
    return {
        "subject_id": subject,
        "state_label": state,
        "state_name": str(state),
        "clip": clip,
        "fold": fold,
        "rel_path": rel_path,
    }


def discover_videos(dataset_root):
    root = Path(dataset_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError("数据集根目录不存在: %s" % root)
    found, skipped = [], []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in VIDEO_SUFFIXES:
            continue
        try:
            meta = parse_video_metadata(path, root)
        except ValueError as exc:
            skipped.append({"path": path.relative_to(root).as_posix(), "reason": str(exc)})
            continue
        meta.update({"path": path, "name": path.name})
        found.append(meta)
    return found, skipped


def safe_video_id(rel_path):
    stem = Path(str(rel_path)).with_suffix("").as_posix().replace("/", "__")
    return re.sub(r"[^0-9A-Za-z_\-\u4e00-\u9fff.]+", "_", stem)


def load_extraction_records(extract_dir):
    """Load completed per-video metadata JSON files from <extract_dir>/videos."""
    videos = Path(extract_dir) / "videos"
    records = []
    if not videos.is_dir():
        return records
    for path in sorted(videos.glob("*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if record.get("completed") is True:
            record["_meta_path"] = path
            records.append(record)
    return records


def complete_blocks(features, times, segments, max_gap=MAX_GAP_S):
    """Return inclusive-exclusive ranges of consecutive complete rows.

    Mirrors fatigue.py Fusion.append(): every one of the ten values must be
    finite, the D2 face segment must stay the same and the incoming frame time
    gap must not exceed 0.6 s.  A window may never span two blocks.
    """
    features = np.asarray(features)
    times = np.asarray(times, dtype=float)
    segments = np.asarray(segments)
    valid = np.isfinite(features).all(axis=1)
    blocks = []
    start = None
    last_t = None
    last_seg = None
    for i in range(len(features)):
        seg = int(segments[i]) if i < len(segments) else 0
        t = float(times[i]) if i < len(times) else float("nan")
        ok = bool(valid[i]) and np.isfinite(t) and seg > 0
        contiguous = (
            ok
            and last_t is not None
            and seg == last_seg
            and (t - last_t) <= max_gap + 1e-9
            and (t - last_t) >= -1e-9
        )
        if not ok:
            if start is not None:
                blocks.append((start, i))
            start, last_t, last_seg = None, None, None
            continue
        if start is None or not contiguous:
            if start is not None:
                blocks.append((start, i))
            start = i
        last_t, last_seg = t, seg
    if start is not None:
        blocks.append((start, len(features)))
    return blocks


def window_starts(blocks, frames=DEFAULT_FRAMES, stride=DEFAULT_STRIDE):
    frames = int(frames)
    stride = int(stride)
    if frames < 1 or stride < 1:
        raise ValueError("frames 和 window_stride 必须是正整数")
    starts = []
    for begin, end in blocks:
        length = end - begin
        if length >= frames:
            starts.extend(begin + offset for offset in range(0, length - frames + 1, stride))
    return starts


DEFAULT_MISSING_CFG = {
    "mode": "bounded_interp",
    "fill_method": "ffill",
    "max_gap_seconds": 15.0,
    "max_missing_fraction": 0.35,
    "max_channel_missing_fraction": 0.5,
    "behavior_max_missing_fraction": 0.0,
    "fill_channels": ["HR", "AVNN", "SDNN", "RMSSD", "LF/HF"],
}


def missing_policy(missing_cfg=None):
    """Return normalised missing-value policy.

    mode="strict": identical to platform Fusion.append (all ten channels finite
    on every frame).
    mode="bounded_interp": 稍微放宽——行为五维仍要求完整；生理五维仅允许
    在连续人脸片段内部、缺失时长不超过 max_gap_seconds 的短缺口用线性插值
    补齐，且整窗原始缺失比例、单通道缺失比例均不得超过上限；不做外推，
    不对长缺口插值，不跨人脸片段。
    """
    policy = dict(DEFAULT_MISSING_CFG)
    if missing_cfg:
        policy.update(dict(missing_cfg))
    mode = str(policy.get("mode", "bounded_interp")).lower()
    if mode not in ("strict", "bounded_interp"):
        raise ValueError("missing_values.mode 仅支持 strict / bounded_interp：%r" % mode)
    policy["mode"] = mode
    max_gap = float(policy.get("max_gap_seconds", 15.0))
    frac = float(policy.get("max_missing_fraction", 0.35))
    ch_frac = float(policy.get("max_channel_missing_fraction", 0.5))
    beh_frac = float(policy.get("behavior_max_missing_fraction", 0.0))
    if max_gap < 0 or not (0 <= frac <= 1) or not (0 <= ch_frac <= 1) or not (0 <= beh_frac <= 1):
        raise ValueError("missing_values 阈值不合法")
    fill_channels = list(policy.get("fill_channels") or [])
    unknown = [name for name in fill_channels if name not in FEATURE_COLUMNS]
    if unknown:
        raise ValueError("missing_values.fill_channels 含未知列: %s" % unknown)
    policy["fill_indices"] = [FEATURE_COLUMNS.index(name) for name in fill_channels]
    return policy


def interpolate_short_gaps(features, times, segments, policy, max_gap_s=MAX_GAP_S):
    """Linearly fill short NaN gaps of selected channels inside contiguous face spans.

    Only gaps bounded by finite values on both sides and shorter than
    policy["max_gap_seconds"] are interpolated; leading/trailing gaps and
    long gaps stay NaN.  Behavior channels are never modified.
    """
    features = np.asarray(features, dtype=float).copy()
    times = np.asarray(times, dtype=float)
    segments = np.asarray(segments)
    max_gap_s = float(max_gap_s)
    max_fill_gap = float(policy.get("max_gap_seconds", 15.0))
    fill_indices = policy.get("fill_indices", [])
    fill_method = str(policy.get("fill_method", "ffill")).lower()
    if fill_method not in ("ffill", "linear"):
        raise ValueError("missing_values.fill_method 仅支持 ffill / linear")

    # Split into spans with same positive segment id and frame gap <= max_gap_s.
    n = len(features)
    spans = []
    start = None
    last_t = None
    last_seg = None
    for i in range(n):
        seg = int(segments[i]) if i < len(segments) else 0
        t = float(times[i]) if i < len(times) else float("nan")
        ok = seg > 0 and np.isfinite(t)
        contiguous = (
            ok and start is not None and last_t is not None
            and seg == last_seg and -1e-9 <= (t - last_t) <= max_gap_s + 1e-9
        )
        if not ok:
            if start is not None:
                spans.append((start, i))
            start, last_t, last_seg = None, None, None
            continue
        if start is None or not contiguous:
            if start is not None:
                spans.append((start, i))
            start = i
        last_t, last_seg = t, seg
    if start is not None:
        spans.append((start, n))

    for a, b in spans:
        if b - a < 3:
            continue
        span_t = times[a:b]
        if fill_method == "ffill":
            # 与平台实时推理一致的因果保持：只在距上一个有效值 <= max_gap_seconds 内沿用旧值
            for ch in fill_indices:
                col = features[a:b, ch]
                last_val = None
                last_t = None
                for k in range(b - a):
                    v = col[k]
                    if np.isfinite(v):
                        last_val = v
                        last_t = span_t[k]
                    elif last_val is not None and (span_t[k] - last_t) <= max_fill_gap + 1e-9:
                        col[k] = last_val
                    # else: 超过最大保持时长仍保持 NaN
        else:
            # 离线线性插值：仅补两侧都有有效值的短缺口，不外推
            for ch in fill_indices:
                col = features[a:b, ch]
                finite_idx = np.flatnonzero(np.isfinite(col))
                if len(finite_idx) < 2:
                    continue
                for left, right in zip(finite_idx[:-1], finite_idx[1:]):
                    if right - left <= 1:
                        continue
                    gap_t = span_t[right] - span_t[left]
                    if gap_t <= max_fill_gap + 1e-9:
                        col[left + 1:right] = np.interp(
                            span_t[left + 1:right], [span_t[left], span_t[right]],
                            [col[left], col[right]],
                        )
                    # else: long gap stays NaN
    return features, spans


def window_minmax(window):
    """Per-window, per-column MinMax without cross-window statistics.

    Identical to FacePhys_Panel/fatigue.py Predictor.score():
    constant columns keep span 1 and become zeros.
    """
    x = np.asarray(window, dtype=float)
    if x.ndim != 2 or x.shape[-1] != 10:
        raise ValueError("窗口应为 (frames, 10)，实际 %r" % (x.shape,))
    if not np.isfinite(x).all():
        raise ValueError("窗口含缺失值")
    span = np.ptp(x, axis=0).copy()
    span[span < 10 * np.finfo(float).eps] = 1.0
    return ((x - x.min(axis=0)) / span).astype("float32")


def normalize_windows(windows):
    windows = np.asarray(windows)
    if len(windows) == 0:
        return np.empty((0, windows.shape[1] if windows.ndim == 4 else DEFAULT_FRAMES, 10), dtype="float32")
    return np.stack([window_minmax(window) for window in windows]).astype("float32")


def label_map_from_config(labels_cfg):
    labels_cfg = labels_cfg or {}
    negative = [int(x) for x in labels_cfg.get("non_fatigue_states", [0, 5])]
    positive = [int(x) for x in labels_cfg.get("fatigue_states", [10])]
    excluded = {int(x) for x in labels_cfg.get("exclude_states", [])}
    mapping = {}
    for state, target in [(s, 0) for s in negative] + [(s, 1) for s in positive]:
        if state in mapping and mapping[state] != target:
            raise ValueError("状态 %d 同时被映射为非疲劳和疲劳" % state)
        mapping[state] = target
    for state in excluded:
        if state in mapping:
            raise ValueError("状态 %d 既被映射又被排除" % state)
    return mapping, excluded


def load_windows(extract_dir, frames=DEFAULT_FRAMES, stride=DEFAULT_STRIDE, labels_cfg=None,
                 missing_cfg=None):
    """Build 900-frame windows from all completed extraction metadata.

    missing_cfg controls missing-value relaxation; see missing_policy().
    """
    frames = int(frames)
    stride = int(stride)
    policy = missing_policy(missing_cfg)
    mapping, excluded = label_map_from_config(labels_cfg)
    records = load_extraction_records(extract_dir)
    windows, labels, subjects, video_ids, infos = [], [], [], [], []
    stats = {"videos": len(records), "videos_used": 0, "videos_skipped_state": 0,
             "videos_no_window": 0, "windows": 0, "windows_interpolated": 0,
             "skipped_states": {}, "extraction_versions": {},
             "missing_mode": policy["mode"],
             "max_gap_seconds": policy["max_gap_seconds"],
             "max_missing_fraction": policy["max_missing_fraction"]}
    for record in records:
        state = int(record.get("state_label"))
        if state in excluded:
            stats["videos_skipped_state"] += 1
            stats["skipped_states"][str(state)] = stats["skipped_states"].get(str(state), 0) + 1
            continue
        if state not in mapping:
            stats["videos_skipped_state"] += 1
            stats["skipped_states"][str(state)] = stats["skipped_states"].get(str(state), 0) + 1
            continue
        if record.get("feature_columns") != FEATURE_COLUMNS:
            raise ValueError("特征字段顺序不一致: %s" % record.get("video_id"))
        array_path = record["_meta_path"].parent / record.get("array_file", "")
        with np.load(array_path, allow_pickle=False) as data:
            raw_features = np.asarray(data["features"], dtype="float32")
            time_s = np.asarray(data["time_s"], dtype="float64")
            segments = np.asarray(data["segment_id"])
        if raw_features.ndim != 2 or raw_features.shape[1] != 10 or len(time_s) != len(raw_features):
            raise ValueError("提取数组形状异常: %s" % array_path)
        original_missing = ~np.isfinite(raw_features)
        if policy["mode"] == "bounded_interp":
            features, _ = interpolate_short_gaps(raw_features, time_s, segments, policy)
        else:
            features = raw_features
        blocks = complete_blocks(features, time_s, segments)
        starts = window_starts(blocks, frames, stride)
        stats["videos_used"] += 1
        version = str(record.get("extraction_version", ""))
        stats["extraction_versions"][version] = stats["extraction_versions"].get(version, 0) + 0
        if not starts:
            stats["videos_no_window"] += 1
        used_index = 0
        for start in starts:
            window = features[start:start + frames]
            miss_mask = original_missing[start:start + frames]
            if not np.isfinite(window).all():
                continue
            total_missing = float(miss_mask.mean()) if miss_mask.size else 0.0
            behavior_missing = float(miss_mask[:, :5].mean()) if miss_mask.size else 0.0
            channel_missing = miss_mask.mean(axis=0) if miss_mask.size else np.zeros(10)
            if total_missing > policy["max_missing_fraction"] + 1e-12:
                continue
            if behavior_missing > policy["behavior_max_missing_fraction"] + 1e-12:
                continue
            if np.any(channel_missing > policy["max_channel_missing_fraction"] + 1e-12):
                continue
            windows.append(window.astype("float32"))
            labels.append(mapping[state])
            subjects.append(str(record.get("subject_id")))
            video_ids.append(str(record.get("video_id")))
            if total_missing > 0:
                stats["windows_interpolated"] += 1
            infos.append({
                "video_id": str(record.get("video_id")), "subject_id": str(record.get("subject_id")),
                "state_label": state, "label": mapping[state], "clip": record.get("clip", ""),
                "window_index": used_index, "start_frame": int(start), "end_frame": int(start + frames),
                "t_start_s": float(time_s[start]), "t_end_s": float(time_s[start + frames - 1]),
                "missing_fraction": total_missing,
                "missing_frames": int(miss_mask.any(axis=1).sum()),
                "source": record.get("source_rel", ""),
            })
            used_index += 1
        stats["extraction_versions"][version] = stats["extraction_versions"].get(version, 0) + used_index
    if windows:
        windows_arr = np.stack(windows).astype("float32")
    else:
        windows_arr = np.empty((0, frames, 10), dtype="float32")
    stats["windows"] = int(len(windows_arr))
    return {
        "windows": windows_arr,
        "labels": np.asarray(labels, dtype="float32"),
        "subjects": np.asarray(subjects, dtype=object),
        "video_ids": np.asarray(video_ids, dtype=object),
        "window_info": infos,
        "stats": stats,
        "label_mapping": mapping,
        "excluded_states": sorted(excluded),
        "missing_policy": {k: v for k, v in policy.items() if k != "fill_indices"},
    }


def split_subjects(subjects, split_cfg):
    """Deterministic participant-level split; every video/window of a subject stays together."""
    split_cfg = split_cfg or {}
    unique = sorted(set(str(s) for s in subjects))
    if not unique:
        raise ValueError("没有可用于划分的受试者")
    seed = int(split_cfg.get("seed", 42))
    ratios = [float(split_cfg.get(key, 0.0)) for key in ("train", "val", "test")]
    if sum(ratios) <= 0:
        raise ValueError("split 比例之和必须大于 0")
    active = [i for i, value in enumerate(ratios) if value > 0]
    if len(active) > len(unique):
        raise ValueError("受试者数量不足以填满 train/val/test 三个划分")
    order = list(unique)
    np.random.default_rng(seed).shuffle(order)
    counts = {key: 0 for key in ("train", "val", "test")}
    total_ratio = sum(ratios)
    for i in active:
        key = ("train", "val", "test")[i]
        counts[key] = max(1, int(round(len(unique) * ratios[i] / total_ratio)))
    while sum(counts.values()) > len(unique):
        idx = max(active, key=lambda i: counts[("train", "val", "test")[i]])
        counts[("train", "val", "test")[idx]] -= 1
    while sum(counts.values()) < len(unique):
        counts["train"] += 1
    sizes = {"train": counts["train"], "val": counts["val"], "test": counts["test"]}
    result = {"train": set(), "val": set(), "test": set()}
    offset = 0
    for key in ("train", "val", "test"):
        size = sizes[key]
        result[key] = set(order[offset:offset + size])
        offset += size
    return {"subjects": result, "sizes": sizes, "seed": seed}


def split_masks(subjects, split_cfg):
    split = split_subjects(subjects, split_cfg)
    subjects = np.asarray([str(s) for s in subjects], dtype=object)
    masks = {key: np.asarray([s in names for s in subjects], dtype=bool)
             for key, names in split["subjects"].items()}
    return masks, split


def binary_metrics(y_true, y_prob, threshold=0.5):
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_prob = np.asarray(y_prob, dtype=float).reshape(-1)
    if len(y_true) != len(y_prob):
        raise ValueError("标签与概率长度不一致")
    if len(y_true) == 0:
        return {"accuracy": float("nan"), "precision": float("nan"), "recall": float("nan"),
                "f1": float("nan"), "auc": float("nan"), "threshold": float(threshold),
                "n": 0, "n_positive": 0, "n_negative": 0, "confusion_matrix": [[0, 0], [0, 0]]}
    # Platform uses score > threshold for the positive ("疲劳") class.
    pred = (y_prob > float(threshold)).astype(int)
    truth = (y_true > 0.5).astype(int)
    tp = int(np.sum((pred == 1) & (truth == 1)))
    tn = int(np.sum((pred == 0) & (truth == 0)))
    fp = int(np.sum((pred == 1) & (truth == 0)))
    fn = int(np.sum((pred == 0) & (truth == 1)))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    positive = y_prob[truth == 1]
    negative = y_prob[truth == 0]
    if len(positive) and len(negative):
        # Rank-based Mann-Whitney AUC (same value as pairwise comparison, O(n log n)).
        order = np.argsort(y_prob, kind="mergesort")
        ranks = np.empty(len(y_prob), dtype=float)
        sorted_prob = y_prob[order]
        i = 0
        while i < len(sorted_prob):
            j = i + 1
            while j < len(sorted_prob) and sorted_prob[j] == sorted_prob[i]:
                j += 1
            ranks[order[i:j]] = (i + j - 1) / 2.0 + 1.0
            i = j
        n_pos, n_neg = len(positive), len(negative)
        auc = float((ranks[truth == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))
    else:
        auc = float("nan")
    return {"accuracy": float(np.mean(pred == truth)), "precision": float(precision),
            "recall": float(recall), "f1": float(f1), "auc": auc, "threshold": float(threshold),
            "n": int(len(truth)), "n_positive": int(np.sum(truth == 1)),
            "n_negative": int(np.sum(truth == 0)), "confusion_matrix": [[tn, fp], [fn, tp]]}


def platform_model_class():
    """Import the exact inference model class used by FacePhys_Panel."""
    import sys
    if str(PLATFORM_DIR) not in sys.path:
        sys.path.insert(0, str(PLATFORM_DIR))
    from lstm_mha_ten import FatigueDetectionModel
    return FatigueDetectionModel
