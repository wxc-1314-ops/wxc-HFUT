"""Resolve optional local paths without assuming fixed dataset layouts.

``local_settings.json`` lives in the repository root. All fields are optional:
``python``, ``dataset_root``, ``video``, ``pulse_studio`` and ``output_dir``.
Relative paths are resolved from the repository root. ``POS_D2_*`` environment
variables override the corresponding JSON fields.
"""
import json
import os
from pathlib import Path

HOME = Path(__file__).resolve().parent
REPO = HOME.parent
SETTINGS = REPO / "local_settings.json"
LEGACY_DATASET = REPO / "数据集" / "UTA-RLDD"
LEGACY_VIDEO = LEGACY_DATASET / "Fold4_part2" / "45" / "0.mp4"
VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}


def load_settings():
    try:
        data = json.loads(SETTINGS.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def resolve_path(value):
    if not value:
        return None
    text = os.path.expandvars(os.path.expanduser(str(value).strip().strip('"')))
    path = Path(text)
    if not path.is_absolute():
        path = REPO / path
    return path


def _value(key, env):
    if os.environ.get(env):
        return os.environ[env]
    return load_settings().get(key)


def _first_file(*paths):
    for path in paths:
        if path and path.is_file():
            return path
    return None


def dataset_root():
    root = resolve_path(_value("dataset_root", "POS_D2_DATASET_ROOT"))
    if root and root.exists():
        return root
    if LEGACY_DATASET.is_dir():
        return LEGACY_DATASET
    return None


def _video_from_dataset(root):
    if root is None:
        return None
    if root.is_file():
        return root if root.suffix.lower() in VIDEO_SUFFIXES else None
    if not root.is_dir():
        return None
    relative = (
        Path("Fold4_part2") / "45" / "0.mp4",
        Path("45") / "0.mp4",
        Path("0.mp4"),
    )
    found = _first_file(*(root / item for item in relative))
    if found:
        return found
    try:
        children = sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name.lower())
    except OSError:
        return None
    for child in children[:50]:
        found = _first_file(*(child / item for item in relative))
        if found:
            return found
    return None


def default_video():
    configured = resolve_path(_value("video", "POS_D2_VIDEO"))
    if configured and configured.is_file():
        return configured
    found = _video_from_dataset(dataset_root())
    if found:
        return found
    if LEGACY_VIDEO.is_file():
        return LEGACY_VIDEO
    return None


def pulse_studio_path():
    configured = resolve_path(_value("pulse_studio", "POS_D2_PULSE_STUDIO"))
    if configured and configured.is_file():
        return configured
    for legacy in (REPO / "PulseStudio-v5.exe", HOME / "PulseStudio-v5.exe"):
        if legacy.is_file():
            return legacy
    return configured


def output_root():
    configured = resolve_path(_value("output_dir", "POS_D2_OUTPUT_DIR"))
    return configured if configured else HOME / "results"
