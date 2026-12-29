# -*- coding: utf-8 -*-
"""分批次特征提取 + 自动训练流水线（断点续跑）。

用法：
  python training\\batch_pipeline.py --out-features training\\extracted_features_sqi04 `
      --run-dir training\\runs\\ten64_300_no5_sqi04 --batch-size 20 --workers 8

流程：
1. 从 E:\\UTA-RLDD 按视频顺序分批次（默认每批 20 个）并行提取十维特征，
   已完成的视频自动跳过，单个视频失败记录到 errors.csv 后继续；
2. 全部批次完成后调用 training/train.py 做 300 帧 LSTM-MHA 训练（DataLoader 小批量、
   验证集 loss 早停、断点 checkpoint）；
3. 调用 training/calibrate.py 做验证集阈值校准（约束清醒 state 0 误报率 <= 10%）。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / "training"
if str(TRAINING) not in sys.path:
    sys.path.insert(0, str(TRAINING))

from dataset import discover_videos, safe_video_id  # noqa: E402
from extract_features import refresh_index  # noqa: E402

PY = sys.executable
LOG_PATH = TRAINING / "_pipeline_sqi04.log"


def log(msg):
    line = "[%s] %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def resolve(value):
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def read_sqi_min():
    path = ROOT / "FacePhys_Panel" / "pulse_metrics.py"
    if not path.is_file():
        return None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if s.startswith("SQI_MIN"):
            try:
                return float(s.split("=", 1)[1].split("#", 1)[0].strip())
            except Exception:
                pass
    return None


def already_done(out_dir, meta, frames, stride):
    rel = str(meta.get("rel_path") or meta.get("path"))
    vid = safe_video_id(rel)
    jp = out_dir / "videos" / (vid + ".json")
    npz = out_dir / "videos" / (vid + ".npz")
    if not (jp.is_file() and npz.is_file()):
        return False
    try:
        old = json.loads(jp.read_text(encoding="utf-8-sig"))
        return (old.get("completed") is True and old.get("source_rel") == rel
                and int(old.get("frames", -1)) == frames
                and int(old.get("window_stride", -1)) == stride)
    except Exception:
        return False


def run_worker(idx, chunk, tag, config, frames, stride):
    wdir = TRAINING / ("_bp_%s_w%d" % (tag, idx))
    shutil.rmtree(wdir, ignore_errors=True)
    (wdir / "videos").mkdir(parents=True, exist_ok=True)
    results = []
    for meta in chunk:
        video = str(Path(meta["path"]).resolve())
        rel = str(meta.get("rel_path") or meta.get("path"))
        cmd = [PY, "-B", "-X", "utf8", str(TRAINING / "extract_features.py"),
               "--config", str(config), "--video", video, "--out", str(wdir),
               "--window-stride", str(stride)]
        t0 = time.time()
        try:
            res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                                 encoding="utf-8", errors="replace", timeout=1800)
            ok = res.returncode == 0
            tail = (res.stderr or "")[-500:]
            if not ok:
                log("[%s w%d] 失败 %s exit=%s %s" % (tag, idx, rel, res.returncode, tail))
        except Exception as exc:
            ok = False
            res = None
            log("[%s w%d] 异常 %s %r" % (tag, idx, rel, exc))
        dt = time.time() - t0
        results.append((rel, ok, dt))
        log("[%s w%d] %s exit=%s 用时=%.1fs" % (tag, idx, rel, "ok" if ok else "fail", dt))
    return idx, results, wdir


def merge_worker(out_dir, wdir):
    merged = 0
    vdir = wdir / "videos"
    if vdir.is_dir():
        for f in sorted(vdir.iterdir()):
            if f.suffix.lower() in (".npz", ".json", ".xlsx"):
                target = out_dir / "videos" / f.name
                if f.suffix.lower() == ".npz":
                    tmp = target.with_name(target.name + ".tmp")
                    shutil.copy2(f, tmp)
                    os.replace(tmp, target)
                else:
                    shutil.copy2(f, target)
                merged += 1
    err = wdir / "errors.csv"
    if err.is_file():
        with (out_dir / "errors.csv").open("a", encoding="utf-8-sig") as fh:
            text = err.read_text(encoding="utf-8-sig", errors="replace")
            if not text.endswith("\n"):
                text += "\n"
            fh.write(text)
    shutil.rmtree(wdir, ignore_errors=True)
    return merged


def run_batch(batch, tag, args, out_dir, frames, stride):
    workers = max(1, min(args.workers, len(batch)))
    chunks = [batch[i::workers] for i in range(workers)]
    log("批次 %s 开始：%d 个视频，%d 进程并行" % (tag, len(batch), workers))
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_worker, i, chunks[i], tag, args.config, frames, stride)
                for i in range(workers)]
        for fut in as_completed(futs):
            try:
                idx, results, wdir = fut.result()
                merged = merge_worker(out_dir, wdir)
                ok_n = sum(1 for r in results if r[1])
                log("批次 %s worker %d 完成：成功 %d/%d，合并文件 %d" % (
                    tag, idx, ok_n, len(results), merged))
            except Exception as exc:
                log("批次 %s worker 汇总异常：%r" % (tag, exc))
    n = refresh_index(out_dir)
    log("批次 %s 结束：耗时 %.1fs，index 有效记录 %d" % (tag, time.time() - t0, n))


def run_stream(cmd, log_file=None):
    log("执行命令: " + " ".join(str(c) for c in cmd))
    if log_file:
        with Path(log_file).open("a", encoding="utf-8") as fh:
            proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True,
                                    encoding="utf-8", errors="replace")
            for line in proc.stdout:
                print(line, end="", flush=True)
                fh.write(line)
            code = proc.wait()
    else:
        code = subprocess.run(cmd, cwd=str(ROOT)).returncode
    log("命令结束，exit=%s" % code)
    return code


def main():
    ap = argparse.ArgumentParser(description="UTA-RLDD 分批次特征提取 + LSTM-MHA 训练流水线")
    ap.add_argument("--config", default=str(TRAINING / "config.json"))
    ap.add_argument("--dataset-root", default=None)
    ap.add_argument("--out-features", default=str(TRAINING / "extracted_features_sqi04"))
    ap.add_argument("--run-dir", default=str(TRAINING / "runs" / "ten64_300_no5_sqi04"))
    ap.add_argument("--calib-dir", default=None)
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-videos", type=int, default=0)
    ap.add_argument("--skip-extract", action="store_true", help="跳过特征提取，直接用已有特征训练")
    ap.add_argument("--skip-train", action="store_true", help="只提取特征，不训练")
    ap.add_argument("--no-calibrate", action="store_true")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=15)
    args = ap.parse_args()

    cfg_path = resolve(args.config)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    frames = int(cfg.get("frames", 300))
    stride = int(cfg.get("window_stride", 300))
    dataset_root = args.dataset_root or cfg.get("dataset_root") or r"E:\UTA-RLDD"
    out_dir = resolve(args.out_features)
    run_dir = resolve(args.run_dir)
    calib_dir = resolve(args.calib_dir) if args.calib_dir else run_dir.with_name(run_dir.name + "_conservative")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "videos").mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    sqi_min = read_sqi_min()
    log("流水线启动：config=%s dataset=%s out_features=%s run_dir=%s" % (
        cfg_path, dataset_root, out_dir, run_dir))
    log("当前平台 SQI_MIN=%s，窗口=%d 帧，步长=%d" % (sqi_min, frames, stride))
    if sqi_min is not None and sqi_min > 0.4000001:
        log("警告：SQI_MIN=%s，不是 0.4；提取前请确认平台门控阈值" % sqi_min)

    if not args.skip_extract:
        videos, skipped = discover_videos(dataset_root)
        videos = sorted(videos, key=lambda m: str(m.get("rel_path") or m.get("path")))
        if args.max_videos and args.max_videos > 0:
            videos = videos[:args.max_videos]
        pending = [m for m in videos if not already_done(out_dir, m, frames, stride)]
        log("数据集视频=%d，跳过非视频/命名异常=%d，已完成=%d，待处理=%d" % (
            len(videos), len(skipped), len(videos) - len(pending), len(pending)))
        for i in range(0, len(pending), args.batch_size):
            batch = pending[i:i + args.batch_size]
            tag = "b%02d" % (i // args.batch_size + 1)
            try:
                run_batch(batch, tag, args, out_dir, frames, stride)
            except Exception as exc:
                log("批次 %s 异常，已跳过继续下一批：%r" % (tag, exc))
        n = refresh_index(out_dir)
        log("全部批次结束：index 记录 %d" % n)

    if args.skip_train:
        log("PIPELINE_EXTRACT_ONLY_DONE")
        return 0

    train_log = run_dir / "pipeline_train.log"
    code = run_stream(
        [PY, "-B", "-X", "utf8", str(TRAINING / "train.py"),
         "--config", str(cfg_path), "--data-dir", str(out_dir),
         "--out", str(run_dir), "--epochs", str(args.epochs),
         "--patience", str(args.patience)],
        log_file=str(train_log))
    if code != 0:
        log("训练失败 exit=%s，见 %s" % (code, train_log))
        return code

    if not args.no_calibrate:
        calib_dir.mkdir(parents=True, exist_ok=True)
        cal_code = run_stream(
            [PY, "-B", "-X", "utf8", str(TRAINING / "calibrate.py"),
             "--config", str(cfg_path), "--run-dir", str(run_dir),
             "--out", str(calib_dir), "--max-alert-fpr", "0.10"],
            log_file=str(calib_dir / "pipeline_calibrate.log"))
        if cal_code != 0:
            log("校准失败 exit=%s" % cal_code)
            return cal_code
        log("校准完成：%s" % calib_dir)

    log("PIPELINE_DONE run_dir=%s calib_dir=%s" % (run_dir, calib_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())