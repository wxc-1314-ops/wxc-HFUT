"""Single-video Seq-rPPG inference (BVP extraction).

Adapted from PhysBench_Archived/inference.py (the ``seq`` branch only).
Source: https://github.com/KegangWangCCNU/PhysBench_Archived
Paper:  Kegang Wang et al., "Camera-Based HRV Prediction for Remote Learning
        Environments", arXiv:2305.04161.
License: Responsible AI Source Code License v1.1 (see LICENSE in this folder).

The preprocessing and postprocessing below follow the upstream script:
  1. MediaPipe FaceMesh detects a face box (every 5th frame, smoothed);
  2. the face crop is resized to 8x8 RGB @ target fps (default 30);
  3. Seq-rPPG (M_1) runs on 450-frame chunks with 50% overlap and outputs BVP;
  4. predictions are mapped back to the source timeline, band-pass filtered
     (0.5-3 Hz), standardized and clipped to +/-3 std.

Example:
    python inference.py --video input_face.avi --out bvp.csv
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
import alphashape
from scipy.interpolate import UnivariateSpline
from scipy.signal import butter, lfilter, welch

from model import M_1

DEFAULT_WEIGHTS = Path(__file__).resolve().parent / "weights" / "m1.h5"
RESOLUTION = (8, 8)
CHUNK = 450


def get_hr(y, sr=30, min=30, max=180):
    """Heart rate (bpm) from a BVP waveform via Welch spectrum.

    Copied from PhysBench_Archived/utils.py (same license as this module).
    """
    p, q = welch(y, sr, nfft=1e5 / sr, nperseg=np.min((len(y) - 1, 256)))
    band = (p > min / 60) & (p < max / 60)
    return p[band][np.argmax(q[band])] * 60


def bandpass_filter(data, lowcut=0.5, highcut=3, fs=30, order=3):
    """Butterworth band-pass, forward-only (upstream helper)."""
    b, a = butter(order, [lowcut, highcut], fs=fs, btype="band")
    return lfilter(b, a, data)


def _video_fps(video):
    cap = cv2.VideoCapture(str(video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
    finally:
        cap.release()
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"无法读取视频帧率: {video}")
    return float(fps)


def _frames(video):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def extract_bvp(video, weights=DEFAULT_WEIGHTS, target_fps=30.0, model=None):
    """Run Seq-rPPG on one video and return (bvp, source_fps).

    bvp is a 1-D numpy array sampled at the source video's fps. Frames before
    the first detected face are zero-filled, matching the upstream script.
    """
    weights = Path(weights)
    if not weights.is_file():
        raise FileNotFoundError(
            f"未找到权重文件 {weights}。请先在 README 的“权重”一节获取 m1.h5。")
    if model is None:
        model = M_1()
        model.build(input_shape=(None, CHUNK, 8, 8, 3))
        model.load_weights(str(weights))

    fps = _video_fps(video)
    no_face = []
    face_frames = []
    n = 0

    with mp.solutions.face_mesh.FaceMesh(max_num_faces=1) as fm:
        box = box_ = None
        for frame in _frames(video):
            h, w, _ = frame.shape
            if w > h:
                crop_x = round((w - h) / 2)
                frame_ = frame[:, crop_x:crop_x + h]
            else:
                crop_x = 0
                frame_ = frame
                w = h
            if n % 5 == 0:
                landmarks = fm.process(frame_).multi_face_landmarks
                if landmarks and len(landmarks):
                    # Map landmarks from the square crop back to frame coordinates.
                    landmark = np.array([(i.x * h / w + crop_x / w, i.y)
                                         for i in landmarks[0].landmark])
                    shape = alphashape.alphashape(landmark, 0)
                    if box is None:
                        box = np.array(shape.bounds).reshape(2, 2)
                    else:
                        k = 1 / (1 + np.exp(-20 * np.linalg.norm(
                            np.array(shape.bounds).reshape(2, 2) - box) / np.multiply(*np.abs(box[0] - box[1])))) * 2 - 1
                        box = np.array(shape.bounds).reshape(2, 2) * k + box * (1 - k)
                    detected = np.clip(np.round(box * frame.shape[1::-1]).astype(int).T,
                                       a_min=0, a_max=None)
                    if box_ is None:
                        box_ = detected
                    elif np.linalg.norm(detected - box_) > frame.size / 10 ** 5:
                        box_ = detected
            n += 1
            if box_ is None:
                no_face.append(0)
            else:
                face_frames.append(cv2.resize(
                    frame[slice(*box_[1]), slice(*box_[0])],
                    RESOLUTION, interpolation=cv2.INTER_AREA))

    if not face_frames:
        raise RuntimeError("整段视频未检测到人脸，无法提取 BVP")

    frames = np.array(face_frames) / 255
    p = frames.reshape(frames.shape[0], -1, frames.shape[-1])
    length = max(1, int(frames.shape[0] * float(target_fps) / fps))
    frames = cv2.resize(p, (p.shape[1], length)).reshape(length, *frames.shape[1:])

    # 450-frame windows with 50% overlap, averaged over overlaps.
    offset = 0
    opts = []
    while True:
        opt = np.full((frames.shape[0],), np.nan)
        ipt = frames[offset:offset + CHUNK]
        if ipt.shape[0] < CHUNK:
            ipt_ = np.concatenate([ipt, [ipt[-1]] * (CHUNK - ipt.shape[0])], axis=0)
            opt[offset:] = np.array(model(np.array([ipt_])))[0].reshape((-1,))[:ipt.shape[0]]
            opts.append(opt)
            break
        opt[offset:offset + CHUNK] = np.array(model(np.array([ipt])))[0].reshape((-1,))
        opts.append(opt)
        offset += CHUNK // 2
    predict = np.nanmean(np.array(opts), axis=0)
    predict[np.isnan(predict)] = 0.

    # Map the model timeline back to the source frame count, then filter.
    predict = UnivariateSpline(np.linspace(0, 1, predict.shape[0]), predict, s=0)(
        np.linspace(0, 1, len(face_frames)))
    predict = bandpass_filter(predict, fs=fps)

    bvp = np.concatenate([np.asarray(no_face, float), predict])
    bvp = (bvp - bvp.mean()) / (bvp.std() + 1e-6)
    bvp = np.clip(bvp, a_max=bvp.std() * 3, a_min=-bvp.std() * 3)
    return bvp, fps


def main():
    parser = argparse.ArgumentParser(description="Seq-rPPG single-video BVP inference")
    parser.add_argument("--video", required=True, help="输入视频路径")
    parser.add_argument("--out", default="", help="输出 BVP CSV 路径（默认 <video>.csv）")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS), help="m1.h5 权重路径")
    parser.add_argument("--fps", type=float, default=30.0, help="模型推理使用的采样率")
    parser.add_argument("--show-wave", action="store_true", help="绘制输出波形")
    args = parser.parse_args()

    bvp, fps = extract_bvp(args.video, args.weights, args.fps)
    out = args.out or (str(args.video) + ".csv")
    with open(out, "w", encoding="utf-8") as f:
        f.write("Timestamp, BVP\n")
        for i, value in enumerate(bvp):
            f.write(f"{i / fps},{value}\n")

    print(f"\nHeart Rate: {get_hr(bvp, sr=fps):.2f}")
    print(f"\nBVP output save path: {out}")

    if args.show_wave:
        import matplotlib.pyplot as plt
        data = np.loadtxt(out, delimiter=",", skiprows=1)
        plt.plot(data[:, 0], data[:, 1])
        plt.show()


if __name__ == "__main__":
    main()
