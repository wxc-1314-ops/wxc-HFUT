# -*- coding: utf-8 -*-
"""
UBFC-rPPG ground_truth.txt -> 每帧心率 & 每帧 HRV 指标 + 多张可视化图像

输入文件格式（官方 ground_truth.txt，3 行 x N 列，已与视频帧 30Hz 对齐）：
    第 1 行：接触式 PPG/BVP 波形（归一化）
    第 2 行：逐帧心率（bpm，指夹血氧仪参考值）
    第 3 行：时间戳（秒）

处理流程：
    1) 读入 -> 重采样到均匀 30Hz 帧网格
    2) 对第 1 行 PPG 做 0.5-4 Hz 带通滤波 -> 峰值检测 -> 得到逐拍间期 IBI
    3) 滑动窗口把逐拍 IBI 转成「每一帧」的心率（bpm）与 HRV 指标（RMSSD / SDNN / pNN50 / SD1 / SD2）
    4) 计算全局 HRV 指标 + 频域 LF / HF / LF-HF（tachogram 4Hz 重采样 + Welch PSD）
    5) 输出 CSV + 6 张 PNG 图

运行（使用项目的 rppg_env 环境）：
    C:\\疲劳监测\\rppg_环境\\rppg_env\\python.exe run_hrv_analysis.py
    # 也可指定输入/输出：
    ... run_hrv_analysis.py --input ground_truth.txt --outdir 输出目录
"""
import argparse
import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from scipy.signal import butter, sosfiltfilt, find_peaks, welch, detrend
from scipy.interpolate import interp1d

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# ------------------------- 可调参数 -------------------------
FS_TARGET = 30.0        # 与视频帧对齐的目标采样率 (Hz)
BANDPASS = (0.5, 4.0)   # PPG 带通范围 (Hz)，覆盖 30~240 bpm
PEAK_DIST_S = 0.30      # 相邻峰最小间隔 (s)，对应最高 200 bpm
PEAK_PROM_RATIO = 0.25  # 峰显著度阈值 = 该比例 x 信号标准差
IBI_RANGE_S = (0.30, 1.50)   # 生理合理 IBI 范围 (s)，即 40~200 bpm
HR_WIN_S = 8.0          # 每帧心率滑窗长度 (s)
HRV_WIN_S = 20.0        # 每帧 HRV 滑窗长度 (s)（短记录不宜太短，否则 RMSSD 噪声大）
GRID_STEP_S = 0.25      # 滑窗指标计算网格步长 (s)，之后再插值到每一帧
MIN_IBI_HR = 3          # 计算心率所需最少 IBI 数
MIN_IBI_HRV = 5         # 计算 HRV 所需最少 IBI 数
LF_BAND = (0.04, 0.15)
HF_BAND = (0.15, 0.40)
# ------------------------------------------------------------


def load_ground_truth(path):
    rows = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            vals = line.split()
            if vals:
                rows.append(np.array([float(x) for x in vals], dtype=float))
    if len(rows) < 3:
        raise ValueError(f"ground_truth.txt 应有 3 行，实际读到 {len(rows)} 行")
    n = min(len(r) for r in rows[:3])
    ppg, hr_ref, ts = rows[0][:n], rows[1][:n], rows[2][:n]
    return ppg, hr_ref, ts


def uniform_grid(ppg, hr_ref, ts, fs):
    dt = np.diff(ts)
    dt_pos = dt[dt > 1e-6]
    fs_src = 1.0 / np.median(dt_pos) if len(dt_pos) else fs
    # 目测时间戳有 0/跳变，统一按等间隔重采样到 30Hz 帧网格
    dur = float(ts[-1] - ts[0])
    t_u = np.arange(ts[0], ts[-1], 1.0 / fs)
    ppg_u = np.interp(t_u, ts, ppg)
    hr_u = np.interp(t_u, ts, hr_ref)
    return t_u, ppg_u, hr_u, fs_src


def preprocess_ppg(ppg, fs):
    sos = butter(3, [BANDPASS[0] / (fs / 2), BANDPASS[1] / (fs / 2)], btype="bandpass", output="sos")
    return sosfiltfilt(sos, ppg)


def detect_beats(sig, fs):
    prom = PEAK_PROM_RATIO * np.std(sig)
    idx, props = find_peaks(sig, distance=int(PEAK_DIST_S * fs), prominence=prom)
    # 若峰太少（信号幅度不均），放宽显著度再试一次
    if len(idx) < 5:
        idx, props = find_peaks(sig, distance=int(PEAK_DIST_S * fs), prominence=0.08 * np.std(sig))
    # 抛物线插值细化峰位置（亚采样精度）
    t_fine = idx.astype(float)
    for k, i in enumerate(idx):
        if 0 < i < len(sig) - 1:
            y0, y1, y2 = sig[i - 1], sig[i], sig[i + 1]
            denom = (y0 - 2 * y1 + y2)
            if abs(denom) > 1e-12:
                t_fine[k] = i + 0.5 * (y0 - y2) / denom
    return idx, t_fine / fs


def clean_ibi(peak_t):
    """按生理范围迭代剔除异常间期（丢掉造成异常的那个后峰），返回保留下来的峰时刻"""
    keep = list(np.asarray(peak_t, dtype=float))
    i = 0
    while i < len(keep) - 1:
        ibi = keep[i + 1] - keep[i]
        if IBI_RANGE_S[0] <= ibi <= IBI_RANGE_S[1]:
            i += 1
        else:
            keep.pop(i + 1)
    return np.asarray(keep, dtype=float)


def sliding_hr_and_hrv(ibi_t, ibi, t_grid, hr_win, hrv_win, fs):
    """在每个网格时刻，用窗口内落进来的 IBI 计算心率 & HRV（ms 单位）"""
    n = len(t_grid)
    out = {k: np.full(n, np.nan) for k in
           ["hr", "n_ibi", "ibi_mean", "sdnn", "rmssd", "pnn50", "sd1", "sd2"]}
    for j, tc in enumerate(t_grid):
        a = np.searchsorted(ibi_t, tc - hr_win / 2.0)
        b = np.searchsorted(ibi_t, tc + hr_win / 2.0)
        w = ibi[a:b]
        out["n_ibi"][j] = len(w)
        if len(w) >= MIN_IBI_HR:
            out["hr"][j] = 60.0 / np.mean(w)
        if len(w) >= MIN_IBI_HRV:
            wms = w * 1000.0
            m = np.mean(wms)
            sd = np.std(wms, ddof=1)
            d = np.diff(wms)
            rmssd = np.sqrt(np.mean(d ** 2)) if len(d) else np.nan
            out["ibi_mean"][j] = m
            out["sdnn"][j] = sd
            out["rmssd"][j] = rmssd
            out["pnn50"][j] = 100.0 * np.mean(np.abs(d) > 50.0) if len(d) else np.nan
            out["sd1"][j] = np.sqrt(0.5) * rmssd
            out["sd2"][j] = np.sqrt(max(2.0 * sd ** 2 - 0.5 * rmssd ** 2, 0.0))
    return out


def interp_to_frames(x_grid, y_grid, t_frames):
    y = np.asarray(y_grid, dtype=float)
    ok = np.isfinite(y)
    if ok.sum() == 0:
        return np.full(len(t_frames), np.nan)
    if ok.sum() == 1:
        return np.full(len(t_frames), y[ok][0])
    return np.interp(t_frames, x_grid[ok], y[ok])


def global_hrv(ibi, fs_ibi=4.0):
    """整段记录的全局 HRV（时域 + 频域）"""
    ibi_ms = ibi * 1000.0
    d = np.diff(ibi_ms)
    rmssd = float(np.sqrt(np.mean(d ** 2)))
    sdnn = float(np.std(ibi_ms, ddof=1))
    pnn50 = float(100.0 * np.mean(np.abs(d) > 50.0))
    mean_ibi = float(np.mean(ibi_ms))
    mean_hr = 60000.0 / mean_ibi
    sd1 = float(np.sqrt(0.5) * rmssd)
    sd2 = float(np.sqrt(max(2 * sdnn ** 2 - 0.5 * rmssd ** 2, 0.0)))
    res = dict(mean_ibi_ms=mean_ibi, mean_hr_bpm=mean_hr, sdnn_ms=sdnn, rmssd_ms=rmssd,
               pnn50_pct=pnn50, sd1_ms=sd1, sd2_ms=sd2, n_beats=len(ibi) + 1)

    # 频域：IBI -> 4Hz 等间隔 tachogram -> 去趋势 -> Welch PSD
    t_ibi = np.cumsum(np.concatenate([[0.0], ibi]))  # 相对时间，单位 s
    t_ibi = t_ibi[1:]
    if len(t_ibi) >= 8:
        tg = np.arange(t_ibi[0], t_ibi[-1], 1.0 / fs_ibi)
        f = interp1d(t_ibi, ibi_ms, kind="cubic", fill_value="extrapolate")
        xg = detrend(f(tg), type="linear")
        nper = min(256, len(xg))
        fr, psd = welch(xg, fs=fs_ibi, nperseg=nper, detrend=False, scaling="density")
        # 单位换算: ms^2/Hz
        lf_m = (fr >= LF_BAND[0]) & (fr < LF_BAND[1])
        hf_m = (fr >= HF_BAND[0]) & (fr <= HF_BAND[1])
        lf = float(np.trapz(psd[lf_m], fr[lf_m])) if lf_m.sum() > 1 else np.nan
        hf = float(np.trapz(psd[hf_m], fr[hf_m])) if hf_m.sum() > 1 else np.nan
        tot = float(np.trapz(psd[(fr > 0) & (fr <= 0.5)], fr[(fr > 0) & (fr <= 0.5)]))
        res.update(lf_ms2=lf, hf_ms2=hf, lf_hf=(lf / hf if hf and hf > 0 else np.nan),
                   total_power_ms2=tot,
                   lf_nu=float(100 * lf / (lf + hf)) if (lf + hf) > 0 else np.nan,
                   hf_nu=float(100 * hf / (lf + hf)) if (lf + hf) > 0 else np.nan)
        res["_psd"] = (fr, psd)
    return res


def plot_all(outdir, t_u, ppg_raw, ppg_f, peaks_idx, peak_t, ibi_t, ibi,
             hr_u, hr_frame, metrics, glob, fs):
    c_main, c_ref, c_aux = "#1f77b4", "#2ca02c", "#d62728"

    # ---------------- 图1：PPG 波形 + 峰值 + IBI ----------------
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True,
                             gridspec_kw=dict(height_ratios=[1.25, 1]))
    ax = axes[0]
    ax.plot(t_u, ppg_f, color=c_main, lw=1.1, label="滤波后 PPG 波形（0.5–4 Hz）")
    ax.plot(t_u, ppg_raw, color="0.75", lw=0.7, alpha=0.6, label="原始归一化波形")
    ax.plot(peak_t, ppg_f[peaks_idx.astype(int)], "o", ms=4, color=c_aux, label=f"检测到的收缩峰 (n={len(peaks_idx)})")
    ax.set_ylabel("幅值（归一化）")
    ax.set_title("① PPG 真值波形与峰值检测（subject1）")
    ax.legend(loc="upper right", fontsize=9, ncol=1)
    ax.grid(alpha=0.25)

    ax = axes[1]
    ibi_ms = ibi * 1000
    ax.plot(ibi_t, ibi_ms, "-o", ms=3, lw=0.9, color="#9467bd", label="逐拍间期 IBI")
    ax.axhline(np.mean(ibi_ms), ls="--", color=c_aux, lw=1,
               label=f"平均 IBI = {np.mean(ibi_ms):.1f} ms（≈{60000/np.mean(ibi_ms):.1f} bpm）")
    pad = max(30.0, 0.10 * (ibi_ms.max() - ibi_ms.min()))
    ax.set_ylim(ibi_ms.min() - pad, ibi_ms.max() + pad)
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("IBI (ms)")
    ax.set_title("逐拍间期（IBI，峰-峰间期）")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "01_ppg_peaks_ibi.png"), dpi=200)
    plt.close(fig)

    # ---------------- 图2：每帧心率 ----------------
    beat_hr = 60.0 / ibi
    ok = np.isfinite(hr_frame)
    mae = float(np.mean(np.abs(hr_frame[ok] - hr_u[ok]))) if ok.any() else np.nan
    bias = float(np.mean(hr_frame[ok] - hr_u[ok])) if ok.any() else np.nan
    r = float(np.corrcoef(hr_frame[ok], hr_u[ok])[0, 1]) if ok.sum() > 2 else np.nan
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.plot(t_u, hr_u, color=c_ref, lw=2.0, label="参考心率（ground_truth 第 2 行，血氧仪）")
    ax.plot(t_u, hr_frame, color=c_main, lw=1.8, label="由 PPG 波形计算的每帧心率（8 s 滑窗）")
    ax.plot(ibi_t, beat_hr, "o", ms=3.5, color="#ff7f0e", alpha=0.7, label="逐拍瞬时心率 60/IBI")
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("心率 (bpm)")
    ax.set_title("② 每一帧的心率：PPG 推算值 vs 血氧仪参考值")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=9)
    ax.text(0.01, 0.97, f"MAE = {mae:.2f} bpm   偏差 = {bias:+.2f} bpm   r = {r:.3f}",
            transform=ax.transAxes, va="top", fontsize=10,
            bbox=dict(boxstyle="round", fc="#f5f5f5", ec="0.7"))
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "02_hr_per_frame.png"), dpi=200)
    plt.close(fig)

    # ---------------- 图3：每帧 HRV 时域指标 ----------------
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    specs = [("rmssd_ms", "RMSSD (ms)", glob["rmssd_ms"], "#d62728"),
             ("sdnn_ms", "SDNN (ms)", glob["sdnn_ms"], "#1f77b4"),
             ("pnn50_pct", "pNN50 (%)", glob["pnn50_pct"], "#2ca02c")]
    for ax, (k, ylab, gval, col) in zip(axes, specs):
        y = metrics[k]
        okk = np.isfinite(y)
        ax.plot(t_u, y, color=col, lw=1.6, label=f"每帧 {ylab.split(' ')[0]}（{HRV_WIN_S:.0f} s 滑窗）")
        ax.axhline(gval, ls="--", color="0.35", lw=1, label=f"全段均值 = {gval:.1f}")
        ax.set_ylabel(ylab)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right", fontsize=8.5)
    axes[-1].set_xlabel("时间 (s)")
    axes[0].set_title("③ 每一帧的 HRV 时域指标（滑动窗口：20 s，需窗口内 ≥5 个心跳）")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "03_hrv_time_series.png"), dpi=200)
    plt.close(fig)

    # ---------------- 图4：Poincaré 散点图 ----------------
    ibi_ms = ibi * 1000
    x1, x2 = ibi_ms[:-1], ibi_ms[1:]
    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    ax.scatter(x1, x2, s=22, color="#1f77b4", alpha=0.75, edgecolors="white", linewidths=0.4)
    lo, hi = float(np.min(ibi_ms)) - 15, float(np.max(ibi_ms)) + 15
    ax.plot([lo, hi], [lo, hi], ls="--", color="0.5", lw=1, label="等值线 y=x")
    cx = cy = float(np.mean(ibi_ms))
    sd1, sd2 = glob["sd1_ms"], glob["sd2_ms"]
    ell = Ellipse((cx, cy), width=2 * sd2 * 1.0, height=2 * sd1 * 1.0, angle=45,
                  edgecolor="#d62728", fc="none", lw=1.8, label="SD1/SD2 椭圆")
    ax.add_patch(ell)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
    ax.set_xlabel("IBI$_n$ (ms)")
    ax.set_ylabel("IBI$_{n+1}$ (ms)")
    ax.set_title("④ Poincaré 散点图（相邻 IBI 关系）")
    ax.grid(alpha=0.25)
    ax.text(0.03, 0.97, f"SD1 = {sd1:.1f} ms（短期变异）\nSD2 = {sd2:.1f} ms（长期变异）\nSD1/SD2 = {sd1/sd2:.2f}",
            transform=ax.transAxes, va="top", fontsize=9.5,
            bbox=dict(boxstyle="round", fc="#f5f5f5", ec="0.7"))
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "04_poincare.png"), dpi=200)
    plt.close(fig)

    # ---------------- 图5：频域 PSD（LF/HF） ----------------
    fr, psd = glob["_psd"]
    fig, axes = plt.subplots(2, 1, figsize=(11, 7))
    ax = axes[0]
    t_mid = (ibi_t + np.concatenate([[ibi_t[0]], ibi_t[:-1]])) / 2  # 每个 IBI 的起始时间近似
    ax.plot(t_mid, ibi_ms, "-o", ms=3, lw=1.0, color="#9467bd", label="IBI 序列 (ms)")
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("IBI (ms)")
    ax.set_title("⑤ 心率变异性频域分析：tachogram 与功率谱")
    ax.grid(alpha=0.25); ax.legend(loc="upper right", fontsize=9)

    ax = axes[1]
    m = fr <= 0.5
    ax.plot(fr[m], psd[m], color="#1f77b4", lw=1.8)
    ax.fill_between(fr[m], psd[m], color="#1f77b4", alpha=0.25)
    ax.axvspan(LF_BAND[0], LF_BAND[1], color="#ff7f0e", alpha=0.18, label=f"LF 0.04–0.15 Hz：{glob['lf_ms2']:.0f} ms²")
    ax.axvspan(HF_BAND[0], HF_BAND[1], color="#2ca02c", alpha=0.18, label=f"HF 0.15–0.40 Hz：{glob['hf_ms2']:.0f} ms²")
    ax.set_xlim(0, 0.5)
    ax.set_xlabel("频率 (Hz)")
    ax.set_ylabel("PSD (ms²/Hz)")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=9)
    ax.text(0.01, 0.97, f"LF/HF = {glob['lf_hf']:.2f}\nLF nu = {glob['lf_nu']:.1f}%   HF nu = {glob['hf_nu']:.1f}%",
            transform=ax.transAxes, va="top", fontsize=9.5,
            bbox=dict(boxstyle="round", fc="#f5f5f5", ec="0.7"))
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "05_frequency_lf_hf.png"), dpi=200)
    plt.close(fig)

    # ---------------- 图6：总览 dashboard ----------------
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.5))
    ax = axes[0, 0]
    ax.plot(t_u, ppg_f, color=c_main, lw=1.0)
    ax.plot(peak_t, ppg_f[peaks_idx.astype(int)], "o", ms=3, color=c_aux)
    ax.set_title("PPG 波形 + 峰值"); ax.set_xlabel("时间 (s)"); ax.grid(alpha=0.25)

    ax = axes[0, 1]
    ax.plot(t_u, hr_u, color=c_ref, lw=2.0, label="参考心率")
    ax.plot(t_u, hr_frame, color=c_main, lw=1.7, label="PPG 推算")
    ax.set_title("每帧心率"); ax.set_xlabel("时间 (s)"); ax.set_ylabel("bpm")
    ax.grid(alpha=0.25); ax.legend(fontsize=8)

    ax = axes[1, 0]
    ax.plot(t_u, metrics["rmssd_ms"], color="#d62728", lw=1.4, label="RMSSD (ms)")
    ax.plot(t_u, metrics["sdnn_ms"], color="#1f77b4", lw=1.4, label="SDNN (ms)")
    ax.set_title("每帧 HRV（时域）"); ax.set_xlabel("时间 (s)"); ax.set_ylabel("ms")
    ax.grid(alpha=0.25); ax.legend(fontsize=8)

    ax = axes[1, 1]
    ax.scatter(x1, x2, s=14, color="#1f77b4", alpha=0.7)
    ax.plot([lo, hi], [lo, hi], "--", color="0.5", lw=0.8)
    ax.add_patch(Ellipse((cx, cy), 2 * sd2, 2 * sd1, angle=45, edgecolor="#d62728", fc="none", lw=1.5))
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
    ax.set_title("Poincaré 图"); ax.set_xlabel("IBI$_n$ (ms)"); ax.set_ylabel("IBI$_{n+1}$ (ms)")
    ax.grid(alpha=0.25)

    fig.suptitle(
        f"UBFC-rPPG subject1 总览  |  时长 {t_u[-1]-t_u[0]:.1f} s，{glob['n_beats']} 拍  |  平均心率 {glob['mean_hr_bpm']:.1f} bpm  |  "
        f"RMSSD {glob['rmssd_ms']:.1f} ms，SDNN {glob['sdnn_ms']:.1f} ms，pNN50 {glob['pnn50_pct']:.1f}%  |  "
        f"SD1 {sd1:.1f} / SD2 {sd2:.1f} ms  |  LF/HF {glob['lf_hf']:.2f}",
        fontsize=11, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(outdir, "06_summary_dashboard.png"), dpi=200)
    plt.close(fig)
    return dict(hr_mae_bpm=mae, hr_bias_bpm=bias, hr_corr=r)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    default_in = os.path.join(os.path.expanduser("~"), "Desktop", "ground_truth.txt")
    if not os.path.exists(default_in):
        default_in = os.path.join(here, "ground_truth.txt")
    ap.add_argument("--input", default=default_in, help="ground_truth.txt 路径")
    ap.add_argument("--outdir", default=os.path.join(os.path.expanduser("~"), "Desktop", "UBFC_HRV_subject1"),
                    help="输出目录")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    ppg, hr_ref, ts = load_ground_truth(args.input)
    t_u, ppg_u, hr_u, fs_src = uniform_grid(ppg, hr_ref, ts, FS_TARGET)
    fs = FS_TARGET
    ppg_f = preprocess_ppg(ppg_u, fs)
    peaks_idx, peak_t_rel = detect_beats(ppg_f, fs)
    peak_t = peak_t_rel + t_u[0]

    # 剔除异常间期
    keep_t = clean_ibi(peak_t)
    keep_order = np.clip(np.searchsorted(peak_t, keep_t), 0, len(peaks_idx) - 1)
    keep_i = peaks_idx[keep_order]  # 保留下来的峰在 ppg_f 中的采样索引（用于画图）
    # 间期
    ibi = np.diff(keep_t)
    ibi_t = keep_t[1:]  # 间期右端点（当前峰）对应时刻

    t_grid = np.arange(t_u[0], t_u[-1] + 1e-9, GRID_STEP_S)
    grid_res = sliding_hr_and_hrv(ibi_t, ibi, t_grid, HR_WIN_S, HRV_WIN_S, fs)

    N = len(t_u)
    frame = {
        "frame": np.arange(N),
        "time_s": t_u,
        "hr_ref_bpm": hr_u,
        "hr_ppg_bpm": interp_to_frames(t_grid, grid_res["hr"], t_u),
        "ibi_mean_ms": interp_to_frames(t_grid, grid_res["ibi_mean"], t_u),
        "rmssd_ms": interp_to_frames(t_grid, grid_res["rmssd"], t_u),
        "sdnn_ms": interp_to_frames(t_grid, grid_res["sdnn"], t_u),
        "pnn50_pct": interp_to_frames(t_grid, grid_res["pnn50"], t_u),
        "sd1_ms": interp_to_frames(t_grid, grid_res["sd1"], t_u),
        "sd2_ms": interp_to_frames(t_grid, grid_res["sd2"], t_u),
    }
    # 前后端窗口不足的区域留 NaN（避免外推看起来像真值），仅信号本身范围内可用
    # 写 per-frame CSV
    cols = list(frame.keys())
    csv_path = os.path.join(args.outdir, "hr_hrv_per_frame.csv")
    with open(csv_path, "w", encoding="utf-8-sig") as f:
        f.write(",".join(cols) + "\n")
        for i in range(N):
            row = []
            for c in cols:
                v = frame[c][i]
                row.append(f"{int(v)}" if c == "frame" else ("" if not np.isfinite(v) else f"{v:.4f}"))
            f.write(",".join(row) + "\n")

    glob = global_hrv(ibi)
    stats = plot_all(args.outdir, t_u, ppg_u, ppg_f, keep_i, keep_t, ibi_t, ibi, hr_u,
                     frame["hr_ppg_bpm"], frame, glob, fs)

    # 全局指标 CSV
    sum_path = os.path.join(args.outdir, "hrv_summary.csv")
    with open(sum_path, "w", encoding="utf-8-sig") as f:
        f.write("metric,value,unit\n")
        rows = [("duration_s", t_u[-1] - t_u[0], "s"), ("n_frames", N, "frame"),
                ("n_beats", glob["n_beats"], "beat"), ("mean_hr_bpm", glob["mean_hr_bpm"], "bpm"),
                ("mean_ibi_ms", glob["mean_ibi_ms"], "ms"), ("sdnn_ms", glob["sdnn_ms"], "ms"),
                ("rmssd_ms", glob["rmssd_ms"], "ms"), ("pnn50_pct", glob["pnn50_pct"], "%"),
                ("sd1_ms", glob["sd1_ms"], "ms"), ("sd2_ms", glob["sd2_ms"], "ms"),
                ("lf_ms2", glob["lf_ms2"], "ms^2"), ("hf_ms2", glob["hf_ms2"], "ms^2"),
                ("lf_hf", glob["lf_hf"], "-"), ("lf_nu_pct", glob["lf_nu"], "%"),
                ("hf_nu_pct", glob["hf_nu"], "%"),
                ("hr_ppg_vs_ref_mae_bpm", stats["hr_mae_bpm"], "bpm"),
                ("hr_ppg_vs_ref_bias_bpm", stats["hr_bias_bpm"], "bpm"),
                ("hr_ppg_vs_ref_corr", stats["hr_corr"], "-")]
        for k, v, u in rows:
            f.write(f"{k},{v if isinstance(v, int) else round(float(v), 4)},{u}\n")

    print("=== 结果 ===")
    print(f"输入: {args.input}")
    print(f"输出目录: {args.outdir}")
    print(f"采样率(原始时间戳估计): {fs_src:.2f} Hz -> 重采样到 {FS_TARGET:.0f} Hz，共 {N} 帧，时长 {t_u[-1]-t_u[0]:.2f} s")
    print(f"检测到峰: {len(peaks_idx)} 个；有效心跳间期: {len(ibi)} 个")
    print(f"每帧心率 CSV: {csv_path}")
    print(f"全局指标 CSV: {sum_path}")
    print(f"心率对比: MAE={stats['hr_mae_bpm']:.2f} bpm, bias={stats['hr_bias_bpm']:+.2f} bpm, r={stats['hr_corr']:.3f}")
    print(f"全局 HRV: mean HR={glob['mean_hr_bpm']:.1f} bpm | SDNN={glob['sdnn_ms']:.1f} ms | RMSSD={glob['rmssd_ms']:.1f} ms | "
          f"pNN50={glob['pnn50_pct']:.1f}% | SD1={glob['sd1_ms']:.1f} | SD2={glob['sd2_ms']:.1f} ms | "
          f"LF={glob['lf_ms2']:.0f} ms² | HF={glob['hf_ms2']:.0f} ms² | LF/HF={glob['lf_hf']:.2f}")
    print("图像: 01_ppg_peaks_ibi.png, 02_hr_per_frame.png, 03_hrv_time_series.png, 04_poincare.png, "
          "05_frequency_lf_hf.png, 06_summary_dashboard.png")


if __name__ == "__main__":
    main()