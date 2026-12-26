"""Adapted from KegangWangCCNU/open-rppg rppg/main.py. See OPEN_RPPG_LICENSE."""
import numpy as np
try:
    import heartpy as hp
except ModuleNotFoundError as exc:
    if exc.name!='heartpy':raise
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).resolve().parents[1]/'FacePhys_Research/deps'))
    import heartpy as hp
from scipy.signal import welch, butter, filtfilt, find_peaks
from scipy.interpolate import CubicSpline
from scipy.sparse import diags, eye
from scipy.sparse.linalg import spsolve

def SQI(signal, sr=30, min_freq=0.5, max_freq=3.0, window_size=10):
    def _SQI(signal, sr=sr, min_freq=min_freq, max_freq=max_freq):
        n = len(signal)
        if n < 2:
            return 0.0
        signal = signal - np.mean(signal)
        signal = signal / (np.std(signal) + 1e-8)
        autocorr = np.correlate(signal, signal, mode='full')
        autocorr = autocorr[n-1:]
        autocorr = autocorr / autocorr[0]
        min_lag = max(1, int(sr / max_freq))
        max_lag = min(len(autocorr)-1, int(sr / min_freq))
        if min_lag >= max_lag or max_lag <= min_lag:
            return 0.0
        target_autocorr = autocorr[min_lag:max_lag+1]
        peak_value = np.max(target_autocorr)
        return max(0.0, min(1.0, peak_value))
    window_len = round(window_size * sr)
    steps = int(len(signal)/window_len)+1
    stride = int((len(signal)-window_len)/(steps-1)) if steps>1 else 0
    sqis = []
    for i in range(steps):
        i *= stride
        sqi = _SQI(signal[i:i+window_len], sr, min_freq, max_freq)
        sqis.append(sqi)
    return np.mean(sqis) if sqis else 0.0

def get_hr(y, sr=30, min=30, max=180):
    p, q = welch(y, sr, nfft=20000, nperseg=np.min((len(y)-1, int(256/30*sr))))
    return p[(p>min/60)&(p<max/60)][np.argmax(q[(p>min/60)&(p<max/60)])]*60

def get_prv(y, ts=None, sr=30):
    '''
    if ts is not None and len(ts)>2:
        y, ts = np.array([(y[i], ts[i]) for i in range(len(y)-1) if ts[i]!=ts[i+1]]+[(y[-1], ts[-1])]).T
        y = CubicSpline(ts, y)(np.linspace(ts[0], ts[-1], round((ts[-1]-ts[0])*120)))
        sr = 120
    '''
    m, n = hp.process(y, sr, high_precision=True, clean_rr=True)
    rr_intervals = m['RR_list'][np.where(1-np.array(m['RR_masklist']))]/1000
    t = np.cumsum(rr_intervals)
    resampled_rate = 4 
    #signal = resample(rr_intervals, int(t[-1]*resampled_rate)) 
    signal = CubicSpline(t, rr_intervals)(np.arange(0, t[-1], 1/resampled_rate))
    f, Pxx = welch(signal, fs=resampled_rate, nperseg=min(len(signal), 256), nfft=4096)
    VLF = Pxx[(f >= 0.0033) & (f < 0.04)].sum()
    LF  = Pxx[(f >= 0.04)   & (f < 0.15)].sum()
    HF  = Pxx[(f >= 0.15)   & (f < 0.4)].sum()
    TP  = VLF + LF + HF
    return {**n, 'intervals': m['RR_list'], 'masks':m['RR_masklist'], **{'VLF':VLF, 'TP':TP, 'HF':HF, 'LF':LF, 'LF/HF':LF/HF}}

def norm_bvp(bvp, sr=30):
    bvp_ = []
    _ = np.nan
    for i in bvp:
        if np.isnan(i):
            bvp_.append(_)
        else:
            bvp_.append(i)
            _ = i
    if np.isnan(bvp_[0]):
        for i in bvp_:
            if not np.isnan(i):
                _ = i
                break
        n = 0
        while 1:
            if n>=len(bvp_) or not np.isnan(bvp_[0]):
                break
            bvp_[n] = _
            n += 1
    bvp_ = np.array(bvp_)
    bvp_ = detrend(bvp_, sr=sr)
    mean, std = np.mean(bvp_), np.std(bvp_)
    bvp_ = (bvp_-mean)/std
    prominence = (1.5, None)
    peaks = np.sort(np.concatenate([find_peaks(bvp_, prominence=prominence, distance=0.25*sr)[0], find_peaks(-bvp_, prominence=prominence, distance=0.25*sr)[0]]))
    l = [((x-(np.max(x)+np.min(x))/2)/(np.max(x)-np.min(x))) for x in (bvp_[a:b] for a, b in zip(peaks, peaks[1:]+1))]
    bvp = np.concatenate([i[:-1] for i in l[:-1]]+l[-1:])
    bvp = (bvp-np.mean(bvp))/np.std(bvp)
    bvp_[peaks[0]:peaks[-1]+1] = bvp
    return np.clip(bvp_, -2, np.max(bvp))

def detrend(signal, min_freq=0.5, sr=30):
    Lambda = 50*(sr/30)**2*(0.5/min_freq)**2
    signal_length = signal.shape[0]
    diags_data = [
        np.ones(signal_length - 2),
        -2 * np.ones(signal_length - 2),
        np.ones(signal_length - 2)
    ]
    offsets = [0, 1, 2]
    D = diags(diags_data, offsets, shape=(signal_length-2, signal_length), format='csc')
    H = eye(signal_length, format='csc')
    DTD = D.T @ D
    A = H + (Lambda ** 2) * DTD
    x = spsolve(A, signal)
    filtered_signal = signal - x
    return filtered_signal

def bandpass_filter(data, lowcut=0.5, highcut=3, fs=30, order=3):
    b, a = butter(order, [lowcut, highcut], fs=fs, btype='band')
    return filtfilt(b, a, data)

