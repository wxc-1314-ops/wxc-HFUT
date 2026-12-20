"""PRV estimates. All thresholds are engineering defaults for the 12.5 Hz D2 stream."""
from dataclasses import dataclass
import numpy as np
from scipy.signal import find_peaks,periodogram

@dataclass(frozen=True)
class Config:
    fs: float=12.5
    band: tuple=(.75,3.)
    prominence: float=.4
    old_distance: int=5
    min_ms: float=333.33
    max_ms: float=1333.34
    refractory: float=.65
    deviation: float=.32
    min_count: int=12
    min_run: float=8.
    max_reject: float=.22
    max_disagreement: float=10.
    min_coverage: float=.74
    spectral_min: int=1125
    min_lf_span: float=82.
    min_support: float=.50
    strong_support: float=.85
    min_pairs: int=10
    max_spectral_gap: float=4.
    max_missing: float=.20
    lf_count: int=60
    max_gap: float=1.36
    interpolation: int=4
    bands: tuple=(.04,.15,.40)
    power_floor: float=1e-8
    match_ms: float=120.
    flat_seconds: float=.48
C=Config()

def analyze(x,stage=3,c=C):
    x=np.asarray(x,float)
    f,p=periodogram(x,c.fs,window='hann',nfft=1500)
    band=(f>=c.band[0])&(f<=c.band[1])
    freq=f[band][p[band].argmax()]
    distance=c.old_distance
    if stage:
        distance=max(distance,round(c.refractory*c.fs/freq))
    prom=c.prominence*np.median(abs(x))
    peaks=find_peaks(x,distance=distance,prominence=prom)[0]
    if stage>=3 and np.any(np.diff(x)==0):
        # Exclude edge extrema caused by truncation at a frozen sample run.
        edges=np.flatnonzero(np.diff(np.r_[False,np.diff(x)==0,False]))
        for left,right in edges.reshape(-1,2):
            if right-left>=round(c.flat_seconds*c.fs):
                peaks=peaks[(peaks<left-1)|(peaks>right+1)]
    l,m,r=x[peaks-1],x[peaks],x[peaks+1]
    t=(peaks+.5*(l-r)/(l-2*m+r))/c.fs
    d=np.diff(t)*1000
    reasons=np.full(len(d),'',object)
    reasons[(d<c.min_ms)|(d>c.max_ms)]='间期范围'
    if stage>=2 and len(d):
        # A robust local reference, excluding the tested interval itself.
        pad=np.pad(d,3,mode='reflect')
        near=np.lib.stride_tricks.sliding_window_view(pad,7)
        ref=np.median(near[:,[0,1,2,4,5,6]],axis=1)
        reasons[(reasons=='')&(abs(d-ref)>c.deviation*ref)]='局部离群'
        flat=np.convolve((np.diff(x)==0).astype(int),np.ones(round(c.flat_seconds*c.fs)),mode='same')
        counts=np.r_[0,np.cumsum(flat>=round(c.flat_seconds*c.fs))]
        reasons[np.diff(counts[peaks])>0]='信号中断'
    result=summarize(t,reasons,len(x)/c.fs,freq*60,c)
    result.update(peaks=peaks,distance=distance,prom=prom)
    return result

def summarize(t,reasons,duration,bpm,c=C):
    d=np.diff(t)*1000
    valid=reasons==''
    j=np.flatnonzero(valid)
    z=d[j]
    diff=np.diff(d)[valid[1:]&valid[:-1]]
    av=z.mean() if len(z) else None
    hr=60000/av if av else None
    sd=z.std(ddof=1) if len(z)>1 else None
    rm=np.sqrt(np.mean(diff**2)) if len(diff) else None
    runs=np.split(j,np.where(np.diff(j)>1)[0]+1)
    longest=max(runs,key=lambda a:d[a].sum())
    span=d[longest].sum()/1000
    frac=len(z)/max(1,len(d))
    coverage=z.sum()/1000/duration
    why=[]
    if len(z)<c.min_count or not len(diff):why.append('间期少')
    if frac<1-c.max_reject:why.append('剔除过多')
    if span<c.min_run or coverage<c.min_coverage:why.append('覆盖不足')
    if hr and abs(hr-bpm)>c.max_disagreement:why.append('时频分歧')
    return dict(t=t,d=d,j=j,valid=valid,reasons=reasons,hr=hr,values=[av,sd,rm],
                freq=bpm,span=span,coverage=coverage,why='、'.join(why),longest=longest)

def prv_status(a,c=C):
    # A warning is carried through to both the desktop and the workbook.
    if a['why']:
        return False,a['why']
    if a['support']<c.min_support:
        return False,'跨支支持低'
    if (a['valid'][1:] & a['valid'][:-1]).sum()<c.min_pairs:
        return False,'连续对少'
    if a['support']<c.strong_support or a['coverage']<.9:
        return True,'初估·需复核'
    return True,'双支支持'

def frequency_ratio(a,c=C):
    from scipy.signal import lombscargle
    j=a['j']
    t=((a['t'][1:]+a['t'][:-1])/2)[j]
    if len(j)<c.lf_count or t[-1]-t[0]<c.min_lf_span:
        return None,'跨度不足'
    if a['coverage']<1-c.max_missing or np.diff(t).max()>c.max_spectral_gap:
        return None,'间期缺口'
    ok,status=prv_status(a,c)
    if not ok:return None,status
    # Use actual interval midpoints, with no interpolation across dropped beats.
    t=t-t[0]
    y=a['d'][j]
    y=y-np.polyval(np.polyfit(t,y,1),t)
    l,m,h=c.bands
    f=np.linspace(l,h,181)
    p=lombscargle(t,y,2*np.pi*f)
    low=f<=m
    high=f>=m
    hf=np.trapz(p[high],f[high])
    if hf<=c.power_floor:return None,'高频功率不足'
    return np.trapz(p[low],f[low])/hf,'初估·不等距谱'
class Estimates(list):
    def __init__(self,values,flags):
        super().__init__(values)
        self.flags=flags

def quality(v):
    return [v.flags[i] or '通过' for i in (0,1,4)]
