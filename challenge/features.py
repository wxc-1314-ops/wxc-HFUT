"""Same causal pipeline for training, replay and camera. All timestamps in seconds."""
from collections import deque
from pathlib import Path
import numpy as np
from scipy.signal import butter,sosfiltfilt,find_peaks,lombscargle
ROOT=Path(__file__).resolve().parents[2]
RAW=ROOT/'inputs/frames'
FEATURE=ROOT/'inputs/ten'
NAMES=['EAR','MAR','PERCLOS','Pitch','Roll','HR','AVNN','SDNN','RMSSD','LF/HF']
WINDOW=900
FS=15
BP=butter(3,[.7,2.5],fs=FS,btype='bandpass',output='sos')
VERSION='cc6-01'
NA=float('nan')

class Eye:
    """Freeze the calibrated reference. Missing detections contribute no votes."""
    def __init__(self):
        self.base=[]
        self.history=deque()
        self.total=0
        self.threshold=NA
    def step(self,t,ear):
        while self.history and self.history[0][0]<=t-60:
            self.total-=self.history.popleft()[1]
        if not np.isfinite(ear):return NA,NA
        if self.base is not None:
            if .12<ear<.65:self.base.append((t,ear))
            if len(self.base)<25 or self.base[-1][0]-self.base[0][0]<5:return NA,NA
            opened=np.percentile(np.array(self.base)[:,1],80)
            # EAR proxy, not a direct measurement of eyelid aperture.
            closed=.4*opened
            self.threshold=closed+.2*(opened-closed)
            self.base=None
        flag=int(ear<self.threshold)
        self.history.append((t,flag))
        self.total+=flag
        return 100*self.total/len(self.history),flag

def pos(rgb):
    """1.6 s POS projection. Overlap-add by diagonal offsets."""
    n=round(FS*1.6)
    frames=np.lib.stride_tricks.sliding_window_view(rgb,n,axis=0)
    x=frames/np.maximum(frames.mean(2,keepdims=True),1e-7)
    s=x[:,1]-x[:,2]
    b=x[:,1]+x[:,2]-2*x[:,0]
    h=s+(s.std(1)/np.maximum(b.std(1),1e-9))[:,None]*b
    h-=h.mean(1,keepdims=True)
    z=np.zeros(len(rgb))
    for k in range(n):z[k:k+len(h)]+=h[:,k]
    return sosfiltfilt(BP,z)

def pulse(samples):
    # Returns 5 pulse features, spectral concentration, PRV duration, diagnostic.
    result=np.full(5,np.nan)
    if len(samples)<80:return result,0,0,'预热'
    a=np.array(samples)
    t=a[:,0]
    span=t[-1]-t[0]
    if span<9.9 or len(t)/span<6:return result,0,0,'预热或帧率低'
    grid=t[-1]-np.arange(int(span*FS)+1)[::-1]/FS
    y=pos(np.stack([np.interp(grid,t,c) for c in a[:,1:].T],axis=1))
    recent=y[-30*FS:]
    if recent.std()<1e-6:return result,0,0,'无脉搏信号'
    f=np.fft.rfftfreq(2048,1/FS)
    power=np.abs(np.fft.rfft((recent-recent.mean())*np.hanning(len(recent)),2048))**2
    band=(f>=.7)&(f<=2.5)
    freq=f[band][power[band].argmax()]
    q=power[(np.abs(f-freq)<.10)&band].sum()/max(1e-16,power[band].sum())
    if q<.18:return result,q,0,'频谱分散'
    result[0]=60*freq
    peaks=find_peaks(y,distance=max(1,int(.60*FS/freq)),prominence=.45*recent.std())[0]
    if len(peaks)<8:return result,q,0,'搏间期不足'
    l,m,r=y[peaks-1],y[peaks],y[peaks+1]
    beats=(peaks+.5*(l-r)/(l-2*m+r))/FS
    d=np.diff(beats)*1000
    valid=(d>=400)&(d<=1430)&(abs(d-np.median(d))<.35*np.median(d))
    last=beats[:-1]>=max(0,span-30)
    mask=valid&last
    good=d[mask]
    diff=np.diff(d)[mask[1:]&mask[:-1]]
    if len(diff)<7 or good.sum()<min(30,span)*600 or abs(60000/good.mean()-result[0])>15:
        return result,q,0,'搏间期不稳'
    result[1:4]=good.mean(),good.std(ddof=1),np.sqrt(np.mean(diff**2))
    if span<90 or d[valid].sum()<span*600:return result,q,0,'长窗不足'
    x=d[valid]
    if x.std()<.001:return result,q,0,'间期变化不足'
    hz=np.arange(.04,.401,.005)
    p=lombscargle(beats[1:][valid],x-x.mean(),2*np.pi*hz)
    low=p[hz<.15].sum()
    high=p[hz>=.15].sum()
    if high<1e-8:return result,q,0,'高频能量不足'
    result[4]=low/high
    return result,q,span,'有效'

class Tracker:
    def __init__(self):
        self.eye=Eye()
        self.rgb=deque()
        self.last=-10
        self.prev=-1
        self.p=np.full(5,np.nan)
        self.q=self.span=0
        self.status='预热'
    def push(self,row):
        t,ear,mar,pitch,roll,r,g,b=row[:8]
        if t<=self.prev:raise ValueError('timestamps must increase')
        self.prev=t
        pct,flag=self.eye.step(t,ear)
        if self.rgb and t-self.rgb[-1][0]>.45:
            self.rgb.clear()
            self.p=np.full(5,np.nan)
            self.q=self.span=0
            self.status='重新采集'
        self.updated=False
        if np.isfinite(r+g+b):
            self.rgb.append((t,r,g,b))
            while self.rgb[0][0]<t-120:self.rgb.popleft()
            if t-self.last>=1-1e-6:
                self.p,self.q,self.span,self.status=pulse(self.rgb)
                self.last=t
                self.updated=True
            p=self.p
        else:p=[NA]*5
        return [ear,mar,pct,pitch,roll,*p],[flag,self.eye.threshold,self.q,self.span]

def usable(x):
    if len(x)!=WINDOW:return False
    valid=np.isfinite(x)
    # Do not infer from absent modalities, or through extended gaps.
    return bool(valid[:,:5].all(axis=1).mean()>=.9 and valid[:,5].mean()>=.55
                and valid[:,6:9].all(axis=1).mean()>=.25 and valid[:,9].mean()>=.10
                and valid[-1,:6].all() and valid[-min(50,len(x)):,9].any())

def build(path):
    dst=FEATURE/path.name
    if dst.exists() and str(np.load(dst)['version'])==VERSION:return
    raw=np.load(path)['raw']
    state=Tracker()
    values,meta=map(np.array,zip(*(state.push(r) for r in raw)))
    dst.parent.mkdir(exist_ok=True,parents=True)
    tmp=dst.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,t=raw[:,0],x=values,meta=meta,version=VERSION)
    tmp.replace(dst)
    print(path.stem,'N',len(raw),'seconds',round(raw[-1,0]),'valid fractions',
          np.round(np.isfinite(values[:,[0,5,6,9]]).mean(0),2),'windows',
          sum(usable(values[i-WINDOW:i]) for i in range(WINDOW,len(raw)+1,WINDOW)),flush=True)

if __name__=='__main__':
    import sys,time
    seen=set()
    start=time.monotonic()
    while True:
        for p in sorted(RAW.glob('??_*.npz')):
            if p not in seen and p.stem.split('_',1)[1] in ('0','5','10','10_1','10_2'):
                build(p)
                seen.add(p)
                start=time.monotonic()
        if '--watch' not in sys.argv or time.monotonic()-start>240:break
        time.sleep(5)
