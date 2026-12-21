"""Same causal pipeline for training, replay and camera. All timestamps in seconds."""
from collections import deque
from pathlib import Path
import hashlib
import os
import scipy
import numpy as np
from scipy.signal import butter,sosfiltfilt,find_peaks,lombscargle
BASE=Path(__file__).resolve().parents[2]
ROOT=Path(os.environ.get('HFUT_RUN_DIR',BASE/'framework_v2'))
RAW=ROOT/'inputs/frames'
FEATURE=ROOT/'inputs/ten'
NAMES=['EAR','MAR','PERCLOS','Pitch','Roll','HR','AVNN','SDNN','RMSSD','LF/HF']
WINDOW=900
FS=15
BP=butter(3,[.7,2.5],fs=FS,btype='bandpass',output='sos')
VERSION='cc6-02'
SECONDS=WINDOW//FS
STRIDE=2*FS
MAX_GAP=.45
MAX_AGE=.14
NA=float('nan')

class Eye:
    """Freeze the calibrated reference. Missing detections contribute no votes."""
    def __init__(self):
        self.base=[]
        self.opened=NA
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
            self.opened=opened=np.percentile(np.array(self.base)[:,1],80)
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
    if span<29.8:return result,q,0,'积累间期'
    if len(peaks)<8:return result,q,0,'搏间期不足'
    l,m,r=y[peaks-1],y[peaks],y[peaks+1]
    denom=l-2*m+r
    correction=np.divide(.5*(l-r),denom,out=np.zeros_like(l),where=np.abs(denom)>1e-12)
    beats=(peaks+correction.clip(-.5,.5))/FS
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

class Pose:
    """Reject PnP flips before they enter either calibration or the model."""
    def __init__(self):
        self.samples=deque(maxlen=3)
        self.rejected=0

    def step(self,t,pitch,roll):
        if not np.isfinite(pitch+roll):return NA,NA
        if self.samples and t-self.samples[-1][0]>MAX_GAP:self.samples.clear()
        acceptable=abs(pitch)<=70 and abs(roll)<=65
        if self.samples:
            when,p,r=self.samples[-1]
            acceptable &= max(abs(pitch-p),abs(roll-r)) <= max(12,240*(t-when))
        if not acceptable:
            self.rejected+=1
            return NA,NA
        self.samples.append((t,pitch,roll))
        if len(self.samples)<3:return pitch,roll
        return tuple(sorted(item[j] for item in self.samples)[1] for j in (1,2))


class Tracker:
    """One original row per frame, including invalid rows. All state is session-local."""
    def __init__(self):
        self.prev=-1
        self.segment=0
        self.rejected=0
        self.reset()

    def reset(self):
        self.eye=Eye()
        self.pose=Pose()
        self.neutral=[]
        self.reference=None
        self.rgb=deque()
        self.last=-10
        self.last_seen=None
        self.p=np.full(5,np.nan)
        self.q=self.span=0
        self.status='预热'

    def push(self,row):
        t,ear,mar,pitch,roll,r,g,b=row[:8]
        if not np.isfinite(t) or t<=self.prev or t<0:raise ValueError('时间戳须为非负严格递增值')
        self.prev=t
        if self.last_seen is not None and t-self.last_seen>MAX_GAP:
            self.reset()
            self.segment+=1
            self.status='重新采集'
        if not (0<ear<.85 and 0<=mar<2.5):
            ear=mar=pitch=roll=r=g=b=NA
        else:self.last_seen=t
        raw_pose=np.isfinite(pitch+roll)
        pitch,roll=self.pose.step(t,pitch,roll)
        self.rejected+=int(raw_pose and not np.isfinite(pitch))
        pct,flag=self.eye.step(t,ear)
        if self.reference is None and np.isfinite(pitch+roll):
            self.neutral.append((pitch,roll))
            if len(self.neutral)>1500:self.neutral=self.neutral[-1000:]
            if np.isfinite(self.eye.opened) and len(self.neutral)>=25:
                self.reference=(self.eye.opened,*np.median(self.neutral,axis=0))
                self.neutral.clear()
        if self.rgb and t-self.rgb[-1][0]>MAX_GAP:
            self.rgb.clear()
            self.p=np.full(5,np.nan)
            self.last=-10
            self.q=self.span=0
            self.status='重新采集'
            self.segment+=1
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
        self.reason=('无人脸' if not np.isfinite(ear) else '姿态无效' if not np.isfinite(pitch+roll)
                     else '皮肤颜色无效' if not np.isfinite(r+g+b) else '校准中' if self.reference is None
                     else self.status)
        return [ear,mar,pct,pitch,roll,*p],[flag,self.eye.threshold,self.q if np.isfinite(r+g+b) else NA,
                                           self.span if np.isfinite(r+g+b) else 0]

    def calibrated(self,values):
        # Neutral, early-session geometry only. No future data, external label or extra channel.
        v=list(values)
        if self.reference is None:
            v[:5]=[NA]*5
        else:
            opened,base_pitch,base_roll=self.reference
            v[0]/=opened
            v[3]-=base_pitch
            v[4]-=base_roll
        return v


class Timeline:
    """The kth clock tick ends at k/FS. Select the latest observation at or before it."""
    def __init__(self):
        self.state=Tracker()
        self.previous=None
        self.k=0

    def advance(self,row):
        v,meta=self.state.push(row)
        t=float(row[0])
        now=(t,self.state.calibrated(v),self.state.segment)
        end=int(np.floor(t*FS+1e-8))
        ticks=[]
        # Do not synthesize minutes of rows after a paused camera or corrupt timestamp.
        if self.previous is None or t-self.previous[0]>MAX_GAP:
            self.k=max(self.k,int(np.ceil(t*FS-1e-8))-1)
        while self.k<end:
            self.k+=1
            at=self.k/FS
            last=now if t<=at+1e-9 else self.previous
            if last is not None:
                ticks.append((self.k,last[1] if at-last[0]<=MAX_AGE else [NA]*10,last[2],last[0]))
        self.previous=now
        return v,meta,ticks


def quality(x):
    if np.shape(x)!=(WINDOW,10):return '时间窗不足'
    valid=np.isfinite(x)
    face=valid[:,:5].all(1)
    if not valid[-1,:6].all():return '当前信号不足'
    if face.mean()<.90:return '行为覆盖不足'
    if valid[:,5].mean()<.55:return '心率覆盖不足'
    if valid[:,6:9].all(1).mean()<.25:return '间期覆盖不足'
    if valid.all(1).mean()<.10:return '完整十维覆盖不足'
    if not valid[-2*FS:,9].any():return '近期长窗信号不足'
    return '有效'


def usable(x):
    return quality(x)=='有效'


class Windows:
    """Consume consecutive clock ticks. A discontinuity invalidates prior evidence."""
    def __init__(self):
        self.data=deque(maxlen=WINDOW)
        self.segment=None
        self.k=0

    def append(self,tick):
        k,v,segment,_=tick
        reset=self.segment!=segment or k!=self.k+1
        if reset:self.data.clear()
        self.segment,self.k=segment,k
        self.data.append(v)
        return reset

    def view(self):
        return np.asarray(self.data,dtype=np.float32)


def feature_version():
    h=hashlib.sha256(Path(__file__).read_bytes().replace(b'\r\n',b'\n'))
    h.update(str((VERSION,FS,WINDOW,np.__version__,scipy.__version__)).encode())
    return h.hexdigest()


def raw_id(path):
    h=hashlib.sha256()
    with path.open('rb') as src:
        for chunk in iter(lambda:src.read(1024**2),b''):h.update(chunk)
    return h.hexdigest()


def read_raw(path):
    from vision import extraction_id
    with np.load(path,allow_pickle=False) as d:
        if 'extraction' not in d or str(d['extraction'])!=extraction_id():
            raise ValueError(f'原始缓存版本过期，请重新提取 {path}')
        raw=d['raw']
        if raw.ndim!=2 or raw.shape[1]!=11 or not len(raw) or not np.isfinite(raw[:,0]).all() or not (np.diff(raw[:,0])>0).all():
            raise ValueError(f'原始时间轴异常 {path}')
        return raw,int(d['angle']),str(d['sha256'])


def build(path,dest=FEATURE):
    dst=dest/path.name
    raw_hash=raw_id(path)
    sig=feature_version()
    if dst.exists():
        try:
            with np.load(dst,allow_pickle=False) as d:
                if (str(d['signature'])==sig and str(d['raw_hash'])==raw_hash
                    and len(d['k'])==len(d['x'])==len(d['segment']) and d['x'].shape[1]==10):
                    return dst
        except Exception as exc:print(dst.name,'重建损坏缓存',exc)
    raw,angle,sha=read_raw(path)
    clock=Timeline()
    grid=[]
    for row in raw:
        _,_,ticks=clock.advance(row)
        grid.extend(ticks)
    if not grid:raise ValueError(f'视频太短 {path}')
    k,x,seg,used=map(np.asarray,zip(*grid))
    if np.any(used>k/FS+1e-8):raise RuntimeError('检测到未来帧')
    if raw_id(path)!=raw_hash:raise ValueError('原始缓存已变动，请重试')
    dest.mkdir(exist_ok=True,parents=True)
    tmp=dst.with_suffix(f'.{os.getpid()}.tmp')
    try:
        with tmp.open('wb') as out:
            np.savez_compressed(out,t=k/FS,k=k,x=x.astype('float32'),used=used,segment=seg,
                                version=VERSION,signature=sig,raw_hash=raw_hash,sha256=sha,angle=angle,
                                frames=len(raw),duration=raw[-1,0],pose_rejected=clock.state.rejected)
        tmp.replace(dst)
    finally:
        tmp.unlink(missing_ok=True)
    print(path.stem,'N',len(raw),'ticks',len(x),'segments',seg[-1]+1,
          'valid EAR/HR/AVNN/LF',np.round(np.isfinite(x[:,[0,5,6,9]]).mean(0),2),
          'pose rejected',clock.state.rejected,flush=True)
    return dst


if __name__=='__main__':
    import argparse,time
    arg=argparse.ArgumentParser()
    arg.add_argument('--watch',type=int,default=0,help='idle timeout in seconds')
    args=arg.parse_args()
    seen={}
    start=time.monotonic()
    while True:
        for p in sorted(RAW.glob('??_*.npz')):
            token=(p.stat().st_mtime_ns,p.stat().st_size)
            if seen.get(p)!=token and p.stem.split('_',1)[1] in ('0','5','10','10_1','10_2'):
                build(p)
                seen[p]=token
                start=time.monotonic()
        if not args.watch or time.monotonic()-start>args.watch:break
        time.sleep(5)
    if not seen:raise RuntimeError('没有原始缓存，请先运行 extract.py')
