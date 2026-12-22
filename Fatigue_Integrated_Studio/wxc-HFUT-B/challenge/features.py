"""Same causal pipeline for training, replay and camera. All timestamps in seconds."""
from collections import deque
from pathlib import Path
import hashlib
import os
import scipy
import numpy as np
from scipy.signal import butter,sosfiltfilt,find_peaks,lombscargle
BASE=Path(__file__).resolve().parents[2]
ROOT=Path(os.environ.get('HFUT_B_RUN_DIR',BASE/'run'))
RAW=ROOT/'inputs/frames'
FEATURE=ROOT/'inputs/ten'
NAMES=['EAR','MAR','PERCLOS','Pitch','Roll','HR','AVNN','SDNN','RMSSD','LF/HF']
WINDOW=900
FS=15
BP=butter(3,[.7,2.5],fs=FS,btype='bandpass',output='sos')
VERSION='hfut-b-01'
SECONDS=WINDOW//FS
STRIDE=2*FS
MAX_GAP=.45
MAX_AGE=.14
NA=float('nan')

INDEX=BASE/'index'
P80_SECONDS=4.0        # 60 sample periods at 15 Hz. Count original, valid frames.
LF_SECONDS=300.0
SHORT=35.0


class Eye:
    """Estimate open and closed EAR from past valid observations without state labels.

    Keep the original EAR in the network. Express P80 as an EAR proxy, not an
    optical measurement of eyelid coverage. Only the PERCLOS threshold depends
    on this reference. A dark/noisy first five seconds cannot set it forever.
    """
    def __init__(self):
        self.base=deque()
        self.history=deque()
        self.total=0
        self.opened=self.closed=self.threshold=NA
        self.last_fit=-2.
        self.support=0

    def step(self,t,ear,good=True):
        while self.history and self.history[0][0]<=t-P80_SECONDS:
            self.total-=self.history.popleft()[1]
        while self.base and self.base[0][0]<t-90:self.base.popleft()
        if not np.isfinite(ear):return NA,NA
        if good and .055<ear<.47:
            self.base.append((t,ear))
        if t-self.last_fit>=1:
            self.last_fit=t
            self.support=len(self.base)
            if self.support>=25 and t-self.base[0][0]>=3:
                # Clipped prior stabilises the scale for people already sleepy
                # during the first seconds. Only past high-quality frames count.
                a=np.fromiter((r[1] for r in self.base),float)
                bottom,top=np.percentile(a,[1,92])
                candidate=float(np.clip(top,.25,.36))
                if not np.isfinite(self.opened):self.opened=candidate
                else:
                    rate=.25 if candidate>self.opened else .012
                    self.opened+=rate*(candidate-self.opened)
                # The lower tail need not contain a true full blink.
                # Shrink to the bounded proxy if the two states do not separate.
                ratio=bottom/self.opened
                target=self.opened*(max(.38,ratio) if ratio<.59 else .54)
                self.closed=target if not np.isfinite(self.closed) else .9*self.closed+.1*target
                self.closed=min(.6*self.opened,max(.35*self.opened,self.closed))
                self.threshold=self.opened-.80*(self.opened-self.closed)
        if not np.isfinite(self.threshold):return NA,NA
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
    low=p[np.round(hz,4)<.15].sum()
    high=p[np.round(hz,4)>=.15].sum()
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
    """Keep a face clock, and reset the pulse history independently on RGB gaps."""
    def __init__(self):
        self.prev=-1
        self.segment=0
        self.rejected=0
        self.reset()

    def reset(self):
        self.eye=Eye()
        self.pose=Pose()
        self.neutral=deque(maxlen=600)
        self.reference=None
        self.last_seen=None
        self.reset_rgb()

    def reset_rgb(self):
        self.rgb=deque()
        self.recent_rgb=deque()
        self.p=np.full(5,np.nan)
        self.last=self.last_lf=-100.
        self.lf=NA
        self.q=self.span=self.motion=0.
        self.status='预热'
        self.gain=[0.]*5

    def _pulse(self,t,r,g,b):
        if self.rgb and t-self.rgb[-1][0]>MAX_GAP:self.reset_rgb()
        self.updated=False
        if not np.isfinite(r+g+b):return [NA]*5
        if self.rgb:
            old=self.rgb[-1]
            jump=max(abs(r-old[1]),abs(g-old[2]),abs(b-old[3]))
            self.motion=.9*self.motion+.1*jump
        self.rgb.append((t,r,g,b))
        self.recent_rgb.append((t,r,g,b))
        while self.rgb[0][0]<t-LF_SECONDS:self.rgb.popleft()
        while self.recent_rgb[0][0]<t-SHORT:self.recent_rgb.popleft()
        if t-self.last>=1-1e-6:
            refresh=t-self.rgb[0][0]>=90 and t-self.last_lf>=8
            p,q,span,status=pulse(self.rgb if refresh else self.recent_rgb)
            if refresh:
                self.lf=p[4]
                self.span=span
                self.last_lf=t
            if np.isfinite(p[1]) and t-self.last_lf<=10 and np.isfinite(self.lf):
                p[4]=self.lf
                status='长窗积累中' if self.span<LF_SECONDS-1 else '有效'
            if not refresh and not np.isfinite(p[1]):status='间期不足' if np.isfinite(p[0]) else status
            # Spectral concentration and frequency/beat agreement are signal
            # reliability checks. They are not another learned input or label.
            spectral=min(1.,max(0.,(q-.18)/.42))
            stability=1/(1+(self.motion/5.)**2)
            a=spectral*stability if np.isfinite(p[0]) else 0.
            rr=0.
            if np.isfinite(p[1]):
                agreement=max(0.,1-abs(60000/p[1]-p[0])/15)
                rr=a*agreement
            lf=rr*min(1.,self.span/LF_SECONDS) if np.isfinite(p[4]) else 0.
            self.gain=[a,rr,rr,rr,lf]
            self.p,self.q,self.last,self.updated,self.status=p,q,t,True,status
        return self.p

    def push(self,row):
        t,ear,mar,pitch,roll,r,g,b=row[:8]
        if not np.isfinite(t) or t<=self.prev or t<0:raise ValueError('时间戳须为非负严格递增值')
        self.prev=t
        if self.last_seen is not None and t-self.last_seen>MAX_GAP:
            self.reset()
            self.segment+=1
        visible=np.isfinite(ear+mar) and 0<ear<.85 and 0<=mar<2.5
        if not visible:
            ear=mar=pitch=roll=r=g=b=NA
        else:self.last_seen=t
        raw_pose=np.isfinite(pitch+roll)
        pitch,roll=self.pose.step(t,pitch,roll)
        self.rejected+=int(raw_pose and not np.isfinite(pitch))
        pose_ok=np.isfinite(pitch+roll)
        if self.reference is None and pose_ok and abs(roll)<38 and abs(pitch)<58:
            self.neutral.append((pitch,roll))
        if self.reference is None and len(self.neutral)>=25:
            self.reference=(NA,*np.median(self.neutral,axis=0))
            self.neutral.clear()
        centered=False
        if pose_ok and self.reference is not None:
            _,bp,br=self.reference
            centered=abs(pitch-bp)<18 and abs(roll-br)<18
        pct,flag=self.eye.step(t,ear,good=centered and mar<.35)
        if self.reference is not None:
            self.reference=(self.eye.opened,*self.reference[1:])
        p=self._pulse(t,r,g,b)
        face=1. if centered else .65 if pose_ok else .35
        self.conf=[face,face,face,float(pose_ok),float(pose_ok),*self.gain]
        if not visible:self.conf=[0.]*10
        if not np.isfinite(r+g+b):self.conf[5:]=[0.]*5
        self.reason=('无人脸' if not visible else '姿态无效' if not pose_ok
                     else '眼部校准中' if not np.isfinite(self.eye.opened)
                     else '皮肤颜色无效' if not np.isfinite(r+g+b) else self.status)
        return [ear,mar,pct,pitch,roll,*p],[flag,self.eye.threshold,self.q if np.isfinite(r+g+b) else NA,
                                           self.span if np.isfinite(p[4]) else 0]

    def calibrated(self,values):
        v=list(values)
        if self.reference is None:v[3:5]=[NA,NA]
        else:
            _,base_pitch,base_roll=self.reference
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
        now=(t,self.state.calibrated(v),self.state.segment,self.state.conf)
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
                ticks.append((self.k,last[1] if at-last[0]<=MAX_AGE else [NA]*10,last[2],last[0],last[3] if at-last[0]<=MAX_AGE else [0.]*10))
        self.previous=now
        return v,meta,ticks


def quality(x):
    if np.shape(x)!=(WINDOW,10):return '时间窗不足'
    valid=np.isfinite(x)
    if not valid[-1,:5].all():return '末点行为信号不足'
    if valid[:,:2].all(1).mean()<.9:return '行为覆盖不足'
    if valid[:,2].mean()<.75:return '眼部未完成校准'
    if valid[:,3:5].all(1).mean()<.7:return '头姿不足'
    return '有效'


def usable(x):
    return quality(x)=='有效'


class Windows:
    """Reset on face/clock discontinuity, never discard a valid face for absent HR."""
    def __init__(self):
        self.data=deque(maxlen=WINDOW)
        self.conf=deque(maxlen=WINDOW)
        self.segment=None
        self.k=0

    def append(self,tick):
        k,v,segment,_,confidence=tick
        reset=self.segment!=segment or k!=self.k+1
        if reset:
            self.data.clear()
            self.conf.clear()
        self.segment,self.k=segment,k
        self.data.append(v)
        self.conf.append(confidence)
        return reset

    def view(self):
        return np.asarray(self.data,dtype=np.float32)

    def reliability(self):
        return np.asarray(self.conf,dtype=np.float32)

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
                    and len(d['k'])==len(d['x'])==len(d['segment']) and d['q'].shape==d['x'].shape and d['x'].shape[1]==10):
                    return dst
        except Exception as exc:print(dst.name,'重建损坏缓存',exc)
    raw,angle,sha=read_raw(path)
    clock=Timeline()
    grid=[]
    for row in raw:
        _,_,ticks=clock.advance(row)
        grid.extend(ticks)
    if not grid:raise ValueError(f'视频太短 {path}')
    k,x,seg,used,q=map(np.asarray,zip(*grid))
    q=np.where(np.isfinite(x),q,0.).astype(np.float32)
    if not np.isfinite(q).all() or (q<0).any() or (q>1).any():raise ValueError('置信度异常')
    if np.any(used>k/FS+1e-8):raise RuntimeError('检测到未来帧')
    if raw_id(path)!=raw_hash:raise ValueError('原始缓存已变动，请重试')
    dest.mkdir(exist_ok=True,parents=True)
    tmp=dst.with_suffix(f'.{os.getpid()}.tmp')
    try:
        with tmp.open('wb') as out:
            np.savez_compressed(out,t=k/FS,k=k,x=x.astype('float32'),q=q,used=used,segment=seg,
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
    ap=argparse.ArgumentParser()
    ap.add_argument('--list',default='all113')
    ap.add_argument('--watch',type=int,default=0)
    a=ap.parse_args()
    keys=(INDEX/(a.list+'.txt')).read_text(encoding='utf8').splitlines()
    if not keys or len(set(keys))!=len(keys):raise ValueError('清单无效')
    start=time.monotonic()
    done=set()
    while True:
        for key in keys:
            p=RAW/(key+'.npz')
            if key in done or not p.is_file():continue
            build(p)
            done.add(key)
            start=time.monotonic()
        if len(done)==len(keys) or not a.watch or time.monotonic()-start>=a.watch:break
        time.sleep(5)
    if len(done)!=len(keys):raise RuntimeError('仍缺原始缓存 '+str(sorted(set(keys)-done)))
    print('全部特征已核对',len(done))

