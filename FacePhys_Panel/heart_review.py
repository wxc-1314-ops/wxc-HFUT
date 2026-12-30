"""Causal peak review for the existing Seq-rPPG estimate. No fixed heart-rate prior."""
from collections import deque
from pathlib import Path
import sys
import numpy as np
from scipy.signal import welch,find_peaks,detrend,periodogram

# Use the repo's own D2 spectral candidates on demand, not delayed beat/PRV blocks.
# Import its flat sibling modules just for the duration of the import.
_core=Path(__file__).resolve().parents[1]/'POS_45'/'POS_D2'
sys.path.insert(0,str(_core))
try:
    import d2
    if Path(d2.__file__).resolve().parent!=_core:raise ImportError('Unexpected POS_D2 module')
finally:
    sys.path.pop(0)

CHANGE=10.0
LIGHTING_CHECK=8.0
NEAR=8.0

def spectrum(y,rate):
    f,p=welch(y,rate,nperseg=min(len(y)-1,int(256/30*rate)),nfft=20000)
    use=(f>.5)&(f<3.)
    power=p[use]
    return f[use]*60,power/max(1e-15,float(power.max()))

def peaks(f,p):
    idx=np.union1d(find_peaks(p)[0],[np.argmax(p)])
    return [(float(f[i]),float(p[i])) for i in idx[np.argsort(-p[idx])] if p[i]>.015]

def supporting_power(freq,items,tolerance=6.):
    return max([p for h,p in items if abs(h-freq)<=tolerance] or [0.])

def rgb_period(rgb,rate):
    """Strong narrow image-wide colour/brightness changes. Units are 8-bit levels."""
    x=detrend(rgb,axis=0,type='linear')
    n=len(x)
    f,p=periodogram(x,fs=rate,axis=0,nfft=max(4096,n),window='hann',scaling='spectrum')
    mask=(f>.5)&(f<3.)
    f,p=f[mask],p[mask]
    amp=np.sqrt(2*p)
    j,c=np.unravel_index(np.argmax(amp),amp.shape)
    concentration=float(p[abs(f-f[j])<.10,c].sum()/max(1e-10,p[:,c].sum()))
    return float(60*f[j]),float(amp[j,c]),concentration

class HeartReview:
    def __init__(self):
        self.history=deque()
        self.rows=[]
        self.last=None
        self.last_t=None
        self.candidate=None
        self.candidate_t=None
        self.previous_quality=0.

    def observe(self,t,crop,aux):
        # Keep small summaries, not extra images.
        rgb=np.mean(crop,axis=(0,1))
        self.history.append((t,rgb,aux))
        while self.history and self.history[0][0]<t-31.:self.history.popleft()

    def evidence(self,t):
        h=list(self.history)
        if len(h)<30 or h[-1][0]-h[0][0]<10:return {}
        times=np.asarray([a[0] for a in h])
        v=np.asarray([a[1] for a in h])
        # The latest 12s of raw image intensity are independent of BVP normalization.
        grid=t+np.arange(-359,1)/30.
        v=np.stack([np.interp(grid,times,u) for u in v.T],axis=1)
        tone,amp,conc=rgb_period(v,30)
        out=dict(tone=tone,amp=amp,conc=conc)
        h=[a for a in h if a[2] is not None]
        if len(h)<30:return out
        times=np.asarray([a[0] for a in h]);v=np.asarray([a[2] for a in h])
        last=v[times>=t-7.5,9:]
        if len(last)>5:
            delta=np.diff(last[:,:2],axis=0)/np.maximum(1.,last[1:,2:])
            out['motion']=float(np.percentile(np.linalg.norm(delta,axis=1),95))
        grid=t+np.arange(1-d2.WIN,1)/d2.FS
        fresh=times>=grid[0]-.5
        if (times[0]>grid[0]+.01 or t-times[-1]>.1 or np.sum(fresh)<d2.WIN//2
                or np.diff(times[fresh]).max()>.3):return out
        regions=np.stack([np.interp(grid,times,u) for u in v[:,:9].T],axis=1).reshape(-1,3,3)
        if not np.isfinite(regions).all() or regions.min()<1.:return out
        pos=d2.regional_pos(regions)
        f,e,energy,_=d2.candidates(pos/np.maximum(np.median(abs(pos),axis=1,keepdims=True),1e-8))
        i=int(np.argmax(e))
        out['posScore']=float(e[i])
        if e[i]>=.45 and np.sum(energy[i]>.1)>=2:out['pos']=float(60*f[i])
        return out

    def choose(self,t,y,band,rate,q,primary):
        start=self.last_t is None or t-self.last_t>12
        previous=None if start else self.last
        r=dict(t=float(t),rate=float(rate),raw=float(primary),prior=previous,hr=float(primary),q=float(q),
               tag='频域',why='首窗' if start else '连续',check=False)
        if previous is not None and abs(primary-previous)>=LIGHTING_CHECK:
            r['check']=True
            self.review(r,y,band,rate)
        else:
            self.candidate=None
            self.candidate_t=None
        self.previous_quality=q
        self.last=r['hr']
        self.last_t=t
        self.rows.append(r)
        return r['hr'],r['tag']

    def review(self,r,y,band,rate):
        t=r['t'];old=r['prior'];new=r['raw']
        a=peaks(*spectrum(y,rate));b=peaks(*spectrum(band,rate))
        tail=peaks(*spectrum(y[-round(rate*7.5):],rate))
        if not a or not b or not tail:return
        r.update(band=b[0][0],recent=tail[0][0],runner=a[1][0] if len(a)>1 else None,
                 ratio=a[1][1] if len(a)>1 else 0.)
        r.update(self.evidence(t))
        hint=r.get('pos')
        pos_new=hint is not None and abs(hint-new)<=6.
        pos_old=hint is not None and abs(hint-old)<=NEAR
        lighting=(r.get('amp',0.)>.55 and r.get('conc',0.)>.42 and
                  min(abs(new-r['tone']),abs(new-2*r['tone']))<6.)
        strong_light=lighting and r['conc']>=.75
        moving=r.get('motion',0.)>.025
        r.update(light=bool(lighting),moving=bool(moving))
        # A smaller change is reviewed only if it matches a very narrow colour oscillation.
        if abs(new-old)<CHANGE and not strong_light:
            r['why']='小幅变化'
            self.candidate=self.candidate_t=None
            return
        # A shifted update at EOF cannot count as a second independent observation.
        if self.candidate is None or abs(new-self.candidate)>NEAR:
            self.candidate=new
            self.candidate_t=t
        age=t-self.candidate_t
        r['age']=age
        local=[]
        for h,p in a:
            if abs(h-old)<=NEAR:
                local.append((h,p,supporting_power(h,b,4.),'归一化'))
        for h,p in b:
            if abs(h-old)<=NEAR and all(abs(h-x[0])>3. for x in local):
                local.append((h,supporting_power(h,a,4.),p,'带通'))
        if not local:
            r['why']='旧峰消失，重捕获'
            return
        def merit(item):
            h,p,v,_=item
            return .62*p+.38*v-.02*abs(h-old)+(.16 if hint is not None and abs(hint-h)<=5 else 0.)
        h,p,v,stage=max(local,key=merit)
        r.update(other=h,oldPower=p,bandPower=v,stage=stage)
        recent_new=abs(tail[0][0]-new)<7
        agree=abs(r['band']-new)<6.
        # No synthetic clamping: any override must itself be a measured local peak.
        competitive=(p>=.30 or v>=.55 or (pos_old and max(v,p)>=.16))
        # A single poor-quality update must not erase support that spans several measurements.
        reliable_past=any(abs(x['hr']-old)<=NEAR and x['q']>.4 for x in self.rows[-3:])
        if not reliable_past and self.previous_quality<.32 and r['q']>.4 and not pos_old:competitive=False
        # An intense coherent image tone can fool POS as well as Seq. Allow a weaker
        # measured peak only if it is distinct from both that tone and its harmonic.
        if (strong_light and abs(h-old)<=6 and max(p,v)>=.12 and
                min(abs(h-r['tone']),abs(h-2*r['tone']))>=6):
            competitive=True
        if not competitive:
            r['why']='旧峰证据弱'
            return
        # When a genuine shift bisects a long window, the old and new peaks may
        # have almost equal power. A clean fresh packet should win immediately.
        tail_support=supporting_power(old,tail,5.)
        clean_shift=(r['q']>=.75 and not moving and tail_support<.20 and
                     abs(r['recent']-new)<=4. and (len(tail)<2 or tail[1][1]<.35))
        two_region_vote=pos_new and r['posScore']>=.50 and not agree and v>.6
        band_vote=agree and (
            (r['q']>=.65 and not moving) or
            (pos_new and (p<.55 or (v<.3 and abs(old-new)>20))) or
            (age>=7. and p<.55))
        if not lighting and not pos_old and recent_new and (clean_shift or two_region_vote or band_vote):
            r['why']='新峰获支持'
            return
        if (age>=22. and agree and not lighting and not pos_old) or (age>=30. and agree and recent_new and not pos_old):
            r['why']='连续新峰，重新捕获'
            return
        why='光照同频' if lighting else '三区支持' if pos_old else '归一化分歧' if not agree else '运动干扰' if moving else '双峰竞争'
        r.update(hr=h,tag='复核峰',why=why)

REVIEW_COLS=(
    ('raw','原始 HR'),('hr','输出 HR'),('prior','前次输出'),('q','短窗 SQI'),('rate','实际 Hz'),('check','触发复核'),
    ('tag','输出类型'),('why','决策原因'),('band','归一化前峰'),('recent','最近 7.5 秒峰'),
    ('runner','第二峰'),('ratio','次峰功率比'),('other','前值附近候选'),('oldPower','候选相对功率'),
    ('bandPower','候选带通功率比'),('stage','候选来源'),('pos','三区谱峰 bpm'),('posScore','三区支持度'),
    ('motion','脸框位移 P95'),('moving','明显运动'),('tone','颜色周期 bpm'),('amp','颜色幅度'),
    ('conc','颜色频带占比'),('light','疑似干扰同频'),('age','新峰已持续 s'))
