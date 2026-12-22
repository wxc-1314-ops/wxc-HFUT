"""Quality-aware ten-channel early fusion. No new classifier or sensor."""
from dataclasses import dataclass,asdict
from pathlib import Path
import hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from features import ROOT,VERSION,NAMES,WINDOW,FS,feature_version,usable

torch.set_num_threads(2)
DEFAULT=ROOT/'models'/'active'/'fusion.pt'
MODES=('fusion','direct','static','behavior','pulse','lstm')
def model_version():
    return hashlib.sha256(Path(__file__).read_bytes().replace(b'\r\n',b'\n')).hexdigest()

@dataclass(frozen=True)
class Settings:
    width:int=64
    block:int=6
    eye_mix:float=.45
    phys:float=.60
    aux:float=.75
    clip:float=1.
    temp:float=1.
    events:float=0.
    center_aux:float=0.
    readout:str='step'
    normalize:str='robust'
    paper_frames:bool=False
    relative:float=0.
    sustained:int=1
    eye_range:float=0.
    pct_gain:float=1.
    def __post_init__(self):
        if (self.width not in (16,32,64,128) or self.block<1 or WINDOW%self.block
            or not 0<=self.eye_mix<=1 or not 0<self.phys<=1 or not 0<self.aux<=1
            or not 0<=self.clip<=5 or not .1<=self.temp<=2 or not 0<=self.events<=4 or not 0<=self.center_aux<=1
            or not 0<=self.relative<=1 or self.sustained not in (1,2,3,4,5)
            or not 0<=self.eye_range<=1 or not 0<self.pct_gain<=1
            or (self.paper_frames and (self.relative or self.sustained>1 or self.eye_range))
            or self.readout not in ('step','pre','last') or self.normalize not in ('robust','paper')):
            raise ValueError('模型配置不合法')

def normalized_ear(v,conf,cfg):
    """Calibrate within a completed past window, independently per item.
    Returns the same EAR channel; this is not the P80 flag or a new feature.
    Dilating the upper envelope suppresses isolated dips. A true missing
    observation remains missing. No row outside this window is read.
    """
    x=np.where((conf>0)&np.isfinite(v),v,np.nan).astype('float32')
    ok=np.isfinite(x)
    # The open-eye prior avoids treating an entirely sleepy segment as fully open.
    upper=np.full(len(x),.31,dtype=np.float32)
    found=ok.any(axis=1)
    if found.any():
        upper[found]=np.nanpercentile(x[found],96,axis=1).clip(.24,.38)
    ref=.31+cfg.relative*(upper-.31)
    m=x/ref[:,None]
    if cfg.sustained>1:
        # A dip must persist for this many ticks to keep its full depth.
        prior=np.where(ok,m,-np.inf)
        v0=prior.copy()
        for j in range(1,cfg.sustained):
            v0[:,j:]=np.maximum(v0[:,j:],prior[:,:-j])
        m=np.where(ok,v0,np.nan)
    # A continuous rescaling concentrates resolution near partial eyelid closure.
    if cfg.eye_range:
        m=(1-cfg.eye_range)*m+cfg.eye_range*np.clip(m,.62,.82)
    return m

def reduce_window(x,q,cfg,mode="fusion"):
    """All 900 positions contribute to contiguous time bins, in chronological order.
    Keep the mean and a weighted lower envelope *within* the EAR channel only.
    q has no label information or learnable path into an extra input."""
    x=np.asarray(x,dtype=np.float32)
    q=np.asarray(q,dtype=np.float32)
    if x.ndim!=3 or x.shape[1:]!=(WINDOW,10) or x.shape!=q.shape:raise ValueError('十维窗口不匹配')
    if not np.isfinite(q).all() or (q<0).any() or (q>1).any():raise ValueError('信号质量越界')
    gated=mode not in ('direct','static')
    if cfg.relative or cfg.sustained>1 or cfg.eye_range:
        x=x.copy()
        x[...,0]=normalized_ear(x[...,0],q[...,0] if gated else np.isfinite(x[...,0]),cfg)
    v=x.reshape(len(x),-1,cfg.block,10)
    observed=np.isfinite(v)
    conf=np.where(observed,q.reshape(v.shape),0.) if gated else observed.astype(np.float32)
    valid=observed & (conf>0)
    count=valid.sum(2,dtype=np.float32)
    z=(np.where(valid,v,0.)*conf).sum(2)/np.maximum(conf.sum(2),1.e-8)
    if cfg.eye_mix:
        # Average the lowest fifth (one for small bins), not just the ending frame.
        ears=np.where(valid[...,0],v[...,0],np.inf)
        k=max(1,round(cfg.block*.20))
        bottom=np.partition(ears,k-1,axis=-1)[...,:k]
        lower=np.where(np.isfinite(bottom),bottom,0.).sum(2)/np.maximum(1,np.minimum(count[...,0],k))
        z[...,0]+=(lower-z[...,0])*cfg.eye_mix
    z[count==0]=np.nan
    quality=conf.mean(2)
    return z,quality,count/cfg.block

def fit_scale(z,cfg):
    """Training subjects only. Robust range + median-centred Min-Max. No per-test fitting."""
    p=cfg.clip
    a=np.nanpercentile(z.reshape(-1,10),[p,50,100-p],axis=0)
    if not np.isfinite(a).all():raise ValueError('训练组存在完全缺失的特征')
    flat=a[2]-a[0]<1e-6
    if flat.any():
        a[0,flat]=np.nanmin(z[:,:,flat],axis=(0,1))
        a[2,flat]=np.nanmax(z[:,:,flat],axis=(0,1))
    return torch.tensor(a,dtype=torch.float32)

def transform(reduced,scale,cfg,mode='fusion'):
    """Normalise columns first, then attenuate unreliable observations on their own branch."""
    if mode not in MODES:raise ValueError('未定义的消融类型')
    z,g,v=(torch.as_tensor(a,dtype=torch.float32) for a in reduced)
    lo,mid,hi=scale
    ran=(hi-lo).clamp_min(1.e-6)
    norm=((z-lo)/ran).clamp(0,1)
    x=2*(norm-(mid-lo)/ran) if cfg.normalize=='robust' else norm
    x=torch.where(torch.isfinite(x),x,0.)
    weights=(v if mode in ('direct','static') else g).clone()
    if cfg.center_aux>0:
        # Only a completed trailing window is used. Suppress static device and
        # personal offsets in the non-eye channels while retaining transients.
        sel=[1,3,4,5,6,7,8,9]
        w=weights[...,sel]
        x[...,sel]-=cfg.center_aux*(x[...,sel]*w).sum(1,keepdim=True)/w.sum(1,keepdim=True).clamp_min(1.e-6)
    if mode=='behavior':weights[...,5:]=0.
    elif mode=='pulse':weights[...,:5]=0.
    # No cross-branch veto. If PPG or pose disappears, other channels remain usable.
    reliability=weights.amax(-1)
    if mode!='direct':
        weights[...,[1,3,4]]*=cfg.aux
        weights[...,2]*=cfg.pct_gain
        if mode!='pulse':weights[...,5:]*=cfg.phys
    return x*weights,reliability,weights

class Attention(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        self.cfg=cfg
        self.width=cfg.width
        self.heads=4
        self.depth=cfg.width//4
        self.query=nn.Linear(cfg.width,cfg.width)
        self.key=nn.Linear(cfg.width,cfg.width)
        self.value=nn.Linear(cfg.width,cfg.width)
        self.out=nn.Linear(cfg.width,cfg.width)

    def forward(self,h,r,x,explain=False):
        b,t,c=h.shape
        def split(m):
            return m(h).view(b,t,4,self.depth).transpose(1,2)
        q,k,v=split(self.query),split(self.key),split(self.value)
        logits=r[:,None,None,:].log()
        if self.cfg.events>0:
            # Optional within-MHA key preference for sparse events already in the ten channels.
            e=torch.stack(((-x[...,0]).relu(),x[...,2].relu(),x[...,1].relu(),
                           x[...,3].abs()),1).clamp(0,1)
            logits=logits+(self.cfg.events*e).log1p()[:,:,None,:]
        factor=self.depth**(-.5)/self.cfg.temp
        query_mass=r/r.sum(-1,keepdim=True).clamp_min(1.e-9)
        if self.cfg.readout=='last':
            idx=((r>0)*torch.arange(t,device=r.device)).amax(-1)
            query_mass=F.one_hot(idx,num_classes=t).to(h.dtype)
        if explain:
            M=(q@k.transpose(-2,-1)*factor+logits).softmax(-1)
            val=M@v
            mass=(query_mass[:,None,None,:]@M).squeeze(-2)
        else:
            val=F.scaled_dot_product_attention(q,k,v,attn_mask=logits,scale=factor)
        # Keep all T attended vectors for the two fully connected layers.
        out=self.out(val.transpose(1,2).reshape(b,t,c))
        return out,query_mass,(mass if explain else None)

def run_lstm(layer,x,r):
    """Do not update LSTM gates on gaps. Restore the original clock for attention."""
    valid=r>0
    if valid.all():return layer(x)[0]
    loc=(valid.long().cumsum(1)-1).clamp_min(0)
    compact=torch.zeros_like(x).scatter_add(1,loc.unsqueeze(-1).expand_as(x),
             torch.where(valid[...,None],x,0.))
    packed,_=layer(compact)
    states=packed.gather(1,loc.unsqueeze(-1).expand_as(packed))
    return torch.where(valid[...,None],states,0.)

class Fatigue(nn.Module):
    """Single unidirectional LSTM, four-head self-attention, FC 128/32, one logit."""
    def __init__(self,cfg,mode='fusion'):
        super().__init__()
        if mode not in MODES:raise ValueError(mode)
        self.cfg,self.mode=cfg,mode
        self.lstm=nn.LSTM(10,cfg.width,batch_first=True)
        self.attention=Attention(cfg) if mode!='lstm' else None
        if cfg.paper_frames:
            # §4.3 puts dropout before each of the two hidden layers.
            self.fc=nn.Sequential(nn.Dropout(.3),nn.Linear(cfg.width,128),nn.ReLU(),
                                  nn.Dropout(.3),nn.Linear(128,32),nn.ReLU(),nn.Linear(32,1))
        else:
            self.fc=nn.Sequential(nn.Linear(cfg.width,128),nn.ReLU(),nn.Dropout(.3),
                                  nn.Linear(128,32),nn.ReLU(),nn.Dropout(.3),nn.Linear(32,1))

    def forward(self,x,r,explain=False):
        if not (r>0).any(1).all():raise ValueError('全窗无有效观测')
        h=run_lstm(self.lstm,x,r)
        if self.attention is None:
            votes=r/r.sum(-1,keepdim=True)
            z,mass=h,None
        else:z,votes,mass=self.attention(h,r,x,explain)
        if self.cfg.readout=='pre':
            score=self.fc((z*votes[...,None]).sum(1)).flatten()
        else:
            # Labels are per video. Pool logits once, not fake frame labels or double sigmoid.
            logits=self.fc(z).squeeze(-1)
            score=(logits*votes).sum(1)
        return (score,votes,mass) if explain else score


def signature():
    return dict(version=VERSION,names=NAMES,window=WINDOW,fs=FS,features=feature_version(),
                architecture=model_version(),heads=4,fc=[128,32],dropout=.3)

class Predictor:
    def __init__(self,path=DEFAULT):
        d=torch.load(path,weights_only=True,map_location='cpu')
        if d.get('mode')!='fusion' or any(d.get(k)!=v for k,v in signature().items()):
            raise ValueError('不是匹配本 B 版的十维四头融合权重，请检查权重及代码')
        self.cfg=Settings(**d['settings'])
        if self.cfg.paper_frames:raise ValueError('原帧论文实验权重不可用于固定时长实时推理')
        self.net=Fatigue(self.cfg).eval()
        self.net.load_state_dict(d['weights'])
        self.scale=d['scale']
        self.note=d['note']
        self.threshold=float(d['threshold'])
        self.tag=d['tag']
        self.reliable=bool(d.get('validation_ok',False))
        if (not 0<self.threshold<1 or self.scale.shape!=(3,10)
                or not torch.isfinite(self.scale).all() or (self.scale[1:]<self.scale[:-1]).any()
                or any(not torch.isfinite(param).all() for param in self.net.state_dict().values())):
            raise ValueError('模型参数或阈值损坏')

    @torch.inference_mode()
    def inspect(self,window,q,explain=False):
        if not usable(window):return None
        a=reduce_window(window[None],q[None],self.cfg)
        x,r,w=transform(a,self.scale,self.cfg)
        if not (r>0).any():return None
        details={}
        if explain:
            z,votes,mass=self.net(x,r,True)
            details.update(query=votes[0].numpy(),key=mass[0].numpy())
        else:z=self.net(x,r)
        p=float(torch.sigmoid(z)[0])
        if not np.isfinite(p):return None
        return dict(p=p,face=float(w[0,:,:5].mean()),pulse=float(w[0,:,5:].mean()),
                    bins=int((r>0).sum()),**details)

    def score(self,window,q):
        result=self.inspect(window,q)
        return result['p'] if result is not None else None
