"""The proposal's 64-unit LSTM, four self-attention heads, 128/32 classifier."""
from pathlib import Path
import hashlib
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from features import ROOT,VERSION,WINDOW,FS,NAMES,usable,feature_version

torch.set_num_threads(2)
DEFAULT=ROOT/'models'/'active'/'fusion.pt'
MODES=('fusion','last','mean','behavior','pulse','lstm')


def model_version():
    return hashlib.sha256(Path(__file__).read_bytes().replace(b'\r\n',b'\n')).hexdigest()


class Attention(nn.Module):
    """All keys/values, all valid queries. The last-query variant is a control only."""
    def __init__(self,width=64,heads=4,temperature=.25):
        super().__init__()
        if width%heads or not np.isfinite(temperature) or temperature<=0:
            raise ValueError('invalid attention shape or temperature')
        self.heads=heads
        self.depth=width//heads
        self.temperature=temperature
        self.query=nn.Linear(width,width)
        self.key=nn.Linear(width,width)
        self.value=nn.Linear(width,width)
        self.fc_out=nn.Linear(width,width)

    def forward(self,x,reliability,pooling='weighted',explain=False,key_prior=None):
        def split(y):
            return y.reshape(y.size(0),-1,self.heads,self.depth).transpose(1,2)
        valid=reliability>0
        if not valid.any(-1).all():raise ValueError('全窗没有有效时刻')
        key_mask=valid[:,None,None,:]
        k,v=split(self.key(x)),split(self.value(x))
        factor=self.depth**(-.5)/self.temperature
        if pooling=='last':
            index=(torch.arange(x.size(1),device=x.device)*valid).amax(-1)
            q=split(self.query(x[torch.arange(len(x),device=x.device),index][:,None]))
            votes=x.new_ones((len(x),self.heads,1))
        else:
            q=split(self.query(x))
            if pooling=='mean':
                votes=valid.float()[:,None,:].expand(-1,self.heads,-1)
                votes=votes/votes.sum(-1,keepdim=True)
            elif pooling=='weighted':
                # Reuse the same Q/K projections. Mean valid query against each key =
                # mean pre-softmax relevance, without retaining a second T x T matrix.
                r=reliability[:,None,:]
                avg_query=(q*r[...,None]).sum(2)/r.sum(2,keepdim=True)
                logits=(k*avg_query[:,:,None,:]).sum(-1)*factor
                votes=torch.softmax(logits+r.log(),dim=-1)
            else:raise ValueError('unknown pooling '+pooling)
        mask=key_mask
        if key_prior is not None:
            # Optional bounded multiplicative bias on the existing per-head softmax.
            # log(1 + prior) adds at most log(2), before the softmax renormalizes.
            mask=key_prior.log1p()[:,:,None,:].masked_fill(~key_mask,-torch.inf)
        if explain:
            scores=(q@k.transpose(-2,-1))*factor
            scores=scores.masked_fill(~key_mask,-torch.inf) if key_prior is None else scores+mask
            matrix=torch.softmax(scores,dim=-1)
            attended=matrix@v
            key_mass=(votes.unsqueeze(-2)@matrix).squeeze(-2)
        else:
            attended=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,scale=factor)
        # Explicitly pool the output of every participating query, separately per head.
        joined=(attended*votes[...,None]).sum(2).reshape(len(x),-1)
        output=self.fc_out(joined)
        if explain:return output,votes,key_mass
        return output


class Fatigue(nn.Module):
    def __init__(self,mode='fusion',temperature=.25):
        super().__init__()
        if mode not in MODES+('focus',):raise ValueError(mode)
        if mode=='focus':self.register_buffer('eye_cut',torch.tensor(float('nan')))
        self.mode=mode
        self.pooling=mode if mode in ('last','mean') else 'weighted'
        self.lstm=nn.LSTM(5 if mode in ('behavior','pulse') else 10,64,batch_first=True)
        self.attention=Attention(temperature=temperature) if mode!='lstm' else None
        self.fc=nn.Sequential(nn.Linear(64,128),nn.ReLU(),nn.Dropout(.3),
                              nn.Linear(128,32),nn.ReLU(),nn.Dropout(.3),nn.Linear(32,1))

    def configure(self,scale):
        if self.mode=='focus':
            lo,hi=scale[:,0]
            self.eye_cut.copy_(2*(.52-lo)/(hi-lo).clamp_min(1e-6)-1)
        return self

    def key_prior(self,x,r):
        if self.mode!='focus':return None
        if not torch.isfinite(self.eye_cut):raise ValueError('注意力对照缺少训练组量程')
        # Same 10 channels. One head per existing behavior, one unmodified head.
        closed=(x[:,:,0]<self.eye_cut).float()
        mouth=(x[:,:,1]+1)*.5
        lag=round(.5*FS)
        pitch=torch.zeros_like(closed)
        pair=(r[:,lag:]>0)&(r[:,:-lag]>0)
        pitch[:,lag:]=.5*(x[:,lag:,3]-x[:,:-lag,3]).abs()*pair
        return torch.stack((closed,mouth,pitch,torch.zeros_like(closed)),1).clamp(0,1)

    def prepare(self,x):
        valid=torch.isfinite(x)
        face=valid[:,:,:5].all(-1)
        phys=valid[:,:,5]*valid[:,:,5:].float().mean(-1)
        if self.mode=='behavior':x,r=x[:,:,:5],face.float()
        elif self.mode=='pulse':x,r=x[:,:,5:],phys
        else:r=face*phys
        if not (r>0).any(-1).all():raise ValueError('全窗无可用信号')
        # No fake measurements. Missing channels have zero input contribution.
        # A completely rejected time step cannot enter Q/K/V or vote; keep its clock tick.
        x=torch.where(torch.isfinite(x)&(r>0)[...,None],x,0.)
        return x,r

    def forward(self,x,explain=False):
        x,r=self.prepare(x)
        h,_=self.lstm(x)
        prior=self.key_prior(x,r)
        if self.attention is None:
            z=(h*r[...,None]).sum(1)/r.sum(1,keepdim=True)
        elif explain:
            z,votes,mass=self.attention(h,r,self.pooling,True,prior)
            return self.fc(z)[:,0],votes,mass
        else:z=self.attention(h,r,self.pooling,key_prior=prior)
        return self.fc(z)[:,0]


def fit_scale(x,mode='fusion'):
    flat=np.asarray(x,dtype=np.float32).reshape(-1,10)
    valid=np.isfinite(flat)
    face=valid[:,:5].all(-1)
    pulse=valid[:,5]
    use=face if mode=='behavior' else pulse if mode=='pulse' else face&pulse
    if not use.any():raise ValueError('缺少有效训练时刻')
    flat=np.where(valid[use],flat[use],np.nan)
    if mode=='behavior':flat[:,5:]=0.
    if mode=='pulse':flat[:,:5]=0.
    if not np.isfinite(flat).any(axis=0).all():raise ValueError('缺少训练特征')
    return torch.from_numpy(np.stack((np.nanmin(flat,0),np.nanmax(flat,0))))


def transform(x,scale):
    """Columnwise train-only Min-Max to [-1, 1]. Keep missing entries masked."""
    lo,hi=scale.unbind()
    t=torch.as_tensor(np.asarray(x),dtype=torch.float32)
    y=((t-lo)/(hi-lo).clamp_min(1.e-6)).clamp(0,1)*2-1
    y=torch.where(hi==lo,0.,y)
    return torch.where(torch.isfinite(t),y,torch.nan)


class Predictor:
    def __init__(self,path=DEFAULT):
        d=torch.load(path,weights_only=True,map_location='cpu')
        expected=dict(version=VERSION,names=NAMES,window=WINDOW,fs=FS,
                      features=feature_version(),architecture=model_version(),pooling='weighted')
        if d.get('mode') not in ('fusion','focus') or any(d.get(k)!=value for k,value in expected.items()):
            raise ValueError('权重版本、特征或时间窗不匹配，请重新训练')
        self.net=Fatigue(d['mode'],temperature=d['temperature']).eval()
        self.net.load_state_dict(d['weights'])
        self.scale=d['scale']
        self.note=d['note']
        self.threshold=float(d['threshold'])
        self.tag=d['tag']
        self.reliable=bool(d.get('validation_ok',False)) and d['mode']=='fusion'
        if (not 0<self.threshold<1 or self.scale.shape!=(2,10)
                or not torch.isfinite(self.scale).all() or (self.scale[0]>self.scale[1]).any()
                or any(not torch.isfinite(param).all() for param in self.net.state_dict().values())):
            raise ValueError('模型参数或阈值损坏')

    @torch.inference_mode()
    def score(self,window):
        if not usable(window):return None
        p=torch.sigmoid(self.net(transform(window,self.scale)[None])).item()
        return p if np.isfinite(p) else None
