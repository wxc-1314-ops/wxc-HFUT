"""Challenge Cup LSTM with four-head self attention and last-step readout."""
from pathlib import Path
import torch
from torch import nn
import numpy as np
from features import ROOT,VERSION,WINDOW,NAMES,usable
torch.set_num_threads(2)
PILOT=ROOT/'models/pilot/fusion.pt'
MATCHED=ROOT/'models/paired/45/fusion.pt'
DEFAULT=PILOT  # The follow-up did not establish reliable generalisation.

class Attention(nn.Module):
    def __init__(self,width=64,heads=4):
        super().__init__()
        self.heads=heads
        self.depth=width//heads
        self.query=nn.Linear(width,width)
        self.key=nn.Linear(width,width)
        self.value=nn.Linear(width,width)
        self.fc_out=nn.Linear(width,width)
    def forward(self,x,full=False):
        def split(y):
            return y.reshape(y.size(0),-1,self.heads,self.depth).transpose(1,2)
        q=split(self.query(x if full else x[:,-1:]))
        k,v=split(self.key(x)),split(self.value(x))
        weights=torch.softmax((q@k.transpose(-2,-1))/(self.depth**.5),dim=-1)
        out=(weights@v).transpose(1,2).reshape(x.size(0),-1,x.size(-1))
        return self.fc_out(out)[:,-1]

class Fatigue(nn.Module):
    def __init__(self,mode='fusion'):
        super().__init__()
        self.mode=mode
        self.lstm=nn.LSTM(5 if mode in ('behavior','pulse') else 10,64,batch_first=True)
        self.attention=Attention() if mode!='lstm' else None
        self.fc=nn.Sequential(nn.Linear(64,128),nn.ReLU(),nn.Dropout(.3),
                     nn.Linear(128,32),nn.ReLU(),nn.Dropout(.3),nn.Linear(32,1))
    def forward(self,x):
        if self.mode=='behavior':x=x[:,:,:5]
        if self.mode=='pulse':x=x[:,:,5:]
        h,_=self.lstm(x)
        return self.fc(self.attention(h) if self.attention else h[:,-1])[:,0]

def fit_scale(x):
    # Per-column min/max is equivalent to fitting separate scalers for both branches.
    flat=x.reshape(-1,10)
    if not np.isfinite(flat).any(axis=0).all():raise ValueError('缺少完整训练特征')
    return torch.tensor(np.stack((np.nanmin(flat,0),np.nanmax(flat,0),np.nanmean(flat.astype(float),0))),dtype=torch.float32)

def transform(x,scale):
    lo,hi,avg=scale.unbind()
    t=torch.as_tensor(np.asarray(x),dtype=torch.float32)
    return ((torch.where(torch.isfinite(t),t,avg)-lo)/(hi-lo).clamp_min(1e-6)).clamp(0,1)

class Predictor:
    def __init__(self,path=DEFAULT):
        d=torch.load(path,weights_only=True,map_location='cpu')
        if (d['version'],d['names'],d['window'],d['mode'])!=(VERSION,NAMES,WINDOW,'fusion'):
            raise ValueError('模型输入定义不匹配')
        self.net=Fatigue().eval()
        self.net.load_state_dict(d['weights'])
        self.scale=d['scale']
        self.note=d['note']
        self.threshold=float(d.get('threshold',.5))
    @torch.inference_mode()
    def score(self,window):
        if not usable(window):return None
        return torch.sigmoid(self.net(transform(window,self.scale)[None])).item()
