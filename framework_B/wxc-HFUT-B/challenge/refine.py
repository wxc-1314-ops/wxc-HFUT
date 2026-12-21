"""Secondary training controls on the development people only.

The architecture is imported unchanged from the frozen B run. Names of both
external subjects and labels never reach the training loop. Pair batches use
one positive and one negative per individual, with uniform selection of the
source videos within each class. Evaluation never pairs test recordings.
"""
from pathlib import Path
from dataclasses import replace,asdict,dataclass
import time,argparse
import numpy as np
import torch
from torch.nn import functional as F
from torch import nn
from features import ROOT,BASE,raw_id
from dataset import read,manifest,subset,splits,balance
from model import Fatigue,signature,transform,reduce_window,fit_scale
from study import settings,SEEDS
from train import overview,brief,save,load,fit,record,predict,Recipe,reset,slice_data

BASE_DIR=ROOT/'experiments'/'paired'
MILESTONES=[4,6,8,10,12,16]
@dataclass(frozen=True)
class Trial:
    recipe:Recipe
    pair:bool=False
    init:bool=False
    mask:float=0.
    positive:float=1.

def experiments():
    rec,_=settings()
    ref=replace(rec,epochs=16)
    def spec(pair=True,init=True,mask=0.,wd=0.,pos=1.,noise=.1,lr=.001,**kw):
        cfg=replace(ref.settings,**kw)
        return Trial(replace(ref,settings=cfg,wd=wd,noise=noise,lr=lr),pair,init,mask,pos)
    common=dict(center_aux=.78,phys=1.,aux=.45)
    return {
        'baseline':Trial(ref),
        'decay_off':spec(False,False),
        'pairs':spec(init=False),
        'initialization':spec(),
        'gain':spec(**common),
        'drop':spec(**common,mask=.25),
        'attn':spec(**common,mask=.12,events=2.,temp=.33),
        'stable':spec(center_aux=.92,phys=1.,aux=.55,mask=.1,wd=2.e-6,events=1.5,temp=.4),
        'eye':spec(center_aux=.9,phys=.8,aux=.35,block=15,eye_mix=.15,relative=.6,sustained=2,events=1.5,wd=1.e-5),
        'weight':spec(center_aux=.9,phys=.8,aux=.4,pos=1.2,wd=5.e-6,events=2.),
        'near':spec(center_aux=.94,phys=.8,aux=.5,pos=1.2,mask=.1,wd=1.e-5,events=2.,temp=.33),
        'joint':spec(center_aux=.88,phys=1.,aux=.55,mask=.15,wd=1.e-5,pos=1.12,events=1.5,clip=1.,temp=.5),
    }

def init_weights(net):
    """Re-initialization only. The number and type of gates/layers are identical."""
    with torch.no_grad():
        for n,w in net.lstm.named_parameters():
            if 'weight_ih' in n:
                for g in w.chunk(4):nn.init.xavier_uniform_(g)
            elif 'weight_hh' in n:
                for g in w.chunk(4):nn.init.orthogonal_(g)
            elif 'bias' in n:
                w.zero_()
                if 'bias_ih' in n:w.chunk(4)[1].fill_(1.)
        for layer in net.modules():
            if isinstance(layer,nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                if layer.bias is not None:layer.bias.zero_()

class Balanced:
    def __init__(self,ds,rows,seed,batch):
        self.rng=np.random.default_rng(seed)
        self.half=batch//2
        self.steps=int(np.ceil(len(rows)/(2*self.half)))
        people={}
        for i,(name,person,label) in enumerate(zip(ds.names[rows],ds.ids[rows],ds.y[rows])):
            d=people.setdefault(person,[{},{}])[label]
            d.setdefault(name.split('@')[0],[]).append(i)
        if not all(x and y for x,y in people.values()):raise ValueError('成对样本缺少一个类别')
        self.groups=[[list(q.values()) for q in people[p]]for p in sorted(people)]
    def epoch(self):
        rng=self.rng
        order=[]
        while len(order)<self.steps*self.half:
            order.extend(rng.permutation(len(self.groups)))
        for j in range(self.steps):
            selected=[]
            for person in order[j*self.half:(j+1)*self.half]:
                for group in self.groups[person]:
                    v=group[rng.integers(len(group))]
                    selected.append(v[rng.integers(len(v))])
            yield torch.from_numpy(rng.permutation(selected)).long()

def train_epochs(d,pre,tr,trial,fold,observe=None):
    r=trial.recipe
    cfg=r.settings
    rng_seed=r.seed+fold
    def store(e,m,scale):
        if observe:observe(e,m,scale)
    if not(trial.pair or trial.init or trial.mask or trial.positive!=1.):
        return fit(d,pre,tr,r,fold=fold,save_epoch=store)[:3]
    reset(rng_seed)
    torch.use_deterministic_algorithms(True)
    scale=fit_scale(pre[0][tr],cfg)
    x,u,_=transform(slice_data(pre,tr),scale,cfg,r.mode)
    ok=(u>0).any(1).numpy()
    x,u,tr=x[ok],u[ok],tr[ok]
    if len(np.unique(d.y[tr]))!=2:raise ValueError('单类别训练')
    y=torch.as_tensor(d.y[tr],dtype=torch.float32)
    weight=torch.ones_like(y) if trial.pair else torch.from_numpy(balance(d,tr))
    pos=torch.tensor(trial.positive,dtype=torch.float32)
    net=Fatigue(cfg,r.mode)
    if trial.init:init_weights(net)
    opt=torch.optim.Adam(net.parameters(),lr=r.lr,weight_decay=r.wd)
    rng=torch.Generator().manual_seed(rng_seed)
    batch=Balanced(d,tr,rng_seed,r.batch) if trial.pair else None
    history=[]
    for e in range(1,r.epochs+1):
        net.train()
        running=n=0
        indices=batch.epoch() if batch else torch.randperm(len(y),generator=rng).split(r.batch)
        for ii in indices:
            xx,rr=x[ii],u[ii]
            if r.noise:
                keep=torch.rand(len(ii),1,10,generator=rng)>=r.noise
                keep[:,:,[0,2]]=True
                xx=xx*keep
            if trial.mask and r.mode=='fusion':
                # Only the training set. Hide both eye channels in some examples.
                # MAR, pitch, roll and all usable pulse values are still presented.
                drop=torch.rand(len(ii),generator=rng)<trial.mask
                xx[drop,:,0]=0.
                xx[drop,:,2]=0.
            opt.zero_grad(set_to_none=True)
            logits=net(xx,rr)
            loss=F.binary_cross_entropy_with_logits(logits,y[ii],weight=weight[ii],pos_weight=pos)
            if not torch.isfinite(loss):raise ValueError('训练不稳定')
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
            opt.step()
            running+=loss.item()*len(ii)
            n+=len(ii)
        history.append(running/n)
        store(e,net,scale)
    return net.eval(),scale,history

def plan(d):
    return [(f,np.flatnonzero(np.isin(d.ids,np.r_[a,b])),np.flatnonzero(np.isin(d.ids,c)))
            for f,a,b,c in splits(d)]
def study(d,trial,parts,epochs):
    rec=trial.recipe
    pre=reduce_window(d.x,d.q,rec.settings,rec.mode)
    rows={e:[] for e in epochs}
    logs={}
    for fold,tr,te in parts:
        if set(d.ids[tr])&set(d.ids[te]):raise ValueError('人员重叠')
        cache=[]
        @torch.inference_mode()
        def capture(e,net,scale):
            if e not in rows:return
            net.eval()
            if not cache:
                xx,rr,_=transform(slice_data(pre,te),scale,rec.settings,rec.mode)
                ok=(rr>0).any(1).numpy()
                cache.extend([xx[ok],rr[ok],te[ok]])
            xx,rr,idx=cache
            p=predict(net,xx,rr)
            items=record(d,idx,p,.5,fold)
            if rec.mode=='fusion':
                muted=xx.clone()
                muted[...,5:]=0.
                old=predict(net,muted,rr)
                for s,p0 in zip(items,old,strict=True):s['muted']=float(p0)
            rows[e].extend(items)
        _,_,hist=train_epochs(d,pre,tr,trial,fold,capture)
        logs[fold]=dict(train=np.unique(d.ids[tr]),test=np.unique(d.ids[te]),loss=hist)
    summary={}
    for e,r in rows.items():
        if len({s['key']for s in r})!=len(r):raise ValueError('重复样本')
        info=overview(r)
        if rec.mode=='fusion':
            delta=np.asarray([abs(s['p']-s['muted'])for s in r])
            q=float(np.mean([s['decision']!=(s['muted']>=.5)for s in r]))
            info.update(change=float(delta.mean()),flips=q)
        summary[e]=info
    return dict(groups=logs,metrics=summary,rows=rows)

def run():
    ap=argparse.ArgumentParser()
    ap.add_argument('--names',nargs='+')
    ap.add_argument('--seeds',type=int,nargs='+',default=[2026])
    ap.add_argument('--modes',nargs='+',default=['fusion'],choices=['fusion','pulse','behavior','last','lstm'])
    ap.add_argument('--threads',type=int,default=1)
    args=ap.parse_args()
    torch.set_num_threads(args.threads)
    trials=experiments()
    d=read(manifest('original53'))
    assert len(d.y)==530 and len(np.unique(d.ids))==18
    paths=plan(d)
    for seed in args.seeds:
        for name in (args.names or list(trials)):
            for mode in args.modes:
                if seed not in SEEDS:raise ValueError(seed)
                pick=trials[name]
                rec=replace(pick.recipe,mode=mode,seed=seed) if mode!='last' else replace(pick.recipe,
                                settings=replace(pick.recipe.settings,readout='last'),seed=seed)
                trial=replace(pick,recipe=rec)
                info=dict(seed=seed,recipe=asdict(trial),sig=signature(),inputs=d.fingerprints,
                          script=raw_id(Path(__file__)),trainer=raw_id(Path(__file__).with_name('train.py')))
                path=BASE_DIR/str(seed)/mode/(name+'.json')
                if path.exists():
                    if load(path)['info']!=info:raise ValueError('参数变化')
                    continue
                t=time.monotonic()
                res=study(d,trial,paths,MILESTONES)
                for e,s in res['metrics'].items():
                    print(seed,name,mode,e,brief(s),'muting',round(s.get('change',0),5),flush=True)
                save(path,dict(info=info,elapsed=time.monotonic()-t,**res))
    print('COMPLETE secondary training')
if __name__=='__main__':run()
