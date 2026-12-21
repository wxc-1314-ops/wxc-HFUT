"""Duration-preserving training jitter and independent pulse controls.
Each anchor always contributes exactly one gradient example per epoch.
All tuning uses original53 development subjects only.
"""
from pathlib import Path
from dataclasses import replace,asdict
import time,argparse,sys,json
import torch,numpy as np
from torch.nn import functional as F
from features import ROOT,FS,WINDOW,quality,raw_id
from dataset import read,manifest,balance
from model import Fatigue,fit_scale,reduce_window,transform,signature
from refine import plan
from train import overview,record,load,save,predict,reset,slice_data,brief
from study import settings,SEEDS

DEST=ROOT/'experiments'/'anchor'
TRIALS={'fixed':(False,1.),'shift':(True,1.),'weighted':(False,1.1),'combined':(True,1.1)}
CHECKPOINTS=(6,10,12)

def inputs(dataset,src,timing=None,augment=False):
    """Map each offset to a complete, usable window of the same file."""
    rec,_=settings()
    keys={k:i for i,k in enumerate(dataset.names)}
    points={p.stem:[] for p in src}
    basis=[0,-20,20]if augment else [0]
    coverage=np.zeros((len(dataset.y),len(basis)),bool)
    for key,i in keys.items():
        stem,end=key.split('@')
        points[stem].append((i,int(end)*FS))
    compact=[[]for x in basis]
    info=load(timing/'signals.json') if timing else None
    for pos,offset in enumerate(basis):
        ax=dataset.x.copy()
        aq=dataset.q.copy()
        for path in src:
            indices=points[path.stem]
            with np.load(path,allow_pickle=False) as f:
                sig=dataset.fingerprints[path.name]
                assert sig==raw_id(path)
                k,x,q,segments=(f[v] for v in ('k','x','q','segment'))
            if timing:
                control=timing/'inputs'/path.name
                assert info['records'][path.stem]['alternative']==raw_id(control)
                with np.load(control,allow_pickle=False)as alt:
                    assert str(alt['source'])==sig and str(alt['revision'])==info['revision']
                    x[:,5:]=alt['pulse']
                    q[:,5:]=alt['weights']
            for i,anchor in indices:
                end=anchor+offset*FS
                l,r=np.searchsorted(k,[end-WINDOW+1,end+1])
                ok=r-l==WINDOW and segments[l]==segments[r-1] and quality(x[l:r])=='有效'
                if ok:
                    assert k[l]==end-WINDOW+1 and k[r-1]==end
                    ax[i]=x[l:r];aq[i]=q[l:r]
                    coverage[i,pos]=True
                elif pos==0:raise ValueError(('missing anchor',dataset.names[i]))
        if not offset:
            width=5 if timing else 10
            np.testing.assert_array_equal(ax[:,:,:width],dataset.x[:,:,:width])
            np.testing.assert_array_equal(aq[:,:,:width],dataset.q[:,:,:width])
        # Only the prior, window-local transformations are applied before splitting.
        compact[pos]=reduce_window(ax,aq,rec.settings,rec.mode)
        del ax,aq
    # Invalid offsets must fall back to exactly the correct anchor, including
    # its updated pulse signal in a timing-control trial.
    for pos in range(1,len(basis)):
        for c in range(3):
            compact[pos][c][~coverage[:,pos]]=compact[0][c][~coverage[:,pos]]
    return compact,coverage

def train_trial(d,pre,tr,rec,shift,pos,fold,observer):
    control_seed=rec.seed+fold
    reset(control_seed)
    torch.use_deterministic_algorithms(True)
    rng=torch.Generator().manual_seed(control_seed)
    rnd=torch.Generator().manual_seed(control_seed+1777)
    cfg=rec.settings
    scale=fit_scale(pre[0][0][tr],cfg)
    total=3 if shift else 1
    mat=[transform(slice_data(p,tr),scale,cfg,rec.mode)for p in pre[:total]]
    assert all((m[1]>0).any(1).all()for m in mat)
    xx=torch.stack([m[0]for m in mat],0)
    rr=torch.stack([m[1]for m in mat],0)
    labels=torch.as_tensor(d.y[tr],dtype=torch.float32)
    wt=torch.from_numpy(balance(d,tr))
    positive=torch.tensor(pos,dtype=torch.float32) if pos!=1 else None
    model=Fatigue(cfg,rec.mode)
    opt=torch.optim.Adam(model.parameters(),lr=rec.lr,weight_decay=rec.wd)
    hist=[]
    for epoch in range(1,rec.epochs+1):
        model.train()
        loss_sum=0.
        bins=torch.randint(total,(len(tr),),generator=rnd)
        for ix in torch.randperm(len(tr),generator=rng).split(rec.batch):
            x=xx[bins[ix],ix];r=rr[bins[ix],ix]
            if rec.noise:
                keep=torch.rand(len(ix),1,10,generator=rng)>=rec.noise
                keep[:,:,[0,2]]=True
                x=x*keep
            opt.zero_grad(set_to_none=True)
            logits=model(x,r)
            loss=F.binary_cross_entropy_with_logits(logits,labels[ix],weight=wt[ix],pos_weight=positive)
            if not torch.isfinite(loss):raise ValueError('non-finite loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            opt.step()
            loss_sum+=loss.item()*len(ix)
        hist.append(loss_sum/len(tr))
        if observer:observer(epoch,model,scale)
    return model.eval(),scale,hist

def control_check(seed,rows):
    ref=load(ROOT/'experiments/paired'/str(seed)/'fusion/baseline.json')
    diffs=[]
    for e,data in rows.items():
        known={r['key']:r for r in ref['rows'][str(e)]}
        assert len(known)==len(data)
        for r in data:
            k=known[r['key']]
            assert k['fold']==r['fold']and k['decision']==r['decision']
            diffs.append(abs(k['p']-r['p']))
    assert max(diffs)<1.e-6,max(diffs)
    return max(diffs)

def study(d,pre,rec,parts,variant,source):
    shift,pos=TRIALS[variant]
    rows={e:[]for e in CHECKPOINTS};folds=[]
    for f,tr,te in parts:
        assert not set(d.ids[tr])&set(d.ids[te])
        @torch.inference_mode()
        def assess(e,m,s):
            if e not in rows:return
            m.eval()
            x,r,_=transform(slice_data(pre[0],te),s,rec.settings,rec.mode)
            assert (r>0).any(1).all()
            prob=predict(m,x,r)
            z=x.clone();z[...,5:]=0.
            alt=predict(m,z,r)
            items=record(d,te,prob,.5,f)
            for a,b in zip(items,alt,strict=True):a['muted']=float(b)
            rows[e].extend(items)
        _,_,hist=train_trial(d,pre,tr,rec,shift,pos,f,assess)
        folds.append(dict(fold=f,train=np.unique(d.ids[tr]),test=np.unique(d.ids[te]),loss=hist))
    stats={}
    for e,seq in rows.items():
        assert len(seq)==len(set(o['key']for o in seq))==len(d.names)
        stats[e]=dict(overview(seq),change=np.mean([abs(o['p']-o['muted'])for o in seq]),
                        flips=sum(o['decision']!=(o['muted']>=.5)for o in seq))
    err=control_check(rec.seed,rows)if source=='base'and variant=='fixed' else None
    return dict(rows=rows,metrics=stats,folds=folds,baseline_reproduction_max_error=err)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--variant',nargs='+',choices=TRIALS,default=list(TRIALS))
    p.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=SEEDS)
    p.add_argument('--timing',type=Path)
    p.add_argument('--threads',type=int,default=1)
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    rec,_=settings()
    src=manifest('original53')
    d=read(src)
    assert len(d.names)==530 and len(np.unique(d.ids))==18
    parts=plan(d)
    pre,coverage=inputs(d,src,a.timing,any(TRIALS[n][0]for n in a.variant))
    source='base'if not a.timing else load(a.timing/'signals.json')['revision'][:12]
    print('INPUT',source,'valid offsets',coverage.sum(0),flush=True)
    for s in a.seeds:
        spec=replace(rec,seed=s,epochs=max(CHECKPOINTS))
        for name in a.variant:
            start=time.monotonic()
            meta=dict(variant=name,options=list(TRIALS[name]),seed=s,recipe=asdict(spec),source=source,
                files=d.fingerprints,script=raw_id(Path(__file__)),sig=signature(),
                timing=raw_id(a.timing/'signals.json') if a.timing else None)
            path=DEST/source/str(s)/(name+'.json')
            if path.exists():
                if load(path)['meta']!=meta:raise ValueError('模型参数或文件变化')
                continue
            result=study(d,pre,spec,parts,name,source)
            save(path,dict(meta=meta,elapsed=time.monotonic()-start,valid_offsets=coverage.sum(0),**result))
            print('FINISHED',source,name,s,brief(result['metrics'][10]),'sec',round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':main()
