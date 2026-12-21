"""Development-only per-subject normalization using disjoint known-awake material."""
from pathlib import Path
from dataclasses import asdict,replace
import time,hashlib,sys,os
import numpy as np
import torch
from dataset import read,manifest
from features import ROOT,BASE,raw_id,NAMES
from study import settings,lock_check,SEEDS
from personal import partition
from model import Fatigue,reduce_window,fit_scale,transform
from train import fit,record,predict,overview,save,load

OUT=ROOT/'experiments/reference_features'
PLAN=BASE/'wxc-HFUT-B/docs/十维个人参考复核方案.md'
BASELINE=ROOT/'experiments/enrollment/summary.json'
OPTIONS=['original','keep','eyes','center','spread']

def ref_stat(sig,quality):
    v=np.asarray(sig,dtype='float64').reshape(-1,10)
    w=np.asarray(quality,dtype='float64').reshape(-1,10)
    w=np.where(np.isfinite(v)&(w>0.),w,0.)
    valid=((w>0).sum(0)>=20)&(w.sum(0)>=5.)
    w=w/np.maximum(w.sum(0,keepdims=True),1.e-8)
    v=np.where(w>0.,v,0.)
    mu=(w*v).sum(0)
    sd=np.sqrt((w*(v-mu)**2).sum(0))
    return np.where(valid,mu,np.nan),np.where(valid,sd,np.nan)
def group_pre(v,people,enrollment):
    train=sorted(set(int(p)for p in people))
    mean=[];scale=[]
    for j in range(10):
        centers=[enrollment[p][0][j]for p in train if np.isfinite(enrollment[p][0][j])]
        spreads=[enrollment[p][1][j]for p in train if np.isfinite(enrollment[p][1][j])]
        mean.append(float(np.mean(centers)if centers else np.nanmean(v[...,j])))
        scale.append(float(np.median(spreads)if spreads else 0.))
    assert np.isfinite(mean+scale).all()
    return np.array(mean),np.array(scale)
def adjust(pre,ids,reference,train,variant):
    assert variant in OPTIONS
    z,q,s=pre
    mu,sd=group_pre(z[train],ids[train],reference)
    if variant in ('original','keep'):return pre,mu,sd
    data=z.copy()
    col=[0,2]if variant=='eyes'else list(range(10))
    for p in sorted(set(ids)):
        m,v=reference[int(p)]
        center=np.where(np.isfinite(m),m,mu)
        scale=np.ones(10,dtype='float64')
        if variant=='spread':
            ok=np.isfinite(v)&(v>1.e-6)&(sd>1.e-6)
            scale[ok]=np.clip(sd[ok]/v[ok],.5,2.)
        loc=np.flatnonzero(ids==p)
        a=np.ix_(loc,np.arange(data.shape[1]),col)
        data[a]=(data[a]-center[col])*scale[col]
    assert np.array_equal(np.isfinite(data),np.isfinite(z))
    return (data,q,s),mu,sd
def controls(pre,d,stats,tr,te,name,cfg):
    y,mu,sd=adjust(pre,d.ids,stats,tr,name)
    fake={p:(m+1.e5,v*.001)if p in d.ids[te]else(m,v)for p,(m,v)in stats.items()}
    yy,mm,vv=adjust(pre,d.ids,fake,tr,name)
    assert np.array_equal(mu,mm)and np.array_equal(sd,vv)
    assert np.array_equal(y[0][tr],yy[0][tr],equal_nan=True)
    if name in ('eyes','center','spread'):assert not np.array_equal(y[0][te],yy[0][te],equal_nan=True)
    scale=fit_scale(y[0][tr],cfg)
    assert torch.equal(scale,fit_scale(yy[0][tr],cfg))
    return y,dict(mean=mu,spread=sd,stress=True)
def train_one(d,prepared,subset,variant,parts,seed,src):
    rec,_=settings()
    cfg=rec.settings
    if variant in ('keep','center','spread'):cfg=replace(cfg,center_aux=0.)
    rec=replace(rec,seed=seed,settings=cfg)
    base=OUT/variant/str(seed)
    dest=base/'score.json'
    spec=dict(source=src,recipe=asdict(rec),variant=variant)
    if dest.is_file():
        out=load(dest)
        assert out['spec']==spec and all(raw_id(base/g['file'])==g['sha256']for g in out['folds'])
        print('VERIFIED',seed,variant,flush=True)
        return out
    base.mkdir(parents=True,exist_ok=True)
    rows=[];folds=[]
    for f,tr,te in parts:
        assert not set(d.ids[tr])&set(d.ids[te])
        pre,check=controls(prepared,d,subset,tr,te,variant,cfg)
        net,scale,loss,_=fit(d,pre,tr,rec,fold=f)
        x,r,g=transform(pre,scale,cfg)
        assert (r>0).any(-1).all()
        a=predict(net,x[te],r[te])
        before=base/f'fold{f:02d}.tmp'
        after=before.with_suffix('.pt')
        info=dict(train=np.unique(d.ids[tr]).tolist(),test=np.unique(d.ids[te]).tolist(),fold=f)
        torch.save(dict(**info,weights=net.state_dict(),scale=scale,variant=variant,role='development_enrollment',
                     mean=torch.from_numpy(check['mean']),spread=torch.from_numpy(check['spread'])),before)
        s=torch.load(before,weights_only=True,map_location='cpu')
        other=Fatigue(cfg)
        other.load_state_dict(s['weights'])
        assert torch.equal(scale,s['scale'])and all(torch.equal(w,s['weights'][k])for k,w in net.state_dict().items())
        assert np.array_equal(s['mean'].numpy(),check['mean']) and np.array_equal(s['spread'].numpy(),check['spread'])
        b=predict(other,x[te],r[te])
        delta=float(abs(a-b).max())
        assert delta<1.e-6 and np.array_equal(a>=.5,b>=.5)
        before.replace(after)
        rows.extend(record(d,te,b,.5,f))
        folds.append(dict(**info,history=loss,delta=delta,file=after.name,sha256=raw_id(after),audit=check))
    assert set(d.names)=={t['key']for t in rows}and len(rows)==len(d.y)
    drift=None
    if variant=='original':
        proof=load(BASELINE)['trials'][str(seed)]['automatic']
        file=ROOT/proof['file']
        assert raw_id(file)==proof['sha256']
        ref=load(file)['rows']['10']
        assert [r['key']for r in rows]==[r['key']for r in ref]
        drift=max(abs(u['p']-v['p'])for u,v in zip(rows,ref))
        assert drift<1.e-6 and all(u['decision']==v['decision'] for u,v in zip(rows,ref))
    result=dict(spec=spec,rows=rows,measure=overview(rows),folds=folds,drift=drift)
    save(dest,result)
    return result

def source(d):
    return dict(files=d.fingerprints,script=raw_id(Path(__file__)),reference=raw_id(BASELINE),
                partition=raw_id(Path(__file__).with_name('personal.py')),plan=raw_id(PLAN))
def main():
    torch.set_num_threads(1);lock_check()
    orig=read(manifest('original53'))
    d,_,meta,parts=partition(orig)
    assert len(d.y)==344 and len(set(d.ids))==17
    sec=[i for i,k in enumerate(orig.names)if orig.ids[i]in d.ids and k in meta[int(orig.ids[i])].get('keys',[])]
    assert all(orig.levels[i]==0 for i in sec)and not set(orig.names[sec])&set(d.names)
    cfg=settings()[0].settings
    sig,q,_=reduce_window(orig.x[sec],orig.q[sec],cfg)
    us=orig.ids[sec];del orig
    stats={int(p):ref_stat(sig[us==p],q[us==p])for p in sorted(set(d.ids))}
    ok=np.array([np.isfinite(x[0])for x in stats.values()]).sum(0).tolist()
    print('REFERENCE',len(sec),len(stats),'counts',ok,flush=True)
    prep=reduce_window(d.x,d.q,cfg)
    stable=source(d)
    board={}
    for variant in OPTIONS:
        board[variant]={}
        for seed in SEEDS:
            t=time.monotonic()
            out=train_one(d,prep,stats,variant,parts,seed,stable)
            board[variant][seed]=out['measure']
            print('DONE',variant,seed,'BA',round(out['measure']['balanced'],5),'drift',out['drift'],'s',round(time.monotonic()-t,1),flush=True)
    assert source(d)==stable
    save(OUT/'summary.json',dict(source=stable,counts=dict(zip(NAMES,ok)),references={p:v['keys']for p,v in meta.items()if 'keys'in v},
         scores=board))
    print('PASS',flush=True)
if __name__=='__main__':main()
