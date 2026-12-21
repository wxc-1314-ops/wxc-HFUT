"""Isolate calibration in a separate protocol with known awake enrollment.
Do not pass precomputed references, file grades or ids to the network.
The enrollment file never supplies any supervised training windows.
"""
from dataclasses import asdict,replace
from pathlib import Path
import argparse,time
import numpy as np
import torch
from dataset import manifest,read,subset,splits
from features import ROOT,raw_id
from study import settings,SEEDS
from train import save,load,brief
from model import signature
from refine import Trial,study

OUT=ROOT/'experiments'/'enrollment'
CHOICES={'automatic':(False,.6),'reference':(True,.6),'fixed':(False,0.),'reference_only':(True,0.)}

def enroll(x,q):
    v=x[(q>0)&np.isfinite(x)&(x>.055)&(x<.47)]
    if len(v)<600:raise ValueError('校准眼部点不足')
    return float(np.clip(np.percentile(v,96),.24,.38)),len(v)

def partition(ds):
    meta={}
    folds=list(splits(ds))
    positions=[]
    for person in np.unique(ds.ids):
        allp=np.flatnonzero(ds.ids==person)
        if not {0,5,10}<=set(ds.levels[allp]):
            meta[int(person)]=dict(reason='缺少一种状态')
            continue
        refs=[i for i in allp if ds.levels[i]==0 and int(ds.names[i].split('@')[1])<=180]
        try:factor,observations=enroll(ds.x[refs,:,0],ds.q[refs,:,0])
        except ValueError:
            meta[int(person)]=dict(reason='180 秒内参考不足')
            continue
        meta[int(person)]=dict(reference=factor,n=observations,keys=ds.names[refs].tolist())
        positions.extend(i for i in allp if ds.levels[i] in {5,10})
    use=np.array(sorted(positions),dtype=int)
    d=subset(ds,use)
    assert set(d.levels)=={5,10} and len(np.unique(d.ids))>=15
    assert not {a.split('@')[0] for a in d.names}&{a.split('@')[0]for rec in meta.values() for a in rec.get('keys',[])}
    assert all(int(a.split('_')[0])==p and a.split('_')[1].split('@')[0]=='0' and 0<int(a.split('@')[1])<=180
        for p,rec in meta.items() for a in rec.get('keys',[]))
    params=np.array([meta[int(p)]['reference'] for p in d.ids],np.float32)
    samples=[]
    for f,a,b,c in folds:
        tr=np.flatnonzero(np.isin(d.ids,np.r_[a,b]))
        te=np.flatnonzero(np.isin(d.ids,c))
        assert not set(d.ids[tr])&set(d.ids[te]) and len(tr)+len(te)==len(use)
        assert set(d.y[tr])==set(d.y[te])=={0,1}
        samples.append((f,tr,te))
    assert sorted(np.concatenate([t[2]for t in samples]))==list(range(len(use)))
    return d,params,meta,samples

def run(threads):
    torch.set_num_threads(threads)
    ds=read(manifest('original53'))
    assert len(ds.y)==530 and len(np.unique(ds.ids))==18
    d,refs,meta,parts=partition(ds)
    del ds
    y=d.x.copy()
    y[:,:,0]*=.31/refs[:,None]
    assert np.allclose(y[:,:,1:],d.x[:,:,1:],equal_nan=True)
    assert np.all(np.isfinite(y[:,:,0])==np.isfinite(d.x[:,:,0]))
    alt=replace(d,x=y)
    base,_=settings()
    assert base.epochs==10 and base.settings.relative==.6
    test_keys=sorted(d.names.tolist())
    result={'persons':meta,'n':len(d.y),'groups':len(np.unique(d.ids)),'files':d.fingerprints,'trials':{}}
    print('DATA',result['n'],'subjects',result['groups'],'excluded',[k for k,v in meta.items()if 'reason'in v])
    for seed in SEEDS:
        result['trials'][seed]={}
        for name,(use,relative) in CHOICES.items():
            spec=replace(base,seed=seed,settings=replace(base.settings,relative=relative))
            trial=Trial(spec)
            info=dict(seed=seed,trial=asdict(trial),choice=name,references=bool(use),sig=signature(),
                files=d.fingerprints,script=raw_id(Path(__file__)),
                trainer=raw_id(Path(__file__).with_name('train.py')),refine=raw_id(Path(__file__).with_name('refine.py')))
            path=OUT/str(seed)/(name+'.json')
            if path.exists():
                res=load(path)
                if res['info']!=info:raise ValueError('配置变化，另选输出位置')
            else:
                start=time.monotonic()
                r=study(alt if use else d,trial,parts,[base.epochs])
                save(path,dict(info=info,elapsed=time.monotonic()-start,**r))
                res=load(path)
            pred=res['rows']['10']
            assert sorted(r['key'] for r in pred)==test_keys
            assert all(int(r['key'].split('_')[1].split('@')[0]) in (5,10)for r in pred)
            m=res['metrics']['10']
            result['trials'][seed][name]=dict(metrics=m,file=path.relative_to(ROOT).as_posix(),sha256=raw_id(path))
            print(seed,name,brief(m),'sens/spec',round(m['recall'],3),round(m['specificity'],3),flush=True)
    save(OUT/'summary.json',result)
    print('PASS personal calibration controls')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--threads',type=int,default=1)
    run(ap.parse_args().threads)
