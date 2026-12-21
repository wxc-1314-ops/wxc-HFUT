"""Small controlled training tests. Only original53 is reachable as an input.
Keep the locked architecture, optimizer and labels. Never choose on the USB holdout.
"""
from pathlib import Path
from dataclasses import replace, asdict
import time,torch,numpy as np
from study import settings,ROOT,DEFAULT,SEEDS
from train import fit,cross,overview,save,load,predict,brief
from dataset import read,manifest
from model import reduce_window,transform,signature
from features import raw_id

def modify(base,cfg=None,**kwargs):
    return replace(base,settings=replace(base.settings,**(cfg or {})),**kwargs)
def experiments(r):
    r=replace(r,mode='pulse',epochs=16)
    return {
      'base':r,
      'free':replace(r,wd=0.),
      'retain':modify(r,dict(center_aux=.25)),
      'retain_free':modify(r,dict(center_aux=.25),wd=0.),
      'paper_scale':modify(r,dict(center_aux=0.,normalize='paper',clip=0.),wd=0.,noise=0.),
      'relax':modify(r,dict(center_aux=.65,clip=3.),wd=1.e-6),
      'raw':modify(r,dict(center_aux=0.),wd=0.,noise=0.),
      'regular':modify(r,dict(center_aux=0.,clip=2.),wd=1.e-5)}
def run():
    torch.set_num_threads(1)
    rec,_=settings()
    d=read(manifest('original53'))
    assert len(set(d.ids))==18 and len(d.y)==530
    target=ROOT/'experiments/pulse'
    epochs=[4,8,10,12,16]
    for name,r in experiments(rec).items():
        path=target/(name+'.json')
        meta=dict(source=raw_id(Path(__file__)),sig=signature(),data=d.fingerprints,params=asdict(r))
        if path.exists():
            if load(path)['meta']!=meta:raise ValueError('Cache changed '+name)
            continue
        t=time.monotonic()
        reduced=reduce_window(d.x,d.q,r.settings,r.mode)
        idx=np.arange(len(d.y))
        # Train-only diagnostic. Distinct scores and loss are not accuracy estimates.
        net,scale,loss,_=fit(d,reduced,idx,r)
        x,w,_=transform(reduced,scale,r.settings,r.mode)
        p=predict(net,x,w)
        print(name,'train score span',round(float(np.ptp(p)),7),'loss',round(loss[-1],6),flush=True)
        out,logs=cross(d,r,epochs=epochs,reduced=reduced)
        info={}
        for e,rows in out.items():
            scores=overview(rows)
            folds=[np.array([z['p']for z in rows if z['fold']==i])for i in range(1,6)]
            info[e]=dict(scores=scores,fold_spans=[np.ptp(v)for v in folds],
                         constant_folds=sum(np.ptp(v)<1.e-5 for v in folds))
            print(name,e,'flat',info[e]['constant_folds'],brief(scores),flush=True)
        save(path,dict(meta=meta,duration=time.monotonic()-t,diagnostic=dict(loss=loss,
             span=float(np.ptp(p)),distinct=len(np.unique(p))),measurements=info,predictions=out,groups=logs))
    print('COMPLETE pulse controls')
if __name__=='__main__':run()
