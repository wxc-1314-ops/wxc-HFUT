"""Development-only test of training-time EAR masking and input multipliers.
Use the existing ten features, LSTM-MHA, FC layers and weighted binary loss.
No feature selection, threshold selection, ensemble or test-set refit.
"""
import sys,time,os,itertools,math
from pathlib import Path
from dataclasses import asdict,replace
import torch,numpy as np
import torch.nn.functional as F
from features import BASE,ROOT,raw_id,feature_version
from model import Fatigue,fit_scale,reduce_window,transform,signature
from study import lock_check,settings,LOCK,SEEDS
from dataset import read,manifest,balance,splits
from train import reset,predict,record,save,load,overview,brief
PLAN=BASE/'wxc-HFUT-B/docs/眼部输入依赖核验方案.md'
OUT=ROOT/'experiments/eye_dependence'
ORDER=['base','E','P','A','EP','EA','PA','EPA']
ABLATE={'EAR':[0],'PERCLOS':[2],'MAR_Pose':[1,3,4],'Pulse':[5,6,7,8,9]}
def parameters(mode,seed):
    assert mode in ORDER and seed in SEEDS
    opt,_=settings()
    assert opt.mode=='fusion'and opt.noise==.10 and opt.epochs==10 and opt.batch==32
    c=opt.settings
    assert c.phys==.4 and c.aux==.35 and c.pct_gain==.5
    return replace(opt,seed=seed,settings=replace(c,pct_gain=1. if 'P'in mode else .5,
                     aux=1. if 'A'in mode else .35,phys=1. if 'A'in mode else .4))
def origin():
    return dict(code=raw_id(Path(__file__)),plan=raw_id(PLAN),lock=raw_id(LOCK),
       features=feature_version(),torch=str(torch.__version__),ablate=ABLATE)
def run_fold(output,d,red,mode,sd,split):
    folder=output/mode/str(sd)
    f,build,valid,test=split
    tr=np.flatnonzero(np.isin(d.ids,np.r_[build,valid]))
    te=np.flatnonzero(np.isin(d.ids,test))
    assert len(tr)+len(te)==len(d.y)and not set(d.ids[tr])&set(d.ids[te])
    rec=parameters(mode,sd);cfg=rec.settings
    prob=.30 if 'E'in mode else .0
    desc=dict(mode=mode,seed=sd,fold=f,train=sorted(set(map(int,d.ids[tr]))),test=sorted(map(int,test)),
       files=d.fingerprints,setting=asdict(rec),ear_drop=prob,protocol=origin())
    pt=folder/f'f{f}.pt';log=folder/f'f{f}.json'
    if log.exists():
        old=load(log)
        assert old['meta']==desc and raw_id(pt)==old['sha']
        return old['rows']
    reset(sd+f);torch.use_deterministic_algorithms(True)
    scale=fit_scale(red[0][tr],cfg)
    x,r,_=transform(red,scale,cfg)
    assert (r>0).any(1).all()
    a,b=x[tr],r[tr]
    y=torch.from_numpy(d.y[tr]).float();w=torch.from_numpy(balance(d,tr))
    net=Fatigue(cfg)
    optim=torch.optim.Adam(net.parameters(),lr=rec.lr,weight_decay=rec.wd)
    g=torch.Generator().manual_seed(sd+f)
    hist=[];masks=0
    for epoch in range(1,11):
        net.train()
        v=0.
        for idx in torch.randperm(len(a),generator=g).split(rec.batch):
            unif=torch.rand(len(idx),1,10,generator=g)
            mask=unif>=rec.noise
            mask[:,:,2]=True
            mask[:,:,0]=unif[:,:,0]>=prob
            masks+=int((~mask[:,:,0]).sum())
            optim.zero_grad(set_to_none=True)
            logits=net(a[idx]*mask,b[idx])
            loss=F.binary_cross_entropy_with_logits(logits,y[idx],weight=w[idx])
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
            optim.step();v+=loss.item()*len(idx)
        hist.append(v/len(a))
    rows=record(d,te,predict(net,x[te],r[te]),.5,f)
    for key,ix in ABLATE.items():
        z=x[te].clone()
        z[:,:,ix]=0.
        p=predict(net,z,r[te])
        for arow,val in zip(rows,p,strict=True):arow[key]=float(val)
    assert (prob==0 and masks==0)or(.27<masks/(10*len(tr))<.33)
    if mode=='base':
        control=load(ROOT/'development'/str(sd)/'main/out_of_fold.json')
        old={v['key']:v for v in control['rows']if v['fold']==f}
        assert set(old)=={r['key']for r in rows}
        error=max(abs(v['p']-old[v['key']]['p'])for v in rows)
        assert error<1.e-6 and all(old[v['key']]['decision']==v['decision']for v in rows),(error,sd,f)
    else:error=None
    folder.mkdir(exist_ok=True,parents=True)
    tmp=pt.with_suffix('.pending')
    torch.save(dict(weights=net.state_dict(),scale=scale,meta=desc,scope='dev_only'),tmp)
    tmp.replace(pt)
    save(log,dict(meta=desc,sha=raw_id(pt),loss=hist,masks=masks,exposures=len(tr)*10,rows=rows,drift=error))
    return rows
def main():
    torch.set_num_threads(1)
    lock_check()
    data=read(manifest('original53'))
    assert len(data.inventory)==53 and len(data.y)==530 and len(np.unique(data.ids))==18
    red=reduce_window(data.x,data.q,settings()[0].settings)
    summary={};t=time.monotonic()
    for mode in ORDER:
        summary[mode]={}
        for sd in SEEDS:
            records=[]
            for sp in splits(data,'dev'):records.extend(run_fold(OUT,data,red,mode,sd,sp))
            assert len(records)==530==len(set(r['key']for r in records))
            m=overview(records)
            summary[mode][sd]=m
            print(mode,sd,brief(m),round(time.monotonic()-t,2),'s',flush=True)
    save(OUT/'complete.json',dict(meta=origin(),groups=summary))
    print('PASS',len(SEEDS)*len(ORDER)*5)
if __name__=='__main__':
    if not __debug__:raise SystemExit('enable checks')
    main()
