"""Isolate the two Q/K projection layers in the original 18-person development set.
No pre-trained weights are read. Every test record is generated out-of-fold.
"""
from pathlib import Path
from dataclasses import replace,asdict
import time
import numpy as np
import torch
from torch.nn import functional as F
import train,model,attention_factors,refine,dataset,study,probe
from model import Fatigue,fit_scale,transform,reduce_window
from features import ROOT,BASE,raw_id
from train import load,save,reset,record,overview
from dataset import read,manifest,balance
from study import SEEDS,settings
from refine import plan
from attention_factors import inspect

DIR=ROOT/'experiments'/'qk'
PLAN=BASE/'wxc-HFUT-B/docs/四头注意力训练复核方案.md'
VERSIONS={'baseline':(.0002,.001,1.),'free':(0.,.001,1.),'rate':(0.,.003,1.),
          'plain':(0.,.001,0.),'plain_rate':(0.,.003,0.)}
EPOCHS=(10,20)
def signature():
    src=[Path(m.__file__) for m in [train,model,attention_factors,refine,dataset,study,probe]]
    src += [Path(__file__),PLAN,Path(study.CONFIG)]
    return dict(src={f.relative_to(BASE).as_posix():raw_id(f) for f in src},model=model.signature(),
                torch=str(torch.__version__),numpy=np.__version__)

def choose_net(net,version):
    pair=[];other=[]
    for k,v in net.named_parameters():
        (pair if k.startswith(('attention.query.','attention.key.'))else other).append(v)
    assert len(pair)==4 and not set(map(id,pair))&set(map(id,other))
    wd,lr,_=VERSIONS[version]
    opt=torch.optim.Adam([{'params':other},{'params':pair,'lr':lr,'weight_decay':wd}],lr=.001,weight_decay=.0002)
    return pair,opt

def norm(params):
    return float(torch.stack([v.detach().square().sum()for v in params]).sum().sqrt())

@torch.inference_mode()
def validate(d,idx,x,r,net,scale,path,meta):
    net.eval()
    vals=[]
    for a,b in zip(x[idx].split(32),r[idx].split(32)):
        vals.extend(inspect(a,b,net))
    p=np.array([v['p']for v in vals])
    assert len(vals)==len(idx)
    rows=record(d,idx,p,.5,meta['fold'])
    for row,v in zip(rows,vals):row['diagnostics']=v
    # Intentionally use a development-only file format, not accepted by the live app.
    tmp=path.with_suffix('.staging')
    torch.save(dict(weights=net.state_dict(),scale=scale,meta=meta),tmp)
    tmp.replace(path)
    ck=torch.load(path,map_location='cpu',weights_only=True)
    assert torch.equal(ck['scale'],scale) and ck['meta']==meta
    with torch.inference_mode(False):
        witness=Fatigue(net.cfg,'fusion').eval()
        witness.load_state_dict(ck['weights'])
    assert all(torch.equal(t,ck['weights'][k]) for k,t in net.state_dict().items())
    pred=torch.cat([witness(a,b).sigmoid()for a,b in zip(x[idx].split(32),r[idx].split(32))]).numpy()
    delta=float(abs(pred-p).max())
    assert delta<=2.e-6 and np.array_equal(pred>=.5,p>=.5),(delta,meta)
    return dict(sha=raw_id(path),rows=rows,readback=delta)

def fold_run(folder,d,pre,recipe,version,part,sig):
    fold,tr,te=part
    basename=folder/('fold%02d'%fold)
    path=basename.with_suffix('.json')
    state=lambda e:folder/(basename.name+'_%02d.pt'%e)
    groups=dict(train=sorted(map(int,set(d.ids[tr]))),test=sorted(map(int,set(d.ids[te]))))
    assert not set(groups['train'])&set(groups['test'])and len(tr)+len(te)==len(d.y)
    info=dict(recipe=asdict(recipe),version=version,options=list(VERSIONS[version]),
              split=groups,fold=int(fold),files=d.fingerprints,sig=sig)
    if path.is_file():
        a=load(path)
        assert a['meta']==info
        assert all(raw_id(state(e))==a['eval'][str(e)]['sha']for e in EPOCHS)
        return a
    start=time.monotonic()
    seed=recipe.seed+fold
    reset(seed);torch.use_deterministic_algorithms(True)
    cfg=recipe.settings
    scale=fit_scale(pre[0][tr],cfg)
    x,r,_=transform(pre,scale,cfg,'fusion')
    assert (r>0).any(-1).all()
    ax=x[tr];ar=r[tr]
    y=torch.as_tensor(d.y[tr],dtype=torch.float32)
    weight=torch.from_numpy(balance(d,tr))
    net=Fatigue(cfg,'fusion')
    pair,opt=choose_net(net,version)
    rng=torch.Generator().manual_seed(seed)
    initial=norm(pair)
    history=[];test={}
    folder.mkdir(parents=True,exist_ok=True)
    for e in range(1,max(EPOCHS)+1):
        net.train()
        losses=0.;norms=[]
        for ix in torch.randperm(len(ax),generator=rng).split(recipe.batch):
            xx=ax[ix]
            mask=torch.rand((len(ix),1,10),generator=rng)>=recipe.noise
            mask[:,:,[0,2]]=True
            opt.zero_grad(set_to_none=True)
            out=net(xx*mask,ar[ix])
            loss=F.binary_cross_entropy_with_logits(out,y[ix],weight=weight[ix])
            if not torch.isfinite(loss):raise ValueError('loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
            grad=norm([p.grad for p in pair])
            size=norm(pair)
            norms.append((size,grad,.0002*size,VERSIONS[version][0]*size))
            opt.step()
            losses+=loss.item()*len(ix)
        history.append(dict(epoch=e,loss=losses/len(tr),qk_norm=norm(pair),batches=norms))
        if e in EPOCHS:
            # The verification model constructor also consumes randomness.
            # Preserve the training RNG so epoch 11 continues exactly where 10 left off.
            with torch.random.fork_rng(devices=[]):
                test[str(e)]=validate(d,te,x,r,net,scale,state(e),dict(fold=int(fold),groups=groups,
                          seed=int(recipe.seed),epoch=e,experiment=version,role='development_only'))
    result=dict(meta=info,eval=test,history=history,initial=initial,elapsed=time.monotonic()-start)
    save(path,result)
    print(recipe.seed,version,fold,round(initial,4),'->',round(history[9]['qk_norm'],4),
          '->',round(history[-1]['qk_norm'],4),round(result['elapsed'],2),'s',flush=True)
    return result

def run():
    torch.set_num_threads(1)
    d=read(manifest('original53'))
    assert len(set(d.ids))==18 and len(d.y)==530
    rec,_=settings()
    assert rec.mode=='fusion' and rec.wd==.0002 and rec.lr==.001 and rec.batch==32
    assert rec.epochs==10 and rec.settings.temp==rec.settings.events==1.
    pre=reduce_window(d.x,d.q,rec.settings)
    sig=signature()
    parts=plan(d);stats={};errors=[]
    for name,(_,_,events) in VERSIONS.items():
        stats[name]={}
        for sd in SEEDS:
            bound=replace(rec,epochs=20,settings=replace(rec.settings,events=events),seed=sd)
            folder=DIR/name/str(sd)
            packed=[]
            ref=load(ROOT/'experiments/anchor/base'/str(sd)/'fixed.json')['rows']['10'] if name=='baseline'else []
            for part in parts:
                item=fold_run(folder,d,pre,bound,name,part,sig)
                if ref:
                    expected=[z for z in ref if z['fold']==part[0]]
                    actual=item['eval']['10']['rows']
                    assert [z['key']for z in expected]==[z['key']for z in actual]
                    errors.append(max(abs(a['p']-b['p'])for a,b in zip(expected,actual)))
                    assert max(errors)<=1e-7,errors
                packed.append(item)
            for e in EPOCHS:
                rows=[r for p in packed for r in p['eval'][str(e)]['rows']]
                assert len({r['key']for r in rows})==len(rows)==len(d.y)
                stats[name].setdefault(str(e),{})[str(sd)]=overview(rows)
        for e in EPOCHS:
            print('FINISH',name,e,{k:round(float(np.mean([s[k]for s in stats[name][str(e)].values()])),6)
                       for k in ('accuracy','balanced','recall','specificity','F1','fold_auc')},flush=True)
    assert signature()==sig
    save(DIR/'summary.json',dict(stats=stats,sig=sig,errors=errors))
    print('PASS',max(errors))
if __name__=='__main__':run()
