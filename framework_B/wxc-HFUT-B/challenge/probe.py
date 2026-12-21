"""Test exactly what influences a fitted ten-channel classifier. No optimisation.
Comparisons use tensors already normalized by the locked model. These are
sensitivity tests, not causal proof and not selectable alternative models.
"""
from pathlib import Path
import argparse,os
import torch,numpy as np
from study import ROOT,BASE,LOCK,FROZEN,DEFAULT,lock_check,model_ref,read,manifest,cohort
from model import Predictor,transform,reduce_window,run_lstm
from features import NAMES,raw_id
from train import save,load,overview

def describe(a):
    a=np.asarray(a,dtype=float)
    a=a[np.isfinite(a)]
    if not len(a):return None
    return dict(n=len(a),mean=float(a.mean()),std=float(a.std()),p0=float(a.min()),
                p25=float(np.quantile(a,.25)),p50=float(np.median(a)),p95=float(np.quantile(a,.95)),p100=float(a.max()))

def effect(p,s):
    d=np.abs(np.asarray(p)-s)
    return dict(abs=describe(d),changed_over_1e5=int((d>1.e-5).sum()),
                changed_decision=int(((p>=.5)!=(s>=.5)).sum()))

@torch.inference_mode()
def run(inputs,path):
    state,net=model_ref(path)
    mode=state['mode']
    prep=reduce_window(inputs.x,inputs.q,net.cfg,mode)
    X,R,W=transform(prep,state['scale'],net.cfg,mode)
    ok=(R>0).any(1).numpy()
    X,R,W=(v[ok]for v in [X,R,W])
    outputs=[]
    activations={}
    def remember(name,x):
        activations.setdefault(name,[]).append(x.detach().numpy())
    for x,r in zip(X.split(32),R.split(32)):
        pred,query,key=net(x,r,True)
        fast=net(x,r)
        torch.testing.assert_close(pred,fast,rtol=1.e-5,atol=1.e-6)
        assert ((query>0)==(r>0)).all()
        assert (key.transpose(1,2)[r==0]==0).all()
        torch.testing.assert_close(query.sum(1),torch.ones(len(x)))
        torch.testing.assert_close(key.sum(2),torch.ones(len(x),4))
        h=run_lstm(net.lstm,x,r)
        z,m,_=net.attention(h,r,x,True)
        remember('input',x)
        remember('lstm',h)
        remember('attention',z)
        for i,layer in enumerate(net.fc):
            z=layer(z)
            if isinstance(layer,torch.nn.ReLU):remember(f'relu{i}',z)
        scores=z.squeeze(-1)
        derived=(scores*m).sum(1)
        torch.testing.assert_close(pred,derived,rtol=1.e-6,atol=1.e-6)
        remember('per_step',scores[...,None])
        remember('query',query)
        remember('key',key)
        remember('explicit',pred.sigmoid())
        remember('score',fast.sigmoid())
        if mode=='pulse':continue
        last=x.shape[1]-1
        for a,b in [(0,10),(10,20),(20,30),(1,3)]:
            blue=x.clone()
            blue[:,a:b]=0.
            if b<=last:assert torch.equal(blue[:,-1],x[:,-1])
            remember('ablate_bins_%s_%s'%(a,b),net(blue,r).sigmoid())
        swap=x.clone()
        swap[:,:-1]=x[:,:-1].flip(1)
        qswap=r.clone()
        qswap[:,:-1]=r[:,:-1].flip(1)
        assert torch.equal(swap[:,-1],x[:,-1]) and torch.equal(qswap[:,-1],r[:,-1])
        remember('reverse_prefix',net(swap,qswap).sigmoid())
        for name,idx in [('behavior',slice(0,5)),('pulse',slice(5,10)),*zip(NAMES,range(10))]:
            blank=x.clone()
            blank[...,idx]=0.
            remember('erase_'+name,net(blank,r).sigmoid())
    res={k:np.concatenate(v) for k,v in activations.items()}
    p=res['score']
    valid=res['query']>0
    layers={}
    for k in ('input','lstm','attention','relu1','relu4','per_step'):
        a=res[k][valid]
        layers[k]=dict(dim=a.shape[1],std=float(a.std(0).mean()),nonzero=float(np.mean(a!=0.)),
                       varying=int(np.count_nonzero(np.ptp(a,axis=0)>1e-7)),max_abs=float(np.abs(a).max()))
    vals={}
    for i,k in enumerate(NAMES):
        vals[k]=dict(measurement_rate=float(np.isfinite(inputs.x[ok,...,i]).mean()),
                    nonzero_weight=float((W[...,i]>0).float().mean()),
                    mean_weight=float(W[...,i].mean()),
                    scaled_std=float(X[...,i].std()))
    effect_names=['ablate_bins_','erase_','reverse_']
    effects={k:effect(p,s)for k,s in res.items()if any(k.startswith(n)for n in effect_names)}
    reduced_weights=res['key'].mean(1)
    effective=1./np.maximum(1.e-7,(reduced_weights**2).sum(1))
    report=dict(weights=raw_id(path),mode=mode,n=len(p),n_skipped=int((~ok).sum()),
                p=describe(p),distinct_scores=len(np.unique(p)),components=layers,channels=vals,effects=effects,
                max_fast_explicit_diff=float(abs(res['explicit']-p).max()),
                query_steps=describe((res['query']>0).sum(1)),
                key_effective_steps=describe(effective),
                key_peak_mass=describe(reduced_weights.max(1)),
                max_step_vote=float(res['query'].max()),min_steps=int(valid.sum(1).min()))
    rows=[]
    for i,key in enumerate(inputs.names[ok]):
        rows.append(dict(key=key,score=p[i],query=res['query'][i],attention=res['key'][i],
                         logits=res['per_step'][i,:,0],effects={k:res[k][i] for k in effects}))
    return report,rows

def probe(folder):
    lock_check()
    if not (folder/'independent.json').is_file():raise ValueError('先完成锁定评估')
    raw=load(folder/'b.json')['results']
    evidence={}
    for group,d in [('train',read(manifest('train18'))),('holdout',cohort(folder))]:
        evidence[group]={}
        for name in ('main','pulse'):
            rep,rows=run(d,FROZEN/'2026'/(name+'.pt'))
            if group=='holdout':
                scored={r['key']:r['p'] for r in raw[name+'/2026']}
                assert set(scored)=={r['key']for r in rows}
                err=max(abs(r['score']-scored[r['key']])for r in rows)
                if err>1.e-6:raise AssertionError(err)
                rep['max_repeat_error']=err
            if group=='train' and name=='main':
                save(folder/'temporal_example.json',rows[0])
            if group=='holdout' and name=='main':
                save(folder/'temporal_detail.json',rows)
            evidence[group][name]=rep
            print(group,name,'n',rep['n'],'unique scores',rep['distinct_scores'],
                  'last ReLU',rep['components']['relu4'],flush=True)
            if name=='main':
                for key in ['ablate_bins_0_10','reverse_prefix','erase_pulse','erase_behavior']:
                    print(key,'mean abs diff',round(rep['effects'][key]['abs']['mean'],7),
                          'flips',rep['effects'][key]['changed_decision'])
    save(folder/'mechanism.json',dict(lock=raw_id(LOCK),sets=evidence))
    print('COMPLETED mechanism check')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--study',type=Path,required=True)
    args=ap.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    probe(args.study.resolve())
