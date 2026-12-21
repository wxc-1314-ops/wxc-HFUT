"""Disentangle learned query/key scores, event bias, quality and temporal readout
in the fixed B model. This script never updates a model or reads raw video.
Change one term at a time after fitting, compare on exactly the same windows.
"""
from pathlib import Path
import argparse
import numpy as np
import torch
from study import ROOT,BASE,LOCK,FROZEN,DEFAULT,lock_check,model_ref,cohort
from model import transform,reduce_window,run_lstm
from features import raw_id
from train import load,save
from probe import describe

def tv(a,b):return .5*(a-b).abs().sum(-1)

@torch.inference_mode()
def inspect(x,r,net):
    """Keep event and quality priors fixed while removing qk, and vice versa."""
    assert net.cfg.readout=='step' and net.mode=='fusion'
    layer=net.attention
    h=run_lstm(net.lstm,x,r)
    b,t,c=h.shape
    assert c==128 and layer.heads==4 and t==30
    def split(f):return f(h).view(b,t,4,c//4).transpose(1,2)
    q,k,v=map(split,(layer.query,layer.key,layer.value))
    rel=r.log()[:,None,None,:]
    votes=r/r.sum(-1,keepdim=True)
    events=torch.stack(((-x[...,0]).relu(),x[...,2].relu(),x[...,1].relu(),x[...,3].abs()),1).clamp(0,1)
    prior=(net.cfg.events*events).log1p()[:,:,None,:]
    qk=(q@k.transpose(-1,-2))*((c//4)**-.5/net.cfg.temp)
    full=(qk+rel+prior).softmax(-1)
    by_event=(rel+prior).softmax(-1).expand_as(full)
    by_qk=(rel+qk).softmax(-1)
    by_rel=rel.softmax(-1).expand_as(full)
    ok=r>0
    # The readout averages all valid queries, while qk is computed per query.
    # Distinguish an almost-uniform mean attention map from high variation
    # between query rows that merely cancels out when averaged.
    def mass(m):
        return torch.einsum('bt,bhts->bhs',votes,m)
    def perq(m):
        return (votes[:,None,:]*m).sum(-1)
    def project(m):
        z=(m@v).transpose(1,2).reshape(b,t,c)
        return layer.out(z)
    def prob(m):
        return (net.fc(project(m)).squeeze(-1)*votes).sum(-1).sigmoid()
    keys=mass(full)
    assert torch.isfinite(full).all() and not torch.any(keys.transpose(1,2)[~ok])
    torch.testing.assert_close(keys.sum(-1),torch.ones(b,4),rtol=0,atol=1e-6)
    original=net(x,r).sigmoid()
    original_ex,m,ma=net(x,r,True)
    torch.testing.assert_close(m,votes)
    torch.testing.assert_close(ma,keys,rtol=1e-5,atol=1e-6)
    torch.testing.assert_close(prob(full),original,rtol=0,atol=2e-6)
    torch.testing.assert_close(original_ex.sigmoid(),original,rtol=0,atol=2e-6)
    # Reordering unrelated samples cannot influence a prediction.
    torch.testing.assert_close(net(x.flip(0),r.flip(0)).sigmoid().flip(0),original,rtol=0,atol=2e-6)
    torch.testing.assert_close(net(x[:1],r[:1]).sigmoid(),original[:1],rtol=0,atol=2e-6)
    z=project(full)
    individual=net.fc(z).squeeze(-1)
    last=(ok.long()*torch.arange(t)).amax(-1)
    last_raw=individual[torch.arange(b),last].sigmoid()
    pre=net.fc((z*votes[:,:,None]).sum(1)).flatten().sigmoid()
    values={'same':prob(full),'no_qk':prob(by_event),'no_prior':prob(by_qk),'rel_only':prob(by_rel),
            'last':last_raw,'pre':pre}
    for j in range(4):
        remove=full.clone()
        remove[:,j]=by_event[:,j]
        values['no_qk_'+str(j+1)]=prob(remove)
    xrev=x.clone();rrev=r.clone()
    xrev[:,:-1]=x[:,:-1].flip(1);rrev[:,:-1]=r[:,:-1].flip(1)
    values['reverse']=net(xrev,rrev).sigmoid()
    heads={'effective':1/keys.square().sum(-1),
           'peak':keys.amax(-1),
           'tv_qk':perq(tv(full,by_event)),
           'tv_prior':perq(tv(full,by_qk)),
           'tv_vs_quality':perq(tv(full,by_rel)),
           'tv_query':perq(tv(full,keys[:,:,None,:]))}
    sep=tv(keys[:,[0,0,0,1,1,2]],keys[:,[1,2,3,2,3,3]]).mean(1)
    return [dict(p=float(original[i]),scores={k:float(a[i])for k,a in values.items()},
                 n_ok=int(ok[i].sum()),peer_distance=float(sep[i]),
                 heads={k:a[i].tolist()for k,a in heads.items()}) for i in range(b)]

def summarize(rows):
    base=np.array([r['p']for r in rows])
    delta={}
    for key in rows[0]['scores']:
        x=np.array([r['scores'][key] for r in rows])
        assert np.isfinite(x).all()and (x<=1).all()and (x>=0).all()
        delta[key]=dict(absolute=describe(abs(x-base)),flips=int(((x>=.5)!=(base>=.5)).sum()))
    heads={}
    for k in rows[0]['heads']:
        arr=np.array([r['heads'][k]for r in rows])
        assert arr.shape==(len(rows),4)and np.isfinite(arr).all()
        heads[k]=dict(mean=arr.mean(0).tolist(),overall=describe(arr.mean(1)))
    return dict(n=len(rows),median_bins=float(np.median([r['n_ok']for r in rows])),
                heads=heads,changes=delta,between_heads=describe([r['peer_distance']for r in rows]),
                max_diff=max(abs(r['p']-r['recorded'])for r in rows))

def split_eval(folder,cv):
    data=cohort(folder,cv)
    if cv:
        src=folder/'cv/b/main/out_of_fold.json'
        out=load(src);original=out['rows']
        tasks=[(z['fold'],BASE/z['file'],z['test'],z['sha256'])for z in out['folds']]
    else:
        src=folder/'b.json';original=load(src)['results']['main/2026']
        tasks=[(0,FROZEN/'2026/main.pt',np.unique(data.ids).tolist(),raw_id(DEFAULT))]
    scores={r['key']:r for r in original}
    allrows=[];models={}
    assert len(scores)==len(original)
    for fold,pt,test,sha in tasks:
        assert raw_id(pt)==sha
        models[str(fold)]=sha
        state,net=model_ref(pt)
        assert not set(state['train'])&set(test)
        rows=np.flatnonzero(np.isin(data.ids,test))
        p=reduce_window(data.x[rows],data.q[rows],net.cfg,net.mode)
        x,r,_=transform(p,state['scale'],net.cfg,net.mode)
        valid=(r>0).any(1).numpy()
        subset=rows[valid]
        assert len(subset)>0
        rec=[]
        for a,b in zip(x[valid].split(32),r[valid].split(32)):
            rec.extend(inspect(a,b,net))
        assert len(subset)==len(rec)
        for i,record in zip(subset,rec):
            key=str(data.names[i]);ref=scores[key]
            assert ref['fold']==fold and int(data.ids[i])==ref['person'] and int(data.y[i])==ref['truth']
            assert abs(ref['p']-record['p'])<1.e-6 and ref['decision']==int(record['p']>=.5)
            record.update(key=key,fold=fold,recorded=ref['p'])
            allrows.append(record)
    assert len(allrows)==len(scores) and {v['key']for v in allrows}==set(scores)
    summary=summarize(allrows)
    assert summary['changes']['same']['flips']==0
    return dict(summary=summary,rows=allrows,sources=models,ref=raw_id(src))
def main(folder):
    lock_check()
    record={'lock':raw_id(LOCK),'author':raw_id(Path(__file__))}
    for which in ('holdout','cv'):
        record[which]=split_eval(folder,which=='cv')
        s=record[which]['summary']
        print(which,s['n'],'max diff',s['max_diff'],flush=True)
        for key,z in s['heads'].items():print(key,np.round(z['mean'],6),flush=True)
        for key,z in s['changes'].items():print(key,round(z['absolute']['mean'],7),z['flips'],flush=True)
    save(folder/'attention_factors.json',record)
    print('PASS')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--study',required=True,type=Path)
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    main(p.parse_args().study.resolve())
