"""Subject-level nested audit, 18 development people only. Does not read the external results.
A single inner fit can supply both directions of a validation block pair because the two blocks
are wholly excluded from that model's statistics, class weights and optimization.
"""
from pathlib import Path
from dataclasses import replace,asdict
from itertools import combinations
import hashlib,time,sys,argparse,json
import numpy as np
import torch
from torch.nn import functional as F
import model,train
from model import Fatigue,signature,reduce_window,transform,fit_scale
from features import BASE,ROOT,raw_id
from train import reset,fit,slice_data,predict,record,overview,save,load
from dataset import manifest,read,balance,subset
from refine import plan
from study import settings,SEEDS

NAMES=('control','open','range','active','block')
CHOICES=('threshold','method','joint')
CUTS=np.arange(14,27)/40.
OUT=ROOT/'experiments'/'nested'
PLAN=BASE/'wxc-HFUT-B/docs/按人嵌套复核方案.md'

def calibrate(v,q,cfg,kind):
    v=np.asarray(v,np.float32)
    keep=(q>0)&np.isfinite(v)
    a=np.where(keep,v,np.nan)
    present=keep.any(1)
    change=kind in ('open','active')
    soft=kind in ('range','active')
    top=np.full(len(a),.31,dtype='float32')
    if present.any():
        top[present]=np.nanpercentile(a[present],92 if change else 96,axis=1).clip(*((.22,.40) if change else (.24,.38)))
    top=.31+(.90 if change else cfg.relative)*(top-.31)
    scaled=a/top[:,None]
    initial=np.where(keep,scaled,-np.inf)
    m=initial.copy()
    for k in range(1,cfg.sustained):
        m[:,k:]=np.maximum(m[:,k:],initial[:,:-k])
    m=np.where(keep,m,np.nan)
    return .1*m+.9*np.clip(m,.60,.90) if soft else np.clip(m,.62,.82)

def reduce(x,q,cfg,kind):
    if kind not in NAMES:raise ValueError(kind)
    if kind in ('control','block'):return reduce_window(x,q,cfg,'fusion')
    z=x.copy()
    z[...,0]=calibrate(x[...,0],q[...,0],cfg,kind)
    return reduce_window(z,q,replace(cfg,relative=0,sustained=1,eye_range=0),'fusion')
def neighbor(names,y,ids):
    loc={s:i for i,s in enumerate(names)}
    pairs=[]
    for i,v in enumerate(names):
        file,end=v.split('@')
        for off in (-60,60):
            j=loc.get(file+f'@{int(end)+off:05d}',i)
            assert ids[i]==ids[j] and y[i]==y[j] and names[j].split('@')[0]==file
            pairs.append(j)
    return torch.tensor(pairs,dtype=torch.long).reshape(-1,2)

def fit_block(ds,pre,rec,fold):
    """The extra neighbor is drawn from this training-only subset. No class info enters the model."""
    seed=rec.seed+fold
    reset(seed);torch.use_deterministic_algorithms(True)
    rng=torch.Generator().manual_seed(seed)
    net=Fatigue(rec.settings,rec.mode)
    scale=fit_scale(pre[0],rec.settings)
    x,r,_=transform(pre,scale,rec.settings,rec.mode)
    assert (r>0).any(1).all()
    wt=torch.from_numpy(balance(ds,np.arange(len(ds.y))))
    y=torch.as_tensor(ds.y,dtype=torch.float32)
    pair=neighbor(ds.names,ds.y,ds.ids)
    opt=torch.optim.Adam(net.parameters(),lr=rec.lr,weight_decay=rec.wd)
    hist=[]
    for epoch in range(rec.epochs):
        net.train()
        value=0.
        for ix in torch.randperm(len(x),generator=rng).split(rec.batch):
            jx=pair[ix,epoch%2]
            full=torch.cat((ix,jx))
            a=x[full];b=r[full]
            if rec.noise:
                keep=torch.rand((len(ix),1,10),generator=rng)>=rec.noise
                keep[:,:,[0,2]]=True
                a=a*torch.cat((keep,keep))
            opt.zero_grad(set_to_none=True)
            logits=net(a,b)
            left,right=logits.chunk(2)
            primary=F.binary_cross_entropy_with_logits(left,y[ix],weight=wt[ix],reduction='none')
            together=F.binary_cross_entropy_with_logits(.5*(left+right),y[ix],weight=wt[ix],reduction='none')
            loss=torch.where(jx==ix,primary,.5*(primary+together)).mean()
            if not torch.isfinite(loss):raise ValueError('invalid loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True);opt.step()
            value+=loss.item()*len(ix)
        hist.append(value/len(x))
    return net.eval(),scale,hist

def fingerprint(spec):
    scripts=[Path(__file__),PLAN,Path(model.__file__),Path(train.__file__),Path(__file__).with_name('dataset.py')]
    return dict(src={x.name:raw_id(x)for x in scripts},signature=signature(),recipe=asdict(spec))

def train_only(d,pre,indices,spec,fold,kind):
    trainset=subset(d,indices)
    mapped=slice_data(pre,indices)
    if kind=='block':return fit_block(trainset,mapped,spec,fold)
    return fit(trainset,mapped,np.arange(len(indices)),spec,fold=fold)[:3]

def run_one(d,pre,spec,kind,parts,excluded,sig):
    start=time.monotonic()
    assert len(excluded)in (1,2)
    key='_'.join(map(str,excluded))
    role='outer' if len(excluded)==1 else 'inner'
    path=OUT/role/str(spec.seed)/kind/(key+'.json')
    fold=excluded[0] if len(excluded)==1 else 100+10*excluded[0]+excluded[1]
    select={f:te for f,tr,te in parts if f in excluded}
    tr=np.setdiff1d(np.arange(len(d.y)),np.concatenate(list(select.values())))
    used=set(d.ids[tr])
    for te in select.values():assert used.isdisjoint(d.ids[te])
    meta=dict(**sig,files=d.fingerprints,train=sorted(map(int,used)),missing=list(excluded),variant=kind)
    if path.exists():
        v=load(path)
        if v['meta']!=meta:raise ValueError('已记录试验或输入改变')
        if role=='outer' and v.get('checkpoint')!=raw_id(path.with_suffix('.pt')):raise ValueError('模型改变')
        return v
    m,scale,hist=train_only(d,pre,tr,spec,fold,kind)
    check=None
    if role=='outer':
        f=path.with_suffix('.pt');f.parent.mkdir(parents=True,exist_ok=True)
        payload=dict(kind=kind,settings=asdict(spec.settings),seed=spec.seed,threshold=.5,weights=m.state_dict(),
                     scale=scale,train=sorted(map(int,used)),status='development',role='outer')
        tmp=f.with_suffix('.part')
        torch.save(payload,tmp);tmp.replace(f)
        art=torch.load(f,map_location='cpu',weights_only=True)
        m=Fatigue(spec.settings).eval()
        m.load_state_dict(art['weights'])
        assert torch.equal(scale,art['scale'])
        check=raw_id(f)
    testing={}
    for i,te in select.items():
        x,r,_=transform(slice_data(pre,te),scale,spec.settings,spec.mode)
        assert (r>0).any(1).all()
        testing[str(i)]=record(d,te,predict(m,x,r),.5,i)
    out=dict(meta=meta,pred=testing,loss=hist,checkpoint=check,elapsed=time.monotonic()-start)
    save(path,out)
    print(role,key,kind,spec.seed,round(out['elapsed'],2),'s',flush=True)
    return out

def rank(rows,thresholds):
    ids=np.asarray([r['person']for r in rows])
    labels=np.asarray([r['truth']for r in rows])
    scores=np.asarray([r['p']for r in rows])
    s=scores[:,None]>=np.asarray(thresholds)[None,:]
    vals=[]
    for i in np.unique(ids):
        neg=(ids==i)&(labels==0)
        pos=(ids==i)&(labels==1)
        assert pos.sum() and neg.sum()
        vals.append((s[pos].mean(0)+(~s[neg]).mean(0))*.5)
    return np.mean(vals,0),overview(rows)['fold_auc']

def inner_selection(inner,parts):
    choices={}
    for f,tr,te in parts:
        rows0=set()
        eval_users=set()
        table=[]
        for n,name in enumerate(NAMES):
            scores=[]
            aucs=[]
            for sd in SEEDS:
                rows=[]
                for j,_,_ in parts:
                    if f==j:continue
                    key=tuple(sorted([f,j]))
                    node=inner[sd,name,key]
                    assert f in node['meta']['missing'] and j in node['meta']['missing']
                    seq=node['pred'][str(j)]
                    assert {r['person']for r in seq}.isdisjoint(node['meta']['train'])
                    rows+=seq
                assert len(rows)==len(tr)==len({r['key']for r in rows})
                assert not any(r['fold']==f for r in rows)
                if not rows0:
                    rows0={r['key']for r in rows}
                    eval_users={int(r['person'])for r in rows}
                assert {r['key']for r in rows}==rows0
                ba,auc=rank(rows,CUTS)
                scores.append(ba);aucs.append(auc)
            for cut,score in zip(CUTS,np.mean(scores,0)):
                table.append(dict(kind=name,cut=float(cut),ba=float(score),auc=float(np.mean(aucs))))
        # Within one candidate use the closest threshold on ties. Across
        # settings use AUC and declared order to break equal BA values.
        def choose(r):
            return (-round(r['ba'],12),-round(r['auc'],12),NAMES.index(r['kind']),round(abs(r['cut']-.5),5),r['cut'])
        best={p:min((r for r in table if (p!='threshold' or r['kind']=='control')and(p!='method' or r['cut']==.5)),key=choose)for p in CHOICES}
        choices[str(f)]=dict(people=sorted(eval_users),options=table,chosen=best)
    return choices

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--threads',type=int,default=1);parser.add_argument('--smoke',action='store_true')
    opt=parser.parse_args()
    torch.set_num_threads(opt.threads)
    spec,_=settings()
    assert spec.epochs==10 and spec.mode=='fusion' and spec.settings.width==128
    d=read(manifest('original53'));parts=plan(d)
    assert len(d.names)==530 and len(np.unique(d.ids))==18 and len(parts)==5
    samples=[0,19,478]
    eps=calibrate(d.x[...,0],d.q[...,0],spec.settings,'control')
    expected=model.normalized_ear(d.x[...,0],d.q[...,0],spec.settings)
    np.testing.assert_allclose(eps,expected,rtol=1e-6,equal_nan=True)
    allbins={name:reduce(d.x,d.q,spec.settings,name)for name in NAMES}
    # The calibrated EAR uses only the data in its own complete input window.
    for name in NAMES:
        a=reduce(d.x[samples],d.q[samples],spec.settings,name)
        for x,y in zip(a,allbins[name]):np.testing.assert_allclose(x,y[samples],equal_nan=True)
        for x,y in zip(allbins[name],allbins['control']):
            np.testing.assert_allclose(x[...,1:],y[...,1:],equal_nan=True)
    if opt.smoke:
        f,train_i,test_i=parts[0]
        ref=load(ROOT/'experiments/anchor/base/2026/fixed.json')['rows']['10']
        for name in ('control','block','open'):
            a=allbins[name]
            net,scale,losses=train_only(d,a,train_i,replace(spec,seed=2026,epochs=10 if name=='control' else 1),f,name)
            u,r,_=transform(slice_data(a,test_i),scale,spec.settings,spec.mode)
            p=predict(net,u,r)
            assert np.isfinite(p).all()
            if name=='control':
                assert np.allclose(p,[r['p']for r in ref if r['fold']==f],atol=1.e-7,rtol=0.)
            print(name,len(p),losses[-1],flush=True)
        return
    inner={};outer={}
    for sd in SEEDS:
        config=replace(spec,seed=sd)
        sig=fingerprint(config)
        for name in NAMES:
            for ex in combinations(range(1,6),2):
                inner[sd,name,ex]=run_one(d,allbins[name],config,name,parts,ex,sig)
    decisions=inner_selection(inner,parts)
    for f,tr,te in parts:assert decisions[str(f)]['people']==sorted(set(d.ids[tr]))
    if (OUT/'selection.json').exists():assert load(OUT/'selection.json')==decisions
    save(OUT/'selection.json',decisions)
    hold=raw_id(OUT/'selection.json')
    print('LOCK',hold,flush=True)
    for sd in SEEDS:
        config=replace(spec,seed=sd)
        sig=fingerprint(config)
        for name in NAMES:
            for f,_,_ in parts:
                outer[sd,name,f]=run_one(d,allbins[name],config,name,parts,(f,),sig)
    assert hold==raw_id(OUT/'selection.json')
    pred={};metrics={};error=[]
    for tag in NAMES+CHOICES:
        pred[tag]={};metrics[tag]={}
        for sd in SEEDS:
            seq=[]
            for f,tr,te in parts:
                candidate=decisions[str(f)]['chosen'][tag]if tag in CHOICES else dict(kind=tag,cut=.5)
                node=outer[sd,candidate['kind'],f]
                assert not set(node['meta']['train'])&set(d.ids[te])
                for row in node['pred'][str(f)]:
                    seq.append(dict(row,threshold=candidate['cut'],decision=int(row['p']>=candidate['cut']),condition=candidate['kind']))
            assert len(seq)==len(set(r['key']for r in seq))==len(d.y)
            if tag=='control':
                ref=load(ROOT/'experiments/anchor/base'/str(sd)/'fixed.json')['rows']['10']
                assert [a['key']for a in ref]==[b['key']for b in seq]
                error.append(max(abs(a['p']-b['p'])for a,b in zip(ref,seq)))
                assert max(error)<=1e-7
            pred[tag][str(sd)]=seq;metrics[tag][str(sd)]=overview(seq)
        print(tag,{key:round(np.mean([d[key]for d in metrics[tag].values()]),5)for key in ('balanced','accuracy','recall','specificity','F1','fold_auc','person_ba')},flush=True)
    save(OUT/'assessment.json',dict(lock=hold,control_errors=error,metrics=metrics,pred=pred,default=asdict(spec),sig=fingerprint(spec)))
if __name__=='__main__':main()
