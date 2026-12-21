"""Fixed and cross-validated forehead-pose runs, direct replay and checkpoint checks.
Training only consumes the supplied manifest. No new labels or ratings.
"""
from dataclasses import asdict
from pathlib import Path
import argparse,time,sys,os
import numpy as np
import torch
import brow,brow_cache,qk_release
from brow import WEIGHT,STORE,PUBLIC,TENS,TAG,version
from dataset import read,manifest,subset,splits
from features import ROOT,BASE,raw_id
from study import lock_check,LOCK,settings,model_ref,cohort
from model import Fatigue,reduce_window,transform,signature,Predictor
from train import save,load,record,overview,fit,predict
from attention_factors import inspect

CONTROL=STORE/'control.pt'
METADATA=PUBLIC/'selected.json'
COMBINED='paper'
PIPELINES=('pose',COMBINED)
TAGS={'pose':'B_paper_pose_control',COMBINED:TAG}
PATHS={'pose':CONTROL,COMBINED:WEIGHT}
def param(name):return settings()[0]if name=='pose'else qk_release.recipe()

def stamp():
    return dict(version=version(),plan=raw_id(brow.PLAN),control=raw_id(LOCK),cache=raw_id(Path(brow_cache.__file__)),
           train=raw_id(Path(__file__)),qk=raw_id(qk_release.META),settings={k:asdict(param(k)) for k in PIPELINES})
def inputs(names):
    files=[TENS/(k+'.npz')for k in names]
    expected=[brow_cache.cert(k)for k in names]
    data=read(files)
    assert [t[-1]for t in data.inventory]==expected and len(set(expected))==len(names)
    return data

def verified(verbose=False):
    meta=load(METADATA)
    assert meta['protocol']==stamp()and meta['sha256']==raw_id(WEIGHT)
    for k in PIPELINES:
        m=meta['models'][k];ck=PATHS[k]
        assert m['sha256']==raw_id(ck)and m['max_difference']<1.e-6
        state,net=model_ref(ck)
        assert state['tag']==TAGS[k]and state['pose_sha']==version()
        assert not state['validation_ok'] and state['threshold']==.5 and state['settings']==asdict(param(k).settings)
        assert state['train']==meta['train'] and state['sha_video']==meta['videos']
        assert len(set(state['train']))==18 and len(set(state['sha_video']))==54
        assert all(torch.isfinite(v).all()for v in net.state_dict().values())
        if verbose:print(k,'verified',m['sha256'],'max reload',m['max_difference'])
    return meta
def train_once(d,prepared,k,tr,fold,dst,tmp=None,te=None):
    rec=param(k)
    assert rec.seed==2026 and rec.epochs==10 and rec.mode=='fusion'
    assert rec.settings.width==128 and rec.settings.readout=='step'
    if k==COMBINED:
        net,scale,history,x,r=qk_release.fit(d,prepared,tr,rec,fold)
    else:
        net,scale,history,_=fit(d,prepared,tr,rec,fold=fold)
        x,r,_=transform(prepared,scale,rec.settings)
    labels=sorted(map(int,set(d.ids[tr])))
    held=[]if te is None else sorted(map(int,set(d.ids[te])))
    assert not set(labels)&set(held)
    sources=sorted(a[-1]for a in d.inventory if a[1]in labels)
    assert len(sources)==len(set(sources))
    if te is None:
        assert len(labels)==18 and len(sources)==54 and fold==0
        role='brow_research'if k==COMBINED else'brow_control'
        target=tr
    else:
        assert set(labels+held)==set(d.ids)and fold>=1
        role='brow_development'
        target=te
    tag=TAGS[k]if te is None else TAGS[k]+'_fold_'+str(fold)
    packet=dict(**signature(),weights=net.state_dict(),settings=asdict(rec.settings),mode=rec.mode,
        threshold=.5,scale=scale,seed=rec.seed,epoch=rec.epochs,train=labels,test=held,
        sha_video=sources,role=role,policy='fixed',tag=tag,pose_sha=version(),validation_ok=False,
        note='B · 论文校正版 · 额头点与点积 · 仅研究'if k==COMBINED else 'B · 仅额头点 · 对照权重')
    if tmp is None:tmp=dst.with_suffix('.tmp')
    dst.parent.mkdir(parents=True,exist_ok=True)
    before=predict(net,x[target],r[target])
    torch.save(packet,tmp)
    check=Predictor(tmp)
    assert torch.equal(check.scale,scale)and check.tag==tag
    assert all(torch.equal(check.net.state_dict()[key],v)for key,v in net.state_dict().items())
    after=predict(check.net,x[target],r[target])
    diff=float(np.max(np.abs(before-after)))
    assert diff<1.e-6 and np.array_equal(before>=.5,after>=.5)
    for pos in sorted(set(np.linspace(0,len(target)-1,6,dtype=int))):
        j=target[pos]
        replay=check.score(d.x[j],d.q[j])
        assert abs(after[pos]-replay)<1.e-5 and (replay>=.5)==(after[pos]>=.5)
    if dst.exists():raise FileExistsError(dst)
    tmp.rename(dst)
    info=dict(sha256=raw_id(dst),path=dst.name,train=labels,test=held,fold=fold,history=history,max_difference=diff)
    rows=record(d,target,after,.5,fold)
    return info,rows

def release():
    if METADATA.exists():return verified(True)
    qk_release.verify()
    original=stamp()
    names=[p.stem for p in manifest('train18')]
    d=inputs(names)
    indexes=np.arange(len(d.y))
    out={}
    for k in PIPELINES:
        note=STORE/(k+'_release.json')
        if note.exists():
            current=load(note)
            assert current['protocol']==original and current['inputs']==d.fingerprints
            m=current['record']
            assert raw_id(PATHS[k])==m['sha256']
        else:
            prepared=reduce_window(d.x,d.q,param(k).settings)
            m,rows=train_once(d,prepared,k,indexes,0,PATHS[k])
            save(note,dict(protocol=original,inputs=d.fingerprints,record=m))
        print('SAVED',k,m['sha256'],'max error',m['max_difference'],flush=True)
        out[k]=m
    assert original==stamp()
    videos=sorted(t[-1]for t in d.inventory)
    arms=load(qk_release.META)
    state,_=model_ref(qk_release.CK)
    assert sorted(state['sha_video'])==videos
    assert sorted(set(d.ids))==arms['train']
    save(METADATA,dict(protocol=original,models=out,sha256=out[COMBINED]['sha256'],count=len(d.y),tag=TAG,
         train=arms['train'],videos=videos,inputs=d.fingerprints,seen=arms['seen_for_analysis']))
    print('PASS issued',len(d.y),'windows',flush=True)
    return verified()

def enroll(src,cv):
    original=cohort(src,cv)
    keys=[a[0]for a in original.inventory]
    d=inputs(keys)
    assert [a[-1]for a in d.inventory]==[a[-1]for a in original.inventory]
    assert [a[:6]for a in d.audit]==[a[:6]for a in original.audit]
    assert set(d.ids)==set(original.ids)and len(set(d.ids))>=2
    return d

@torch.inference_mode()
def score(d,k,meta):
    state,net=model_ref(PATHS[k])
    assert state['pose_sha']==version()and state['tag']==TAGS[k]
    assert not set(state['train'])&set(d.ids)
    assert not set(state['sha_video'])&{v[-1]for v in d.inventory}
    assert raw_id(PATHS[k])==meta['models'][k]['sha256']
    cfg=param(k).settings
    pre=reduce_window(d.x,d.q,cfg)
    x,r,_=transform(pre,state['scale'],cfg)
    pred=predict(net,x,r)
    rows=record(d,np.arange(len(d.y)),pred,.5,0)
    detail=[]
    for a,b in zip(x.split(32),r.split(32)):detail.extend(inspect(a,b,net))
    for row,z in zip(rows,detail,strict=True):
        assert abs(row['p']-z['p'])<1.e-6
        row['no_qk']=z['scores']['no_qk']
        row['no_prior']=z['scores']['no_prior']
    return rows

def evaluate(src,cv):
    assert src.resolve().parent==(ROOT/'studies').resolve()
    meta=verified()
    d=enroll(src,cv)
    out=src/'paper_pose'
    marker=dict(protocol=meta['protocol'],release=raw_id(METADATA),src=raw_id(src/'sources.json'),
          inputs=d.fingerprints,cv=cv)
    for k in PIPELINES:
        start=time.monotonic()
        home=out/('cv'if cv else 'holdout')/k
        report=home/'evaluation.json'
        if report.is_file():
            p=load(report)
            assert p['origin']==marker and all(raw_id(home/g['path'])==g['sha256']for g in p['folds'])
            print('verified',report,flush=True)
            continue
        groups=[]
        if not cv:
            rows=score(d,k,meta)
        else:
            rows=[]
            prepared=reduce_window(d.x,d.q,param(k).settings)
            for f,a,b,c in splits(d,'official_subset'):
                tr=np.flatnonzero(np.isin(d.ids,np.r_[a,b]))
                te=np.flatnonzero(np.isin(d.ids,c))
                assert len(tr)+len(te)==len(d.ids) and not set(d.ids[tr])&set(d.ids[te])
                point=home/f'fold{f:02d}.pt'
                cache=point.with_suffix('.json')
                if cache.is_file():
                    stored=load(cache);g=stored['group'];v=stored['rows']
                    assert stored['origin']==marker and raw_id(point)==g['sha256']
                    assert set(g['train'])==set(d.ids[tr])and set(g['test'])==set(d.ids[te])
                else:
                    g,v=train_once(d,prepared,k,tr,f,point,te=te)
                    save(cache,dict(origin=marker,group=g,rows=v))
                groups.append(g);rows+=v
                print('FOLD',k,f,len(v),round(time.monotonic()-start,1),flush=True)
        metrics=overview(rows)
        assert len(rows)==len(d.y)==len({r['key']for r in rows}) and set(d.names)=={r['key']for r in rows}
        assert verified()==meta and raw_id(METADATA)==marker['release']
        save(report,dict(rows=rows,folds=groups,metrics=metrics,origin=marker,inventory=d.inventory,audit=d.audit))
        print('PASS',k,'cv'if cv else 'review',len(rows),'BA',metrics['balanced'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['fit','verify','review','cv','both'])
    p.add_argument('--study',type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    lock_check()
    if a.mode=='fit':release()
    elif a.mode=='verify':verified(True)
    else:
        if not a.study:p.error('Specify the study directory.')
        if a.mode in ('review','both'):evaluate(a.study,False)
        if a.mode in ('cv','both'):evaluate(a.study,True)
