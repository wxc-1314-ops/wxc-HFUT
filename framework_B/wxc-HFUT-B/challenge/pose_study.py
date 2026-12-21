"""Controlled development comparison: PnP projection variants, same people and windows."""
from pathlib import Path
from dataclasses import replace,asdict
import time
import numpy as np
import pose_geometry as geo
from pose_geometry import OUT,sha
from pose_features import identity,paths,path_for,ORDER
from dataset import read,manifest,subset
from features import FS,WINDOW,quality
from model import signature,reduce_window,transform,Fatigue
from study import settings,SEEDS,lock_check
from train import save,load,overview,record,predict,fit
from refine import plan
import torch

TRAIN=OUT/'training'
def snap():
    return dict(source=sha(Path(__file__)),feature=identity(),model=signature())

def gather(k):
    prev,ten,angles=paths(k)
    pn=path_for(k)
    files=[sha(p)for p in (prev,ten,angles)]
    with np.load(pn,allow_pickle=False)as z:
        assert str(z['signature'])==identity()and list(z['files'])==files
        assert tuple(z['names'])==ORDER
        valid=z['valid'];dropped=z['rejected'].tolist();ndiff=int(z['differences'])
    with np.load(angles,allow_pickle=False)as f:
        p=f['results']
        assert p.shape[1:]==(5,5)
        assert str(f['sig'])==geo.signature() and str(f['old'])==files[0]
    return files,valid,dropped,ndiff,p

def audit():
    files={};clips={};allgood=[];sig=snap();rows=[]
    for k in sorted(geo.source_rows()):
        hashes,ok,drop,mismatched,p=gather(k)
        names=[k+f'@{(j+1)*60:05d}'for j in range(ok.shape[1])]
        for j,name in enumerate(names):
            if ok[:,j].all():allgood.append(name)
            rows.append(dict(key=name,coverage=ok[:,j].tolist()))
        records={}
        for j,name in enumerate(geo.LAYERS):
            finite=np.isfinite(p[:,j,3])
            front=p[:,j,3]==1
            rms=p[front,j,4];summary=np.percentile(rms,[50,95]).tolist()if len(rms)else [None,None]
            records[name]=dict(n=int(finite.sum()),front=int(front.sum()),
                               behind=int((finite&~front).sum()),rms_front=summary)
        clips[k]=dict(frames=len(p),mismatched=mismatched,depth=records,candidates=len(names),
                      valid=ok.sum(1),common=int(ok.all(0).sum()),pose_rejected=drop)
        files[k]=hashes+[sha(path_for(k))]
    assert len(allgood)==len(set(allgood))and len(geo.source_rows())==len(clips)==53
    assert len(set(int(s[:2])for s in allgood))==18
    save(OUT/'selection.json',dict(common=allgood,stat=clips,files=files,windows=rows,order=ORDER,sig=sig))
    print('windows',len(rows),'per condition',np.sum([r['coverage']for r in rows],axis=0),
          'shared',len(allgood),flush=True)

def prepare(d,info):
    wanted=set(info['common'])
    idx=np.flatnonzero(np.isin(d.names,list(wanted)))
    assert len(idx)==len(wanted)
    sub=subset(d,idx)
    for j,key in enumerate(sub.names):
        k,t=key.split('@')
        assert key in wanted and sub.levels[j]==int(k.split('_')[1])
    return sub

def make_sample(d,info,which):
    keys={}
    for j,t in enumerate(d.names):
        clip,s=t.split('@')
        keys.setdefault(clip,[]).append((j,int(s)*FS))
    tx=d.x.copy()
    tq=d.q.copy()
    for k,anchors in keys.items():
        old,ten,angles=paths(k)
        fp=path_for(k)
        assert info['files'][k]==[sha(p)for p in (old,ten,angles,fp)]
        with np.load(ten,allow_pickle=False)as g:
            times=g['k']
        with np.load(fp,allow_pickle=False)as more:
            x=more['x'][which];q=more['q'][which]
        for j,end in anchors:
            lo,hi=np.searchsorted(times,[end-WINDOW+1,end+1])
            assert hi-lo==WINDOW
            tx[j,:,:5]=x[lo:hi]
            tq[j,:,:5]=q[lo:hi]
            assert quality(tx[j])=='有效'
    assert np.array_equal(tx[:,:,:2],d.x[:,:,:2],equal_nan=True)
    assert np.array_equal(tx[:,:,5:],d.x[:,:,5:],equal_nan=True)
    assert np.array_equal(tq[:,:,5:],d.q[:,:,5:])
    return replace(d,x=tx,q=tq)
def assess(d,variant,rec,lock):
    folder=TRAIN/variant/str(rec.seed)
    folder.mkdir(parents=True,exist_ok=True)
    out=folder/'result.json'
    spec=dict(variant=variant,lock=lock,recipe=asdict(rec))
    if out.exists():
        p=load(out)
        assert p['spec']==spec and all(sha(folder/t['file'])==t['sha256'] for t in p['groups'])
        return p['scores']
    reduced=reduce_window(d.x,d.q,rec.settings)
    t0=time.monotonic()
    rows=[];groups=[]
    for f,tr,te in plan(d):
        assert not set(d.ids[tr])&set(d.ids[te])
        net,scale,history,_=fit(d,reduced,tr,rec,fold=f)
        target=folder/f'fold{f:02d}.pt'
        temp=target.with_suffix('.tmp')
        train=np.unique(d.ids[tr]).tolist();test=np.unique(d.ids[te]).tolist()
        torch.save(dict(weights=net.state_dict(),scale=scale,train=train,test=test,version=variant,
                       role='pose_development',seed=rec.seed,fold=f,lock=lock),temp)
        temp.replace(target)
        dd=torch.load(target,map_location='cpu',weights_only=True)
        witness=Fatigue(rec.settings,rec.mode).eval()
        witness.load_state_dict(dd['weights'])
        assert torch.equal(dd['scale'],scale)and dd['train']==train and dd['test']==test
        assert all(torch.equal(v,witness.state_dict()[k])for k,v in net.state_dict().items())
        x,r,_=transform(reduced,scale,rec.settings,rec.mode)
        assert (r[te]>0).any(-1).all()
        before=predict(net,x[te],r[te]);after=predict(witness,x[te],r[te])
        delta=float(abs(before-after).max())
        assert delta<1.e-6 and np.array_equal(before>=.5,after>=.5)
        rows.extend(record(d,te,after,.5,f))
        groups.append(dict(fold=f,train=train,test=test,sha256=sha(target),file=target.name,delta=delta,history=history))
    assert len({t['key']for t in rows})==len(d.y)==len(rows)
    scores=overview(rows)
    save(out,dict(spec=spec,scores=scores,rows=rows,groups=groups))
    print('DONE',rec.seed,variant,'BA',round(scores['balanced'],5),'s',round(time.monotonic()-t0,1),flush=True)
    return scores
def run():
    lock_check()
    audit()
    filename=OUT/'selection.json'
    lock=sha(filename)
    info=load(filename)
    rec,_=settings()
    ref=read(manifest('original53'))
    ds=prepare(ref,info)
    print('control all',len(ref.y),'common',len(ds.y),flush=True)
    mismatch=sum(t['mismatched'] for t in info['stat'].values())
    results={}
    for i,label in enumerate(ORDER):
        sample=make_sample(ds,info,i)
        if i==0 and mismatch==0:
            assert np.array_equal(sample.x,ds.x,equal_nan=True)and np.array_equal(sample.q,ds.q)
        results[label]=[assess(sample,label,replace(rec,seed=sd),lock)for sd in SEEDS]
        del sample
    assert sha(filename)==lock and info['sig']==snap()
    save(OUT/'summary.json',dict(scores=results,selection=lock))
    print('PASS',flush=True)

if __name__=='__main__':
    torch.set_num_threads(1)
    run()
