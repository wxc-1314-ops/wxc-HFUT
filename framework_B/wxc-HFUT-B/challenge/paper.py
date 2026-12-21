"""Transparent offline reference for thesis §3.3, §4.3. Not a real-time model.

900 source frames (not seconds), causal 60-frame dynamic EAR threshold,
one-way LSTM128 + 4 heads, dropout before FC128/32, 1 binary logit.
The thesis leaves k and the sequence-to-label readout unspecified. We expose k.
Pulse values come from the same causal POS grid as the B run. They are never
backfilled from a future observation. Pose uses the shared six-point PnP convention.
"""
from pathlib import Path
if __name__=='__main__':
    # Keep the original experimental code byte-for-byte frozen across later B updates.
    import subprocess,sys
    reference=Path(__file__).resolve().parents[2]/'thesis_ref'/'challenge'/'paper.py'
    raise SystemExit(subprocess.call([sys.executable,'-B','-u',str(reference),*sys.argv[1:]]))
from dataclasses import asdict
import copy,os,argparse,time
import torch
import numpy as np
from sklearn.metrics import roc_curve
from features import RAW,ROOT,FS,WINDOW,MAX_AGE,MAX_GAP,NAMES,read_raw,raw_id,feature_version
from dataset import Samples,identifier,manifest
from model import Fatigue,Settings,signature,reduce_window,transform
from train import Recipe,fit,predict,record,save,load,overview,brief,slice_data


def trailing_sum(x,n=60):
    x=np.asarray(x,dtype=np.float64)
    z=np.r_[0.,x.cumsum()]
    i=np.arange(1,len(z))
    return z[i]-z[(i-n).clip(min=0)]


def dynamic(ear,n=60):
    """Eq. 3-4/3-5. No imputation of a missing eye as closed or open."""
    ok=np.isfinite(ear)
    a=np.where(ok,ear,0.).astype(float)
    k=trailing_sum(ok,n)
    mu=trailing_sum(a,n)/np.maximum(1,k)
    sd=np.sqrt(np.maximum(0,trailing_sum(a*a,n)/np.maximum(1,k)-mu*mu))
    p=np.maximum(.15,mu-2*sd)
    p=np.where((sd<1.e-7)&(mu>.15),np.round(mu,12),p)
    p[(np.arange(len(ear))<n-1)|(k<.9*n)|~ok]=np.nan
    closed=(a<p-1.e-10)&np.isfinite(p)
    support=trailing_sum(np.isfinite(p),n)
    pct=100*trailing_sum(closed,n)/np.maximum(1,support)
    pct[(support<.9*n)|~np.isfinite(p)]=np.nan
    return p,pct


def frames(files):
    xrows,y,ids,lev,keys,checks,videos=[],[],[],[],[],[],[]
    hashes={}
    seen=set()
    sig=feature_version()
    for f in files:
        person,level=identifier(f)
        raw,angle,sha=read_raw(RAW/f.name)
        if sha in seen:raise ValueError('重复输入')
        seen.add(sha)
        t=raw[:,0]
        with np.load(f,allow_pickle=False) as z:
            if (str(z['raw_hash'])!=raw_id(RAW/f.name) or str(z['sha256'])!=sha
                or str(z['signature'])!=sig):raise ValueError('时序特征已过期')
            grid=z['k']/FS
            used=z['used']
            pulse=z['x'][:,5:]
        ind=np.searchsorted(grid,t+1.e-9,side='right')-1
        valid=(ind>=0)&(t-used[ind]<=MAX_AGE)&(used[ind]<=t+1.e-8)
        if not (grid[ind[valid]]<=t[valid]+1.e-8).all():raise AssertionError('读取未来')
        z=np.empty((len(raw),10),np.float32)
        z[:,[0,1,3,4]]=raw[:,1:5]
        z[:,2]=dynamic(raw[:,1])[1]
        z[:,5:]=np.where(valid[:,None],pulse[ind],np.nan)
        z[~np.isfinite(raw[:,1:3]).all(-1),:]=np.nan
        count=0
        for end in range(WINDOW,len(t)+1,WINDOW):
            start=end-WINDOW
            w=z[start:end]
            coverage=float(np.isfinite(w[:,:2]).all(-1).mean())
            gap=float(np.diff(t[start:end]).max())
            accept=coverage>=.9 and gap<=MAX_GAP
            key=f.stem+f'@frame{end:06d}'
            checks.append([key,person,level,float(t[start]),float(t[end-1]),coverage,gap,accept])
            if not accept:continue
            xrows.append(w)
            y.append(int(level==10))
            ids.append(person)
            lev.append(level)
            keys.append(key)
            count+=1
        hashes[f.name]=raw_id(f)
        videos.append([f.stem,person,level,len(t),float(t[-1]),angle,count,sha])
    x=np.stack(xrows)
    q=np.isfinite(x).astype('float32')
    return Samples(x,q,np.array(y),np.array(ids),np.array(lev),np.array(keys),checks,videos,hashes)


def groups(data,seed=2026):
    people=np.unique(data.ids)
    order=np.random.default_rng(seed).permutation(people)
    for fold,te in enumerate(np.array_split(order,10),1):
        rest=np.setdiff1d(people,te)
        # 20% approximate by whole individuals. No same-session validation.
        ids=np.random.default_rng(seed*10+fold).permutation(rest)
        valid=max(1,round(.2*len(ids)))
        va,tr=ids[:valid],ids[valid:]
        assert not(set(tr)&set(va)or set(tr)&set(te)or set(te)&set(va))
        yield fold,*(np.flatnonzero(np.isin(data.ids,a)) for a in [tr,va,te])


def run_fold(d,rec,reduced,folder,fold,tr,va,te):
    tick=time.perf_counter()
    hist=[]
    best={}
    cfg=rec.settings
    folder.mkdir(parents=True,exist_ok=True)
    def watch(e,net,scale):
        x,r,_=transform(slice_data(reduced,va),scale,cfg,rec.mode)
        val=predict(net,x,r).astype(float).clip(1e-7,1-1e-7)
        y=d.y[va]
        ce=float(-np.mean(y*np.log(val)+(1-y)*np.log1p(-val)))
        acc=float(np.mean((val>=.5)==y))
        hist.append(dict(epoch=e,valid_loss=ce,valid_acc=acc))
        if not best or (ce,-acc)<(best['loss'],-best['acc']):
            best.update(epoch=e,weights=copy.deepcopy(net.state_dict()),loss=ce,acc=acc)
        if e%10==0 or e==1:print('fold',fold,'epoch',e,'loss',round(ce,5),'best',best['epoch'],
                         'elapsed',round(time.perf_counter()-tick,2),flush=True)
    net,scale,loss,_=fit(d,reduced,tr,rec,fold=fold,save_epoch=watch)
    parts={k:np.unique(d.ids[ix]).tolist() for k,ix in zip(['train','valid','test'],[tr,va,te])}
    result=dict(fold=fold,groups=parts,train_loss=loss,valid_history=hist,
                recipe=asdict(rec),best_epoch=best['epoch'],validation='minimum validation BCE',models={})
    for tag,weights,epoch in [('e80',net.state_dict(),rec.epochs),('best',best['weights'],best['epoch'])]:
        path=folder/(tag+'.pt')
        artifact=dict(**signature(),recipe=asdict(rec),scale=scale,weights=weights,
                      groups=parts,epoch=epoch,fold=fold,threshold=.5,tag='offline_thesis',
                      mode=rec.mode,settings=asdict(cfg))
        torch.save(artifact,path)
        # Deliberately evaluate a fresh instance solely from this fold's checkpoint.
        state=torch.load(path,weights_only=True,map_location='cpu')
        assert state['groups']==parts and state['fold']==fold
        new=Fatigue(Settings(**state['settings']),state['mode'])
        new.load_state_dict(state['weights'])
        assert all(torch.equal(v,new.state_dict()[k]) for k,v in weights.items())
        x,r,_=transform(slice_data(reduced,te),state['scale'],cfg,rec.mode)
        scores=predict(new,x,r)
        rows=record(d,te,scores,.5,fold)
        curve=roc_curve(d.y[te],scores)[:2] if len(np.unique(d.y[te]))==2 else None
        result['models'][tag]=dict(scores=overview(rows),predictions=rows,roc=curve,
                                    checkpoint=path.name,sha256=raw_id(path))
    result['seconds']=time.perf_counter()-tick
    save(folder/'evaluation.json',result)
    print('COMPLETE',fold,'best',best['epoch'],brief(result['models']['best']['scores']),flush=True)
    return result


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--k',type=int,default=15)
    ap.add_argument('--readout',choices=['step','last','pre'],default='step')
    ap.add_argument('--folds',nargs='+',type=int,default=list(range(1,11)))
    ap.add_argument('--threads',type=int,default=2)
    opts=ap.parse_args()
    torch.set_num_threads(opts.threads)
    folder=ROOT/'paper'/('raw900_k'+str(opts.k)+'_'+opts.readout)
    cfg=Settings(width=128,block=opts.k,eye_mix=0.,phys=1.,aux=1.,clip=0.,events=0.,
                readout=opts.readout,normalize='paper',paper_frames=True)
    rec=Recipe(cfg,lr=.001,wd=0.,batch=32,epochs=80,mode='direct')
    d=frames(manifest())
    reduced=reduce_window(d.x,d.q,cfg,rec.mode)
    records=dict(signature=signature(),src=d.fingerprints,recipe=asdict(rec),n=len(d.y),
                 names=NAMES,script=raw_id(Path(__file__)),trainer=raw_id(Path(__file__).with_name('train.py')))
    if (folder/'protocol.json').exists() and records!=load(folder/'protocol.json'):
        raise RuntimeError('原有实验参数或文件有变化，另设目录后再运行')
    save(folder/'protocol.json',records)
    save(folder/'sample_audit.json',dict(keys=d.audit,videos=d.inventory))
    print('n',len(d.y),'positive',d.y.sum(),'min/median/max seconds',
          np.percentile([row[4]-row[3]for row in d.audit if row[-1]],[0,50,100]),flush=True)
    results=[]
    for fold,tr,va,te in groups(d):
        sub=folder/f'fold{fold:02d}'
        if (sub/'evaluation.json').exists():
            res=load(sub/'evaluation.json')
            for info in res['models'].values():
                if raw_id(sub/info['checkpoint'])!=info['sha256']:raise ValueError('折权重变更')
        elif fold in opts.folds:
            res=run_fold(d,rec,reduced,sub,fold,tr,va,te)
        else:continue
        results.append(res)
    if len(results)==10:
        summary={}
        for tag in ['best','e80']:
            rows=[r for a in results for r in a['models'][tag]['predictions']]
            if len({r['key']for r in rows})!=len(d.y)or len(rows)!=len(d.y):raise ValueError('覆盖异常')
            metrics=overview(rows)
            print('TOTAL',tag,brief(metrics),flush=True)
            summary[tag]=dict(scores=metrics,rows=rows)
        save(folder/'summary.json',summary)
if __name__=='__main__':main()
