"""CPU training. Tuning is restricted to the original 53 videos.
Fixed-epoch fitting and predeclared subject partitions for all comparisons.
"""
import argparse,copy,hashlib,json,os,random,time
from pathlib import Path
from dataclasses import dataclass,asdict
from collections import defaultdict
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score
from features import ROOT,INDEX,NAMES,FS,WINDOW,raw_id
from dataset import read,manifest,balance,splits
from model import Settings,Fatigue,signature,reduce_window,fit_scale,transform,MODES

def clean(v):
    if isinstance(v,dict):return {str(k):clean(a) for k,a in v.items()}
    if isinstance(v,(list,tuple)):return [clean(a) for a in v]
    if isinstance(v,Path):return str(v)
    if isinstance(v,np.ndarray):return clean(v.tolist())
    if isinstance(v,np.generic):return clean(v.item())
    if isinstance(v,float) and not np.isfinite(v):return None
    return v

def save(path,stuff):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.tmp'+str(os.getpid()))
    tmp.write_text(json.dumps(clean(stuff),ensure_ascii=False,allow_nan=False,indent=1),encoding='utf8')
    tmp.replace(path)

def load(path):return json.loads(path.read_text('utf8'))

def stats(y,p,cut=.5):
    y=np.asarray(y,int)
    p=np.asarray(p,float)
    if not np.isfinite(p).all() or len(y)!=len(p) or not len(y):raise ValueError('空集或无效输出')
    z=p>=cut
    if not np.isin(y,[0,1]).all():raise ValueError('标签异常')
    tn,fp,fn,tp=np.bincount(2*y+z,minlength=4).tolist()
    sens=tp/(tp+fn) if tp+fn else None
    spec=tn/(tn+fp) if tn+fp else None
    both=sens is not None and spec is not None
    return dict(n=len(y),accuracy=(tp+tn)/len(y),balanced=(sens+spec)/2 if both else None,
        F1=2*tp/max(1,2*tp+fp+fn),precision=tp/max(1,tp+fp),recall=sens,specificity=spec,
        AUC=float(roc_auc_score(y,p)) if both else None,TN=tn,FP=fp,FN=fn,TP=tp,
        span=float(np.ptp(p)),positive_rate=float(z.mean()))

def measure(rows,cut=None):
    return stats([r['truth']for r in rows],[r['p']for r in rows],cut if cut is not None else
                 np.array([r['threshold']for r in rows]))

def macro(rows,key,cut=None):
    groups=defaultdict(list)
    for row in rows:groups[row[key]].append(row)
    m=[measure(rr,cut)for rr in groups.values()]
    return {k:float(np.mean([s[k]for s in m if s[k] is not None])) if any(
           s[k] is not None for s in m) else None for k in m[0]}

def overview(rows):
    overall=measure(rows)
    fold=macro(rows,'fold')
    person=macro(rows,'person')
    return dict(overall,fold_auc=fold['AUC'],person_auc=person['AUC'],person_ba=person['balanced'],
                people=len({r['person']for r in rows}))

def brief(s):
    return ' '.join(k+'='+str(round(s[k],4))for k in ('n','accuracy','balanced','F1','fold_auc','person_ba','FP','FN') if s.get(k)is not None)

def record(data,rows,scores,cut,fold):
    return [dict(key=str(data.names[ix]),fold=int(fold),person=int(data.ids[ix]),level=int(data.levels[ix]),
                 truth=int(data.y[ix]),p=float(score),threshold=float(cut),decision=int(float(score)>=float(cut)))
            for ix,score in zip(rows,scores,strict=True)]

@dataclass(frozen=True)
class Recipe:
    settings:Settings=Settings()
    lr:float=.002
    wd:float=.00015
    batch:int=32
    epochs:int=16
    mode:str='fusion'
    seed:int=2026
    noise:float=0.
    def __post_init__(self):
        if (self.mode not in MODES or self.lr<=0 or self.wd<0 or self.epochs<1
            or self.batch<2 or not 0<=self.noise<1):raise ValueError('无效的训练参数')
    @classmethod
    def from_dict(cls,d):
        return cls(**dict(d,settings=Settings(**d['settings'])))

def reset(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def slice_data(reduced,index):
    return tuple(a[index]for a in reduced)

@torch.inference_mode()
def predict(net,x,r):
    net.eval()
    out=torch.cat([net(xx,rr) for xx,rr in zip(x.split(32),r.split(32))])
    if not torch.isfinite(out).all():raise ValueError('预测非有限')
    return out.sigmoid().numpy()

def fit(data,reduced,train,rec,evaluate=None,epochs=None,fold=0,save_epoch=None):
    """A held-out index never enters scaling, weighting or the learning loop."""
    seed=rec.seed+fold
    reset(seed)
    torch.use_deterministic_algorithms(True)
    cfg=rec.settings
    scale=fit_scale(reduced[0][train],cfg)
    x,r,_=transform(reduced,scale,cfg,rec.mode)
    valid=(r>0).any(-1).numpy()
    tr=train[valid[train]]
    if len(np.unique(data.y[tr]))<2:raise ValueError('训练类别不足')
    a,b=x[tr],r[tr]
    y=torch.as_tensor(data.y[tr],dtype=torch.float32)
    w=torch.ones_like(y) if cfg.paper_frames else torch.from_numpy(balance(data,tr))
    if evaluate is not None:
        ev=evaluate[valid[evaluate]]
        if set(data.ids[tr])&set(data.ids[ev]):raise ValueError('人员重叠')
        cx,cr=x[ev],r[ev]
    net=Fatigue(cfg,rec.mode)
    opt=torch.optim.Adam(net.parameters(),lr=rec.lr,weight_decay=rec.wd)
    rng=torch.Generator().manual_seed(seed)
    history=[]
    predictions={}
    for e in range(1,rec.epochs+1):
        net.train()
        loss_sum=0.
        for ix in torch.randperm(len(a),generator=rng).split(rec.batch):
            xx=a[ix]
            if rec.noise:
                # Drop whole auxiliary channels at training time to reduce reliance on one session.
                m=torch.rand((len(ix),1,10),generator=rng)>=rec.noise
                m[:,:,[0,2]]=True
                xx=xx*m
            opt.zero_grad(set_to_none=True)
            pred=net(xx,b[ix])
            loss=F.binary_cross_entropy_with_logits(pred,y[ix],weight=w[ix])
            if not torch.isfinite(loss):raise RuntimeError('训练损失非有限')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
            opt.step()
            loss_sum+=loss.item()*len(ix)
        history.append(loss_sum/len(tr))
        if save_epoch is not None:save_epoch(e,net,scale)
        if evaluate is not None and (epochs is None or e in epochs):
            scores=predict(net,cx,cr)
            predictions[e]=record(data,ev,scores,.5,fold)
    return net.eval(),scale,history,predictions

def choose(rows):
    # Threshold is selected only from cross-fitted predictions for the development people.
    y=np.array([r['truth'] for r in rows])
    p=np.array([r['p'] for r in rows])
    cuts=np.linspace(.25,.75,101)
    tp=((p[:,None]>=cuts)&(y[:,None]>0)).sum(0)
    tn=((p[:,None]<cuts)&(y[:,None]==0)).sum(0)
    recall=tp/y.sum()
    spec=tn/(len(y)-y.sum())
    f=2*tp/np.maximum(1,tp+y.sum()+len(y)-y.sum()-tn)
    score=.5*(recall+spec)+.05*f-.12*np.abs(recall-spec)-.10*np.abs(cuts-.5)
    return float(cuts[np.argmax(score)])

def cross(data,rec,protocol='dev',epochs=None,reduced=None):
    reduced=reduce_window(data.x,data.q,rec.settings,rec.mode) if reduced is None else reduced
    preds=defaultdict(list)
    logs={}
    for fold,build,valid,ev in splits(data,protocol):
        # Fixed epochs, the four remaining subject groups may all train.
        tr=np.where(np.isin(data.ids,np.r_[build,valid]))[0]
        te=np.where(np.isin(data.ids,ev))[0]
        _,_,hist,out=fit(data,reduced,tr,rec,te,epochs,fold)
        for e,rr in out.items():preds[e].extend(rr)
        logs[fold]=dict(train=np.unique(data.ids[tr]),test=ev,loss=hist)
    return preds,logs

CANDIDATES={
    'step':Recipe(Settings(32,15,.65,.25,.45,1.,.75,1.),noise=.10),
    'central':Recipe(Settings(32,15,.6,.5,.5,1.,1.,1.,.90),noise=.1),
    'fast':Recipe(Settings(32,30,.85,.35,.40,1.,1.,2.,.80),noise=.15),
    'stable':Recipe(Settings(32,15,.8,.4,.40,1.,1.,0.,.95),wd=.001,noise=.20),
    'finer':Recipe(Settings(32,6,.2,.55,.5,2.,1.,2.,.8),noise=.10),
    'paper_eta':Recipe(Settings(128,15,.65,.5,.55,1.,1.,1.,.85),lr=.001,noise=.10),
}
def scan(name,rec,data,output,epochs):
    tick=time.monotonic()
    print('START',name,rec,flush=True)
    pr,logs=cross(data,rec,epochs=epochs)
    scores={}
    for e,rows in pr.items():
        cut=choose(rows)
        fixed=overview(rows)
        for r in rows:
            r.update(threshold=cut,decision=int(r['p']>=cut))
        tuned=overview(rows)
        scores[e]=dict(cut=cut,fixed=fixed,tuned=tuned)
        print(name,e,round(cut,3),brief(tuned),flush=True)
    save(output/(name+'.json'),dict(recipe=asdict(rec),sig=signature(),sources=data.fingerprints,
            seconds=time.monotonic()-tick,folds=logs,metrics=scores,predictions=pr))
    print('DONE',name,round(time.monotonic()-tick,1),'s',flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--name',nargs='+',choices=tuple(CANDIDATES),default=list(CANDIDATES))
    ap.add_argument('--threads',type=int,default=2)
    args=ap.parse_args()
    torch.set_num_threads(args.threads)
    data=read(manifest())
    print(len(data.names),'windows from',len(data.inventory),'clips',len(np.unique(data.ids)),'people')
    for name in args.name:
        scan(name,CANDIDATES[name],data,ROOT/'dev'/'step',[2,4,6,8,12,16])

