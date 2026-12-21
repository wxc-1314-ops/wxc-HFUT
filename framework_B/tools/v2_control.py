"""Matched V2 control, isolated paths and original network/feature pipeline.

The median best epoch in V2's 15 completed development folds is used to refit
all 18 training subjects. Epoch 12 is retained as a sensitivity check. Neither
the held-out subjects nor B's results set the V2 checkpoint or threshold.
"""
import os,sys,random,shutil,json,argparse,time
from pathlib import Path
B=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(B/'reference_v2'))
os.environ['HFUT_RUN_DIR']=str(B/'v2_control')
import torch
import numpy as np
from torch.nn import functional as F
from train import predict,fit_scale,transform,model_version,feature_version,Fatigue,Predictor
from features import VERSION,WINDOW,FS,NAMES,ROOT,FEATURE
from dataset import read,balance,raw_id,identifier
from evaluation import save_json

INDEX=B/'index'
OLD=B.parent/'framework_v2/models'
CONTROL=ROOT/'matched'
assert ROOT==B/'v2_control'
SEEDS=[2026,4101,7301]
def lines(path):return path.read_text('utf8').splitlines()
def load(path):return json.loads(path.read_text('utf8'))
def inputs(keys):
    if len(set(keys))!=len(keys):raise ValueError('duplicate clip')
    return read([FEATURE/(k+'.npz') for k in sorted(keys)])

def train_control(data,ix,folder,epochs,seed=2026):
    start=time.monotonic()
    folder.mkdir(exist_ok=True,parents=True)
    people=np.unique(data.ids[ix]).tolist()
    hashes={key:val for key,val in data.fingerprints.items() if identifier(Path(key))[0] in people}
    params=dict(seed=seed,train=people,epochs=epochs,mode='fusion',temperature=.25,
                batch=16,lr=.001,n=len(ix),files=hashes,signature=[model_version(),feature_version()])
    summary=folder/'train.json'
    if summary.is_file():
        saved=load(summary)
        if params!=saved['params'] or not all(raw_id(folder/k)==v for k,v in saved['checkpoints'].items()):
            raise RuntimeError('old run mismatch')
        return
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng=torch.Generator().manual_seed(seed)
    net=Fatigue('fusion',.25)
    scale=fit_scale(data.x[ix],'fusion')
    net.configure(scale)
    x=transform(data.x[ix],scale)
    y=torch.tensor(data.y[ix],dtype=torch.float32)
    w=torch.from_numpy(balance(data,ix))
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    history=[]
    checkpoints={}
    for epoch in range(1,max(epochs)+1):
        total=0.
        net.train()
        for j in torch.randperm(len(x),generator=rng).split(16):
            opt.zero_grad(set_to_none=True)
            loss=F.binary_cross_entropy_with_logits(net(x[j]),y[j],weight=w[j])
            if not torch.isfinite(loss):raise RuntimeError('V2 loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
            opt.step()
            total+=loss.item()*len(j)
        history.append(total/len(x))
        print('seed',seed,'epoch',epoch,'loss',round(history[-1],6),'elapsed',round(time.monotonic()-start,2),flush=True)
        if epoch in epochs:
            path=folder/f'v2_e{epoch:02d}.pt'
            bundle=dict(train=people,version=VERSION,window=WINDOW,fs=FS,names=NAMES,
                        features=feature_version(),architecture=model_version(),mode='fusion',
                        pooling=net.pooling,temperature=.25,weights=net.state_dict(),scale=scale,
                        seed=seed,epoch=epoch,threshold=.5,validation_ok=False,
                        tag='v2_fixed_'+str(seed)+'_'+str(epoch),note='V2 复训对照，仅离线')
            tmp=path.with_suffix('.tmp')
            torch.save(bundle,tmp)
            tmp.replace(path)
            a=predict(net,x[:16])
            fresh=Predictor(path)
            z=predict(fresh.net,x[:16])
            if not np.allclose(a,z,atol=1.e-6,rtol=1.e-6):raise RuntimeError('V2 reload mismatch')
            checkpoints[path.name]=raw_id(path)
    save_json(summary,dict(params=params,checkpoints=checkpoints,loss=history,seconds=time.monotonic()-start))

def reference():
    CONTROL.mkdir(exist_ok=True,parents=True)
    train18=lines(INDEX/'train18.txt')
    original=set(lines(INDEX/'original53.txt'))
    assert len(original)==53 and len(train18)==len(set(train18))==54 and original<set(train18)
    added=set(lines(INDEX/'additional60.txt'))
    assert (set(train18)-original)==(set(train18)&added)
    assert next(iter(set(train18)-original)).endswith('_5')
    d=inputs(train18)
    assert len(np.unique(d.ids))==18
    keys=CONTROL/'keys.json'
    aligned=dict(keys=d.names.tolist(),clips=sorted(d.fingerprints),source=d.fingerprints)
    if keys.exists() and load(keys)!=aligned:raise ValueError('训练窗已变化')
    if not keys.exists():save_json(keys,aligned)
    path=CONTROL/'history.json'
    if not path.exists():
        historic={}
        for i,seed in enumerate(SEEDS):
            folder=OLD/('subject' if not i else 'subject_'+str(seed))
            for fold in range(1,6):
                src=folder/f'fold{fold:02d}'/'fusion.json'
                entry=load(src)
                pt=src.with_suffix('.pt')
                if entry['checkpoint_hash']!=raw_id(pt):raise ValueError('fold mismatch')
                historical=CONTROL/'old'/str(seed)/f'fold{fold:02d}'
                historical.mkdir(exist_ok=True,parents=True)
                shutil.copy2(src,historical/'fusion.json')
                shutil.copy2(pt,historical/'fusion.pt')
                historic[f'{seed}/{fold}']=dict(epoch=entry['epoch'],cut=entry['threshold'],
                  sha256=raw_id(pt),json_hash=raw_id(src),training=entry['train'],test=entry['test'])
        selected=load(OLD/'active/selected.json')
        if raw_id(OLD/'active/fusion.pt')!=selected['hash']:raise RuntimeError('original model changed')
        shutil.copy2(OLD/'active/fusion.pt',CONTROL/'historical.pt')
        epochs=[v['epoch'] for v in historic.values()]
        save_json(path,dict(folds=historic,selected=selected,median=int(np.median(epochs)),epochs=epochs))
    median=load(path)['median']
    if median!=3:raise RuntimeError('unexpected protocol')
    print(len(d.y),'usable, train',np.unique(d.ids),'historical median epoch',median,flush=True)
    for seed in SEEDS:
        train_control(d,np.arange(len(d.y)),CONTROL/str(seed),[3,12],seed)

def score(d,ix,path,fold):
    state=torch.load(path,weights_only=True,map_location='cpu')
    if set(state['train'])&set(d.ids[ix]):raise RuntimeError('test overlap')
    model=Predictor(path)
    val=predict(model.net,transform(d.x[ix],model.scale))
    return [dict(key=str(d.names[i]),person=int(d.ids[i]),fold=int(fold),level=int(d.levels[i]),
                 truth=int(d.y[i]),p=float(p),threshold=model.threshold,decision=int(float(p)>=model.threshold))
            for i,p in zip(ix,val,strict=True)]

def evaluate(folder):
    # A separate pre-registered lock is mandatory before this script reads new subjects.
    lock=load(B/'run/frozen/lock.json')
    group=load(folder/'sources.json')
    if group['lock']!=raw_id(B/'run/frozen/lock.json'):raise ValueError('mismatched study')
    keys=group['unseen']
    if not set(keys)<=set(lines(INDEX/'unseen19.txt')):raise ValueError('out of scope')
    if any(raw_id(B/rel)!=h for rel,h in lock['v2'].items()):raise ValueError('frozen V2 changed')
    d=inputs(keys)
    results={}
    for rel in lock['v2']:
        path=B/rel
        if path.suffix!='.pt':continue
        k=str(path.relative_to(CONTROL)).replace(os.sep,'/')
        results[k]=score(d,np.arange(len(d.y)),path,0)
    save_json(folder/'v2.json',dict(results=results,sources=d.fingerprints,audit=d.audit,inventory=d.inventory))
    print('V2 control evaluation',len(d.y),len(results),flush=True)

def official(folder):
    if not (folder/'independent.json').is_file():raise ValueError('请先保存独立验证结果')
    keys=lines(INDEX/'train18.txt')+load(folder/'sources.json')['unseen']
    d=inputs(keys)
    rows=[]
    for f in range(5):
        mask=(d.ids-1)//12==f
        te,tr=np.flatnonzero(mask),np.flatnonzero(~mask)
        assert len(te) and len(tr)
        sub=folder/'cv'/'v2'/f'fold{f+1:02d}'
        train_control(d,tr,sub,[3],2027+f)
        rows.extend(score(d,te,sub/'v2_e03.pt',f+1))
    save_json(folder/'cv'/'v2.json',dict(rows=rows,audit=d.audit,inventory=d.inventory))
    print('V2 group CV',len(rows))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['refit','evaluate','cv'])
    ap.add_argument('--study',type=Path)
    ap.add_argument('--threads',type=int,default=2)
    args=ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    if args.action=='refit':reference()
    elif args.action=='evaluate':evaluate(args.study)
    elif args.action=='cv':official(args.study)
