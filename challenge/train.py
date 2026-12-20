"""Reproducible pilot and subject-independent 10-fold experiments."""
import argparse,json,copy,hashlib,random,time
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,roc_curve,confusion_matrix
from sklearn.model_selection import KFold
import torch
from features import WINDOW,ROOT,NAMES,VERSION,FEATURE,usable
from model import Fatigue,transform,fit_scale
from report import workbook

MODES=['fusion','behavior','pulse','lstm']
def identifier(p):
    who,level=p.stem.split('_',1)
    if not who.isdigit() or level not in ('0','5','10','10_1','10_2'):raise ValueError(p)
    return int(who),int(level.split('_')[0])

def read(files):
    X=[]; y=[]; ids=[]; names=[]; audit=[]
    for path in files:
        who,level=identifier(path)
        with np.load(path) as f:
            assert str(f['version'])==VERSION
            x=f['x'].astype('float32')
            t=f['t']
        assert len(t)==len(x) and np.all(np.diff(t)>0)
        for start in range(0,len(x)-WINDOW+1,WINDOW):
            a=x[start:start+WINDOW]
            keep=usable(a)
            key=path.stem+f'_{start:06d}'
            audit.append([key,who,level,int(level==10),start,t[start],t[start+WINDOW-1],keep,
                          *np.isfinite(a[:,[0,5,6,9]]).mean(0)])
            if keep:
                X.append(a)
                y.append(int(level==10))
                ids.append(who)
                names.append(key)
    if not y:raise RuntimeError('没有可训练的有效窗口')
    assert len(names)==len(set(names))
    return np.stack(X),np.array(y),np.array(ids),np.array(names),audit

def groups(ids,full):
    people=np.unique(ids)
    if full:
        if len(people)!=60:raise ValueError('完整实验要求 60 位均有有效窗口')
        for fold,(build,test) in enumerate(KFold(10,shuffle=True,random_state=2026).split(people),1):
            order=np.random.default_rng(1300+fold).permutation(people[build])
            yield fold,order[6:],order[:6],people[test]
    else:
        train=np.setdiff1d(people,[4,17,45])
        yield 1,train,np.intersect1d(people,[4]),np.intersect1d(people,[17,45])

def stats(y,p):
    pred=p>=.5
    return dict(accuracy=float(accuracy_score(y,pred)),
                precision=float(precision_score(y,pred,zero_division=0)),
                recall=float(recall_score(y,pred,zero_division=0)),
                F1=float(f1_score(y,pred,zero_division=0)),
                AUC=float(roc_auc_score(y,p)) if len(set(y))==2 else None,
                **dict(zip(['TN','FP','FN','TP'],map(int,confusion_matrix(y,pred,labels=[0,1]).ravel()))))

@torch.inference_mode()
def predict(net,x):
    net.eval()
    return torch.cat([net(chunk).sigmoid() for chunk in x.split(32)]).numpy()

def experiment(X,y,ids,names,split,mode,epochs,folder,tag,full):
    fold,tr,va,te=split
    assert not (set(tr)&set(va) or set(tr)&set(te) or set(va)&set(te))
    train,val,test=[np.flatnonzero(np.isin(ids,k)) for k in (tr,va,te)]
    if not all(len(k) and len(set(y[k]))==2 for k in (train,val,test)):
        raise ValueError('训练、验证、测试均须覆盖两类，请检查有效视频数量')
    seed=2200+fold
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    scale=fit_scale(X[train])
    a,b=transform(X[train],scale),transform(X[val],scale)
    ya,yb=torch.tensor(y[train],dtype=torch.float32),torch.tensor(y[val],dtype=torch.float32)
    net=Fatigue(mode)
    # Preserve the binary objective while correcting imbalance on training labels only.
    loss=torch.nn.BCEWithLogitsLoss(pos_weight=(len(ya)-ya.sum())/ya.sum())
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    best=float('inf'); history=[]; start=time.perf_counter()
    rng=torch.Generator().manual_seed(seed)
    for epoch in range(1,epochs+1):
        net.train()
        total=0
        for ix in torch.randperm(len(a),generator=rng).split(32):
            opt.zero_grad(set_to_none=True)
            err=loss(net(a[ix]),ya[ix])
            err.backward()
            opt.step()
            total+=float(err.detach())*len(ix)
        pv=predict(net,b)
        v=float(torch.nn.functional.binary_cross_entropy(torch.from_numpy(pv),yb,
                                weight=torch.where(yb==1,.5/yb.mean(),.5/(1-yb.mean()))))
        history.append([fold,mode,epoch,total/len(a),v])
        if v<best:
            best=v; best_epoch=epoch; weights=copy.deepcopy(net.state_dict())
        print(f'fold={fold} {mode} epoch={epoch} val={v:.5f} elapsed={time.perf_counter()-start:.1f}s',flush=True)
        if epoch-best_epoch>=10:break
    net.load_state_dict(weights)
    note='完整十折中的单折' if full else '小样本试验，禁止用于驾驶或干预'
    ckpt=dict(names=NAMES,version=VERSION,mode=mode,window=WINDOW,scale=scale,weights=weights,
              note=note,train=tr.tolist(),validation=va.tolist(),test=te.tolist(),epoch=best_epoch,tag=tag)
    folder.mkdir(parents=True,exist_ok=True)
    file=folder/(mode+'.pt')
    torch.save(ckpt,file.with_suffix('.tmp'))
    file.with_suffix('.tmp').replace(file)
    p=predict(net,transform(X[test],scale))
    result=dict(fold=fold,mode=mode,train=tr.tolist(),validation=va.tolist(),test=te.tolist(),
                sizes=[len(train),len(val),len(test)],epoch=best_epoch,**stats(y[test],p))
    print(result,flush=True)
    result['output']=[[fold,mode,key,int(i),int(v),float(s),int(s>=.5)] for key,i,v,s in zip(names[test],ids[test],y[test],p)]
    result['history']=history
    result['roc']=[[fold,mode,float(f),float(t),float(z) if np.isfinite(z) else None]
                   for f,t,z in zip(*roc_curve(y[test],p))]
    result['tag']=tag
    return result

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--full',action='store_true')
    a.add_argument('--epochs',type=int)
    a.add_argument('--folder',type=Path)
    a.add_argument('--manifest',type=Path)
    a.add_argument('--fusion-only',action='store_true')
    opt=a.parse_args()
    epochs=opt.epochs or (80 if opt.full else 12)
    out=opt.folder or ROOT/'models'/('full' if opt.full else 'pilot')
    out.mkdir(parents=True,exist_ok=True)
    files=sorted(FEATURE.glob('*.npz')) if not opt.manifest else [FEATURE/p for p in opt.manifest.read_text().splitlines() if p]
    files=[f for f in files if not f.name.endswith('.tmp.npz')]
    manifest='\n'.join(p.name for p in files)
    if opt.full:
        assert set(identifier(p) for p in files)=={(s,y) for s in range(1,61) for y in (0,5,10)}
        assert {f'{s}_10_{k}.npz' for s in (32,49) for k in (1,2)}.issubset({p.name for p in files})
    (out/'manifest.txt').write_text(manifest)
    sig=hashlib.sha256((manifest+str(epochs)+str(opt.full)+VERSION).encode())
    for p in files+[Path(__file__),Path(__file__).with_name('model.py'),Path(__file__).with_name('features.py')]:
        sig.update(p.read_bytes())
    tag=sig.hexdigest()
    X,y,ids,names,audit=read(files)
    print('clips',len(files),'eligible',len(X),'candidate',len(audit),'people',np.unique(ids),flush=True)
    results=[]
    for split in groups(ids,opt.full):
        folder=out/f'fold{split[0]:02}' if opt.full else out
        for mode in MODES[:1] if opt.fusion_only else MODES:
            log=folder/(mode+'.json')
            r=json.loads(log.read_text()) if log.exists() else {}
            if r.get('tag')!=tag or not (folder/(mode+'.pt')).exists():
                r=experiment(X,y,ids,names,split,mode,epochs,folder,tag,opt.full)
                tmp=log.with_suffix('.tmp')
                tmp.write_text(json.dumps(r,indent=2))
                tmp.replace(log)
            results.append(r)
    metrics=['accuracy','precision','recall','F1','AUC']
    summary=[]
    for mode in MODES:
        subset=[r for r in results if r['mode']==mode]
        if not subset:continue
        vals=np.array([[r[k] for k in metrics] for r in subset])
        summary.append([mode,len(subset),*vals.mean(0),*vals.std(0)])
    keys=['fold','mode','train','validation','test','sizes','epoch',*metrics,'TN','FP','FN','TP']
    rows=[[str(r[k]) if isinstance(r[k],list) else r[k] for k in keys] for r in results]
    workbook(out/'evaluation.xlsx',[
        ('汇总',['设置','折数',*metrics,*['SD '+m for m in metrics]],summary),
        ('独立测试',['折','模式','训练人员','验证人员','测试人员','样本数 训验测',*keys[6:]],rows),
        ('逐窗预测',['折','模式','片段','人员','真值','输出','判别'],[i for r in results for i in r['output']]),
        ('入选记录',['片段','人员','原始标签','二分类','起始帧','开始秒','结束秒','入选','人脸','HR','AVNN','LF/HF'],audit),
        ('训练过程',['折','模式','轮','训练损失','验证损失'],[i for r in results for i in r['history']]),
        ('各折ROC',['折','模式','FPR','TPR','阈值'],[i for r in results for i in r['roc']])])
    totals=dict(clips=len(files),subjects=len(np.unique([identifier(f)[0] for f in files])),
                eligible_subjects=len(np.unique(ids)),accepted=len(X),candidates=len(audit),positive=int(y.sum()),
                summary=summary,metrics=metrics,tag=tag)
    (out/'results.json').write_text(json.dumps(totals,indent=2))
    print(totals,flush=True)
if __name__=='__main__':main()
