"""Exploratory matched-subject follow-up. Do not select a fold on test performance."""
import json,sys,copy,time,random
import numpy as np
import torch
from sklearn.metrics import roc_curve
from train import read,stats,MODES,predict
from features import ROOT,FEATURE,WINDOW,VERSION,NAMES
from report import workbook
from model import Fatigue,transform,fit_scale
OUT=ROOT/'models/paired'
PEOPLE=[4,17,27,31,45]
FILES=['04_0','04_10','17_0','17_5','17_10','27_0','27_10','31_0','31_5','31_10','45_0','45_5','45_10']

def balance(people,labels):
    # Each subject contributes the same total loss. Each state has half the weight.
    w=np.zeros(len(labels))
    for who in np.unique(people):
        for y in [0,1]:
            m=(people==who)&(labels==y)
            if not m.any():raise ValueError(f'{who} 缺少类别 {y}')
            w[m]=1/m.sum()
    return torch.tensor(w/w.mean(),dtype=torch.float32)

def calibrate(labels,p):
    # Pick the midpoint of the adjacent scores on either side of the best
    # validation Youden index. No scores or labels from the held-out person.
    x=np.unique(p.astype(float))
    cuts=np.r_[.5,(x[1:]+x[:-1])/2.]
    quality=[((p[labels==1]>=t).mean()+(p[labels==0]<t).mean())*.5 for t in cuts]
    return float(cuts[np.argmax(quality)]),float(max(quality))

def fold(x,y,ids,names,who,mode):
    test=ids==who
    va=PEOPLE[(PEOPLE.index(who)+1)%len(PEOPLE)]
    valid=ids==va
    tr=~(test|valid)
    assert len(set(ids[tr]))==3 and who!=va
    scale=fit_scale(x[tr])
    a,b=transform(x[tr],scale),transform(x[valid],scale)
    ya=torch.tensor(y[tr],dtype=torch.float32)
    weights=balance(ids[tr],y[tr])
    torch.manual_seed(2026)
    rng=torch.Generator().manual_seed(2026)
    net=Fatigue(mode)
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    best=1e9
    history=[]
    start=time.perf_counter()
    for epoch in range(1,81):
        net.train()
        for ix in torch.randperm(len(a),generator=rng).split(32):
            opt.zero_grad(set_to_none=True)
            err=torch.nn.functional.binary_cross_entropy_with_logits(net(a[ix]),ya[ix],weight=weights[ix])
            err.backward()
            opt.step()
        pv=predict(net,b)
        v=float(torch.nn.functional.binary_cross_entropy(torch.from_numpy(pv),torch.tensor(y[valid],dtype=torch.float32),
                                                        weight=balance(ids[valid],y[valid])))
        history.append(v)
        if v<best:
            best=v; best_epoch=epoch
            snapshot=copy.deepcopy(net.state_dict())
            valid_p=pv.copy()
        if epoch-best_epoch>=10:break
    threshold,quality=calibrate(y[valid],valid_p)
    net.load_state_dict(snapshot)
    p=predict(net,transform(x[test],scale))
    fixed=stats(y[test],p)
    s=stats(y[test],(p>=threshold).astype(float))
    s['AUC']=fixed['AUC']
    s.update(test=who,validation=va,train=np.unique(ids[tr]).tolist(),mode=mode,epoch=best_epoch,
             threshold=threshold,val_balanced_accuracy=quality,default_accuracy=fixed['accuracy'],default_F1=fixed['F1'],
             sizes=[int(tr.sum()),int(valid.sum()),int(test.sum())])
    print(mode,who,s,'sec',round(time.perf_counter()-start,1),flush=True)
    folder=OUT/str(who)
    folder.mkdir(parents=True,exist_ok=True)
    torch.save(dict(weights=snapshot,window=WINDOW,scale=scale,names=NAMES,version=VERSION,mode=mode,
                    note=f'配对探索，留出 {who} 号，禁止实际使用',train=s['train'],validation=[va],test=[who],
                    epoch=best_epoch,threshold=threshold),folder/(mode+'.pt'))
    s['output']=[[who,mode,key,int(who),int(z),float(score),int(score>=threshold)] for key,z,score in zip(names[test],y[test],p)]
    s['validation_loss']=history
    s['validation_scores']=[[int(z),float(score)] for z,score in zip(y[valid],valid_p)]
    log=folder/(mode+'.json')
    temp=log.with_suffix('.tmp')
    temp.write_text(json.dumps(s,indent=2))
    temp.replace(log)
    return s

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    paths=[FEATURE/(p+'.npz') for p in FILES]
    (OUT/'manifest.txt').write_text('\n'.join(p.name for p in paths))
    X,y,ids,names,audit=read(paths)
    results=[];summary=[]
    modes=MODES if '--all' in sys.argv else ['fusion']
    for mode in modes:
        for who in reversed(PEOPLE):
            path=OUT/str(who)/(mode+'.json')
            r=json.loads(path.read_text()) if '--resume' in sys.argv and path.exists() else fold(X,y,ids,names,who,mode)
            results.append(r)
        group=[r for r in results if r['mode']==mode]
        allrows=[o for r in group for o in r['output']]
        assert len(allrows)==len(X) and len(set(r[2] for r in allrows))==len(X)
        mean=[float(np.mean([r[k] for r in group])) for k in ['accuracy','precision','recall','F1','AUC','default_accuracy','default_F1']]
        summary.append([mode,5,*mean])
        data=dict(subjects=5,clips=len(paths),accepted=len(X),candidates=len(audit),summary=summary)
        (OUT/'results.json').write_text(json.dumps(data,indent=2))
        keys=['mode','train','validation','test','sizes','epoch','threshold','val_balanced_accuracy','accuracy','precision','recall','F1','AUC','TN','FP','FN','TP','default_accuracy','default_F1']
        details=[[str(r[k]) if isinstance(r[k],list) else r[k] for k in keys] for r in results]
        workbook(OUT/'evaluation.xlsx',[
            ('逐人均值',['模式','人数','准确率','精确率','召回率','F1','AUC','固定0.5准确率','固定0.5 F1'],summary),
            ('逐人明细',keys,details),
            ('独立预测',['留出人','模式','窗口','人员','真值','原始分数','判别'],[o for r in results for o in r['output']]),
            ('验证选阈值',['留出人','模式','验证人','真值','原始分数'],[[r['test'],r['mode'],r['validation'],*o] for r in results for o in r['validation_scores']]),
            ('入选记录',['片段','人员','原始标签','二分类','起始帧','开始秒','结束秒','入选','人脸','HR','AVNN','LF/HF'],audit)])
        print(data,flush=True)
if __name__=='__main__':main()
