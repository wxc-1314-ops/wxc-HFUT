"""Train and audit the proposal model using subject-disjoint splits only."""
import argparse
import copy
import hashlib
import json
import os
import platform
import random
import shutil
import time
from pathlib import Path
import numpy as np
import sklearn
import torch
from torch.nn import functional as F
from features import VERSION,WINDOW,FS,NAMES,ROOT,feature_version
from model import DEFAULT,MODES,Fatigue,fit_scale,transform,model_version,Predictor
from dataset import files_for,identifier,read,splits,indices,balance,raw_id
from evaluation import stats,calibrate,summarize,save_json

PILOT_MANIFEST=Path(__file__).with_name('pilot-manifest.txt')


@torch.inference_mode()
def predict(net,x,batch=8):
    net.eval()
    scores=torch.cat([torch.sigmoid(net(chunk)) for chunk in x.split(batch)]).numpy()
    if not np.all(np.isfinite(scores)):raise ValueError('预测分数非有限')
    return scores


def config(data,args):
    sources=['features','vision','model','dataset','train','evaluation']
    src={name:hashlib.sha256(Path(__file__).with_name(name+'.py').read_bytes().replace(b'\r\n',b'\n')).hexdigest()
         for name in sources}
    cfg=dict(version=VERSION,seed=args.seed,epochs=args.epochs,patience=args.patience,
             batch=args.batch,lr=args.lr,temperature=args.temperature,protocol=args.protocol,
             files=data.fingerprints,code=src,threads=args.threads,torch=str(torch.__version__),
             sklearn=sklearn.__version__,numpy=np.__version__,python=platform.python_version())
    cfg['tag']=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    return cfg


def fit(data,split,mode,cfg,folder):
    tr,va,te=indices(data,split)
    fold=split[0]
    seed=cfg['seed']+fold
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng=torch.Generator().manual_seed(seed)
    net=Fatigue(mode,cfg['temperature'])
    scale=fit_scale(data.x[tr],mode)
    net.configure(scale)
    a=transform(data.x[tr],scale)
    b=transform(data.x[va],scale)
    ya=torch.tensor(data.y[tr],dtype=torch.float32)
    yb=torch.tensor(data.y[va],dtype=torch.float32)
    wa=torch.from_numpy(balance(data,tr))
    wb=torch.from_numpy(balance(data,va))
    opt=torch.optim.Adam(net.parameters(),lr=cfg['lr'])
    history=[]
    start=time.perf_counter()
    best=float('inf')
    epoch_best=0
    for epoch in range(1,cfg['epochs']+1):
        net.train()
        total=0.
        for ix in torch.randperm(len(a),generator=rng).split(cfg['batch']):
            opt.zero_grad(set_to_none=True)
            loss=F.binary_cross_entropy_with_logits(net(a[ix]),ya[ix],weight=wa[ix])
            if not torch.isfinite(loss):raise ValueError('训练出现非有限值')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
            opt.step()
            total+=loss.item()*len(ix)
        pv=predict(net,b)
        val=float(F.binary_cross_entropy(torch.from_numpy(pv),yb,weight=wb))
        history.append([fold,mode,epoch,total/len(a),val])
        if val<best:
            best,epoch_best,snapshot,valid_p=val,epoch,copy.deepcopy(net.state_dict()),pv.copy()
        print(f'fold={fold} mode={mode} epoch={epoch} train={total/len(a):.6f} val={val:.6f} '
              f'best={epoch_best} elapsed={time.perf_counter()-start:.1f}',flush=True)
        if epoch-epoch_best>=cfg['patience']:break
    net.load_state_dict(snapshot)
    threshold,score,spread,ok=calibrate(data.y[va],valid_p,wb.numpy())
    groups=dict(train=split[1].tolist(),validation=split[2].tolist(),test=split[3].tolist())
    # The checkpoint, calibration, and display policy are frozen before test inference.
    ckpt=dict(**groups,epoch=epoch_best,version=VERSION,window=WINDOW,fs=FS,names=NAMES,
              features=feature_version(),architecture=model_version(),mode=mode,pooling=net.pooling,
              temperature=cfg['temperature'],weights=snapshot,scale=scale,seed=seed,fold=fold,
              threshold=threshold,validation_ok=ok,tag=cfg['tag'],protocol=cfg['protocol'],
              note=f'V2 研究模型 · 第 {fold} 折 · '+('关键帧对照，仅记分数' if mode=='focus' else '仅离线模拟' if ok else '验证不足，仅记分数'))
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/(mode+'.pt')
    tmp=path.with_suffix(f'.{os.getpid()}.tmp')
    try:
        torch.save(ckpt,tmp)
        tmp.replace(path)
    finally:tmp.unlink(missing_ok=True)
    p=predict(net,transform(data.x[te],scale))
    decision=p.astype(float)>=threshold
    result=dict(**groups,fold=fold,mode=mode,tag=cfg['tag'],seed=seed,checkpoint_hash=raw_id(path),
                sizes=[len(tr),len(va),len(te)],epoch=epoch_best,threshold=threshold,
                validation_ok=ok,val_balanced=score,val_spread=spread,
                metrics=stats(data.y[te],p,threshold),fixed=stats(data.y[te],p),
                flat_test=bool(np.ptp(p)<.01 or decision.all() or not decision.any()),
                positive_rate=float(decision.mean()),history=history,
                output=[[fold,mode,str(data.names[i]),int(data.ids[i]),int(data.levels[i]),int(data.y[i]),
                         float(s),threshold,int(z),int(s>=.5)] for i,s,z in zip(te,p,decision)],
                valid_output=[[fold,mode,str(data.names[i]),int(data.ids[i]),int(data.y[i]),float(s),float(w)]
                              for i,s,w in zip(va,valid_p,wb)])
    print('frozen',mode,fold,epoch_best,'validation_ok',ok,'test',result['metrics'],flush=True)
    save_json(folder/(mode+'.json'),result)
    return result


def resume(folder,mode,cfg,split):
    record=folder/(mode+'.json')
    weights=folder/(mode+'.pt')
    if not record.is_file() or not weights.is_file():return None
    try:
        result=json.loads(record.read_text('utf8'))
        if (result['tag']==cfg['tag'] and result['checkpoint_hash']==raw_id(weights)
                and result['fold']==split[0] and result['mode']==mode
                and all(result[k]==v.tolist() for k,v in zip(['train','validation','test'],split[1:]))):
            return result
    except (OSError,KeyError,ValueError):pass
    return None


def activate(out,results,who):
    chosen=[r for r in results if r['mode']=='fusion' and who in r['test']]
    if len(chosen)!=1:raise ValueError('未找到唯一指定留出人的全窗模型')
    r=chosen[0]
    source=out/f"fold{r['fold']:02}"/'fusion.pt'
    if raw_id(source)!=r['checkpoint_hash']:raise ValueError('模型校验失败')
    DEFAULT.parent.mkdir(parents=True,exist_ok=True)
    tmp=DEFAULT.with_suffix(f'.{os.getpid()}.tmp')
    try:
        shutil.copyfile(source,tmp)
        Predictor(tmp)
        tmp.replace(DEFAULT)
    finally:tmp.unlink(missing_ok=True)
    save_json(DEFAULT.with_name('selected.json'),dict(heldout=who,fold=r['fold'],test=r['test'],tag=r['tag'],
              source=str(source.resolve()),hash=r['checkpoint_hash'],validation_ok=r['validation_ok']))
    print('active research model',DEFAULT,'predefined subject',who,flush=True)

def main(argv=None):
    ap=argparse.ArgumentParser()
    ap.add_argument('--protocol',choices=['subject','pilot','expanded','paired','full'],default='subject')
    ap.add_argument('--full',action='store_true',help='Require the complete 60-subject, 182-clip data set')
    ap.add_argument('--epochs',type=int,default=40)
    ap.add_argument('--patience',type=int,default=10)
    ap.add_argument('--batch',type=int,default=16)
    ap.add_argument('--seed',type=int,default=2026)
    ap.add_argument('--lr',type=float,default=.001)
    ap.add_argument('--temperature',type=float,default=.25)
    ap.add_argument('--threads',type=int,default=2)
    ap.add_argument('--folder',type=Path)
    ap.add_argument('--manifest',type=Path)
    ap.add_argument('--modes',nargs='+',choices=MODES+('focus',),default=list(MODES))
    ap.add_argument('--fusion-only',action='store_true')
    ap.add_argument('--activate-for',type=int,help='Install only the fold holding out this preselected subject')
    a=ap.parse_args(argv)
    if a.full:a.protocol='full'
    if a.fusion_only:a.modes=['fusion']
    if min(a.batch,a.threads,a.epochs,a.patience)<1 or not (a.lr>0 and a.temperature>0):
        ap.error('训练参数必须为正')
    if len(a.modes)!=len(set(a.modes)):ap.error('模式不能重复')
    torch.set_num_threads(a.threads)
    torch.use_deterministic_algorithms(True)
    files=files_for(PILOT_MANIFEST if a.protocol=='pilot' else a.manifest,a.protocol=='full')
    if a.protocol=='expanded':
        frozen=set(PILOT_MANIFEST.read_text().splitlines())
        files=[p for p in files if identifier(p)[0] not in (4,17,45) or p.name in frozen]
        if not frozen.issubset({p.name for p in files}):raise ValueError('扩充组须包含全部旧样本')
    data=read(files)
    plan=list(splits(data,a.protocol))
    for split in plan:indices(data,split)
    cfg=config(data,a)
    out=a.folder or ROOT/'models'/a.protocol
    if (out/'config.json').exists() and json.loads((out/'config.json').read_text('utf8'))['tag']!=cfg['tag']:
        out=out.with_name(out.name+'_'+cfg['tag'][:10])
    out.mkdir(parents=True,exist_ok=True)
    print('training output',out,'tag',cfg['tag'],flush=True)
    (out/'manifest.txt').write_text('\n'.join(p.name for p in files)+'\n',encoding='utf8')
    save_json(out/'config.json',cfg)
    save_json(out/'splits.json',[dict(fold=k,train=tr.tolist(),validation=va.tolist(),test=te.tolist())
                                  for k,tr,va,te in plan])
    print('clips',len(files),'people',len(np.unique(data.ids)),'eligible',len(data.x),'candidate',len(data.audit),flush=True)
    results=[]
    for mode in a.modes:
        for split in plan:
            folder=out/f'fold{split[0]:02}'
            r=resume(folder,mode,cfg,split)
            if r is None:r=fit(data,split,mode,cfg,folder)
            else:print('reused verified fold',mode,split[0],flush=True)
            results.append(r)
            summarize(results,data,out,cfg,False)
    info=summarize(results,data,out,cfg,True)
    if a.activate_for is not None:activate(out,results,a.activate_for)
    print('complete',out,info['accepted'],info['candidates'],flush=True)
    return out


if __name__=='__main__':main()
