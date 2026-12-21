"""B study driver. The independent model is trained only once on the 18 known people.
The study input list and all checkpoints are checked against the recorded lock.
"""
import argparse,os,sys,shutil,time,json,platform
from pathlib import Path
from dataclasses import asdict,replace
import numpy as np
import torch
from sklearn.metrics import roc_curve
from features import BASE,ROOT,INDEX,RAW,FEATURE,raw_id,FS,WINDOW
from dataset import read,manifest,identifier,splits,subset
from model import Settings,Fatigue,Predictor,DEFAULT,signature,reduce_window,transform
from train import Recipe,fit,predict,record,overview,brief,save,load,slice_data
from policy import calibrate
HERE=Path(__file__).resolve().parent
CONFIG=HERE/'recipe.json'
FROZEN=ROOT/'frozen'
LOCK=FROZEN/'lock.json'
CONTROL=BASE/'v2_control'/'matched'
SEEDS=[2026,4101,7301]
def digest(p):return raw_id(p)
def keypath(p):return p.relative_to(BASE).as_posix()
def digests(paths):return {keypath(p):digest(p) for p in paths}
def integrity(group):
    for rel,h in group.items():
        p=(BASE/rel).resolve()
        if BASE not in p.parents or digest(p)!=h:raise ValueError('实验封存文件已变化 '+str(p))
def version():
    paths=[HERE/n for n in ['features.py','model.py','vision.py','dataset.py','train.py','policy.py','study.py','compare.py','extract.py','recipe.json']]
    paths.extend([INDEX/(n+'.txt')for n in ['train18','original53','unseen19','additional60']])
    paths.extend([BASE/'tools'/'v2_control.py',HERE.parent/'docs'/'评估约定.md'])
    return digests(paths)

def model_variants(recipe):
    cfg=recipe.settings
    def alter(**kw):return replace(recipe,settings=replace(cfg,**kw))
    out={
        'main':recipe,
        'last':alter(readout='last'),
        'pre':alter(readout='pre'),
        'lstm':replace(recipe,mode='lstm'),
        'behavior':replace(recipe,mode='behavior'),
        'pulse':replace(recipe,mode='pulse'),
        'static':replace(recipe,mode='static'),
        'direct':replace(alter(events=0.,temp=1.),mode='direct'),
        'raw_ear':alter(relative=0.,sustained=1,eye_range=0.),
        'matched':recipe,
        'no_center':alter(center_aux=0.),
        'no_relative':alter(relative=0.),
        'no_sustain':alter(sustained=1),
        'no_ear_clip':alter(eye_range=0.)}
    if cfg.events>0:out['no_event']=alter(events=0.)
    return out

def choose_files(keys,allowed):
    allowed={x.stem:x for x in manifest(allowed)}
    if not keys or len(set(keys))!=len(keys) or not set(keys)<=set(allowed):
        raise ValueError('实验文件不在预选范围内或出现重复')
    return [allowed[k]for k in keys]

def control_keys():
    d=load(CONTROL/'keys.json')
    if d['clips']!=sorted(p.name for p in manifest('train18')):raise ValueError('不匹配的训练清单')
    return set(d['keys'])

def model_ref(path):
    h=digest(path)
    v=torch.load(path,map_location='cpu',weights_only=True)
    if any(v.get(k)!=val for k,val in signature().items()):raise ValueError('特征、模型签名不匹配')
    if v['threshold']<=0 or v['threshold']>=1:raise ValueError('阈值无效')
    net=Fatigue(Settings(**v['settings']),v['mode'])
    net.load_state_dict(v['weights'])
    if digest(path)!=h:raise ValueError('权重文件变化')
    return v,net.eval()

def score(path,d,rows,fold,locked=True):
    v,net=model_ref(path)
    if set(d.ids[rows])&set(v['train']):raise ValueError('发现训练人员重叠')
    if locked and (set(v['sha_video'])&{r[-1] for r in d.inventory if r[1] in d.ids[rows]}):
        raise ValueError('训练与评估包含相同原片')
    reduced=reduce_window(d.x[rows],d.q[rows],net.cfg,net.mode)
    x,r,_=transform(reduced,v['scale'],net.cfg,net.mode)
    ok=(r>0).any(-1).numpy()
    if not ok.any():return []
    probs=predict(net,x[ok],r[ok])
    predictions=record(d,rows[ok],probs,v['threshold'],fold)
    if any(r['decision']!=int(r['p']>=r['threshold'])for r in predictions):
        raise AssertionError('阈值决策不一致')
    return predictions

def make_model(path,d,ix,rec,policy,role,fold=0):
    path.parent.mkdir(exist_ok=True,parents=True)
    summary=path.with_suffix('.json')
    td=subset(d,ix)
    tr=np.arange(len(ix))
    keys=td.names.tolist()
    files={k:v for k,v in td.fingerprints.items() if identifier(Path(k))[0]in td.ids}
    meta=dict(inputs=files,recipe=asdict(rec),policy=policy,keys=keys,role=role,fold=fold,version=version())
    if path.exists() and summary.exists():
        old=load(summary)
        if old['meta']!=meta or digest(path)!=old['sha256']:raise ValueError('已存模型与当前设置不一致 '+str(path))
        return old
    start=time.monotonic()
    reduced=reduce_window(td.x,td.q,rec.settings,rec.mode)
    net,scale,loss,_=fit(td,reduced,tr,rec,fold=fold)
    x,r,_=transform(reduced,scale,rec.settings,rec.mode)
    valid=(r>0).any(-1).numpy()
    ix_ok=tr[valid]
    pred=predict(net,x[valid],r[valid])
    threshold=calibrate(td,ix_ok,pred,policy)
    people=np.unique(td.ids[ix_ok]).tolist()
    shas=[r[-1] for r in d.inventory if r[1] in people]
    tag=f'B_{role}_{path.stem}_s{rec.seed}_f{fold}_e{rec.epochs}'
    note='B · 18 人训练 · 仅研究' if role=='independent' else (
         'B · 全量复训 · 非独立' if role=='all' else 'B · 交叉验证权重')
    artifact=dict(**signature(),weights=net.state_dict(),settings=asdict(rec.settings),mode=rec.mode,
                  seed=rec.seed+fold,epoch=rec.epochs,threshold=threshold,scale=scale,train=people,
                  sha_video=shas,validation_ok=False,role=role,policy=policy,tag=tag,note=note)
    tmp=path.with_suffix('.part')
    torch.save(artifact,tmp)
    tmp.replace(path)
    state,reloaded=model_ref(path)
    if state['train']!=people or state['threshold']!=threshold or any(
            not torch.equal(t,reloaded.state_dict()[k]) for k,t in net.state_dict().items()):
        raise RuntimeError('回读权重与原值不同')
    a,b,_=transform(reduced,state['scale'],reloaded.cfg,reloaded.mode)
    delta=float(np.max(np.abs(predict(reloaded,a[valid],b[valid])-pred)))
    if delta>1.e-6:raise RuntimeError('回读分数误差过大')
    entry=dict(meta=meta,train=people,n=len(ix_ok),threshold=threshold,loss=loss,
               tag=tag,seconds=time.monotonic()-start,reload_error=delta,sha256=digest(path))
    save(summary,entry)
    print('trained',role,path.stem,fold,rec.seed,len(ix_ok),'cut',round(threshold,5),
          'reload_error',delta,'seconds',round(entry['seconds'],1),flush=True)
    return entry

def activate(source,target):
    if target.exists():
        if digest(source)!=digest(target):raise ValueError('目标权重已存在且与来源不同')
        return
    target.parent.mkdir(exist_ok=True,parents=True)
    tmp=target.with_suffix('.part')
    shutil.copyfile(source,tmp)
    Predictor(tmp)
    if digest(source)!=digest(tmp):raise ValueError('复制异常')
    tmp.replace(target)
    save(target.with_name('selected.json'),dict(source=keypath(source),sha256=digest(target)))

def settings():
    cfg=load(CONFIG)
    return Recipe.from_dict(cfg['recipe']),cfg['policy']

def lock_check():
    entry=load(LOCK)
    for name in ('b','v2','code','training_sources'):
        integrity(entry[name])
    if entry['code']!=version():raise ValueError('训练环境变更')
    return entry

def independent():
    if LOCK.exists():
        lock_check()
        print('frozen',digest(LOCK))
        return
    rec,policy=settings()
    if rec.seed!=SEEDS[0] or rec.mode!='fusion' or rec.settings.readout!='step':raise ValueError('主模型配置错误')
    controls=control_keys()
    d=read(manifest('train18'))
    if not controls<=set(d.names):raise ValueError('V2 有效窗在 B 版训练中有缺失')
    if set(d.ids)&{identifier(p)[0] for p in manifest('unseen19')}:raise ValueError('人员清单不独立')
    if len(d.inventory)!=54 or len(np.unique(d.ids))!=18:raise ValueError('18 人训练组缺失')
    save(FROZEN/'training.json',dict(audit=d.audit,inventory=d.inventory,files=d.fingerprints))
    b={}
    targets={}
    for seed in SEEDS:
        for variant,recipe in model_variants(replace(rec,seed=seed)).items():
            if seed!=SEEDS[0] and variant not in ('main','last','pre','behavior','lstm'):continue
            rows=np.flatnonzero(np.isin(d.names,list(controls))) if variant=='matched' else np.arange(len(d.y))
            path=FROZEN/str(seed)/(variant+'.pt')
            out=make_model(path,d,rows,recipe,policy,'independent')
            b[keypath(path)]=out['sha256']
            targets[f'{variant}/{seed}']=keypath(path)
    primary=BASE/targets['main/2026']
    activate(primary,DEFAULT)
    controls=[CONTROL/str(seed)/f'v2_e{ep:02d}.pt' for seed in SEEDS for ep in (3,12)]
    controls+=[CONTROL/'historical.pt',CONTROL/'keys.json',CONTROL/'history.json']
    controls+=[BASE/'reference_v2'/(s+'.py') for s in ('features','model','vision','dataset','train','evaluation')]
    sources=[FROZEN/'training.json']
    for p in manifest('train18'):
        v2=BASE/'v2_control'/'inputs'
        both=[RAW/p.name,p,v2/'frames'/p.name,v2/'ten'/p.name]
        if digest(both[0])!=digest(both[2]):raise RuntimeError('V2 训练原始输入不一致')
        sources.extend(both)
    observed=digests(sources)
    for k,v in d.fingerprints.items():
        if observed[keypath(FEATURE/k)]!=v:raise RuntimeError('训练源发生变化')
    entries=dict(created=time.strftime('%Y-%m-%dT%H:%M:%S%z'),code=version(),b=b,v2=digests(controls),targets=targets,training_sources=observed,
             primary='main/2026',baseline='2026/v2_e03.pt',policy=policy,
             description='主比较按各自可用训练窗拟合，同一人和同一 60 秒窗比较。matched 用同一训练窗。新人员只评测。',
             primary_endpoints=['balanced','F1','AUC','recall','accuracy','specificity'],
             bootstrap=dict(method='paired subjects with replacement',B=5000,seed=20261221),
             torch=str(torch.__version__),numpy=np.__version__,python=platform.python_version())
    save(LOCK,entries)
    lock_check()
    print('LOCKED',digest(LOCK),flush=True)


def assemble(folder):
    """Use every available fully processed new clip. No performance-dependent filtering."""
    lock_check()
    keys=[]
    audit={}
    for p in manifest('unseen19'):
        f=[RAW/p.name,p,BASE/'v2_control'/'inputs'/'frames'/p.name,
           BASE/'v2_control'/'inputs'/'ten'/p.name]
        if all(q.is_file()for q in f):
            if digest(f[0])!=digest(f[2]):raise ValueError('两个版本使用了不同原帧')
            keys.append(p.stem)
            audit.update(digests(f))
    if not keys:raise ValueError('无新人员片段')
    target=folder/'sources.json'
    if target.exists():
        data=load(target)
        if data['unseen']!=keys or data['files']!=audit:raise ValueError('数据已增加，请新建研究目录以保留原报告')
        return
    pre=sorted({identifier(p)[0] for p in manifest('unseen19')})
    avail=sorted({identifier(p)[0] for p in choose_files(keys,'unseen19')})
    folder.mkdir(exist_ok=True,parents=True)
    save(target,dict(lock=digest(LOCK),planned=pre,available=avail,unseen=keys,
         missing=[p.stem for p in manifest('unseen19') if p.stem not in keys],
         files=audit,created=time.strftime('%Y-%m-%dT%H:%M:%S%z')))
    print('Frozen cohort',len(keys),'clips from',len(avail),'new people',flush=True)

def cohort(folder,all_data=False):
    s=load(folder/'sources.json')
    if s['lock']!=digest(LOCK):raise ValueError('封存记录不一致')
    integrity(s['files'])
    files=choose_files(s['unseen'],'unseen19')
    if all_data:files=manifest('train18')+files
    return read(files)

def holdout(folder):
    info=lock_check()
    data=cohort(folder)
    idx=np.arange(len(data.y))
    results={}
    for name,p in info['targets'].items():
        predictions=score(BASE/p,data,idx,0)
        results[name]=predictions
        print('independent',name,brief(overview(predictions)) if predictions else 'none',flush=True)
    evidence=dict(results=results,audit=data.audit,inventory=data.inventory,sources=data.fingerprints,
                  lock=digest(LOCK),group=digest(folder/'sources.json'))
    out=folder/'b.json'
    if out.exists():
        from train import clean
        if load(out)!=clean(evidence):raise ValueError('结果已有变更')
    else:save(out,evidence)

def cross_check(d,plan,folder,recipes,role):
    folder.mkdir(exist_ok=True,parents=True)
    _,policy=settings()
    reports={}
    for name,rec in recipes.items():
        path=folder/name
        rows=[]
        aud=[]
        for i,tr,te in plan:
            if set(d.ids[tr])&set(d.ids[te]):raise ValueError('训练测试重叠')
            pt=path/f'fold{i:02d}.pt'
            metadata=make_model(pt,d,tr,rec,policy,role,i)
            val=score(pt,d,te,i)
            if len(val):
                y=np.asarray([r['truth']for r in val])
                p=np.asarray([r['p']for r in val])
                curve=roc_curve(y,p)[:2] if len(np.unique(y))==2 else None
                aud.append(dict(fold=i,train=metadata['train'],test=np.unique(d.ids[te]),
                                file=keypath(pt),sha256=digest(pt),scores=overview(val),roc=curve))
                rows.extend(val)
        if len({r['key'] for r in rows})!=len(rows):raise ValueError('重复窗口')
        report=dict(summary=overview(rows),rows=rows,folds=aud)
        save(path/'out_of_fold.json',report)
        reports[name]=report['summary']
        save(folder/'metrics.json',reports)
        print(role,name,brief(reports[name]),flush=True)
    return reports

def development():
    rec,policy=settings()
    d=read(manifest('original53'))
    plan=[]
    for fold,build,va,te in splits(d):
        tr=np.flatnonzero(np.isin(d.ids,np.r_[build,va]))
        test=np.flatnonzero(np.isin(d.ids,te))
        plan.append((fold,tr,test))
    for seed in SEEDS:
        all_rec=model_variants(replace(rec,seed=seed))
        names=[n for n in all_rec if n!='matched'] if seed==SEEDS[0] else ['main','last','pre','lstm','behavior']
        cross_check(d,plan,ROOT/'development'/str(seed),{n:all_rec[n]for n in names},'development')
    # Supplemental comparison: exact V2 training, validation and test subjects.
    # Validation subjects are unused for the fixed-epoch B model.
    reference=[load(CONTROL/'old'/'2026'/f'fold{i:02d}'/'fusion.json') for i in range(1,6)]
    eligible={r[2] for f in reference for r in f['output']}
    if not eligible<=set(d.names):raise ValueError('开发对照窗不全')
    same=subset(d,np.flatnonzero(np.isin(d.names,list(eligible))))
    equal=[]
    for f in reference:
        tr,te=[np.flatnonzero(np.isin(same.ids,f[k]))for k in ('train','test')]
        if not (len(tr)==f['sizes'][0]and len(te)==f['sizes'][2]):raise ValueError('对照窗口数不匹配')
        equal.append((f['fold'],tr,te))
    cross_check(same,equal,ROOT/'development'/'V2_identical',{'main':rec},'matched_original')
    save(ROOT/'development'/'data.json',dict(audit=d.audit,inventory=d.inventory,hashes=d.fingerprints))

def official(folder):
    lock_check()
    if not (folder/'independent.json').is_file():raise ValueError('先完成独立评估')
    d=cohort(folder,True)
    plan=[]
    for fold,build,va,te in splits(d,'official_subset'):
        plan.append((fold,np.flatnonzero(np.isin(d.ids,np.r_[build,va])),np.flatnonzero(np.isin(d.ids,te))))
    rec,_=settings()
    recipes={k:v for k,v in model_variants(rec).items() if k!='matched'}
    cross_check(d,plan,folder/'cv'/'b',recipes,'official_subset')
    save(folder/'cv'/'data.json',dict(audit=d.audit,inventory=d.inventory,hashes=d.fingerprints))

def refit(folder):
    lock_check()
    if not (folder/'independent.json').is_file() or not (folder/'cv'/'data.json').is_file():
        raise ValueError('先完成独立评估与按人交叉验证')
    rec,policy=settings()
    data=cohort(folder,True)
    pt=folder/'all'/'fusion.pt'
    make_model(pt,data,np.arange(len(data.y)),rec,policy,'all')
    activate(pt,ROOT/'models'/'all'/'fusion.pt')
    print('all fit',pt,'never used to measure accuracy on these inputs')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['development','freeze','verify','assemble','holdout','cv','refit'])
    ap.add_argument('--study',type=Path)
    ap.add_argument('--threads',type=int,default=2)
    args=ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    if args.action=='development':return development()
    if args.action=='freeze':return independent()
    if args.action=='verify':
        lock_check()
        print('verified',digest(LOCK))
        return
    if args.study is None:ap.error('--study is required')
    fn={'assemble':assemble,'holdout':holdout,'cv':official,'refit':refit}[args.action]
    fn(args.study.resolve())

if __name__=='__main__':main()
