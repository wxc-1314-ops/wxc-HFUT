"""Pair windows by person, clip and end time. Cluster resampling is by person.
For a single fitted model, ties in AUC receive half credit. For multiple folds
also report mean within-fold AUC; pooled AUC mixes differently trained scores.
"""
from pathlib import Path
from collections import defaultdict
import argparse,json
import numpy as np
from sklearn.metrics import roc_curve,roc_auc_score
from features import ROOT,BASE,raw_id
from train import save,load,overview,measure,brief,clean
from study import SEEDS,CONTROL,LOCK,lock_check

METRICS=('accuracy','balanced','F1','recall','specificity','AUC')
def checked(rows):
    index={}
    for r in rows:
        k=r['key']
        person=int(k.split('_')[0])
        level=int(k.split('@')[0].split('_')[1])
        if k in index or person!=r['person'] or level!=r['level'] or int(level==10)!=r['truth']:
            raise ValueError(f'样本或标签冲突 {k}')
        if int(r['p']>=r['threshold'])!=r['decision'] or not 0<=r['p']<=1:
            raise ValueError('分数或阈值不一致')
        index[k]=r
    return index

def common(*groups):
    sets=[checked(g)for g in groups]
    keys=sorted(set.intersection(*(set(v)for v in sets)))
    if not keys:raise ValueError('无共同窗口')
    out=[[v[key] for key in keys]for v in sets]
    for cols in zip(*out):
        if len({(r['truth'],r['person'],r['level'],r['fold'])for r in cols})!=1:
            raise ValueError('同窗标签或分组不一致')
    return out

def per_person(rows):
    groups=defaultdict(list)
    for r in rows:groups[r['person']].append(r)
    return {str(k):measure(v) for k,v in sorted(groups.items())}

def levels(rows):
    return {str(k):dict(n=len(q),positive=sum(r['decision']for r in q),
           rate=float(np.mean([r['decision']for r in q])),mean_score=float(np.mean([r['p']for r in q])))
           for k in (0,5,10) if (q:=[r for r in rows if r['level']==k])}

def per_clip(rows):
    """Secondary descriptive view only. No scores are shared between recordings."""
    groups=defaultdict(list)
    for r in rows:groups[r['key'].split('@')[0]].append(r)
    clips=[]
    for name,g in sorted(groups.items()):
        assert len({(r['person'],r['threshold'],r['fold'],r['truth'])for r in g})==1
        p=float(np.mean([r['p']for r in g]))
        clips.append(dict(g[0],key=name,p=p,decision=int(p>=g[0]['threshold']),n=len(g)))
    return dict(rows=clips,summary=overview(clips))

def block_inputs(rows,people):
    y=np.asarray([r['truth'] for r in rows],int)
    z=np.asarray([r['decision'] for r in rows],int)
    p=np.asarray([r['p'] for r in rows],float)
    ids=np.asarray([r['person'] for r in rows],int)
    cnt=np.zeros((len(people),4))
    wins=np.zeros((len(people),len(people)))
    for i,s in enumerate(people):
        mask=ids==s
        cnt[i]=np.bincount((2*y+z)[mask],minlength=4)
        pos=p[mask&(y==1)]
        for j,v in enumerate(people):
            neg=np.sort(p[(ids==v)&(y==0)])
            lo,hi=np.searchsorted(neg,pos,'left'),np.searchsorted(neg,pos,'right')
            wins[i,j]=(lo+hi).sum()/2.
    return cnt,wins

def weighted(cnt,wins,weights):
    tn,fp,fn,tp=(weights@cnt).T
    with np.errstate(invalid='ignore',divide='ignore'):
        a=(tp+tn)/(tp+tn+fp+fn)
        r=tp/(tp+fn)
        s=tn/(tn+fp)
        f=2*tp/np.maximum(1,2*tp+fn+fp)
        auc=((weights@wins)*weights).sum(1)/((tp+fn)*(tn+fp))
    return dict(accuracy=a,balanced=(r+s)/2,F1=f,recall=r,specificity=s,AUC=auc)

def bootstrap(a,b,B=5000,seed=20261221):
    """A minus B with the exact same draw of individuals. No independent-window CI."""
    ids=sorted({r['person']for r in a})
    n=len(ids)
    counts=np.random.default_rng(seed).multinomial(n,[1./n]*n,size=B)
    weights=np.vstack((np.ones(n),counts))
    va=weighted(*block_inputs(a,ids),weights)
    vb=weighted(*block_inputs(b,ids),weights)
    out={}
    def interval(v):
        good=v[1:][np.isfinite(v[1:])]
        lo,hi=np.quantile(good,[.025,.975]) if len(good)>0 else (None,None)
        return dict(point=v[0],lo=lo,hi=hi,draws=len(good))
    aa,bb=measure(a),measure(b)
    for k in METRICS:
        for actual,expected in [(va[k][0],aa[k]),(vb[k][0],bb[k])]:
            if expected is not None and not np.isclose(actual,expected,rtol=1.e-10,atol=1.e-10):
                raise AssertionError('重抽样核对失败 '+k)
        out[k]=dict(candidate=interval(va[k]),control=interval(vb[k]),delta=interval(va[k]-vb[k]))
    return dict(subjects=n,replicates=B,seed=seed,percentile_95=out)

def contrast(a,b,ci=False):
    x,y=common(a,b)
    A,C=overview(x),overview(y)
    fx,fy=measure(x,.5),measure(y,.5)
    return dict(candidate=A,control=C,fixed_candidate=fx,fixed_control=fy,
                delta={k:A[k]-C[k]for k in (*METRICS,'fold_auc','person_ba','FP','FN')
                       if A.get(k)is not None and C.get(k)is not None},
                levels=[levels(x),levels(y)],people=[per_person(x),per_person(y)],
                clips=[per_clip(x),per_clip(y)],
                intervals=bootstrap(x,y) if ci else None,keys=[r['key']for r in x])

def roc(rows):
    if len({r['truth']for r in rows})<2:return None
    return roc_curve([r['truth']for r in rows],[r['p']for r in rows])[:2]

def coverage(audit,rows):
    accepted={r['key']for r in rows}
    assert len(accepted)==len(rows)and accepted<={a[0]for a in audit if a[6]}
    grouped=defaultdict(int)
    for row in audit:
        if row[0]not in accepted:
            grouped[row[7]if not row[6] else '本分支无信号']+=1
    valid=[a for a in audit if a[0] in accepted]
    return dict(total=len(audit),scored=len(rows),rate=len(rows)/len(audit),skipped=dict(grouped),
                coverage_by_class={k:[sum(r[3]==k for r in valid),sum(r[3]==k for r in audit)]for k in (0,1)},
                ids_total=len({r[1]for r in audit}),ids_scored=len({r['person']for r in rows}))

def compare_study(b,v,ba,va,independent=True):
    assert [(a[0],a[1],a[2])for a in sorted(ba)]==[(a[0],a[1],a[2])for a in sorted(va)]
    paired=contrast(b['main'],v['retrained'],independent)
    result=dict(paired=paired,control={},ablation={},overall={},coverage={},roc={})
    for name,rows in {**{'v2/'+k:r for k,r in v.items()},**b}.items():
        if not rows:continue
        checked(rows)
        result['overall'][name]=overview(rows)
        result['coverage'][name]=coverage(va if name.startswith('v2/')else ba,rows)
        result['roc'][name]=roc(rows) if independent else None
    for name,rows in v.items():
        if name!='retrained':
            result['control'][name]=contrast(b['main'],rows)
    for name,rows in b.items():
        if name!='main' and rows:
            if name=='matched':result['control']['matched_training']=contrast(rows,v['retrained'])
            else:result['ablation'][name]=contrast(b['main'],rows,independent and name in ('behavior','pulse','lstm','last'))
    never=[dict(r,p=0.,decision=0,threshold=.5) for r in b['main']]
    result['always_negative']=contrast(never,v['retrained'])['candidate']
    excl=[r for r in b['main'] if r['key'] not in set(paired['keys'])]
    result['b_only']=overview(excl) if excl else None
    return result

def evaluate_held(folder):
    lock_check()
    rawb,rawv=load(folder/'b.json'),load(folder/'v2.json')
    if rawb['lock']!=raw_id(LOCK) or rawb['group']!=raw_id(folder/'sources.json'):
        raise ValueError('独立评估输入变更')
    inputs=load(folder/'sources.json')
    from study import integrity,keypath
    integrity(inputs['files'])
    for data,root in [(rawb,ROOT),(rawv,BASE/'v2_control')]:
        if set(data['sources'])!={k+'.npz' for k in inputs['unseen']}:raise ValueError('片段数量变化')
        for k,h in data['sources'].items():
            if inputs['files'][keypath(root/'inputs'/'ten'/k)]!=h:raise ValueError('评估来源不同')
    B,V=rawb['results'],rawv['results']
    b={k.split('/')[0]:rows for k,rows in B.items() if k.endswith('/2026')}
    v={'retrained':V['2026/v2_e03.pt'],'epoch12':V['2026/v2_e12.pt'],'historical':V['historical.pt']}
    assert set(r[-1]for r in rawb['inventory'])==set(r[-1]for r in rawv['inventory'])
    result=compare_study(b,v,rawb['audit'],rawv['audit'])
    result['seeds']={}
    for seed in SEEDS:
        candidate=B[f'main/{seed}']
        control=V[f'{seed}/v2_e03.pt']
        ablate={}
        for name in ['last','pre','lstm','behavior']:
            item=contrast(candidate,B[f'{name}/{seed}'])
            ablate[name]=dict(data=item['control'],delta=item['delta'])
        primary=contrast(candidate,control)
        result['seeds'][str(seed)]=dict(benefit=primary['delta'],b=primary['candidate'],
                                       v2=primary['control'],ablate=ablate)
    result.update(sources=load(folder/'sources.json'),lock=raw_id(LOCK),b=raw_id(folder/'b.json'),v=raw_id(folder/'v2.json'))
    name=folder/'independent.json'
    if name.exists():
        if load(name)!=clean(result):raise ValueError('结果发生变化，拒绝覆盖原始验证')
    else:save(name,result)
    show(result)

def evaluate_cv(folder):
    folder=folder/'cv'
    b={p.parent.name:load(p)['rows']for p in sorted((folder/'b').glob('*/out_of_fold.json'))}
    v=load(folder/'v2.json')
    bdata=load(folder/'data.json')
    summary=compare_study(b,{'retrained':v['rows']},bdata['audit'],v['audit'],False)
    summary['by_fold']=[]
    for i in range(1,6):
        x,y=common([r for r in b['main']if r['fold']==i],[r for r in v['rows']if r['fold']==i])
        people=sorted({r['person'] for r in x})
        if any((k-1)//12!=i-1 for k in people):raise ValueError('官方分组不符')
        summary['by_fold'].append(dict(fold=i,people=people,b=measure(x),v2=measure(y),b_roc=roc(x),v2_roc=roc(y)))
    save(folder/'pooled.json',summary)
    show(summary)

def historical(seed):
    old=[]
    for i in range(1,6):
        f=CONTROL/'old'/str(seed)/f'fold{i:02d}'/'fusion.json'
        meta=load(f)
        for fold,mode,name,who,level,truth,p,cut,z,fixed in meta['output']:
            if who not in meta['test'] or who in meta['train'] or who in meta['validation']:
                raise ValueError('V2 分组错误')
            old.append(dict(key=name,person=who,fold=fold,level=level,truth=truth,p=p,threshold=cut,decision=z))
    return old

def evaluate_dev():
    folder=ROOT/'development'
    summary={}
    for seed in SEEDS:
        b={p.parent.name:load(p)['rows'] for p in sorted((folder/str(seed)).glob('*/out_of_fold.json'))}
        baseline=historical(seed)
        paired=contrast(b['main'],baseline)
        ablate={k:contrast(b['main'],rows)for k,rows in b.items()if k!='main'}
        summary[seed]=dict(paired=paired,overall={k:overview(rows)for k,rows in b.items()},ablation=ablate)
    aligned=load(folder/'V2_identical'/'main'/'out_of_fold.json')['rows']
    summary['identical']=contrast(aligned,historical(2026))
    save(folder/'paired.json',summary)
    show(summary[2026])

def show(r):
    for k in ('candidate','control'):
        print('PAIRED',k,brief(r['paired'][k]),flush=True)
    for k,v in r['overall'].items():
        print('ALL',k,brief(v),flush=True)

def check():
    rng=np.random.default_rng(2026)
    rows=[]
    for i in range(1,10):
        for j in range(11):
            p=float(rng.integers(0,6)/5)
            y=int(rng.random()<.4)
            rows.append(dict(key=f'{i:02d}_{10*y}@{j}',person=i,p=p,truth=y,fold=0,threshold=.5,level=y*10,decision=int(p>=.5)))
    people=sorted({r['person'] for r in rows})
    W=rng.multinomial(len(people),[1/len(people)]*len(people),size=50)
    values=weighted(*block_inputs(rows,people),W)
    for ix,line in enumerate(W):
        draw=[r for num,s in zip(line,people) for _ in range(int(num))for r in rows if r['person']==s]
        m=measure(draw)
        assert all(abs(values[k][ix]-m[k])<1.e-12 for k in METRICS)
    reverse=[dict(r,p=1-r['p'],decision=1-r['decision'])for r in rows]
    assert abs(contrast(reverse,rows,True)['delta']['AUC']-(1-2*measure(rows)['AUC']))<1.e-10
    print('PASS paired bootstrap including ties, 50 explicit draws')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['check','holdout','cv','development'])
    ap.add_argument('--study',type=Path)
    args=ap.parse_args()
    if args.action=='check':check()
    elif args.action=='development':evaluate_dev()
    elif args.action=='holdout':evaluate_held(args.study)
    else:evaluate_cv(args.study)
