"""Report all out-of-fold predictions. No test labels participate in calibration."""
import json,os
from pathlib import Path
import numpy as np
from sklearn.metrics import confusion_matrix,roc_auc_score,roc_curve
from dataset import AUDIT
from report import workbook

FIELDS=['accuracy','balanced','precision','recall','specificity','F1','AUC','TN','FP','FN','TP']
ZH=['准确率','平衡准确率','精确率','召回率','特异度','F1','AUC','TN','FP','FN','TP']
NAMES_ZH={'fusion':'十维全窗加权','last':'十维末位查询','mean':'十维全窗平均',
          'behavior':'仅行为','pulse':'仅生理','lstm':'十维基础 LSTM','focus':'关键帧权重对照'}
INVENTORY=['视频','人员','原始标签','总帧数','时长秒','转向','姿态剔除帧数','候选窗','入选窗','完整十维占比','视频 SHA256']


def save_json(path,data):
    temp=path.with_suffix(f'.{os.getpid()}.tmp')
    try:
        temp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
        temp.replace(path)
    finally:temp.unlink(missing_ok=True)


def stats(y,scores,cut=.5):
    y=np.asarray(y,dtype=int)
    p=np.asarray(scores,dtype=float)
    if not np.isfinite(p).all() or not len(y):raise ValueError('分数为空或非有限值')
    z=p>=cut
    tn,fp,fn,tp=map(int,confusion_matrix(y,z,labels=[0,1]).ravel())
    tpr=tp/(tp+fn) if tp+fn else None
    tnr=tn/(tn+fp) if tn+fp else None
    both=tpr is not None and tnr is not None
    return dict(accuracy=(tp+tn)/len(y),precision=tp/max(1,tp+fp),
                balanced=(tpr+tnr)*.5 if both else None,recall=tpr,specificity=tnr,
                F1=2*tp/max(1,2*tp+fp+fn),AUC=float(roc_auc_score(y,p)) if both else None,
                TN=tn,FP=fp,FN=fn,TP=tp)


def calibrate(y,p,w):
    scores=np.asarray(p,dtype=float)
    vals=np.unique(scores)
    cuts=np.r_[.5,(vals[1:]+vals[:-1])*.5]
    acc=np.average((scores[:,None]>=cuts[None])==y[:,None],axis=0,weights=w.astype(float))
    top=np.flatnonzero(np.isclose(acc,acc.max(),atol=1e-10,rtol=0))
    k=top[np.argmin(abs(cuts[top]-.5))]
    threshold=float(cuts[k])
    spread=float(np.ptp(scores))
    # A calibrated threshold cannot rescue a flat validation output.
    usable=bool(acc[k]>=.55 and spread>=.01 and np.unique(scores>=threshold).size==2)
    return threshold,float(acc[k]),spread,usable


def row_stats(rows,fixed=False):
    y,p,cuts=map(np.asarray,zip(*[(r[5],r[6],r[7]) for r in rows]))
    return stats(y,p,.5 if fixed else cuts)


def metrics_list(d):
    return [d[k] for k in FIELDS]


def mean(numbers):
    finite=[n for n in numbers if n is not None]
    return float(np.mean(finite)) if finite else None


def summarize(results,data,out,cfg,complete=False):
    modes=list(dict.fromkeys(r['mode'] for r in results))
    output=[o for r in results for o in r['output']]
    folds,heads,persons,roc,extreme=[],[],[],[],[]
    totals={}
    for r in results:
        mode=r['mode']
        label=NAMES_ZH[mode]
        rows=r['output']
        y,p=zip(*[(o[5],o[6]) for o in rows])
        for fpr,tpr,cut in zip(*roc_curve(y,p)):
            roc.append([label,r['fold'],fpr,tpr,cut if np.isfinite(cut) else None])
        folds.append([label,r['fold'],str(r['train']),str(r['validation']),str(r['test']),str(r['sizes']),
                      r['epoch'],r['threshold'],r['val_balanced'],r['val_spread'],r['validation_ok'],
                      *metrics_list(r['metrics']),r['fixed']['accuracy'],r['fixed']['F1'],
                      r['positive_rate'],r['flat_test']])
    for mode in modes:
        label=NAMES_ZH[mode]
        group=[r for r in results if r['mode']==mode]
        rows=[o for r in group for o in r['output']]
        keys=[o[2] for o in rows]
        if len(set(keys))!=len(keys):raise ValueError('同一测试窗口重复计分')
        if complete and cfg['protocol'] in ('subject','full') and set(keys)!=set(data.names):
            raise ValueError('未完整覆盖入选测试窗口')
        by_person=[]
        for who in sorted(set(o[3] for o in rows)):
            obs=[o for o in rows if o[3]==who]
            s=row_stats(obs)
            by_person.append(s)
            persons.append([label,who,obs[0][0],len(obs),*metrics_list(s)])
        aggregate=row_stats(rows)
        # Fold scores have different scales. Use the mean within-fold AUC.
        aggregate['AUC']=mean(r['metrics']['AUC'] for r in group)
        fixed=row_stats(rows,True)
        fixed['AUC']=aggregate['AUC']
        person_ba=mean(m['balanced'] for m in by_person)
        person_auc=mean(m['AUC'] for m in by_person)
        n_both=sum(m['balanced'] is not None for m in by_person)
        heads.append([label,len(group),len(by_person),len(rows),*metrics_list(aggregate),
                      fixed['accuracy'],fixed['F1'],n_both,person_ba,person_auc,
                      sum(r['flat_test'] for r in group),sum(not r['validation_ok'] for r in group)])
        extremes=[o for o in rows if o[4]!=5]
        if extremes:
            s=row_stats(extremes)
            s['AUC']=mean(row_stats([o for o in extremes if o[0]==r['fold']])['AUC']
                          for r in group if any(o[0]==r['fold'] for o in extremes))
            extreme.append([label,len(extremes),*metrics_list(s)])
        totals[mode]=dict(folds=len(group),people=len(by_person),test_windows=len(rows),metrics=aggregate,
                          fixed=fixed,subjects_both=n_both,person_balanced=person_ba,person_auc=person_auc,
                          flat_folds=sum(r['flat_test'] for r in group),
                          rejected_folds=sum(not r['validation_ok'] for r in group))
    info=dict(protocol=cfg['protocol'],seed=cfg['seed'],complete=complete,
              clips=len(data.inventory),subjects=len(set(r[1] for r in data.inventory)),
              eligible_clips=sum(r[8]>0 for r in data.inventory),eligible_subjects=len(np.unique(data.ids)),
              accepted=len(data.y),candidates=len(data.audit),positive=int(data.y.sum()),modes=totals,tag=cfg['tag'])
    save_json(out/'results.json',info)
    if not complete:return
    workbook(out/'evaluation.xlsx',[
        ('评估汇总',['模型','折数','测试人数','测试窗数',*ZH,'固定0.5准确率','固定0.5 F1','双类人数','逐人平衡准确率','逐人 AUC','测试单类或近常数折数','验证未过折数'],heads),
        ('口径',['项目','说明'],[
            ['实验',cfg['protocol']],['随机种子',cfg['seed']],['版本',cfg['tag']],
            ['数据',f'{info["clips"]} 段视频，{info["accepted"]} / {info["candidates"]} 个非重叠窗口入选'],
            ['二分类','沿用原项目标签映射。0、5 归入 0，10 归入 1。标签来自视频，非逐帧标注。'],
            ['汇总','精确率等由独立测试窗合并计算。AUC 是各折内部 AUC 的算术平均。'],
            ['人员','逐人平衡准确率及 AUC 仅计两类都有有效窗的人员，人数列单独给出。'],
            ['阈值','只用验证人员的分数和加权正确率选取。固定 0.5 结果单列。'],
            ['输出检查','验证平衡准确率低于 0.55、分数极差低于 0.01 或只给一类时禁用模拟分级，仍完整报告原始实验。'],
            ['限制','原始窗口不重叠，但长窗生理特征共享部分历史。不能等同于独立受试者数。仅供研究。']]),
        ('各折明细',['模型','折','训练人员','验证人员','测试人员','训练 验证 测试窗','最佳轮','阈值','验证加权正确率','验证极差','验证通过',*ZH,'固定0.5准确率','固定0.5 F1','判阳比例','单类或近常数'],folds),
        ('逐人结果',['模型','人员','折','窗口数',*ZH],persons),
        ('独立测试',['折','模型','窗口','人员','原标签','标签','原始分数','验证阈值','判别','固定0.5判别'],output),
        ('零与十子集',['模型','测试窗数',*ZH],extreme),
        ('验证分数',['折','模型','窗口','人员','标签','原始分数','样本权重'],[o for r in results for o in r['valid_output']]),
        ('入选记录',AUDIT,data.audit),('片段质量',INVENTORY,data.inventory),
        ('训练过程',['折','模型','轮次','训练损失','验证损失'],[o for r in results for o in r['history']]),
        ('各折ROC',['模型','折','FPR','TPR','阈值'],roc)])
    return info
