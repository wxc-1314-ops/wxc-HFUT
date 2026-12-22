"""Video-level provenance, physical-time windows and person-disjoint protocols."""
from dataclasses import dataclass
from pathlib import Path
import re
import json
import numpy as np
from features import INDEX,WINDOW,FS,FEATURE,RAW,VERSION,quality,feature_version,raw_id

LEVELS=('0','5','10','10_1','10_2')
AUDIT=['窗口','人员','原始标签','二分类','起始秒（不含）','截止秒','入选','说明','行为覆盖','HR覆盖',
       '间期覆盖','LF/HF覆盖','完整十维占比','最后来源帧时间 s']


def identifier(p):
    match=re.fullmatch(r'(\d{2})_(0|5|10(?:_[12])?)',p.stem)
    if match is None or not 1<=int(match[1])<=60:
        raise ValueError(f'不是可识别的 UTA 片段 {p}')
    return int(match[1]),int(match[2].split('_')[0])



def manifest(list_name='original53'):
    allowed={'original53','unseen19','train18','all113','additional60'}
    if list_name not in allowed:raise ValueError('未知清单')
    names=(INDEX/(list_name+'.txt')).read_text('utf8').splitlines()
    if not names or len(set(names))!=len(names):raise ValueError('无效清单')
    result=[]
    for key in names:
        if '/' in key or chr(92) in key:raise ValueError('无效视频名')
        p=FEATURE/(key+'.npz')
        identifier(p)
        result.append(p)
    return result

@dataclass
class Samples:
    x:np.ndarray
    q:np.ndarray
    y:np.ndarray
    ids:np.ndarray
    levels:np.ndarray
    names:np.ndarray
    audit:list
    inventory:list
    fingerprints:dict


def read(files,raw=RAW):
    data,labels,subjects,levels,names,audit,inventory=[],[],[],[],[],[],[]
    conf=[]
    from vision import extraction_id
    expected_extraction=extraction_id()
    sig=feature_version()
    seen=set()
    fingerprints={}
    for path in files:
        who,level=identifier(path)
        file_hash=raw_id(path)
        with np.load(raw/path.name,allow_pickle=False) as observed:
            if 'extraction' not in observed or str(observed['extraction'])!=expected_extraction:
                raise ValueError(f'原始缓存已过期，请运行 extract.py {path.name}')
        with np.load(path,allow_pickle=False) as f:
            if str(f['version'])!=VERSION or str(f['signature'])!=sig or str(f['raw_hash'])!=raw_id(raw/path.name):
                raise ValueError(f'特征缓存过期，先执行 features.py 重新计算 {path.name}')
            sha=str(f['sha256'])
            if sha in seen:raise ValueError('视频内容重复 '+path.name)
            seen.add(sha)
            ticks,x,seg,used,q=(f[j] for j in ['k','x','segment','used','q'])
            if q.shape!=x.shape or not np.isfinite(q).all() or (q<0).any() or (q>1).any():raise ValueError('置信度损坏')
            nframes,duration,angle,rejected=(f[j].item() for j in ['frames','duration','angle','pose_rejected'])
        if (x.shape!=(len(ticks),10) or used.shape!=ticks.shape or seg.shape!=ticks.shape
                or not np.all(np.diff(ticks)>0) or not np.isfinite(used).all() or not np.all(used<=ticks/FS+1e-8)):
            raise ValueError('时间轴损坏 '+path.name)
        if file_hash!=raw_id(path):raise ValueError('读取时缓存有变动')
        fingerprints[path.name]=file_hash
        total=accepted=0
        for end in range(WINDOW,int(ticks[-1])+1,WINDOW):
            start=end-WINDOW
            i,j=np.searchsorted(ticks,[start+1,end+1])
            a=x[i:j]
            ok=len(a)==WINDOW and seg[i]==seg[j-1]
            reason=quality(a) if ok else '采集曾中断'
            valid=np.isfinite(a)
            coverage=([valid[:,:5].all(1).sum()/WINDOW,valid[:,5].sum()/WINDOW,
                       valid[:,6:9].all(1).sum()/WINDOW,valid[:,9].sum()/WINDOW,valid.all(1).sum()/WINDOW])
            key=path.stem+f'@{end//FS:05d}'
            total+=1
            label=int(level==10)
            audit.append([key,who,level,label,start/FS,end/FS,reason=='有效',reason,
                          *coverage,float(used[j-1]) if j>i else None])
            if reason=='有效':
                accepted+=1
                data.append(a)
                conf.append(q[i:j])
                labels.append(label)
                subjects.append(who)
                levels.append(level)
                names.append(key)
        inventory.append([path.stem,who,level,nframes,duration,angle,rejected,total,accepted,
                          float(np.isfinite(x).all(1).mean()),sha])
    if not data:raise ValueError('没有有效训练窗口，检查输入质量与时长')
    if len(set(names))!=len(names):raise ValueError('窗口重复')
    return Samples(np.stack(data),np.stack(conf),np.array(labels),np.array(subjects),np.array(levels),
                   np.array(names),audit,inventory,fingerprints)



def splits(data,protocol='dev'):
    people=np.unique(data.ids)
    if protocol=='dev':
        # Exactly the V2 subject groups, with three non-overlapping roles.
        expected=sorted({identifier(p)[0] for p in manifest('original53')})
        if people.tolist()!=expected:raise ValueError('开发验证只允许原有18人')
        blocks=list(np.array_split(np.random.default_rng(2026).permutation(people),5))
    elif protocol=='official_subset':
        blocks=[people[(people-1)//12==k] for k in range(5)]
        if any(not len(group) for group in blocks):raise ValueError('官方分组不齐')
    else:raise ValueError(protocol)
    for i,test in enumerate(blocks):
        val=np.sort(blocks[(i+1)%5])
        yield i+1,np.setdiff1d(people,np.r_[test,val]),val,np.sort(test)


def subset(data,rows):
    return Samples(data.x[rows],data.q[rows],data.y[rows],data.ids[rows],data.levels[rows],
                   data.names[rows],data.audit,data.inventory,data.fingerprints)


def indices(data,split):
    _,tr,va,te=split
    if set(tr)&set(va) or set(tr)&set(te) or set(va)&set(te):
        raise ValueError('训练、验证或测试人员重叠')
    rows=[np.flatnonzero(np.isin(data.ids,group)) for group in (tr,va,te)]
    for ids,group in zip(rows,(tr,va,te)):
        if len(set(data.y[ids]))!=2 or set(data.ids[ids])!=set(group):
            raise ValueError(f'分组 {group} 缺少入选人员或某个类别')
    return rows


def balance(data,rows):
    """Half of loss per class, equal per contributing subject, then per source clip."""
    y,ids=data.y[rows],data.ids[rows]
    clips=np.array([s.split('@')[0] for s in data.names[rows]])
    weights=np.zeros(len(rows),dtype=np.float64)
    for label in [0,1]:
        people=np.unique(ids[y==label])
        if not len(people):raise ValueError('缺少类别')
        for person in people:
            where=(y==label)&(ids==person)
            videos=np.unique(clips[where])
            for name in videos:
                matched=where&(clips==name)
                weights[matched]=.5/(len(people)*len(videos)*matched.sum())
    return (weights*len(rows)).astype('float32')
