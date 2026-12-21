"""Audit the two real replay routes against the locked holdout scores.
The GUI reads an untouched observation cache. The video job decodes the USB MP4.
Both Excel series must use the same source timeline and model. Nothing is edited.
"""
import argparse,sys,time,json,hashlib,itertools,zipfile
from pathlib import Path
import numpy as np
from openpyxl import load_workbook
from features import NAMES,ROOT,BASE,raw_id
def load(p):return json.loads(p.read_text(encoding='utf8'))
def save(p,v):
    tmp=p.with_suffix('.part')
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=1,allow_nan=False),encoding='utf8')
    tmp.replace(p)

def rows(folder,name,sheet=0):
    p=folder/(name+'.xlsx')
    with zipfile.ZipFile(p,'r') as f:
        if f.testzip() is not None:raise ValueError('工作簿 CRC 异常')
    w=load_workbook(p,read_only=True,data_only=True)
    try:
        it=w.worksheets[sheet].iter_rows(values_only=True)
        header=next(it)
        yield header
        for row in it:
            if len(row)>len(header):raise ValueError('表格列数超出标题')
            yield row+(None,)*(len(header)-len(row))
    finally:w.close()

def as_num(table):
    return np.asarray(table,dtype=float)

def close(a,b,eps=1.e-6):
    a,b=as_num(a),as_num(b)
    if a.shape!=b.shape or not (np.isnan(a)==np.isnan(b)).all():raise AssertionError('缺失模式变化')
    d=np.abs(np.nan_to_num(a)-np.nan_to_num(b))
    if d.max()>eps:raise AssertionError(f'最大偏差 {d.max()}')
    return float(d.max())

def check(folder,tag,held,model_hash):
    meta=load(folder/'summary.json')
    assert meta['frames']==meta['total']>0 and not any(meta[k]for k in ['stopped','truncated','limited','sent'])
    assert meta['model_sha256']==model_hash
    assert not (folder/'pending.sqlite3').exists()
    export={p.name:raw_id(p)for p in sorted(folder.glob('*.xlsx'))}
    assert len(export)==6
    p=rows(folder,'prediction')
    header=next(p)
    assert len(header)==21
    pred=list(p)
    assert len(pred)==meta['opportunities']and sum(r[2]is not None for r in pred)==meta['predictions']
    assert all(r[0]<=meta['frames'] and r[8]+60==r[1] and r[11]<=r[1]+1.e-6 for r in pred)
    assert all((r[12]==int(r[2]>=meta['threshold']) and 0<r[16]<=meta['step_count'] and
            all(r[8]<h<=r[1]for h in r[-4:])) if r[2]!=None else r[12]==None for r in pred)
    assert all(r[5]==0 and r[7]==0 for r in pred)
    last=list(rows(folder,'prediction',2))
    assert last[1][2]==meta['final_score'] or (last[1][2]is not None and abs(last[1][2]-meta['final_score'])<1.e-6)
    if meta['last_score_s']!=meta['seconds'] and pred[-1][0]!=meta['frames']:
        assert meta['final_score']is None
    assert last[2][1]==meta['last_score_s'] and abs(last[2][2]-meta['last_score'])<1.e-6
    subset={tag+'@%05d'%r[1]:r[2]for r in pred if r[1]%60==0 and r[2]is not None}
    targets={r['key']:r['p']for r in held if r['key'].startswith(tag+'@')}
    assert len(subset)and subset.keys()==targets.keys()
    error=close([targets[k]for k in subset],list(subset.values()),2.e-5)
    frames=rows(folder,'fusion')
    assert list(next(frames)[2:12])==NAMES
    behavior=rows(folder,'behavior')
    physiology=rows(folder,'physiology')
    assert list(next(behavior)[2:7])==NAMES[:5]
    assert list(next(physiology)[2:7])==NAMES[5:]
    latency=rows(folder,'performance',1)
    next(latency)
    t=-1.
    ms=[]
    allrows=[]
    for i,(f,b,c,l) in enumerate(itertools.zip_longest(frames,behavior,physiology,latency),1):
        assert f[0]==i and f[1]>t and f[:2]==b[:2]==c[:2]==l[:2] and l[3]>=0
        assert f[2:7]==b[2:7]and f[7:12]==c[2:7] and f[12:14]==b[7:9]
        assert f[14:17]==c[7:10]
        allrows.append(f[:16])
        ms.append(l[3])
        t=f[1]
    assert i==meta['frames']and abs(t-meta['seconds'])<1.e-5
    assert abs(np.percentile(ms,95)-meta['step_ms_p95'])<1.e-5
    logs=list(rows(folder,'bluetooth_log'))[1:]
    assert len(logs)==len(pred) and all(r[5]==0 and r[6]==0 for r in logs)
    return dict(folder=folder.relative_to(BASE).as_posix(),tag=tag,summary=meta,
                files=export,rows=len(allrows),predictions=len(pred),matched=len(subset),
                p95_ms=float(np.percentile(ms,95)),over_100_ms=sum(v>100 for v in ms),
                reference_max_abs=error,ble_sent=0),pred,as_num(allrows)

def test(a):
    study=a.study.resolve()
    info=load(study/'sources.json')
    assert a.key in info['unseen']
    truth=load(study/'b.json')['results']['main/2026']
    model=ROOT/'models/active/fusion.pt'
    assert raw_id(model)==raw_id(ROOT/'frozen/2026/main.pt')
    results=[]
    for path in [a.gui,a.video]:
        print('Checking',path,flush=True)
        results.append(check(path.resolve(),a.key,truth,raw_id(model)))
    (x,xp,xf),(y,yp,yf)=results
    assert x['summary']['mode']=='特征回放' and y['summary']['mode']=='视频解码'
    assert len(xp)==len(yp)
    assert [r[0:2]for r in xp]==[r[0:2]for r in yp]
    d=close([r[2] for r in xp],[r[2]for r in yp],2.e-5)
    assert [r[12]for r in xp]==[r[12]for r in yp]
    diff=np.abs(xf-yf)
    count=int(np.count_nonzero(np.isnan(xf)!=np.isnan(yf)))
    means=[float(np.nanmean(z))if np.isfinite(z).any() else None for z in diff.T]
    result=dict(gui=x,video=y,score_error=d,same_decisions=True,missing_changes=count,
                mean_abs_differences=dict(zip(['frame','time',*NAMES,'flag','threshold','ratio','span'],means)))
    save(study/'replay_check.json',result)
    print('PASS',len(xf),'frames',len(xp),'windows',d,'test error',y['reference_max_abs'],'missing changes',count)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--study',required=True,type=Path)
    ap.add_argument('--gui',required=True,type=Path)
    ap.add_argument('--video',required=True,type=Path)
    ap.add_argument('--key',required=True)
    test(ap.parse_args())
