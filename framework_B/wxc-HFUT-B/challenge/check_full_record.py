"""End-to-end checks of temporal participation, endpoint handling and read-only recovery."""
import argparse
import time,json,math,threading,sqlite3
from contextlib import closing
from dataclasses import asdict,replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
import torch
import pipeline as p
from features import ROOT,WINDOW,FS,raw_id,Timeline,quality
from check_interface import rows,fake_model
from session_log import SessionLog
from recover import recover
from full_record import EndBuffer,normalized,cover


def frames(t,missing=False):
    near=t<14 or 32<=t<41
    return np.array([t,.27+.02*np.sin(t/5) if near else .26,.12+.04*np.cos(t),
        4.*np.sin(t),.5,np.nan,np.nan,np.nan,1000.,.2,.3]) if not missing else np.array([t,*[np.nan]*7,0.,.2,.3])


def test_buffer():
    # Independent prior-frame lookup at irregular timestamps, with known input.
    cnt=0
    for hz in [14.997,15,23.976,29.97,30,59.94,60.1]:
        b=EndBuffer()
        tt=np.arange(0,69.723,1/hz)
        for t in tt:b.push((float(t),[t]*10,100,[1.]*10))
        end=tt[-1];x,q=b.window(end)
        assert x.shape==q.shape==(900,10)
        for j,v in enumerate(x[:,0]):
            at=end-60+(j+1)/15.
            i=np.flatnonzero(tt<=at+1.e-9)[-1]
            assert np.float32(tt[i])==v
            cnt+=1
        assert x[-1,0]==np.float32(end)and q.min()==1
        b.push((float(end+.03),[0.]*10,101,[1.]*10))
        assert b.window(end+.03)is None
    assert cover([])==0.
    assert abs(cover([60.,62.,200.,205.,207.2])-129.2)<1.e-8
    # An all-last vector where four queries should participate cannot be accepted.
    for bad in [[0,0,0,1],[.25]*3+[.1],[.25]*3+[np.nan],[-1,1,.5,.5]]:
        try:normalized(dict(bins=4,query=bad),4)
        except ValueError:pass
        else:raise AssertionError('invalid query mass passed')
    return cnt


def session(td,mode):
    # The real model and real continuous processing on a known time axis.
    n={'short':701,'exact':1801,'long':1871,'early':1871,'limit':1871,
       'lost':1871,'brief':1871,'gap':1871,'bad':1871,'feature':1871,'one':1802,'prefix':1894}[mode]
    total=n+1 if mode=='early'else n
    seen=[]
    def source(*a,**kwargs):
        for j in range(n):
            missing=(mode=='lost' and j>=n-4)or(mode=='gap'and 1853<=j<1869)or(mode=='brief'and 1861<=j<1869)
            row=frames(j/30.,missing)
            if mode=='bad'and j==1860:row[1:8]=np.nan
            seen.append([float(row[0]),*map(float,row[1:5])])
            yield row,None,time.perf_counter(),0,total,None
    file=td/'model.pt'
    with patch.object(p,'source_items',source):
        dst,s=p.run('controlled.mp4',model=None if mode=='feature'else file,limit=1869 if mode=='limit'else 0,output=td)
    assert len(seen)==s['frames']==(1869 if mode=='limit'else n)and s['sent']==0
    fn=dst/'prediction.xlsx'
    results=rows(fn)[1:]
    marks=rows(fn,5)[1:]
    header=dict((r[0],r[1])for r in rows(fn,3)[1:])
    assert header['处理帧数']==s['frames']
    assert len(results)==s['opportunities']
    trace=json.loads((dst/'score_trace.json').read_text(encoding='utf8'))
    assert len(trace)==len(results)
    good=[r for r in results if r[2]is not None]
    if mode=='short':
        assert not good and not marks and s['regular_mean']is None
    if mode=='exact':
        assert s['end_check']=='regular'and len(marks)==1
        assert s['regular_mean']==s['end_p']==s['last_score'] and s['inclusive_covered_s']==60.
    if mode in ('long','one','prefix','bad'):
        assert s['end_check']=='extra' and s['end_p']is not None and s['seconds']==s['end_at_s']==seen[-1][0]
        assert len(marks)==len(good)+1 and marks[-1][0]=='片尾附加'
        assert s['final_score']is None and abs(s['uncovered_s'])<1.e-7
        assert s['regular_last_t']<s['seconds'] and s['regular_covered_s']<s['inclusive_covered_s']
        assert abs(s['regular_mean']-np.mean([a[2]for a in good]))<1.e-6
        if mode=='one':assert len(good)==1
        if mode=='bad':assert results[-1][2]is None
        # Independently re-run every frame then directly gather the 900 endpoint rows.
        timeline=Timeline();orig=[]
        for q in range(n):
            r=frames(q/30.)
            if mode=='bad'and q==1860:r[1:8]=np.nan
            timeline.advance(r);orig.append(timeline.previous)
        x=np.array([t[1]for t in orig[-1799::2]],np.float32)
        conf=np.array([t[3]for t in orig[-1799::2]],np.float32)
        net,_=p.load_model(file)
        assert len(x)==900 and abs(net.inspect(x,conf)['p']-s['end_p'])<1.e-6
    if mode=='brief':
        # 0.3 seconds is below MAX_GAP. Retain masked data and keep coverage checks.
        assert s['end_check']=='extra'and s['end_p'] is not None
    if mode in ('lost','gap','limit','early','feature'):
        assert s['end_p']is None and len(marks)==len(good)
        if mode=='lost':assert s['uncovered_s']>0
        if mode in ('limit','early'):assert s['record_scope']=='已处理段'
    for row in marks:
        assert row[4]==sum(v>0 for v in row[9:])and row[5]==len(row[9:])==60
        assert abs(sum(row[6:9])-1.)<2.e-6
        assert abs(sum(row[9:])-1.)<2.e-6
    assert all(abs(r[1]-j[0])<1.e-7 for r,j in zip(results,trace,strict=True))
    return dict(length=s['seconds'],end=s['end_check'],regular=s['predictions'],windows=results)


def old_session(td):
    src=td/'old';src.mkdir()
    log=SessionLog(src);log.remember(dict(mode='视频解码',sent=0,note='旧格式',threshold=.5))
    for n in range(1,8):log.add('frames',[n,n/15,*([.1]*14),'信号测试',1.,2.,None,0,.29,0.,0.])
    log.db.execute('DROP TABLE queries')
    log.close(False)
    before=raw_id(log.path)
    folder,meta=recover(src,td)
    assert before==raw_id(log.path) and meta['query_logged']==0
    assert meta['record_scope']=='已处理段'and meta['truncated']
    assert len(rows(folder/'prediction.xlsx',5))==1


def run():
    torch.set_num_threads(1)
    cases={}
    results={}
    checked=test_buffer()
    print('grid',checked,flush=True)
    with TemporaryDirectory(dir=ROOT/'checks')as temp:
        td=Path(temp);file=td/'model.pt';fake_model(file)
        packet=torch.load(file,map_location='cpu',weights_only=True)
        for readout in ['last','pre']:
            bad=td/(readout+'.pt');packet['settings']['readout']=readout;torch.save(packet,bad)
            try:p.load_model(bad)
            except ValueError as e:assert '整窗'in str(e)
            else:raise AssertionError('non-timewise weights entered live UI')
        for mode in ('short','exact','one','long','prefix','lost','brief','gap','early','limit','bad','feature'):
            a=session(td,mode)
            results[mode]=a.pop('windows')
            cases[mode]=a;print(mode,a,flush=True)
        for name in ('prefix','early','limit'):
            assert all(x[:6]==y[:6]for x,y in zip(results['long'],results[name],strict=True))
        old_session(td)
    print('PASS held prefix, no last-only checkpoint, old format recovery')
    proof=dict(passed=True,endpoint_grid=checked,source='controlled numeric trajectory, not participant accuracy',cases=cases)
    (ROOT/'checks/session_trace.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2),encoding='utf8')
if __name__=='__main__':run()
