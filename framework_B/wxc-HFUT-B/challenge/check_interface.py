"""Synthetic interface regression only. No camera connection or device command.
Temporary numbers and model weights are never deployed and are cleaned on exit.
"""
import tempfile,threading,json,time
from pathlib import Path
from unittest.mock import patch
from dataclasses import asdict
import numpy as np
import torch
from openpyxl import load_workbook
import pipeline
from pipeline import Wrist,compare,Review
from session_log import SessionLog,TABLES
from recover import recover
from model import Fatigue,signature,Settings,Predictor
from features import FS,ROOT,raw_id
from train import save,reset

def fake_model(target):
    reset(71)
    cfg=Settings(width=32,block=15,events=1.5)
    net=Fatigue(cfg)
    scale=torch.tensor([[0.]*10,[.25]*10,[1.]*10],dtype=torch.float32)
    with torch.no_grad():
        net.fc[-1].bias.fill_(1.)
    state=dict(**signature(),weights=net.state_dict(),scale=scale,settings=asdict(cfg),
               mode='fusion',threshold=.5,tag='synthetic-only',note='临时合成测试',validation_ok=False)
    torch.save(state,target)

def rows(path,sheet=0):
    book=load_workbook(path,read_only=True,data_only=True)
    try:
        return [list(r) for r in book.worksheets[sheet].values]
    finally:book.close()

def test_pipeline(folder):
    model=folder/'synthetic.pt'
    fake_model(model)
    size=15*123+2
    def source(src,stop,show,rotation):
        for i in range(size):
            t=i/FS
            row=np.array([t,.28,.06,2.,3.,np.nan,np.nan,np.nan,3200.,.32,.3])
            if i==1050:row[1:5]=np.nan
            yield row,None,time.perf_counter(),0,size,None
    def stub(*args):
        raise AssertionError('unexpected wrist call')
    wrist=Wrist()
    wrist.window=stub
    with patch.object(pipeline,'source_items',source):
        dst,summary=pipeline.run('unused.mp4',model=model,output=folder,wrist=wrist)
        partial,info=pipeline.run('unused.mp4',model=model,output=folder,wrist=wrist,limit=100)
        extracted,em=pipeline.run('unused.mp4',model=None,output=folder)
    assert all(s['sent']==0 and not s['simulation'] for s in [summary,info,em])
    assert summary['behavior_windows']==summary['predictions']>0 and not summary['dual_windows']
    assert summary['final_score'] is None and summary['last_score'] is not None
    assert info['limited'] and info['predictions']==0 and info['final_score'] is None
    assert em['predictions']==0 and em['last_score'] is None
    assert not (dst/'pending.sqlite3').exists()
    m=rows(dst/'fusion.xlsx')
    assert len(m)==size+1 and m[1051][2:12]==[None]*10
    assert len(rows(dst/'behavior.xlsx'))==len(rows(dst/'physiology.xlsx'))==len(m)
    p=rows(dst/'prediction.xlsx')
    assert len(p)==1+summary['opportunities'] and len(p[0])==21
    valid=[r for r in p[1:]if r[2] is not None]
    assert len(valid)==summary['predictions']
    assert all(len(r)==21 and r[12]==int(r[2]>=.5) and r[13]=='仅行为可用' and r[15]==0
               and all(r[8]<v<=r[1] for v in r[17:21]) for r in valid)
    assert any(r[2] is None and r[1]==70 for r in p[1:])
    assert all(r[5]==0 for r in rows(dst/'bluetooth_log.xlsx')[1:])
    assert rows(dst/'prediction.xlsx',2)[1][2] is None
    return dict(frames=len(m)-1,behavior_windows=len(valid),skipped=summary['opportunities']-len(valid),
                last_score_time=summary['last_score_s'],last_frame=summary['final_label'],sent=summary['sent'])

def test_recover(folder):
    src=folder/'partial'
    src.mkdir()
    log=SessionLog(src)
    log.remember(dict(mode='相机',sent=0,note='测试',threshold=.5))
    for n in range(1,8):
        log.add('frames',[n,n/15,*([.1]*14),'信号测试',1.,2.,None,0,.29,0.,0.])
    log.close(False)
    h1=raw_id(log.path)
    result,summary=recover(src,folder)
    assert raw_id(log.path)==h1
    assert summary['frames']==7 and summary['sent']==0 and summary['truncated']
    assert (result/'prediction.xlsx').is_file() and len(rows(result/'fusion.xlsx'))==8
    return dict(recovered=summary['frames'],source_unchanged=True)

def test_wrist():
    w=Wrist()
    fs=50
    n=10
    origin=1000
    end=origin+320
    for i in range(int(320*fs/n)):
        t=(i*n+np.arange(1,n+1))/fs
        x=np.sin(2*np.pi*1.25*t)
        line=f'{origin+t[-1]} {fs} {(i+1)*n} {n} '+' '.join(f'{v:.9f} 0' for v in x)
        w.feed(line)
    values=w.window(end,300)
    assert abs(values[0]-75)<.25
    assert abs(w.window(end,30)[0]-75)<.25 and w.window(end+4,30)[0] is None
    class State:
        p=[75.,800.,0.,0.,1.]
        last_lf=320
        span=300.
    current=compare(w,end,320,State(),0)
    old=compare(w,end,321,State(),0)
    assert current[3]==300 and old[3] is None and old[8] is None and old[13] is None
    w.feed(f'{end+2} 50 16001 1 100 0')
    assert len(w.batches)==1 and w.window(end+2,30)[0] is None
    return dict(samples=16000,sine_300s_bpm=values[0],target_bpm=75,stale_pair_hidden=True,
                reset_on_gap=True,source='synthetic numeric packets, no hardware')

def main():
    torch.set_num_threads(1)
    (ROOT/'checks').mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=ROOT/'checks')as tmp:
        path=Path(tmp)
        result={}
        for name,fn,args in [('interface',test_pipeline,(path,)),('recovery',test_recover,(path,)),('wrist',test_wrist,())]:
            result[name]=fn(*args)
            print('PASS',name,result[name],flush=True)
        save(ROOT/'checks/interface.json',result)
if __name__=='__main__':main()
