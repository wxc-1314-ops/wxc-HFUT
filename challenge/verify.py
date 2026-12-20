"""Reproducible unit checks and paired controls. No equipment, no people recorded."""
from collections import deque
from pathlib import Path
import numpy as np
import torch
import json
from features import ROOT,RAW,FEATURE,Eye,pulse,Tracker,usable,WINDOW
from model import Attention,fit_scale,transform,Predictor,PILOT
from pipeline import Review
from train import identifier,groups
from report import workbook

def regression():
    # Formula in technical archive MediaPipe-Face.py, dynamic_threshold_mean_std / size 30.
    trace=[.30]*600+[.12]*60
    e=Eye()
    before=[];after=[];comparison=[]
    for i,value in enumerate(trace):
        prior=trace[max(0,i-29):i+1]
        threshold=max(.1,np.mean(prior)-2*np.std(prior)) if len(prior)==30 else .15
        before.append(int(value<threshold))
        ratio,flag=e.step(i/30,value)
        after.append(flag)
        comparison.append([i,i/30,value,threshold,before[-1],e.threshold,flag,ratio])
    a,b=sum(before[-60:]),sum(after[-60:])
    assert a==6 and b==60
    missing=e.step(22,np.nan)
    assert np.isnan(missing).all()
    waveform=[]
    for hr in (54,72,96,120,138):
        t=np.arange(0,120,1/30)
        z=np.sin(2*np.pi*t*hr/60+.18*np.sin(2*np.pi*.22*t)+.05*np.sin(2*np.pi*.1*t))
        rgb=np.c_[t,130+.25*z,110+1.9*z,90+.14*z]
        values,_,_,_=pulse(rgb)
        assert abs(values[0]-hr)<1 and np.isfinite(values).all(),values
        waveform.append([hr,*values,abs(hr-values[0])])
    assert np.isnan(pulse(np.c_[t,np.ones((len(t),3))*100])[0]).all()
    tracker=Tracker()
    for i in range(120):v,_=tracker.push([i/10,.3,.15,0,0,120,90,60])
    v,_=tracker.push([14]+[np.nan]*7)
    assert not tracker.rgb and np.isnan(v).all()
    r=Review()
    assert [r.step(i,p) for i,p in enumerate([.8,.8,None,.8,.8,.8,.1])]==['等待复核','等待复核','不可判定','等待复核','等待复核','模拟一级提醒','低于阈值']
    assert not usable(np.full((WINDOW,10),np.nan))
    torch.manual_seed(42)
    layer=Attention().eval()
    with torch.inference_mode():
        x=torch.randn(2,900,64)
        err=float((layer(x)-layer(x,full=True)).abs().max())
        assert err<1e-5
    x=np.random.default_rng(100).random((2,WINDOW,10))
    s=fit_scale(x)
    assert (transform(x+10,s)==1).all() and s[1].max()<=1
    assert identifier(Path('32_10_1.npz'))==(32,10)
    folds=list(groups(np.arange(1,61),True))
    for _,a1,b1,c1 in folds:
        assert not(set(a1)&set(b1) or set(a1)&set(c1) or set(b1)&set(c1))
    assert sorted(np.concatenate([f[3] for f in folds]))==list(range(1,61))
    summary=dict(old_closed=a,new_closed=b,expected_closed=60,attention_abs_diff=err,
                 synthetic_hr_mae=float(np.mean([r[-1] for r in waveform])),scores_before=4*900*900,scores_after=4*900)
    tables=[('模拟闭眼',['帧','秒','EAR','原阈值','原标记','校准阈值','现标记','现PERCLOS'],comparison),
            ('合成脉搏',['设定HR','估算HR','AVNN','SDNN','RMSSD','LF/HF','绝对偏差'],waveform)]
    before_path=ROOT/'inputs/raw/45_10.npz'
    if before_path.exists() and (FEATURE/'45_10.npz').exists():
        directions=[]
        for key,raw,features in [('首次锁定',before_path,ROOT/'inputs/features/45_10.npz'),
                                 ('四向校正',RAW/'45_10.npz',FEATURE/'45_10.npz')]:
            with np.load(raw) as f:
                obs=f['raw']
                angle=int(f['angle'])
            stored=np.load(features)['x']
            directions.append([key,angle,len(obs),int(np.isfinite(obs[:,1]).sum()),float(np.isfinite(obs[:,1]).mean()),
                               sum(usable(stored[i-WINDOW:i]) for i in range(WINDOW,len(stored)+1,WINDOW))])
        summary['angles']=directions
        tables.append(('同片方向复核',['方法','角度','总帧','有效帧','检出比例','可用窗'],directions))
    if PILOT.is_file():
        ckpt=torch.load(PILOT,map_location='cpu',weights_only=True)
        u,v,w=(set(ckpt[k]) for k in ('train','validation','test'))
        assert not(u&v or u&w or v&w)
        pred=Predictor()
        with np.load(FEATURE/'45_10.npz') as f:
            x=f['x']
        assert any(pred.score(x[i-WINDOW:i]) is not None for i in range(WINDOW,len(x)+1,WINDOW))
        assert pred.score(np.full((WINDOW,10),np.nan)) is None
        summary['weights_verified']=True
    evidence=ROOT/'evidence'
    evidence.mkdir(exist_ok=True)
    workbook(evidence/'paired.xlsx',tables)
    (evidence/'checks.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    print('PASS')
if __name__=='__main__':regression()
