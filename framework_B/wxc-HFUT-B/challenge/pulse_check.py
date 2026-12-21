"""Validate POS timing and rejection behaviour without touching clinical data."""
from pathlib import Path
from functools import partial
import numpy as np
import json
from scipy.signal import lombscargle,sosfiltfilt
from pulse_refined import pulse_refined,pos_precise,BAND,NS,EDGE
from signal_tests import profile,synth
from features import ROOT,pulse,raw_id

def overlap_math():
    rng=np.random.default_rng(302)
    t=np.arange(0,625)/30
    v=rng.normal(size=(len(t),3))*.25+np.array([140,105,90])
    y=np.zeros(len(v));c=np.zeros(len(v))
    for j in range(len(v)-NS+1):
        rgb=v[j:j+NS];n=rgb/rgb.mean(0)
        s=n[:,1]-n[:,2]
        b=n[:,1]+n[:,2]-2*n[:,0]
        h=s+s.std()/max(b.std(),1.e-9)*b
        y[j:j+NS]+=h-h.mean();c[j:j+NS]+=1
    err=np.max(abs(sosfiltfilt(BAND,y*NS/c)-pos_precise(v)))
    assert err<1.e-8
    return float(err)
def ideal(hr,left,right):
    # Reference from the analytic input, restricted to each method's actual span.
    t=np.arange(0,300.0005,.0005)
    x=synth(t,hr,True)
    maxima=np.interp(np.arange(.25,x[-1],1.),x,t)
    m=maxima[(maxima>left)&(maxima<right)]
    d=np.diff(m)*1000
    recent=d[m[:-1]>=right-30]
    hz=np.arange(.04,.401,.005)
    p=lombscargle(m[1:],d-d.mean(),2*np.pi*hz)
    lf=np.round(hz,4)<.15
    return [hr,float(recent.mean()),float(recent.std(ddof=1)),float(np.mean(np.diff(recent)**2)**.5),float(p[lf].sum()/p[~lf].sum())]
def trial(hz_list,rates):
    pairs=[]
    for fps in rates:
        for hr in hz_list:
            for kind,variable in [('clean',False),('common',False),('clean',True)]:
                pair=dict(rate=fps,tone=hr,kind='modulated'if variable else kind)
                for key,method,margin in [('base',pulse,0),('refined',pulse_refined,EDGE)]:
                    ex=profile(fps,hr,variable,kind,engine=method)
                    ref=ideal(hr,margin,300-margin) if variable else ex['peak_reference']
                    err=[abs(x-y) if x is not None and y is not None else None for x,y in zip(ex['estimate'],ref)]
                    pair[key]=dict(est=ex['estimate'],ref=ref,error=err,flag=ex['flag'])
                pairs.append(pair)
    stats={}
    for scen in ('clean','common','modulated'):
        group=[row for row in pairs if row['kind']==scen]
        stats[scen]={}
        for key in ('base','refined'):
            errors=np.asarray([row[key]['error']for row in group],float)
            cols=5 if scen=='modulated' else 4
            stats[scen][key]=dict(n=len(group),estimates=[sum(item[key]['est'][i]!=None for item in group)for i in range(5)],
              mae=np.nanmean(errors[:,:cols],axis=0).tolist(),maximum=np.nanmax(errors[:,:cols],axis=0).tolist())
    return dict(trials=pairs,stats=stats)
def counterexample():
    # A single artificial modulation has the same input waveform as a perfectly
    # periodic colour signal from a pulse. Its source is deliberately not knowable.
    t=np.arange(0,180,1/25)
    a=np.stack([t,140+0*t,105+np.sin(2*np.pi*1.4*t),90+0*t],1)
    y=pulse_refined(a)
    interrupted=a.copy();interrupted[len(t)//2:,0]+=1.
    assert not np.isfinite(pulse_refined(interrupted)[0]).any()
    return dict(single_light_signal_hr=float(y[0][0]),source='synthetic light only',gap_rejected=True)
def tests():
    out={'hashes':{p:raw_id(Path(__file__).with_name(p)) for p in ('features.py','signal_tests.py','pulse_refined.py','pulse_check.py')}}
    out['max_equivalence_error']=overlap_math()
    out['replicate']=trial([54,72,90,120,138],[12,23.976,29.97])
    out['extra']=trial([64.3,84.1,108.7,131.3],[11.4,19.85,26.4,30.])
    out['edge_controls']=counterexample()
    out['stress']={k:profile(23.976,78,False,'chromatic',engine=fn) for k,fn in [('base',pulse),('no_guard',partial(pulse_refined,guard=False)),('refined',pulse_refined)]}
    assert out['stress']['refined']['estimate'][0]is None
    assert out['stress']['base']['estimate'][0]>90
    for which in ('replicate','extra'):
        st=out[which]['stats']
        assert st['clean']['refined']['estimates'][4]==0
        assert st['clean']['refined']['maximum'][3]<1.
        assert st['clean']['refined']['mae'][3]<st['clean']['base']['mae'][3]
        for sc in ('clean','common','modulated'):
            print(which,sc,*[np.round(st[sc][k]['mae'],4)for k in ('base','refined')],flush=True)
    out['disclaimer']='Analytic signal tests only. No real reference for HR/PRV. The extra grid is a numerical robustness check, not validation on people.'
    target=ROOT/'checks'/'timing_control.json'
    target.write_text(json.dumps(out,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8')
    print('PASS',out['max_equivalence_error'],out['edge_controls'],flush=True)

if __name__=='__main__':tests()
