"""Input diagnostics. Analytic periodic colour tests are not wrist/ECG data.
No software is trained here. Only development recordings are read.
"""
from pathlib import Path
import argparse,json
import numpy as np
from scipy.signal import lombscargle
from features import pulse,FS,NAMES,ROOT,MAX_GAP,feature_version,raw_id
from dataset import manifest,read

def synth(t,hr,variable=False):
    # Pulse phase in cycles. The ideal maxima are sin(2pi*x)=1 at x=n+.25.
    phase=hr*t/60.
    if variable:
        for hz,amp in [(.10,.035),(.25,.017)]:
            phase=phase+amp*np.sin(2*np.pi*hz*t)/(2*np.pi*hz)
    return phase
def profile(rate,hr=78,variable=False,kind='clean',duration=300.,engine=pulse):
    rng=np.random.default_rng(20261221)
    n=int(rate*duration)
    t=np.r_[0,np.cumsum(rng.uniform(.88,1.12,n)/rate)]
    t*=duration/t[-1]
    c=np.sin(2*np.pi*synth(t,hr,variable))
    rgb=np.tile(np.array([145.,106.,92.]),(len(t),1))
    if kind!='flat':rgb[:,1]+=.75*c
    if kind=='common':
        rgb*=(1.+.018*np.sin(2*np.pi*.87*t))[:,None]
    if kind=='chromatic':
        rgb[:,1]+=2.4*np.sin(2*np.pi*1.65*t)
    values,snr,span,flag=engine(np.column_stack([t,rgb]))
    as_floats=lambda r:[float(x) if np.isfinite(x)else None for x in r]
    ref=[hr,60000/hr,0.,0.,np.nan]
    if variable:
        tt=np.arange(0,duration+.0002,.0005)
        phase=synth(tt,hr,True)
        peaks=np.interp(np.arange(.25,phase[-1],1.),phase,tt)
        d=1000*np.diff(peaks)
        last=d[peaks[:-1]>=duration-30]
        hz=np.arange(.04,.401,.005)
        power=lombscargle(peaks[1:],d-d.mean(),2*np.pi*hz)
        low=np.round(hz,4)<.15
        ref=[hr,last.mean(),last.std(ddof=1),np.sqrt(np.mean(np.diff(last)**2)),
             power[low].sum()/power[~low].sum()]
    if kind=='flat':assert not np.isfinite(values).any()
    if kind in ('clean','common'):
        assert abs(values[0]-hr)<1. and abs(values[1]-ref[1])<15.
    return dict(rate=rate,tone=hr,variable=variable,kind=kind,peak_reference=as_floats(ref),
        estimate=as_floats(values),spectrum=float(snr),span=float(span),flag=flag)
def vector(vals):
    vals=np.array(vals,dtype=float)
    vals=vals[np.isfinite(vals)]
    if not len(vals):return dict(n=0)
    return dict(n=len(vals),median=float(np.median(vals)),q5=float(np.percentile(vals,5)),q95=float(np.percentile(vals,95)))
def development():
    d=read(manifest('original53'))
    assert len(np.unique(d.ids))==18
    assert len(d.names)==530
    obs={}
    for i,name in enumerate(NAMES):
        x=d.x[:,:,i]
        q=d.q[:,:,i]
        mask=np.isfinite(x)&(q>0)
        obs[name]=dict(summary=vector(x),available=float(np.isfinite(x).mean()),eligible=float(mask.mean()),
                 mean_gate=float(np.where(mask,q,0.).mean()),windows_half=int((mask.mean(1)>=.5).sum()),
                 windows_none=int((~mask.any(1)).sum()))
    stats={}
    for level in [0,5,10]:
        rows=d.levels==level
        group=d.x[rows]
        hr=group[:,:,5]
        finite=np.isfinite(hr)
        diff=np.diff(hr,axis=1)
        changing=diff[np.isfinite(diff)&(diff!=0)]
        avnn=group[:,:,6]
        dev=hr-60000/avnn
        stats[level]=dict(n=int(rows.sum()),hr=vector(hr),hr_avnn_abs=vector(abs(dev)),
             near_margin=float(((hr[finite]<47)|(hr[finite]>145)).mean()),
             updated=vector(abs(changing)),jump_20_rate_among_changes=float((abs(changing)>20.).mean()))
    return dict(input_sha=d.fingerprints,obs=obs,levels=stats,
      note='Each grid position is a sample, not an independent participant. A finite value may be held between updates. A change is a nonzero adjacent finite HR difference. Agreement with AVNN is checked by the algorithm by design, not external validation.')
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=ROOT/'checks'/'pulse_signals.json')
    args=p.parse_args()
    results=[profile(fps,hr,False,scenario) for fps in [12,23.976,29.97] for hr in [54,72,90,120,138] for scenario in ('clean','common')]
    mod=[profile(fps,78,True)for fps in (12,23.976,29.97)]
    errors=[abs(r['tone']-r['estimate'][0]) for r in results]
    stress=[profile(23.976,78,False,s)for s in ['flat','chromatic']]
    d=development()
    info=dict(signature=feature_version(),script=raw_id(Path(__file__)),
          synthetic=results,modulated=mod,stress=stress,development=d,max_clean_hr_error=max(errors),
          note='Mathematical tests on analytic colour sequences only; not an estimate of real-world HR accuracy or clinical HRV.')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(info,allow_nan=False,ensure_ascii=False,indent=2),encoding='utf8')
    print('PASS',len(results),'tone cases max error',max(errors),'modulated',mod[1]['estimate'],'interference',stress[1]['estimate'])
    for name in NAMES:print(name,'observed / weighted / missing windows',*(round(d['obs'][name][k],4)for k in ('available','mean_gate','windows_none')))
if __name__=='__main__':main()
