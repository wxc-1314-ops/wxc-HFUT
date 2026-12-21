"""Factorial diagnostic on identical pixel EAR in the 53 original development videos.
Requires all 119 consecutive EAR observations to be present and uninterrupted.
This removes all warm-up and imputation differences from the comparison.
"""
import json,time
from pathlib import Path
import numpy as np
from features import INDEX,RAW,ROOT,MAX_GAP,read_raw,raw_id

def span_sum(x,n):
    a=np.r_[0.,np.cumsum(x,dtype=np.float64)]
    return a[1:]-a[(np.arange(len(x))+1-n).clip(min=0)]

def threshold(a,n,floor):
    mean=span_sum(a,n)/n
    sd=np.sqrt(np.maximum(0.,span_sum(a*a,n)/n-mean**2))
    p=np.maximum(floor,mean-2*sd)
    below=(a<p-1.e-10)
    return p,below,100*span_sum(below,n)/n

def main():
    files=(INDEX/'original53.txt').read_text('utf8').splitlines()
    assert len(files)==53
    groups=[(30,.10),(30,.15),(60,.10),(60,.15)]
    names=['n30_f10','n30_f15','n60_f10','n60_f15']
    pairs=[(0,1),(2,3),(0,2),(1,3),(0,3)]
    acc=[]
    audits={}
    fps=[]
    for tag in files:
        file=RAW/(tag+'.npz')
        raw,_,sha=read_raw(file)
        t,x=raw[:,0].astype(float),raw[:,1].astype(float)
        obs=np.isfinite(x)&(x>0)
        valid=(span_sum(obs,119)==119)&(span_sum(np.r_[0,np.diff(t)>MAX_GAP],118)==0)
        x=np.where(obs,x,0.)
        data=[np.stack(threshold(x,n,f),-1)for n,f in groups]
        points=np.stack(data,axis=1)[valid]
        acc.append(points)
        fps.append(float((len(t)-1)/(t[-1]-t[0])))
        audits[tag]=dict(frames=len(x),valid=int(valid.sum()),source=sha,
                         mean_perclos=points[...,2].mean(0).tolist(),
                         closed=points[...,1].sum(0).astype(int).tolist())
    v=np.concatenate(acc)
    out=dict(inputs=audits,n=int(len(v)),fps_min_median_max=np.percentile(fps,[0,50,100]).tolist(),levels={},pairs={})
    for i,name in enumerate(names):
        o=dict(mean_perclos_percent=float(v[:,i,2].mean()),fraction_at_floor=float((v[:,i,0]==groups[i][1]).mean()),
               closed=int(v[:,i,1].sum()))
        out['levels'][name]=o
        print(name,len(v),o)
    for i,j in pairs:
        d=np.abs(v[:,i,2]-v[:,j,2])
        k=names[i]+'__'+names[j]
        o=out['pairs'][k]=dict(different_call=int((v[:,i,1]!=v[:,j,1]).sum()),
               different_pct=int((d>1.e-7).sum()),absolute_difference_pp=float(d.mean()))
        print(k,o)
    # Sanity check against direct sliding calculations on an independent trace.
    a=np.abs(np.random.default_rng(2026).normal(.25,.06,350))
    for n,f in groups:
        p,y,r=threshold(a,n,f)
        for i in range(119,len(a)):
            z=a[i+1-n:i+1]
            assert abs(p[i]-max(f,z.mean()-2*z.std()))<1.e-10
            assert abs(r[i]-100*y[i+1-n:i+1].mean())<1.e-10
    dest=ROOT/'checks/thresholds.json'
    tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(out,ensure_ascii=False,indent=1,allow_nan=False),encoding='utf8')
    tmp.replace(dest)
    print('PASS 2x2 comparison')
if __name__=='__main__':main()
