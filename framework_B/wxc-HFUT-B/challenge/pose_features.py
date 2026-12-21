"""Recompute only the behavioral branch for the matched PnP comparison."""
from pathlib import Path
import time,argparse
import numpy as np
import pose_geometry as geo
from features import Tracker,Timeline,WINDOW,quality,RAW,FEATURE,feature_version,read_raw
from pose_geometry import OUT,sha

SIGNALS=OUT/'signals'
ORDER=('base','seed','chin','brow','equation')

class WithoutPulse(Tracker):
    # PPG needs only time, face visibility, and skin RGB. These inputs don't
    # change across templates. Reuse their exact outputs after verifying clocks.
    def _pulse(self,t,r,g,b):
        return [float('nan')]*5

def identity():
    return '|'.join((sha(Path(__file__)),geo.signature(),feature_version()))

def path_for(k):return SIGNALS/(k+'.npz')
def paths(k):
    name=k+'.npz'
    return RAW/name,FEATURE/name,OUT/'angles'/name
def readangles(k):
    old,ten,aux=paths(k)
    h=sha(old)
    raw,_,video=read_raw(old)
    with np.load(aux,allow_pickle=False)as f:
        assert str(f['old'])==h and str(f['sig'])==geo.signature() and str(f['video'])==video
        assert tuple(f['order'])==geo.LAYERS and tuple(f['cols'])==geo.NAMES
        p=f['results'];different=f['mismatch']
        assert p.shape==(len(raw),5,5)
        if len(different):
            # Never mix estimates obtained from two tracking runs at a mismatched instant.
            assert np.allclose(f['replay'][:,0],raw[different,0],atol=1.e-9,rtol=0)
    with np.load(ten,allow_pickle=False)as f:
        assert str(f['raw_hash'])==h and str(f['signature'])==feature_version()
        assert str(f['sha256'])==video
        clock={a:f[a]for a in ('k','segment','used','x','q')}
    return raw,p,clock,different

def angles(raw,p,m):
    z=raw.copy()
    if m!='base':
        i=geo.LAYERS.index('brow'if m=='equation'else m)
        j=1 if m=='equation'else 0
        z[:,3]=p[:,i,j];z[:,4]=p[:,i,2]
        z[p[:,i,3]!=1,3:5]=np.nan
    return z
def branch(raw,clock):
    t=Timeline();t.state=WithoutPulse()
    outputs=[]
    for row in raw:outputs.extend(t.advance(row)[2])
    k,x,seg,used,q=map(np.asarray,zip(*outputs))
    for a,b in zip([k,seg,used],[clock['k'],clock['segment'],clock['used']]):
        assert np.array_equal(a,b)
    q=np.where(np.isfinite(x),q,0.).astype('float32')
    assert np.array_equal(np.isnan(x[:,:2]),np.isnan(clock['x'][:,:2]))
    assert np.array_equal(x[:,:2].astype('float32'),clock['x'][:,:2],equal_nan=True)
    assert np.isnan(x[:,5:]).all()
    return x[:,:5].astype('float32'),q[:,:5],t.state.rejected

def valid(clock,x):
    k=clock['k'];seg=clock['segment'];eligible=[]
    for end in range(WINDOW,int(k[-1])+1,WINDOW):
        lo,hi=np.searchsorted(k,(end-WINDOW+1,end+1))
        ok=hi-lo==WINDOW and seg[lo]==seg[hi-1]
        eligible.append(bool(ok and quality(x[lo:hi])=='有效'))
    return eligible

def build(key):
    paths0=paths(key)
    output=path_for(key)
    ref=[sha(p)for p in paths0]
    verify=identity()
    if output.exists():
        with np.load(output,allow_pickle=False)as f:
            assert str(f['signature'])==verify and list(f['files'])==ref
        print('verified',key,flush=True)
        return
    t=time.monotonic()
    raw,p,clock,mismatch=readangles(key)
    # The controls always start from the very same face and clock.
    # If a face was tracked differently on replay, omit that pose in ALL arms.
    # Check the old branch before applying this symmetric exclusion.
    x,q,rejected=branch(raw,clock)
    assert np.array_equal(x,clock['x'][:,:5],equal_nan=True)
    assert np.array_equal(q,clock['q'][:,:5])
    series=[];gains=[];drops=[];ok=[]
    for name in ORDER:
        if name!='base' or len(mismatch):
            z=angles(raw,p,name)
            z[mismatch,3:5]=np.nan
            x,q,rejected=branch(z,clock)
        series.append(x);gains.append(q);drops.append(rejected)
        ok.append(valid(clock,np.c_[x,clock['x'][:,5:]]))
    assert ref==[sha(p)for p in paths0] and verify==identity()
    SIGNALS.mkdir(exist_ok=True,parents=True)
    tmp=output.with_suffix('.tmp')
    with tmp.open('wb')as f:
        np.savez_compressed(f,x=np.stack(series),q=np.stack(gains),rejected=drops,
            valid=np.array(ok,bool),names=ORDER,signature=verify,files=ref,differences=len(mismatch))
    tmp.replace(output)
    print('DONE',key,'windows',np.sum(ok,axis=1).tolist(),'different frames',len(mismatch),'s',round(time.monotonic()-t,1),flush=True)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--available',action='store_true')
    opts=p.parse_args()
    keys=geo.source_rows()
    missing=[]
    for k in sorted(keys):
        if paths(k)[2].is_file():build(k)
        else:missing.append(k)
    if missing and not opts.available:raise ValueError(missing)
    print('PASS',len(keys)-len(missing),'files. Pending',len(missing),flush=True)
if __name__=='__main__':main()
