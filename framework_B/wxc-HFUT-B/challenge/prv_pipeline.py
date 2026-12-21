"""Isolated optional pulse control for the development cohort only.
Labels are never used when extracting features. The behaviour and master
clock must match the frozen version exactly. Files are isolated by SHA-256.
"""
from pathlib import Path
import numpy as np
from features import (Tracker,Timeline,MAX_GAP,LF_SECONDS,SHORT,FS,NA,RAW,FEATURE,ROOT,
                      read_raw,raw_id,feature_version)
from pulse_refined import pulse_refined,EDGE
from dataset import manifest
import os,sys,hashlib,json,time,argparse

POLICIES={'strict':True,'pair':'pair','off':False}
class RefinedTracker(Tracker):
    def __init__(self,policy='pair'):
        self.policy=policy
        super().__init__()
    def _pulse(self,t,r,g,b):
        if self.rgb and t-self.rgb[-1][0]>MAX_GAP:self.reset_rgb()
        self.updated=False
        if not np.isfinite(r+g+b):return [NA]*5
        if self.rgb:
            old=self.rgb[-1]
            jump=max(abs(r-old[1]),abs(g-old[2]),abs(b-old[3]))
            self.motion=.9*self.motion+.1*jump
        self.rgb.append((t,r,g,b))
        self.recent_rgb.append((t,r,g,b))
        while self.rgb[0][0]<t-LF_SECONDS:self.rgb.popleft()
        while self.recent_rgb[0][0]<t-SHORT:self.recent_rgb.popleft()
        if t-self.last>=1-1e-6:
            refresh=t-self.rgb[0][0]>=90 and t-self.last_lf>=8
            p,q,span,status=pulse_refined(self.rgb if refresh else self.recent_rgb,guard=POLICIES[self.policy])
            if refresh:
                self.lf=p[4]
                self.span=span
                self.last_lf=t
            if np.isfinite(p[1]) and t-self.last_lf<=10 and np.isfinite(self.lf):
                p[4]=self.lf
                status='长窗积累中' if self.span<LF_SECONDS-2*EDGE-1 else '有效'
            if not refresh and not np.isfinite(p[1]) and np.isfinite(p[0]):status='间期不足'
            # Spectral concentration and frequency/beat agreement are signal
            # reliability checks. They are not another learned input or label.
            spectral=min(1.,max(0.,(q-.18)/.42))
            stability=1/(1+(self.motion/5.)**2)
            a=spectral*stability if np.isfinite(p[0]) else 0.
            rr=0.
            if np.isfinite(p[1]):
                agreement=max(0.,1-abs(60000/p[1]-p[0])/15)
                rr=a*agreement
            lf=rr*min(1.,self.span/LF_SECONDS) if np.isfinite(p[4]) else 0.
            self.gain=[a,rr,rr,rr,lf]
            self.p,self.q,self.last,self.updated,self.status=p,q,t,True,status
        return self.p

class RefinedTimeline(Timeline):
    def __init__(self,policy="pair"):
        super().__init__()
        self.state=RefinedTracker(policy)

def revision(policy="pair"):
    sig=[policy,feature_version(),raw_id(Path(__file__)),raw_id(Path(__file__).with_name('pulse_refined.py'))]
    return hashlib.sha256((' '.join(sig)).encode()).hexdigest()

def path_root(policy="pair"):
    return ROOT/'experiments'/'timing'/revision(policy)[:12]

def scoped(entry,policy="pair"):
    dest=path_root(policy)/'inputs'
    return dest/entry.name

def compare(path,policy="pair",as_baseline=False):
    sig=revision(policy)
    requested=raw_id(path)
    src=RAW/path.name
    raw_hash=raw_id(src)
    with np.load(path,allow_pickle=False) as x:
        if str(x['signature'])!=feature_version() or str(x['raw_hash'])!=raw_hash:
            raise ValueError('stale base features')
        k,x0,q0,used,segment,sha=(x[t]for t in ['k','x','q','used','segment','sha256'])
    assert sha.item() and int(k[-1])>0
    dst=scoped(path,policy)
    if dst.is_file() and not as_baseline:
        with np.load(dst,allow_pickle=False)as z:
            assert str(z['source'])==requested and str(z['revision'])==sig
            x1=z['pulse'];q1=z['weights']
            assert x1.shape==q1.shape==x0[:,5:].shape
    else:
        raw,angle,video_sha=read_raw(src)
        assert video_sha==str(sha)
        timer=Timeline() if as_baseline else RefinedTimeline(policy)
        x1=np.empty_like(x0[:,5:]);q1=np.empty_like(q0[:,5:])
        bx=[];bq=[];bk=[];bs=[];bt=[]
        for row in raw:
            _,_,ticks=timer.advance(row)
            for grid,v,seg,last,g in ticks:
                bx.append(v);bq.append(g);bk.append(grid);bs.append(seg);bt.append(last)
        assert np.array_equal(k,bk) and np.array_equal(used,bt) and np.array_equal(segment,bs)
        bx=np.array(bx,np.float32)
        bq=np.where(np.isfinite(bx),bq,0).astype(np.float32)
        last=10 if as_baseline else 5
        np.testing.assert_allclose(x0[:,:last],bx[:,:last],atol=0,rtol=0,equal_nan=True)
        np.testing.assert_allclose(q0[:,:last],bq[:,:last],atol=0,rtol=0)
        x1[:]=bx[:,5:];q1[:]=bq[:,5:]
        assert np.isfinite(q1).all() and not ((q1<0)|(q1>1)).any()
        if as_baseline:return
        assert raw_id(path)==requested and raw_id(src)==raw_hash and sig==revision(policy)
        dst.parent.mkdir(exist_ok=True,parents=True)
        tmp=dst.with_suffix(f'.{os.getpid()}.tmp')
        with tmp.open('wb') as stream:
            np.savez_compressed(stream,pulse=x1,weights=q1,source=requested,raw=raw_hash,revision=sig)
        tmp.replace(dst)
    counts=lambda arr:np.isfinite(arr).sum(0).tolist()
    hr0=x0[:,5];hr1=x1[:,0]
    both=np.isfinite(hr0)&np.isfinite(hr1)
    return dict(source=requested,alternative=raw_id(dst),ticks=len(k),base=counts(x0[:,5:]),
       refined=counts(x1),hr_common=int(both.sum()),hr_gap_20=int((np.abs(hr0[both]-hr1[both])>20).sum()))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--check-only',action='store_true')
    ap.add_argument('--policy',choices=POLICIES,default='pair')
    opts=ap.parse_args()
    policy=opts.policy
    paths=manifest('original53')
    assert len(paths)==53
    compare(paths[0],policy,True)
    stats={}
    start=time.monotonic()
    for j,path in enumerate(paths,1):
        if opts.check_only and not scoped(path,policy).exists():raise FileNotFoundError(path.name)
        row=compare(path,policy)
        stats[path.stem]=row
        print(j,path.stem,row['base'][0],row['refined'][0],round(time.monotonic()-start,2),flush=True)
    total=sum(r['ticks']for r in stats.values())
    rates={k:(np.sum([r[k] for r in stats.values()],axis=0)/total).tolist()for k in ['base','refined']}
    out=path_root(policy)/'signals.json'
    tmp=out.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(policy=policy,revision=revision(policy),observations=total,records=stats,rates=rates),
                        indent=2,allow_nan=False),encoding='utf8')
    tmp.replace(out)
    print('PASS',path_root(policy),rates)

if __name__=='__main__':main()
