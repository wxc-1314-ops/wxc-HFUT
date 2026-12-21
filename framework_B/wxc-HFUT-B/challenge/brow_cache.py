"""Prepare paper-pose signals independently. No raw video is written.
Default input consists of files already covered by a verified source audit.
"""
from pathlib import Path
import argparse,json,os,time
import cv2,numpy as np
from brow import CACHE,TENS,STORE,BrowMesh,physical,restored,version
from features import (ROOT,RAW,BASE,FEATURE,read_raw,raw_id,feature_version,
    Timeline,FS,VERSION)
import pose_geometry as geo
from vision import stamp,fingerprint
OLD=set((BASE/'index/original53.txt').read_text('utf-8').splitlines())
ADD=set((BASE/'index/additional60.txt').read_text('utf-8').splitlines())
assert len(OLD)==53 and len(ADD)==60 and not OLD&ADD
def dump(file,**kw):
    file.parent.mkdir(parents=True,exist_ok=True)
    tmp=file.with_suffix(f'.tmp{os.getpid()}')
    if file.exists():raise FileExistsError(file)
    with tmp.open('xb')as f:np.savez_compressed(f,**kw)
    tmp.rename(file)
def audit(n):
    ref=ROOT/'checks'/f'inputs_{n}.json'
    files=json.loads(ref.read_text('utf-8'))['files']
    keys=set(files)
    assert len(keys)==n and OLD<=keys and keys<=OLD|ADD
    assert len({r['sha256']for r in files.values()})==n
    return files
def usb(item):
    base=Path(os.environ['HFUT_VIDEO_ROOT']).resolve()
    path=(base/item['source']).resolve()
    assert base in path.parents and path.is_file()
    assert path.stat().st_size==item['size']and fingerprint(path)==(item['sha256'],item['crc'])
    return path

def decode(key,item,raw,angle,limit=0):
    path=usb(item)
    modified=path.stat().st_mtime_ns
    cap=cv2.VideoCapture(str(path))
    if not cap.isOpened():raise IOError(key)
    mesh=None
    result=[];obs=[];last=-1;zero=0.;fps=cap.get(cv2.CAP_PROP_FPS)
    try:
        mesh=BrowMesh()
        while not limit or len(obs)<limit:
            ok,bgr=cap.read()
            if not ok:break
            t,zero=stamp(cap,len(obs),fps,last,zero)
            row,_=mesh.observe(bgr,t)
            last=t
            result.append(np.full(5,np.nan)if mesh.impl.value is None else mesh.impl.value)
            obs.append(row[:10])
    finally:
        cap.release()
        if mesh is not None:mesh.close()
    n=len(obs)
    assert n==(min(len(raw),limit)if limit else len(raw))
    assert (mesh.angle or 0)==angle and path.stat().st_mtime_ns==modified
    a=np.asarray(obs);p=np.asarray(result)
    np.testing.assert_allclose(a[:,0],raw[:n,0],rtol=0,atol=1.e-9)
    np.testing.assert_allclose(a[:,3:5],physical(p),rtol=0,atol=1.e-8,equal_nan=True)
    ix=[0,1,2,5,6,7,8,9]
    changed=np.flatnonzero((~np.isclose(a[:,ix],raw[:n,ix],rtol=0.,atol=1.e-6,equal_nan=True)).any(1))
    # Preserve non-pose signals at full precision for any actual disagreement.
    exact=np.flatnonzero((~np.isclose(a[:,ix],raw[:n,ix],rtol=0.,atol=0.,equal_nan=True)).any(1))
    assert np.isin(changed,exact).all()
    return p,exact,a[exact]
def sidecar(key,item,preview=0):
    old=RAW/(key+'.npz');target=CACHE/old.name
    if target.is_file()and not preview:
        rows,ang,src=restored(old)
        assert src==item['sha256']
        print('verified pose',key,len(rows),flush=True)
        return
    t=time.monotonic()
    raw,ang,src=read_raw(old)
    assert src==item['sha256']
    orig=raw_id(old)
    lock=version()
    saved=geo.OUT/'angles'/old.name
    if key in OLD:
        with np.load(saved,allow_pickle=False)as f:
            assert str(f['sig'])==geo.signature()and str(f['old'])==orig and str(f['video'])==src
            p=f['results'][:,geo.LAYERS.index('brow')]
            changed=f['mismatch'];replay=f['replay']
            assert p.shape==(len(raw),5)
        if preview:
            new,ix,r=decode(key,item,raw,ang,preview)
            np.testing.assert_allclose(new,p[:len(new)],atol=1.e-7,rtol=0.,equal_nan=True)
            print('PREVIEW',key,'agree with controlled geometry',len(new),'frames',len(ix),'other changes',flush=True)
            return
        source=raw_id(saved)
    else:
        p,changed,replay=decode(key,item,raw,ang,preview)
        if preview:
            print('PREVIEW',key,'frames',len(p),'other changes',len(changed),flush=True)
            return
        source='independent raw decode'
    assert orig==raw_id(old)and lock==version()
    dump(target,version=lock,base=orig,video=src,angle=ang,solved=p,changed=changed,
         replay=replay,origin=source)
    loaded,selected,sha=restored(old)
    assert sha==src and selected==ang and np.array_equal(loaded[:,3:5],physical(p),equal_nan=True)
    print('POSE',key,len(loaded),'changed',len(changed),'front',int(np.nansum(p[:,3])),
          'seconds',round(time.monotonic()-t,1),flush=True)

def identity(key):
    name=key+'.npz'
    return [raw_id(p/name)for p in (RAW,FEATURE,CACHE)]
def cert(key):
    name=key+'.npz'
    file=TENS/name
    a,b,c=identity(key)
    with np.load(file,allow_pickle=False)as f:
        assert str(f['variant'])==version() and str(f['cache_sha'])==c
        assert str(f['original_sha'])==b and str(f['raw_hash'])==a
        assert str(f['signature'])==feature_version()and str(f['version'])==VERSION
        with np.load(CACHE/name,allow_pickle=False)as aux:
            assert str(aux['video'])==str(f['sha256']) and str(aux['version'])==version()
            assert str(aux['base'])==a
        return str(f['sha256'])
def signals(key):
    name=key+'.npz'
    dst=TENS/name
    if dst.exists():
        cert(key);print('verified ten',key,flush=True)
        return
    start=time.monotonic()
    spec=identity(key)
    sig=version()
    old=RAW/name
    raw,ang,src=restored(old)
    clock=Timeline()
    ticks=[]
    for row in raw:ticks.extend(clock.advance(row)[2])
    k,x,segment,used,q=map(np.asarray,zip(*ticks))
    q=np.where(np.isfinite(x),q,0.).astype('float32')
    x=x.astype('float32')
    assert np.isfinite(q).all()and (q>=0.).all()and(q<=1.).all()
    assert (used<=k/FS+1.e-8).all()
    with np.load(CACHE/name,allow_pickle=False)as f:diff=len(f['changed'])
    with np.load(FEATURE/name,allow_pickle=False)as ref:
        assert str(ref['sha256'])==src and str(ref['signature'])==feature_version()
        assert str(ref['raw_hash'])==spec[0]
        if not diff:
            for a,b in zip([k,segment,used],[ref['k'],ref['segment'],ref['used']]):assert np.array_equal(a,b)
            for sl in [slice(0,2),slice(5,10)]:assert np.array_equal(x[:,sl],ref['x'][:,sl],equal_nan=True)
            assert np.array_equal(q[:,5:],ref['q'][:,5:])
    if key in OLD and not diff and (geo.OUT/'signals'/name).exists():
        with np.load(geo.OUT/'signals'/name,allow_pickle=False)as f:
            h=list(f['names']).index('brow')
            assert np.array_equal(x[:,:5],f['x'][h],equal_nan=True)
            assert np.array_equal(q[:,:5],f['q'][h])
    assert spec==identity(key) and sig==version()
    dump(dst,t=k/FS,k=k,x=x,q=q,used=used,segment=segment,
        version=VERSION,signature=feature_version(),raw_hash=spec[0],original_sha=spec[1],cache_sha=spec[2],
        sha256=src,angle=ang,frames=len(raw),duration=raw[-1,0],pose_rejected=clock.state.rejected,
        variant=sig,changed=diff)
    assert cert(key)==src
    print('TEN',key,len(k),'rejected',clock.state.rejected,'s',round(time.monotonic()-start,1),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--n',type=int,default=69)
    p.add_argument('--only',nargs='+')
    p.add_argument('--scope',choices=['extra','old','all'],default='all')
    p.add_argument('--preview',type=int,default=0)
    p.add_argument('--available',action='store_true')
    p.add_argument('--pose-only',action='store_true')
    opt=p.parse_args()
    sources=audit(opt.n)
    keys=list(opt.only or sorted(sources))
    assert len(keys)==len(set(keys))and set(keys)<=set(sources)and opt.preview>=0
    keys=[k for k in keys if opt.scope=='all'or(k in OLD)==(opt.scope=='old')]
    keys.sort()
    count=0
    for key in keys:
        if opt.available and key in OLD and not (geo.OUT/'angles'/(key+'.npz')).exists():continue
        print('START',key,flush=True)
        sidecar(key,sources[key],opt.preview)
        if not opt.preview and not opt.pose_only:signals(key)
        count+=1
    print('COMPLETE',count,'of',len(keys),flush=True)
if __name__=='__main__':main()
