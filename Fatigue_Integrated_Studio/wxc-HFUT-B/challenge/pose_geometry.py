"""Same face mesh, controlled 6-point PnP variants. Non-image derived data only.

The seven tabulated points from MediaPipe canonical_face_model.obj (v0.10.21),
Google / MediaPipe Authors, Apache-2.0, are mapped to the OpenCV convention below.
Only the old 53 development videos are permitted in this protocol.
"""
from pathlib import Path
import os,time,json,argparse,hashlib
import numpy as np
import cv2
from vision import WORLD,POSE,Mesh,stamp,fingerprint,extraction_id

B=Path(__file__).resolve().parents[2]
ROOT=B/'run'
OUT=ROOT/'experiments/geometry'
RULE=B/'wxc-HFUT-B/docs/头姿复核方案.md'
OBJ='https://raw.githubusercontent.com/google-ai-edge/mediapipe/v0.10.21/mediapipe/modules/face_geometry/data/canonical_face_model.obj'
DIGEST='8bac80443397e113f41a8b565ea72c59390bc031d9defab289dba7bc0c54e618'
KEYS=(1,10,33,263,61,291,152)
RAW=np.array([[0,-1.126865,7.475604],[0,8.261778,4.481535],[-4.445859,2.663991,3.173422],
              [4.445859,2.663991,3.173422],[-2.456206,-4.342621,4.283884],
              [2.456206,-4.342621,4.283884],[0,-9.403378,4.264492]],np.float64)
TEMPLATE=(RAW-RAW[0])*np.array([1,-1,-1])
BROW=TEMPLATE[:6].copy()
CHIN=TEMPLATE[[0,6,2,3,4,5]]
LEGACY=np.array([[285,528,200],[285,371,152],[197,574,128],[173,425,108],[360,574,128],[391,425,108]],np.float64)
LAYERS=('base','seed','chin','brow','legacy')
PROJECTS=((WORLD,POSE,False),(WORLD,POSE,True),(CHIN,POSE,True),
          (BROW,list(KEYS[:6]),True),(LEGACY,[1,9,57,130,287,359],False))
NAMES=('pitch','formula_y','roll','front','relative_rms')
def sha(path):
    with open(path,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def signature():
    conf=(sha(Path(__file__)),sha(RULE),extraction_id(),DIGEST)
    return hashlib.sha256(str(conf).encode()).hexdigest()

def angles(m):
    # XYZ applied in succession, camera X right, Y down, Z forward.
    return np.rad2deg([np.arctan2(m[2,1],m[2,2]),np.arctan2(-m[2,0],np.hypot(m[2,1],m[2,2])),
                       np.arctan2(m[1,0],m[0,0])])
def solve(world,points,K,seed):
    """Frontality is an initial estimate only. Use cv2's iterative PnP in all cases."""
    bad=(np.nan,)*5
    eye=(2,3)if world is not LEGACY else(3,5)
    extent=np.linalg.norm(points[eye[0]]-points[eye[1]])
    if not np.isfinite(extent)or extent<1:return bad
    try:
        if seed:
            zs=K[0,0]*np.linalg.norm(world[eye[0]]-world[eye[1]])/extent
            t0=np.array([zs*(points[0,0]-K[0,2])/K[0,0],zs*(points[0,1]-K[1,2])/K[1,1],zs],np.float64).reshape(3,1)
            ok,r,t=cv2.solvePnP(world,points,K,None,np.zeros((3,1),np.float64),t0,True,flags=cv2.SOLVEPNP_ITERATIVE)
        else:
            ok,r,t=cv2.solvePnP(world,points,K,None,flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:return bad
        m=cv2.Rodrigues(r)[0]
        pitch,yaw,roll=angles(m)
        xyz=world@m.T+t.reshape(1,3)
        valid=float(np.min(xyz[:,2])>0.)
        if np.abs(xyz[:,2]).min()<1.e-8:return bad
        pixels=xyz[:,:2]/xyz[:,2:]*K[0,0]+K[:2,2]
        err=np.sqrt(np.sum((pixels-points)**2)/len(points))/extent
        if not np.isfinite(pitch+yaw+roll+err):return bad
        return pitch,yaw,roll,valid,err
    except cv2.error:return bad

class CapturePoints:
    """Wrap this instance only. Never retain a frame or the face mesh between calls."""
    def __init__(self,original):
        self.original=original
        self.result=None
    def close(self):self.original.close()
    def process(self,img):
        h,w=img.shape[:2]
        res=self.original.process(img)
        self.result=None
        if res.multi_face_landmarks:
            pts=res.multi_face_landmarks[0].landmark
            K=np.array([[w,0.,w/2],[0.,w,h/2],[0.,0.,1.]],np.float64)
            out=[]
            for world,ids,seed in PROJECTS:
                xy=np.array([(pts[j].x*w,pts[j].y*h)for j in ids],np.float64)
                if world is LEGACY:xy=np.trunc(xy)
                out.append(solve(world,xy,K,seed))
            self.result=np.array(out,np.float64)
        return res

def source_rows():
    audit=json.loads((ROOT/'checks/inputs_69.json').read_text('utf-8'))['files']
    keys=(B/'index/original53.txt').read_text('utf-8').splitlines()
    assert len(keys)==len(set(keys))==53 and all(not audit[k]['additional']for k in keys)
    return {k:audit[k]for k in keys}

def one(key,item,start,preview=0):
    old=ROOT/'inputs/frames'/(key+'.npz')
    with np.load(old,allow_pickle=False)as f:
        data=f['raw'];ang=int(f['angle'])
        assert str(f['extraction'])==extraction_id() and str(f['sha256'])==item['sha256']
    out=OUT/'angles'/(key+'.npz')
    sig=signature()
    if out.is_file()and not preview:
        with np.load(out,allow_pickle=False)as f:
            assert str(f['sig'])==sig and str(f['old'])==sha(old)
            assert f['results'].shape==(len(data),5,5)
            print('verified',key,'frames',len(data),flush=True)
            return
    usb=Path(os.environ['HFUT_VIDEO_ROOT']).resolve()
    path=(usb/item['source']).resolve()
    assert usb in path.parents and path.is_file()
    before=path.stat()
    assert before.st_size==item['size'] and fingerprint(path)==(item['sha256'],item['crc'])
    cap=cv2.VideoCapture(str(path))
    if not cap.isOpened():raise ValueError('Cannot open '+key)
    fps=cap.get(5)
    begin=time.monotonic()
    mesh=None;result=[];src=[];last=-1;origin=0
    try:
        mesh=Mesh('auto')
        wrapper=CapturePoints(mesh.impl)
        mesh.impl=wrapper
        while not preview or len(src)<preview:
            ok,bgr=cap.read()
            if not ok:break
            t,origin=stamp(cap,len(src),fps,last,origin)
            last=t;wrapper.result=None
            obs,_=mesh.observe(bgr,t)
            src.append(obs[:10])
            result.append(np.full((5,5),np.nan) if wrapper.result is None else wrapper.result)
    finally:
        cap.release()
        if mesh is not None:mesh.close()
    src=np.asarray(src);p=np.asarray(result)
    assert ang==(mesh.angle or 0)and len(src)==(min(len(data),preview)if preview else len(data))
    np.testing.assert_allclose(src[:,0],data[:len(src),0],rtol=0,atol=1.e-9)
    support=np.isfinite(src[:,1])
    assert np.array_equal(support,np.isfinite(p[:,0,0]))
    baseangles=(p[:,0][:,[0,2]]+90)%180-90
    np.testing.assert_allclose(baseangles,src[:,3:5],rtol=0,atol=5e-5,equal_nan=True)
    mismatch=np.flatnonzero((~np.isclose(src,data[:len(src),:10],atol=1.e-6,rtol=0,equal_nan=True)).any(1))
    after=path.stat()
    assert before.st_size==after.st_size and before.st_mtime_ns==after.st_mtime_ns
    assert signature()==sig
    duration=time.monotonic()-begin
    print('PREVIEW'if preview else 'DONE',key,len(src),'fps',round(len(src)/duration,2),
          'different',len(mismatch),'signed depth',np.nansum(p[:,:,3],axis=0).astype(int).tolist(),
          'running_s',round(time.monotonic()-start),flush=True)
    if preview:return
    folder=out.parent;folder.mkdir(parents=True,exist_ok=True)
    tmp=out.with_suffix('.partial')
    # Only 5 angles/diagnostics per template. In the event of nondeterministic
    # tracking store mismatched derived values only, for a separate consistency audit.
    with tmp.open('wb')as f:
        np.savez_compressed(f,results=p,sig=sig,old=sha(old),video=item['sha256'],duration=duration,
             order=LAYERS,cols=NAMES,mismatch=mismatch,replay=src[mismatch])
    tmp.replace(out)
    if len(mismatch)>0:
        print('REVIEW',key,'changed',len(mismatch),'first',mismatch[:5].tolist(),flush=True)

def synthetic():
    traces=[];maxerr=0.;count=0
    for size in [(640,360),(360,640),(512,512)]:
        w,h=size
        K=np.array([[w,0.,w/2],[0.,w,h/2],[0.,0.,1.]],np.float64)
        for model,(world,ids,seed) in zip(LAYERS[:4],PROJECTS[:4]):
            dx=np.linalg.norm(world[2]-world[3])
            t=np.array([0.,0.,8*dx])
            turns=[(20,0,0),(0,20,0),(0,0,20),(0,0,0)]
            turns+=[(i,j,k)for i in (-32,-8,17,31)for j in (-35,-18,5,36)for k in (-27,-2,13,25)]
            for row in turns:
                a,b,c=[cv2.Rodrigues(np.eye(3)[i]*np.deg2rad(n))[0]for i,n in enumerate(row)]
                rot=c@b@a
                xy=cv2.projectPoints(world,cv2.Rodrigues(rot)[0],t,K,None)[0].reshape(6,2)
                measured=solve(world,xy,K,seed)
                err=max(abs(measured[i]-row[i])for i in range(3))
                assert measured[3]==1 and err<1.e-4 and measured[4]<1.e-5,(size,model,row,measured)
                maxerr=max(maxerr,err)
                count+=1
                if model=='brow' and size==(640,360) and row in turns[:3]:
                    traces.append(dict(degrees=row,pointing=measured[0],formula_311=measured[1],roll=measured[2]))
    assert count==816
    evidence=dict(source=OBJ,mesh_sha=DIGEST,run=signature(),cases=count,max_degrees=maxerr,axis_tests=traces)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'projection.json').write_text(json.dumps(evidence,indent=2,allow_nan=False),encoding='utf-8')
    print('PROJECTION',count,maxerr,flush=True)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--preview',type=int,default=0)
    parser.add_argument('--only',nargs='*')
    parser.add_argument('--test',action='store_true')
    args=parser.parse_args()
    synthetic()
    if args.test:return
    src=source_rows()
    chosen=args.only or sorted(src)
    assert set(chosen)<=set(src) and len(chosen)==len(set(chosen)) and args.preview>=0
    t=time.monotonic()
    for i,k in enumerate(chosen,1):
        print('BEGIN',i,'/',len(chosen),k,flush=True)
        one(k,src[k],t,args.preview)
    print('PASS',len(chosen),'files',flush=True)
if __name__=='__main__':main()
