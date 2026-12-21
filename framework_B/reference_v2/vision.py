"""One observation per input frame. Geometry in pixels. No recording of images."""
from pathlib import Path
from time import perf_counter
import hashlib
import os
import zlib
import importlib.metadata
import cv2
import numpy as np
cv2.setNumThreads(1)
LEFT=[362,385,387,263,373,380]
RIGHT=[33,160,158,133,153,144]
MOUTH=[78,82,312,308,317,87]
POSE=[1,152,33,263,61,291]
# X right, Y down, Z away from the camera.
WORLD=np.array([[0,0,0],[0,330,65],[-225,-170,135],[225,-170,135],
                [-150,150,125],[150,150,125]],np.float64)
COLUMNS='time EAR MAR Pitch Roll R G B skin ratio ms'.split()

def aspect(x):
    a,b,c=x[1]-x[5],x[2]-x[4],x[0]-x[3]
    return (np.linalg.norm(a)+np.linalg.norm(b))/max(1e-8,2*np.linalg.norm(c))

def rotate(frame,ang):
    if not ang:return frame
    return cv2.rotate(frame,{90:0,180:1,270:2}[ang])

class Mesh:
    def __init__(self,rotation='auto'):
        import mediapipe as mp
        face=mp.solutions.face_mesh
        self.impl=face.FaceMesh(static_image_mode=False,max_num_faces=1,
                    refine_landmarks=False,min_detection_confidence=.5,min_tracking_confidence=.5)
        self.regions=[list(set(i for p in pairs for i in p)) for pairs in
            [face.FACEMESH_FACE_OVAL,face.FACEMESH_LEFT_EYE,face.FACEMESH_RIGHT_EYE,face.FACEMESH_LIPS]]
        self.angle=None if str(rotation)=='auto' else int(rotation)
        self.trials=0
    def close(self):self.impl.close()
    def observe(self,frame,t,draw=False):
        before=perf_counter()
        h,w=frame.shape[:2]
        if max(h,w)>512:
            r=512/max(h,w)
            frame=cv2.resize(frame,(round(w*r),round(h*r)),interpolation=cv2.INTER_AREA)
        if self.angle is None and self.trials%10==0:
            import mediapipe as mp
            options=[]
            with mp.solutions.face_detection.FaceDetection(min_detection_confidence=.55) as detector:
                for trial in (0,90,180,270):
                    probe=rotate(frame,trial)
                    pred=detector.process(cv2.cvtColor(probe,cv2.COLOR_BGR2RGB))
                    for det in pred.detections or []:
                        a,b,_,c=det.location_data.relative_keypoints[:4]
                        if c.y<=min(a.y,b.y):continue
                        slope=abs(a.y-b.y)*probe.shape[0]/max(1,abs(a.x-b.x)*probe.shape[1])
                        if slope<1:options.append((det.score[0]-.05*slope,trial))
            if options:self.angle=max(options)[1]
        ang=self.angle or 0
        img=rotate(frame,ang)
        h,w=img.shape[:2]
        res=self.impl.process(cv2.cvtColor(img,cv2.COLOR_BGR2RGB)) if self.angle is not None else None
        def result(v):
            return np.asarray([t,*v,(perf_counter()-before)*1000]),img if draw else None
        if self.angle is None or not res.multi_face_landmarks:
            if self.angle is None:self.trials+=1
            return result([np.nan]*9)
        p=np.array([(lm.x*w,lm.y*h) for lm in res.multi_face_landmarks[0].landmark[:468]])
        ear=(aspect(p[LEFT])+aspect(p[RIGHT]))/2
        mar=aspect(p[MOUTH])
        K=np.array([[w,0,w/2],[0,w,h/2],[0,0,1]],np.float64)
        pitch=roll=np.nan
        try:
            success,r,_=cv2.solvePnP(WORLD,p[POSE],K,None,flags=cv2.SOLVEPNP_ITERATIVE)
            if success:
                pitch,_,roll=cv2.RQDecomp3x3(cv2.Rodrigues(r)[0])[0]
                pitch=(pitch+90)%180-90
                roll=(roll+90)%180-90
        except cv2.error:pass
        mask=np.zeros((h,w),np.uint8)
        hulls=[cv2.convexHull(np.rint(p[ix]).astype(np.int32)) for ix in self.regions]
        for i,hull in enumerate(hulls):
            cv2.fillConvexPoly(mask,hull,0 if i else 255)
        area=cv2.countNonZero(mask)
        # Masked mean excludes every blacked-out pixel.
        b,g,r,_=cv2.mean(img,mask=mask)
        if area<500 or min(r,g,b)<5 or max(r,g,b)>250:r=g=b=np.nan
        if draw:
            cv2.polylines(img,hulls,True,(153,226,91),1,cv2.LINE_AA)
            for x,y in p[LEFT+RIGHT+MOUTH].astype(int):cv2.circle(img,(x,y),1,(32,201,252),-1)
        return result([ear,mar,pitch,roll,r,g,b,area,area/(h*w)])

def stamp(cap,i,fps,prev,origin):
    pts=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
    if not i:origin=pts if np.isfinite(pts) else 0
    t=pts-origin
    if not np.isfinite(t) or t<=prev:t=max(i/fps,prev+1/fps)
    return t,origin

def fingerprint(path):
    """Read-only verification. Caller must still check that the source stayed stable."""
    digest = hashlib.sha256()
    crc = 0
    with Path(path).open('rb') as src:
        for part in iter(lambda: src.read(2**20), b''):
            crc = zlib.crc32(part, crc)
            digest.update(part)
    return digest.hexdigest(), crc

def extraction_id(angle='auto', limit=0):
    h = hashlib.sha256(Path(__file__).read_bytes().replace(b'\r\n', b'\n'))
    h.update(str((angle, limit, cv2.__version__, importlib.metadata.version('mediapipe'))).encode())
    return h.hexdigest()

def cache(path,out,limit=0,angle='auto',expected_crc=None,expected_size=None):
    path,out=Path(path),Path(out)
    before = path.stat()
    if expected_size is not None and before.st_size != expected_size:
        raise ValueError(f'Incomplete source {path}')
    sha, crc = fingerprint(path)
    if expected_crc is not None and crc != expected_crc:
        raise ValueError(f'CRC mismatch {path}')
    schema = extraction_id(angle, limit)
    if out.exists():
        try:
            with np.load(out, allow_pickle=False) as data:
                if str(data['sha256'])==sha and str(data['extraction'])==schema:
                    a=data['raw']
                    if a.ndim==2 and len(a)>0 and a.shape[1]==len(COLUMNS) and np.all(np.diff(a[:,0])>0):
                        print(out.stem, 'verified cache', flush=True)
                        return sha
        except Exception as err:
            print(out.stem, 'cache invalid, rebuilding:', err, flush=True)
    cap=cv2.VideoCapture(str(path))
    fps=cap.get(5)
    if not cap.isOpened() or not 5<fps<=250:
        cap.release()
        raise ValueError(f'Invalid fps {path}')
    try:mesh=Mesh(angle)
    except Exception:
        cap.release()
        raise
    tic=perf_counter()
    data=[]
    prev=-1
    origin=0
    expected=int(cap.get(7))
    try:
        while not limit or len(data)<limit:
            ok,img=cap.read()
            if not ok:break
            prev,origin=stamp(cap,len(data),fps,prev,origin)
            data.append(mesh.observe(img,prev)[0])
    finally:
        cap.release()
        mesh.close()
    if not data or (not limit and len(data)<.97*expected):raise ValueError('truncated video '+str(path))
    after = path.stat()
    if (before.st_size, before.st_mtime_ns)!=(after.st_size, after.st_mtime_ns):
        raise ValueError(f'File changed during extraction {path}')
    a=np.array(data)
    if not np.all(np.diff(a[:,0])>0):
        raise ValueError(f'Invalid timestamps {path}')
    out.parent.mkdir(exist_ok=True,parents=True)
    tmp=out.with_suffix(f'.{os.getpid()}.tmp')
    try:
        with tmp.open('wb') as f:
            np.savez_compressed(f,raw=a,fps=fps,angle=mesh.angle or 0,source=path.name,
                                seconds=perf_counter()-tic,sha256=sha,crc=crc,
                                extraction=schema,size=before.st_size,mtime=before.st_mtime_ns)
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)
    print(out.name,len(a),'coverage',round(np.isfinite(a[:,1]).mean(),3),'fps',round(len(a)/(perf_counter()-tic),1),'rotation',mesh.angle,flush=True)

    return sha
