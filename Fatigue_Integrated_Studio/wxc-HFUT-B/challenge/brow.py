"""Runtime branch for the six-point positive-depth forehead solution.
Only replaces the two pose angles, before Eye/Tracker see the measurement.
Both cache replay and video inference always use the exact same branch.
"""
from pathlib import Path
import numpy as np
import hashlib
from vision import Mesh
from features import RAW,ROOT,BASE,read_raw,raw_id,feature_version
import pose_geometry as geo

STORE=ROOT/'experiments/paper_pose'
CACHE=STORE/'angles'
TENS=STORE/'ten'
PUBLIC=ROOT/'models/paper_pose'
TITLE='论文校正版'
TAG='B_paper_pose_qk_s2026_e10'
WEIGHT=PUBLIC/'fusion.pt'
PLAN=BASE/'wxc-HFUT-B/docs/论文校正版约定.md'

def version():
    return hashlib.sha256(str((raw_id(Path(__file__)),geo.signature(),feature_version(),raw_id(PLAN))).encode()).hexdigest()

def physical(p):
    # Preserve the signed angle through the existing Tracker range checks.
    p=np.asarray(p,dtype=np.float64)
    return np.where(p[...,3:4]==1.,p[...,[0,2]],np.nan)

class FacePoints:
    def __init__(self,original):
        self.impl=original
        self.value=None
    def close(self):self.impl.close()
    def process(self,img):
        h,w=img.shape[:2]
        landmarks=self.impl.process(img)
        self.value=None
        if landmarks.multi_face_landmarks:
            p=landmarks.multi_face_landmarks[0].landmark
            xy=np.array([(p[i].x*w,p[i].y*h)for i in geo.KEYS[:6]],np.float64)
            K=np.array([[w,0.,w/2],[0.,w,h/2],[0.,0.,1.]],np.float64)
            self.value=np.asarray(geo.solve(geo.BROW,xy,K,True),dtype=np.float64)
        return landmarks

class BrowMesh(Mesh):
    def __init__(self,rotation='auto'):
        super().__init__(rotation)
        self.impl=FacePoints(self.impl)
    def observe(self,frame,t,draw=False):
        self.impl.value=None
        row,display=super().observe(frame,t,draw=draw)
        if self.impl.value is None:row[3:5]=np.nan
        else:row[3:5]=physical(self.impl.value)
        return row,display

def restored(path):
    """The sidecar is bound to both the raw feature archive and the source video."""
    path=Path(path)
    original,angle,source=read_raw(path)
    aux=CACHE/path.name
    if not aux.is_file():
        raise ValueError('缺少对应的额头点缓存。请打开原始视频，或使用已有校正版缓存的样例。')
    with np.load(aux,allow_pickle=False)as checked:
        if (str(checked['version'])!=version()or str(checked['base'])!=raw_id(path)
                or str(checked['video'])!=source or int(checked['angle'])!=angle):
            raise ValueError('额头点缓存版本或来源不符，请直接打开对应原片。')
        solved=checked['solved'];indices=checked['changed'];replay=checked['replay']
        if (solved.shape!=(len(original),5) or indices.ndim!=1 or indices.dtype.kind not in 'iu'
                 or not ((indices>=0)&(indices<len(original))).all()or np.any(np.diff(indices)<=0)
                 or replay.shape!=(len(indices),10) or not np.allclose(replay[:,0],original[indices,0],rtol=0.,atol=1.e-9)
                 or np.any(np.isinf(solved)) or not np.isin(solved[np.isfinite(solved[:,3]),3],[0,1]).all()):
            raise ValueError('额头点缓存数据异常')
        original[indices,:10]=replay
        original[:,3:5]=physical(solved)
    if not np.all(np.diff(original[:,0])>0):raise ValueError('额头点缓存时间轴不连续')
    return original,angle,source

