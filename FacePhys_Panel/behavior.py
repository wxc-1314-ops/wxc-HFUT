import shutil, tempfile, threading
from pathlib import Path
import math, cv2, numpy as np
from datetime import datetime
from collections import deque
from types import SimpleNamespace


def rotation_matrix_to_angles(rotation_matrix):
    """
    Calculate Euler angles from rotation matrix.
    :param rotation_matrix: A 3x3 matrix.
    :return: Angles in degrees for each axis: pitch, yaw, roll
    """
    x = math.atan2(rotation_matrix[2, 1], rotation_matrix[2, 2])
    y = math.atan2(-rotation_matrix[2, 0], math.sqrt(rotation_matrix[0, 0] ** 2 + rotation_matrix[1, 0] ** 2))
    z = math.atan2(rotation_matrix[1, 0], rotation_matrix[0, 0])
    return np.array([x, y, z]) * 180. / math.pi


def get_head_pose(rgb_frame,landmarks, hand_pose_indices):
    """
    Function to get head pose angles (pitch, yaw, roll) from face landmarks.
    :param landmarks: Face landmarks detected by Mediapipe
    :param hand_pose_indices: Indices of the face landmarks to be used for pose calculation
    :return: tuple of head pose angles (pitch, yaw, roll)
    """
    # Define 3D coordinates of selected face landmarks in real-world space (example values)
    face_coordination_in_real_world = np.array([
        [285, 528, 200],  # Landmark 1
        [285, 371, 152],  # Landmark 2
        [197, 574, 128],  # Landmark 3
        [173, 425, 108],  # Landmark 4
        [360, 574, 128],  # Landmark 5
        [391, 425, 108]   # Landmark 6
    ], dtype=np.float64)

    # Image dimensions
    h, w, _ = rgb_frame.shape
    face_coordination_in_image = []

    # Collect 2D coordinates of the selected face landmarks
    for idx in hand_pose_indices:
        lm = landmarks[idx]
        x, y = int(lm.x * w), int(lm.y * h)
        face_coordination_in_image.append([x, y])

    face_coordination_in_image = np.array(face_coordination_in_image, dtype=np.float64)

    # Camera matrix
    focal_length = 1 * w  # Example focal length
    cam_matrix = np.array([[focal_length, 0, w / 2],
                           [0, focal_length, h / 2],
                           [0, 0, 1]])

    dist_matrix = np.zeros((4, 1), dtype=np.float64)

    # SolvePnP to get rotation and translation vectors
    success, rotation_vec, transition_vec = cv2.solvePnP(
        face_coordination_in_real_world, face_coordination_in_image,
        cam_matrix, dist_matrix
    )

    # Convert rotation vector to rotation matrix using Rodrigues
    rotation_matrix, jacobian = cv2.Rodrigues(rotation_vec)

    # Calculate Euler angles (pitch, yaw, roll)
    result = rotation_matrix_to_angles(rotation_matrix)

    # Return the angles
    return tuple(result)  # pitch, yaw, roll

# 定义计算嘴巴纵横比(MAR)的函数
def calculate_mar(landmarks, mouth_indices):
    A = np.linalg.norm([landmarks[mouth_indices[2]].x - landmarks[mouth_indices[10]].x,
                        landmarks[mouth_indices[2]].y - landmarks[mouth_indices[10]].y])
    B = np.linalg.norm([landmarks[mouth_indices[4]].x - landmarks[mouth_indices[8]].x,
                        landmarks[mouth_indices[4]].y - landmarks[mouth_indices[8]].y])
    C = np.linalg.norm([landmarks[mouth_indices[0]].x - landmarks[mouth_indices[6]].x,
                        landmarks[mouth_indices[0]].y - landmarks[mouth_indices[6]].y])
    mar = (A + B) / (2.0 * C)
    return mar

# 计算EAR的函数
def calculate_ear(landmarks, indices):
    # 提取指定点的坐标
    p1, p2, p3, p4, p5, p6 = [(landmarks[i].x, landmarks[i].y) for i in indices]
    vertical_1 = np.sqrt((p2[0] - p6[0]) ** 2 + (p2[1] - p6[1]) ** 2)
    vertical_2 = np.sqrt((p3[0] - p5[0]) ** 2 + (p3[1] - p5[1]) ** 2)
    horizontal = np.sqrt((p1[0] - p4[0]) ** 2 + (p1[1] - p4[1]) ** 2)
    ear = (vertical_1 + vertical_2) / (2.0 * horizontal)
    return ear

LEFT=[362,385,387,263,373,380]
RIGHT=[33,160,158,133,153,144]
MOUTH=[78,80,82,12,312,310,308,318,317,14,87,88]
POSE=[1,9,57,130,287,359]
BASE=Path(__file__).resolve().parent

def calibrate(rows):
    # 时间、EAR、MAR、Pitch、Yaw、Roll、左右EAR
    a=np.array(rows,float)

    valid=np.isfinite(a).all(axis=1)
    if not valid.any():return None,0.
    # 仅标定时将横滚角换算为轴向角，避免 PnP 的 180° 翻转干扰筛选。原始角仍导出。
    a[:,5]=(a[:,5]+90)%180-90
    mid=np.median(a[valid],axis=0)
    valid &= (np.abs(a[:,[3,5]]-mid[[3,5]])<15).all(axis=1)
    valid &= (a[:,2]<.35)&(a[:,1]>.055)&(a[:,1]<.6)
    valid &= abs(a[:,6]-a[:,7])<.12
    for row,ok in zip(rows,valid):row.append(int(ok))
    dt=np.diff(a[:,0])
    tail=np.median(dt[dt>0]) if np.any(dt>0) else 1/30
    dt=np.diff(a[:,0],append=a[-1,0]+max(float(tail),1e-3))
    coverage=np.minimum(dt,2*np.median(dt))[valid].sum()
    return (float(np.percentile(a[valid,1],70)) if coverage>=20-1e-8 else None),coverage

def measure(img,mesh,t,owner=None):
    rgb=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
    result=mesh.process(rgb)
    if owner is not None:owner.landmarks=result.multi_face_landmarks[0].landmark if result.multi_face_landmarks else None
    if not result.multi_face_landmarks:return [t]+[np.nan]*7
    lm=result.multi_face_landmarks[0].landmark
    h,w=img.shape[:2]
    xy={i:SimpleNamespace(x=lm[i].x*w,y=lm[i].y*h) for i in LEFT+RIGHT+MOUTH}
    with np.errstate(divide='ignore',invalid='ignore'):
        l=calculate_ear(xy,LEFT)
        r=calculate_ear(xy,RIGHT)
        mar=calculate_mar(xy,MOUTH)
    try:angles=get_head_pose(rgb,lm,POSE)
    except cv2.error:angles=[np.nan]*3
    return [t,(l+r)/2,mar,*angles,l,r]

def classify(row,cut,history):
    if len(row)==8:row.append(None)
    if cut is None or not np.isfinite(row[1]):
        history.clear()
        row.extend([cut,None,None])
    else:
        flag=int(row[1]<cut)
        history.append(flag)
        row.extend([cut,flag,100*sum(history)/len(history)])

class Behavior:
    def __init__(self):
        from behavior_events import Events
        self.events=Events()
        self.rows=[]
        self.lock=threading.Lock()
        self.history=deque(maxlen=30)
        self.locked=False
        self.cut=self.base=None
        self.cover=0.
        self.calib_start=None
        self.tmp=None

    def reset(self):
        with self.lock:
            self.rows.clear()
            self.history.clear()
            self.events=type(self.events)()
            self.locked=False
            self.cut=self.base=None
            self.cover=0.
            self.calib_start=None
        mesh=getattr(self,'mesh',None)
        if mesh is not None:
            try:mesh.reset()
            except Exception:pass

    def __enter__(self):
        import mediapipe as mp
        import mediapipe.python.solution_base as sb
        old=sb.__file__
        try:
            if not old.isascii():
                self.tmp=tempfile.TemporaryDirectory()
                target=Path(self.tmp.name)/'mediapipe'
                for name in ('face_landmark','face_detection','iris_landmark'):
                    src=Path(mp.__file__).parent/'modules'/name
                    if src.exists():shutil.copytree(src,target/'modules'/name)
                sb.__file__=str(target/'python/solution_base.py')
            self.mesh=mp.solutions.face_mesh.FaceMesh(refine_landmarks=True,min_detection_confidence=.5)
        finally:sb.__file__=old
        return self

    def __exit__(self,*exc):
        self.mesh.close()
        if self.tmp:self.tmp.cleanup()

    def lock_threshold(self):
        if len(self.rows)>1:
            self.base,self.cover=calibrate(self.rows)
        self.cut=.60*self.base if self.base else None
        self.locked=True
        # Replay calibration frames once with the locked eye threshold.
        self.events=type(self.events)()
        for r in self.rows:
            classify(r,self.cut,self.history)
            self.events.push(r)

    def push(self,img,t):
        row=measure(img,self.mesh,t,self)
        with self.lock:
            if self.calib_start is None:self.calib_start=t
            if t-self.calib_start>=30 and not self.locked:self.lock_threshold()
            if self.locked:classify(row,self.cut,self.history)
            self.events.push(row)
            self.rows.append(row)

    def finish(self,fps):
        with self.lock:
            if (not self.locked and self.rows and self.calib_start is not None and fps
                    and self.rows[-1][0]-self.calib_start+1/fps>=30-1e-6):
                self.lock_threshold()

            self.events.finish()

    def event_snapshot(self,previous,count):
        with self.lock:
            stream=self.events
            offset=count if previous is stream else 0
            return stream,stream.items[offset:],list(stream.active),stream.last

    def snapshot(self,span):
        with self.lock:
            n=len(self.rows)
            start=0
            if n and span:
                from bisect import bisect_left
                start=bisect_left(self.rows,[self.rows[-1][0]-span])
            return self.rows[start::max(1,(n-start)//1500)]+self.rows[-1:],n,self.locked,self.base,self.cut,self.cover

    def save(self,folder):
        from openpyxl import Workbook
        book=Workbook(write_only=True)
        sheet=book.create_sheet('逐帧')
        sheet.append('Frame Time_s EAR MAR Pitch Yaw Roll LeftEAR RightEAR CalibrationValid Threshold Closed PERCLOS(%)'.split())
        for i,row in enumerate(self.rows,1):
            sheet.append([i]+[v if v is not None and np.isfinite(v) else None for v in row])
        meta=book.create_sheet('标定')
        meta.append(['EAR_P70','系数','阈值','有效秒数','状态'])
        meta.append([self.base,.6,self.cut,self.cover,'已锁定' if self.cut else '有效不足20秒' if self.locked else '未满30秒'])
        from behavior_events import BLINK_MIN,LONG_EYE,OPEN_MAR,MOUTH_MIN,MAX_GAP
        log=book.create_sheet('候选事件')
        log.freeze_panes='A2'
        log.append(['类型','开始 / s','结束 / s','时长 / s','结束原因'])
        for col in 'ABCDE':log.column_dimensions[col].width=18
        for name,a,b,dt,reason in self.events.items:
            log.append([name,round(a,3),round(b,3),round(dt,3),reason])
        meta.append(['眨眼最短 s','持续闭眼 s','张嘴 MAR','张嘴最短 s','最大帧间隔 s'])
        meta.append([BLINK_MIN,LONG_EYE,OPEN_MAR,MOUTH_MIN,MAX_GAP])
        book.save(Path(folder)/'behavior.xlsx')
