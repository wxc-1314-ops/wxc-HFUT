"""Input, face sampling, and a timestamped adapter for the original D2 stream."""
import os
from pathlib import Path
from time import perf_counter,sleep
os.environ["OPENCV_OPENCL_RUNTIME"]="disabled"
import cv2
cv2.ocl.setUseOpenCL(False)
import numpy as np
import sys
sys.dont_write_bytecode=True
CORE=Path(__file__).resolve().parent.parent/'POS_45'/'POS_D2'
if not (CORE/'d2.py').is_file():raise FileNotFoundError(CORE)
sys.path.insert(0,str(CORE))
from video import frames
from d2 import FS,WIN,HOP,Stream,regional_pos

for module in ('d2','prv','beats','video','unsupervised_methods.utils'):
    if CORE not in Path(sys.modules[module].__file__).resolve().parents:
        raise ImportError(module)
HOME=Path(__file__).resolve().parent
REGIONS=((.28,.12,.72,.29),(.18,.51,.40,.71),(.60,.51,.82,.71))
COLORS=((255,189,112),(101,197,255),(192,159,255))
GAP=.6

def load_detector():
    # FileStorage requires an ASCII path on some Windows OpenCV builds.
    model=Path(cv2.data.haarcascades)/'haarcascade_frontalface_default.xml'
    store=cv2.FileStorage(model.read_text(encoding='utf8'),cv2.FILE_STORAGE_READ|cv2.FILE_STORAGE_MEMORY)
    cascade=cv2.CascadeClassifier()
    if not cascade.read(store.getFirstTopLevelNode()):raise RuntimeError('无法加载人脸模型')
    store.release()
    return cascade

class Face:
    def __init__(self,rotation):
        self.det=load_detector()
        self.rotation=rotation
        self.angle=None
        self.box=None
        self.next=0
        self.last=-10
        self.good=False

    def detect(self,img):
        h,w=img.shape[:2]
        s=min(1,640/max(h,w))
        small=cv2.resize(img,None,fx=s,fy=s) if s<1 else img
        gray=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
        size=max(42,min(65,int(min(small.shape[:2])*.27)))
        faces=self.det.detectMultiScale(gray,1.1,4,minSize=(size,size))
        return np.array(max(faces,key=lambda r:r[2]),float)/s if len(faces) else None

    def sample(self,img,t):
        jump=False
        if t>=self.next-1e-6:
            angles=[self.rotation] if self.rotation is not None else ([self.angle] if self.angle is not None else [0,180])
            for a in angles:
                b=self.detect(rotate(img,a))
                if b is not None:
                    self.angle=a
                    if self.box is not None:
                        jump=np.linalg.norm(b[:2]-self.box[:2])>.55*self.box[2]
                    self.box=b if self.box is None or jump else .6*self.box+.4*b
                    self.last=t
                    break
            self.good=b is not None
            self.next=t+(.48 if self.good else .18)
            if t-self.last>GAP:self.box=None
        f=rotate(img,self.angle or self.rotation or 0)
        if self.box is None or t-self.last>GAP:
            return f,[],None,False,jump
        x,y,w,h=np.rint(self.box).astype(int)
        rects=[(x+int(a*w),y+int(b*h),x+int(c*w),y+int(d*h)) for a,b,c,d in REGIONS]
        row=np.array([cv2.mean(f[b:d,a:c])[:3][::-1] for a,b,c,d in rects])
        if np.min(row)<1:return f,[],None,False,jump
        return f,rects,row,self.good,jump

def rotate(f,a):
    if not a:return f
    return cv2.rotate(f,{90:cv2.ROTATE_90_CLOCKWISE,180:cv2.ROTATE_180,270:cv2.ROTATE_90_COUNTERCLOCKWISE}[a])

def overlay(f,rects):
    h,w=f.shape[:2]
    s=min(1.,720/max(h,w))
    img=cv2.resize(f,None,fx=s,fy=s) if s<1 else f
    img=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
    for (a,b,c,d),color in zip(rects,COLORS):
        cv2.rectangle(img,(round(a*s),round(b*s)),(round(c*s),round(d*s)),color,2,cv2.LINE_AA)
    return img

class Segment:
    def __init__(self,start):
        self.start=start
        self.rgb=[]
        self.stream=Stream()
        self.view=None
        self.last=None
        self.closed=False

    def add(self,t,row):
        # Only interpolate between two valid observations of the same segment.
        if self.last is None:self.last=(t,row)
        prev,v=self.last
        while self.start+len(self.rgb)/FS<=t+1e-7:
            at=self.start+len(self.rgb)/FS
            u=np.clip((at-prev)/max(t-prev,1e-10),0,1)
            self.rgb.append(row if abs(t-at)<1e-7 else v+(row-v)*u)
            n=len(self.rgb)
            if n%HOP==0:
                if n<WIN:self.view=(regional_pos(self.rgb),None,None,None,[None]*5,None,0)
                else:self.view=self.stream.update(self.rgb)
        self.last=(t,row)

    def finish(self):
        if self.closed:return
        self.closed=True
        n=len(self.rgb)
        s=self.stream
        if n>=WIN:
            if n>s.last:self.view=s.update(self.rgb,final=True)
            else:
                # An exact hop already committed the stable prefix. Flush the cached tail once.
                s.pulse.extend(s.pending[0])
                s.wide.extend(s.pending[1])
                s.closed=True
                s.pending=np.empty((2,0))
                s.beats.commit(s)
                vals=s.beats.metrics(s.pulse,s.wide,n)
                s.blocks.append([n,n,*s.blocks[-1][2:7],*vals])
                raw,_,weights,center,_,score,_=self.view
                self.view=(raw,np.array(s.pulse[-WIN:]),weights,center,vals,score,n)
            assert len(s.pulse)==n
        self.rgb.clear()

class Session:
    def __init__(self,source):
        self.source=source
        self.frames=[]
        self.segments=[]
        self.active=None
        self.warning=''
        self.fps=0
        self.rotation=None
        self.on_block=None

    def accept(self,t,row,jump=False,found=True):
        if self.active and (jump or row is None or t-self.active.last[0]>GAP):
            self.active.finish()
            if self.on_block and self.active.stream.blocks:self.on_block(self.active)
            self.active=None
        if row is not None:
            if self.active is None:
                self.active=Segment(t)
                self.segments.append(self.active)
            old=len(self.active.stream.blocks)
            self.active.add(t,row)
            if self.on_block and len(self.active.stream.blocks)>old:self.on_block(self.active)
        self.frames.append((t,len(self.segments) if self.active else 0,found))

    def finish(self):
        if self.active:
            self.active.finish()
            if self.on_block and self.active.stream.blocks:self.on_block(self.active)

def open_device(source):
    if isinstance(source,int):
        cap=cv2.VideoCapture(source,cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
        return cap
    return cv2.VideoCapture(str(source))

def run(source,rotation,send,stop,pause,speed,opener=open_device,clock=perf_counter,comparison=None,behavior=None,fusion=None):
    cv2.ocl.setUseOpenCL(False)
    cam=isinstance(source,int)
    session=Session('摄像头 '+str(source) if cam else Path(source).name)
    example=HOME.parent/'数据集/UTA-RLDD/Fold4_part2/45/0.mp4'
    if not cam and rotation in (None,180) and Path(source).resolve()==example.resolve():
        session.rotation=180
        session.fps=FS
        due=perf_counter()
        for n,(img,rects,rgb,found) in enumerate(frames(example),1):
            while pause.is_set() and not stop.is_set():
                sleep(.04)
                due=perf_counter()
            if stop.is_set():break
            t=(n-1)/FS
            if behavior:behavior.push(img,t)
            session.accept(t,np.asarray(rgb),False,found)
            if fusion:fusion.append(behavior,session.active,t)
            seg=session.active
            if send:
                send(overlay(img,rects),t,n,7717,FS,found,seg.view,0.,list(seg.stream.blocks[-120:]))
            if speed[0]:
                due=max(due+1/(FS*speed[0]),perf_counter())
                stop.wait(max(0,due-perf_counter()))
            last=img,rects,t,n,found
        session.finish()
        if send and session.frames:
            img,rects,t,n,found=last
            send(overlay(img,rects),t,n,7717,FS,found,seg.view,0.,list(seg.stream.blocks[-120:]))
        return session
    cap=opener(source)
    try:
        if not cap.isOpened():raise RuntimeError('摄像头连接失败，请在 Windows 设置中允许桌面应用访问摄像头，并关闭占用摄像头的应用' if cam else '无法打开该视频，请检查文件与编码')
        face=Face(rotation)
        fps=0 if cam else cap.get(cv2.CAP_PROP_FPS)
        if not cam and (not np.isfinite(fps) or fps<=0):raise ValueError('视频缺少有效帧率')
        total=0 if cam else int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cam:session.fps=fps
        origin=None
        if cam and comparison:session.on_block=lambda seg:comparison.record(origin,seg)
        due=perf_counter()
        sent=-1
        while not stop.is_set():
            if not cam and pause.is_set():
                sleep(.04)
                due=perf_counter()
                continue
            ok,f=cap.read()
            if not ok:
                if not session.frames:raise RuntimeError('未读取到图像，请检查输入设备或文件')
                if cam:session.warning='摄像头连接中断'
                elif total>0 and len(session.frames)<total-2:session.warning='视频提前结束'
                break
            n=len(session.frames)
            if cam:
                now=clock()
                if origin is None:origin=now
                t=now-origin
                if t>0:session.fps=n/t
            else:
                pts=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
                if not n:first_pts=pts
                t=pts-first_pts
                if not np.isfinite(t) or (n and t<=session.frames[-1][0]):
                    t=max(n/fps,session.frames[-1][0]+1/fps if n else 0)
            img,rects,rgb,found,jump=face.sample(f,t)
            session.rotation=face.angle
            if behavior:behavior.push(img,t)
            session.accept(t,rgb,jump,found)
            if fusion:fusion.append(behavior,session.active,t)
            stamp=perf_counter()
            if send and (stamp-sent>=.055 or n+1==total):
                seg=session.active
                send(overlay(img,rects),t,n+1,total,session.fps,found,seg.view if seg else None,
                     seg.start if seg else None,list(seg.stream.blocks[-120:]) if seg else [])
                sent=stamp
            if not cam and speed[0]:
                due=max(due+1/(fps*speed[0]),stamp)
                stop.wait(min(.25,max(0,due-perf_counter())))
    finally:cap.release()
    session.finish()
    if send and session.frames:
        seg=session.active
        send(overlay(img,rects),t,n+1,total,session.fps,found,seg.view if seg else None,
             seg.start if seg else None,list(seg.stream.blocks[-120:]) if seg else [])
    return session

