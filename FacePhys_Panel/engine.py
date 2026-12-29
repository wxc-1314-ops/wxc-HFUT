"""rppg capture path. Block timestamps are relative seconds."""
from time import perf_counter,sleep
from pathlib import Path
import cv2
import numpy as np
from behavior import Behavior
from seq_backend import SeqModel,SeqPulse
from pulse_metrics import InvalidStep

def rotate(f,a):
    if not a:return f
    return cv2.rotate(f,{90:cv2.ROTATE_90_CLOCKWISE,180:cv2.ROTATE_180,270:cv2.ROTATE_90_COUNTERCLOCKWISE}[a])

def overlay(f,rects):
    s=min(1.,720/max(f.shape[:2]))
    img=cv2.resize(f,None,fx=s,fy=s) if s<1 else f
    img=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
    for j,p in enumerate(rects):
        cv2.polylines(img,[np.rint(p*s).astype('int32')],True,
                      [(255,195,115),(90,202,255),(205,151,253)][0 if j<3 else 1+(j-3)%2],1,cv2.LINE_AA)
    return img

class Session:
    def __init__(self,source,model=None):
        self.model=model
        self.source=source
        self.faults=[]
        self.frames=[]
        self.segments=[]
        self.active=None
        self.warning=''
        self.fps=0
        self.rotation=None
        self.on_block=None

    def accept(self,t,row,jump=False,found=True):
        if self.active and (jump or t-self.active.start-self.active.times[-1]>(.5 if self.model else 2)):
            self.active.finish()
            if self.on_block and self.active.blocks:self.on_block(self.active)
            self.active=None
        if row is not None:
            if self.active is None:
                self.active=SeqPulse(t,self.model,self.fps)
                self.segments.append(self.active)
            old=len(self.active.stream.blocks)
            try:
                self.active.add(t,row)
            except InvalidStep as exc:
                seg=self.active
                dt=t-seg.start-seg.times[-1] if seg.times else 1/seg.rate
                self.faults.append((len(self.frames)+1,t,dt,str(exc)))
                self.model.reset()
                self.model.box=None
                if seg.times:
                    self.finish()
                else:
                    self.segments.pop()
                self.active=None
                self.frames.append((t,0,False))
                self.warning=f'模型异常已隔离 {len(self.faults)} 帧，详见计算日志'
                return False
            if self.on_block and len(self.active.stream.blocks)>old:self.on_block(self.active)
        self.frames.append((t,len(self.segments) if self.active else 0,found))
        return found

    def finish(self):
        if self.active:
            self.active.finish()
            if self.on_block and self.active.stream.blocks:self.on_block(self.active)

    def reset(self):
        self.frames.clear()
        self.segments.clear()
        self.faults.clear()
        self.active=None
        self.warning=''

def open_device(source):
    if isinstance(source,int):
        cap=cv2.VideoCapture(source,cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
        return cap
    return cv2.VideoCapture(str(source))

def run(source,rotation,send,stop,pause,speed,opener=open_device,clock=perf_counter,comparison=None,behavior=None,fusion=None,seek_event=None,seek_target=None):
    cv2.ocl.setUseOpenCL(False)
    cam=isinstance(source,int)
    if behavior is None:
        with Behavior() as tracker:
            return run(source,rotation,send,stop,pause,speed,opener,clock,comparison,tracker,fusion,seek_event,seek_target)
    session=Session('摄像头 '+str(source) if cam else Path(source).name,SeqModel())
    angle=rotation
    cap=opener(source)
    try:
        if not cap.isOpened():raise RuntimeError('摄像头连接失败，请在 Windows 设置中允许桌面应用访问摄像头，并关闭占用摄像头的应用' if cam else '无法打开该视频，请检查文件与编码')

        fps=0 if cam else cap.get(cv2.CAP_PROP_FPS)
        if not cam and (not np.isfinite(fps) or fps<=0):raise ValueError('视频缺少有效帧率')
        total=0 if cam else int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        origin=0.0
        if not cam:
            session.fps=fps
            start_pts=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            if np.isfinite(start_pts):origin=start_pts
            target=float(seek_target[0] or 0.0) if seek_target is not None else 0.0
            if np.isfinite(target) and target>0:
                frame=max(0,min(total-1,int(round(target*fps)))) if total>0 else 0
                cap.set(cv2.CAP_PROP_POS_FRAMES,frame)
                if seek_target is not None:seek_target[0]=0.0
        if cam and comparison:session.on_block=lambda seg:comparison.record(origin,seg)
        due=perf_counter()
        sent=-1
        ui_frame=0
        while not stop.is_set():
            force=False
            if not cam and seek_event is not None and seek_event.is_set():
                target=float(seek_target[0] or 0.0) if seek_target is not None else 0.0
                if not np.isfinite(target):target=0.0
                frame=int(round(max(0.0,target)*fps))
                if total>0:frame=max(0,min(frame,total-1))
                cap.set(cv2.CAP_PROP_POS_FRAMES,frame)
                session.reset()
                if hasattr(behavior,'reset'):behavior.reset()
                if fusion is not None and hasattr(fusion,'reset_analysis'):fusion.reset_analysis()
                if seek_target is not None:seek_target[0]=0.0
                seek_event.clear()
                due=perf_counter();sent=-1;force=True
            if not cam and pause.is_set() and not force:
                sleep(.04)
                due=perf_counter()
                continue
            ok,f=cap.read()
            if not ok:
                if not session.frames:raise RuntimeError('未读取到图像，请检查输入设备或文件')
                if cam:session.warning='摄像头连接中断'
                elif total>0 and ui_frame<total-2:session.warning='视频提前结束'
                break
            n=len(session.frames)
            if cam:
                ui_frame=n+1
                now=clock()
                if origin is None:origin=now
                t=now-origin
                if t>0:session.fps=n/t
            else:
                pts=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
                t=pts-origin
                if not np.isfinite(t) or (n and t<=session.frames[-1][0]):
                    t=session.frames[-1][0]+1/fps if n else max(0.0,pts-origin if np.isfinite(pts) else 0.0)
                ui_frame=int(cap.get(cv2.CAP_PROP_POS_FRAMES))
                if total>0:ui_frame=max(1,min(total,ui_frame))
            if angle is None and n%12==0:
                # Compare independent orientations; FaceMesh can fit an inverted face.
                scores={}
                with Behavior() as probe:
                    for a in (0,180,90,270):
                        if a:probe.mesh.reset()
                        res=probe.mesh.process(cv2.cvtColor(rotate(f,a),cv2.COLOR_BGR2RGB))
                        if res.multi_face_landmarks:
                            lm=res.multi_face_landmarks[0].landmark
                            scores[a]=(lm[152].y-lm[10].y)*(lm[263].x-lm[33].x)
                if scores:angle=max(scores,key=scores.get)
            img=rotate(f,angle or 0)
            session.rotation=angle or 0
            behavior.push(img,t)
            rects,rgb,jump=session.model.crop(img,behavior.landmarks)
            found=rgb is not None
            found=session.accept(t,rgb,jump,found)
            if fusion:fusion.append(behavior,session.active if found else None,t)
            stamp=perf_counter()
            if send and (stamp-sent>=.055 or (not cam and total>0 and ui_frame>=total) or (cam and n+1==total)):
                seg=session.active if found else None
                send(overlay(img,rects),t,ui_frame,total,session.fps,found,seg.view if seg else None,
                     seg.start if seg else None,list(seg.stream.blocks[-120:]) if seg else [])
                sent=stamp
            if not cam and speed[0] and not pause.is_set():
                due=max(due+1/(fps*speed[0]),stamp)
                stop.wait(min(.25,max(0,due-perf_counter())))
    finally:cap.release()
    session.finish()
    if send and session.frames:
        seg=session.active if found else None
        send(overlay(img,rects),t,ui_frame,total,session.fps,found,seg.view if seg else None,
             seg.start if seg else None,list(seg.stream.blocks[-120:]) if seg else [])
    return session

