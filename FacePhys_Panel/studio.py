"""rppg: Windows desktop, local video and camera. All UI updates run on Tk's thread."""
import os,sys,threading,queue,traceback
from pathlib import Path
from collections import deque
import tkinter as tk
from tkinter import filedialog,messagebox
import cv2
from PIL import Image,ImageTk
import numpy as np
from engine import run,rotate
from behavior import Behavior
from fatigue import Fusion
from fatigue_view import FatigueView
from behavior_view import BehaviorView
from wrist import Wrist,Comparison,EMPTY
from export_results import save
from camera_select import select_camera
from local_paths import default_video
from pulse_metrics import SQI_MIN

BG='#09121e'; PANEL='#112030'; INSET='#0d1a29'; INK='#e8f2fc'; GRAY='#9caec1'
MINT='#55e1c0'; BLUE='#65baff'; GOLD='#ffbd70'; PURPLE='#c09fff'; RED='#ff988d'
FONT='Microsoft YaHei UI'
def make_root():
    # Some relocated Windows Conda builds cannot find Tcl using a non-ASCII path.
    old=os.getcwd()
    try:
        lib=Path(sys.prefix)/'Library/lib'
        if (lib/'tcl8.6/init.tcl').exists():
            os.chdir(lib)
            os.environ.update(TCL_LIBRARY='tcl8.6',TK_LIBRARY='tk8.6')
        return tk.Tk()
    finally:os.chdir(old)

def clock(t):
    return '%02d:%02d'%divmod(int(max(t,0)),60)

def box(parent,bg=PANEL):
    return tk.Frame(parent,bg=bg,bd=0)

def label(parent,text,size=10,fg=INK,bold=False,**opts):
    return tk.Label(parent,text=text,bg=parent['bg'],fg=fg,font=(FONT,size,'bold' if bold else 'normal'),bd=0,**opts)

def button(parent,text,cmd,primary=False):
    return tk.Button(parent,text=text,command=cmd,bg=MINT if primary else '#23394e',fg=BG if primary else INK,
        activebackground='#87f0da',activeforeground=BG,disabledforeground='#60798d',relief='flat',bd=0,
        font=(FONT,10,'bold'),cursor='hand2',padx=13,pady=7)

def field(parent,var,choices,width):
    w=tk.OptionMenu(parent,var,*choices)
    w.configure(width=width,bg='#23394e',activebackground='#34546c',activeforeground=INK,fg=INK,bd=0,highlightthickness=0,font=(FONT,10))
    w['menu'].configure(bg=PANEL,fg=INK,font=(FONT,10))
    return w

def plot(c,x,y,w,h,data,color,hr=False,reference=None):
    for i in range(5):
        c.create_line(x+i*w/4,y,x+i*w/4,y+h,fill='#1c3246')
    for i in range(3):
        c.create_line(x,y+i*h/2,x+w,y+i*h/2,fill='#25394c')
    if data is None or not len(data):return
    z=np.asarray(data,float)
    ref=np.asarray(reference,float) if reference is not None else np.array([])
    both=np.concatenate([z,ref])
    if not np.isfinite(both).any():return
    if hr:
        lo=min(65,5*np.floor((np.nanmin(both)-3)/5))
        hi=max(105,5*np.ceil((np.nanmax(both)+3)/5))
        for i in range(3):
            c.create_text(x-8,y+i*h/2,text='%g'%(hi-(hi-lo)*i/2),fill=GRAY,font=('Consolas',9),anchor='e')
    xs=np.linspace(x,x+w,len(z))
    for a,col in [(z,color),(ref,GOLD)]:
        if not len(a):continue
        ys=y+h*(hi-a)/(hi-lo) if hr else y+h*(.5-.46*a/max(1e-9,np.nanmax(abs(a))))
        valid=np.flatnonzero(np.isfinite(a))
        for group in np.split(valid,np.flatnonzero(np.diff(valid)>1)+1):
            if len(group)>1:c.create_line(*np.c_[xs[group],ys[group]].ravel(),fill=col,width=2)
            if len(group):
                k=group[-1]
                c.create_oval(xs[k]-2,ys[k]-2,xs[k]+2,ys[k]+2,fill=col,outline='')

class Studio:
    def __init__(self,root):
        self.root=root
        root.title('rppg  ·  心率防突变版  ·  非接触式生理信号检测')
        root.configure(bg=BG)
        width=min(1240,root.winfo_screenwidth()-36)
        height=min(875,root.winfo_screenheight()-85)
        root.geometry(f'{width}x{height}')
        root.minsize(970,630)
        self.mail=deque(maxlen=1)
        self.events=queue.Queue()
        self.stop=threading.Event(); self.pause=threading.Event()
        self.speed=[1]; self.busy=False; self.closing=False
        self.folder=None; self.packet=None
        self.path=default_video()
        self.seek_event=threading.Event()
        self.seek_target=[0.0]
        self.seeking=False
        self.preview_seeked=False
        self.video_duration=0.0
        self.video_fps=0.0
        self.seek_value=0.0
        page=box(root,BG);page.pack(fill='both',expand=True,padx=18,pady=10)
        top=box(page,BG);top.pack(fill='x',pady=(0,9))
        self.brand=tk.Label(top,text='rppg',bg=BG,fg=MINT,font=(FONT,16,'bold'))
        self.brand.pack(side='left',padx=(0,12))
        self.status=label(top,'●  准备就绪',10,MINT,True);self.status.pack(side='right')
        self.behavior=Behavior()
        self.fusion=Fusion()
        self.tabs=[]
        for index,title in enumerate(('生理特征','行为特征','疲劳判定')):
            tab=button(top,title,lambda i=index:self.select_tab(i))
            tab.pack(side='left',padx=3)
            self.tabs.append(tab)
        self.wrist=Wrist()
        self.comparison=None
        button(top,'连接手环',self.link).pack(side='left',padx=12)
        self.wrist_state=label(top,'未连接',9,GOLD)
        self.wrist_state.pack(side='left')
        root.after(500,self.refresh_band)
        root.bind('<Destroy>',lambda e:self.wrist.close() if e.widget is root else None)
        bar=box(page);bar.pack(fill='x',ipady=8)
        self.source=tk.StringVar(value='离线视频')
        self.angle=tk.StringVar(value='自动')
        self.rate=tk.StringVar(value='1×')
        self.mode=field(bar,self.source,['离线视频','电脑摄像头'],10)
        self.mode.pack(side='left',padx=8)
        self.slots=box(bar);self.slots.pack(side='left',expand=True,fill='x')
        self.pick=button(self.slots,'选择视频',self.choose)
        self.file=label(self.slots,'',10,GRAY,anchor='w',width=11)
        self.devlabel=label(self.slots,'自动连接前置摄像头',10,GRAY)
        self.source.trace_add('write',self.switch)
        self.rotation=field(bar,self.angle,['自动','0°','90°','180°','270°'],5)
        label(bar,'旋转',9,GRAY).pack(side='left')
        self.rotation.pack(side='left',padx=5)
        self.play=field(bar,self.rate,['1×','2×','4×','最快'],5)
        self.play.pack(side='left',padx=3)
        self.rate.trace_add('write',lambda *_:self.speed.__setitem__(0,{'1×':1,'2×':2,'4×':4,'最快':0}[self.rate.get()]))
        self.start=button(bar,'开始检测',self.begin,True)
        self.hold=button(bar,'暂停',self.toggle)
        self.end=button(bar,'结束并保存',self.finish)
        for b in (self.start,self.hold,self.end):b.pack(side='left',padx=4)
        self.end.pack_configure(padx=(4,9))
        footer=box(page,BG);footer.pack(side='bottom',fill='x',pady=(8,0))
        self.result=button(footer,'打开结果',self.open_result)
        self.result.pack(side='right');self.result.config(state='disabled')
        self.notice=label(footer,'仅供算法研究  ·  无同步设备验证  ·  本地处理，不保存摄像画面',9,GRAY,anchor='w')
        self.notice.pack(side='left',expand=True,fill='x')
        main=box(page,BG);main.pack(fill='both',expand=True,pady=(10,0))
        main.columnconfigure(0,weight=45,uniform='a');main.columnconfigure(1,weight=55,uniform='a')
        main.rowconfigure(0,weight=64,uniform='r')
        main.rowconfigure(1,minsize=119)
        main.rowconfigure(2,weight=36,uniform='r')
        left=box(main);left.grid(row=0,column=0,sticky='nsew',padx=(0,5))
        header=box(left);header.pack(fill='x',padx=13,pady=7)
        label(header,'输入画面',11,INK,True).pack(side='left')
        self.face=label(header,'等待输入',9,GRAY);self.face.pack(side='right')
        self.frameinfo=label(left,'自动识别人脸  ·  请保持正面、均匀光照',9,GRAY)
        self.frameinfo.pack(side='bottom',pady=5)
        self.seekbox=box(left)
        self.seekbox.pack(side='bottom',fill='x',padx=10,pady=(0,3))
        self.seek=tk.Canvas(self.seekbox,bg=BG,height=22,highlightthickness=0)
        self.seek.pack(side='left',fill='x',expand=True)
        self.seek_time=label(self.seekbox,'00:00 / 00:00',9,GRAY,width=13)
        self.seek_time.pack(side='right',padx=(8,0))
        self.seek.bind('<Configure>',lambda _:self.draw_seek())
        self.seek.bind('<Button-1>',self.seek_click)
        self.seek.bind('<B1-Motion>',self.seek_drag)
        self.seek.bind('<ButtonRelease-1>',self.seek_release)
        self.screen=tk.Canvas(left,bg=INSET,highlightthickness=0)
        self.screen.pack(fill='both',expand=True,padx=10)
        self.waves=tk.Canvas(main,bg=PANEL,highlightthickness=0)
        self.waves.grid(row=0,column=1,sticky='nsew',padx=(5,0))
        strip=box(main,BG);strip.grid(row=1,column=0,columnspan=2,sticky='nsew',pady=9)
        self.cards=[]
        self.refs=[]
        for i,(key,unit) in enumerate([('HR','bpm'),('AVNN','ms'),('SDNN','ms'),('RMSSD','ms'),('LF/HF','比值')]):
            strip.columnconfigure(i,weight=1,uniform='c')
            pane=box(strip);pane.grid(row=0,column=i,sticky='nsew',padx=(0 if not i else 5,0 if i==4 else 5))
            label(pane,('PRV ' if i else '')+key+'  '+unit,10,GRAY,True).pack(anchor='w',padx=15,pady=(6,0))
            v=label(pane,'—',16,MINT if not i else INK,True);v.pack(anchor='w',padx=15,pady=(0,6))
            self.cards.append(v)
            ref=label(pane,'手环  —',9,GOLD)
            ref.pack(anchor='w',padx=14)
            self.refs.append(ref)
        self.trend=tk.Canvas(main,bg=PANEL,highlightthickness=0)
        self.trend.grid(row=2,column=0,columnspan=2,sticky='nsew')
        self.physiology=(self.waves,strip,self.trend)
        self.behavior_view=BehaviorView(main,lambda:self.behavior)
        self.fatigue_view=FatigueView(main,lambda:self.fusion)
        self.select_tab(0)
        self.switch()
        self.controls(False)
        root.bind('<space>',lambda e:self.toggle() if self.hold['state']=='normal' else None)
        root.bind('<Return>',lambda e:self.begin() if not self.busy else None)
        root.bind('<Escape>',lambda e:self.finish() if self.end['state']=='normal' else None)
        root.protocol('WM_DELETE_WINDOW',self.close)
        self.screen.bind('<Configure>',lambda _:self.draw_video())
        self.waves.bind('<Configure>',lambda _:self.draw_signals())
        self.trend.bind('<Configure>',lambda _:self.draw_signals())
        root.after(40,self.poll)

    def select_tab(self,index):
        for i,b in enumerate(self.tabs):
            b.config(bg=MINT if i==index else '#23394e',fg=BG if i==index else INK)
        for widget in self.physiology:
            if index:widget.grid_remove()
            else:widget.grid()
        self.behavior_view.visible(index==1)
        self.fatigue_view.visible(index==2)
        if not index:self.root.after_idle(self.draw_signals)

    def link(self):
        try:self.wrist.start()
        except Exception as e:messagebox.showerror('手环连接失败',str(e))

    def refresh_band(self):
        self.wrist_state.configure(text=self.wrist.live())
        self.root.after(750,self.refresh_band)

    def switch(self,*_):
        self.cam=self.source.get()=='电脑摄像头'
        for w in self.slots.winfo_children():w.pack_forget()
        if self.cam:
            self.devlabel.config(text='自动连接前置摄像头')
            self.devlabel.pack(side='left',padx=5)
        else:
            self.pick.pack(side='left')
            self.file.config(text='  '+(self.path.parent.name+' / '+self.path.name)[-18:] if self.path else '  尚未选择')
            self.file.pack(side='left',fill='x',expand=True)
        self.play.config(state='disabled' if self.cam else 'normal')
        if self.cam:
            self.video_duration=0.0; self.video_fps=0.0; self.seek_value=0.0; self.draw_seek()
        else:self.update_video_info()
        if self.cam and not self.busy:
            self.begin()

    def update_video_info(self):
        self.video_duration=0.0; self.video_fps=0.0; self.seek_value=0.0
        self.preview_seeked=False
        if self.path and self.path.is_file():
            cap=cv2.VideoCapture(str(self.path))
            try:
                if cap.isOpened():
                    fps=float(cap.get(cv2.CAP_PROP_FPS)); frames=float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    if np.isfinite(fps) and fps>0 and np.isfinite(frames) and frames>0:
                        self.video_fps=fps; self.video_duration=frames/fps
            finally:cap.release()
        self.draw_seek()

    def seek_from_x(self,x):
        w=max(self.seek.winfo_width(),2); pad=10
        frac=min(1.0,max(0.0,(x-pad)/max(1,w-2*pad)))
        return frac*self.video_duration

    def draw_seek(self):
        c=self.seek; c.delete('all')
        w=max(c.winfo_width(),2); h=max(c.winfo_height(),2); y=h/2; pad=10
        c.create_line(pad,y,w-pad,y,fill='#28435a',width=4,capstyle='round')
        if not getattr(self,'cam',False) and self.video_duration>0:
            frac=min(1.0,max(0.0,self.seek_value/self.video_duration))
            x=pad+frac*(w-2*pad)
            c.create_line(pad,y,x,y,fill=MINT,width=4,capstyle='round')
            c.create_oval(x-6,y-6,x+6,y+6,fill=MINT,outline=BG,width=2)
        else:
            c.create_text(w/2,y,text='实时摄像头 · 无进度条' if getattr(self,'cam',False) else '请选择离线视频',
                          fill=GRAY,font=(FONT,9))
        self.seek_time.config(text=f'{clock(self.seek_value)} / {clock(self.video_duration)}')

    def seek_click(self,event):
        if self.cam or self.video_duration<=0:return
        self.seeking=True; self.seek_value=self.seek_from_x(event.x); self.draw_seek()

    def seek_drag(self,event):
        if not self.seeking or self.cam or self.video_duration<=0:return
        self.seek_value=self.seek_from_x(event.x); self.draw_seek()

    def seek_release(self,event):
        if not self.seeking:return
        self.seeking=False
        if self.cam or self.video_duration<=0:return
        sec=min(self.video_duration,max(0.0,self.seek_value))
        self.seek_value=sec; self.draw_seek()
        if self.busy:
            self.seek_target[0]=sec; self.seek_event.set()
            self.status.config(text='●  跳转中',fg=MINT)
            self.notice.config(text=f'已跳转到 {clock(sec)}，将从该位置重新分析并清空之前结果')
        else:
            self.preview_seeked=True
            self.show_preview(sec)
            self.status.config(text='●  已定位到 '+clock(sec),fg=MINT)

    def show_preview(self,seconds):
        if not self.path or not self.path.is_file():return
        cap=cv2.VideoCapture(str(self.path))
        try:
            if not cap.isOpened():return
            fps=float(cap.get(cv2.CAP_PROP_FPS)); frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not np.isfinite(fps) or fps<=0:return
            idx=min(max(0,int(round(seconds*fps))),max(0,frames-1)) if frames>0 else 0
            cap.set(cv2.CAP_PROP_POS_FRAMES,idx)
            ok,frame=cap.read()
            if not ok:return
        finally:cap.release()
        if self.angle.get()!='自动':frame=rotate(frame,int(self.angle.get()[:-1]))
        rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        total=max(frames,0)
        self.packet=(rgb,idx/fps if fps else seconds,idx+1,total,fps,True,None,None,[],True)
        self.draw_video()

    def choose(self):
        p=filedialog.askopenfilename(title='选择检测视频',filetypes=[('视频','*.mp4 *.mov *.avi *.mkv *.m4v *.webm'),('全部','*.*')])
        if p:self.path=Path(p);self.switch()

    def controls(self,busy):
        self.busy=busy
        for w in (self.mode,self.pick,self.rotation,self.start):w.config(state='disabled' if busy else 'normal')
        self.hold.config(state='normal' if busy and not self.cam else 'disabled',text='暂停')
        self.end.config(state='normal' if busy else 'disabled')

    def begin(self):
        if self.busy:return
        if self.cam and not messagebox.askokcancel('摄像头访问','允许 rppg 使用前置摄像头进行实时检测？',parent=self.root):
            self.source.set('离线视频')
            return
        if not self.cam and not self.path:self.choose()
        if not self.cam and not self.path:return
        self.behavior=Behavior()
        self.fusion=Fusion()
        self.stop.clear();self.pause.clear();self.mail.clear()
        self.seek_event.clear()
        start_at=self.seek_value if (not self.cam and self.preview_seeked) else 0.0
        self.seek_target[0]=start_at
        self.preview_seeked=False
        if not self.cam:
            self.seek_value=start_at; self.draw_seek()
        self.comparison=Comparison(self.wrist) if self.cam else None
        self.packet=None
        self.result.config(state='disabled')
        self.draw_video();self.draw_signals()
        self.face.config(text='正在连接');self.frameinfo.config(text='正在读取输入')
        self.controls(True)
        self.status.config(text='●  检测中',fg=MINT)
        self.notice.config(text='rppg · 15 秒首窗 / 每 7.5 秒更新 / 30 秒 PRV / 90 秒 LF/HF')
        source=None if self.cam else self.path
        angle=None if self.angle.get()=='自动' else int(self.angle.get()[:-1])
        threading.Thread(target=self.work,args=(source,angle),daemon=True).start()

    def work(self,source,angle):
        try:
            if source is None:
                source,name=select_camera()
                if self.stop.is_set():
                    self.events.put(('cancelled',))
                    return
                self.events.put(('device',name))
            def send(*args):self.mail.append(args)
            self.fusion.load(self.cam,self.wrist)
            with self.behavior as tracker:
                s=run(source,angle,send,self.stop,self.pause,self.speed,comparison=self.comparison,behavior=tracker,fusion=self.fusion,
                      seek_event=None if self.cam else self.seek_event,seek_target=None if self.cam else self.seek_target)
                tracker.finish(s.fps)
            if not s.frames:
                self.events.put(('error','没有收到输入帧'));return
            self.events.put(('saving',))
            folder,msg=save(s)
            tracker.save(folder)
            self.fusion.save(folder)
            if self.comparison:
                self.comparison.save(folder)
                msg+='  ·  已导出同窗对比'
            self.events.put(('done',folder,(s.warning+'  ' if s.warning else '')+msg))
        except Exception as ex:
            traceback.print_exc()
            self.events.put(('error',str(ex)))

    def toggle(self):
        if not self.busy or self.cam or self.stop.is_set():return
        if self.pause.is_set():
            self.pause.clear();self.hold.config(text='暂停');self.status.config(text='●  检测中')
        else:
            self.pause.set();self.hold.config(text='继续');self.status.config(text='Ⅱ  已暂停')

    def finish(self):
        self.stop.set();self.pause.clear()
        self.end.config(state='disabled');self.hold.config(state='disabled')
        self.status.config(text='●  正在结束')

    def open_result(self):
        if self.folder:os.startfile(str(self.folder))

    def close(self):
        if not self.busy:self.root.destroy();return
        if not self.closing and messagebox.askyesno('结束检测','结束本次检测，保存已有数据并退出？'):
            self.closing=True;self.finish()

    def poll(self):
        if self.busy and self.fusion.live and self.fusion.alarm and self.fusion.enabled:self.status.config(text=("●  注意疲劳","●  建议休息","●  请安全停下休息")[self.fusion.alerts.level-1],fg=RED)
        elif self.status.cget("text") in ("●  注意疲劳","●  建议休息","●  请安全停下休息"):self.status.config(text="●  检测中",fg=MINT)
        if self.mail:
            prev=self.packet
            self.packet=self.mail.pop()
            if not self.cam and not self.seeking and self.video_duration>0:
                self.seek_value=min(self.video_duration,max(0.0,self.packet[1]))
                self.draw_seek()
            if self.status.cget("text")=="●  跳转中":
                self.status.config(text='Ⅱ  已暂停' if self.pause.is_set() else '●  检测中',fg=MINT)
            self.draw_video()
            if not prev or prev[6] is not self.packet[6] or prev[7]!=self.packet[7]:self.draw_signals()
        while not self.events.empty():
            e=self.events.get()
            if e[0]=='device':
                self.devlabel.config(text=e[1])
                continue
            if e[0]=='cancelled':
                self.controls(False)
                self.status.config(text='●  已停止')
                if self.closing:self.root.destroy();return
                continue
            if e[0]=='saving':
                self.end.config(state='disabled');self.hold.config(state='disabled')
                self.status.config(text='●  正在导出')
                self.notice.config(text='正在计算逐帧指标并保存 Excel、曲线图，请稍候')
                continue
            self.controls(False)
            if e[0]=='done':
                self.folder=e[1];self.result.config(state='normal')
                self.status.config(text='●  已保存',fg=MINT)
                self.notice.config(text=e[2]+'   ·   '+self.folder.name+'   ·   仅供研究')
            else:
                self.status.config(text='●  检测未完成',fg=RED)
                self.face.config(text='输入不可用',fg=RED)
                self.notice.config(text=e[1][:78])
                if not self.closing:messagebox.showerror('检测提示',e[1])
            if self.closing:self.root.destroy();return
        self.root.after(30,self.poll)

    def draw_video(self):
        c=self.screen;c.delete('all')
        x,y=max(c.winfo_width(),2),max(c.winfo_height(),2)
        if self.packet is None:
            for a,b in [(1,1),(-1,1),(1,-1),(-1,-1)]:
                u,v=x/2+a*48,y/2+b*38-20
                c.create_line(u-16*a,v,u,v,u,v-16*b,fill='#396277',width=2)
            c.create_oval(x/2-13,y/2-43,x/2+13,y/2-17,outline='#7393aa',width=2)
            c.create_arc(x/2-23,y/2-12,x/2+23,y/2+18,start=0,extent=180,style='arc',outline='#7393aa',width=2)
            c.create_text(x/2,y/2+48,text='选择视频后开始检测，或点击「电脑摄像头」',fill=GRAY,font=(FONT,10))
            return
        img,t,n,total,fps,found,view,start,history=self.packet[:9]
        preview=len(self.packet)>9 and self.packet[9]
        if preview:state,col='视频预览',GRAY
        elif start is None:state,col='未找到人脸',GOLD
        elif not found:state,col='短时沿用人脸框',GOLD
        else:state,col='●  已定位',MINT
        self.face.config(text=state,fg=col)
        count=f'{n} / {total}' if total>0 else str(n)
        self.frameinfo.config(text=f'{clock(t)}     ·     {count} 帧     ·     {fps:.1f} fps'+('    低帧率' if fps and fps<12.5 else ''))
        f=Image.fromarray(img)
        scale=min(x/f.width,y/f.height)
        self.img=ImageTk.PhotoImage(f.resize((max(1,int(f.width*scale)),max(1,int(f.height*scale))),Image.Resampling.BILINEAR))
        c.create_image(x/2,y/2,image=self.img)
        if total>0:c.create_line(0,y-2,x*min(1,n/total),y-2,fill=MINT,width=3)

    def draw_signals(self):
        c=self.waves;c.delete('all')
        t,start,view,history=0,None,None,[]
        if self.packet:
            t=self.packet[1];view,start,history=self.packet[6:9]
        raw,pulse,weights,center,vals,score,end=view or (None,None,None,None,None,None,0)
        w,h=c.winfo_width(),c.winfo_height()
        def text(x,y,s,color=INK,size=10,anchor='w'):
            c.create_text(x,y,text=s,anchor=anchor,fill=color,font=(FONT,size))
        text(16,21,'rppg'+'   /   脉搏波',INK,11)
        text(w-16,21,'最近 20 秒    ·    相对幅值',GRAY,9,'e')
        dy=max(26,(h-90)/2)
        waves=[('原始',raw[0] if raw is not None else None,BLUE),('处理后',pulse,MINT)]
        for j,(name,z,col) in enumerate(waves):
            y=46+j*dy
            text(16,y+dy*.37,name,col)
            plot(c,82,y,w-102,dy*.77,z,col)
        if end:
            text(16,h-19,f'短窗 SQI  {score:.2f}    ·    指标至 '+clock(start+end)+'    ·    橙色仅供诊断',MINT if score>SQI_MIN else GOLD,10)
        else:text(16,h-19,'等待人脸输入' if start is None else '正在积累波形',GRAY,10)
        paired=self.comparison.values if self.comparison else {}
        refs=paired.get((start,end),EMPTY)
        for i,card in enumerate(self.cards):
            wrist=refs[i]
            caption='手环  —' if wrist is None else f'手环 {wrist:.2f}'
            if wrist is not None and vals and vals[i] is not None and not vals.flags[i].startswith(('低质','C')):
                caption+=f'   Δ {vals[i]-wrist:+.2f}'
            self.refs[i].configure(text=caption)
            v=vals[i] if vals else None
            sec=90 if i==4 else (15 if i==0 else 30)
            if v is None:
                msg='—' if start is None else ('信号不足 · '+vals.flags[i].split('、')[0] if vals is not None and end>=sec else f'等待 {sec} 秒信号')
                card.configure(text=msg,fg=GRAY,font=(FONT,10))
            else:
                flag=vals.flags[i]
                color=GOLD if flag.startswith(('低质','C')) else MINT if flag.startswith('A') else BLUE
                card.configure(text=f'{v:.2f}  {flag}',fg=color,font=(FONT,10,'bold'))
        c=self.trend;c.delete('all')
        w,h=c.winfo_width(),c.winfo_height()
        text(16,20,'心率趋势   /   bpm',INK,11)
        text(w-15,20,'青色 摄像头   /   黄色 手环 PPG     Δ 摄像头减手环   ·   仅供研究' if self.comparison else '离线视频   ·   不配对实时手环   ·   仅供研究',GRAY,9,'e')
        data=[row for row in history if row[1]>=15]
        plot(c,56,46,w-85,h-72,[row[7] for row in data],MINT,True,[paired.get((start,row[1]),EMPTY)[0] for row in data])
        if data:
            text(56,h-11,clock(start+data[0][1]),GRAY,9)
            text(w-23,h-11,clock(start+data[-1][1]),GRAY,9,'e')
        else:text(w/2,h*.56,'等待有效脉搏间期',GRAY,10,'center')

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description='rppg')
    parser.add_argument('--demo',action='store_true',help='自动开始；没有默认视频时弹出选择窗口')
    parser.add_argument('--video',help='指定默认检测视频路径')
    args,_=parser.parse_known_args()
    root=make_root()
    app=Studio(root)
    if args.video:
        video=Path(args.video).expanduser()
        if video.is_file():
            app.path=video
            app.switch()
        else:
            root.after(100,lambda:messagebox.showerror('视频不存在',f'找不到视频文件：\n{video}',parent=root))
    def demo():
        if not app.path:app.choose()
        if app.path:app.begin()
    if args.demo:root.after(250,demo)
    root.mainloop()

