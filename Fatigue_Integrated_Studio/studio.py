from bridge import *
import tkinter as tk
from tkinter import ttk,filedialog,messagebox
from PIL import Image,ImageTk
import queue,traceback
from views import *
def root_window():
    old=os.getcwd()
    try:
        lib=Path(sys.prefix)/'Library/lib'
        if (lib/'tcl8.6/init.tcl').exists():
            os.chdir(lib)
            os.environ.update(TCL_LIBRARY='tcl8.6',TK_LIBRARY='tk8.6')
        return tk.Tk()
    finally:os.chdir(old)
class App:
    def __init__(self,r):
        self.r=r;r.title('多模态疲劳检测与腕表联动研究平台')
        r.geometry('1250x700');r.minsize(1000,580);r.configure(bg=BG)
        r.option_add('*Font',('Microsoft YaHei UI',-13))
        style=ttk.Style();style.theme_use('clam')
        style.configure('TCombobox',padding=5,arrowcolor=FG,bordercolor=P)
        style.map('TCombobox',fieldbackground=[('disabled',P),('readonly',P)],foreground=[('disabled',M),('readonly',FG)],background=[('disabled',P),('readonly',P)])
        style.configure('Horizontal.TProgressbar',background=A,troughcolor=P,borderwidth=0,thickness=4)
        self.q=queue.Queue()
        self.busy=self.ready=self.closing=self.connecting=False
        self.file=None;self.band=Band();self.tab=0;self.zoom=None;self.photo=None
        self.s=Session(None)
        def bar():
            b=tk.Frame(r,bg=BG);b.pack(fill='x',padx=14,pady=4);return b
        def label(b,t,c=FG,size=13):
            x=tk.Label(b,text=t,bg=BG,fg=c,font=('Microsoft YaHei UI',-size,'bold'));x.pack(side='left',padx=5);return x
        def button(b,t,fn,primary=False):
            x=tk.Button(b,text=t,command=fn,relief='flat',bd=0,padx=10,pady=6,bg=A if primary else P,fg=BG if primary else FG,activebackground=BLUE,disabledforeground='#587183')
            x.pack(side='left',padx=3);return x
        def menu(b,values,w,fn):
            x=ttk.Combobox(b,values=values,state='readonly',width=w)
            x.current(0);x.pack(side='left',padx=3);x.bind('<<ComboboxSelected>>',fn);return x
        b=bar();label(b,'多模态疲劳检测与腕表联动研究平台',A,18)
        self.model=menu(b,list(p.CHOICES),12,self.change)
        self.info=label(b,'加载中',M)
        self.watch=button(b,'连接腕表',self.connect);self.bandtext=label(b,'未连接',Y)
        b=bar();self.filebtn=button(b,'选择视频',self.choose)
        self.cam=button(b,'电脑摄像头',self.camera)
        label(b,'旋转',M);self.rot=menu(b,['自动','0','90','180','270'],5,None)
        self.speed=menu(b,['1×','2×','4×','最快','0.5×'],5,self.rate)
        self.go=button(b,'开始检测',self.start,True)
        self.hold=button(b,'暂停',self.pause)
        self.end=button(b,'结束并保存',self.stop)
        button(b,'打开结果',self.open)
        self.msg=label(b,'等待输入',A)
        b=bar()
        self.tabs=[button(b,x,lambda i=i:self.select(i)) for i,x in enumerate(['面部行为特征','生理特征','疲劳状态判定','腕表联动记录'])]
        self.range=menu(b,['1 分钟','30 秒','3 分钟','5 分钟','全部'],8,None)
        self.mark=tk.BooleanVar(value=True);self.sound=tk.BooleanVar(value=True)
        for name,var in [('标注',self.mark),('提醒联动',self.sound)]:
            tk.Checkbutton(b,text=name,variable=var,command=self.options,fg=FG,bg=BG,selectcolor=P,activebackground=P,activeforeground=A).pack(side='left')
        button(b,'停止提醒',self.mute)
        self.c=tk.Canvas(r,bg=BG,highlightthickness=0);self.c.pack(fill='both',expand=True,padx=14,pady=4)
        self.c.bind('<Button-1>',self.click)
        self.progress=ttk.Progressbar(r);self.progress.pack(fill='x',padx=14)
        b=bar();self.foot=label(b,'Multimodal Fatigue Detection Studio',M)
        self.select(0);self.change();r.protocol('WM_DELETE_WINDOW',self.close)
        self.tick()
    def worker(self,key,fn):
        def task():
            try:self.q.put((key,fn(),None))
            except Exception as e:traceback.print_exc();self.q.put((key,None,str(e)))
        threading.Thread(target=task,daemon=True).start()
    def change(self,e=None):
        self.threshold=None;self.ready=False;self.info.config(text='正在核验权重…')
        self.model.config(state='disabled')
        self.s=Session(None,p.CHOICES[self.model.get()])
        self.worker('model',lambda:load(self.s.model)[0].threshold)
    def choose(self):
        f=filedialog.askopenfilename(filetypes=[('视频','*.mp4 *.mov *.avi *.mkv *.m4v'),('全部','*.*')])
        if f:self.file=Path(f);self.msg.config(text=self.file.name[:18])
    def camera(self):
        if self.ready and messagebox.askokcancel('摄像头权限','允许使用电脑前置摄像头并开始检测？不会保存原始录像。'):self.start(True)
    def start(self,live=False,limit=0):
        if self.busy or not self.ready:return
        if not live and not self.file:self.choose()
        if not live and not self.file:return
        self.busy=True
        self.s=Session(0 if live else self.file,p.CHOICES[self.model.get()],self.band)
        self.options();self.rate();self.msg.config(text='正在打开输入');self.controls()
        rot='auto' if self.rot.current()==0 else self.rot.get()
        self.worker('done',lambda:self.s.run(rot,limit))
    def controls(self):
        for b in (self.go,self.filebtn,self.cam):b.config(state='normal' if self.ready and not self.busy else 'disabled')
        for b in (self.hold,self.end):b.config(state='normal' if self.busy and not self.s.snap.get('saving') else 'disabled')
        self.hold.config(text='继续' if self.s.pause.is_set() else '暂停')
        for b in (self.rot,self.model):b.config(state='readonly' if self.ready and not self.busy else 'disabled')
        self.speed.config(state='disabled' if self.busy and self.s.live else 'readonly')
    def options(self):
        self.s.overlay=self.mark.get();self.s.alert.enabled=self.sound.get()
    def mute(self):self.sound.set(False);self.options()
    def stop(self):self.s.stop.set();self.s.pause.clear()
    def pause(self):
        if self.s.pause.is_set():self.s.pause.clear()
        else:self.s.pause.set()
    def rate(self,e=None):self.s.speed=[1,2,4,0,.5][self.speed.current()]
    def select(self,i):
        self.tab=i;self.zoom=None
        for j,x in enumerate(self.tabs):x.config(bg=A if i==j else P,fg=BG if i==j else FG)
    def click(self,e):
        if self.tab<2 and e.y>self.c.winfo_height()-92:
            idx=min(4,e.x*5//self.c.winfo_width())
            self.zoom=None if idx==self.zoom else idx
    def open(self):
        path=self.s.folder or HOME/'results';path.mkdir(exist_ok=True);os.startfile(path)
    def connect(self):
        if self.connecting:return
        self.connecting=True
        if self.band.process and self.band.process.poll()==None:self.worker('band',self.band.close)
        else:self.worker('band',self.band.start)
    def close(self):
        self.closing=True
        if self.busy:self.stop()
    def tick(self):
        while not self.q.empty():
            k,v,err=self.q.get()
            if k=='band':self.connecting=False
            if k=='model':
                self.ready=not err;self.threshold=v
                self.info.config(text='加载失败' if err else f'已加载   CPU   900 × 10   60 s   阈值 {v:g}')
                if err:self.model.config(state='readonly')
                if not err and '--demo' in sys.argv:
                    sys.argv.remove('--demo');self.file=demo();self.speed.current(3);self.start()
            if k=='done':self.busy=False;self.msg.config(text='导出失败' if err else '已保存')
            if err and not self.closing:messagebox.showerror('操作失败',err)
        if self.closing and not self.busy and not self.connecting:
            self.band.close();self.r.destroy();return
        s=self.s;x=s.snap
        if self.busy:self.msg.config(fg=Y if s.live and s.snap.get('t',0)-s.alert.last<3 else A,text='疲劳提醒' if s.live and s.snap.get('t',0)-s.alert.last<3 else '导出中' if x.get('saving') else '暂停' if s.pause.is_set() else '检测中' if x else '初始化')
        self.controls()
        if not self.ready and self.info.cget('text')=='加载失败':self.model.config(state='readonly')
        self.watch.config(text='断开腕表' if self.band.process and self.band.process.poll()==None else '连接腕表')
        self.bandtext.config(text='接收中' if self.band.fresh() else self.band.state[:12])
        self.progress['value']=100*x.get('n',0)/(x.get('total') or 1) if not s.live else 0
        self.foot.config(text=f"Multimodal Fatigue Detection Studio     /     {x.get('mode','等待')}    {clock(x.get('t',0))} / {clock(s.total/s.fps) if s.fps and not s.live else '实时' if s.live else '—'}    {x.get('n',0)} / {x.get('total') or '—'} 帧     {s.fps:.2f} fps    {x.get('angle') or 0}°     ·     仅限研究    本地处理    刺激控制禁用")
        try:render(self)
        except Exception:traceback.print_exc()
        self.r.after(100,self.tick)
if __name__=='__main__':
    root=root_window();app=App(root);root.mainloop()

