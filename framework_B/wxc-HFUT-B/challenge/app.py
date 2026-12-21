"""HFUT PC workbench. Hardware and camera only open after a deliberate click."""
import os,queue,sys,subprocess,threading,traceback
import tkinter as tk
from tkinter import ttk,filedialog,messagebox
from collections import deque
from PIL import Image,ImageTk
from score_panel import WholePlot
from pipeline import run,ROOT,RAW,OUTPUT,PANEL,Wrist,default_video,DEMO,CHOICES

BG='#091824'; CARD='#112739'; TEXT='#f0f6f8'; DIM='#98b4c5'; ACC='#54dec4'; GOLD='#f9c559'
FONT='Microsoft YaHei UI'
class Panel:
    def __init__(self,root):
        self.root=root
        root.title('HFUT  ·  B 版单目疲劳检测研究台')
        height=max(655,min(730,root.winfo_screenheight()-106))
        root.geometry(f'{max(960,min(1100,root.winfo_screenwidth()-35))}x{height}')
        root.minsize(950,655)
        root.configure(bg=BG)
        self.queue=queue.Queue(maxsize=5)
        self.wrist=Wrist()
        self.busy=False
        self.closing=False
        self.output=OUTPUT
        self.hist=deque(maxlen=100)
        self.plot=None
        root.protocol('WM_DELETE_WINDOW',self.close)
        top=tk.Frame(root,bg=BG);top.pack(fill='x',padx=24,pady=(17,12))
        self.txt(top,'HFUT    /    单目疲劳检测',20,TEXT,True).pack(side='left')
        self.txt(top,'B 版    ·    60 秒全窗    ·    只记录    ·    无刺激输出',10,GOLD).pack(side='right')
        nav=tk.Frame(root,bg=BG);nav.pack(fill='x',padx=24,pady=4)
        self.starts=[]
        for title,cmd in [('样例回放',lambda:self.start(DEMO)),
                          ('选择视频',self.video),('打开相机',lambda:self.start(0))]:
            if title=='样例回放' and not DEMO.is_file():continue
            self.starts.append(self.button(nav,title,cmd,not self.starts))
        self.stopbutton=self.button(nav,'停止并保存',self.stop)
        self.stopbutton.config(state='disabled')
        self.button(nav,'腕表对照',self.connect)
        self.button(nav,'预测表',self.predictions)
        self.button(nav,'结果目录',self.folder)
        if (ROOT/'结果导览.html').is_file():self.button(nav,'实验导览',self.report)
        self.rotation=tk.StringVar(value='自动')
        ttk.Combobox(nav,textvariable=self.rotation,values=('自动','0','90','180','270'),
                     state='readonly',width=5).pack(side='right',padx=4)
        self.txt(nav,'转向',9,DIM).pack(side='right')
        cfg=tk.Frame(root,bg=BG)
        cfg.pack(fill='x',padx=24,pady=(4,0))
        self.txt(cfg,'模型',10,DIM).pack(side='left',padx=(0,8))
        self.pick=tk.StringVar(value='独立测试版')
        self.which=ttk.Combobox(cfg,state='readonly',width=14,textvariable=self.pick,
                               values=tuple(k for k,v in CHOICES.items()if v.is_file() or k=='独立测试版'))
        self.which.pack(side='left')
        self.txt(cfg,'  点积版用于机制实验。全量版已见过样例。切换后请重新回放。',9,DIM).pack(side='left')
        self.button(cfg,'原版采集面板',self.original)
        self.line=self.txt(root,'点击「选择视频」读取本机录像。首个评分窗口需要至少 60 秒的画面。',10,DIM)
        self.line.pack(fill='x',padx=24,pady=(10,3))
        self.progress=ttk.Progressbar(root,maximum=100)
        self.progress.pack(fill='x',padx=24,pady=(5,13))
        middle=tk.Frame(root,bg=BG);middle.pack(fill='both',expand=True,padx=24)
        left=tk.Frame(middle,bg=CARD);left.pack(side='left',expand=True,fill='both')
        self.screen=tk.Canvas(left,bg=CARD,highlightthickness=0,width=430,height=290)
        self.screen.pack(fill='both',expand=True,padx=12,pady=10)
        self.screen.bind('<Configure>',lambda e:self.blank() if not self.busy else None)
        self.screen.bind('<Motion>',lambda e:self.plot.hover(e)if self.plot else None)
        self.screen.bind('<Leave>',lambda e:self.plot.hover()if self.plot else None)
        self.screen.bind('<Button-1>',lambda e:self.plot.toggle()if self.plot else None)
        self.side=tk.Frame(middle,bg=BG,width=435);self.side.pack(side='left',fill='y',padx=(14,0))
        self.side.pack_propagate(False)
        top=tk.Frame(self.side,bg=CARD);top.pack(fill='x')
        self.score_title=self.txt(top,'窗口分数    /    未校准    ·    仅供研究',10,DIM)
        self.score_title.pack(anchor='w',padx=17,pady=(10,0))
        self.score=self.txt(top,'—',27,ACC,True);self.score.pack(side='left',padx=15,pady=6)
        self.label=self.txt(top,'等待输入',12,GOLD);self.label.pack(side='right',padx=18)
        grids=tk.Frame(self.side,bg=CARD);grids.pack(fill='both',expand=True,pady=(12,0))
        self.values=[]
        self.columns=[]
        for j,title in enumerate(['行为特征','生理估计']):
            col=tk.Frame(grids,bg=CARD);col.pack(side='left',fill='both',expand=True,padx=14,pady=8)
            col_name=self.txt(col,title,11,ACC,True)
            col_name.pack(anchor='w',pady=4)
            self.columns.append((col_name,title))
            labels=[['EAR','MAR','PERCLOS','Pitch','Roll'],['HR','AVNN','SDNN','RMSSD','LF/HF']][j]
            for name in labels:
                line=tk.Frame(col,bg=CARD);line.pack(fill='both',expand=True)
                self.txt(line,name,10,DIM).pack(side='left')
                n=self.txt(line,'—',11,TEXT,True);n.pack(side='right')
                self.values.append(n)
        self.signal=self.txt(root,'满 60 秒后每 2 秒评分。长窗不足时保留空值。分数不能用于驾驶或医疗决策。',10,TEXT)
        self.signal.pack(fill='x',padx=24,pady=(12,3))
        self.wlabel=self.txt(root,'腕表未连接    ·    仅用于实时相机的同窗对照',10,DIM)
        self.wlabel.pack(fill='x',padx=24,pady=(0,14))
        self.loop()
    def txt(self,host,text,size,color,bold=False):
        return tk.Label(host,text=text,fg=color,bg=host['bg'],font=(FONT,size,'bold' if bold else 'normal'),anchor='w')
    def button(self,host,title,command,accent=False):
        b=tk.Button(host,text=title,command=command,relief='flat',bd=0,cursor='hand2',font=(FONT,10,'bold'),
                    bg=ACC if accent else '#1c3a51',fg=BG if accent else TEXT,activebackground='#82e4d6',
                    activeforeground=BG,padx=10,pady=7)
        b.pack(side='left',padx=(0,7))
        return b
    def show_record(self,s):
        self.plot=None
        self.image=None
        for widget,title in self.columns:widget.config(text=title+' · 末帧')
        self.score_title.config(text=s['record_scope']+'定时均分    /    未校准    ·    仅供研究')
        val=s['regular_mean']
        self.score.config(text='—'if val is None else f'{val:.5f}')
        what='无有效窗口'if val is None else f"达阈值 {s['above_threshold']} / {s['predictions']}"
        self.label.config(text=s['final_label'] if s['record_scope']!='全片'else what)
        try:
            self.plot=WholePlot(self.screen,self.output,s)
        except (OSError,ValueError,KeyError,TypeError) as exc:
            self.screen.delete('all')
            self.screen.create_text(12,30,text='曲线读取失败，请打开预测表',anchor='w',fill=GOLD)
            self.line.config(text='结果已保存，曲线读取失败  '+str(exc))
    def blank(self):
        if self.plot is not None:self.plot.draw();return
        if self.hist:return
        c=self.screen;w=c.winfo_width();h=c.winfo_height()
        c.delete('all')
        for i,(t,color,size) in enumerate([('RGB   /   468 个关键点',ACC,14),('眼口与姿态    +    脉搏估计',TEXT,17),
                  ('60 秒 × 15 Hz    ·    LSTM    ·    4 头全窗注意力',DIM,11)]):
            c.create_text(w/2,h/2+(i-1)*46,text=t,fill=color,font=(FONT,size,'bold'))
    def folder(self):
        try:
            self.output.mkdir(parents=True,exist_ok=True)
            os.startfile(self.output)
        except OSError as exc:messagebox.showerror('打开结果目录',str(exc))
    def predictions(self):
        p=self.output/'prediction.xlsx'
        if not p.is_file():
            messagebox.showinfo('预测表','请先完成一段回放或采集，表格将在保存后可用。')
            return
        try:os.startfile(p)
        except OSError as exc:messagebox.showerror('打开预测表',str(exc))
    def report(self):
        page=ROOT/'结果导览.html'
        if not page.is_file():
            messagebox.showinfo('实验导览','本机尚未生成离线实验导览。生成方法见使用说明。')
            return
        try:os.startfile(page)
        except OSError as exc:messagebox.showerror('打开实验导览',str(exc))
    def original(self):
        subprocess.Popen([sys.executable,str(PANEL/'studio.py')],cwd=PANEL)
    def connect(self):
        try:self.wrist.start()
        except Exception as e:messagebox.showerror('手环连接',str(e))
    def video(self):
        base=default_video()
        path=filedialog.askopenfilename(initialdir=str(base.parent) if base else str(ROOT),
             filetypes=[('视频','*.mp4 *.mov *.avi *.mkv *.m4v *.webm')])
        if path:self.start(path)
    def reset_display(self,status):
        self.plot=None
        self.score_title.config(text='窗口分数    /    未校准    ·    仅供研究')
        for widget,title in self.columns:widget.config(text=title)
        self.hist.clear()
        self.screen.delete('all')
        self.image=None
        self.score.config(text='—')
        self.label.config(text=status)
        self.signal.config(text='当前没有可用的判别结果')
        for widget in self.values:widget.config(text='—')
    def publish(self,d):
        # Drop only intermediate previews when Tk is busy, never the final frame or messages.
        if 'n' in d and not d.get('final') and self.queue.qsize()>=2:return
        self.queue.put(d)
    def start(self,source):
        if self.busy:return
        if source==0 and not messagebox.askokcancel('启用摄像头','请正对相机，开始时自然睁眼至少 5 秒。仅保存数值和质控记录。'):return
        model=CHOICES.get(self.pick.get())
        if model is None:
            messagebox.showerror('模型选项无效','请重新选择模型。')
            return
        if not model.is_file():
            messagebox.showerror('缺少模型',f'请检查 B 版模型路径\n{model}')
            return
        self.which.config(state='disabled')
        self.busy=True
        self.reset_display('启动中')
        self.progress['value']=0
        self.line.config(text='正在加载模型和输入…')
        for b in self.starts:b.config(state='disabled')
        self.stopbutton.config(state='normal')
        self.cancel=threading.Event()
        angle=self.rotation.get()
        def work():
            try:
                folder,summary=run(source,self.cancel,self.publish,self.wrist,model=model,rotation='auto' if angle=='自动' else angle)
                self.queue.put(dict(done=folder,summary=summary))
            except InterruptedError as exc:
                self.publish(dict(cancelled=str(exc)))
            except Exception as exc:
                try:
                    error=ROOT/'evidence/latest-error.txt'
                    error.parent.mkdir(exist_ok=True,parents=True)
                    error.write_text(traceback.format_exc(),encoding='utf8')
                except OSError:pass
                self.publish(dict(error=str(exc)))
        threading.Thread(target=work,daemon=True).start()
    def stop(self):
        self.cancel.set()
        self.reset_display('正在停止')
        self.line.config(text='正在停止并保存已处理的记录…')
    def close(self):
        if self.busy:
            self.closing=True
            self.stop()
        else:
            self.wrist.close()
            self.root.destroy()
    def display(self,d):
        t=d['t']
        self.line.config(text=f"{d['mode']}    ·    {d['n']:,} 帧    ·    {t:.1f} 秒    ·    方向 {d['angle']}°    ·    {d['note']}")
        if d['total']:self.progress['value']=100*d['n']/d['total']
        self.label.config(text=d['label'])
        self.score.config(text='—' if d['p'] is None else f"{d['p']:.5f}")
        stamp='' if d['score_time'] is None else f"    ·    评分时刻 {d['score_time']:.1f} 秒"
        route=d['route'] if d['p'] is not None else '等待有效窗口'
        self.signal.config(text=f"信号    {d['status']}{stamp}    ·    {route}    ·    研究阈值 {d['threshold']:.4f}    ·    缺值显示为横线")
        for widget,x,suffix,digits in zip(self.values,d['v'],['','','%','°','°',' bpm',' ms',' ms',' ms',''],[3,3,1,1,1,1,0,1,1,2]):
            widget.config(text='—' if x is None else f'{x:.{digits}f}'+suffix)
        self.hist.append(d['v'][0])
        c=self.screen; w,h=c.winfo_width(),c.winfo_height()
        c.delete('all')
        if d['frame'] is not None:
            image=Image.fromarray(d['frame'][:,:,::-1])
            image.thumbnail((max(1,w),max(1,h)))
            self.image=ImageTk.PhotoImage(image)
            c.create_image(w/2,h/2,image=self.image)
        else:
            c.create_text(20,30,text='EAR    /    眼睛纵横比',anchor='w',fill=TEXT,font=(FONT,14,'bold'))
            for i in range(5):
                y=h-55-(h-130)*i/4
                c.create_line(53,y,w-20,y,fill='#264258')
                c.create_text(25,y,text=f'{.1*i:.1f}',fill=DIM)
            for i,(a,b) in enumerate(zip(self.hist,list(self.hist)[1:])):
                if a is None or b is None:continue
                def xy(j,v):return 55+(w-78)*j/99,h-55-(h-130)*min(.4,v)/.4
                c.create_line(*xy(i,a),*xy(i+1,b),width=3,fill=ACC)
            c.create_text(20,h-21,text='公开样例   ·   仅显示最近的界面采样点',anchor='w',fill=DIM,font=(FONT,10))
    def loop(self):
        while not self.queue.empty():
            d=self.queue.get()
            if 'saving' in d:
                self.stopbutton.config(state='disabled')
                self.line.config(text='正在写入 Excel 表格，请稍候…')
            elif 'done' in d or 'error' in d or 'cancelled' in d:
                self.busy=False
                self.which.config(state='readonly')
                for b in self.starts:b.config(state='normal')
                self.stopbutton.config(state='disabled')
                if 'done' in d:
                    self.output=d['done'];s=d['summary']
                    complete=not (s['stopped'] or s['truncated'] or s['limited'])
                    if complete:self.progress['value']=100
                    finish='已保存' if complete else '已保存部分结果'
                    self.line.config(text=f"{finish}    ·    {s['frames']:,} 帧    ·    已评分 {s['predictions']}/{s['opportunities']} 窗    ·    {self.output}")
                    history='无定时分数' if s['last_score'] is None else f"最近定时窗 {s['last_score_s']:.1f} 秒 · {s['last_score']:.4f}"
                    self.show_record(s)
                    if s.get('end_check')=='extra':
                        ending=f"片尾复核 {s['end_p']:.5f} · 未重复计入"
                    elif s.get('end_check')=='regular':
                        ending='片尾与定时窗重合 · '+('只计一次' if s.get('end_p')is not None else s['end_reason'])
                    else:ending=s['end_reason']
                    self.signal.config(text=f"有效刷新 {s['predictions']} 次    |    {history}    |    {ending}    |    仅供研究")
                elif 'cancelled' in d:
                    self.reset_display('已停止')
                    self.line.config(text=d['cancelled'])
                elif not self.closing:
                    self.reset_display('处理失败')
                    self.line.config(text='本次运行未完成')
                    messagebox.showerror('处理失败',d['error'])
                if self.closing:self.close();return
            elif d.get('final') or not self.cancel.is_set():self.display(d)
        if not hasattr(self,'last') or self.last%25==0:
            self.wlabel.config(text='腕表    '+self.wrist.live()+'    ·    仅用于相机同窗对照')
        self.last=getattr(self,'last',0)+1
        self.root.after(40,self.loop)
if __name__=='__main__':
    root=tk.Tk()
    app=Panel(root)
    if '--qk' in sys.argv:app.pick.set('点积实验版')
    elif '--paper' in sys.argv:app.pick.set('论文校正版')
    elif '--full' in sys.argv:app.pick.set('全量复训版')
    if '--test' in sys.argv:
        root.withdraw()
        root.after(200,root.destroy)
    elif '--sample' in sys.argv:
        root.after(350,lambda:app.start(DEMO) if DEMO.is_file() else app.video())
    root.mainloop()
