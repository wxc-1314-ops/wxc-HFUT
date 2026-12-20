"""HFUT PC workbench. Hardware and camera only open after a deliberate click."""
import os,queue,sys,subprocess,threading,traceback
import tkinter as tk
from tkinter import ttk,filedialog,messagebox
from collections import deque
from PIL import Image,ImageTk
from pipeline import run,ROOT,RAW,OUTPUT,PILOT,PANEL,Wrist,default_video

BG='#091824'; CARD='#112739'; TEXT='#f0f6f8'; DIM='#98b4c5'; ACC='#54dec4'; GOLD='#f9c559'
FONT='Microsoft YaHei UI'
class Panel:
    def __init__(self,root):
        self.root=root
        root.title('HFUT  ·  单目疲劳检测研究台')
        root.geometry('1100x730')
        root.minsize(950,655)
        root.configure(bg=BG)
        self.queue=queue.Queue()
        self.wrist=Wrist()
        self.busy=False
        self.closing=False
        self.output=OUTPUT
        self.hist=deque(maxlen=100)
        root.protocol('WM_DELETE_WINDOW',self.close)
        top=tk.Frame(root,bg=BG);top.pack(fill='x',padx=24,pady=(17,12))
        self.txt(top,'HFUT    /    单目疲劳检测',20,TEXT,True).pack(side='left')
        self.txt(top,'首轮测试全部判为疲劳    ·    干预仅模拟    ·    无刺激输出',10,GOLD).pack(side='right')
        nav=tk.Frame(root,bg=BG);nav.pack(fill='x',padx=24,pady=4)
        self.starts=[]
        for title,cmd in [('样例回放',lambda:self.start(RAW/'45_10.npz')),
                          ('选择视频',self.video),('打开相机',lambda:self.start(0))]:
            self.starts.append(self.button(nav,title,cmd,not self.starts))
        self.stopbutton=self.button(nav,'停止并保存',self.stop)
        self.stopbutton.config(state='disabled')
        self.button(nav,'腕表对照',self.connect)
        self.button(nav,'原版面板',self.original)
        self.button(nav,'结果目录',self.folder)
        self.rotation=tk.StringVar(value='自动')
        ttk.Combobox(nav,textvariable=self.rotation,values=('自动','0','90','180','270'),
                     state='readonly',width=5).pack(side='right',padx=4)
        self.txt(nav,'转向',9,DIM).pack(side='right')
        self.line=self.txt(root,'样例回放读取本机特征。选择视频可从原片开始计算，方向可手动指定。',10,DIM)
        self.line.pack(fill='x',padx=24,pady=(10,3))
        self.progress=ttk.Progressbar(root,maximum=100)
        self.progress.pack(fill='x',padx=24,pady=(5,13))
        middle=tk.Frame(root,bg=BG);middle.pack(fill='both',expand=True,padx=24)
        left=tk.Frame(middle,bg=CARD);left.pack(side='left',expand=True,fill='both')
        self.screen=tk.Canvas(left,bg=CARD,highlightthickness=0,width=430,height=290)
        self.screen.pack(fill='both',expand=True,padx=12,pady=10)
        self.screen.bind('<Configure>',lambda e:self.blank() if not self.busy else None)
        self.side=tk.Frame(middle,bg=BG,width=435);self.side.pack(side='left',fill='y',padx=(14,0))
        self.side.pack_propagate(False)
        top=tk.Frame(self.side,bg=CARD);top.pack(fill='x')
        self.txt(top,'疲劳模型输出    /    仅供研究',10,DIM).pack(anchor='w',padx=17,pady=(10,0))
        self.score=self.txt(top,'—',27,ACC,True);self.score.pack(side='left',padx=15,pady=6)
        self.label=self.txt(top,'等待输入',12,GOLD);self.label.pack(side='right',padx=18)
        grids=tk.Frame(self.side,bg=CARD);grids.pack(fill='both',expand=True,pady=(12,0))
        self.values=[]
        for j,title in enumerate(['行为特征','生理估计']):
            col=tk.Frame(grids,bg=CARD);col.pack(side='left',fill='both',expand=True,padx=14,pady=8)
            self.txt(col,title,11,ACC,True).pack(anchor='w',pady=4)
            labels=[['EAR','MAR','PERCLOS','Pitch','Roll'],['HR','AVNN','SDNN','RMSSD','LF/HF']][j]
            for name in labels:
                line=tk.Frame(col,bg=CARD);line.pack(fill='both',expand=True)
                self.txt(line,name,10,DIM).pack(side='left')
                n=self.txt(line,'—',11,TEXT,True);n.pack(side='right')
                self.values.append(n)
        self.signal=self.txt(root,'首轮模型在独立测试中全部判为疲劳。仅用于核对流程，不能据此判断个人状态。',10,TEXT)
        self.signal.pack(fill='x',padx=24,pady=(12,3))
        self.wlabel=self.txt(root,'腕表未连接    ·    仅用于实时相机的同窗对照',10,DIM)
        self.wlabel.pack(fill='x',padx=24,pady=(0,14))
        self.loop()
    def txt(self,host,text,size,color,bold=False):
        return tk.Label(host,text=text,fg=color,bg=host['bg'],font=(FONT,size,'bold' if bold else 'normal'),anchor='w')
    def button(self,host,title,command,accent=False):
        b=tk.Button(host,text=title,command=command,relief='flat',bd=0,cursor='hand2',font=(FONT,10,'bold'),
                    bg=ACC if accent else '#1c3a51',fg=BG if accent else TEXT,activebackground='#82e4d6',
                    activeforeground=BG,padx=12,pady=8)
        b.pack(side='left',padx=(0,7))
        return b
    def blank(self):
        if self.hist:return
        c=self.screen;w=c.winfo_width();h=c.winfo_height()
        c.delete('all')
        for i,(t,color,size) in enumerate([('RGB   /   468 个关键点',ACC,14),('眼口与姿态    +    脉搏估计',TEXT,17),
                  ('900 帧    ·    LSTM    ·    4 头注意力',DIM,11)]):
            c.create_text(w/2,h/2+(i-1)*46,text=t,fill=color,font=(FONT,size,'bold'))
    def folder(self):
        self.output.mkdir(parents=True,exist_ok=True)
        os.startfile(self.output)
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
    def start(self,source):
        if self.busy:return
        if source==0 and not messagebox.askokcancel('启用摄像头','请正对相机，开始时自然睁眼至少 5 秒。仅保存数值和质控记录。'):return
        self.busy=True
        self.hist.clear()
        self.screen.delete('all')
        self.score.config(text='—');self.label.config(text='启动中')
        self.progress['value']=0
        self.line.config(text='正在加载模型和输入…')
        for b in self.starts:b.config(state='disabled')
        self.stopbutton.config(state='normal')
        self.cancel=threading.Event()
        angle=self.rotation.get()
        def work():
            try:
                folder,summary=run(source,self.cancel,self.queue.put,self.wrist,rotation='auto' if angle=='自动' else angle)
                self.queue.put(dict(done=folder,summary=summary))
            except Exception as exc:
                error=ROOT/'evidence/latest-error.txt'
                error.parent.mkdir(exist_ok=True)
                error.write_text(traceback.format_exc(),encoding='utf8')
                self.queue.put(dict(error=str(exc)))
        threading.Thread(target=work,daemon=True).start()
    def stop(self):
        self.cancel.set()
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
        self.score.config(text='—' if d['p'] is None else f"{d['p']:.2%}")
        self.signal.config(text=f"信号状态    {d['status']}    ·    当前试验阈值 {d['threshold']:.2%}    ·    每 30 帧复核一次，缺值显示为横线")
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
            if 'saving' in d:self.line.config(text='正在写入 Excel 表格，请稍候…')
            elif 'done' in d or 'error' in d:
                self.busy=False
                for b in self.starts:b.config(state='normal')
                self.stopbutton.config(state='disabled')
                if 'done' in d:
                    self.output=d['done'];s=d['summary']
                    if not s['stopped'] and not s['truncated']:self.progress['value']=100
                    self.line.config(text=f"已保存    ·    {s['frames']:,} 帧    ·    有效判别 {s['predictions']} 次    ·    {self.output}")
                    self.signal.config(text='可打开结果目录查看逐窗预测。该模型尚不能可靠区分疲劳与非疲劳。')
                elif not self.closing:
                    self.line.config(text='本次运行未完成')
                    messagebox.showerror('处理失败',d['error'])
                if self.closing:self.close();return
            else:self.display(d)
        if not hasattr(self,'last') or self.last%25==0:
            self.wlabel.config(text='腕表    '+self.wrist.live()+'    ·    仅用于相机同窗对照')
        self.last=getattr(self,'last',0)+1
        self.root.after(40,self.loop)
if __name__=='__main__':
    root=tk.Tk()
    app=Panel(root)
    if '--test' in sys.argv:
        root.withdraw()
        root.after(200,root.destroy)
    elif '--sample' in sys.argv:
        root.after(350,lambda:app.start(RAW/'45_10.npz'))
    root.mainloop()
