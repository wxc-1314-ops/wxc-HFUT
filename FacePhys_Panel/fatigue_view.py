import tkinter as tk
from fatigue import NAMES
from behavior_view import BG,PANEL,MINT,GOLD,FG,MUTED,FONT

class FatigueView:
    def __init__(self,parent,get):
        self.get=get
        self.timer=None
        self.widgets=[]
        for i in range(3):
            c=tk.Canvas(parent,width=1,height=1,bg=BG if i==1 else PANEL,highlightthickness=0)
            c.grid(row=i,column=0 if i else 1,columnspan=2 if i else 1,sticky='nsew',padx=0 if i else (5,0),pady=9 if i==1 else 0)
            self.widgets.append(c)
        self.widgets[2].bind('<Button-1>',self.toggle)

    def toggle(self,event):
        if event.x>event.widget.winfo_width()-130 and event.y<40:
            f=self.get()
            f.enabled=not f.enabled

    def visible(self,on):
        if self.timer:self.widgets[0].after_cancel(self.timer);self.timer=None
        for c in self.widgets:
            if on:c.grid()
            else:c.grid_remove()
        if on:self.timer=self.widgets[0].after_idle(self.tick)

    def tick(self):
        self.timer=self.widgets[0].after(150,self.tick)
        f=self.get()
        for c in self.widgets:c.delete('all')
        c,cards,log=self.widgets
        def text(x,y,s,color=FG,size=14,anchor='w'):
            c.create_text(x,y,text=s,font=(FONT,-size,'bold' if size>14 else 'normal'),fill=color,anchor=anchor)
        t,end,v,label,p,n,missing=f.latest or (0,None,[None]*10,'等待输入',None,0,[])
        w,h=c.winfo_width(),c.winfo_height()
        text(17,22,'疲劳判定    /    LSTM–MHA',FG,16)
        text(w-18,22,'10 维    ·    64 单元    ·    4 头',MUTED,13,'e')
        label_color='#ff7979' if f.alarm else GOLD if label=='疑似疲劳' else MINT
        text(17,59,label,label_color if p!=None else GOLD,24)
        text(w-18,59,'模型分数    '+('—' if p is None else f'{p:.4f}'),FG,17,'e')
        text(17,91,f.status[:45],MUTED,13)
        text(17,116,f'连续完整输入   {n} / {f.window.maxlen} 帧      '+('缺少  '+', '.join(missing) if missing else '输入完整' if n else '等待数据'),MUTED,12)
        top,bottom=142,h-27
        c.create_line(20,(top+bottom)/2,w-20,(top+bottom)/2,fill=GOLD,dash=(5,5))
        text(20,top-4,'模型趋势  /  0–1',MUTED,11)
        text(w-18,top-4,'虚线 0.50',GOLD,11,'e')
        line=[]
        for at,val in list(f.history)+[(t,None)]:
            if val==None:
                if len(line)>3:c.create_line(*line,fill=MINT,width=2)
                line=[]
            else:line.extend([20+(w-40)*(1-(t-at)/max(t,0.01) if t<60 else 1-(t-at)/60),bottom-val*(bottom-top)])
        text(18,h-13,f'视频 / 相机  {t:.2f} s      生理截止  '+('—' if end is None else f'{end:.2f} s'),MUTED,12)
        c=cards;dx=c.winfo_width()/10
        for i,key in enumerate(NAMES):
            x=i*dx
            c.create_rectangle(x+2,0,x+dx-2,101,fill=PANEL,outline='')
            text(x+10,20,key,MINT if i<5 else GOLD,13)
            text(x+10,49,'—' if v[i]==None else f'{v[i]:.3f}' if i<2 else f'{v[i]:.2f}',FG,17)
            text(x+10,79,['比值','比值','%','°','°','bpm','ms','ms','ms','比值'][i],MUTED,12)
        c=log;w=c.winfo_width()
        text(17,21,'腕表联动记录',FG,16)
        text(160,21,'本机分级提醒   ·   腕表仅读取   ·   电刺激禁用',GOLD,13)
        c.create_rectangle(w-128,6,w-12,36,fill='#244052',outline='')
        text(w-70,21,'关闭本机提醒' if f.enabled else '开启本机提醒',MINT,13,'center')
        if not f.events:text(17,59,'暂无疲劳事件。离线视频仅记录，摄像头模式可使用电脑提示音。',MUTED,13)
        for i,event in enumerate(reversed(f.events[-max(1,(c.winfo_height()-42)//25):])):
            hr='—' if event[9] is None else f'{event[9]:.1f} bpm'
            text(17,55+i*25,'    '.join([f'{event[0]:.1f} s',f'分数 {event[1]:.3f}',f'本机 {event[6]} 级',event[2],event[3],'腕表 HR '+hr,'未发送 · 无设备反馈']),FG,13)
