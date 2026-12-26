"""Live behavior monitor. All drawing stays on Tk's thread."""
import tkinter as tk
import numpy as np

BG='#09121e'
PANEL='#112030'
FG='#edf6ff'
MUTED='#94aec6'
MINT='#55e1c0'
GOLD='#ffbd70'
FONT='Microsoft YaHei UI'
# name, label, column, precision, unit, color
CHANNELS=[
 ('EAR','双眼平均',1,3,'',MINT),('Left EAR','左眼',6,3,'','#74baff'),
 ('Right EAR','右眼',7,3,'','#bf9fff'),('MAR','嘴部开合',2,3,'',GOLD),
 ('PERCLOS','近 30 帧',11,1,'%',MINT),('Closed','闭眼标记',10,0,'','#ff9289'),
 ('Pitch','俯仰角',3,1,'°','#74baff'),('Yaw','偏航角',4,1,'°','#bf9fff'),
 ('Roll','侧倾角',5,1,'°',GOLD)]

class BehaviorView:
    def __init__(self,main,get):
        self.get=get
        self.span=60
        self.focus=0
        self.timer=None
        def panel(row):
            c=tk.Canvas(main,bg=BG if row==1 else PANEL,highlightthickness=0,width=1,height=1)
            c.grid(row=row,column=0 if row else 1,columnspan=2 if row else 1,
                   sticky='nsew',padx=0 if row else (5,0),pady=9 if row==1 else 0)
            return c
        self.top,self.cards,self.detail=map(panel,range(3))
        self.detail.grid_configure(column=1,columnspan=1,padx=(5,0))
        self.make_events(main)
        self.cards.configure(cursor='hand2')
        self.cards.bind('<Button-1>',self.choose)
        self.detail.bind('<Button-1>',self.range)

    def make_events(self,main):
        from tkinter import ttk
        self.stream=None
        self.count=0
        pane=self.events=tk.Frame(main,bg=PANEL,width=1,height=1)
        pane.grid(row=2,column=0,sticky='nsew',padx=(0,5))
        pane.pack_propagate(False)
        head=tk.Frame(pane,bg=PANEL)
        head.pack(fill='x',padx=12,pady=5)
        tk.Label(head,text='候选事件',bg=PANEL,fg=FG,font=(FONT,-15,'bold')).pack(side='left')
        self.counter=tk.Label(head,bg=PANEL,fg=MINT,font=(FONT,-12))
        self.counter.pack(side='right')
        self.live=tk.Label(head,bg=PANEL,fg=GOLD,font=(FONT,-11))
        self.live.pack(side='right',padx=10)
        style=ttk.Style(pane)
        style.configure('Event.Treeview',background=PANEL,fieldbackground=PANEL,
                        foreground=FG,rowheight=25,font=(FONT,-12),borderwidth=0)
        style.configure('Event.Treeview.Heading',font=(FONT,-12,'bold'))
        tree=self.table=ttk.Treeview(pane,columns=('type','start','end','duration'),
                                    show='headings',style='Event.Treeview',selectmode='browse')
        for key,title in zip(tree['columns'],('类型','开始 / s','结束 / s','时长 / s')):
            tree.heading(key,text=title)
            tree.column(key,anchor='center',width=90,minwidth=64)
        for name,color in [('眨眼',MINT),('持续闭眼',GOLD),('张嘴','#ff9289')]:
            tree.tag_configure(name,foreground=color)
        tree.tag_configure('alt',background='#192e42')
        bar=ttk.Scrollbar(pane,orient='vertical',command=tree.yview)
        tree.configure(yscrollcommand=bar.set)
        bar.pack(side='right',fill='y')
        tree.pack(fill='both',expand=True)

    def refresh_events(self,tracker,locked):
        stream,items,active,t=tracker.event_snapshot(self.stream,self.count)
        if stream is not self.stream:
            self.table.delete(*self.table.get_children())
            self.stream,self.count=stream,0
        for name,a,b,dt,reason in items:
            self.table.insert('',0,values=(name,*[f'{v:.3f}' for v in (a,b,dt)]),
                              tags=(name,'alt' if self.count%2 else 'base'))
            self.count+=1
        self.counter.config(text=f'本次 {self.count} 次')
        live=[f'{name} {t-start:.1f}s' for name,start in zip(('闭眼','张嘴'),active) if start is not None]
        self.live.config(text='  '.join(live) or ('眼部标定中' if t is not None and not locked else ''))

    def visible(self,on):
        if on:self.events.grid()
        else:self.events.grid_remove()
        if self.timer is not None:
            self.top.after_cancel(self.timer)
            self.timer=None
        for c in (self.top,self.cards,self.detail):
            if on:c.grid()
            else:c.grid_remove()
        if on:self.timer=self.top.after_idle(self.tick)

    def choose(self,e):
        self.focus=min(8,e.x*9//self.cards.winfo_width())

    def range(self,e):
        i=(self.detail.winfo_width()-e.x-6)//64
        if 0<=i<4 and e.y<36:self.span=[0,180,60,30][i]

    def tick(self):
        self.timer=self.top.after(125,self.tick)
        tracker=self.get()
        rows,n,locked,base,cut,cover=tracker.snapshot(self.span)
        self.refresh_events(tracker,locked)
        t=rows[-1][0] if n else 0
        start=max(0,t-self.span) if self.span else 0
        a=np.full((len(rows),12),np.nan)
        for i,row in enumerate(rows):a[i,:len(row)]=row
        for c in (self.top,self.cards,self.detail):c.delete('all')
        def text(c,x,y,s,color=MUTED,size=12,anchor='w'):
            c.create_text(x,y,text=s,font=(FONT,-size,'bold' if size>13 else 'normal'),fill=color,anchor=anchor)
        def value(j):
            _,_,k,d,unit,_=CHANNELS[j]
            v=a[-1,k] if n else np.nan
            return '—' if not np.isfinite(v) else ('闭眼' if v else '睁眼') if k==10 else f'{v:.{d}f}{unit}'
        def plot(c,j,l,r,y,b,detail=False):
            _,_,k,d,_,color=CHANNELS[j]
            ys=a[:,k]
            valid=ys[np.isfinite(ys)]
            if not len(valid):
                text(c,(l+r)/2,(y+b)/2,'等待标定' if n and k>=10 and not locked else '暂无有效数据',anchor='center')
                return
            lo,hi=min(valid),max(valid)
            if k==1 and cut:lo=min(lo,cut);hi=max(hi,cut)
            if k==10:lo,hi=0,1
            if hi==lo:hi+=.01;lo-=.01
            def cy(v):return y+(hi-v)/(hi-lo)*(b-y)
            for v in (lo,(lo+hi)/2,hi):
                c.create_line(l,cy(v),r,cy(v),fill='#263d52')
                if detail:text(c,l-7,cy(v),f'{v:.{max(1,d)}f}',size=10,anchor='e')
            if k==1 and cut:c.create_line(l,cy(cut),r,cy(cut),fill=GOLD,dash=(5,4))
            line=[]
            for at,v in zip(a[:,0],ys):
                if not np.isfinite(v):
                    if len(line)>=4:c.create_line(*line,fill=color,width=1.5)
                    line=[]
                    continue
                px=l+(at-start)/max(t-start,.001)*(r-l)
                if k==10 and line:line.extend([px,line[-1]])
                line.extend([px,cy(v)])
            if len(line)>=4:c.create_line(*line,fill=color,width=1.5)

        c=self.top
        w,h=c.winfo_width(),c.winfo_height()
        status=(f'P70  {base:.3f}     闭眼阈值  {cut:.3f}  ·  已锁定' if cut else
                f'标定不足  {cover:.1f} / 20 s' if locked else
                f'标定中  {t:.1f} / 30 s' if n else '等待输入')
        text(c,16,21,'面部行为趋势',FG,16)
        text(c,w-16,21,status,GOLD,13,'e')
        dy=(h-63)/5
        for i,j in enumerate((0,3,4,6,8)):
            y=42+i*dy
            text(c,16,y+dy/2,CHANNELS[j][0],CHANNELS[j][-1],13)
            text(c,w-14,y+dy/2,value(j),FG,14,'e')
            plot(c,j,99,w-92,y+5,y+dy-5)
        text(c,99,h-14,f'{start:.1f} s')
        text(c,w-92,h-14,f'{t:.1f} s',anchor='e')
        c=self.cards
        width=c.winfo_width()/9
        for j,(name,label,_,_,_,color) in enumerate(CHANNELS):
            x=width*j
            c.create_rectangle(x+3,0,x+width-3,101,fill='#19364a' if j==self.focus else PANEL,outline='')
            if j==self.focus:c.create_rectangle(x+3,0,x+width-3,3,fill=color,outline='')
            text(c,x+12,21,name,color,14)
            text(c,x+12,51,value(j),FG,20)
            text(c,x+12,81,label)
        c=self.detail
        w,h=c.winfo_width(),c.winfo_height()
        name,label,*_=CHANNELS[self.focus]
        text(c,16,19,name+'  ·  '+label,FG,15)
        if w>760:text(c,240,19,'点击上方指标切换曲线   /   时间（秒）')
        for i,(span,title) in enumerate([(0,'全部'),(180,'3 分钟'),(60,'1 分钟'),(30,'30 秒')]):
            x=w-6-64*i
            c.create_rectangle(x-60,6,x,32,fill='#25505a' if self.span==span else '#1c3043',outline='')
            text(c,x-30,19,title,MINT if self.span==span else FG,12,'center')
        plot(c,self.focus,65,w-38,46,h-29,True)
        for q in np.linspace(0,1,7):
            text(c,65+q*(w-103),h-13,f'{start+q*(t-start):.1f}',size=11,anchor='center')
