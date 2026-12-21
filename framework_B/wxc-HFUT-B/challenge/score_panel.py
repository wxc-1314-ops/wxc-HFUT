"""Read-only full-session chart. Draw on the native canvas without video or network access."""
import json
import bisect
from pathlib import Path


FG='#ecf6fb'; LOW='#54dec4'; HIGH='#ffc463'; DIM='#a3bbcb'; GRID='#29475d'
FONT='Microsoft YaHei UI'


def clock(t):
    if t is None:return '—'
    mm,ss=divmod(int(t),60)
    return f'{mm:02d}:{ss:02d}'


def num(x,d=3):
    return '—' if x is None else f'{x:.{d}f}'


class WholePlot:
    def __init__(self,c,folder,summary):
        self.c=c
        self.s=summary
        self.rows=json.loads((Path(folder)/'score_trace.json').read_text(encoding='utf8'))
        self.times=[r[0]for r in self.rows]
        if len(self.times)!=summary['opportunities']:raise ValueError('结果曲线和明细长度不一致')
        if any(b<=a for a,b in zip(self.times,self.times[1:])):raise ValueError('刷新时间顺序错误')
        self.length=max(self.s['seconds'],1.)
        self.zoom=False
        self.draw()

    def toggle(self):
        if self.s['predictions']:
            self.zoom=not self.zoom
            self.draw()

    def text(self,x,y,t,color=DIM,size=10,bold=False,anchor='w',tag='overview'):
        return self.c.create_text(x,y,text=t,anchor=anchor,fill=color,tags=tag,
                                  font=(FONT,size,'bold' if bold else 'normal'))

    def draw(self):
        c=self.c;s=self.s
        c.delete('all')
        w=max(300,c.winfo_width());h=max(215,c.winfo_height())
        self.w,self.h=w,h
        self.x1,self.x2=(59 if self.zoom else 35),w-16
        self.y1,self.y2=73,h-74
        self.text(10,17,s['record_scope']+'分数曲线',FG,13,True)
        self.text(w-12,17,f"{s['frames']:,} 帧   /   {clock(s['seconds'])}",DIM,10,False,'e')
        self.text(10,46,f"达阈值 {s['above_threshold']} 次   ·   有效 {s['predictions']} 次   ·   未评分 {s['opportunities']-s['predictions']} 次",FG,10)
        top=s['regular_max']
        if top is not None and w>463:self.text(w-12,46,'峰值 '+num(top),HIGH,10,True,'e')
        x=lambda t:self.x1+t/self.length*(self.x2-self.x1)
        lo,hi=0.,1.
        if self.zoom:
            vals=[s['regular_min'],s['regular_max']]
            if s.get('end_p')is not None:vals.append(s['end_p'])
            span=max(.01,(max(vals)-min(vals))*1.28)
            mid=(min(vals)+max(vals))/2
            lo=max(0.,mid-span/2);hi=min(1.,mid+span/2)
        y=lambda p:self.y2-(p-lo)/(hi-lo)*(self.y2-self.y1)
        self.x=x;self.y=y
        if self.length>1.:
            c.create_rectangle(self.x1,self.y1,x(min(s['window_s'],self.length)),self.y2,
                               fill='#19364a',outline='')
        for p in (lo,(lo+hi)/2,hi):
            c.create_line(self.x1,y(p),self.x2,y(p),fill=GRID)
            self.text(self.x1-7,y(p),f'{p:.4f}' if self.zoom else f'{p:g}',DIM,9,False,'e')
        th=s['threshold']
        if th is not None and lo<=th<=hi:
            c.create_line(self.x1,y(th),self.x2,y(th),fill='#a88048',dash=(5,5))
        if self.zoom and th is not None:
            word='阈值在上方'if th>hi else '阈值在下方'if th<lo else '虚线为阈值'
            self.text(self.x2-6,self.y1+10,f"局部纵轴 · {word} {th:g}",HIGH,9,True,'e')
        for i in range(4):
            v=s['seconds']*i/3
            if i in (1,2)and s['seconds']<6:continue
            self.text(x(v),self.y2+14,clock(v),DIM,9,False,'e' if i==3 else 'center')
        # Condense very long sessions by pixel without erasing spikes or joining missing data.
        self.base=''
        last=None;columns={}
        for t,p,reason,bins,segment in self.rows:
            xx=round(x(t))
            col=columns.setdefault(xx,{'gap':False,'segments':set(),'lo':None,'hi':None})
            if p is None:col['gap']=True;continue
            col['segments'].add(segment)
            col['lo']=min(p,col['lo'])if col['lo']is not None else p
            col['hi']=max(p,col['hi'])if col['hi']is not None else p
            col.setdefault('first',(t,p,segment))
            col['last']=(t,p,segment)
        for xx,d in columns.items():
            if d['gap']:
                last=None
                c.create_line(xx,self.y2-3,xx,self.y2+1,fill='#c69398',width=2)
            if d['lo']is None:continue
            t,p,seg=d['first']
            color=lambda z:HIGH if th is not None and z>=th else LOW
            if last and seg==last[2]and t-last[0]<=s['refresh_s']+1.e-5:
                c.create_line(x(last[0]),y(last[1]),x(t),y(p),fill=color(p),width=2)
            a,b=y(d['hi']),y(d['lo'])
            if b-a<1:
                c.create_oval(xx-1.25,a-1.25,xx+1.25,a+1.25,fill=color(d['hi']),outline='')
            elif not d['gap'] and len(d['segments'])==1:
                c.create_line(xx,a,xx,b,fill=color(d['hi']),width=2)
            else:
                for v in [d['lo'],d['hi']]:c.create_oval(xx-1,y(v)-1,xx+1,y(v)+1,fill=color(v),outline='')
            last=None if d['gap']or len(d['segments'])!=1 else d['last']
        if top is not None:
            at=s['regular_peak_s'];xx=x(at);yy=y(top)
            c.create_oval(xx-4,yy-4,xx+4,yy+4,outline=FG,width=2)
            action='点击还原' if self.zoom else '点击放大'
            self.base=f"峰值时刻 {clock(at)}   ·   最低 {num(s['regular_min'])}   ·   移动查看   /   {action}"
        else:
            note='不足 60 秒，已保留逐帧记录' if s['seconds']<60 else '没有可用的固定评分，请查看预测表中的质量列'
            self.text(w/2,(self.y1+self.y2)/2,note,FG,10,True,'center')
            self.base='横线为空值。未评分的时段不计入均分。'
        if s.get('end_check')=='extra' and s.get('end_p')is not None:
            v=s['end_p'];xx=x(s['seconds']);yy=y(v)
            c.create_polygon(xx-4,yy,xx,yy-4,xx+4,yy,xx,yy+4,outline=FG,fill='#92c8ff')
        self.text(10,h-37,self.base,FG,9,False,'w','readout')
        tail='片尾复核 '+num(s.get('end_p')) if s.get('end_p') is not None else '片尾无分数'
        self.text(10,h-13,f"覆盖 {s['inclusive_covered_s']:.1f} / {s['seconds']:.1f} 秒   ·   {tail}   ·   均分仅统计定时刷新",DIM,9)

    def hover(self,event=None):
        c=self.c
        c.delete('cursor')
        msg=self.base
        if event is not None and self.times and self.x1<=event.x<=self.x2 and self.y1-8<=event.y<=self.y2+8:
            at=(event.x-self.x1)/(self.x2-self.x1)*self.length
            i=bisect.bisect_left(self.times,at)
            row=min(self.rows[max(0,i-1):i+1],key=lambda r:abs(r[0]-at))
            t,p,reason,bins,seg=row
            within=abs(t-at)<=max(self.s['refresh_s'],self.length/(self.x2-self.x1))
            if within:
                x=self.x(t)
                c.create_line(x,self.y1,x,self.y2,fill='#d0e4f0',dash=(2,2),tags='cursor')
                msg=f"{clock(t-self.s['window_s'])} – {clock(t)}    ·    "
                if p is None:msg+='未评分    ·    '+reason
                else:
                    msg+=f"分数 {p:.4f}    ·    参与 {bins}/{self.s['step_count']} 步"
                    y=self.y(p)
                    c.create_oval(x-4,y-4,x+4,y+4,fill=FG,outline='',tags='cursor')
            else:msg='当前时刻没有定时刷新。'
        c.itemconfigure('readout',text=msg)
