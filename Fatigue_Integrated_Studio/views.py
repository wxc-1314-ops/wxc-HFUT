import numpy as np,time
from PIL import Image,ImageTk
from features import NAMES
BG='#091320';P='#112234';FG='#e4eff9';A='#50dfc2';M='#92abc1';Y='#ffc670';BLUE='#62baff';R='#ff797b'
colors=[A,BLUE,Y,'#ba9bff','#ff9493']
units=['比值','比值','%','°','°','bpm','ms','ms','ms','比值']
def clock(t):return '%02d:%02d'%divmod(int(t),60)
def num(x,n=2):return '—' if x is None or not np.isfinite(x) else f'{x:.{n}f}'
def render(ui):
    c=ui.c;w,h=c.winfo_width(),c.winfo_height()
    if w<100:return
    c.delete('all')
    def box(x,y,b,d,color=P):c.create_rectangle(x,y,b,d,fill=color,outline='')
    def txt(x,y,t,color=FG,size=14,anchor='w',bold=False):
        c.create_text(x,y,text=t,fill=color,font=('Microsoft YaHei UI',-size,'bold' if bold else 'normal'),anchor=anchor)
    s=ui.s;z=s.snap;t=z.get('t',0);tab=ui.tab
    span=[60,30,180,300,max(1,t)][ui.range.current()]
    low=max(0,t-span)
    with s.lock:
        frames,pred,refs,events,wave=[list(s.data[k]) for k in ('frames','pred','refs','events','bvp')]
        v=s.latest or [None]*24
    def plot(x,y,b,d,title,rows,k,color=A,ti=1,th=None,start=low,end=t,other=None):
        box(x,y,b,d)
        vals=[a for a in rows if start<=a[ti]<=end+.001]
        txt(x+12,y+16,title,color,13,bold=True)
        if not vals or not any(r[k]!=None for r in vals):
            txt((x+b)/2,(y+d)/2+5,'暂无有效样本',M,12,'center');return
        vals=vals[::max(1,len(vals)//900)]+[vals[-1]]
        xx=x+105;right=b-60;top=y+13;bt=d-19
        keys=[k] if other==None else [k,other]
        ys=[r[i] for r in vals for i in keys if r[i]!=None]
        if th!=None:ys.extend([0,1])
        mn,mx=min(ys),max(ys)
        def cy(value):return bt-(bt-top)*((value-mn)/(mx-mn) if mx>mn else .5)
        for j in range(5):
            at=xx+(right-xx)*j/4
            c.create_line(at,top,at,bt,fill='#23394c')
            txt(at,d-10,clock(start+(end-start)*j/4),M,10,'center')
        if th!=None:c.create_line(xx,cy(th),right,cy(th),fill=Y,dash=(5,4))
        for i in keys:
            coords=[]
            for a in vals+[None]:
                if a is None or a[i]==None:
                    if len(coords)>=4:c.create_line(*coords,fill=color if i==k else Y,width=1.6)
                    coords=[];continue
                coords.extend([xx+(a[ti]-start)/max(.001,end-start)*(right-xx),cy(a[i])])
        txt(b-5,top,num(mx),M,11,'e');txt(b-5,bt,num(mn),M,11,'e')
        if d-y>47:txt(x+12,y+37,num(v[k+2],3) if rows is frames else num(vals[-1][k],3),FG,14)
    left=int(w*.405);x=left+10;bottom=h-98 if tab<2 else h
    box(0,0,left,bottom);txt(16,22,'输入画面    /    '+('前置摄像头' if s.live else '离线视频'),FG,15,bold=True)
    txt(left-14,22,'人脸已定位' if v[2]!=None else '等待人脸',A if v[2]!=None else M,13,'e')
    frame=z.get('frame')
    if frame is not None:
        im=Image.fromarray(frame[:,:,::-1]);im.thumbnail((left-20,bottom-113))
        ui.photo=ImageTk.PhotoImage(im)
        c.create_image(left/2,(bottom-28)/2,image=ui.photo)
    else:txt(left/2,bottom/2,'选择本地视频，或点击「电脑摄像头」',M,15,'center')
    txt(14,bottom-48,f"Pitch  {num(v[5])}°     Roll  {num(v[6])}°     EAR 阈值  {num(v[13],3)}     "+({1:'闭眼',0:'睁眼'}.get(v[12],'校准中')),BLUE,12)
    txt(14,bottom-20,'B 版全脸掩膜   ·   黄色三区仅供定位' if tab!=1 else f"POS 0.7–2.5 Hz   集中度 {num(v[14])}   {v[16] or '等待'}   ·   PRV 未校验",M,13)
    if tab<2:
        first=5*tab
        for j in range(5):
            k=first+j;a=w*j/5;b=w*(j+1)/5-5
            box(a,h-90,b,h,P if ui.zoom!=j else '#1a3d4c')
            txt(a+13,h-72,NAMES[k]+'    '+units[k],colors[j],14,bold=True)
            txt(a+13,h-42,num(v[k+2],3 if k<2 else 2),FG,22,bold=True)
            note='有效' if v[k+2]!=None else '未就绪'
            if tab and refs and t-refs[-1][1]<2 and ui.band.fresh():
                note=f'同窗表 {num(refs[-1][9+j])}   Δ {num(refs[-1][14+j])}'
            elif tab:note='腕表未配对' if not s.live else '无同窗值'
            txt(a+13,h-14,note+'  ·  点击缩放',Y if tab else M,11)
        top=0
        if tab:
            top=bottom*.32
            plot(x,0,w,top-5,'POS · BVP',wave,1,A,0,start=max(0,t-min(span,30)))
        for j in range(5):
            if ui.zoom!=None and j!=ui.zoom:continue
            dy=(bottom-top)/(1 if ui.zoom!=None else 5)
            y=top+(0 if ui.zoom!=None else j*dy)
            k=first+j
            if tab and refs and ui.zoom!=None and any(r[9+j]!=None for r in refs):
                plot(x,y,w,y+dy-3,NAMES[k]+' 双端',refs,4+j,A,other=9+j)
            else:plot(x,y,w,y+dy-3,NAMES[k]+' '+units[k],frames,k+2,colors[j])
    elif tab==2:
        a=s.alert;last=pred[-1] if pred else None
        score=z.get('p');th=z.get('threshold',getattr(ui,'threshold',None))
        elapsed=max(0,t-s.start)
        state,col=('等待输入',M) if not z else ('正在采集',BLUE) if elapsed<60 else ('信号不足',Y)
        if score!=None:state,col=('疲劳',R) if score>=th else ('非疲劳',A)
        elif z.get('final'):state,col=z['label'],M
        box(x,0,w,lower:=max(220,int(h*.55)))
        txt(x+20,22,ui.model.get()+'    /    LSTM–MHA     ·     '+z.get('route','等待满窗'),M)
        txt(x+20,65,state,col,32,bold=True)
        txt(w-20,60,'疲劳模型分数   '+num(score,4)+'     阈值   '+num(th),FG,16,'e')
        box(x+20,96,w-20,101,BG);box(x+20,96,x+20+(w-x-40)*min(1,elapsed/60),101,col)
        txt(x+20,123,f'输入  {min(elapsed,60):.1f} / 60 s     剩余 {max(0,60-elapsed):.1f} s     十维齐全率  '+(num(last[9]*100,1)+'%' if last else '—'),M)
        txt(x+20,152,'最近有效分数   '+num(z.get('last_score'),5)+'    @ '+num(z.get('last_time'),1)+' s      '+(last[4] if last else '等待首次推理'),A)
        txt(x+20,181,f'非疲劳  {a.durations[0]:g} s     疲劳  {a.durations[1]:g} s     事件  {a.episodes} 次     最近  {num(a.latest,1)} s',FG)
        txt(x+20,min(209,lower-12),f'连续确认 {a.streak}/{a.confirm}     冷却 {a.cooldown:g} s     提醒 {a.count} 次    '+(events[-1][2] if events else '暂无提醒'),Y)
        plot(x,lower+7,w,h,'模型分数',pred,2,A,th=th)
    else:
        band=ui.band
        with band.guard:buf=list(band.wave)
        fresh=band.fresh()
        end=buf[-1][0] if fresh and buf else 0
        box(x,0,w,88)
        txt(x+14,20,'PulseStudio v5   /   本机桥接    ·    设备名未回传    ·    '+(f'{buf[-1][2]:g} Hz' if end else band.state),A)
        txt(x+14,47,'最近接收 QPC  '+(num(buf[-1][1]) if buf else '—')+'    '+('接收中' if fresh else '未收到连续数据')+'    ·    无设备反馈',M,13)
        txt(x+14,71,'腕表 PPG   '+('   '.join(n+' '+num(r) for n,r in zip(NAMES[5:],refs[-1][9:14])) if fresh and refs and t-refs[-1][1]<2 else '等待相机同步窗口') ,Y,12)
        for j in range(2):
            dy=(h-230)/2
            plot(x,94+j*dy,w,90+(j+1)*dy,['PPG','ECG'][j],buf if fresh else [],3+j,[Y,BLUE][j],0,start=max(0,end-8),end=end)
        box(x,h-135,w,h)
        txt(x+12,h-114,('电脑提醒' if s.live else '离线模拟')+'    /    '+('联动已开启' if a_enabled(s) else '已停止提醒')+'     设备指令禁用',FG,14,bold=True)
        if not events:txt(x+12,h-75,'暂无疲劳事件',M)
        for i,row in enumerate(events[-4:]):txt(x+12,h-88+i*21,clock(row[0])+'    '+'     '.join(row[2:]),Y,12)
def a_enabled(s):return s.alert.enabled

