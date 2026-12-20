import os,time,cv2,numpy as np
from functools import lru_cache
from PIL import Image,ImageDraw,ImageFont

MINT='#52e0ba'
COLORS=['#ffc276','#67c8ff','#c6a4ff']
WHITE='#edf4fa'
DIM='#9aafc3'
@lru_cache(None)
def font(size,bold):
    return ImageFont.truetype('msyhbd.ttc' if bold else 'msyh.ttc',size)

def clock(n):
    return '%02d:%02d'%divmod(int(n/12.5),60)

def render(f,rects,found,n,signal,history,state='检测中',speed=1):
    img=Image.new('RGB',(1200,748),'#0a121e')
    d=ImageDraw.Draw(img)
    def txt(x,y,s,size=16,c=WHITE,b=False):
        d.text((x,y),str(s),fill=c,font=font(size,b),anchor='lm')
    def card(x,y,w,h):
        d.rounded_rectangle((x,y,x+w,y+h),14,'#122133')
    def trace(x,y,w,h,z,c,hr=False):
        for a in [0,.5,1]:d.line((x,y+a*h,x+w,y+a*h),'#24374b')
        if z is None or len(z)<2:return
        z=np.array(z,float)
        if not np.isfinite(z).any():return
        if hr:
            z=z[-120:]
            lo=min(65,np.floor(np.nanmin(z)-2));hi=max(110,np.ceil(np.nanmax(z)+2))
            txt(x-36,y,int(hi),12,DIM);txt(x-36,y+h,int(lo),12,DIM)
            ys=(hi-z)/(hi-lo)
        else:
            z=z[-250:]
            ys=.5-.46*z/max(abs(z).max(),1e-9)
        points=np.c_[np.linspace(x,x+w,len(z)),y+h*ys]
        for group in np.split(points,np.where(~np.isfinite(ys))[0]):
            group=group[np.isfinite(group[:,1])]
            if len(group)>1:d.line(list(map(tuple,group)),fill=c,width=2)
    raw,merged,weights,center,stats,score,end=signal
    txt(24,34,'MRA-POS D2',21,MINT,True)
    txt(177,34,'多区域脉搏检测',21,WHITE,True)
    txt(403,35,'UTA-RLDD    /    45 · 0.mp4     /    12.5 fps',15,DIM)
    txt(928,34,state,17,MINT,True)
    card(22,68,516,337)
    txt(40,94,'面部区域',17,WHITE,True)
    txt(382,94,'三区定位' if found else '沿用上次位置',14,MINT if found else COLORS[0])
    video=Image.fromarray(cv2.cvtColor(f,cv2.COLOR_BGR2RGB)).resize((480,270))
    img.paste(video,(40,117))
    for rect,c in zip(rects,COLORS):
        d.rectangle(tuple(int(v*480/427)+[40,117][j%2] for j,v in enumerate(rect)),outline=c,width=2)
    card(552,68,626,337)
    txt(572,94,'区域波形与融合权重',17,WHITE,True)
    txt(988,94,'最近 20 秒  ·  相对幅值',14,DIM)
    for i,label in enumerate(['额头','左颊','右颊']):
        y=132+i*63
        txt(574,y,label,15,COLORS[i],True)
        trace(645,y-13,395,40,None if raw is None else raw[i],COLORS[i])
        txt(1064,y,'—' if weights is None else f'{weights[i]:.1%}',17,COLORS[i])
        d.rounded_rectangle((1064,y+18,1150,y+23),3,'#314359')
        if weights is not None:d.rectangle((1064,y+18,1064+86*weights[i],y+23),fill=COLORS[i])
    txt(574,339,'融合',15,MINT,True)
    trace(645,313,395,67,merged,MINT)
    if merged is None:txt(731,345,'积累 20 秒后显示融合波形',14,DIM)
    txt(1064,330,'证据弱' if center is None and end else '滤波中心',13,COLORS[0] if center is None else DIM)
    txt(1064,358,'—' if center is None else f'{center:.2f} Hz',17,MINT)
    for j,(name,unit) in enumerate(zip(['HR','AVNN','SDNN','RMSSD','LF/HF'],['bpm','ms','ms','ms',''])):
        x=22+234*j
        card(x,418,220,89)
        txt(x+17,441,('PRV ' if j else '')+name+'   '+unit,15,DIM,True)
        val=stats[j] if stats else None
        if val is None:
            need=90 if j==4 else 30
            txt(x+17,479,f'需 {need} 秒信号' if end<need*12.5 else '信号不足 · '+stats.flags[j].split('、')[0],14,DIM)
        else:
            flag=stats.flags[j]
            hint='  定位波动' if '定位波动' in flag else '  60秒初估' if '60秒' in flag else '  短窗初估' if '短窗' in flag else '  初估' if flag.startswith('初估') else ''
            txt(x+17,477,f'{val:.2f}'+hint,19 if hint else 27,COLORS[0] if hint else MINT if not j else WHITE,True)
    card(22,520,1156,126)
    txt(40,544,'心率趋势   /   bpm',16,WHITE,True)
    if score is not None:
        txt(240,544,f'已确认至 {clock(end)}    ·    候选得分 {score:.2f}',14,DIM)
        txt(570,544,'证据弱，使用宽带' if center is None else '已选频',14,COLORS[0] if center is None else MINT)
    txt(832,544,'最近 4 分钟    ·    2 秒更新    ·    实验估计',14,DIM)
    trace(82,567,1070,59,history,MINT,True)
    if not history:txt(465,596,'正在积累脉搏间期数据',15,DIM)
    d.rectangle((24,663,1176,668),'#24374b')
    d.rectangle((24,663,24+1152*n/7717,668),MINT)
    txt(25,706,clock(n)+' / 10:17     '+str(n)+' / 7717 帧',16)
    for x,w,s in [(700,142,'打开结果目录' if state=='导出完成' else ('继续  Space' if state=='暂停' else '暂停  Space')),(856,142,f'速度  {speed}×  [F]'),(1012,164,'关闭  Esc' if n==7717 else '停止  Esc')]:
        if n==7717 and (x==856 or (x==700 and state!='导出完成')):continue
        d.rounded_rectangle((x,685,x+w,728),9,'#21374a')
        txt(x+17,706,s,15)
    return img

class Viewer:
    def __init__(self,title):
        self.title=title
        self.speed=1
        self.paused=False
        self.key=None
        self.due=time.monotonic()
        cv2.namedWindow(title,cv2.WINDOW_NORMAL|cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(title,1000,623)
        cv2.setMouseCallback(title,self.click)
    def click(self,event,x,y,flags,user):
        if event==cv2.EVENT_LBUTTONUP and 685<=y<=728:
            if 700<=x<=842:self.key=32
            if 856<=x<=998:self.key=102
            if 1012<=x<=1176:self.key=27
    def show(self,f,rects,found,n,signal,history,state=None,out=None):
        while True:
            im=render(f,rects,found,n,signal,history,state or ('暂停' if self.paused else '检测中'),self.speed)
            cv2.imshow(self.title,cv2.cvtColor(np.asarray(im),cv2.COLOR_RGB2BGR))
            now=time.monotonic()
            self.due=max(now,self.due+0.08/self.speed)
            key=cv2.waitKey(80 if state or self.paused else max(1,int((self.due-now)*1000)))
            if self.key is not None:key,self.key=self.key,None
            if key in (27,113) or cv2.getWindowProperty(self.title,cv2.WND_PROP_VISIBLE)<1:return False
            if out:
                if key in (13,32):os.startfile(str(out))
                continue
            if state:return True
            if key in (32,13):self.paused=not self.paused
            if key in (70,102):self.speed={1:2,2:4,4:1}[self.speed]
            if not self.paused:return True
