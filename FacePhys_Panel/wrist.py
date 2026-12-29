"""Local PulseStudio-v5 bridge. All timestamps use Windows QPC seconds."""
from pathlib import Path
import os, subprocess, threading, time
from collections import deque
import numpy as np
from scipy.signal import butter,sosfiltfilt,find_peaks,periodogram,lombscargle
from openpyxl import Workbook
from local_paths import pulse_studio_path

BASE=Path(__file__).resolve().parent
EMPTY=(None,)*5
NAMES=('HR bpm','AVNN ms','SDNN ms','RMSSD ms','LF/HF')

def estimate(x,fs):
    if fs<8 or len(x)<8*fs or not np.isfinite(x).all() or np.ptp(x)<1e-9:
        return EMPTY
    y=sosfiltfilt(butter(2,[.75,3],fs=fs,btype='band',output='sos'),x)
    f,p=periodogram(y,fs,window='hann',nfft=max(len(y),round(fs*60)))
    band=(f>=.75)&(f<=3)
    freq=f[band][p[band].argmax()]
    peaks=find_peaks(y,distance=max(1,int(.62*fs/freq)),prominence=.55*y.std())[0]
    if len(peaks)<6:return EMPTY
    l,m,r=y[peaks-1],y[peaks],y[peaks+1]
    t=(peaks+.5*(l-r)/(l-2*m+r))/fs
    d=np.diff(t)*1000
    ok=(d>=333)&(d<=1334)&(abs(d-np.median(d))<.32*np.median(d))
    good=d[ok]
    if ok.mean()<.8 or good.sum()<.74*1000*len(x)/fs:return EMPTY
    hr=60000/good.mean()
    if abs(hr-60*freq)>10:return EMPTY
    diff=np.diff(d)[ok[1:]&ok[:-1]]
    if len(diff)<10:return (hr,None,None,None,None)
    ratio=None
    u=((t[1:]+t[:-1])/2)[ok]
    if u[-1]-u[0]>=82 and np.diff(u).max()<=4 and len(u)>=60:
        grid=np.linspace(.04,.4,181)
        power=lombscargle(u,good-np.polyval(np.polyfit(u,good,1),u),2*np.pi*grid)
        hf=np.trapz(power[55:],grid[55:])
        if hf>1e-8:ratio=np.trapz(power[:56],grid[:56])/hf
    return (hr,good.mean(),good.std(ddof=1),np.sqrt(np.mean(diff**2)),ratio)

class Wrist:
    def __init__(self):
        self.lock=threading.Lock()
        self.batches=deque()
        self.process=None
        self.state='未连接'
        self.total=0
        self.closing=False

    def start(self):
        if self.process and self.process.poll() is None:return
        exe=pulse_studio_path()
        if not exe or not exe.is_file():
            raise FileNotFoundError('未找到 PulseStudio-v5.exe。请在仓库根目录 local_settings.json 设置 pulse_studio，或设置环境变量 POS_D2_PULSE_STUDIO。')
        net=Path(os.environ['WINDIR'])/'Microsoft.NET/Framework64/v4.0.30319'
        link=BASE/'PulseLink.exe'
        src=BASE/'PulseLink.cs'
        if not link.exists() or link.stat().st_mtime<src.stat().st_mtime:
            compiler=net/'csc.exe'
            if not compiler.is_file():
                raise RuntimeError('未找到 .NET Framework 4.x 编译器 csc.exe，请先安装 .NET Framework 4.x。')
            subprocess.run([compiler,'/nologo','/lib:'+str(net/'WPF'),
                '/r:WindowsBase.dll,PresentationFramework.dll,PresentationCore.dll,System.Xaml.dll',
                '/out:'+str(link),src],check=True,creationflags=subprocess.CREATE_NO_WINDOW)
        self.state='打开中'
        self.process=subprocess.Popen([link,exe],stdin=subprocess.PIPE,stdout=subprocess.PIPE,creationflags=subprocess.CREATE_NO_WINDOW)
        threading.Thread(target=self.read,args=(self.process,),daemon=True).start()

    def read(self,proc):
        try:
            for line in proc.stdout:
                if self.closing:break
                if line.startswith(b'READY'):
                    self.state='请在脉迹窗口连接手环'
                elif line.startswith(b'RESET'):
                    self.reset()
                else:self.feed(line.decode('ascii'))
        finally:
            if self.process is proc:
                self.reset()
                self.state='已断开，请重新连接'

    def reset(self):
        with self.lock:
            self.batches.clear()
            self.total=0
            self.state='等待波形'

    def set_state(self,state):
        with self.lock:
            self.state=str(state)

    def add_batch(self,now,fs,ppgs,ecgs):
        try:
            p=np.asarray(ppgs,dtype=float)
            e=np.asarray(ecgs,dtype=float)
        except (TypeError,ValueError):
            return False
        if len(p)==0 or len(p)!=len(e) or fs<8 or not np.isfinite(p).all() or not np.isfinite(e).all():
            return False
        with self.lock:
            if self.batches:
                prev=self.batches[-1]
                if fs!=prev[1] or now<=prev[0] or now-prev[0]>1:
                    self.batches.clear()
                    self.total=0
            self.total+=len(p)
            self.batches.append((float(now),float(fs),p))
            while self.batches and self.batches[0][0]<now-130:
                self.batches.popleft()
            self.state=f'PPG  {fs:g} Hz'
        return True

    def feed(self,line):
        a=np.fromstring(line,sep=' ')
        if len(a)<6:return
        now,fs,total,n=a[:4]
        if len(a)!=4+2*n or fs<8 or not np.isfinite(a).all():return
        with self.lock:
            if self.batches:
                prev=self.batches[-1]
                if fs!=prev[1] or total-self.total!=n or now-prev[0]>1 or now<=prev[0]:
                    self.batches.clear()
            self.batches.append((now,fs,a[4::2]))
            self.total=total
            while self.batches[0][0]<now-130:self.batches.popleft()

    def window(self,end,seconds):
        with self.lock: batches=list(self.batches)
        if not batches:return EMPTY
        fs=batches[-1][1]
        # Anchor the sample grid to the nearest packet ending at or after the cutoff.
        idx=next((i for i,b in enumerate(batches) if b[0]>=end),len(batches)-1)
        offset=batches[idx][0]-end
        if abs(offset)>.4:return EMPTY
        stop=idx+1
        while idx>0 and batches[idx][0]>end-seconds:idx-=1
        part=batches[idx:stop]
        x=np.concatenate([b[2] for b in part])
        span=part[-1][0]-part[0][0]
        if span<seconds-.45 or abs((len(x)-len(part[0][2]))/fs-span)>.45:return EMPTY
        count=round(fs*seconds)
        right=len(x)-max(0,round(offset*fs))
        if right<count-.25*fs:return EMPTY
        return estimate(x[max(0,right-count):right],fs)

    def live(self):
        with self.lock:last=self.batches[-1] if self.batches else None
        if not last:return self.state
        if time.perf_counter()-last[0]>1:return '数据中断'
        hr=self.window(last[0],10)[0]
        return f'PPG  {last[1]:g} Hz   ·   '+(f'近10秒 {hr:.1f} bpm' if hr else '采集中 / 检查波形与采样率')

    def close(self):
        self.closing=True
        if self.process and self.process.poll() is None:
            self.process.stdin.close()

class Comparison:
    def __init__(self,wrist):
        self.wrist=wrist
        self.rows=[]
        self.values={}

    def record(self,origin,seg):
        block=seg.stream.blocks[-1]
        end=block[1]
        key=(seg.start,block[1])
        if key in self.values or end<30:return
        cutoff=origin+seg.start+end
        seconds=60 if '60秒' in seg.view[4].flags[1] else 30
        ref=list(self.wrist.window(cutoff,30))
        if seconds==60:ref[1:4]=self.wrist.window(cutoff,60)[1:4]
        lf=min(120,end)
        ref[4]=self.wrist.window(cutoff,lf)[4] if end>=90 else None
        self.values[key]=ref
        camera=block[7:12]
        if hasattr(seg,'diagnostics') and seg.sqi<=.5:
            camera[0]=None
        delta=[a-b if a is not None and b is not None else None for a,b in zip(camera,ref)]
        self.rows.append([seg.start,seg.start+end,seconds,lf if end>=90 else None,*camera,*ref,*delta])

    def save(self,folder):
        book=Workbook()
        s=book.active
        s.title='同窗对比'
        s.append(['片段起点 s','信号截止 s','时域窗口 s','频域窗口 s']+[src+' '+name for src in ('摄像头','手环PPG','摄像头减手环') for name in NAMES])
        for row in self.rows:s.append(row)
        s.freeze_panes='E2'
        for col in s.columns:s.column_dimensions[col[0].column_letter].width=23
        stats=book.create_sheet('配对统计')
        stats.append(['指标','配对窗口数','总窗口数','平均差','MAE','RMSE'])
        for i,name in enumerate(NAMES):
            a=np.array([row[14+i] for row in self.rows if row[14+i] is not None])
            stats.append([name,len(a),len(self.rows),*([a.mean(),abs(a).mean(),np.sqrt((a*a).mean())] if len(a) else [])])
        stats.append(['HR 取30秒。时间为电脑接收时刻估计。手环是PPG估计，差异不代表真实误差。'])
        book.save(folder/'comparison.xlsx')
