"""Local PulseStudio-v5 bridge. All timestamps use Windows QPC seconds."""
from pathlib import Path
import os, subprocess, threading, time
from collections import deque, Counter
from scipy.integrate import trapezoid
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
    den=l-2*m+r
    shift=np.divide(.5*(l-r),den,out=np.zeros_like(m),where=np.abs(den)>1e-12)
    t=(peaks+np.clip(shift,-.5,.5))/fs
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
    # Synthetic constant pulses can otherwise produce a finite ratio entirely
    # from filter edges. The 2 ms guard is an engineering tolerance, not a clinical cutoff.
    if good.std(ddof=1)>=2. and u[-1]-u[0]>=82 and np.diff(u).max()<=4 and len(u)>=60:
        grid=np.linspace(.04,.4,181)
        power=lombscargle(u,good-np.polyval(np.polyfit(u,good,1),u),2*np.pi*grid)
        hf=trapezoid(power[55:],grid[55:])
        if hf>1e-8:ratio=trapezoid(power[:56],grid[:56])/hf
    return (hr,good.mean(),good.std(ddof=1),np.sqrt(np.mean(diff**2)),ratio)

class Wrist:
    def __init__(self):
        self.lock=threading.Lock()
        self.batches=deque()
        self.process=None
        self.state='未连接'
        self.total=0
        self.closing=False
        self.stats=Counter()
        self.last_error=None

    def counts(self):
        """Bridge batches and continuity, never a BLE loss measurement."""
        with self.lock:
            return {name:int(self.stats[name]) for name in
                ('batches','samples','malformed','resets','clock_gaps','rate_changes','jumps','skipped_samples')}

    def _invalid(self):
        with self.lock:
            self.stats['malformed']+=1
            self.last_error='数据格式异常，等待连续波形'
            self.batches.clear()
            self.total=0
            self.state=self.last_error
        return False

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
        self.closing=False
        self.reset()
        self.state='打开中'
        self.process=subprocess.Popen([link,exe],stdin=subprocess.PIPE,stdout=subprocess.PIPE,creationflags=subprocess.CREATE_NO_WINDOW)
        threading.Thread(target=self.read,args=(self.process,),daemon=True).start()

    def read(self,proc):
        try:
            for line in proc.stdout:
                if self.closing or self.process is not proc:break
                code=line.strip()
                if code==b'READY':
                    self.state='请在脉迹窗口连接手环'
                elif code==b'RESET':
                    self.reset()
                else:self.feed(code)
        finally:
            if self.process is proc:
                self.reset()
                self.state='已断开，请重新连接'

    def reset(self):
        with self.lock:
            self.stats['resets']+=1
            self.batches.clear()
            self.total=0
            self.state='等待波形'

    def feed(self,line):
        # PulseLink emits 4 fields then N PPG/ECG pairs. np.fromstring
        # can silently read a numeric prefix of a malformed line.
        if isinstance(line,bytes):
            try:line=line.decode('ascii')
            except UnicodeError:return self._invalid()
        if (not isinstance(line,str) or len(line)>524288 or
              line.translate(str.maketrans('','','0123456789+-.eE \t\r\n'))):
            return self._invalid()
        fields=line.split()
        if len(fields)<6 or len(fields)>4+2*4096 or len(fields)%2:return self._invalid()
        try:
            a=np.asarray(fields,dtype=np.float64)
        except (TypeError,ValueError,OverflowError):
            return self._invalid()
        if not np.isfinite(a).all():return self._invalid()
        now,fs,total,n=a[:4]
        if (now<0 or not 8<=fs<=5000 or n!=(len(a)-4)//2 or total<n or
                total>2**53-1 or total!=int(total) or abs(a[4:]).max()>1.e12):
            return self._invalid()
        total,n=int(total),int(n)
        with self.lock:
            if self.batches:
                prev=self.batches[-1]
                changed=fs!=prev[1]
                jump=total-self.total!=n
                gap=now-prev[0]>1 or now<=prev[0]
                if changed or jump or gap:
                    self.stats['clock_gaps']+=int(gap)
                    self.stats['rate_changes']+=int(changed)
                    self.stats['jumps']+=int(jump)
                    self.stats['skipped_samples']+=max(0,total-self.total-n)
                    self.batches.clear()
            self.stats['batches']+=1
            self.stats['samples']+=n
            self.batches.append((now,fs,a[4::2].copy()))
            self.total=total
            self.state='等待连续波形'
            while self.batches[0][0]<now-310:self.batches.popleft()
        return True

    def window(self,end,seconds):
        if not np.isfinite(end) or not np.isfinite(seconds) or not (8<=seconds<=300.001):return EMPTY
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
        end=block[1]/12.5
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
