"""D2. 固定窗口的三区 POS 投影、候选频率跟踪和有限延迟重构。"""
import numpy as np
from scipy.signal import butter, filtfilt, periodogram, find_peaks
from unsupervised_methods.utils import detrend
from beats import BeatSeries

FS, WIN, HOP, LAG = 12.5, 250, 25, 50
EPS = 1e-12

def regional_pos(rgb):
    # 向量化复现 D 的 POS 投影和窗口叠加，保留原来的 1.6 秒窗。
    a=np.asarray(rgb,float)
    windows=np.lib.stride_tricks.sliding_window_view(a,20,axis=0)[:-1]
    red,green,blue=np.moveaxis(windows/np.maximum(EPS,windows.mean(-1,keepdims=True)),2,0)
    u,v=green-blue,green+blue-2*red
    h=u+v*u.std(-1,keepdims=True)/np.maximum(v.std(-1,keepdims=True),EPS)
    h-=h.mean(-1,keepdims=True)
    acc=np.zeros((3,len(a)))
    for j in range(20):
        acc[:,j:j+len(h)]+=h[:,:,j].T
    b,c=butter(1,[.75,3],fs=FS,btype="bandpass")
    return np.array([filtfilt(b,c,detrend(z,100).ravel()) for z in acc])

def candidates(r):
    f,p=periodogram(r,FS,window="hann",nfft=1500)
    band=(f>=.75)&(f<=3)
    f,p=f[band],p[:,band]
    p=p/np.maximum(p.sum(1,keepdims=True),EPS)
    top=set()
    for row in p:
        idx=find_peaks(np.r_[-1.,row,-1.],distance=12)[0]-1
        top.update(i for i in idx[row[idx].argsort()[-3:]] if row[i]>0)
    freq=f[sorted(top)] if top else np.array([1.5])
    energy=(abs(freq[:,None]-f)<=.10)@p.T
    # 每个候选频率对应的周期附近，用归一化自相关复核周期性。
    def ac(lag):
        a,b=r[:,:-lag],r[:,lag:]
        return (a*b).sum(1)/np.maximum(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1),EPS)
    acf=np.clip([ac(round(FS/z)) for z in freq],0,1)
    support=np.clip(energy/.35,0,1)
    evidence=.40*support.mean(1)+.35*np.median(support,axis=1)+.25*acf.mean(1)
    return freq,evidence,energy,acf

class Tracker:
    def __init__(self,history=True,smooth=True):
        self.history=history
        self.smooth=smooth
        self.center=None
        self.weights=None
        self.misses=0

    def update(self,r):
        f,e,q,acf=candidates(r)
        winner=e.argmax()
        best=winner
        if self.history and self.center is not None:
            prior=np.exp(-.5*((f-self.center)/.12)**2)
            local=np.max(e[prior>.4],initial=0)
            weak=local<max(.32,.65*e[winner])
            self.misses=self.misses+1 if weak else 0
            if self.misses<3:
                best=(e+.25*prior).argmax()
            else:
                self.misses=0  # 丢失支持时全频段重新捕获
        self.center=float(f[best]) if e[best]>=.30 else None
        good=r.std(1)>1e-7
        w=(q[best]+.015)**2*(.5+acf[best])*good
        if w.sum():w/=w.sum()
        if self.weights is not None and self.smooth:
            w=(.8*self.weights+.2*w)*good
        self.weights=w/w.sum() if w.sum() else np.zeros(3)
        return self.center,self.weights,float(e[best])


class Stream:
    """每次提交 25 帧。final=True 只在文件结束时提交末尾未确认样本。"""
    def __init__(self,history=True,smooth=True):
        self.tracker=Tracker(history,smooth)
        self.pulse=[]
        self.wide=[]
        self.blocks=[]
        self.beats=BeatSeries()
        self.pending=None
        self.closed=False
        self.last=0

    def update(self,rgb,final=False):
        n=len(rgb)
        if self.closed or n<WIN or (not final and n!=(self.last+HOP if self.last else WIN)):
            raise ValueError('窗口必须按 250、275、300… 的顺序提交，最后一次标记 final')
        if final and not (0<n-self.last<=HOP or (not self.last and n==WIN)):
            raise ValueError('结尾前缺少窗口')
        raw=regional_pos(rgb[-WIN:])
        r=raw/np.maximum(np.median(abs(raw),axis=1,keepdims=True),1e-8)
        center,weights,score=self.tracker.update(r)
        broad=weights@r
        narrow=broad.copy()
        if center is not None:
            f=np.fft.rfftfreq(WIN,1/FS)
            gain=.2+.8*np.exp(-.5*((f-center)/.19)**2)
            narrow=np.fft.irfft(np.fft.rfft(broad)*gain)
        # 当前窗口只处理尚未确认的部分。与上一窗口缓存的同一时刻样本交叉淡化。
        start=len(self.pulse)
        remaining=np.stack([narrow,broad])[:,start-(n-WIN):]
        if self.pending is not None:
            k=min(HOP,len(self.pending[0]))
            alpha=(1-np.cos(np.pi*(np.arange(k)+.5)/k))/2
            remaining[:,:k]=self.pending[:,:k]*(1-alpha)+remaining[:,:k]*alpha
        end=n if final else n-LAG
        self.pending=remaining[:,end-start:].copy()
        self.pulse.extend(remaining[0,:end-start])
        self.wide.extend(remaining[1,:end-start])
        self.last,self.closed=n,final
        self.beats.commit(self)
        s=self.beats.metrics(self.pulse,self.wide,end)
        self.blocks.append([n,end,center,score,*weights,*s])
        return raw,np.array(self.pulse[-WIN:]),weights,center,s,score,end
