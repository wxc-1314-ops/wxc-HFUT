"""Seq-rPPG M_1 inference port. See ../Seq_rPPG/model.py and LICENSE."""
from pathlib import Path
import numpy as np
import cv2
from face_regions import sample_regions
from heart_review import HeartReview
from scipy.fft import rfft,irfft
from scipy.interpolate import CubicSpline
from pulse_metrics import Pulse,InvalidStep

class SeqModel:
    label='rppg'
    weights=Path(__file__).resolve().parents[1]/'Seq_rPPG/weights/m1.h5'
    def __init__(self):
        import h5py,sdk_metrics
        self.sdk=sdk_metrics
        self.box=None
        self.w={}
        with h5py.File(self.weights,'r') as f:
            def read(k,v):
                if isinstance(v,h5py.Dataset):
                    self.w['/'.join(k.split('/')[-2:]).split(':')[0]]=v[()]
            f.visititems(read)
        if len(self.w)!=28:raise ValueError('需要 Seq_rPPG 原版 m1.h5')
    def reset(self):pass

    def crop(self,img,lm):
        self.aux=None
        if lm is None:return [],None,False
        h,w=img.shape[:2]
        pts=np.array([(p.x,p.y) for p in lm])
        box=np.array([pts.min(0),pts.max(0)])
        old=self.box
        jump=False
        if old is not None:
            dist=np.linalg.norm(box-old)
            jump=dist>0.6*np.linalg.norm(old[1]-old[0])
            if not jump:
                box=old+np.tanh(10*dist/max(1e-6,np.prod(old[1]-old[0])))*(box-old)
        self.box=box
        (x,y),(u,v)=np.rint(box.clip(0,1)*[w,h]).astype(int)
        if min(u-x,v-y)<8:return [],None,True
        self.aux=sample_regions(img,(x,y,u,v))
        rgb=cv2.resize(img[y:v,x:u],(8,8),interpolation=cv2.INTER_AREA)
        return [np.int32([[x,y],[u,y],[u,v],[x,v]])],rgb[:,:,::-1].copy(),jump

    def conv(self,x,i):
        key=f'conv1d_{i}/'
        w=self.w[key+'kernel']
        k=len(w)
        if i!=30:
            x=np.pad(x,(((k-1)//2,k//2),(0,0)))
        windows=np.lib.stride_tricks.sliding_window_view(x,k,axis=0)[::3 if i==30 else 1]
        return np.einsum('tck,kco->to',windows,w)+self.w[key+'bias']

    def bn(self,x,i):
        def p(name):return self.w[f'batch_normalization_{i}/'+name]
        return np.maximum(0,(x-p('moving_mean'))*p('gamma')/np.sqrt(p('moving_variance')+.001)+p('beta'))

    def spectral(self,x,i):
        z=rfft(x,axis=0)
        z=self.bn(self.conv(np.hstack((z.real,z.imag)),i),i-11)
        return x+irfft(z[:,:64]+1j*z[:,64:],axis=0)

    def predict(self,frames):
        x=frames.astype(np.float32)/255
        axes=(0,1,2)
        x=(x-x.mean(axes))/np.maximum(x.std(axes),1e-6)
        x=self.conv(x.transpose(0,3,1,2).reshape(1350,64),30)
        for i in (31,33):
            x=self.bn(self.conv(self.spectral(x,i),i+1),i-10)
        return self.conv(x,35).ravel()


class SeqPulse(Pulse):
    def __init__(self,*args):
        super().__init__(*args)
        self.frames=[]
        self.next=15.
        self.done=0
        self.review=HeartReview()

    def add(self,t,row):
        now=t-self.start
        self.review.observe(now,row,getattr(self.model,"aux",None))
        self.model.aux=None
        self.times.append(now)
        self.frames.append(row)
        self.raw.append(None)
        if now>=self.next-1e-7:
            self.process()
            self.next+=7.5

    def process(self):
        # Resample the latest full window. Average shared samples on the
        # original time axis. Published metric snapshots remain causal.
        from bisect import bisect_left
        end=self.times[-1]
        start=end-15 if self.done else 0.
        i=bisect_left(self.times,start-1e-7)
        j=max(i-1,0)
        ts=np.asarray(self.times[j:])
        grid=start+np.arange(450)/30
        idx=np.interp(grid,ts,np.arange(len(ts)))
        low=idx.astype(int)
        f=np.asarray(self.frames[j:],np.float32)
        x=f[low]+(f[np.minimum(low+1,len(f)-1)]-f[low])*(idx-low)[:,None,None,None]
        y=self.model.predict(x)
        if not np.isfinite(y).all():raise ValueError('Seq-rPPG 输出异常')
        u=np.asarray(self.times[i:])
        z=CubicSpline(grid,y)(np.minimum(u,grid[-1]))
        n=max(0,self.done-i)
        if n:z[:n]=(z[:n]+self.raw[i:self.done])/2
        self.raw[i:]=z.tolist()
        self.done=len(self.raw)
        self.update()
        # Retain one previous frame for interpolation and tail processing.
        for k in range(getattr(self,'released',0),j):self.frames[k]=None
        self.released=j

    def finish(self):
        if not self.closed and self.done and len(self.raw)>self.done:self.process()
        self.closed=True
