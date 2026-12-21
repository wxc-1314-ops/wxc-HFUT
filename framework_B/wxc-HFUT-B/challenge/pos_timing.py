"""Keep POS, peak extraction, FFT and all five features. Only timing parameters vary.
An offline control, never used by the production predictor. See POS波峰计时核验方案.md.
"""
import numpy as np
from scipy.signal import find_peaks,lombscargle,sosfiltfilt
from features import BP,FS
ARMS=('B','L','P','LP')

def quadratic(y,peaks,fallback):
    # Least squares on [-2,-1,0,1,2]. Keep original peak and <= half-tick correction.
    out=fallback.copy()
    valid=(peaks>=2)&(peaks+2<len(y))
    p=peaks[valid]
    x0,x1,x2,x3,x4=[y[p+j]for j in range(-2,3)]
    a=(2*x0-x1-2*x2-x3+2*x4)/14.
    b=(-2*x0-x1+x3+2*x4)/10.
    delta=np.divide(-b,2*a,out=out[valid].copy(),where=a < -1.e-12)
    out[valid]=delta
    return out

def pos(rgb,n):
    """Variable-duration POS projection. Overlap-add by diagonal offsets."""
    frames=np.lib.stride_tricks.sliding_window_view(rgb,n,axis=0)
    x=frames/np.maximum(frames.mean(2,keepdims=True),1e-7)
    s=x[:,1]-x[:,2]
    b=x[:,1]+x[:,2]-2*x[:,0]
    h=s+(s.std(1)/np.maximum(b.std(1),1e-9))[:,None]*b
    h-=h.mean(1,keepdims=True)
    z=np.zeros(len(rgb))
    for k in range(n):z[k:k+len(h)]+=h[:,k]
    return sosfiltfilt(BP,z)

def timed(samples,version='LP'):
    if version not in ARMS:raise ValueError(version)
    # Returns 5 pulse features, spectral concentration, PRV duration, diagnostic.
    result=np.full(5,np.nan)
    if len(samples)<80:return result,0,0,'预热'
    a=np.array(samples)
    t=a[:,0]
    span=t[-1]-t[0]
    if span<9.9 or len(t)/span<6:return result,0,0,'预热或帧率低'
    grid=t[-1]-np.arange(int(span*FS)+1)[::-1]/FS
    y=pos(np.stack([np.interp(grid,t,c) for c in a[:,1:].T],axis=1),round(FS*(3.2 if 'L'in version else 1.6)))
    recent=y[-30*FS:]
    if recent.std()<1e-6:return result,0,0,'无脉搏信号'
    f=np.fft.rfftfreq(2048,1/FS)
    power=np.abs(np.fft.rfft((recent-recent.mean())*np.hanning(len(recent)),2048))**2
    band=(f>=.7)&(f<=2.5)
    freq=f[band][power[band].argmax()]
    q=power[(np.abs(f-freq)<.10)&band].sum()/max(1e-16,power[band].sum())
    if q<.18:return result,q,0,'频谱分散'
    result[0]=60*freq
    peaks=find_peaks(y,distance=max(1,int(.60*FS/freq)),prominence=.45*recent.std())[0]
    if span<29.8:return result,q,0,'积累间期'
    if len(peaks)<8:return result,q,0,'搏间期不足'
    l,m,r=y[peaks-1],y[peaks],y[peaks+1]
    denom=l-2*m+r
    correction=np.divide(.5*(l-r),denom,out=np.zeros_like(l),where=np.abs(denom)>1e-12)
    if 'P'in version:correction=quadratic(y,peaks,correction)
    beats=(peaks+correction.clip(-.5,.5))/FS
    d=np.diff(beats)*1000
    valid=(d>=400)&(d<=1430)&(abs(d-np.median(d))<.35*np.median(d))
    last=beats[:-1]>=max(0,span-30)
    mask=valid&last
    good=d[mask]
    diff=np.diff(d)[mask[1:]&mask[:-1]]
    if len(diff)<7 or good.sum()<min(30,span)*600 or abs(60000/good.mean()-result[0])>15:
        return result,q,0,'搏间期不稳'
    result[1:4]=good.mean(),good.std(ddof=1),np.sqrt(np.mean(diff**2))
    if span<90 or d[valid].sum()<span*600:return result,q,0,'长窗不足'
    x=d[valid]
    if x.std()<.001:return result,q,0,'间期变化不足'
    hz=np.arange(.04,.401,.005)
    p=lombscargle(beats[1:][valid],x-x.mean(),2*np.pi*hz)
    low=p[np.round(hz,4)<.15].sum()
    high=p[np.round(hz,4)>=.15].sum()
    if high<1e-8:return result,q,0,'高频能量不足'
    result[4]=low/high
    return result,q,span,'有效'
