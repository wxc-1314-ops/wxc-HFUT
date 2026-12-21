"""An opt-in POS timing control for development trials, independent of locked B.

The 15 Hz external clock remains untouched. POS uses a 30 Hz working grid.
Only completed windows are read, with no value from after the current timestamp.
Use the same skin pixels and five pulse output columns. No contact data or
external subject calibration is involved. These estimates are not ECG values.
"""
import numpy as np
from scipy.signal import butter,sosfiltfilt,find_peaks,lombscargle
from scipy.interpolate import CubicSpline
from features import MAX_GAP
GRID=30
EDGE=2.5
TAPER=round(EDGE*GRID)
SEC=30
ORDER=3
BAND=butter(ORDER,[.7,2.5],fs=GRID,btype='bandpass',output='sos')
NS=round(1.6*GRID)
FFT=8192
FREQ=np.fft.rfftfreq(FFT,1/GRID)
INSIDE=(FREQ>=.7)&(FREQ<=2.5)
VHZ=np.arange(.04,.401,.005)
IS_LF=np.round(VHZ,4)<.15
# Reject division of two negligible periodogram energies when interval variation
# is below our synthetic resolution test. Not a physiological cut-off.
NUMERIC_MS=2.

def pos_precise(rgb):
    n=NS
    # Standard POS projection. At most n complete windows contribute to a point.
    # Carry the exact per-window coefficients back by overlap-add.
    x=np.lib.stride_tricks.sliding_window_view(rgb,n,axis=0)
    mu=x.mean(2)
    s=x[:,1,:]/mu[:,1,None]-x[:,2,:]/mu[:,2,None]
    y=x[:,1,:]/mu[:,1,None]+x[:,2,:]/mu[:,2,None]-2*x[:,0,:]/mu[:,0,None]
    a=s.std(1)/np.maximum(y.std(1),1e-9)
    coeff=np.stack((-2*a,1+a,a-1),axis=1)/mu
    # h has zero mean over each window by construction.
    out=np.zeros((len(rgb)+1,3))
    out[:len(coeff)]+=coeff
    out[n:]-=coeff
    pulse=np.einsum('ij,ij->i',np.cumsum(out[:-1],axis=0),rgb)
    # Output remains in the same scale in the fully supported region.
    count=np.minimum(np.minimum(np.arange(1,len(rgb)+1),np.arange(len(rgb),0,-1)),n)
    pulse*=n/count
    return sosfiltfilt(BAND,pulse)

def spectrum(y,guard):
    power=np.abs(np.fft.rfft((y-y.mean())*np.hanning(len(y)),FFT))**2
    k=np.flatnonzero(INSIDE)[power[INSIDE].argmax()]
    l,m,r=power[k-1:k+2]
    den=l-2*m+r
    offset=np.clip(.5*(l-r)/den,-.5,.5)if den<-1.e-15 else 0.
    freq=np.clip((k+offset)*GRID/FFT,.7,2.5)
    total=power[INSIDE].sum()
    q=power[(abs(FREQ-freq)<.10)&INSIDE].sum()/max(total,1.e-16)
    if q<.18:return freq,q,'频谱分散'
    if guard:
        peaks=find_peaks(power,prominence=m*.06)[0]
        # Contending narrow-band nonharmonic components can give a perfectly
        # repeatable but unrelated rhythm. Abstain rather than force a peak.
        for i in peaks:
            g=FREQ[i]
            if not INSIDE[i] or abs(g-freq)<.25 or min(abs(g-2*freq),abs(2*g-freq))<.12:continue
            q2=power[(abs(FREQ-g)<.08)&INSIDE].sum()/max(total,1.e-16)
            if guard=='pair' and q+q2<.78:continue
            if q2>=.06 and power[i]>=m*.06:
                return freq,q,'存在多个独立频峰'
    return freq,q,'有效'

def pulse_refined(samples,guard='pair'):
    result=np.full(5,np.nan)
    if len(samples)<80:return result,0,0,'预热'
    a=np.asarray(samples)
    t=a[:,0]
    dt=np.diff(t)
    if (not np.isfinite(a).all() or (dt<=0).any() or (dt>MAX_GAP).any() or (a[:,1:]<1).any()):
        return result,0,0,'时间或颜色数据中断'
    span=t[-1]-t[0]
    if span<9.9 or len(t)/span<6:return result,0,0,'预热或帧率低'
    grid=t[-1]-np.arange(int(span*GRID)+1)[::-1]/GRID
    grid=np.clip(grid,t[0],t[-1])
    rgb=CubicSpline(t,a[:,1:],axis=0,bc_type='natural',extrapolate=False)(grid)
    if not np.isfinite(rgb).all() or np.min(rgb)<1:return result,0,0,'肤色数据不连续'
    sig=pos_precise(rgb)
    # Exclude both boundary transients in the already acquired interval.
    core=sig[TAPER:-TAPER]
    recent=core[-SEC*GRID:]
    if len(recent)<4*GRID or recent.std()<1e-6:return result,0,0,'无脉搏信号'
    hz,q,status=spectrum(recent,guard)
    if status!='有效':return result,q,0,status
    result[0]=60*hz
    if span<29.8:return result,q,0,'积累间期'
    peaks=find_peaks(core,distance=max(1,int(.60*GRID/hz)),prominence=.45*recent.std())[0]
    if len(peaks)<8:return result,q,0,'搏间期不足'
    l,m,r=core[peaks-1],core[peaks],core[peaks+1]
    den=l-2*m+r
    offset=np.divide(.5*(l-r),den,out=np.zeros_like(l),where=np.abs(den)>1.e-12)
    beats=(peaks+offset.clip(-.5,.5))/GRID
    d=np.diff(beats)*1000
    ok=(d>=400)&(d<=1430)&(abs(d-np.median(d))<.35*np.median(d))
    available=(len(core)-1)/GRID
    take=ok&(beats[:-1]>=max(0,available-SEC))
    good=d[take]
    diff=np.diff(d)[take[1:]&take[:-1]]
    if len(diff)<7 or good.sum()<min(SEC,available)*600 or abs(60000/good.mean()-result[0])>15:
        return result,q,0,'搏间期不稳'
    result[1:4]=good.mean(),good.std(ddof=1),np.sqrt(np.mean(diff**2))
    if span<90 or d[ok].sum()<available*600:return result,q,0,'长窗不足'
    x=d[ok]
    if x.std()<NUMERIC_MS:return result,q,0,'间期变化接近数值分辨率'
    p=lombscargle(beats[1:][ok],x-x.mean(),2*np.pi*VHZ)
    lf=p[IS_LF].sum()
    hf=p[~IS_LF].sum()
    if hf<max(1.e-8,(lf+hf)*1.e-5):return result,q,0,'高频能量不足'
    result[4]=lf/hf
    return result,q,available,'有效'
