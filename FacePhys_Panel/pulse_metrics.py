from bisect import bisect_left
import warnings
import numpy as np

class Display(list):
    pass


SQI_MIN = 0.4  # 短/长窗 SQI 低于此值时不输出 AVNN/SDNN/RMSSD/LF-HF（仅保留诊断值）


class InvalidStep(FloatingPointError):
    pass

class Pulse:
    def __init__(self,t,model,fps):
        self.start=t
        self.model=model
        model.reset()
        self.rate=fps if fps and fps>6 else 30.
        self.stream=self
        self.times,self.raw,self.blocks,self.details=[],[],[],[]
        self.next=5.
        self.view=None
        self.closed=False
        self.intervals=[]
        self.errors=[]
        self.diagnostics=[]
        self.last_wave=np.array([])
        self.display=Display([None]*5)
        self.display.flags=['预热']*5
        self.sqi=0.
        self.end=0.

    def preview(self):
        i=bisect_left(self.times,self.times[-1]-20)
        self.view=([np.array(self.raw[i:])],self.last_wave,None,None,self.display,self.sqi,self.end)

    def analyze(self,span):
        sdk=self.model.sdk
        t=self.times[-1]
        i=bisect_left(self.times,t-span-1e-7)
        ts=np.asarray(self.times[i:])
        fs=(len(ts)-1)/(ts[-1]-ts[0])
        if fs<=6.1:raise ValueError('采样率不足')
        raw=np.interp(np.linspace(ts[0],ts[-1],len(ts)),ts,self.raw[i:])
        if np.ptp(raw)<1e-8:raise ValueError('无波形')
        sqi=float(sdk.SQI(raw,sr=fs))
        y=sdk.bandpass_filter(raw,fs=fs)
        self.hr_band=y.copy()
        try:
            norm=sdk.norm_bvp(y,sr=fs)
            if np.isfinite(norm).all():y=norm
        except (ValueError,IndexError,ZeroDivisionError) as exc:
            self.errors.append((t,span,'归一化回退',str(exc)))
        return fs,sqi,y

    def estimate_hr(self,y,rate,t):
        primary=self.model.sdk.get_hr(y,rate)
        if not hasattr(self,'review'):return primary,'频域'
        try:
            return self.review.choose(t,y,self.hr_band,rate,self.hr_quality,primary)
        except Exception as exc:
            # Review is auxiliary. A failed check must not take down native HR or PRV.
            self.errors.append((t,min(t,30),'复核回退',str(exc)))
            return primary,'频域回退'

    def update(self):
        sdk=self.model.sdk
        t=self.times[-1]
        self.end=t
        values=Display([None]*5)
        values.flags=['预热']*5
        diagnostic=[None]*5
        fs=q=0.
        lf_q=None
        self.last_wave=np.array([])
        def put(i,v,flag):
            if v is not None and np.isfinite(v):
                if not score>SQI_MIN:
                    diagnostic[i]=float(v)
                    if i:
                        values.flags[i]='低 SQI'
                        return
                    flag='低 SQI · '+flag
                values[i]=float(v)
                values.flags[i]=flag
            else:values.flags[i]='无有效值'
        for long in ([False,True] if t>=90 else [False]):
            span=min(t,120 if long else 30)
            idx=[4] if long else [0,1,2,3]
            try:
                rate,score,y=self.analyze(span)
                if not long:
                    fs,q=rate,score
                    self.hr_quality=q
                    self.last_wave=y[-round(20*fs):]
                    put(0,*self.estimate_hr(y,rate,t))
                    idx=[1,2,3]
                    if t<30:continue
                else:lf_q=score
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore',RuntimeWarning)
                    # HeartPy also calculates an unused respiration estimate.
                    warnings.filterwarnings('ignore',message=r'\s*The maximal number of iterations maxit',category=UserWarning,module=r'heartpy\.analysis')
                    r=sdk.get_prv(y,sr=rate)
                if long:put(4,r['LF/HF'],f'{span:.0f}秒')
                else:
                    for j,key in enumerate(('ibi','sdnn','rmssd'),1):put(j,r[key],'30秒')
                    for j,(rr,mask) in enumerate(zip(r['intervals'],r['masks'])):
                        self.intervals.append((t,j+1,float(rr),not bool(mask)))
            except Exception as exc:
                for j in idx:
                    if values[j] is None:values.flags[j]='计算失败'
                self.errors.append((t,span,type(exc).__name__,str(exc)))
        self.display,self.sqi=values,q
        self.diagnostics.append(diagnostic)
        self.blocks.append([t,t,None,q,None,None,None,*values])
        # Show weak observations separately. Never feed diagnostic PRV to fusion or wrist.
        self.display=Display(values)
        self.display.flags=values.flags.copy()
        for i,v in enumerate(diagnostic):
            if v is not None:
                self.display[i]=v
                self.display.flags[i]='低质·复核' if i==0 and '复核峰' in values.flags[i] else '低质·诊断'
        self.details.append((fs,q,lf_q,values.flags))
        self.preview()

