from bisect import bisect_left
from scipy.signal import periodogram, peak_widths
import numpy as np
from prv import C, Estimates, analyze, frequency_ratio, summarize, prv_status

class BeatSeries:
    """One immutable pulse timeline per contiguous face segment."""
    def __init__(self):
        self.times=[]
        self.reasons=[]
        self.offsets=[]
        self.ends=[]
        self.peak_times=[]
        self.landmarks=[]
        self.spreads=[]

    def commit(self,stream):
        end=len(stream.pulse)
        start=self.ends[-1] if self.ends else 0
        if end<=start:
            return
        self.ends.append(end)
        # Leave two fixed samples on the right for peak refinement at block boundaries.
        base=max(0,end-375)
        signals=[signal[base:end] for signal in (stream.pulse,stream.wide)]
        narrow=analyze(signals[0])
        wide=analyze(signals[1])
        # Pulse landmarks come from the HR branch. Verify against an independently
        # picked wide-band maximum before deciding whether timing is reliable.
        anchors=narrow['t']+base/C.fs
        broad=wide['t']+base/C.fs
        # Estimate timing from three positions on the same pulse.
        _,_,rising,falling=peak_widths(np.asarray(signals[0]),narrow['peaks'],rel_height=.5,wlen=15)
        for i,peak in enumerate(anchors):
            marks=np.array([(base+rising[i])/C.fs,peak,(base+falling[i])/C.fs])
            t=peak
            if not (start-2)/C.fs<=t<(end-2)/C.fs:
                continue
            t=float(marks.mean())
            if self.times and (t-self.times[-1])*1000<C.min_ms:
                continue
            delta=(broad-peak)*1000
            spread=None
            offset=delta[np.argmin(abs(delta))] if len(delta) else None
            if offset is not None and abs(offset)>C.match_ms:
                offset=None
            if self.times:
                duration=(t-self.times[-1])*1000
                spread=float(np.ptp(marks-self.landmarks[-1])*1000)
                reason=''
                if i and narrow['reasons'][i-1]=='信号中断':
                    reason='信号中断'
                elif duration>C.max_ms:
                    reason='跨度过长'
                elif i and narrow['reasons'][i-1]:
                    reason=narrow['reasons'][i-1]
                self.reasons.append(reason)
            self.peak_times.append(peak)
            self.landmarks.append(marks)
            self.spreads.append(spread)
            self.times.append(t)
            self.offsets.append(offset)

    def window(self,wide,end):
        left=bisect_left(self.times,(end-len(wide))/C.fs)
        right=bisect_left(self.peak_times,(end-2)/C.fs)
        times=np.asarray(self.times[left:right])
        reasons=np.array(self.reasons[left:max(left,right-1)],object)
        f,p=periodogram(wide,C.fs,window='hann',nfft=1500)
        band=(f>=C.band[0])&(f<=C.band[1])
        bpm=f[band][p[band].argmax()]*60
        a=summarize(times,reasons,len(wide)/C.fs,bpm)
        support=np.array([v is not None for v in self.offsets[left:right]],bool)
        a['support']=support.mean() if len(support) else 0.
        shifts=self.spreads[left+1:right]
        a['uncertain']=bool(shifts and np.median(shifts)>1000/C.fs)
        return a

    def metrics(self,pulse,wide,end):
        if end<375:return Estimates([None]*5,['未满30秒']*4+['未满90秒'])
        a=analyze(pulse[end-375:end])
        b=self.window(pulse[end-375:end],end)
        flags=[a['why']]
        confidence=prv_status(b)
        if not confidence[0] and end>=750:
            extended=self.window(pulse[end-750:end],end)
            if prv_status(extended)[0]:
                b=extended
                confidence=(True,'初估·60秒')
        if confidence[0] and b.get('uncertain'):
            confidence=(True,'初估·60秒定位波动' if '60秒' in confidence[1] else '初估·定位波动')
        vals=[None if a['why'] else a['hr']]
        vals.extend(b['values'] if confidence[0] else [None]*3)
        flags.extend([confidence[1]]*3)
        if end<C.spectral_min:
            ratio,why=None,'未满90秒'
        else:
            window=self.window(pulse[max(0,end-1500):end],end)
            ratio,why=frequency_ratio(window)
            if ratio is not None and end<1500:
                why='初估·短窗'
        return Estimates([*vals,ratio],[*flags,why])
