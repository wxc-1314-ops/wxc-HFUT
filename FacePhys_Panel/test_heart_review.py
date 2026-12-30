"""Regression tests independent of video labels. Execute with the project's Python."""
import numpy as np
import sdk_metrics
from pulse_metrics import Pulse
from heart_review import HeartReview
from types import SimpleNamespace
import json

def test_decisions():
    review=HeartReview()
    fs=30.
    times=np.arange(900)/fs
    def wave(bpm):return np.sin(2*np.pi*times*bpm/60)
    def estimate(t,y,q=.8):
        h=sdk_metrics.get_hr(y,fs)
        return review.choose(t,y,y,fs,q,h)[0]
    first=estimate(15,wave(72))
    assert abs(first-72)<1
    assert estimate(22.5,wave(76))==sdk_metrics.get_hr(wave(76),fs)
    # With competing observed peaks, retain the nearby candidate when there is no confirmation.
    mixed=wave(76)+1.08*wave(118)
    assert abs(estimate(30,mixed,.46)-76)<1
    # An unambiguous change must not get clamped, even if the new value equals 60 or 120.
    for i,h in enumerate((60,120,90)):
        assert abs(estimate(37.5+i*7.5,wave(h))-h)<1
    assert estimate(85,mixed)==sdk_metrics.get_hr(mixed,fs)
    assert len(review.rows)==7
    assert HeartReview().last is None

def step(start,end,at,fs=30.):
    # Known phase-continuous step in BVP, not a claim about live camera latency.
    t=np.arange(int(120*fs)+1)/fs
    phase=np.cumsum(np.where(t<at,start,end)/60/fs)
    y=np.sin(2*np.pi*phase)+.12*np.sin(4*np.pi*phase+.3)
    model=SimpleNamespace(reset=lambda:None,sdk=sdk_metrics)
    pulse=Pulse(0,model,fs)
    pulse.review=HeartReview()
    for dt in np.arange(15,120.1,7.5):
        n=int(round(dt*fs))+1
        pulse.times=t[:n].tolist();pulse.raw=y[:n].tolist()
        rate,q,norm=pulse.analyze(min(30.,dt))
        pulse.hr_quality=q
        pulse.estimate_hr(norm,rate,dt)
    r=pulse.review.rows
    def response(key):
        for i,x in enumerate(r[:-1]):
            if x['t']>=at and abs(x[key]-end)<=3 and abs(r[i+1][key]-end)<=3:return x['t']-at
        raise RuntimeError((start,end,key))
    raw,new=response('raw'),response('hr')
    assert new<=raw,(start,end,raw,new)
    return dict(start=start,end=end,at=at,raw=raw,hr=new)
def test_steps():
    return [step(a,b,t) for a,b in [(72,60),(60,72),(72,105),(105,72),(90,120),(120,90)] for t in [45,48.75,51]]
if __name__=='__main__':
    test_decisions()
    print(json.dumps(test_steps()))
