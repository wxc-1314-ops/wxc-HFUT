"""Regression tests for stream immutability, a frequency step, and missing evidence."""
import numpy as np
from d2 import FS,Stream,Tracker,WIN,HOP
from dashboard import render

def synthetic():
    t=np.arange(1517)/FS
    hz=np.where(t<60,1.3,1.7)
    rng=np.random.default_rng(33)
    wave=np.sin(2*np.pi*np.cumsum(hz)/FS)
    rgb=np.array([145.,110.,87.])*(1+wave[:,None,None]*np.array([-.002,.009,-.003]))
    return rgb+rng.normal(0,.05,(len(t),3,3))

def test():
    s=Stream()
    rgb=synthetic()
    for n in [*range(WIN,len(rgb),HOP),len(rgb)]:
        old=s.pulse.copy()
        view=s.update(rgb[:n],final=n==len(rgb))
        assert old==s.pulse[:len(old)]
        assert len(s.pulse)==(n if s.closed else n-50)
    a=np.array(s.blocks,float)
    for start,end,expected in [(40,60,78),(100,120,102)]:
        region=a[(a[:,0]>=start*FS)&(a[:,0]<=end*FS)]
        print(expected,'bpm: estimated HR, center',np.median(region[:,7]),np.median(region[:,2])*60)
        assert np.all(abs(region[:,7]-expected)<2)
        assert np.all(abs(region[:,2]*60-expected)<2)
    print('center reacquired at',a[(a[:,0]>60*FS)&(abs(a[:,2]*60-102)<2)][0,0]/FS)
    silent=Stream().update(np.ones((WIN,3,3)))
    assert silent[3] is None and silent[5]==0
    for x in [silent,view]:
        render(np.zeros((240,427,3),np.uint8),[],True,1517,x,[78,82],state='检测中')
    print('PASS')
if __name__=='__main__':test()
