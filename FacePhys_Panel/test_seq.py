"""Cross-check M_1 with CPU torch and exercise the camera path without hardware."""
import torch as t
import torch.nn.functional as F
from seq_backend import SeqModel,np
from engine import run
from threading import Event
from types import SimpleNamespace

def reference(m,rgb):
    w={k:t.tensor(v) for k,v in m.w.items()}
    def conv(x,i):
        k=f'conv1d_{i}/'
        return F.conv1d(x,w[k+'kernel'].permute(2,1,0),w[k+'bias'],
                        stride=3 if i==30 else 1,padding=0 if i==30 else 'same')
    def bn(x,i):
        def p(n):return w[f'batch_normalization_{i}/'+n]
        return F.batch_norm(x,p('moving_mean'),p('moving_variance'),p('gamma'),p('beta'),eps=.001).relu()
    x=t.tensor(rgb).float()/255
    x=(x-x.mean((0,1,2)))/x.std((0,1,2),unbiased=False)
    x=conv(x.permute(0,3,1,2).reshape(1350,64).T[None],30)
    for i in (31,33):
        z=t.fft.rfft(x)
        re,im=bn(conv(t.cat([z.real,z.imag],1),i),i-11).chunk(2,1)
        x=x+t.fft.irfft(t.complex(re,im))
        x=bn(conv(x,i+1),i-10)
    return conv(x,35).flatten().numpy()

def test_seq():
    rng=np.random.default_rng(13)
    frames=rng.integers(0,256,(450,8,8,3),dtype=np.uint8)
    m=SeqModel()
    err=np.max(np.abs(reference(m,frames)-m.predict(frames)))
    print('max abs',err)
    assert err<.001
    class Fake:
        landmarks=[SimpleNamespace(x=v,y=v) for v in (.1,.9)]
        def push(self,*a):pass
        def isOpened(self):return True
        def get(self,k):return 0
        def release(self):pass
        def read(self):return True,rng.integers(0,256,(48,48,3),dtype=np.uint8)
    stop=Event()
    ticks=iter(np.arange(1000)/30)
    def clock():
        u=next(ticks)
        if u>=31:stop.set()
        return u
    s=run(0,0,None,stop,Event(),[1],opener=lambda _:Fake(),clock=clock,behavior=Fake())
    assert np.isfinite(s.active.raw).all() and len(s.active.blocks)==4
    print('camera simulation OK')
if __name__=='__main__':test_seq()
