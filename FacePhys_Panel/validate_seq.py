from threading import Event
from engine import run
from behavior import Behavior
from fatigue import Fusion
from export_results import save
import numpy as np
from pathlib import Path
stop=Event()
def send(*args):
    if args[1]>=101:stop.set()
with Behavior() as tracker:
    f=Fusion()
    f.load(False,None)
    s=run(Path('../数据集/UTA-RLDD/Fold4_part2/44/10.mov'),None,send,stop,Event(),[0],behavior=tracker,fusion=f)
    tracker.finish(s.fps)
seg=s.active
print(len(s.frames),len(seg.blocks),seg.details[-1],seg.errors)
assert np.isfinite(seg.raw).all()
folder,msg=save(s)
tracker.save(folder)
f.save(folder)
print(folder,msg)
