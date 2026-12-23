from fatigue import Fusion
from wrist import Wrist
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
from openpyxl import load_workbook
import numpy as np
import studio
w=Wrist()
f=Fusion()
a=f.alerts
calls=[]
a.sound=calls.append
with patch('local_alerts.time.perf_counter',return_value=100):
 for i in range(301):
    data=' '.join(f'{np.sin(j*2*np.pi*1.2/50)} 0' for j in range(i*10,i*10+10))
    w.feed(f'{40+i*.2} 50 {(i+1)*10} 10 '+data)
 for t in range(0,33,2):a.update(t,.7,True,w,True)
 assert calls==[2,3] and len(a.events)==3 and abs(a.events[0][9]-72)<2
 print(a.events)
 a.update(34,.3,True,w,True);assert a.level==0
 for t in range(36,69,2):a.update(t,.7,False,w,True)
 for t in range(80,113,2):a.update(t,.7,True,w,False)
 assert calls==[2,3]
with patch('local_alerts.time.perf_counter',return_value=103):
 a.update(120,.7,True,w,True)
 assert a.events[-1][3]=='数据中断' and a.events[-1][9] is None
with TemporaryDirectory() as d:
 f.save(Path(d))
 wb=load_workbook(Path(d)/'fatigue.xlsx',read_only=True)
 events=list(wb['腕表联动'].values)[1:]
 assert len(events)==10 and all(r[4]=='未发送' for r in events)
 wb.close()
print('PASS')
