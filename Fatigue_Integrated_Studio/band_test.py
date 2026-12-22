from bridge import *
import subprocess
from events import Alerts
checks=HOME/'checks';checks.mkdir(exist_ok=True)
import check_wrist
check_wrist.main()
band=Band()
band.start()
for i in range(80):
    if band.state!='打开中':break
    time.sleep(.1)
state=band.state
band.close()
band.process.wait(timeout=12)
data=subprocess.check_output([str(wrist.BASE/'PulseLink.exe'),str(wrist.pulse_studio_path()),'test'],timeout=16)
for line in data.splitlines():
    if line!=b'READY':assert band.feed(line)
assert len(band.wave)==6
assert not band.feed('broken') and not band.fresh()
a=Alerts(False,3,10)
events=[a.step(t,1,False) for t in range(0,16,2)]
assert a.count==2
a.enabled=False
assert a.step(16,1,False)[2]=='已关闭'
(checks/'bridge.json').write_text(json.dumps(dict(start=state,synthetic=data.decode(),events=events,malformed_reset=True,real_device=False),ensure_ascii=False,indent=2),encoding='utf8')
print('PASS',state)

