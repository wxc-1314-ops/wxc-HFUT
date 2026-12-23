"""Camera adapter replay + synthetic wrist. No hardware needed."""
import sys,threading,cv2
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import engine
from wrist import Wrist,Comparison
from openpyxl import load_workbook
from local_paths import default_video,output_root
from time import perf_counter

def simulate():
    w=Wrist()
    comp=Comparison(w)
    origin=perf_counter()-120
    for i in range(601):
        t=(np.arange(5)+5*i)/25
        y=1000+50*np.sin(2*np.pi*1.25*t+.15*np.sin(2*np.pi*.22*t)+.06*np.sin(2*np.pi*.08*t))
        w.feed(f'{origin+t[-1]} 25 {5*i+5} 5 '+' '.join(f'{v} 0' for v in y))
    assert abs(w.window(origin+120,30)[0]-75)<.3
    assert w.window(origin+125,30)[0] is None
    stop=threading.Event()
    class Clip:
        n=0
        cap=cv2.VideoCapture(str(default_video()))
        def isOpened(self):return self.cap.isOpened()
        def read(self):
            self.n+=1
            if self.n>=1500:stop.set()
            return self.cap.read()
        def release(self):self.cap.release()
    clip=Clip()
    packets=[]
    s=engine.run(0,180,lambda *p:packets.append(p) if stop.is_set() else None,stop,threading.Event(),[0],
                 opener=lambda _:clip,clock=lambda:origin+(clip.n-1)/12.5,comparison=comp)
    folder=output_root()/'simulated_wrist'
    folder.mkdir(exist_ok=True,parents=True)
    comp.save(folder)
    wb=load_workbook(folder/'comparison.xlsx',read_only=True)
    print(len(s.frames),len(comp.rows),comp.rows[-1])
    print(list(wb.worksheets[1].values)[1:6])
    assert len(comp.rows)>35 and sum(r[14] is not None for r in comp.rows)>10
    wb.close()
    if '--preview' in sys.argv:
        import studio
        from PIL import ImageGrab
        root=studio.make_root()
        app=studio.Studio(root)
        app.comparison=comp
        app.packet=packets[-1]
        root.update()
        app.draw_video()
        app.draw_signals()
        app.status.config(text='模拟回放')
        app.wrist_state.config(text='合成 PPG  ·  25 Hz')
        app.notice.config(text='示例视频模拟摄像头输入  ·  手环信号为合成数据  ·  仅验证界面与计算流程')
        root.update()
        ImageGrab.grab(window=root.winfo_id()).save(folder/'preview.png')
        root.destroy()
    w.feed(f'{origin+130} 25 3006 1 123 0')
    assert w.window(origin+130,10)[0] is None

if __name__=='__main__':simulate()
