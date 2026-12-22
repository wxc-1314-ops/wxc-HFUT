from studio import *
from PIL import ImageGrab
sys.path.insert(0,str(HOME))
from verify import rows
import ctypes
folder=HOME/'screens';folder.mkdir(exist_ok=True)
r=root_window();r.geometry('1366x700+0+0');ui=App(r);r.maxsize(2100,1200);r.geometry('1366x700+0+0')
def pump(cond,timeout=90):
    start=time.time()
    while not cond():
        r.update();time.sleep(.01)
        assert time.time()-start<timeout
def wait(sec):
    until=time.time()+sec
    pump(lambda:time.time()>=until)
pump(lambda:ui.ready)
ui.file=demo();ui.speed.current(3);ui.start(limit=1575)
sid=id(ui.s)
pump(lambda:ui.s.snap.get('t',0)>20)
ui.pause();wait(.4);a=ui.s.latest[0];wait(.4);assert a==ui.s.latest[0]
ui.select(1);ui.pause()
pump(lambda:ui.s.snap.get('t',0)>103)
ui.pause();wait(.35)
print('pause at',ui.s.snap['t'],r.winfo_width(),r.winfo_height(),flush=True)
def grab():
    import ctypes as ct
    from ctypes import wintypes as wt
    u=ct.windll.user32;g=ct.windll.gdi32
    hwnd=r.winfo_id()
    W,H=r.winfo_width(),r.winfo_height()
    dc=u.GetDC(hwnd);mem=g.CreateCompatibleDC(dc)
    bmp=g.CreateCompatibleBitmap(dc,W,H);old=g.SelectObject(mem,bmp)
    try:
        assert u.PrintWindow(hwnd,mem,3)
        buf=ct.create_string_buffer(W*H*4)
        assert g.GetBitmapBits(bmp,len(buf),buf)
        return Image.frombytes('RGB',(W,H),buf,'raw','BGRX')
    finally:
        g.SelectObject(mem,old);g.DeleteObject(bmp);g.DeleteDC(mem);u.ReleaseDC(hwnd,dc)
for i in range(4):
    ui.select(i);wait(.2);render(ui);r.update_idletasks()
    im=grab()
    im.save(folder/f'page{i+1}.png')
    im.thumbnail((650,360));im.save(folder/f'thumb{i+1}.png')
    assert id(ui.s)==sid
r.geometry('1920x1080+0+0');wait(.35);print('large',r.winfo_width(),r.winfo_height())
for i in range(4):ui.select(i);render(ui);r.update_idletasks()
ui.pause();pump(lambda:not ui.busy)
last=rows(ui.s.folder,'prediction')[-1]
assert abs(last[2]-ui.s.snap['last_score'])<1e-12
print('PASS',ui.s.folder,last[:5],flush=True)
ui.close();r.mainloop()


