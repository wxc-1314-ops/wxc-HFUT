import studio,engine
from PIL import ImageGrab
import numpy as np
root=studio.make_root()
app=studio.Studio(root)
app.rate.set('最快')
shot=False
def check():
    global shot
    if app.packet and app.packet[1]>=120 and not shot:
        root.update_idletasks()
        ImageGrab.grab(window=root.winfo_id()).save('preview.png')
        shot=True
    if not app.busy:
        print(app.folder,app.status['text'],flush=True)
        root.destroy()
        return
    root.after(50,check)
def save(session):
    a=np.asarray(session.active.stream.blocks,float)
    np.save('panel.npy',a)
    print(a.shape,a[-1],flush=True)
    return original(session)
original=studio.save
studio.save=save
root.after(200,app.begin)
root.after(400,check)
root.mainloop()
