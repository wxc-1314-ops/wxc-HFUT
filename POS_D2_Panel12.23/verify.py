from engine import HOME,CORE,frames,Stream,HOP,WIN,regional_pos
from local_paths import default_video
import numpy as np
video=default_video()
if not video:raise SystemExit('未找到默认视频，请配置 local_settings.json 的 dataset_root/video 或 POS_D2_VIDEO')
rgb=[]
d=Stream()
for _,_,row,_ in frames(video):
    rgb.append(row)
    n=len(rgb)
    if n%HOP==0 or n==7717:
        if n<WIN:regional_pos(rgb)
        else:d.update(rgb,final=n==7717)
a=np.array(d.blocks,float)
np.save('reference.npy',a)
print('reference',a.shape,a[-1])
old=np.loadtxt(CORE/'results/updates.csv',delimiter=',',skiprows=1)
print('old differences',np.sum(~np.isclose(old,a,equal_nan=True),axis=0))
if (HOME/'panel.npy').exists():
    np.testing.assert_array_equal(a,np.load('panel.npy'))
    print('matched')
