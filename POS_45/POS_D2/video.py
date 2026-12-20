"""Windows desktop viewer for UTA-RLDD 45/0.mp4."""
import argparse, os, time, cv2, numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
fs=12.5
HOME=Path(__file__).resolve().parent
OUT=HOME/'results'
TITLE='MRA-POS D2|   Video Lab'
REGIONS=[(.28,.12,.72,.29),(.18,.51,.40,.71),(.60,.51,.82,.71)]
def frames(video):
    v=cv2.VideoCapture(str(video))
    if not v.isOpened() or v.get(5)!=fs or int(v.get(7))!=7717:
        raise ValueError('请选择 Fold4_part2/45/0.mp4，要求 12.5 fps、7717 帧')
    cwd=os.getcwd()
    try:
        os.chdir(cv2.data.haarcascades)
        det=cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
    finally:os.chdir(cwd)
    box=None
    try:
        for i in range(7717):
            ok,f=v.read()
            if not ok:raise IOError(f'第 {i+1} 帧读取失败')
            f=cv2.rotate(f,cv2.ROTATE_180)
            if i%6==0:
                faces=det.detectMultiScale(cv2.cvtColor(f,cv2.COLOR_BGR2GRAY),1.1,4,minSize=(65,65))
                found=len(faces)>0
                if found:
                    b=np.array(max(faces,key=lambda b:b[2]),float)
                    box=b if box is None else .6*box+.4*b
            if box is None:raise ValueError('首帧未检测到人脸')
            x,y,w,h=np.rint(box).astype(int)
            rects=[(x+int(a*w),y+int(b*h),x+int(c*w),y+int(d*h)) for a,b,c,d in REGIONS]
            rgb=[cv2.mean(f[b:d,a:c])[:3][::-1] for a,b,c,d in rects]
            yield f,rects,rgb,found
    finally:v.release()

