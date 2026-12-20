from video import frames,HOME,OUT,TITLE
import cv2,argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from report import export
from d2 import Stream,WIN,HOP,regional_pos

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('video',nargs='?',type=Path)
    parser.add_argument('--headless',action='store_true')
    args=parser.parse_args()
    video=args.video or HOME/'0.mp4'
    if not args.video and not video.exists():
        video=HOME.parent.parent/'数据集/UTA-RLDD/Fold4_part2/45/0.mp4'
    rgb=[];history=[];signal=(None,)*6+(0,)
    d2=Stream()
    if not args.headless:
        from dashboard import Viewer
        ui=Viewer(TITLE)
    for f,rects,row,found in frames(video.resolve()):
        rgb.append(row)
        n=len(rgb)
        if n%HOP==0 or n==7717:
            if n<WIN:
                signal=(regional_pos(rgb),None,None,None,None,None,0)
            else:
                signal=d2.update(rgb,final=n==7717)
                hr=signal[4][0]
                if signal[-1]>=375:history.append(hr)
        if not args.headless and not ui.show(f,rects,found,n,signal,history):return
    if args.headless:return export(d2,OUT)
    with ThreadPoolExecutor(1) as pool:
        job=pool.submit(export,d2,OUT)
        while not job.done():
            if not ui.show(f,rects,found,n,signal,history,'正在导出'):break
        job.result()
    if cv2.getWindowProperty(TITLE,cv2.WND_PROP_VISIBLE)>0:
        ui.show(f,rects,found,n,signal,history,'导出完成',OUT)

if __name__=='__main__':
    try:main()
    finally:cv2.destroyAllWindows()
