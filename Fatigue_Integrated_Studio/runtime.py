import os,sys,shutil,tempfile,json
from pathlib import Path
HOME=Path(__file__).resolve().parent
def resources():
    import mediapipe as mp,mediapipe.python.solution_base as sb
    global temp
    if sb.__file__.isascii():return
    temp=tempfile.TemporaryDirectory()
    target=Path(temp.name)/'mediapipe'
    for key in ['face_landmark','face_detection']:
        shutil.copytree(Path(mp.__file__).parent/'modules'/key,target/'modules'/key)
    sb.__file__=str(target/'python/solution_base.py')
if __name__=='__main__':
    sys.path.insert(0,str(HOME.parent/'疲劳检测研究台/framework_B/wxc-HFUT-B/challenge'))
    import pipeline as p,cv2
    resources()
    for name in ['0','10']:
        v=HOME.parent/'数据集/UTA-RLDD/Fold4_part2/45'/(name+'.mp4')
        cap=cv2.VideoCapture(str(v));limit=int(cap.get(5)*126);cap.release()
        print(name,limit,p.run(v,limit=limit,output=HOME/'reference'/name)[0],flush=True)
