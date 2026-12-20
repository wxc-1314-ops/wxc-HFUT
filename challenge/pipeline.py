"""Live session and reproducible replay. No stimulation transport is present."""
import argparse,json,threading,time,sys
from collections import deque
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
from features import ROOT,RAW,NAMES,WINDOW,Tracker,usable
from model import PILOT,Predictor,DEFAULT
from vision import Mesh,stamp
from report import workbook
PANEL=Path(__file__).resolve().parents[1]/'POS_D2_Panel'
sys.path.insert(0,str(PANEL))
from wrist import Wrist,Comparison
from local_paths import default_video
OUTPUT=ROOT/'results'

class Review:
    def __init__(self,threshold=.5):
        self.threshold=threshold
        self.streak=0
        self.previous=None
    def step(self,t,p):
        if self.previous is not None and t-self.previous>5:self.streak=0
        self.previous=t
        if p is None:
            self.streak=0
            return '不可判定'
        if p<self.threshold:
            self.streak=0
            return '低于阈值'
        self.streak+=1
        if self.streak<3:return '等待复核'
        if self.streak<6:return '模拟一级提醒'
        return '模拟二级提醒'

def clean(x):
    return [float(i) if i is not None and np.isfinite(i) else None for i in x]

def compare(comp,now,t,tracker):
    v=clean(tracker.p)
    sec=tracker.span if tracker.span>=90 else None
    ref=list(comp.wrist.window(now,30))
    ref[4]=comp.wrist.window(now,sec)[4] if sec else None
    diff=[a-b if a is not None and b is not None else None for a,b in zip(v,ref)]
    comp.rows.append([0,t,30,sec,*v,*ref,*diff])

def source_items(source,stop,show,rotation):
    if isinstance(source,Path) and source.suffix.lower()=='.npz':
        data=np.load(source,allow_pickle=False)
        raw=data['raw']
        angle=int(data['angle']); size=len(raw)
        data.close()
        for i,row in enumerate(raw):
            if stop.is_set():break
            yield row,None,time.perf_counter(),angle,size,None
        return
    live=source==0
    cap=cv2.VideoCapture(0 if live else str(source))
    mesh=None
    try:
        if not cap.isOpened():raise RuntimeError('无法打开摄像头或视频，请检查设备、U 盘及权限')
        fps=cap.get(cv2.CAP_PROP_FPS)
        if not live and not 5<fps<=250:raise RuntimeError('视频帧率异常')
        total=0 if live else int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        mesh=Mesh(rotation)
        n=0
        previous=-1
        origin=0
        while not stop.is_set():
            before=time.perf_counter()
            ok,img=cap.read()
            if not ok:break
            now=time.perf_counter()
            if live:
                if not n:origin=now
                t=now-origin
            else:t,origin=stamp(cap,n,fps,previous,origin)
            previous=t
            row,drawn=mesh.observe(img,t,draw=show and n%2==0)
            n+=1
            yield row,drawn,before,mesh.angle,total,now
    finally:
        if mesh:mesh.close()
        cap.release()

def run(source,stop=None,notify=None,wrist=None,model=DEFAULT,limit=0,rotation='auto'):
    if stop is None:stop=threading.Event()
    if source!=0:source=Path(source)
    live=source==0
    cached=not live and source.suffix.lower()=='.npz'
    mode='相机' if live else ('特征回放' if cached else '视频解码')
    net=Predictor(model) if model and Path(model).exists() else None
    note=net.note if net else '无权重，仅提取'
    state=Tracker()
    review=Review(net.threshold if net else .5)
    seq=deque(maxlen=WINDOW)
    comp=Comparison(wrist) if wrist and live else None
    records=[];preds=[];perf=[];events=[]
    last_draw=0
    total=0
    start=time.perf_counter()
    p=None
    label='积累数据'
    stream=source_items(source,stop,bool(notify),rotation)
    angle=None
    try:
        for n,(row,frame,before,angle,count,capture_time) in enumerate(stream,1):
            if count:total=count
            t=row[0]
            v,meta=state.push(row)
            seq.append(v)
            records.append([n,t,*v,*meta,state.status if np.isfinite(v[0]) else '无人脸'])
            infer_ms=None
            if not np.isfinite(v[0]) or not np.isfinite(v[5]):
                p=None
                label=review.step(t,None)
            if n>=WINDOW and n%30==0:
                window=np.array(seq)
                reason='有效'
                p=None
                if net is None:reason='未加载权重'
                elif not usable(window):reason='信号或长窗不足'
                else:
                    t0=time.perf_counter()
                    p=net.score(window)
                    infer_ms=(time.perf_counter()-t0)*1000
                label=review.step(t,p)
                if live and p is not None:
                    label='仅记录分数'
                    review.streak=0
                preds.append([n,t,p,label,reason,review.streak,infer_ms])
                events.append([n,t,label,review.streak,'仅模拟，未发送',0])
            if state.updated and comp and t>=30 and state.rgb and t-state.rgb[0][0]>=29.8:
                compare(comp,capture_time,t,state)
            end=time.perf_counter()
            perf.append([n,t,row[-1],(end-before)*1000,infer_ms])
            if notify and (end-last_draw>.09 and (frame is not None or cached) or n==1):
                notify(dict(n=n,total=total,t=t,v=clean(v),p=p,status=state.status if np.isfinite(v[0]) else '无人脸',
                            label=label,angle=angle,frame=frame,mode=mode,note=note,threshold=review.threshold))
                last_draw=end
            if limit and n>=limit:break
    finally:stream.close()
    if not records:raise RuntimeError('无有效输入帧')
    elapsed=time.perf_counter()-start
    times=np.asarray([i[3] for i in perf])
    calls=[i[4] for i in perf if i[4] is not None]
    measured=[i[3] for i in perf if i[4] is not None]
    first=next((r[1] for r in preds if r[2] is not None),None)
    summary=dict(source='camera' if live else source.name,mode=mode,note=note,frames=n,
                 total=total,rotation=angle,seconds=float(t),processing_s=elapsed,
                 wall_fps=n/elapsed,step_ms_p50=float(np.median(times)),
                 step_ms_p95=float(np.percentile(times,95)),step_ms_max=float(times.max()),
                 with_model_ms_p95=float(np.percentile(measured,95)) if calls else None,
                 model_ms_p95=float(np.percentile(calls,95)) if calls else None,
                 predictions=len(calls),opportunities=len(preds),first_score_s=first,
                 face_rate=float(np.isfinite([r[2] for r in records]).mean()),
                 comparison_windows=len(comp.rows) if comp else 0,sent=0,threshold=review.threshold,
                 model_path=str(model) if net else None,
                 stopped=stop.is_set(),truncated=bool(not cached and not live and total and n<.97*total))
    folder=OUTPUT/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder.mkdir(exist_ok=False,parents=True)
    if notify:notify({'saving':True})
    prefix=['帧','视频时间 s']
    workbook(folder/'fusion.xlsx',[
        ('双模十维',prefix+NAMES+[ '闭眼标记','EAR阈值','频谱集中度','长窗秒数','质量'],records),
        ('说明',['字段','说明'],[['行为','EAR、MAR、PERCLOS 百分比、Pitch 与 Roll 角度'],
          ['生理','HR bpm，三个间期量为 ms，LF/HF 无量纲。视频脉搏间期仅为 PRV 估计。'],
          ['空值','无效或积累中。仅模型端对通过质控的局部缺值使用训练集均值。'],
          ['阈值',review.threshold],['模型',note],['预警','只记录模拟状态，无刺激指令。']])])
    workbook(folder/'behavior.xlsx',[('行为',prefix+NAMES[:5]+['闭眼标记','EAR阈值'],(r[:7]+r[12:14] for r in records))])
    workbook(folder/'physiology.xlsx',[('生理',prefix+NAMES[5:]+['频谱集中度','长窗秒数','质量'],(r[:2]+r[7:12]+r[14:] for r in records))])
    workbook(folder/'prediction.xlsx',[('逐窗判别',prefix+['模型输出','复核结果','质量','连续阳性','推理毫秒'],preds)])
    workbook(folder/'bluetooth_log.xlsx',[('模拟状态',prefix+['复核状态','连续阳性','传输模式','实际下发数'],events)])
    workbook(folder/'performance.xlsx',[
        ('本次运行',['项目','说明'],list(summary.items())),
        ('帧耗时',prefix+['人脸耗时 ms','本次处理 ms','其中模型 ms'],perf)])
    if comp:comp.save(folder)
    (folder/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
    return folder,summary

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--video',type=Path)
    parser.add_argument('--demo',action='store_true')
    parser.add_argument('--model',type=Path,default=DEFAULT)
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--rotation',choices=['auto','0','90','180','270'],default='auto')
    args=parser.parse_args()
    source=RAW/'45_10.npz' if args.demo else (args.video or default_video())
    if source is None:parser.error('请使用 --video 或 --demo')
    folder,summary=run(source,model=args.model,limit=args.limit,rotation=args.rotation)
    print(folder)
    print(json.dumps(summary,ensure_ascii=False,indent=2))
