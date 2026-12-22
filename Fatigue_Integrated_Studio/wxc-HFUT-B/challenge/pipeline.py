"""PC capture, feature replay and Excel export. No intervention transport."""
import argparse,json,threading,time,sys
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
from features import ROOT,RAW,FS,WINDOW,STRIDE,SECONDS,Timeline,Windows,quality,read_raw,raw_id,MAX_GAP
from model import Predictor,DEFAULT
from vision import Mesh,stamp
import brow
import full_record
from session_log import SessionLog,finite
# Reuse the shared local path configuration and keep the B wrist parser isolated.
PANEL=Path(__file__).resolve().parents[3]/'POS_D2_Panel'
sys.path.insert(0,str(PANEL))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'POS_D2_Panel'))
from wrist import Wrist
from local_paths import default_video
OUTPUT=ROOT/'results'
DEMO=RAW/'demo.npz'
FULL=ROOT/'models'/'all'/'fusion.pt'
QK=ROOT/'models'/'qk'/'fusion.pt'
CHOICES={'独立测试版':DEFAULT,'点积实验版':QK,brow.TITLE:brow.WEIGHT,'全量复训版':FULL}

def load_model(path):
    """Reject missing, corrupted, or swapped release weights. None explicitly means extraction."""
    if path is None:return None,None
    path=Path(path).resolve()
    if not path.is_file():raise FileNotFoundError(path)
    digest=raw_id(path)
    source={}
    for name,pt in CHOICES.items():
        if path==pt.resolve():
            selected=path.with_name('selected.json')
            if not selected.is_file():raise ValueError(f'{name}缺少模型来源记录')
            source=json.loads(selected.read_text(encoding='utf-8'))
            if digest!=source.get('sha256'):raise ValueError(f'{name}与登记的权重不一致，已停止计算')
            break
    net=Predictor(path)
    if net.cfg.readout!='step':
        raise ValueError('研究台仅接受逐步分类、整窗汇总的模型。末查询权重仅供离线对照。')
    # Never let a chin/forehead mismatch silently change the trained input.
    if path==brow.WEIGHT.resolve() or net.tag.startswith('B_paper_pose'):
        if path!=brow.WEIGHT.resolve() or net.tag!=brow.TAG:
            raise ValueError('请使用已核验的论文校正版模型。几何对照权重不供在线使用。')
        if source.get('protocol',{}).get('version')!=brow.version() or source.get('tag')!=net.tag:
            raise ValueError('头姿模型与特征计算版本不匹配，已停止计算。')
    if digest!=raw_id(path):raise ValueError('载入期间权重文件变化，请重新检查')
    return net,digest


class Review:
    """Refresh scores every two seconds; never count overlapping votes as new evidence."""
    def __init__(self,threshold=.5):
        self.threshold=threshold
        self.reset()

    def reset(self):
        self.streak=0
        self.last_vote=self.previous=None
        self.counted=False

    def step(self,t,p,enabled=True):
        if self.previous is not None and (t<=self.previous or t-self.previous>STRIDE/FS+1e-4):
            self.reset()
        self.counted=False
        if p is None or not np.isfinite(p):
            self.reset()
            return '不可判定'
        if not enabled:
            self.reset()
            return '仅记录分数'
        if p<self.threshold:
            self.reset()
            return '低于阈值'
        self.previous=t
        if self.last_vote is None or t-self.last_vote>=SECONDS-1e-6:
            self.streak+=1
            self.last_vote=t
            self.counted=True
        if self.streak<3:return '等待复核'
        if self.streak<6:return '模拟一级提醒'
        return '模拟二级提醒'


def compare(wrist,now,t,state,segment_start):
    v=list(map(finite,state.p))
    # Compare a new LF/HF estimate once only, at its actual calculation time.
    sec=state.span if state.span>=90 and abs(t-state.last_lf)<1.e-6 and v[4] is not None else None
    if sec is None:v[4]=None
    short=min(30.,t-segment_start)
    ref=list(wrist.window(now,short))
    ref[4]=wrist.window(now,sec)[4] if sec else None
    ref=list(map(finite,ref))
    diff=[a-b if a is not None and b is not None else None for a,b in zip(v,ref)]
    return [segment_start,t,short,sec,*v,*ref,*diff]


def source_items(source,stop,show,rotation,forehead=False):
    if isinstance(source,Path) and source.suffix.lower()=='.npz':
        raw,angle,_=brow.restored(source) if forehead else read_raw(source)
        size=len(raw)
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
        mesh=brow.BrowMesh(rotation) if forehead else Mesh(rotation)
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
            row,drawn=mesh.observe(img,t,draw=show)
            n+=1
            yield row,drawn,before,mesh.angle,total,now
    finally:
        if mesh:mesh.close()
        cap.release()


def run(source,stop=None,notify=None,wrist=None,model=DEFAULT,limit=0,rotation='auto',output=OUTPUT):
    stop=stop if stop is not None else threading.Event()
    if source!=0:source=Path(source)
    live=source==0
    cached=not live and source.suffix.lower()=='.npz'
    mode='相机' if live else ('特征回放' if cached else '视频解码')
    if limit<0:raise ValueError('帧数限制不能为负')
    net,model_digest=load_model(model)
    clock=Timeline()
    note=net.note if net else '无权重，仅提取'
    state=clock.state
    seq=Windows()
    ending=full_record.EndBuffer()
    review=Review(net.threshold if net else .5)
    # The B study is an evaluation tool. No decision can write a BLE command.
    simulate=False
    compare_live=wrist is not None and live
    before_bridge=wrist.counts() if compare_live and hasattr(wrist,'counts') else None
    segment_start=active_segment=last_rgb=None
    route='等待满窗'
    last_draw=0
    total=n=0
    history_p=history_t=history_label=None
    p=score_time=None
    score_frame=-1
    label='积累数据'
    setup=dict(query_schema=1,source='camera' if live else source.name,mode=mode,note=note,
               sent=0,threshold=review.threshold if net else None,simulation=simulate,
               model_path=str(model) if net else None,model_tag=net.tag if net else None,
               model_sha256=model_digest,project='HFUT-B',
               ear_input='window' if net and getattr(net.cfg,'relative',0) else 'raw' if net else None,
               step_samples=net.cfg.block if net else None,step_count=WINDOW//net.cfg.block if net else None,
               readout=net.cfg.readout if net else None,lstm_width=net.cfg.width if net else None,
               window_s=SECONDS,refresh_s=STRIDE/FS,review_spacing_s=SECONDS)
    forehead=net is not None and getattr(net,'tag','')==brow.TAG
    setup['pose_template']='鼻尖、额头、眼角、嘴角，正深度' if forehead else '鼻尖、下巴、眼角、嘴角'
    if forehead:
        setup['pose_version']=brow.version()
        if cached and (brow.CACHE/source.name).is_file():
            setup['pose_cache_sha256']=raw_id(brow.CACHE/source.name)
        stream=source_items(source,stop,bool(notify),rotation,forehead=True)
    else:stream=source_items(source,stop,bool(notify),rotation)
    start=time.perf_counter()
    log=None
    completed=False

    def snapshot(final=False):
        return dict(n=n,total=total,t=t,v=list(map(finite,v)),p=p,status=state.reason,
                    label=label,angle=angle,frame=frame,mode=mode,note=note,threshold=review.threshold,
                    score_time=score_time,last_score=history_p,last_time=history_t,final=final,route=route)

    try:
        for n,(row,frame,before,angle,count,capture_time) in enumerate(stream,1):
            if log is None:
                folder=Path(output)/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
                folder.mkdir(exist_ok=False,parents=True)
                log=SessionLog(folder)
                log.remember(setup)
            if count:total=count
            t=float(row[0])
            v,meta,ticks=clock.advance(row)
            if not live and net is not None:ending.push(clock.previous)
            infer_ms=None
            for tick in ticks:
                k,_,segment,used,confidence=tick
                if seq.append(tick):
                    review.reset()
                    p=score_time=None
                    label='积累数据'
                    route='等待满窗'
                if k<WINDOW or k%STRIDE:continue
                at=k/FS
                window=seq.view()
                reason=quality(window)
                p=score_time=None
                diagnostic=None
                peaks=[None]*4
                route='跳过'
                if net is None:reason='未加载权重'
                elif reason=='有效':
                    t0=time.perf_counter()
                    diagnostic=net.inspect(window,seq.reliability(),explain=True)
                    if diagnostic is not None:
                        p=diagnostic['p']
                        route='双模参与' if diagnostic['pulse']>1.e-7 else '仅行为可用'
                        # End of top-attended key bin for each head. Not causal attribution.
                        peaks=(at-SECONDS+(np.argmax(diagnostic['key'],axis=1)+1)*net.cfg.block/FS).tolist()
                    else:reason='模型输出异常'
                    infer_ms=(time.perf_counter()-t0)*1000
                full_record.remember(log,net,at,diagnostic)
                label=review.step(at,p,simulate)
                if p is not None:
                    label='研究 · 达阈值' if p>=review.threshold else '研究 · 低于阈值'
                    history_p,history_t,history_label=p,at,label
                    score_time,score_frame=at,n
                log.add('pred',[n,at,p,label,reason,review.streak,infer_ms,int(review.counted),at-SECONDS,
                                np.isfinite(window).all(1).sum()/WINDOW,segment,used,
                                int(p>=review.threshold) if p is not None else None,route,
                                diagnostic['face'] if diagnostic else None,
                                diagnostic['pulse'] if diagnostic else None,
                                diagnostic['bins'] if diagnostic else None,*peaks])
            if not np.isfinite(v[:5]).all() or seq.segment!=state.segment:
                review.reset()
                p=score_time=None
                label='不可判定'
                route='信号不足'
            if compare_live and state.rgb and abs(state.rgb[-1][0]-t)<1.e-8:
                if active_segment!=state.segment or last_rgb is None or t-last_rgb>MAX_GAP:
                    active_segment=state.segment
                    segment_start=state.rgb[0][0]
                last_rgb=t
                if state.updated and t-segment_start>=29.8:
                    log.add('refs',compare(wrist,capture_time,t,state,segment_start))
            end=time.perf_counter()
            log.add('frames',[n,t,*v,*meta,state.reason,row[-1],(end-before)*1000,infer_ms,state.segment,
                              *(state.reference or (None,None,None))])
            if notify and (end-last_draw>.09 or n==1):
                notify(snapshot())
                last_draw=end
            if limit and n>=limit:break
        if not n:
            if stop.is_set():raise InterruptedError('已取消，未收到输入帧')
            raise RuntimeError('无有效输入帧')
        elapsed=time.perf_counter()-start
        stopped=stop.is_set()
        limited=bool(limit and n>=limit and (not total or n<total))
        # Even one unreceived frame means the decoded tail is not a verified ending.
        # The container's declared count is a cross-check, not proof of corruption.
        truncated=bool(not stopped and not limited and
                       (live or (not cached and total>0 and n<total)))
        if stopped or truncated or limited:
            p=score_time=None
            label='已停止' if stopped else '输入中断' if truncated else '已截取'
        elif n!=score_frame and p is not None:
            p=score_time=None
            label='末帧未评分'
        if notify:
            notify(snapshot(final=True))
            notify({'saving':True})
        stream.close()
        summary=dict(**setup,frames=n,total=total,rotation=angle,seconds=t,
                     processing_s=elapsed,wall_fps=n/elapsed,**log.metrics(),
                     stopped=stopped,truncated=truncated,limited=limited,
                     final_score=p,final_label=label,final_signal=state.reason,last_score=history_p,
                     last_label=history_label,pose_rejected=state.rejected,segments=state.segment+1,
                     result_policy='研究分数，禁用刺激',score_is_calibrated=False)
        if before_bridge is not None:
            after_bridge=wrist.counts()
            summary.update({'wrist_'+k:int(after_bridge[k]-val)for k,val in before_bridge.items()})
            summary['wrist_clock']='Windows 接收时钟，对照未校准'
            summary['wrist_rate_scope']='仅接收程序计数，不代表低功耗蓝牙空口丢包率'
        summary.update(ending.endpoint(log,summary,net))
        summary.update(full_record.summarize(log,summary))
        log.remember(summary)
        log.export(summary,compare_live)
        tmp=folder/'summary.tmp'
        tmp.write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
        tmp.replace(folder/'summary.json')
        completed=True
        return folder,summary
    finally:
        try:stream.close()
        finally:
            if log is not None:log.close(completed)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    choice=parser.add_mutually_exclusive_group()
    choice.add_argument('--video',type=Path)
    choice.add_argument('--demo',action='store_true')
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--features-only',action='store_true')
    parser.add_argument('--model',type=Path,default=DEFAULT)
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--rotation',choices=['auto','0','90','180','270'],default='auto')
    args=parser.parse_args()
    if args.demo and not DEMO.is_file():parser.error('本地未配置样例缓存，使用 --video 选择自己的视频。')
    source=DEMO if args.demo else (args.video or default_video())
    if source is None:parser.error('请使用 --video 或 --demo')
    if not args.features_only and not args.model.is_file():parser.error('找不到 B 版模型，可用 --features-only 只提取数值')
    folder,summary=run(source,model=None if args.features_only else args.model,
                       limit=args.limit,rotation=args.rotation,output=args.output)
    print(folder)
    print(json.dumps(summary,ensure_ascii=False,indent=2))
