"""One row per incoming frame. D2 values are the latest committed block only."""
from collections import deque
from local_alerts import LocalAlerts
from pathlib import Path
import json, time, math
import numpy as np
from openpyxl import Workbook

HOME=Path(__file__).resolve().parent
NAMES=('EAR','MAR','PERCLOS','Pitch','Roll','HR','AVNN','SDNN','RMSSD','LF/HF')
CONFIG=HOME/'fatigue_model.json'

class Predictor:
    def __init__(self,path):
        import torch
        from lstm_mha_ten import FatigueDetectionModel
        cfg=json.loads(path.read_text(encoding='utf-8-sig'))
        if sorted(cfg['columns'])!=sorted(NAMES):raise ValueError('十维字段顺序未确认')
        self.order=[NAMES.index(x) for x in cfg['columns']]
        self.size=cfg['frames']
        if not isinstance(self.size,int) or not 1<=self.size<=4096:raise ValueError('窗口长度不支持')
        if cfg['positive']!='疲劳' or cfg['normalization']!='window_minmax':
            raise ValueError('标签或归一化与脚本不匹配')
        self.file=path.parent/cfg['weights']
        state=torch.load(self.file,map_location='cpu',weights_only=True)
        for key in ('model_state_dict','state_dict'):
            if key in state:state=state[key];break
        self.model=FatigueDetectionModel(10)
        self.model.load_state_dict(state,strict=True)
        self.model.eval()
        if any(not torch.isfinite(v).all() for v in self.model.parameters()):
            raise ValueError('权重含非有限值')
        self.torch=torch

    def score(self,rows):
        x=np.asarray(rows,dtype=float)[:,self.order]
        if x.shape!=(self.size,10) or not np.isfinite(x).all():raise ValueError('输入不完整')
        span=np.ptp(x,axis=0)
        span[span<10*np.finfo(float).eps]=1
        x=((x-x.min(0))/span).astype('float32')
        with self.torch.inference_mode():
            p=self.model(self.torch.from_numpy(x[None])).sigmoid().item()
        if not math.isfinite(p):raise ValueError('分数无效')
        return p

class Fusion:
    def __init__(self):
        self.model=None
        self.status="等待开始检测"
        self.latest=None
        self.history=deque(maxlen=600)
        self.rows=[]
        self.alerts=LocalAlerts()
        self.events=self.alerts.events
        self.pred=[]
        self.enabled=True
        self.alarm=False
        self.last=-1e9
        self.segment=None
        self.window=deque(maxlen=900)
        self.live=False
        self.wrist=None
        self.previous=None

    def load(self,live,wrist):
        self.live,self.wrist=live,wrist
        if not CONFIG.exists():
            self.status='待提供 64 单元权重及训练字段顺序'
            return
        try:
            self.model=Predictor(CONFIG)
            self.window=deque(maxlen=self.model.size)
            self.status='已加载 · '+self.model.file.name
        except Exception as exc:
            self.status='加载失败 · '+str(exc)

    def append(self,tracker,seg,t):
        if tracker.locked and not getattr(self,"backfilled",False):
            for i,old in enumerate(self.rows):
                self.rows[i]=(*old[:5],tracker.rows[i][11],*old[6:])
            self.backfilled=True
        r=tracker.rows[-1]
        block=seg.stream.blocks[-1] if seg and seg.stream.blocks else None
        end=seg.start+(block[1]-1)/12.5 if block else None
        body=block[7:12] if block else [None]*5
        vals=[r[1],r[2],r[11] if len(r)>11 else None,r[3],r[5],*body]
        vals=tuple(float(v) if v is not None and np.isfinite(v) else None for v in vals)
        self.rows.append((len(self.rows)+1,t,end,*vals))
        if seg is not self.segment or self.previous is not None and t-self.previous>.6:
            self.alerts.reset()
            self.window.clear()
            self.last=-1e9
            self.alarm=False
        self.previous=t
        self.segment=seg
        missing=[k for k,v in zip(NAMES,vals) if v is None]
        if missing:self.alerts.reset();self.window.clear();self.alarm=False;self.last=-1e9
        else:self.window.append(vals)
        score=None
        if self.model is None:label='模型未就绪'
        elif missing:label='信号不足'
        elif len(self.window)<self.model.size:label='积累数据'
        elif t-self.last<2 and self.pred:
            _,score,label=self.pred[-1]
        else:
            score=self.model.score(self.window)
            positive=score>.5
            label='疲劳' if positive else '非疲劳'
            self.last=t
            self.pred.append((t,score,label))
            self.alerts.update(t,score,self.live,self.wrist,self.enabled)
            self.alarm=positive
        self.history.append((t,score))
        self.latest=(t,end,vals,label,score,len(self.window),missing)

    def save(self,folder):
        book=Workbook(write_only=True)
        for title,header,rows in [
            ('融合输入',['帧','来源秒','D2截止秒',*NAMES],self.rows),
            ('模型判定',['截止秒','模型分数','类别'],self.pred),
            ('腕表联动',['疲劳事件秒','分数','提醒方式','腕表状态','刺激指令','设备反馈','本机提醒等级','持续判阳秒','腕表包龄秒','腕表近10秒HR bpm'],self.events),
            ('配置',['加载状态','模型列序','窗口帧数','刺激控制'],[[self.status,','.join(NAMES[i] for i in self.model.order) if self.model else None,self.model.size if self.model else None,'禁用']])]:
            sheet=book.create_sheet(title);sheet.append(header)
            for row in rows:sheet.append(row)
        book.save(folder/'fatigue.xlsx')
