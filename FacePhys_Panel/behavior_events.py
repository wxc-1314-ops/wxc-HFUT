"""Timestamp-based candidate events, independent of fatigue inference."""
import math

BLINK_MIN=.08
LONG_EYE=.50
OPEN_MAR=.50
MOUTH_MIN=.50
MAX_GAP=.25

class Events:
    def __init__(self):
        self.items=[]
        self.active=[None,None]
        self.last=None

    def close(self,k,t,reason):
        start=self.active[k]
        self.active[k]=None
        if start is None:return
        duration=t-start
        if duration+1e-8<(MOUTH_MIN if k else BLINK_MIN):return
        name='张嘴' if k else '持续闭眼' if duration+1e-8>=LONG_EYE else '眨眼'
        self.items.append((name,start,t,duration,reason))

    def push(self,row):
        t=row[0]
        if self.last is not None and t-self.last>MAX_GAP:
            self.finish('时间中断')
        mar=row[2]
        flags=(row[10] if len(row)>10 else None,
               mar>=OPEN_MAR if math.isfinite(mar) else None)
        for k,on in enumerate(flags):
            if on:
                if self.active[k] is None:self.active[k]=t
            elif on is None:
                if self.last is not None:self.close(k,self.last,'跟踪中断')
            else:self.close(k,t,'结束')
        self.last=t

    def finish(self,reason='采集结束'):
        if self.last is not None:
            for k in (0,1):self.close(k,self.last,reason)
