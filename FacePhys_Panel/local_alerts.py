"""Local prompts and receive-only wrist context. No BLE writes."""
import time
import math

def wrist_context(wrist,now):
    if wrist is None:return '离线未配对',None,None
    with wrist.lock:
        at=wrist.batches[-1][0] if wrist.batches else None
        if wrist.closing:return '已断开',None,None
        if at is None:return wrist.state,None,None
    age=now-at
    if age<0 or age>1:return '数据中断',age,None
    try:
        hr=wrist.window(at,10)[0]
        if hr is not None and math.isfinite(hr):return '接收中',age,float(hr)
    except (ValueError,ArithmeticError,IndexError):
        return '波形异常',age,None
    return '接收中 · 心率不足',age,None

def local_sound(level):
    import winsound
    winsound.MessageBeep(winsound.MB_ICONEXCLAMATION if level==2 else winsound.MB_ICONHAND)

class LocalAlerts:
    def __init__(self,sound=local_sound):
        self.sound=sound
        self.events=[]
        self.last_sound=-math.inf
        self.reset()

    def reset(self):
        self.start=self.last=None
        self.level=0

    def update(self,t,score,live,wrist,enabled):
        if not math.isfinite(score) or score<=.5:
            self.reset()
            return
        if self.last is None or not 0<t-self.last<=3:
            self.reset()
            self.start=t
        self.last=t
        elapsed=t-self.start
        level=3 if elapsed>=30 else 2 if elapsed>=10 else 1
        if level==self.level:return
        self.level=level
        state,age,hr=wrist_context(wrist if live else None,time.perf_counter())
        method='屏幕提示'
        if not live:method='离线模拟'
        elif not enabled:method='本机提醒关闭'
        elif level>=2:
            if t-self.last_sound<15:method='屏幕提示 · 声音冷却'
            else:
                try:
                    self.sound(level)
                    self.last_sound=t
                    method='电脑提示音' if level==2 else '电脑警示音'
                except (RuntimeError,OSError):method='屏幕提示 · 声音失败'
        self.events.append((t,score,method,state,'未发送','无设备反馈',level,elapsed,age,hr))
