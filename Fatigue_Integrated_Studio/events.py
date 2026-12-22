import winsound
class Alerts:
    def __init__(self,live,confirm,cooldown):
        self.live,self.confirm,self.cooldown=live,confirm,cooldown
        self.enabled=True
        self.last=-1e9
        self.prev=None
        self.streak=self.count=self.episodes=0
        self.latest=None
        self.durations=[0.,0.]
    def step(self,t,d,connected):
        contiguous=self.prev and abs(t-self.prev[0]-2)<.001
        if contiguous and self.prev[1]!=None:self.durations[self.prev[1]]+=2
        if not contiguous or d!=1:self.streak=0
        self.prev=t,d
        if d!=1:return
        self.streak+=1
        if self.streak==1:self.episodes+=1;self.latest=t
        if not self.enabled:msg='已关闭'
        elif self.streak<self.confirm:msg='待确认'
        elif t-self.last<self.cooldown:msg='冷却中'
        else:
            self.count+=1
            self.last=t
            msg='离线模拟提醒'
            if self.live:
                msg='电脑提醒'
                try:winsound.MessageBeep()
                except RuntimeError:msg='电脑提醒 · 声音失败'
        return [t,self.streak,msg,'模拟' if not self.live else ('接收中' if connected else '未连接 / 联动停止'),'未发送','无设备反馈']
