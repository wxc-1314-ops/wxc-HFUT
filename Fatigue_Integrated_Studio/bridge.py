from runtime import *
import threading,time,functools
from collections import deque
from events import Alerts
os.environ['HFUT_B_RUN_DIR']=str(HOME)
sys.path[:0]=[str(HOME/'wxc-HFUT-B/challenge'),str(HOME/'wxc-HFUT-B/POS_D2_Panel'),str(HOME/'POS_D2_Panel')]
import local_paths,camera_select,wrist
import pipeline as p,features as f,cv2,numpy as np
sys.path.insert(0,str(HOME))
from session_log import finite
settings=HOME/'local_settings.json'
cfg=json.loads(settings.read_text(encoding='utf-8-sig')) if settings.exists() else {}
def path(key,default):return (HOME/cfg.get(key,default)).resolve()
os.environ.setdefault('POS_D2_PULSE_STUDIO',str(path('pulse_studio','../PulseStudio-v5.exe')))
def demo(name='0'):
    if name=='0' and cfg.get('video'):return path('video','')
    base=path('dataset_root','../数据集')
    return next(base.rglob('Fold4_part2/45/'+name+'.mp4'),base/'UTA-RLDD/Fold4_part2/45'/(name+'.mp4'))
resources()
base_load=p.load_model
@functools.lru_cache(1)
def cached(model,digest,record):return base_load(model)
def load(model):
    if model not in p.CHOICES.values():raise ValueError('非 B 版发布权重')
    return cached(model,p.raw_id(model),model.with_name('selected.json').read_bytes())
p.load_model=load

class Band(wrist.Wrist):
    def __init__(self):
        super().__init__()
        self.wave=deque(maxlen=50000)
        self.guard=threading.Lock()
        self.sink=None
    def reset(self):
        super().reset()
        with self.guard:self.wave.clear()
    def feed(self,line):
        ok=super().feed(line)
        with self.guard:
            if ok:
                t,hz,total,n,*pairs=map(float,line.split())
                for i,(a,b) in enumerate(zip(pairs[::2],pairs[1::2])):
                    row=(t-(n-i-1)/hz,t,hz,a,b,'格式有效')
                    self.wave.append(row)
                    if self.sink:self.sink(row)
            else:
                self.wave.clear()
                if self.sink:self.sink((None,time.perf_counter(),None,None,None,'格式异常'))
        return ok
    def fresh(self):
        with self.lock:return bool(self.batches and time.perf_counter()-self.batches[-1][0]<1 and not self.closing)

class Session:
    def __init__(self,source,model=p.DEFAULT,band=None):
        self.source,self.model=source,model
        self.live=source==0
        self.band=band if self.live else None
        self.alert=Alerts(self.live,max(1,int(cfg.get('confirm',3))),max(0,float(cfg.get('cooldown',60))))
        self.stop=threading.Event()
        self.pause=threading.Event()
        self.snap={}
        self.data={k:deque(maxlen=50000) for k in ['frames','pred','refs','events','bvp']}
        self.speed=0
        self.overlay=True
        self.fps=0;self.total=0
        self.lock=threading.Lock()
        self.latest=None
        self.folder=None
        self.start=0
    def notify(self,x):
        self.snap={**self.snap,**x} if x.get('saving') else x
    def record(self,name,values):
        if name not in self.data:return
        v=list(map(finite,values))
        with self.lock:
            if name=='frames':
                if self.latest and self.latest[20]!=v[20]:self.start=v[1];self.alert.prev=None
                self.latest=v
                if self.data[name] and v[1]-self.data[name][-1][1]<.099:return
            self.data[name].append(v)
            if name=='pred':
                event=self.alert.step(v[1],v[12],self.band and self.band.fresh())
                if event:self.data['events'].append(event)
    def run(self,rotation='auto',limit=0,output=HOME/'results'):
        from outputs import extras,install
        import overlay
        reset=overlay.install(p,self)
        restore=install(self)
        owner=self
        original,source_items,pos,cv=p.SessionLog,p.source_items,f.pos,p.cv2
        class Log(original):
            def __init__(self,folder):
                super().__init__(folder)
                self.db.execute('CREATE TABLE wave(t,y)')
                self.db.execute("CREATE TABLE ticks("+",".join("v"+str(i) for i in range(23))+")")
                owner.log=self
            def add(self,name,values):
                super().add(name,values)
                owner.record(name,values)
            def export(self,s,reference):
                detach()
                super().export(s,reference)
                extras(self,s,owner)
        class Capture:
            def __getattr__(self,key):return getattr(cv,key)
            def VideoCapture(self,arg):
                cap=cv.VideoCapture(camera_select.select_camera()[0],cv.CAP_DSHOW) if owner.live else cv.VideoCapture(arg)
                owner.fps=finite(cap.get(5)) or 0
                owner.total=finite(cap.get(7)) or 0
                return cap
        def stream(*args,**kw):
            gen=source_items(*args,**kw)
            last=0
            try:
                while not self.stop.is_set():
                    if self.pause.is_set():time.sleep(.04);continue
                    item=next(gen,None)
                    if item is None:break
                    self.t=float(item[0][0])
                    if self.live and not last:self.origin=item[-1]-self.t
                    if not self.live and self.speed:
                        wait=(self.t-last)/self.speed-(time.perf_counter()-item[2])
                        if wait>0 and self.stop.wait(wait):break
                    last=self.t
                    yield item
            finally:gen.close()
        def wave(rgb):
            y=pos(rgb)
            if y is not None:
                rows=[(self.t-i/f.FS,finite(v)) for i,v in enumerate(y[::-1][:int(f.FS)])][::-1]
                self.log.db.executemany('INSERT INTO wave VALUES (?,?)',rows)
                with self.lock:self.data['bvp'].extend(rows)
            return y
        import csv
        samples=tempfile.TemporaryFile(mode='w+',encoding='utf8',newline='')
        self.samples=samples
        def detach():
            if self.band:
                with self.band.guard:self.band.sink=None
        if self.band:
            with self.band.guard:self.band.sink=csv.writer(samples).writerow
        p.SessionLog,p.source_items,f.pos,p.cv2=Log,stream,wave,Capture()
        try:
            self.folder,self.summary=p.run(self.source,self.stop,self.notify,self.band,self.model,limit,rotation,output)
            return self.folder
        finally:
            detach()
            samples.close()
            restore();reset()
            p.SessionLog,p.source_items,f.pos,p.cv2=original,source_items,pos,cv


