import csv
import numpy as np
from report import workbook
from features import NAMES
def extras(log,s,o):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    folder=log.folder
    if not (folder/'comparison.xlsx').exists():log.comparison(s)
    o.samples.seek(0)
    def rows():
        for row in csv.reader(o.samples):
            a=[float(x) if x else None for x in row[:-1]]
            yield [a[0]-o.origin if a[0]!=None and hasattr(o,'origin') else None,*a,row[-1]]
    workbook(folder/'wrist.xlsx',[('接收',['会话 s','采样估计 QPC s','包接收 QPC s','Hz','PPG','ECG','格式'],rows()),
        ('来源',['说明'],[['PulseStudio 接收时钟，空表表示无数据' if o.live else '离线视频不配对腕表']])])
    workbook(folder/'alert_log.xlsx',[('阳性窗口',['秒','连续次数','电脑状态','联动','设备指令','反馈'],o.data['events'])])
    a=o.alert
    counts=log.db.execute('select count(decision),sum(decision),count(*) from pred').fetchone()
    rates=log.db.execute('select '+','.join('count('+x+')*1.0/count(*)' for x in 'ear mar pct pitch roll hr avnn sdnn rmssd lf'.split())+' from frames').fetchone()
    s.update(confirm=a.confirm,cooldown_s=a.cooldown,alerts=a.count,episodes=a.episodes,nonfatigue_s=a.durations[0],fatigue_s=a.durations[1],
        valid_windows=counts[0],invalid_windows=counts[2]-counts[0],fatigue_ratio=counts[1]/counts[0] if counts[0] else None,
        valid_state_s=sum(a.durations),**dict(zip([n+'_coverage' for n in NAMES],rates)))
    workbook(folder/'summary.xlsx',[('会话',['字段','值'],[(k,str(v) if isinstance(v,(list,dict)) else v) for k,v in s.items()]),
        ('生理质量',['状态','帧数'],log.db.execute('select status,count(*) from frames group by status'))])
    dest=folder/'charts';dest.mkdir(exist_ok=True)
    def chart(name,rows,names,threshold=None):
        fig=Figure(figsize=(10,2*len(names)+.6),layout='constrained')
        FigureCanvasAgg(fig)
        ar=np.array(list(rows),float)
        for i,title in enumerate(names):
            ax=fig.add_subplot(len(names),1,i+1)
            ax.set_ylabel(title);ax.grid(alpha=.18)
            if ar.size:
                ax.plot(ar[:,0],ar[:,i+1],color='#078478',drawstyle='steps-post' if name=='state' else 'default')
                if name=='comparison':ax.plot(ar[:,0],ar[:,2],color='orange')
            if threshold!=None:ax.axhline(threshold,color='tomato',ls='--')
            if not ar.size or not np.isfinite(ar[:,i+1]).any():ax.text(.5,.5,'No valid samples',ha='center',transform=ax.transAxes)
        ax.set_xlabel('Time (s)')
        fig.savefig(dest/(name+'.png'));fig.clear()
    chart('behavior',log.rows('frames','t,ear,mar,pct,pitch,roll'),NAMES[:5])
    chart('physiology',log.rows('frames','t,hr,avnn,sdnn,rmssd,lf'),NAMES[5:])
    chart('bvp',log.db.execute('select * from wave'),['BVP'])
    chart('score',log.rows('pred','t,p'),['Score'],s['threshold'])
    chart('state',log.rows('pred','t,decision'),['Fatigue (1)'])
    chart('comparison',((x[1],x[4],x[9]) for x in log.rows('refs') if x[14]!=None),['HR bpm'])
def install(o):
    import session_log as sl,pipeline as p
    base=p.Windows
    class Ticks(base):
        def append(self,tick):
            k,v,segment,used,q=tick
            o.log.db.execute('insert into ticks values ('+','.join(['?']*23)+')',tuple(map(sl.finite,[k,segment,used,*v,*q])))
            return super().append(tick)
    def write(path,groups,*args,**kw):
        if path.name=='fusion.xlsx':
            groups.append(('15Hz',['k','段','来源 s',*NAMES,*['Q '+x for x in NAMES]],o.log.db.execute('select * from ticks')))
        if path.name=='physiology.xlsx':groups.append(('POS',['截止网格 s','BVP 相对值'],o.log.db.execute('select * from wave')))
        if path.name=='behavior.xlsx':groups.append(('质量',['帧','时间','五项齐全'],o.log.rows('frames','n,t,(ear is not null and mar is not null and pct is not null and pitch is not null and roll is not null)')))
        if path.name=='prediction.xlsx':
            net=p.load_model(o.model)[0]
            groups.append(('模型判定',['起点','截止','分数','类别 1疲劳','模型','阈值'],([r[8],r[1],r[2],r[12],net.tag,net.threshold] for r in o.log.rows('pred'))))
        workbook(path,groups,*args,**kw)
    sl.workbook=write;p.Windows=Ticks
    def restore():sl.workbook=workbook;p.Windows=base
    return restore

