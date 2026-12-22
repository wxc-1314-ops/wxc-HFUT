"""Disk-backed capture log. Excel writers stream rows in order from SQLite."""
from pathlib import Path
import sqlite3
import math
import json
import numpy as np
from features import NAMES
from report import workbook
import full_record

HEADER=['帧','视频时间 s']
REF_NAMES=['HR bpm','AVNN ms','SDNN ms','RMSSD ms','LF/HF']
TABLES={
    'frames':'n,t,ear,mar,pct,pitch,roll,hr,avnn,sdnn,rmssd,lf,flag,cut,q,span,status,'
             'face_ms,step_ms,infer_ms,segment,opened,base_pitch,base_roll',
    'pred':'n,t,p,label,reason,streak,infer_ms,counted,start_s,valid_rate,segment,source_s,'
           'decision,route,face_weight,pulse_weight,bins,head1,head2,head3,head4',
    'queries':'kind,t,p,steps,used,mass',
    'refs':'begin_s,t,short_s,long_s,'+','.join(f'v{i}' for i in range(15))
}


def finite(x):
    if isinstance(x,np.generic):x=x.item()
    if isinstance(x,float) and not math.isfinite(x):return None
    return x


class SessionLog:
    def __init__(self,folder):
        self.folder=Path(folder)
        self.path=self.folder/'pending.sqlite3'
        self.db=sqlite3.connect(self.path)
        self.db.execute('PRAGMA temp_store = FILE')
        self.db.execute('PRAGMA cache_size = -4096')
        self.db.execute('CREATE TABLE session (info TEXT NOT NULL)')
        self.queries={}
        for name,fields in TABLES.items():
            self.db.execute(f'CREATE TABLE {name} ({fields})')
            self.queries[name]=f'INSERT INTO {name} VALUES ('+','.join('?' for _ in fields.split(','))+')'

    def remember(self,info):
        """Persist setup immediately, then full metadata before the first Excel write."""
        payload=json.dumps(info,ensure_ascii=False,allow_nan=False)
        with self.db:
            self.db.execute('DELETE FROM session')
            self.db.execute('INSERT INTO session (info) VALUES (?)',(payload,))

    def add(self,name,values):
        self.db.execute(self.queries[name],tuple(finite(v) for v in values))
        if name=='frames' and not values[0]%500:self.db.commit()

    def rows(self,table,fields='*'):
        return self.db.execute(f'SELECT {fields} FROM {table} ORDER BY rowid')

    def percentile(self,field,q,only_model=False):
        where=' WHERE infer_ms IS NOT NULL' if only_model else ''
        count=self.db.execute('SELECT COUNT(*) FROM frames'+where).fetchone()[0]
        if not count:return None
        index=(count-1)*q
        i=int(index)
        points=self.db.execute(f'SELECT {field} FROM frames'+where+
                               f' ORDER BY {field} LIMIT 2 OFFSET ?', (i,)).fetchall()
        return float(points[0][0]+(points[-1][0]-points[0][0])*(index-i))

    def metrics(self):
        self.db.commit()
        n,good,peak=self.db.execute('SELECT COUNT(*),COUNT(ear),max(step_ms) FROM frames').fetchone()
        count,scores,first,last=self.db.execute(
            'SELECT COUNT(*),COUNT(p),MIN(CASE WHEN p IS NOT NULL THEN t END),'
            'MAX(CASE WHEN p IS NOT NULL THEN t END) FROM pred').fetchone()
        dual,face,positive=self.db.execute("SELECT SUM(route='双模参与'),SUM(route='仅行为可用'),SUM(decision) FROM pred").fetchone()
        return dict(dual_windows=dual or 0,behavior_windows=face or 0,above_threshold=positive or 0,
                    step_ms_p50=self.percentile('step_ms',.5),step_ms_p95=self.percentile('step_ms',.95),
                    step_ms_max=peak,with_model_ms_p95=self.percentile('step_ms',.95,True),
                    model_ms_p95=self.percentile('infer_ms',.95,True),predictions=scores,opportunities=count,
                    first_score_s=first,last_score_s=last,face_rate=good/n,
                    comparison_windows=self.db.execute('SELECT COUNT(*) FROM refs').fetchone()[0])

    def comparison(self,info=None):
        info=info or {}
        fields=['片段起点 s','信号截止 s','时域窗口 s','频域窗口 s']+[
            src+' '+name for src in ('摄像头','手环PPG','摄像头减手环') for name in REF_NAMES]
        summary=[]
        for i,name in enumerate(REF_NAMES):
            col=f'v{i+10}'
            n,total,avg,mae,mse=self.db.execute(
                f'SELECT COUNT({col}),COUNT(*),avg({col}),avg(abs({col})),avg({col}*{col}) FROM refs').fetchone()
            summary.append([name,n,total,avg,mae,math.sqrt(mse) if mse is not None else None])
        summary.append(['HR 取30秒。时间为电脑接收时刻估计。腕表为 PPG 对照，差值不代表真实误差。'])
        summary.append(['LF/HF 在摄像头长窗更新时才核对一次，最长 300 秒，不重复统计缓存。'])
        # Select the timestamps first, even if one/both instruments failed.
        # Subsequent unavailable comparisons remain in the denominator.
        last=None
        spaced=[]
        for row in self.rows('refs'):
            end=row[1];length=row[2]
            if length<29.8 or (last is not None and end-length<last-1e-6):continue
            last=end
            spaced.append([row[0],end,length,*row[4:8],*row[9:13],*row[14:18]])
        metrics=[]
        for i,name in enumerate(REF_NAMES[:4]):
            pairs=[float(row[11+i])for row in spaced if row[11+i] is not None]
            n=len(pairs)
            result=[sum(pairs)/n,sum(abs(v)for v in pairs)/n,math.sqrt(sum(v*v for v in pairs)/n)] if n else [None]*3
            metrics.append([name,n,len(spaced),n/len(spaced) if spaced else None,*result])
        metrics.append(['先按时间选不重叠的短窗，双方都有数值才计算差。各窗口仍来自同一人。'])
        metrics.append(['LF/HF 需要更长的信号，不在短窗汇总中计算。'])
        mapping={'batches':'有效接收批次','samples':'数值样本','malformed':'格式异常批次','resets':'启动或重置事件',
                 'clock_gaps':'接收时间跳变','rate_changes':'标称采样率变化','jumps':'样本计数不连续','skipped_samples':'样本序号前跳的缺口'}
        counters=[[label,info.get('wrist_'+key)]for key,label in mapping.items()]
        counters.extend([
            ['计数范围','相机会话内的接收程序事件，正常重连也可导致重置。不能据此推算无线丢包率。'],
            ['时间','按本机接收时间和采样率估计。未实测设备端时延或确认两路硬件时钟。'],
            ['参考频带','沿用腕表 0.75 至 3 Hz，摄像头 0.7 至 2.5 Hz。频带不完全相同。'],
            ['比值保护','腕表间期标准差不足 2 ms 时 LF/HF 留空。这是数值试验的保护条件。'],
            ['差值','摄像头减腕表。仅是两种估计之间的差值，不能当作真实心率误差。']])
        workbook(self.folder/'comparison.xlsx',[
            ('同窗对比',fields,self.rows('refs')),
            ('配对统计',['指标','配对窗口数','总窗口数','平均差','MAE','RMSE'],summary),
            ('不重叠短窗',[*fields[:3],*fields[4:8],*fields[9:13],*fields[14:18]],spaced),
            ('短窗统计',['指标','有效对数','候选窗数','可比较比例','平均差','MAE','RMSE'],metrics),
            ('腕表接收',['项目','记录或说明'],counters)])

    def export(self,s,reference):
        folder=self.folder
        columns=TABLES['frames'].split(',')
        eye_note={'raw':'原始 EAR。','window':'EAR 按已结束的过去 60 秒校准，原值见首表。'}.get(
            s.get('ear_input'),'未加载权重。')
        workbook(folder/'fusion.xlsx',[
            ('双模十维',HEADER+NAMES+['闭眼标记','EAR阈值','频谱集中度','长窗秒数','质量',
                                    '连续片段','睁眼基准','俯仰基准','滚转基准'],
             self.rows('frames',','.join(columns[:17]+columns[20:]))),
            ('说明',['字段','说明'],[
              ['行为','逐帧原始 EAR、MAR、PERCLOS 百分比、质控后的 Pitch 和 Roll。'],
              ['输入',eye_note+'两个姿态角减去各自基准。模型按训练人员的 Min-Max 缩放。'],
              ['生理','HR bpm，三个间期指标为 ms，LF/HF 无量纲。仅为视频脉搏间期估计。'],
              ['空值','积累中或无效。模型按通道屏蔽，缺心率时可保留行为，整步缺失才跳过。'],
              ['时间','每秒 15 点，每点只取当时及过去的帧。模型每 2 秒检查过去 60 秒。'],
              ['睁眼基准','闭眼标记是根据 EAR 估计的 80% 闭合代理值，采用最近 4 秒的有效帧。'],
              ['阈值',s['threshold']],['模型',s['note']],['预警','仅研究记录，未发送任何刺激指令。']])])
        workbook(folder/'behavior.xlsx',[('行为',HEADER+NAMES[:5]+['闭眼标记','EAR阈值'],
              self.rows('frames','n,t,ear,mar,pct,pitch,roll,flag,cut'))])
        workbook(folder/'physiology.xlsx',[('生理',HEADER+NAMES[5:]+['频谱集中度','长窗秒数','质量'],
              self.rows('frames','n,t,hr,avnn,sdnn,rmssd,lf,q,span,status'))])
        workbook(folder/'prediction.xlsx',[
            ('逐窗判别',['触发帧','窗口截止 s','模型输出','复核结果','质量','连续阳性','推理毫秒',
                        '本次计入复核','窗口起点 s','完整十维占比','连续片段','最后来源帧时间 s',
                        '达阈值 1/0','本窗输入','行为平均系数','生理平均系数','有效时间步',
                        '头1最高权重段末秒','头2最高权重段末秒','头3最高权重段末秒','头4最高权重段末秒'],self.rows('pred')),
            ('读表说明',['字段','说明'],[
                ['模型输出','每 2 秒刷新一次过去 60 秒的分数。相邻窗口大量重叠，不能当作独立样本。'],
                ['研究阈值',s.get('threshold')],['权重标识',s.get('model_tag')],
                ['达阈值','分数达到阈值为 1，低于为 0。未评分时为空，模型分数没有做概率校准。'],
                ['本窗输入','双模参与表示窗口内存在生理通道贡献。只有行为可靠时继续评分并单独标明。'],
                ['平均系数','每条分支进入网络前的平均缩放值，包含缺失和质量折减，不能用作重要性比例。'],
                ['时间步','每个完整窗口共有 '+str(s.get('step_count') or '—')+' 个时间步，跳过无效时刻。'],
                ['各头最高权重','按查询投票权重汇总注意力，列出每个头最关注的时间段末秒，不能据此推断因果。'],
                ['复核','研究版只记录分数和阈值。复核与刺激输出均禁用。']]),
            ('结束状态',['记录','时间 s','模型输出','状态','说明'],[
                ['末帧',s['seconds'],s['final_score'],s['final_label'],s['final_signal']],
                ['最近有效窗口',s['last_score_s'],s['last_score'],s['last_label'],'历史值，不能作为末帧判断'],
                ['规则',None,None,None,'固定刷新与片尾复核分列。全程请看全片概览、全部时间步和片尾复核。']]),
            *full_record.sheets(self,s)])
        workbook(folder/'bluetooth_log.xlsx',[('模拟状态',['触发帧','窗口截止 s','复核状态','连续阳性','传输模式',
                 '实际下发数','本次计入复核'],([n,t,label,streak,'只记录，未发送',0,cast] for n,t,label,streak,cast
                                    in self.rows('pred','n,t,label,streak,counted')))])
        workbook(folder/'performance.xlsx',[
            ('本次运行',['项目','说明'],list(s.items())),
            ('帧耗时',HEADER+['人脸耗时 ms','本次处理 ms','其中模型 ms'],self.rows('frames','n,t,face_ms,step_ms,infer_ms'))])
        if reference:self.comparison(s)

    def close(self,completed):
        try:self.db.commit()
        finally:self.db.close()
        if completed:self.path.unlink(missing_ok=True)
