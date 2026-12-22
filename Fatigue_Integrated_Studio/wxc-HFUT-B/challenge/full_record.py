"""Complete-session statistics and independent end-aligned replay.

No additional label, change in model input to scheduled predictions, or device
command. Keep the exact endpoint separate from all regular predictions.
"""
from collections import deque
import json
import math
import numpy as np
from features import FS, WINDOW, SECONDS, MAX_AGE, MAX_GAP, quality

EPS=1.e-8


def normalized(diagnostic,steps):
    """Every available query must have positive mass. A last-only head cannot pass."""
    q=np.asarray(diagnostic['query'],dtype=np.float64)
    if (q.shape!=(steps,) or not np.isfinite(q).all() or np.any(q<0)
            or int(np.count_nonzero(q))!=int(diagnostic['bins'])
            or abs(q.sum()-1.)>2.e-6):
        raise ValueError('时间步参与检查未通过。请核对全窗模型、输入掩码及分类读出。')
    return q.tolist()


def remember(log,net,at,detail,kind='regular'):
    if detail is None:return
    weights=normalized(detail,WINDOW//net.cfg.block)
    log.add('queries',[kind,at,float(detail['p']),len(weights),int(detail['bins']),
                       json.dumps(weights,allow_nan=False,separators=(',',':'))])


class EndBuffer:
    """Previous calibrated observations from this continuous segment, at original times.

    Keep the row immediately before the left boundary. Never interpolate from a
    later frame or bridge a face/clock discontinuity. The fixed-FS grid is
    aligned to the last real timestamp only for an offline endpoint check.
    """
    def __init__(self):
        self.items=deque()

    def push(self,sample):
        t,_,seg,_=sample
        if self.items:
            prev=self.items[-1]
            if t<=prev[0]:raise ValueError('片尾帧时间倒序')
            if seg!=prev[2] or t-prev[0]>MAX_GAP:self.items.clear()
        self.items.append(sample)
        while len(self.items)>1 and self.items[1][0]<=t-SECONDS:
            self.items.popleft()

    def window(self,at):
        if (not self.items or abs(at-self.items[-1][0])>EPS or at+EPS<SECONDS
                or self.items[0][0]>at-SECONDS+1./FS+EPS):
            return None
        source=np.asarray([s[0]for s in self.items],dtype=np.float64)
        grid=at-np.arange(WINDOW-1,-1,-1,dtype=np.float64)/FS
        pos=source.searchsorted(grid+1.e-9,side='right')-1
        if pos.min()<0 or pos[-1]!=len(source)-1:return None
        age=grid-source[pos]
        if age.min()<-2.e-9:raise ValueError('片尾重采样取到了未来值')
        x=np.asarray([s[1]for s in self.items],dtype=np.float32)[pos]
        w=np.asarray([s[3]for s in self.items],dtype=np.float32)[pos]
        x[age>MAX_AGE]=np.nan
        w[age>MAX_AGE]=0.
        return x,w

    def endpoint(self,log,s,net):
        """A real end can be between grid updates. Its check is not another vote."""
        t=float(s['seconds'])
        def result(msg,score=None,bins=None,kind='unavailable'):
            return dict(end_check=kind,end_reason=msg,end_p=score,end_bins=bins,
                        end_from_s=t-SECONDS if t>=SECONDS else None,end_at_s=t)
        if s['stopped']or s['limited']or s['truncated']or s['mode']=='相机':
            return result('仅处理已收到的片段，未确认文件终点')
        if net is None:return result('未加载模型')
        if t+EPS<SECONDS:return result('不足 60 秒，保留逐帧特征，不补帧')
        last=log.db.execute('SELECT t,p,reason,bins FROM pred ORDER BY rowid DESC LIMIT 1').fetchone()
        if last and abs(last[0]-t)<=EPS:
            return result('与固定刷新重合，复用同窗' if last[1]is not None else last[2],last[1],last[3],'regular')
        block=self.window(t)
        if block is None:return result('近期片段不连续或尚未积累完整窗口')
        x,q=block
        reason=quality(x)
        if reason!='有效':return result(reason)
        out=net.inspect(x,q,explain=True)
        if out is None:return result('模型未输出有效值')
        remember(log,net,t,out,'end')
        return result('按片尾对齐的完整 60 秒，不计入固定刷新',float(out['p']),int(out['bins']),'extra')


def cover(intervals):
    """Length of the union of equal-length valid windows, never the sum of lengths."""
    right=length=0.
    for end in intervals:
        if end+EPS<right:raise ValueError('窗口顺序错误')
        length+=max(0.,end-max(right,end-SECONDS))
        right=max(right,end)
    return length


def summarize(log,s):
    complete=not(s.get('stopped')or s.get('limited')or s.get('truncated')or s.get('mode')=='相机')
    length=float(s['seconds'])
    rec=log.db.execute('SELECT COUNT(*),AVG(p),MIN(p),MAX(p),SUM(bins),MIN(bins),MAX(bins) FROM pred WHERE p IS NOT NULL').fetchone()
    n,avg,low,high,total,mn,mx=rec
    if n!=s['predictions']:raise ValueError('有效记录条数不一致')
    top=log.db.execute('SELECT t FROM pred WHERE p IS NOT NULL ORDER BY p DESC,t ASC LIMIT 1').fetchone()
    last=log.db.execute('SELECT MAX(t) FROM pred').fetchone()[0]
    share=s['above_threshold']/n if n else None
    verified=log.db.execute("SELECT COUNT(*) FROM queries WHERE kind='regular'").fetchone()[0]
    if s.get('query_schema')==1 and n!=verified:raise ValueError('窗口与时间步明细不一致')
    def valid():
        for t, in log.rows('pred','CASE WHEN p IS NOT NULL THEN t END'):
            if t is not None:yield t
    def extended():
        yield from valid()
        if s.get('end_check')=='extra' and s.get('end_p')is not None:yield length
    covered=cover(valid())
    inc_tail=cover(extended())
    if covered>length+EPS or inc_tail>length+EPS:raise ValueError('时间覆盖超过实际长度')
    nsteps=int(s.get('step_count')or 0)
    return dict(whole_version=1,record_scope='全片'if complete else '已处理段',regular_mean=avg,
             regular_min=low,regular_max=high,regular_peak_s=top[0] if top else None,
             regular_positive_rate=share,regular_last_t=last,regular_covered_s=covered,
             inclusive_covered_s=inc_tail,uncovered_s=max(0.,length-inc_tail),
             query_logged=verified,query_count=int(total or 0),query_min=mn,query_max=mx,
             query_capacity=nsteps*n if nsteps else None)


def trace(log,s):
    """Save regular update points in source time. No participant images or file paths."""
    target=log.folder/'score_trace.json'
    tmp=target.with_suffix('.tmp')
    with tmp.open('w',encoding='utf8')as stream:
        stream.write('[')
        for i,row in enumerate(log.rows('pred','t,p,reason,bins,segment')):
            if i:stream.write(',\n')
            stream.write(json.dumps(row,allow_nan=False,ensure_ascii=False,separators=(',',':')))
        stream.write(']')
    tmp.replace(target)


def contribution(log,s):
    n=int(s.get('step_count')or 0)
    for tag,t,p,total,count,packed in log.rows('queries'):
        w=json.loads(packed)
        if len(w)!=n or total!=n or tag not in ('regular','end'):raise ValueError('时间步列数或类型错误')
        normalized(dict(query=w,bins=count),n)
        # Per-query weights, distinct from the attention distribution over keys.
        yield ['定时' if tag=='regular'else '片尾附加',t-SECONDS,t,p,count,n,
               sum(w[:n//3]),sum(w[n//3:2*n//3]),sum(w[2*n//3:]),*w]



def sheets(log,s):
    if not s.get('whole_version'):return []
    trace(log,s)
    valid=s['predictions']
    n=int(s.get('step_count')or 0)
    return [
        ('全片概览',['项目','数值','说明'],[
            ['统计范围',s['record_scope'],'中断、截取、实时相机均只描述已处理段。'],
            ['处理帧数',s['frames'],'包括无脸和信号不足帧。帧处理后按时间采样，并非逐帧独立分类。'],
            ['输入声明帧数',s.get('total')or None,'缓存长度或视频声明，未知时留空。'],
            ['已处理至秒',s['seconds'],'视频首帧按 0 秒计。'],
            ['计划刷新',s['opportunities'],'固定时间轴上的刷新次数。每 2 秒核查过去 60 秒。'],
            ['有效刷新',valid,'有分数的固定刷新次数。相邻窗口有重叠。'],
            ['未评分',s['opportunities']-valid,'无效、积累中或缺模型，均不作为低分。'],
            ['达阈值',s['above_threshold'],'达到研究阈值的有效刷新次数。'],
            ['达阈值占比',s['regular_positive_rate'],'分母为有效刷新次数，不表示疲劳时长比例。'],
            ['全程均分',s['regular_mean'],'所有有效固定刷新等权平均，仅描述模型输出，不作全片分类。'],
            ['最低分',s['regular_min'],'固定刷新。'],
            ['最高分',s['regular_max'],'固定刷新。'],
            ['最高分截止秒',s['regular_peak_s'],'并列取首次。'],
            ['固定窗覆盖秒',s['regular_covered_s'],'有效窗口对应区间的并集长度，包括首窗的积累时间。'],
            ['含片尾覆盖秒',s['inclusive_covered_s'],'含额外片尾完整窗口，重叠时段只计算一次。'],
            ['未覆盖秒',s['uncovered_s'],'无有效窗口覆盖的时间，未自动补齐。'],
            ['参与时间步数',s['query_count'],'对固定刷新，累计所有实际参与分类汇总的时间步。'],
            ['可用步数上限',s['query_capacity'],'有效固定刷新数 × 每窗时间步数。'],
            ['最少参与步数',s['query_min'],'任何一个有分数的固定窗口中，实际参与汇总的最少步数。'],
            ['有权重明细的窗',s['query_logged'],'旧记录可能未保存时间步权重，不能补造。'],
            ['读出规则',s.get('readout'),'step 表示先逐步分类，再加权汇总，最后一次 sigmoid。'],
            ['使用说明',None,'时间步权重描述汇总方式，不能代替特征对总分的实际影响。'],
            ['安全边界',None,'分数未校准。仅供研究。没有设备干预。']]),
        ('片尾复核',['项目','数值','说明'],[
            ['检查结果',s.get('end_reason','旧记录未保存此项'),'与固定时间轴的输出分开核查。'],
            ['起点秒',s.get('end_from_s'),'读取实际片尾之前的完整 60 秒。'],
            ['终点秒',s.get('end_at_s'),'来自真实片尾帧，不向后补帧。'],
            ['复核分数',s.get('end_p'),'仅供核查。另对齐片尾的窗口不计入固定统计。'],
            ['参与时间步',s.get('end_bins'),'缺失、短片或提前截止时可能为空。'],
            ['固定刷新末秒',s['regular_last_t'],'最后一次固定刷新，可能因信号不合格而没有分数。'],
            ['固定刷新后余秒',None if s['regular_last_t']is None else max(0.,s['seconds']-s['regular_last_t']),'余段不足 2 秒也会保留逐帧记录。']]),
        ('全部时间步',['类型','窗口起点 s','窗口截止 s','模型分数','有效步数','总步数',
                    '前段权重','中段权重','后段权重']+
                    [f'步{i+1:02d} · 至{(i+1)*SECONDS/n:g}秒'for i in range(n)],contribution(log,s))
    ]
