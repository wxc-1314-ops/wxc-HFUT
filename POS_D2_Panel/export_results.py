from datetime import datetime
from pathlib import Path
from local_paths import output_root
from prv import quality
import numpy as np
from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter
import matplotlib
matplotlib.use('Agg')
from matplotlib.figure import Figure
from d2 import FS

def table(book,title,labels):
    sheet=book.create_sheet(title)
    sheet.freeze_panes='C2'
    cells=[]
    for i,text in enumerate(labels,1):
        sheet.column_dimensions[get_column_letter(i)].width=80 if text=='说明与数值' else 19
        c=WriteOnlyCell(sheet,value=text)
        c.fill=PatternFill('solid',fgColor='11455B')
        c.font=Font(color='FFFFFF',bold=True)
        cells.append(c)
    sheet.append(cells)
    return sheet

def save(session,root=None):
    if root is None:
        root=output_root()
    folder=Path(root)/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True)
    book=Workbook(write_only=True)
    info=table(book,'检测概要',['项目','说明与数值'])
    names=['HR (bpm)','PRV AVNN (ms)','PRV SDNN (ms)','PRV RMSSD (ms)','PRV LF/HF']
    data=table(book,'输入帧',['输入帧','时间 (s)','连续片段','检测状态','分析时间 (s)','BVP','宽带 BVP',*names,'滤波中心 (Hz)','候选得分','额头权重','左侧权重','右侧权重','选频状态','HR 质量','PRV 时域质量','PRV 频域质量'])
    log=table(book,'分块记录',['连续片段','处理截止 (s)','信号截止 (s)','中心 (Hz)','候选得分','额头权重','左侧权重','右侧权重',*names,'HR 质量','PRV 时域质量','PRV 频域质量'])
    ibi=table(book,'逐搏间期',['连续片段','搏序号','视频时间 (s)','距前搏 PPI (ms)','间期判定','峰差 (ms)','参考峰支持','上升沿 (s)','峰顶 (s)','下降沿 (s)','间期定位分歧 (ms)'])
    series=[]
    flags=[]
    for k,seg in enumerate(session.segments,1):
        s=seg.stream
        p,w=np.array(s.pulse),np.array(s.wide)
        for i,t in enumerate(s.beats.times):
            interval=(t-s.beats.times[i-1])*1000 if i else None
            status=(s.beats.reasons[i-1] or '采用') if i else '片段首峰'
            ibi.append([k,i+1,seg.start+t,interval,status,s.beats.offsets[i],'待核对' if s.beats.offsets[i] is None else '有',*(seg.start+s.beats.landmarks[i]),s.beats.spreads[i]])
        rows=[]
        flags.append([])
        start=0
        for n,end,center,score,*rest in s.blocks:

            for j in range(start+1,end+1):
                vals=s.beats.metrics(p,w,j)
                flags[-1].append(quality(vals))
                rows.append([seg.start+(j-1)/FS,p[j-1],w[j-1],*vals,center,score,*rest[:3]])
            np.testing.assert_allclose(np.asarray(vals,float),np.asarray(rest[3:],float),equal_nan=True)
            log.append([k,seg.start+n/FS,seg.start+end/FS,center,score,*rest,*quality(vals)])
            start=end
        series.append(np.asarray(rows,dtype=float).reshape(-1,13))
    for i,(t,k,found) in enumerate(session.frames,1):
        state='未检测' if not k else ('定位' if found else '短时沿用')
        row=[i,t,k or None,state]
        if k and len(series[k-1]):
            idx=min(int((t-session.segments[k-1].start)*FS+1e-6),len(series[k-1])-1)
            vals=series[k-1][idx]
            row.extend(float(v) if np.isfinite(v) else None for v in vals)
            row.append('已选频' if np.isfinite(vals[8]) else '证据弱')
            row.extend(flags[k-1][idx])
        else:
            row.extend([None]*14+['未满窗口' if k else '无人脸']*3)
        data.append(row)
    valid=[s for s in series if len(s)]
    allrows=np.concatenate(valid) if valid else np.empty((0,13))
    hr=allrows[:,3]
    hr=hr[np.isfinite(hr)]
    message=('平均估计心率 %.1f bpm'%hr.mean() if len(hr) else '有效间期不足，未生成心率' if valid else '无连续 20 秒人脸信号，未生成融合 BVP')
    for key,value in [
        ('输入','来源 · '+session.source),('输入帧数',len(session.frames)),('最后帧时间 (s)',session.frames[-1][0]),('输入 FPS',session.fps),('旋转角度',session.rotation),
        ('有效 BVP 样本数',len(allrows)),('有效 HR 样本数',len(hr)),('结果',message),('输入提示',session.warning or '无'),
        ('时间映射','D2 按 12.5 Hz 分析。输入帧取同片段中不晚于本帧的最近分析样本，可能重复。'),
        ('窗口','连续 20 秒才融合。HR 取 30 秒，PRV 时域用 30 秒，质量不足时尝试 60 秒并标注。LF/HF 取 90–120 秒。缺失留空。'),
        ('延迟','实时每 2 秒更新，保留 4 秒拼接，片段结束补齐尾窗。分块记录采用右开截止时间。'),
        ('间期定位','同一搏的上升半高点、峰顶、下降半高点取均值。三种间期的极差为定位分歧，窗口中位数超过一帧时提示定位波动。'),
        ('逐搏','宽带峰与自适应分支峰相距 120 ms 以内记录峰差，超出标为待核对。两个分支共用输入，仅用于排查。'),
        ('分支','HR 沿用滤波分支。PRV 采用固定的滤波分支峰，宽带峰复核。LF/HF 用 Lomb–Scargle 谱。'),
        ('质量','得分低于 0.30 时退回宽带，保留估计仅供排查。低帧率、运动、肤色区域偏移会影响估计。'),
        ('用途','无同步参考设备验证。仅用于算法实验，非医疗测量。')]:info.append([key,value])
    book.save(folder/'features.xlsx')
    for name,col,unit in [('BVP',1,'a.u.'),('HR',3,'bpm'),('AVNN',4,'ms'),('SDNN',5,'ms'),('RMSSD',6,'ms'),('LF_HF',7,'ratio')]:
        if not np.isfinite(allrows[:,col]).any():continue
        fig=Figure(figsize=(11,3.4),layout='constrained')
        ax=fig.subplots()
        for s in valid:ax.plot(s[:,0],s[:,col],color='#007d77',lw=.8 if col==1 else 1.5,marker='.' if np.isfinite(s[:,col]).sum()==1 else None)
        ax.set(xlabel='Time (s)',ylabel=unit,xlim=(0,max(1,session.frames[-1][0])))
        ax.set_title('D2   /   '+name.replace('_','/')+'     •     Research estimates',loc='left')
        ax.grid(alpha=.17)
        fig.savefig(folder/(name+'.png'),dpi=145)
    return folder,message
