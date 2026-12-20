"""Export the frozen samples and the exact display updates separately."""
from pathlib import Path
from prv import quality
import csv
import numpy as np
import openpyxl
from openpyxl.styles import Font,PatternFill
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from d2 import FS,LAG
plt.rcParams['font.sans-serif']=['Microsoft YaHei','DejaVu Sans']
plt.rcParams['axes.unicode_minus']=False

def sheet(book,name,header):
    s=book.create_sheet(name)
    s.append(header)
    for cell in s[1]:
        cell.fill=PatternFill('solid',fgColor='14445F')
        cell.font=Font(color='FFFFFF',bold=True)
        s.column_dimensions[cell.column_letter].width=21
    s.freeze_panes='C2'
    return s

def export(stream,out):
    out=Path(out)
    out.mkdir(exist_ok=True)
    a=np.asarray(stream.pulse)
    b=np.asarray(stream.wide)
    assert stream.closed and np.isfinite([a,b]).all()
    t=np.arange(len(a))/FS
    book=openpyxl.Workbook()
    book.remove(book.active)
    metrics=['HR (bpm)','PRV AVNN (ms)','PRV SDNN (ms)','PRV RMSSD (ms)','PRV LF/HF']
    data=sheet(book,'逐帧',['帧号','帧时间 (s)','BVP · HR 分支','BVP · 间期分支',*metrics,'提交时刻 (s)','分块状态','HR 质量','PRV 时域质量','PRV 频域质量'])
    log=sheet(book,'界面更新',['视频进度 (s)','信号截止 (s)','滤波中心 (Hz)','候选得分','额头权重','左侧权重','右侧权重',*metrics,'分块状态','HR 质量','PRV 时域质量','PRV 频域质量'])
    notes=sheet(book,'说明',['项目','计算口径'])
    notes.column_dimensions['B'].width=108
    for row in [
        ['文件','UTA-RLDD / Fold4_part2 / 45 / 0.mp4，12.5 fps。帧时间从 0 开始，窗口截止为右开边界。'],
        ['时序','每 25 帧提交一次，常规截止比视频进度早 4 秒。首窗在 20 秒时提交前 16 秒。最后一个窗口补齐尾部。'],
        ['HR','末 30 秒自适应滤波信号的峰间期均值换算，无心率输出平滑。PRV 采用固定时刻的滤波峰并用宽带峰复核。'],
        ['间期','AVNN、SDNN、RMSSD 用末 30 秒，必要时尝试 60 秒并标注。LF/HF 用 90–120 秒 Lomb–Scargle 谱，频带 0.04–0.15 与 0.15–0.40 Hz。'],
        ['空白','未满窗口、有效峰不足或无法计算时留空。候选得分低于 0.30 时中心频率留空，该块退回宽带，保留估计供诊断。'],
        ['限制','分块状态描述提交该帧时的频率选择，不是整段 30 秒的准确率。首尾可能有边缘效应，未用同步设备验证。']]:
        notes.append(row)
    hrs=[]
    last=0
    for n,end,center,score,*other in stream.blocks:
        label='证据弱' if center is None else '已选频'
        if n==len(a):label+=' · 尾窗'

        for i in range(last+1,end+1):
            vals=stream.beats.metrics(a,b,i)
            hrs.append(vals[0])
            data.append([i,t[i-1],a[i-1],b[i-1],*vals,n/FS,label,*quality(vals)])
        np.testing.assert_allclose(np.array(vals,float),np.array(other[3:],float),equal_nan=True)
        log.append([n/FS,end/FS,center,score,*other,label,*quality(vals)])
        last=end
    for s in [data,log]:
        s.auto_filter.ref=s.dimensions
        for row in s.iter_rows(min_row=2,min_col=2,max_col=s.max_column-1):
            for c in row:c.number_format='0.0000'
    temp=out/'writing.xlsx'
    book.save(temp)
    temp.replace(out/'features.xlsx')
    np.savetxt(out/'updates.csv',np.array(stream.blocks,float),delimiter=',',header='video_frame,committed_frame,center_hz,score,forehead,left,right,hr,avnn,sdnn,rmssd,lf_hf',comments='')
    for key,values,label in [('HR',hrs,'估计心率 (bpm)'),('BVP',a,'脉搏波（相对幅值）')]:
        fig,ax=plt.subplots(figsize=(12,3.8),layout='constrained')
        ax.plot(t,values,color='#00786f',lw=1.3 if key=='HR' else .7)
        ax.set(xlim=(0,t[-1]),xlabel='视频时间（秒）',ylabel=label)
        ax.set_title('D2   /   45 · 0.mp4      '+('30 秒后向窗' if key=='HR' else '自适应滤波分支')+'    ·    未经同步验证',loc='left')
        ax.grid(alpha=.2)
        fig.savefig(out/(key+'.png'),dpi=150)
        plt.close(fig)
    print(len(a),'frames',out)
