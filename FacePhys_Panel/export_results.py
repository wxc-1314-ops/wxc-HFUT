from datetime import datetime
from pathlib import Path
from local_paths import output_root

import numpy as np
from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter
import matplotlib
matplotlib.use('Agg')
from matplotlib.figure import Figure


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
    names=['HR bpm','PRV AVNN ms','PRV SDNN ms','PRV RMSSD ms','PRV LF/HF']
    from bisect import bisect_right
    from hashlib import sha256
    label=session.model.label
    data=table(book,'输入帧',['帧','时间 s','片段','有效人脸',label+' BVP','指标截止 s',*names])
    log=table(book,'分块记录',['片段','截止 s','分析 Hz','短窗 SQI','长窗 SQI',*names,*['来源 '+x for x in names],*['低质诊断 '+x for x in names]])
    beat=table(book,'逐窗间期',['片段','窗口截止 s','窗内序号','PPI ms','HeartPy 采用'])
    errors=table(book,'计算日志',['片段','截止 s','窗长或帧间隔 s','类型','说明'])
    from heart_review import REVIEW_COLS
    decisions=table(book,'心率复核',['片段','截止 s',*[name for key,name in REVIEW_COLS]])
    for frame,t,dt,reason in session.faults:
        errors.append([None,t,dt,'隔离并重置',f'第 {frame} 帧 · {reason}'])
    for k,seg in enumerate(session.segments,1):
        if hasattr(seg,'review'):
            for row in seg.review.rows:
                decisions.append([k,seg.start+row['t'],*[row.get(key) for key,name in REVIEW_COLS]])
        seg.due=[b[0] for b in seg.blocks]
        seg.signal=dict(zip(seg.times,seg.raw))
        for b,(fs,q,lf,flags),diag in zip(seg.blocks,seg.details,seg.diagnostics):
            log.append([k,seg.start+b[0],fs,q,lf,*b[7:],*flags,*diag])
        for t,j,rr,ok in seg.intervals:beat.append([k,seg.start+t,j,rr,ok])
        for t,span,why,msg in seg.errors:errors.append([k,seg.start+t,span,why,msg])
    series=[]
    for i,(t,k,found) in enumerate(session.frames,1):
        raw=cut=None
        vals=[None]*5
        if k and found:
            seg=session.segments[k-1]
            raw=seg.signal.get(t-seg.start)
            ix=bisect_right(seg.due,t-seg.start)-1
            if ix>=0:
                b=seg.blocks[ix]
                cut=seg.start+b[0]
                vals=b[7:]
        data.append([i,t,k or None,found,raw,cut,*vals])
        series.append([t,raw,*vals])
    a=np.asarray(series,float)
    message=f'{label} · {len(a)} 帧 · BVP {np.isfinite(a[:,1]).sum()} 帧'
    for row in [('输入',session.source),('帧数',len(a)),('输入 FPS',session.fps),('旋转',session.rotation),
        ('模型',label),
        ('权重 SHA256',sha256(session.model.weights.read_bytes()).hexdigest()),
        ('推理','M_1 NumPy / 8×8 / 30 Hz / 15秒窗 7.5秒步长 / 尾窗回看 / 重叠区BVP会更新'),
        ('估计','Open-rPPG 函数适配。HR 15–30秒，PRV 30秒，LF/HF 90–120秒，逐窗重复间期不可拼接。'),
        ('口径','AVNN 对应 HeartPy ibi。仅用于研究。每段末行含尾窗，实时模型输入见 fatigue.xlsx。'),
        ('低质诊断','SQI≤0.4 仍显示诊断估计。低质 PRV 仅在分块末五列，不进入模型或手环差值。HR 保留频域估计，复核详情见心率复核表。'),
        ('提示',session.warning or '无')]:info.append(row)
    book.save(folder/'features.xlsx')
    from physiology_report import rebuild
    rebuild(folder,folder)
    return folder,message
