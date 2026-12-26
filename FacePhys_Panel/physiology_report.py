"""Rebuild visible FacePhys measurements from an existing raw workbook."""
from pathlib import Path
from openpyxl import load_workbook, Workbook
from openpyxl.drawing.image import Image
from openpyxl.styles import Font
from matplotlib.figure import Figure
from matplotlib.image import imread
from matplotlib.font_manager import FontProperties
import numpy as np
from export_results import table

NAMES=['HR bpm','AVNN ms','SDNN ms','RMSSD ms','LF/HF 比值']
def rebuild(source, dest):
    source,dest=Path(source),Path(dest)
    dest.mkdir(exist_ok=True,parents=True)
    logo=source/'FacePhys.png'
    raw=load_workbook(source/'features.xlsx',read_only=True)
    try:
        blocks=list(raw['分块记录'].values)
        assert len(blocks[0])==20 and '低质诊断' in blocks[0][-1]
        frames=list(raw['输入帧'].values)[1:]
        meta=list(raw['检测概要'].values)
    finally:
        raw.close()
    wb=Workbook(write_only=True)
    summary=table(wb,'说明',['项目','说明与数值'])
    label=next((n for n in ('rppg','Seq-rPPG','Seq-Track','Seq-BG','Seq-Multi','Seq-Fusion') if ('模型',n) in meta),'FacePhys')
    if label=='FacePhys':
        img=Image(str(logo))
        img.width,img.height=196,50
        summary.add_image(img,'D2')
    for row in [('读表','界面值含低质诊断。看各列状态区分，原始分块保留正式输出和诊断值。'),
                ('逐帧','指标沿用同片段最近一次窗口结果，截止时间相同表示同一次估计。'),
                ('曲线','绿色为通过项，橙色为低质诊断，预热或无结果处不补值。'),*meta]:
        summary.append(row)
    columns=NAMES+['状态 '+n.split()[0] for n in NAMES]+['短窗 SQI','长窗 SQI']
    windows=table(wb,'生理特征',['窗口截止 s','片段',*columns])
    perframe=table(wb,'逐帧生理特征',['帧','时间 s','片段',label+' BVP','指标截止 s',*columns])
    original=table(wb,'原始分块',blocks[0])
    lookup={}
    series=[]
    for row in blocks[1:]:
        original.append(row)
        r=row+(None,)*20
        weak=[v is not None for v in r[15:20]]
        vals=[r[15+j] if weak[j] else r[5+j] for j in range(5)]
        flags=['低质诊断' if weak[j] else r[10+j] for j in range(5)]
        fields=[*vals,*flags,r[3],r[4]]
        windows.append([r[1],r[0],*fields])
        lookup[r[0],r[1]]=fields
        series.append([r[0],r[1],*vals,*weak])
    for row in frames:
        i,t,k,face,bvp,cut=(row+(None,)*6)[:6]
        fields=lookup.get((k,cut))
        if fields is None:
            if cut is not None:raise ValueError(f'Unmatched cutoff at frame {i}')
            fields=[None]*5+['预热' if face else '无人脸']*5+[None,None]
        perframe.append([i,t,k,bvp,cut,*fields])
    a=np.asarray(series,float).reshape(-1,12)
    tf=np.array([[r[1],r[2] or 0,r[4] if len(r)>4 else None] for r in frames],float)
    font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
    brand=imread(logo) if label=='FacePhys' else None
    def draw(ax,j):
        if j<0:
            x,k,y=tf.T
            weak=np.zeros(len(x),bool)
        else:
            k,x,y=a[:,0],a[:,1],a[:,2+j]
            weak=a[:,7+j].astype(bool)
        good=np.isfinite(y)
        for seg in np.unique(k):
            sel=k==seg
            ax.plot(x[sel],y[sel],lw=.85,color='#087e78' if j<0 else '#9faeb8')
        if j>=0:
            for mask,color,title in [(good&weak,'#dc812a','低质诊断'),(good&~weak,'#007b70','通过筛选')]:
                ax.scatter(x[mask],y[mask],s=13 if color=='#dc812a' else 30,color=color,
                           label=f'{title}  {mask.sum()}',zorder=3)
            ax.legend(prop=font,ncol=2,loc='lower left',bbox_to_anchor=(0,1),frameon=False)
        if not good.any():
            ax.text(.5,.5,'没有可绘制的测量值',transform=ax.transAxes,ha='center',fontproperties=font)
        ax.set_xlim(0,max(1,tf[-1,0]))
        ax.set_ylabel('BVP' if j<0 else NAMES[j].replace(' 比值',''),fontweight='bold')
        ax.grid(alpha=.18)
        ax.set_axisbelow(True)
    def figure(height):
        fig=Figure(figsize=(12,height))
        b=fig.add_axes([.76,1-.68/height,.19,.52/height])
        if brand is not None:b.imshow(brand)
        b.axis('off')
        return fig
    overview=figure(14)
    axes=overview.subplots(5,sharex=True)
    overview.subplots_adjust(top=.915,bottom=.05,left=.11,right=.97,hspace=.48)
    overview.text(.055,.964,label+'   /   生理特征趋势',fontproperties=font,fontsize=17)
    for j,name in enumerate(['HR','AVNN','SDNN','RMSSD','LF_HF','BVP']):
        idx=j if j<5 else -1
        fig=figure(4.2)
        ax=fig.subplots()
        fig.subplots_adjust(top=.76,left=.11,right=.97,bottom=.15)
        draw(ax,idx)
        ax.set_xlabel('Time (s)')
        fig.text(.06,.87,label+'   /   '+name.replace('_','/'),fontsize=16)
        fig.savefig(dest/(name+'.png'),dpi=140)
        if j<5:draw(axes[j],idx)
    axes[-1].set_xlabel('Time (s)')
    overview.savefig(dest/'生理特征总览.png',dpi=130)
    wb.save(dest/'生理特征.xlsx')

if __name__=='__main__':
    import sys
    folder=Path(sys.argv[1])
    rebuild(folder,folder/'补导出')

