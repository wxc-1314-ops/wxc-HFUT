"""Local sample coverage and missing-condition inventory."""
from pathlib import Path
import json
import numpy as np
from features import ROOT,RAW,FEATURE,WINDOW,usable
from report import workbook

def main():
    inventory=json.loads((ROOT/'evidence/usb.json').read_text())
    manifest=set((ROOT/'models/pilot/manifest.txt').read_text().splitlines())
    paired=set((ROOT/'models/paired/manifest.txt').read_text().splitlines())
    rows=[]
    people=[]
    means=[]
    for who in sorted(set(r['user'] for r in inventory)):
        clips=[r for r in inventory if r['user']==who]
        available={r['label'] for r in clips}
        needed={0,5,10}-available
        class_pair=10 in available and bool(available&{0,5})
        people.append([who,'、'.join(map(str,sorted(available))),'、'.join(map(str,sorted(needed))) or '齐全',
                       class_pair,len(clips)])
        for clip in clips:
            stem=f"{who:02}_{Path(clip['path']).stem}"
            path=FEATURE/(stem+'.npz')
            row=[stem,who,clip['label'],clip['size'],path.name in manifest,path.name in paired]
            if path.is_file():
                with np.load(path) as f:
                    x=f['x']
                total=len(x)//WINDOW
                good=sum(usable(x[j*WINDOW:j*WINDOW+WINDOW]) for j in range(total))
                row.extend([len(x),total,good,*np.isfinite(x[:,[0,5,6,9]]).mean(0)])
                means.append([stem,who,clip['label'],*np.nanmean(x,axis=0)])
            rows.append(row)
    from features import NAMES
    workbook(ROOT/'evidence/样本清单.xlsx',[
        ('受试者',['编号','U盘已收录','尚缺状态','两类都有','文件数'],people),
        ('片段质量',['片段','人','状态','文件字节','首轮已用','复核已用','帧数','候选窗口','有效窗口','检脸率','HR有效率','AVNN有效率','LF/HF有效率'],rows),
        ('全片均值',['片段','人','状态',*NAMES],means),
        ('说明',['项目','说明'],[['标签','0、5 为非疲劳，10 为疲劳。仅表示团队实验合并规则。'],
               ['片段质量','未提取的片段留空。清单覆盖本次已校验的 23 段原始视频。'],
               ['全片均值','各列分别忽略缺值，量纲见使用说明。禁止当作同步参考值。']])])
    print(len(rows),len(people),sum(r[3] for r in people),len(means),len(manifest),len(paired))
if __name__=='__main__':main()
