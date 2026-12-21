"""Read-only check of a fusion sheet against the actual positional training script.
Compares headers, clock gaps, and a simulated numeric/dropna path. Never trains.
"""
import argparse,csv,hashlib,html,json,math,os,re,unicodedata
from pathlib import Path
from datetime import datetime
from contextlib import contextmanager
from collections import Counter
from features import NAMES,ROOT
LEGACY=(1,3,4,5,6,8,9,10,11,12)
REQUIRED=['Frame','EAR','Threshold','PERCLOS (%)','MAR','Pitch','Yaw','Roll','HR','SDNN','AVNN','RMSSD','pNN50']
VIEW=['Frame','time',*NAMES,'Yaw','pNN50','Threshold']
def clean(s):
    return re.sub(r'[\s_\[\]()/（）：:.-]','',unicodedata.normalize('NFKC',str(s or '')).casefold())
CODES={clean(v):v for v in VIEW}
for k,group in {
    'Frame':['帧','帧号','帧序号','Frame id','frame_index','frame number'],
    'time':['视频时间 s','Timestamp s','t s','time(s)','seconds','时间(s)','相对时间秒'],
    'Threshold':['EAR阈值','EAR threshold'],
    'PERCLOS':['PERCLOS (%)','PERCLOS percent'],
    'Pitch':['Pitch (deg)','Pitch angle','俯仰角','Pitch (°)'],
    'Roll':['Roll (deg)','Roll angle','翻滚角','Roll (°)'],
    'Yaw':['Yaw (deg)','Yaw angle','偏航角','Yaw (°)'],
    'HR':['HR bpm','心率','心率bpm','Heart rate','heart rate (bpm)'],
    'AVNN':['AVNN ms','mean nn','mean nn ms'],
    'SDNN':['SDNN ms'],'RMSSD':['RMSSD ms'],'pNN50':['pNN50 %'],
    'LF/HF':['LF HF ratio','LF/HF比值']
}.items():
    CODES.update({clean(g):k for g in group})
def name(s):return CODES.get(clean(s),'')
def sha(p):
    with open(p,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def number(v):
    if v is None or isinstance(v,bool):return None
    try:f=float(v)
    except (ValueError,TypeError,OverflowError):return None
    return f if math.isfinite(f)else None

@contextmanager
def inputs(path):
    if path.suffix.casefold()=='.csv':
        try:
            with path.open(encoding='utf-8-sig')as r:
                while r.read(131072):pass
            codec='utf-8-sig'
        except UnicodeDecodeError:codec='gb18030'
        with path.open(encoding=codec,newline='')as f:yield 'CSV',csv.reader(f)
    elif path.suffix.casefold()=='.xlsx':
        import openpyxl
        doc=openpyxl.load_workbook(path,read_only=True,data_only=True,keep_links=False)
        try:
            first=doc.worksheets[0]
            # Workbooks written by streaming exporters may have an empty dimension.
            first.reset_dimensions()
            yield first.title,first.iter_rows(values_only=True)
        finally:doc.close()
    else:raise ValueError('请选择 xlsx 或 CSV 文件')

def scan(rows):
    rows=iter(rows)
    head=next(rows,None)
    if head is None:raise ValueError('表格为空')
    head=list(head)
    while head and head[-1]in (None,''):head.pop()
    if not head or len(head)>2048:raise ValueError('请检查第一行表头是否完整')
    headers=['' if z is None else str(z)for z in head]
    keys=[name(k)for k in headers]
    selected=[keys[j] if j<len(keys) else ''for j in LEGACY]
    where={k:[i for i,y in enumerate(keys)if y==k]for k in VIEW}
    locate={k:g[0]for k,g in where.items()if len(g)==1}
    status=('缺列或重复' if any(k not in locate for k in NAMES)else
            '列和顺序相同' if selected==NAMES else
            '十项相同，顺序不同' if Counter(selected)==Counter(NAMES)else
            '原列号选到其他输入')
    info=dict(names=headers,keys=keys,where=where,required_missing=[k for k in REQUIRED if k not in headers],
              missing=[k for k in NAMES if not where[k]],duplicate=[k for k in VIEW if len(where[k])>1],
              outside=len(keys)<=max(LEGACY),positions=[j+1 for j in LEGACY],picked=selected,match=status)
    count={k:0 for k in VIEW};n=0;good=0;selected_numeric=0;entire=0;extra=0
    frame_err=0;time_err=0;big_gap=0;prev_t=None;prev_f=None
    broken=0;unknown=0;windows=0;timing=[];summary=[]
    window=[]
    def consume(batch):
        nonlocal broken,unknown,windows
        windows+=1
        gap=any(y[0]!=x[0]+1 for x,y in zip(batch,batch[1:]))
        have=all(r[1]is not None and r[1].is_integer()for r in batch)
        if have:gap|=any(y[1]!=x[1]+1 for x,y in zip(batch,batch[1:]))
        timed=all(r[2]is not None for r in batch)
        if timed:
            delta=[y[2]-x[2] for x,y in zip(batch,batch[1:])]
            gap|=any(x<=0 or x>.45 for x in delta)
            timing.append(batch[-1][2]-batch[0][2])
        if gap:broken+=1
        elif not have:unknown+=1
        if len(summary)<15 and (gap or not have):
            summary.append(dict(first_row=batch[0][0],last_row=batch[-1][0],first_frame=batch[0][1],
                last_frame=batch[-1][1],gap=gap))
    for i,row in enumerate(rows,2):
        n+=1
        if len(row)>len(head) and any(x not in (None,'')for x in row[len(head):]):extra+=1
        allvals=[number(a)for a in row]
        a=(allvals+[None]*len(head))[:len(head)]
        vals={k:a[j]for k,j in locate.items()}
        for k,z in vals.items():count[k]+=int(z is not None)
        t=vals.get('time');fr=vals.get('Frame')
        if t is not None and prev_t is not None:
            time_err+=int(t<=prev_t);big_gap+=int(t-prev_t>.45)
        if fr is not None:
            if prev_f is not None:frame_err+=int(fr!=prev_f+1)
            if not fr.is_integer():frame_err+=1
        prev_t=t;prev_f=fr
        if all(vals.get(k)is not None for k in NAMES):good+=1
        if not info['outside']and all(a[j]is not None for j in LEGACY):selected_numeric+=1
        if all(y is not None for y in a):
            entire+=1
            window.append((i,fr,t))
            if len(window)==900:consume(window);window=[]
    if not n:raise ValueError('表格只有标题行')
    if extra:raise ValueError('出现无表头的数据列，请补齐第一行列名后核查')
    info.update(n=n,finite=count,selected_numeric=selected_numeric,all_numeric=entire,features_numeric=good,
        frame_errors=frame_err,backward_time=time_err,gaps=big_gap,windows=windows,broken=broken,
        unknown=unknown,tail=entire%900,examples=summary,span=[min(timing),max(timing)]if timing else None)
    assert windows==entire//900 and unknown+broken<=windows
    return info

def examine(path):
    digest=sha(path)
    with inputs(path)as (sheet,rows):info=scan(rows)
    if sha(path)!=digest:raise ValueError('核查时原文件发生变化，请在保存结束后重试')
    info.update(source=path.name,sheet=sheet,sha256=digest,script=sha(Path(__file__)),target=NAMES,
        legacy_label=(int(path.name[0]) if path.name[0]in '0123456789' else None))
    return info
def page(d):
    esc=lambda x:html.escape(str(x))
    def label(v):return esc(v)if v not in (None,'')else '—'
    def table(titles,rows):
        return '<div class="wrap"><table><thead><tr>'+''.join('<th>'+esc(n)+'</th>'for n in titles)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+label(v)+'</td>'for v in row)+'</tr>'for row in rows)+'</tbody></table></div>'
    pos=[]
    for k,ix,t in zip(d['target'],d['positions'],d['picked']):
        explicit='、'.join(str(j+1)for j in d['where'][k])or '缺少'
        picked=d['names'][ix-1]if ix<=len(d['names'])else '超出列数'
        count=d['finite'][k]
        usable=f"{count:,} / {d['n']:,}"if len(d['where'][k])==1 else '无法唯一定位'
        pos.append([k,explicit,usable,ix,picked,t or '未识别','相同'if t==k else '检查'])
    columns=table(['B 版需要','按表头在第几列','有限数值行','原脚本读第几列','实际读到的标题','识别为','逐位置比较'],pos)
    alerts=[]
    if d['required_missing']:
        alerts.append('预处理脚本逐字检查标题时缺少 '+'、'.join(d['required_missing'])+'，在提供的技术脚本中会跳过此表。')
    if d['outside']:alerts.append('列数不足 13，按旧列号读取会越界。')
    if d['missing']:alerts.append('十维目标中还缺 '+'、'.join(d['missing'])+'。不可用其他名称的列顶替。')
    if d['duplicate']:alerts.append('出现重名或同义列 '+'、'.join(d['duplicate'])+'。请先确认单位与用途。')
    if Path(d['source']).suffix.casefold()=='.csv':alerts.append('原文件循环只查找 xlsx。本页将 CSV 作为可供检查的数据表。')
    if d['legacy_label']is None:alerts.append('旧代码直接把文件名第一个字符转为整数。该文件名无法这样读取。')
    elif d['legacy_label']not in (0,1):alerts.append('文件名首字符读作 '+str(d['legacy_label'])+'，不是 0 或 1 的二分类标签。')
    else:alerts.append('旧代码按文件名首字符会读出 '+str(d['legacy_label'])+'，仍需按录制清单核对标签和人员。')
    if d['frame_errors']:alerts.append('帧号不连续或不是整数的情况有 '+str(d['frame_errors'])+' 处。')
    if d['gaps']or d['backward_time']:alerts.append('存在时间倒退、重复或长间隔，请核对采集时钟。')
    if len(d['where']['Frame'])!=1:alerts.append('没有唯一帧号时，连续行不能证明原始视频的帧连续。')
    notes=''.join('<li>'+esc(t)+'</li>'for t in alerts)
    examples=table(['原表起始行','原表结束行','原始首帧','原始末帧','状态'],[[r['first_row'],r['last_row'],r['first_frame'],r['last_frame'],'跨断点'if r['gap']else'缺失帧号']for r in d['examples']])if d['examples']else''
    coverage=table(['统计项','计数'],[
        ['B 版十项同时为数值的行',d['features_numeric']],
        ['旧脚本按列号选取的十项同时为数值的行',d['selected_numeric']if not d['outside']else'越界'],
        ['强制整行数值且不缺项后能保留的行',d['all_numeric']],
        ['按这些行每 900 行切一次的完整窗口',d['windows']],
        ['其中跨过原表缺行、帧号断点或异常时钟的窗口',d['broken']],
        ['其中缺帧号且暂时未发现断点的窗口',d['unknown']],
        ['剩余行',d['tail']],
        ['时间间隔超过 0.45 秒的相邻对',d['gaps']if len(d['where']['time'])==1 else '未识别秒列'],
        ['时间重复或倒退',d['backward_time']if len(d['where']['time'])==1 else '未识别秒列']])
    span=''if not d['span']else '这些窗口的首尾时间差为 %.2f 至 %.2f 秒。'%tuple(d['span'])
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>融合表核查 · {esc(d['source'])}</title><style>
body{{max-width:1050px;margin:auto;background:#f2f6f7;color:#15354b;font:16px/1.75 "Microsoft YaHei",sans-serif;padding:3vw;overflow-wrap:anywhere}}
h1{{line-height:1.28;font-size:clamp(24px,4vw,40px);margin:.35em 0}}h2{{margin:1.4em 0 .35em;font-size:21px}}.tag,small{{font-weight:600;letter-spacing:1px;color:#006e60}}small{{letter-spacing:0}}
header,article{{padding:2.2%;background:white;border-radius:14px;border:1px solid #d7e7e8}}article{{margin:15px 0}}p{{margin:8px 0}}li{{margin:.45em 0}}ul{{padding-left:1.35em}}
.wrap{{overflow-x:auto}}table{{width:100%;border-collapse:collapse;white-space:nowrap;font-size:15px}}td,th{{padding:7px 10px;text-align:left}}th{{background:#173f58;color:white}}tr:nth-child(even){{background:#edf5f4}}td:last-child{{font-weight:bold}}footer{{font-size:13px;padding:20px 0;word-break:break-all}}
</style><header><div class="tag">HFUT　/　B 版　·　只读核查</div><h1>{esc(d['match'])}</h1>
<p>{esc(d['source'])}　/　{esc(d['sheet'])}　·　{d['n']:,} 行数据　·　{len(d['names'])} 列</p>
<small>文件 SHA-256　{d['sha256']}</small></header>
<article><h2>1　十个输入能否按名称对应</h2>
<p>左侧按 B 版约定查找，右侧复算技术脚本第 82 行的选列结果。表中列号从 1 开始。列序不同可通过训练和推理统一重排解决，漏掉一列并换入另一项会改变模型输入。</p>{columns}<ul>{notes}</ul></article>
<article><h2>2　整行删空会留下什么</h2>{coverage}
<p>假设先转数值，再丢弃有任意空值或文字的行，每 900 行切一窗。即使旧预处理会跳过此表，也展示这一模拟。{esc(span)}纯文字状态列可能使所有行都被删除。B 版会保留原始时钟，按通道处理缺失，这里不据整行计数推断 B 版可评分率。</p>{examples}</article>
<article><h2>3　适用范围</h2><p>只读第一个工作表或 CSV，第一行视为表头。Excel 公式只读取已保存的缓存值。按有限数字和已知标题别名核查，没有自动推断单位、改原件、填标签或训练。此核查不能说明论文当年使用了哪个文件。</p></article>
<footer>检查程序 SHA-256　{d['script']}</footer></html>"""

def review(path,folder):
    info=examine(path)
    report_dir=folder/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    report_dir.mkdir(parents=True,exist_ok=False)
    (report_dir/'check.json').write_text(json.dumps(info,ensure_ascii=False,allow_nan=False,indent=1),encoding='utf8')
    out=report_dir/'融合表核查.html'
    out.write_text(page(info),encoding='utf8')
    print(info['match'],info['n'],'行，旧列序',info['picked'],flush=True)
    print(out,flush=True)
    return out
def main():
    p=argparse.ArgumentParser(description='只读核对十维融合表')
    p.add_argument('file',nargs='?',type=Path)
    p.add_argument('--out',type=Path,default=ROOT/'sheet_checks')
    p.add_argument('--choose',action='store_true')
    o=p.parse_args()
    if o.choose:
        import tkinter as tk
        from tkinter import filedialog,messagebox
        w=tk.Tk();w.withdraw()
        try:
            f=filedialog.askopenfilename(title='选取融合数据表，原表只读',filetypes=[('融合表','*.xlsx *.csv')])
            if not f:return
            try:
                file=review(Path(f),o.out)
                os.startfile(file)
            except Exception as exc:
                messagebox.showerror('请检查文件',str(exc))
        finally:w.destroy()
    elif o.file:review(o.file,o.out)
    else:p.error('提供文件路径或使用 --choose')
if __name__=='__main__':main()
