"""Re-export a read-only snapshot of a B recording to a new timestamped directory."""
import argparse
from contextlib import closing
from datetime import datetime
import json
from pathlib import Path
import sqlite3
import os
import time
from tempfile import TemporaryDirectory
from session_log import SessionLog,TABLES
import full_record


def _metadata(log):
    db=log.db
    db.execute('PRAGMA trusted_schema=OFF')
    if db.execute('PRAGMA quick_check').fetchone()!=('ok',):
        raise ValueError('记录不完整，无法核验数据库')
    actual=dict(db.execute("SELECT name,type FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'"))
    # Permit the previous version on this isolated copy; no invented query logs.
    if 'queries'not in actual and set(actual) in (set(TABLES)-{'queries'},(set(TABLES)-{'queries'})|{'session'}):
        db.execute('CREATE TABLE queries ('+TABLES['queries']+')')
        actual['queries']='table'
    if (set(actual) not in (set(TABLES),set(TABLES)|{'session'}) or set(actual.values())!={'table'}):
        raise ValueError('文件不是检测台的临时记录')
    for name,fields in TABLES.items():
        if [r[1] for r in db.execute(f'PRAGMA table_info({name})')]!=fields.split(','):
            raise ValueError('数据列不匹配 '+name)
    info={}
    if 'session' in actual:
        header=db.execute('SELECT info FROM session').fetchall()
        if len(header)>1:raise ValueError('出现多条会话信息')
        if header:info=json.loads(header[0][0])
    if not isinstance(info,dict) or info.get('sent',0)!=0:raise ValueError('会话信息异常')
    n,t,status=0,-1,None
    for number,when,reason in log.rows('frames','n,t,status'):
        if number!=n+1 or when is None or when<=t or when<0:
            raise ValueError('帧号或时间戳不连续，已保留原记录')
        n,t,status=number,when,reason
    if not n:raise ValueError('临时记录内没有已完成的帧')
    # The last prediction may have been computed just before a failed frame write.
    # Remove only incomplete events on the isolated copy. Never open the source for writes.
    db.execute('DELETE FROM pred WHERE n>?',(n,))
    db.execute('DELETE FROM refs WHERE t>?',(t,))
    # Drop only uncommitted end checks and queries whose corresponding frame was not committed.
    if info.get('frames') is None:db.execute("DELETE FROM queries WHERE kind='end'")
    db.execute("DELETE FROM queries WHERE kind='regular' AND t NOT IN (SELECT t FROM pred WHERE p IS NOT NULL)")
    metrics=log.metrics()
    complete=info.get('frames') is not None
    if complete and (info['frames']!=n or info['seconds']!=t or
                     any(info.get(k)!=metrics[k] for k in ('predictions','opportunities','comparison_windows','last_score_s'))):
        raise ValueError('汇总信息和逐帧记录不匹配')
    if not complete:
        last=db.execute('SELECT p,label FROM pred WHERE p IS NOT NULL ORDER BY rowid DESC LIMIT 1').fetchone()
        info.update(frames=n,seconds=t,stopped=False,limited=False,truncated=True,
                    final_signal=status,final_score=None,final_label='中断恢复',
                    last_score=last[0] if last else None,last_label=last[1] if last else None)
        info.setdefault('source','来源未记录')
        info.setdefault('note','此临时记录缺少权重信息')
        info.setdefault('threshold',None)
        info.setdefault('mode','未记录')
    info.update(**metrics,recovered=True,metadata_complete=complete,sent=0)
    if not complete:info.update(end_check='unavailable',end_reason='中断恢复，不能确认自然片尾')
    info.update(full_record.summarize(log,info))
    return info


def recover(source,output=None):
    path=Path(source).resolve(strict=True)
    if path.is_dir():path=path/'pending.sqlite3'
    if path.name.lower()!='pending.sqlite3' or not path.is_file():
        raise ValueError('应选择内含 pending.sqlite3 的时间戳目录')
    root=Path(output).resolve() if output else path.parent.parent
    root.mkdir(parents=True,exist_ok=True)
    target=root/('恢复_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    if target.parent!=root or target.exists():raise FileExistsError(target)
    with TemporaryDirectory(prefix='.recover_',dir=root) as temp:
        log=SessionLog(temp)
        try:
            with closing(sqlite3.connect(path.as_uri()+'?mode=ro',uri=True,timeout=3)) as origin:
                origin.execute('PRAGMA query_only=ON')
                busy_since=None
                def progress(code,remaining,total):
                    nonlocal busy_since
                    if code not in (sqlite3.SQLITE_BUSY,sqlite3.SQLITE_LOCKED):
                        busy_since=None
                    elif busy_since is None:busy_since=time.monotonic()
                    elif time.monotonic()-busy_since>5:raise TimeoutError('临时记录正在写入，请稍后重试')
                origin.backup(log.db,pages=256,progress=progress)
            info=_metadata(log)
            info['recovered_from']=path.parent.name
            log.folder=Path(temp)/'output'
            log.folder.mkdir()
            log.export(info,info['comparison_windows']>0 or info['mode']=='相机')
            (log.folder/'summary.json').write_text(json.dumps(info,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
            if log.folder.resolve().parent!=Path(temp).resolve():raise ValueError('写入位置异常')
            log.folder.rename(target)
        finally:log.close(False)
    return target,info


def pick_session():
    import tkinter as tk
    from tkinter import filedialog
    from features import ROOT
    window=tk.Tk()
    window.withdraw()
    try:
        return filedialog.askdirectory(parent=window,title='选择含有 pending.sqlite3 的会话目录',
                                       initialdir=ROOT/'results',mustexist=True)
    finally:window.destroy()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    option=parser.add_mutually_exclusive_group(required=True)
    option.add_argument('source',nargs='?',type=Path,help='包含 pending.sqlite3 的目录或该文件本身')
    option.add_argument('--choose',action='store_true',help='打开本机会话目录选择框')
    parser.add_argument('--output',type=Path,help='在此目录下建立新文件夹，默认为原会话的同级')
    args=parser.parse_args()
    source=pick_session() if args.choose else args.source
    if not source:raise SystemExit(0)
    result,summary=recover(source,args.output)
    print(result)
    print('已恢复',summary['frames'],'帧和',summary['predictions'],'次有效评分。原始记录保持不变。')
    if args.choose and os.name=='nt':os.startfile(result)
