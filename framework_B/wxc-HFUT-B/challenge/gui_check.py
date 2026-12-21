"""Headless Tk regression of the real replay screen. No camera or BLE connection."""
import argparse
import json
from types import SimpleNamespace
from openpyxl import load_workbook
from pathlib import Path
import time
import tkinter as tk
from app import Panel
from pipeline import CHOICES,DEMO
from features import raw_id
from unittest.mock import patch


def check(sample,choice):
    root=tk.Tk()
    root.withdraw()
    ui=Panel(root)
    assert ui.pick.get()=='独立测试版' and choice in ui.which['values']
    ui.pick.set(choice)
    notices=[]
    frames=[]
    display=ui.display
    def render(data):
        display(data)
        if data.get('final'):frames.append(data)
    ui.display=render
    def wait_for_done():
        start=time.monotonic()
        while ui.busy:
            root.update()
            time.sleep(.02)
            if time.monotonic()-start>300:
                ui.stop()
                raise TimeoutError('界面未完成')
        assert not notices,notices
    try:
        with patch('app.messagebox.showerror',lambda *args:notices.append(args)):
            for widget in ui.values:widget.config(text='旧数据')
            ui.start(sample)
            assert all(widget['text']=='—' for widget in ui.values)
            wait_for_done()
            s=json.loads((ui.output/'summary.json').read_text(encoding='utf-8'))
            assert s['model_sha256']==raw_id(CHOICES[choice])
            assert Path(s['model_path']).resolve()==CHOICES[choice].resolve()
            assert s['sent']==0
            if choice=='论文校正版':
                assert '额头' in s['pose_template'] and s['pose_cache_sha256']
            else:assert '下巴'in s['pose_template']
            assert len(frames)==1 and frames[0]['n']==s['frames']
            assert float(ui.progress['value'])==100 and s['record_scope']=='全片'
            # End-of-video deliberately shows the whole valid history. Verify both
            # that visible average and the unchanged raw final-frame fields.
            assert frames[0]['label']==s['final_label'] and frames[0]['p']==s['final_score']
            assert ui.plot is not None and len(ui.plot.rows)==s['opportunities']
            assert '全片定时均分'in ui.score_title['text']
            scored=[r for r in ui.plot.rows if r[1]is not None]
            assert len(scored)==s['predictions']
            if scored:
                avg=sum(r[1]for r in scored)/len(scored)
                assert abs(avg-s['regular_mean'])<1.e-12
                assert ui.score['text']==f'{avg:.5f}' and '最近定时窗'in ui.signal['text']
                assert ui.label['text']==f"达阈值 {s['above_threshold']} / {len(scored)}"
                for t,p,*_ in [scored[0],scored[len(scored)//2],scored[-1]]:
                    ui.plot.hover(SimpleNamespace(x=ui.plot.x(t),y=ui.plot.y(p)))
                    assert f'{p:.4f}'in ui.screen.itemcget('readout','text')
                ui.plot.hover()
                ui.blank()
                assert ui.screen.find_withtag('overview')
            else:assert ui.score['text']=='—'
            if s['final_signal']=='无人脸':assert all(widget['text']=='—' for widget in ui.values)
            book=load_workbook(ui.output/'prediction.xlsx',read_only=True,data_only=True)
            try:
                assert book.sheetnames[:6]==['逐窗判别','读表说明','结束状态','全片概览','片尾复核','全部时间步']
                last=list(book['结束状态'].values)
                assert last[1][3]==s['final_label'] and (last[1][2] is None)==(s['final_score']is None)
                assert (last[2][2]is None)==(s['last_score']is None)
                data=list(book['全部时间步'].values)[1:]
                assert len(data)==s['predictions']+int(s['end_check']=='extra')
                assert all(len(r)==9+s['step_count'] and abs(sum(r[9:])-1)<2.e-6 and
                       sum(a>0 for a in r[9:])==r[4] for r in data)
            finally:book.close()
            summary=dict(output=str(ui.output),frames=s['frames'],current=ui.score['text'],
                         status=ui.label['text'],details=ui.signal['text'])
            ui.start(sample)
            ui.stop()
            wait_for_done()
            assert ui.score['text']=='—' and ui.label['text']=='已停止'
            print(json.dumps(summary,ensure_ascii=False,indent=2))
    finally:
        ui.close()


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--sample',type=Path,default=DEMO)
    ap.add_argument('--mode',choices=('active','qk','all','paper'),default='active')
    args=ap.parse_args()
    check(args.sample,{'active':'独立测试版','qk':'点积实验版','paper':'论文校正版','all':'全量复训版'}[args.mode])
