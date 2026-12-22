"""In-memory fault injection, raw numeric fixtures only. No camera, DLL or BLE connection."""
from pathlib import Path
import tempfile,time,json
from unittest.mock import patch
from openpyxl import load_workbook
import numpy as np
import torch
import pipeline
from pipeline import Wrist
from wrist import estimate
from features import ROOT,FS
from train import save

def packet(t,fs,total,n=10,rate=75):
    vals=np.sin(2*np.pi*(total+np.arange(1-n,1))/fs*rate/60)
    return ' '.join([str(t),str(fs),str(total),str(n)]+[s for x in vals for s in (f'{x:.12g}','0')])
def wave(w,fs=50,secs=40,start=1000.):
    for k in range(10,secs*fs+1,10):
        assert w.feed(packet(start+k/fs,fs,k))
def parser():
    w=Wrist()
    bad=['1 50 1 1 123 321 junk','2 50 1 1 123 321\x00junk','2 50 1 1 123 3x',
        '1 50 1 1 nan 0','2 50 1 1 inf 0','-1 50 1 1 1 2','1 50 1 1 1',
        '1 50 1 2 1 2 3 4','1 50 1 1 1 1e323','1 50 1.5 1 1 1',
        '1 50 2 2.5 1 2 2 1','1 50 2 0 1 2','1 0 1 1 1 1','1 5001 1 1 1 1',
        b'\xffunreadable',b'1 50 3 1 1 3\xff',None, '', '1 50 1 1 1_2 3']
    for raw in bad:
        assert w.feed('1 50 1 1 123 321')
        assert not w.feed(raw) and len(w.batches)==0 and not w.total
    assert w.counts()['malformed']==len(bad)
    wave(w)
    assert abs(w.window(1040,30)[0]-75)<.2
    assert w.window(1040.5,30)[0] is None
    assert not any(w.window(1040,0)) and not any(w.window(1040,float('nan')))
    assert w.feed(packet(1040.2,50,2020))
    assert w.counts()['jumps']==1 and w.counts()['skipped_samples']==10
    assert not any(w.window(1040.2,30)) and len(w.batches)==1
    assert w.feed(packet(1040.4,100,2030)) and w.counts()['rate_changes']==1
    assert w.feed(packet(1040.2,100,2040)) and w.counts()['clock_gaps']==1
    assert w.feed(packet(1042.4,100,2050)) and w.counts()['clock_gaps']==2
    w.reset();wave(w,fs=100)
    assert abs(w.window(1040,30)[0]-75)<.2
    return w.counts()
def clocks():
    # Block after the requested end is partly in the future. Its tail may not change the estimate.
    left=Wrist();right=Wrist()
    for w in [left,right]:wave(w)
    assert left.feed(packet(1040.2,50,2010))
    c=packet(1040.2,50,2010).split()
    c[-10:]=['305','0']*5
    assert right.feed(' '.join(c))
    a=left.window(1040.1,30);b=right.window(1040.1,30)
    assert a==b and a[0] is not None
    # Header frequency disagrees with a deliberate packet-duration drift.
    v=Wrist()
    for k in range(10,2001,10):assert v.feed(packet(1000+k/55,50,k))
    assert v.window(1000+2000/55,30)[0] is None
    return dict(future_packet_tail_invariance=True,frequency_mismatch_hidden=True)
def ratios():
    values=[]
    for fs in (25,50,100):
        t=np.arange(fs*300)/fs
        v=estimate(np.sin(2*np.pi*1.25*t),fs)
        assert abs(v[0]-75)<.1 and v[4] is None
        a=estimate(np.sin(2*np.pi*(1.25*t+.075*np.sin(2*np.pi*.11*t)+.04*np.sin(2*np.pi*.25*t))),fs)
        assert a[4] is not None and np.isfinite(a[4])
        values.append(dict(fs=fs,hr=v[0],sd=v[2],rmssd=v[3],ratio=v[4],variable_ratio=a[4]))
    return values
def integrated(folder):
    w=Wrist()
    def samples(src,stop,show,rotation):
        assert src==0
        origin=765.125
        for n in range(151*FS+1):
            t=n/FS
            if n>0 and n%3==0:
                if n==55*FS:
                    assert not w.feed(b'not a packet')
                else:
                    assert w.feed(packet(origin+t,50,n*10//3))
            s=np.sin(2*np.pi*1.25*t)
            row=np.array([t,.28,.06,2.,3.,140.+.1*s,105.+.7*s,90.+.025*s,4500.,.32,.2])
            yield row,None,time.perf_counter(),0,0,origin+t
    with patch.object(pipeline,'source_items',samples),patch.object(w,'start',side_effect=AssertionError('hardware disabled')):
        dst,out=pipeline.run(0,wrist=w,output=folder)
    assert out['sent']==0 and out['mode']=='相机' and out['wrist_malformed']==1
    assert out['wrist_batches']==754 and out['wrist_samples']==7540
    assert out['truncated'] and out['final_score'] is None
    wb=load_workbook(dst/'comparison.xlsx',read_only=True,data_only=True)
    assert wb.sheetnames==['同窗对比','配对统计','不重叠短窗','短窗统计','腕表接收']
    full=list(wb.worksheets[0].values)[1:]
    thin=list(wb.worksheets[2].values)[1:]
    stats=list(wb.worksheets[3].values)
    counts=list(wb.worksheets[4].values)
    wb.close()
    full=[(list(r)+[None]*19)[:19]for r in full]
    thin=[(list(r)+[None]*15)[:15]for r in thin]
    assert any(r[9] is not None for r in full if 40<r[1]<54)
    assert all(r[9] is None for r in full if 55<=r[1]<84)
    assert any(r[9] is not None for r in full if 86<=r[1]<100)
    assert all(r[8] is None and r[13] is None and r[18] is None for r in full if r[3] is None)
    assert len(thin)>=4 and all(b[1]-b[2]>=a[1]-1.e-6 for a,b in zip(thin,thin[1:]))
    for i in range(4):
        diffs=[]
        for row in thin:
            a,b,t=row[3+i],row[7+i],row[11+i]
            if a is None or b is None:assert t is None
            else:
                assert abs(a-b-t)<1.e-6
                diffs.append(a-b)
        row=stats[i+1]
        assert row[1]==len(diffs) and row[2]==len(thin)
        if diffs:
            np.testing.assert_allclose(row[3:7],[len(diffs)/len(thin),np.mean(diffs),np.mean(np.abs(diffs)),np.mean(np.square(diffs))**.5],atol=1e-7)
    assert stats[1][1]>1 and stats[1][1]<len(thin) and counts[3][1]==1
    return dict(frames=out['frames'],sent=out['sent'],malformed=out['wrist_malformed'],total=len(full),
                nonoverlap=len(thin),paired_hr=stats[1][1],difference_only_synthetic=stats[1][5],
                missing_after_fault=True,stale_ending_suppressed=True,sheets=5)
def main():
    torch.set_num_threads(1)
    test=dict(note='合成数字包与颜色信号，未接设备。接收计数不能推断无线丢包。',packet=parser(),alignment=clocks(),sine=ratios())
    with tempfile.TemporaryDirectory(dir=ROOT/'checks')as tmp:
        test['integrated']=integrated(Path(tmp))
    save(ROOT/'checks/wrist_sync.json',test)
    print('PASS',test['packet'],test['integrated'])
if __name__=='__main__':main()
