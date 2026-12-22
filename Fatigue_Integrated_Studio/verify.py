from runtime import *
import numpy as np,cv2,subprocess
from openpyxl import load_workbook
def rows(folder,name,sheet=0):
    book=load_workbook(folder/(name+'.xlsx'),read_only=True,data_only=True)
    r=list(book.worksheets[sheet].values)[1:];book.close();return r
def run(p,baseline):
    old=p.Windows.append
    ticks=[]
    def record(self,tick):
        k,v,seg,t,q=tick
        ticks.append([k,seg,t,*v,*q])
        return old(self,tick)
    p.Windows.append=record
    out={}
    for name in ['0','10']:
        ticks.clear()
        video=HOME.parent/'数据集/UTA-RLDD/Fold4_part2/45'/(name+'.mp4')
        cap=cv2.VideoCapture(str(video));limit=int(cap.get(5)*126);cap.release()
        ref=HOME/'baseline'/name
        if baseline:
            folder,s=p.run(video,limit=limit,output=ref)
            np.save(ref/'ticks.npy',np.asarray(ticks,float))
            continue
        session=bridge.Session(video)
        folder=session.run(limit=limit)
        src=sorted(ref.glob('*/summary.json'))[-1].parent
        summary=json.loads((src/'summary.json').read_text(encoding='utf8'))
        a=np.load(ref/'ticks.npy');b=np.array(ticks,float)
        assert np.array_equal(a,b,equal_nan=True)
        assert np.allclose(b,np.array(rows(folder,'fusion',2),float),equal_nan=True)
        assert rows(folder,'fusion')==rows(src,'fusion')
        pred=rows(folder,'prediction')
        assert [x[:6]+x[7:] for x in pred]==[x[:6]+x[7:] for x in rows(src,'prediction')]
        assert summary['threshold']==session.summary['threshold']
        assert abs(session.snap['last_score']-pred[-1][2])<1e-12
        for book in folder.glob('*.xlsx'):rows(folder,book.stem)
        for chart in (folder/'charts').glob('*.png'):assert cv2.imdecode(np.fromfile(chart,dtype=np.uint8),1) is not None
        out[name]=dict(path=folder.name,baseline=src.name,frames=limit,seconds=session.snap['t'],ticks=len(a),windows=len(pred),valid=sum(r[2]!=None for r in pred),first=pred[0][:5],last=pred[-1][:5],threshold=session.summary['threshold'],max_input_diff=0,max_score_excel_diff=0,fatigue=sum(r[12]==1 for r in pred),xlsx=len(list(folder.glob('*.xlsx'))),charts=len(list((folder/'charts').glob('*.png'))))
        print(out[name],flush=True)
        (HOME/'validation.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8')
if __name__=='__main__':
    if '--original' in sys.argv:
        sys.path.insert(0,str(HOME.parent/'疲劳检测研究台/framework_B/wxc-HFUT-B/challenge'))
        import pipeline
        resources();run(pipeline,True)
    else:
        subprocess.run([sys.executable,'-B','-X','utf8',__file__,'--original'],check=True)
        import bridge
        data={}
        for k,m in bridge.p.CHOICES.items():
            net,h=bridge.load(m)
            data[k]=[net.tag,h,net.threshold,str(net.cfg)]
        (HOME/'weights.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
        run(bridge.p,False)


