"""Executable checks of the math, masking, and original file assumptions.
Optional --tech inspects the supplied technical scripts as text, never imports them.
"""
from pathlib import Path
import argparse,ast,copy,hashlib
from dataclasses import replace
import numpy as np
import cv2
import torch
from torch import nn
from torch.nn import functional as F
from features import (ROOT,RAW,WINDOW,FS,NAMES,MAX_GAP,Timeline,Windows,quality,Eye,pos,pulse,raw_id)
from vision import WORLD,aspect
from model import (Settings,Fatigue,Attention,run_lstm,reduce_window,transform,fit_scale,signature)
from train import save,reset
from paper import dynamic

def source_review(folder):
    def script(name):
        p=folder/name
        src=p.read_text(encoding='utf-8-sig')
        tree=ast.parse(src)
        return src,tree,raw_id(p)
    s,t,h=script('lstm-mha-ten.py')
    face,ft,fh=script('MediaPipe-Face.py')
    join,_,jh=script('data_process/pinjie.py')
    pre,pt,ph=script('data_process/data-process-lable-10.py')
    def lines(text,match):return [i for i,l in enumerate(text.splitlines(),1) if match in l]
    def field(tree,name):
        return next(n.value for n in ast.walk(tree) if isinstance(n,ast.Assign)
                    and isinstance(n.targets[0],ast.Name)and n.targets[0].id==name)
    order=ast.literal_eval(field(pt,'required_columns'))
    known=ast.literal_eval(field(t,'selected_columns').slice)
    exported=ast.literal_eval(ast.List(elts=field(ft,'data').keys,ctx=ast.Load()))
    selected=[order[k] for k in known]
    lshallow=lines(s,'best_model_state = model.state_dict()')
    roc_load=lines(s,'model.load_state_dict(best_model_state)')
    assert len(roc_load)==2 and lshallow and selected[4]=='Yaw' and exported[7]=='Roll'
    return dict(hashes={'lstm-mha-ten.py':h,'MediaPipe-Face.py':fh,'pinjie.py':jh,'data-process-lable-10.py':ph},
        lstm=dict(last_query=lines(s,'x[:, -1, :]'),width=lines(s,'lstm_units=64'),
                  positional_columns=lines(s,'selected_columns ='),binary_prefix=lines(s,'int(file[0])'),
                  window_fit=lines(s,'scaler.fit_transform'),shallow=lshallow,roc_load=roc_load,
                  validation=lines(s,'= random_split'),roc=lines(s,'= roc_curve')),
        face=dict(frame_count=ast.literal_eval(field(ft,'window_size')),floor=lines(face,'max(0.1, threshold)'),
                  when_no_face=lines(face,'ear_values.append(None)'),pose_appends=lines(face,'Pitch.append('),
                  xy=lines(face,'landmarks[i].x, landmarks[i].y'),schema=exported),
        joining=lines(join,'pd.concat'),dropna=lines(pre,'.dropna()'),rename=lines(pre,"file.split('.')[1]"),
        positions=known,inferred_if_schema_matches=selected,
        caution='按切窗脚本列清单推演。没有原训练表，不能确定历史模型实际用列，也不能据此断定标签错误。',
        conflict_example=[f"1_{z.split('.')[1]}_window_0.xlsx" for z in ['01.mp4.xlsx','02.mp4.xlsx']])

def attention_check():
    reset(4321)
    c=Settings(width=64,events=0,temp=1.)
    a=Attention(c).eval()
    h=torch.randn(3,19,64)
    x=torch.randn(3,19,10)
    valid=torch.ones(3,19)
    # Same Q, K, V and output projections as the supplied technical script.
    q,k,v=[m(h).view(3,19,4,16).transpose(1,2) for m in (a.query,a.key,a.value)]
    manual=F.softmax(q@k.transpose(-1,-2)/16**.5,-1)@v
    manual=a.out(manual.transpose(1,2).contiguous().view(3,19,64))
    ref=nn.MultiheadAttention(64,4,batch_first=True,dropout=0.).eval()
    with torch.no_grad():
        ref.in_proj_weight.copy_(torch.cat([m.weight for m in (a.query,a.key,a.value)]))
        ref.in_proj_bias.copy_(torch.cat([m.bias for m in (a.query,a.key,a.value)]))
        ref.out_proj.load_state_dict(a.out.state_dict())
    answer=ref(h,h,h,need_weights=False)[0]
    sd=a(h,valid,x)[0]
    torch.testing.assert_close(manual,answer,atol=1e-6,rtol=1e-6)
    torch.testing.assert_close(manual,sd,atol=1e-6,rtol=1e-6)
    r=valid.clone()
    r[:,[0,8,-1]]=0.
    y=a(h,r,x)[0]
    masked=ref(h,h,h,key_padding_mask=~r.bool(),need_weights=False)[0]
    torch.testing.assert_close(y,masked,atol=1e-6,rtol=1e-6)
    # A final query can still attend to earlier keys. It discards the other queries.
    changed=h.clone()
    changed[:,:9]+=1
    before=a(h,valid,x)[0][:,-1]
    after=a(changed,valid,x)[0][:,-1]
    delta=float((after-before).abs().max().detach())
    assert delta>1e-5
    return dict(unmasked_max_error=float((manual-answer).abs().max().detach()),
        masked_max_error=float((y-masked).abs().max().detach()),
        changed_prefix_last_query_delta=delta,depth=16)

def temporal_check():
    reset(618)
    x=torch.randn(3,17,10)
    r=torch.rand(3,17).clamp(.1,1.)
    r[0,[0,3,9,16]]=0.
    r[1,[2,4,5,10,13]]=0.
    r[2,:16]=0.
    cfg=Settings(width=32,events=1.5,temp=.75)
    net=Fatigue(cfg).eval()
    logits=net(x,r)
    direct,q,key=net(x,r,True)
    torch.testing.assert_close(logits,direct,atol=1e-6,rtol=1e-6)
    torch.testing.assert_close(q.sum(-1),torch.ones(3))
    torch.testing.assert_close(key.sum(-1),torch.ones(3,4))
    assert (q[r==0]==0).all() and (key.transpose(1,2)[r==0]==0).all()
    delta=0.
    for i in range(len(x)):
        m=r[i]>0
        a=net(x[i:i+1,m],r[i:i+1,m])
        torch.testing.assert_close(a,logits[i:i+1],atol=1e-6,rtol=1e-6)
        delta=max(delta,float((a-logits[i]).abs().detach()))
    edited=torch.where((r>0)[:,:,None],x,1.e6)
    torch.testing.assert_close(net(edited,r),logits,atol=1e-6,rtol=1e-6)
    xx=x.detach().clone().requires_grad_()
    derivatives=[]
    for explain in [False,True]:
        res=net(xx,r,explain)
        z=res[0] if explain else res
        grad,=torch.autograd.grad(z.sum(),xx)
        assert torch.isfinite(grad).all() and not grad[r==0].any() and grad[0,1].abs().sum()>0
        derivatives.append(grad)
    torch.testing.assert_close(*derivatives,atol=1.e-6,rtol=1.e-5)
    last=Fatigue(replace(cfg,readout='last')).eval()
    last.load_state_dict(net.state_dict())
    _,mass,_=last(x,r,True)
    assert mass.argmax(1).tolist()==[15,16,16] and (mass>0).sum()==3
    try:net(x,torch.zeros_like(r))
    except ValueError:pass
    else:raise AssertionError('empty window accepted')
    h=run_lstm(net.lstm,x,r)
    for i in range(len(r)):
        vi=r[i]>0
        expected=net.lstm(x[i:i+1,vi])[0][0]
        torch.testing.assert_close(h[i,vi],expected,atol=1e-6,rtol=1e-6)
    return dict(all_queries=(q>0).sum(1).tolist(),last_query=(mass>0).sum(1).tolist(),
           max_explicit_gradient_error=float((derivatives[0]-derivatives[1]).abs().max()),
           invalid_input_gradient_max=float(grad[r==0].abs().max()),
           compacted_window_difference=delta)

def snapshot_check():
    layer=nn.Linear(3,1)
    shallow=layer.state_dict()
    snapshot=copy.deepcopy(shallow)
    initial=layer.weight.detach().clone()
    with torch.no_grad():layer.weight.add_(1.)
    assert torch.equal(initial,snapshot['weight']) and not torch.equal(initial,shallow['weight'])
    return dict(shallow_change=float((initial-shallow['weight']).abs().max()),
                snapshot_change=float((initial-snapshot['weight']).abs().max()))

def geometry_check():
    # One physically identical synthetic eye in images with different aspect ratios.
    xy=np.array([[0,0],[15,-6],[25,-6],[40,0],[25,6],[15,6]],dtype=float)+80
    exact=aspect(xy)
    naive=[]
    for w,h in [(640,480),(1920,1080),(720,1280)]:
        relative=xy/[w,h]
        naive.append(aspect(relative))
        assert abs(aspect(relative*[w,h])-exact)<1.e-9
    K=np.array([[640.,0.,320.],[0.,640.,180.],[0.,0.,1.]])
    errors=[]
    for angle in [-30.,-12.,0.,15.,35.]:
        for axis in [0,1,2]:
            r=np.zeros(3)
            r[axis]=np.deg2rad(angle)
            pts=cv2.projectPoints(WORLD,r,np.array([0.,0.,2000.]),K,None)[0][:,0]
            ok,rv,_=cv2.solvePnP(WORLD,pts,K,None,flags=cv2.SOLVEPNP_ITERATIVE)
            assert ok
            measured=np.array(cv2.RQDecomp3x3(cv2.Rodrigues(rv)[0])[0])
            errors.append(float(np.max(np.abs(measured-np.rad2deg(r)))))
    assert max(errors)<1.e-4
    return dict(pixel_ear=exact,inconsistent_normalized_coordinates=naive,
                rotations=len(errors),max_degrees=max(errors))

def signal_check():
    t=np.arange(0,124,1/FS)
    results=[]
    for hr in [54,72,90,120,138]:
        c=np.sin(2*np.pi*t*hr/60)
        x=np.stack([t,140+0*c,105+c,90+0*c],1)
        p,s,span,status=pulse(x)
        assert np.isfinite(p[0]) and abs(p[0]-hr)<1, (hr,p)
        results.append([hr,float(p[0]),float(s)])
    no,_,_,_=pulse(np.stack([t,140+0*t,105+0*t,90+0*t],1))
    assert not np.isfinite(no).any()
    ear=np.full(240,.3)
    ear[135:140]=.08
    p,ratio=dynamic(ear)
    assert np.isnan(p[:59]).all() and abs(p[140]-max(.15,ear[81:141].mean()-2*ear[81:141].std()))<1.e-7
    assert abs(ratio[140]-5/60*100)<1.e-6
    assert np.nanmin(dynamic(np.full(90,.10))[0])==.15
    eye=Eye()
    for i in range(300):pct,flag=eye.step(i/30,.3)
    assert pct==0 and flag==0
    for i in range(300,360):pct,flag=eye.step(i/30,.09)
    assert flag==1 and 48<=pct<=52
    return dict(sinusoid_not_ppg=results,constant_color_abstains=True,formula_floor=.15,
                five_closed_of_sixty=ratio[140],p80_proxy_two_seconds_of_four=pct)

def clock_check():
    def row(t,visible=True,rgb=False):
        return np.array([t,.30,.07,4.,1.,*( [144.,115.+np.sin(2*np.pi*1.2*t),91.]
                                             if rgb else [np.nan]*3),13000.,.25,12.]) if visible else np.array([t]+[np.nan]*10)
    pipeline=Timeline()
    ring=Windows()
    used=[]
    for i in range(0,60*24+1):
        values,meta,ticks=pipeline.advance(row(i/24,i not in (500,501)))
        assert len(values)==10
        if i in (500,501):assert np.isnan(values[:5]).all()
        for tick in ticks:
            assert tick[3]<=tick[0]/FS+1e-8
            ring.append(tick)
            used.append(tick[3])
    x,q=ring.view(),ring.reliability()
    assert len(used)==900 and quality(x)=='有效' and np.isnan(x[:,5:]).all()
    assert not np.any(q[:,5:])
    for t in (60,59,float('nan')):
        try:pipeline.advance(row(t))
        except ValueError:pass
        else:raise AssertionError('invalid clock accepted')
    v,_,ticks=pipeline.advance(row(65.))
    for tick in ticks:ring.append(tick)
    assert len(ring.data)<2 and quality(ring.view())!='有效'
    both=Timeline()
    for i in range(451):
        a,_,_=both.advance(row(i/30,rgb=True))
    assert np.isfinite(a[5])
    for i in range(451,481):b,_,_=both.advance(row(i/30))
    assert np.isfinite(b[:5]).all()and not np.isfinite(b[5:]).any() and both.state.segment==0
    c,_,_=both.advance(row(481/30,rgb=True))
    assert np.isnan(c[5])
    return dict(causal_ticks=len(used),window=quality(x),gap_size=len(ring.data),
                rgb_reset_only=True,duplicate_rejected=True)

def preprocess_check():
    rng=np.random.default_rng(72)
    x=rng.normal(size=(4,900,10)).astype(np.float32)
    x[...,0]=.27+.03*x[...,0]
    q=np.ones_like(x)
    x[0,:,5:]=np.nan
    x[:,86:89]=np.nan
    q[0,:,5:]=0.
    cfg=Settings(block=15)
    z=reduce_window(x,q,cfg)
    scale=fit_scale(z[0][1:],cfg)
    y,r,w=transform(z,scale,cfg)
    assert torch.isfinite(y).all() and (r[0]>0).all() and not w[0,:,5:].any()
    assert not y[0,:,5:].any()
    yp,rp,_=transform(z,scale,cfg,'pulse')
    yb,rb,_=transform(z,scale,cfg,'behavior')
    assert not rp[0].any() and not yp[:,:,:5].any() and not yb[:,:,5:].any()
    x0=x[0].copy()
    x[0]=1.e4
    x[0,:,0]=.30
    z2=reduce_window(x,q,cfg)
    scale2=fit_scale(z2[0][1:],cfg)
    torch.testing.assert_close(scale,scale2,atol=0.,rtol=0.)
    np.testing.assert_allclose(z[0][1:],z2[0][1:],equal_nan=True)
    return dict(no_missing_as_measurements=True,scale_unchanged=True,control_masks=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--tech',type=Path)
    ap.add_argument('--dest',type=Path,default=ROOT/'checks'/'math.json')
    opt=ap.parse_args()
    torch.set_num_threads(1)
    report=dict(version=signature(),runtime=str(torch.__version__))
    if opt.tech:report['legacy']=source_review(opt.tech)
    for fn in [attention_check,temporal_check,snapshot_check,geometry_check,signal_check,clock_check,preprocess_check]:
        s=fn()
        report[fn.__name__]=s
        print('PASS',fn.__name__,s,flush=True)
    report['success']=True
    save(opt.dest,report)
if __name__=='__main__':main()
