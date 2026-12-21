"""Reproduce a local research checkpoint from cached training inputs.

Nothing is enrolled from results, test windows, live devices or the network.
New copies are isolated from the frozen originals and never auto-activated.
"""
import argparse
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import sys,time
import numpy as np
import torch
from dataset import read, manifest, identifier
from features import ROOT,raw_id
from study import lock_check,settings,model_ref,LOCK
from model import reduce_window,transform,signature
from train import load,save,predict,fit

NAMES={'active':'独立测试版','qk':'点积实验版','paper':'论文校正版'}
DIR={'active':'active','qk':'qk','paper':'paper_pose'}
THREADS={'active':2,'paper':1,'qk':1}

def check_role(mode):
    p=ROOT/'models'/DIR[mode]/'fusion.pt'
    m=p.with_name('selected.json')
    if not m.is_file():raise FileNotFoundError('尚未生成此模型。请先用独立测试版。')
    selected=load(m)
    assert raw_id(p)==selected['sha256']
    if mode=='active':
        assert selected['sha256']==raw_id(ROOT/'frozen/2026/main.pt')
        expected=load(ROOT/'frozen/2026/main.json')['loss']
    elif mode=='qk':
        import qk_release
        qk_release.verify()
        expected=selected['history']
    else:
        import brow_train
        brow_train.verified()
        expected=selected['models']['paper']['history']
    return p,selected['sha256'],expected

def train_copy(mode,threads):
    assert mode in NAMES
    t0=time.monotonic()
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    print('正在核验封存清单与训练来源。',flush=True)
    prior=raw_id(LOCK)
    lock_check()
    official,digest,expected=check_role(mode)
    files=manifest('train18')
    test_people=set(identifier(p)[0]for p in manifest('unseen19'))
    if mode=='paper':
        import brow_train
        data=brow_train.inputs([p.stem for p in files])
    else:data=read(files)
    people=sorted(set(map(int,data.ids)))
    assert len(people)==18 and not set(people)&test_people
    assert len(files)==len(data.inventory)==54
    if mode=='active':
        rec,policy=settings()
        assert policy=='fixed'
    else:
        import qk_release
        rec=qk_release.recipe()
    assert rec.seed==2026 and rec.epochs==10 and rec.mode=='fusion' and rec.settings.readout=='step'
    print(f'{NAMES[mode]}   18 人，54 段，{len(data.y)} 个训练窗。单向 LSTM 128，4 头注意力。',flush=True)
    print(f'从随机种子 {rec.seed} 初始化。开始 {rec.epochs} 轮训练，仅使用本地缓存。',flush=True)
    ix=np.arange(len(data.y))
    reduced=reduce_window(data.x,data.q,rec.settings,rec.mode)
    if mode=='active':
        def tick(i,net,scale):
            print('  训练进度  %2d / %d'%(i,rec.epochs),flush=True)
        net,scale,loss,_=fit(data,reduced,ix,rec,fold=0,save_epoch=tick)
        x,r,_=transform(reduced,scale,rec.settings,rec.mode)
    else:net,scale,loss,x,r=qk_release.fit(data,reduced,ix,rec,0)
    assert (r>0).any(1).all()
    trained=predict(net,x,r)
    state,reference=model_ref(official)
    videos=[a[-1]for a in data.inventory]
    assert state['settings']==asdict(rec.settings) and state['train']==people
    assert state['threshold']==.5 and state['epoch']==rec.epochs and sorted(state['sha_video'])==sorted(videos)
    assert torch.equal(scale,state['scale'])
    compare=predict(reference,x,r)
    diff=float(abs(trained-compare).max())
    delta={k:float((v-state['weights'][k]).abs().max())for k,v in net.state_dict().items()}
    assert len(loss)==len(expected)==10 and np.isfinite(loss).all()
    gap=float(np.max(np.abs(np.array(loss)-np.array(expected))))
    exact=gap==0 and max(delta.values())==0 and diff==0
    root=ROOT/'reproductions'/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+mode)
    root.mkdir(parents=True,exist_ok=False)
    tmp=root/'local.tmp'
    target=root/'local.pt'
    payload=dict(**signature(),settings=asdict(rec.settings),weights=net.state_dict(),scale=scale,
             seed=rec.seed,mode=rec.mode,epoch=rec.epochs,threshold=.5,train=people,sha_video=videos,
             role='offline_reproduction',policy='fixed',tag='reproduction_'+mode,validation_ok=False,
             note='离线复算副本，未替换研究台权重')
    if mode=='paper':
        import brow
        payload['pose_sha']=brow.version()
        assert payload['pose_sha']==state['pose_sha']
    torch.save(payload,tmp)
    check,restored=model_ref(tmp)
    assert all(torch.equal(v,check['weights'][k])for k,v in net.state_dict().items())
    assert torch.equal(check['scale'],scale)
    reload_error=float(np.max(np.abs(predict(restored,x,r)-trained)))
    assert reload_error==0 and raw_id(official)==digest and raw_id(LOCK)==prior
    tmp.rename(target)
    facts=dict(mode=mode,seed=rec.seed,epochs=rec.epochs,threads=threads,torch=str(torch.__version__),
       official=digest,produced=raw_id(target),role='offline_reproduction',training_files=len(files),
       n=len(data.y),ids=people,source=data.fingerprints,recipe=asdict(rec),loss=loss,
       reference_loss=expected,weight_error=delta,loss_error=gap,score_error=diff,
       disagreements=int(np.sum((trained>=.5)!=(compare>=.5))),reload_error=reload_error,
       strict_match=exact,seconds=time.monotonic()-t0)
    save(root/'复训核对.json',facts)
    msg='逐项完全相同' if exact else '存在数值差异，请核对运行环境和线程数'
    print('  轮        本次损失        原始损失')
    for j,(a,b)in enumerate(zip(loss,expected,strict=True),1):print('  %2d       %.8f      %.8f'%(j,a,b))
    print('  权重张量最大差 %.4g    训练窗分数最大差 %.4g    回读最大差 %.4g'%(max(delta.values()),diff,reload_error))
    print('  比较结果    '+msg)
    print('  输出路径   ',root)
    print('复算只验证同一训练能否重现，不测新人的准确率。原研究台和封存模型保持不变。')
    return facts
if __name__=='__main__':
    if not __debug__:raise SystemExit('请保留 Python 断言')
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=list(NAMES),default='active')
    p.add_argument('--threads',type=int,choices=[1,2])
    opt=p.parse_args()
    result=train_copy(opt.mode,opt.threads or THREADS[opt.mode])
    if not result['strict_match']:sys.exit(2)
