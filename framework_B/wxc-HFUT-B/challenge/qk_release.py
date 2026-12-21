"""Create and verify an optional B research model without touching frozen evidence.
Run fit before any retrospective tests. Evaluation never writes into the model directory.
"""
from pathlib import Path
import argparse
from dataclasses import asdict,replace
import numpy as np
import torch
from torch.nn import functional as F
from study import settings,lock_check,model_ref,cohort,BASE,ROOT,LOCK
from features import raw_id
from model import reduce_window,transform,fit_scale,Fatigue,signature,Predictor
from dataset import read,manifest,balance,splits
from train import reset,predict,record,overview,save,load
from qk_train import DIR,choose_net,plan,signature as dev_sig
from attention_factors import inspect,summarize

OUT=ROOT/'models/qk'
RULE=BASE/'wxc-HFUT-B/docs/点积实验版约定.md'
NAME='plain_rate'
TAG='B_QK_18_s2026_e10_pure'
CK=OUT/'fusion.pt'
META=OUT/'selected.json'
def recipe():
    rec,_=settings()
    rec=replace(rec,settings=replace(rec.settings,events=0.))
    assert rec.seed==2026 and rec.epochs==10 and rec.settings.temp==1.
    return rec
def fit(d,pre,tr,rec,fold):
    assert rec.mode=='fusion'
    seed=rec.seed+fold
    reset(seed);torch.use_deterministic_algorithms(True)
    scale=fit_scale(pre[0][tr],rec.settings)
    x,r,_=transform(pre,scale,rec.settings)
    assert (r>0).any(-1).all()
    xx,rr=x[tr],r[tr]
    y=torch.as_tensor(d.y[tr],dtype=torch.float32)
    weight=torch.from_numpy(balance(d,tr))
    net=Fatigue(rec.settings)
    qk,opt=choose_net(net,NAME)
    assert len(qk)==4 and opt.param_groups[1]['weight_decay']==0 and opt.param_groups[1]['lr']==.003
    rng=torch.Generator().manual_seed(seed)
    history=[]
    for _ in range(rec.epochs):
        net.train()
        losses=0.
        for ix in torch.randperm(len(xx),generator=rng).split(rec.batch):
            m=torch.rand((len(ix),1,10),generator=rng)>=rec.noise
            m[:,:,[0,2]]=True
            opt.zero_grad(set_to_none=True)
            score=net(xx[ix]*m,rr[ix])
            loss=F.binary_cross_entropy_with_logits(score,y[ix],weight=weight[ix])
            if not torch.isfinite(loss):raise ArithmeticError('loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
            opt.step()
            losses+=loss.item()*len(ix)
        history.append(losses/len(tr))
    return net.eval(),scale,history,x,r

def reproduce(rec):
    s=load(DIR/'summary.json')
    assert s['sig']==dev_sig()
    d=read(manifest('original53'))
    pre=reduce_window(d.x,d.q,rec.settings)
    f,tr,te=plan(d)[0]
    net,scale,history,_,_=fit(d,pre,tr,rec,f)
    path=DIR/NAME/str(rec.seed)/('fold%02d'%f)
    earlier=load(path.with_suffix('.json'))
    trained=path.with_name(path.name+'_10.pt')
    assert earlier['eval']['10']['sha']==raw_id(trained)
    assert set(d.ids[tr])==set(earlier['meta']['split']['train']) and not set(d.ids[tr])&set(d.ids[te])
    assert earlier['meta']['files']==d.fingerprints
    ck=torch.load(trained,weights_only=True,map_location='cpu')
    assert torch.equal(ck['scale'],scale)
    assert all(torch.equal(v,ck['weights'][k]) for k,v in net.state_dict().items())
    assert [a['loss']for a in earlier['history'][:10]]==history
    print('PASS reproduced identical development tensors',flush=True)
    return raw_id(trained)
def stamp():
    return dict(rule=raw_id(RULE),trainer=raw_id(Path(__file__)),dev=raw_id(DIR/'summary.json'),
        lock=raw_id(LOCK),signature=dev_sig(),first=raw_id(ROOT/'studies/usb69/sources.json'),
        origins=raw_id(BASE/'index/train18.txt'),recipe=asdict(recipe()),lr_qk=.003,decay_qk=0.)
def verify():
    meta=load(META)
    assert meta['protocol']==stamp() and raw_id(CK)==meta['sha256']
    state,net=model_ref(CK)
    assert state['tag']==TAG and state['role']=='qk_research'and not state['validation_ok']
    assert state['settings']==asdict(recipe().settings)and state['threshold']==.5
    assert len(set(state['train']))==18 and len(set(state['sha_video']))==54
    return meta
def create():
    if META.exists()or CK.exists():
        print('Existing QK',verify()['sha256'])
        return
    rec=recipe()
    proof=reproduce(rec)
    d=read(manifest('train18'))
    assert len(set(d.ids))==18 and len(d.inventory)==54
    pre=reduce_window(d.x,d.q,rec.settings)
    net,scale,history,x,r=fit(d,pre,np.arange(len(d.y)),rec,0)
    probe=predict(net,x,r)
    pack=dict(**signature(),weights=net.state_dict(),settings=asdict(rec.settings),mode=rec.mode,
         seed=rec.seed,epoch=rec.epochs,threshold=.5,scale=scale,train=sorted(map(int,set(d.ids))),
         sha_video=[q[-1] for q in d.inventory],role='qk_research',policy='fixed',tag=TAG,
         validation_ok=False,note='B · 点积实验版 · 18 人训练 · 仅研究')
    OUT.mkdir(parents=True,exist_ok=True)
    part=OUT/'verified.part'
    torch.save(pack,part)
    loaded=Predictor(part)
    assert torch.equal(scale,loaded.scale)
    assert all(torch.equal(v,loaded.net.state_dict()[k]) for k,v in net.state_dict().items())
    replay=predict(loaded.net,x,r)
    delta=float(abs(probe-replay).max())
    assert delta<1.e-6 and np.array_equal(probe>=.5,replay>=.5)
    meta=dict(protocol=stamp(),sha256=raw_id(part),development_match=proof,inputs=d.fingerprints,train=pack['train'],
              tag=TAG,count=len(d.y),history=history,reload=delta,
              seen_for_analysis=sorted({int(a.split('_')[0])for a in load(ROOT/'studies/usb69/sources.json')['unseen']}))
    part.replace(CK)
    save(META,meta)
    print('QK frozen',verify()['sha256'],len(d.y),delta)

@torch.inference_mode()
def evaluate(d,indices,fold,x,r,net):
    test=x[indices];avail=r[indices];items=[]
    for a,b in zip(test.split(32),avail.split(32)):items+=inspect(a,b,net)
    p=predict(net,test,avail)
    records=record(d,indices,p,.5,fold)
    for row,v in zip(records,items,strict=True):
        assert abs(row['p']-v['p'])<1.e-6
        v['recorded']=row['p']
        row['inspect']=v
    return records

def pool(rows,original):
    key=lambda r:(r['fold'],r['person'],r['key'],r['level'],r['truth'])
    assert sorted(map(key,rows))==sorted(map(key,original))
    assert len(set(r['key']for r in rows))==len(rows)
    a={r['key']:r['decision'] for r in original}
    extra=[r for r in rows if r['decision']!=a[r['key']]]
    corrected=sum(r['decision']==r['truth'] for r in extra)
    return dict(metrics=overview(rows),default=overview(original),changed=len(extra),corrected=corrected,
                worse=len(extra)-corrected,mech=summarize([r['inspect']for r in rows]))

def run(folder,cv):
    fixed=verify()
    rec=recipe()
    root=folder/'qk';root.mkdir(parents=True,exist_ok=True)
    output=root/('cv.json'if cv else 'retrospective.json')
    d=cohort(folder,cv)
    if cv:
        src=folder/'cv/b/main/out_of_fold.json'
        original=load(src)['rows']
    else:
        src=folder/'b.json'
        original=load(src)['results']['main/2026']
    meta=dict(inputs=d.fingerprints,release=raw_id(META),weights=fixed['sha256'],ref=raw_id(src))
    if output.is_file():
        records=load(output);assert records['meta']==meta
        for item in records['folds']:assert raw_id(root/item['path'])==item['sha256']
        print('existing results',output)
        return
    prep=reduce_window(d.x,d.q,rec.settings)
    groups=[];pred=[];cases={}
    if cv:
        for fold,a,b,c in splits(d,'official_subset'):
            tr=np.flatnonzero(np.isin(d.ids,np.r_[a,b]));te=np.flatnonzero(np.isin(d.ids,c))
            assert not set(d.ids[tr])&set(d.ids[te]) and len(tr)+len(te)==len(d.y)
            net,scale,loss,x,r=fit(d,prep,tr,rec,fold)
            info=dict(fold=fold,train=np.unique(d.ids[tr]).tolist(),test=np.unique(d.ids[te]).tolist())
            path=root/f'fold{fold:02d}.pt';tmp=path.with_suffix('.tmp')
            torch.save(dict(weights=net.state_dict(),scale=scale,role='qk_cv',**info),tmp)
            tmp.replace(path)
            w=torch.load(path,map_location='cpu',weights_only=True)
            re=Fatigue(rec.settings).eval();re.load_state_dict(w['weights'])
            assert w['train']==info['train'] and w['test']==info['test']
            assert torch.equal(w['scale'],scale)and all(torch.equal(v,w['weights'][k]) for k,v in net.state_dict().items())
            groups.append(dict(**info,sha256=raw_id(path),path=path.name,loss=loss))
            pred.extend(evaluate(d,te,fold,x,r,re))
            print('verified fold',fold,'test',info['test'],flush=True)
    else:
        state,net=model_ref(CK)
        assert not set(state['train'])&set(d.ids) and not set(state['sha_video'])&{z[-1]for z in d.inventory}
        x,r,_=transform(prep,state['scale'],rec.settings)
        assert (r>0).any(-1).all()
        pred=evaluate(d,np.arange(len(d.y)),0,x,r,net)
        for key in ('seen','new'):
            allowed={i for i in set(d.ids)if (i in fixed['seen_for_analysis'])==(key=='seen')}
            if not allowed:continue
            filt=lambda rows:[t for t in rows if t['person']in allowed]
            a=filt(pred)
            if len({r['truth']for r in a})>=2:cases[key]=pool(a,filt(original))
    results=pool(pred,original)
    save(output,dict(meta=meta,rows=pred,folds=groups,summary=results,subsets=cases))
    print('PASS',output,len(pred),'BA',results['metrics']['balanced'],'vs',results['default']['balanced'],
            'QK',results['mech']['changes']['no_qk']['absolute']['mean'],flush=True)
    assert raw_id(META)==meta['release']and verify()==fixed
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['fit','verify','review','cv'])
    p.add_argument('--study',type=Path)
    args=p.parse_args()
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    lock_check()
    if args.mode=='fit':create()
    elif args.mode=='verify':print('PASS',verify()['sha256'])
    else:
        if args.study is None:p.error('supply --study')
        run(args.study.resolve(),args.mode=='cv')
