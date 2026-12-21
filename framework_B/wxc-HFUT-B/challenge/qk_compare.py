"""Replay a fixed optional QK model and compute post-hoc, non-independent controls.
Writes only run/studies/.../qk. Offline, no sensors or new media required.
"""
from pathlib import Path
import argparse
import torch
from qk_release import CK,META,verify,run
from study import lock_check,cohort
from features import raw_id
from train import save,load
from probe import run as inspect_time

def check(folder):
    lock_check()
    verify()
    run(folder,False)
    source=folder/'qk'/'retrospective.json'
    paths={f.name:raw_id(f) for f in [CK,META,source]}
    report,rows=inspect_time(cohort(folder),CK)
    compare={t['key']:t for t in load(source)['rows']}
    old=load(folder/'temporal_detail.json')
    assert len(compare)==len(rows) and [v['key']for v in old]==[v['key']for v in rows]
    max_error=0.
    for z,r in zip(rows,old):
        key=z['key']
        err=max(abs(float(z['score'])-v)for v in (compare[key]['p'],compare[key]['inspect']['p']))
        assert err<1.e-6 and (z['score']>=compare[key]['threshold'])==bool(compare[key]['decision']),(key,err,z['score'],compare[key]['p'])
        max_error=max(max_error,err)
        assert max(abs(z['query']-r['query']))<1.e-7
        for a in ('no_qk','no_prior','last','pre','reverse'):
            z['effects'][a]=compare[key]['inspect']['scores'][a]
    report['max_repeat_error']=max_error
    assert paths=={f.name:raw_id(f) for f in [CK,META,source]}
    save(folder/'qk'/'time.json',dict(report=report,rows=rows,source=paths,script=raw_id(Path(__file__))))
    print('PASS QK temporal records',len(rows),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--cv',action='store_true')
    opts=parser.parse_args()
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    path=opts.study.resolve()
    check(path)
    if opts.cv:run(path,True)
