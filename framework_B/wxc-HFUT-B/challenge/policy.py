"""Calibrate a fixed B model using scores on its training people only."""
import numpy as np
from dataset import balance

def choices(probs,weights):
    p=np.asarray(probs,dtype=float)
    w=np.asarray(weights,dtype=float)
    if len(p)!=len(w) or p.ndim!=1 or not np.isfinite(p).all() or not (w>0).all():
        raise ValueError('无效的训练分数')
    rank=np.argsort(p,kind='stable')
    vals=p[rank]
    mass=(np.cumsum(w[rank])-w[rank]/2)/w.sum()
    cuts={'fixed':.5}
    # The equal-class weighted median gives the empirical point where average
    # class sensitivities cross, up to ties. Tuning choices are evaluated only on
    # the development cohort, never inferred from a test person's scores.
    for j in (45,50,55,60):
        cuts['training_q'+str(j)]=float(np.clip(np.interp(j/100.,mass,vals),.01,.99))
    return cuts

def calibrate(data,idx,scores,policy):
    return choices(scores,balance(data,idx))[policy]
