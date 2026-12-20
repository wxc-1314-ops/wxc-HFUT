"""Paired CPU microbenchmark of the final readout. Excludes LSTM and preprocessing."""
import json
from time import perf_counter
import numpy as np
import torch
from features import ROOT
from model import Attention
from report import workbook

@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    layer=Attention().eval()
    x=torch.randn(1,900,64)
    a=layer(x,True)
    b=layer(x)
    err=float((a-b).abs().max())
    assert err<1e-5
    for _ in range(5):layer(x,True);layer(x)
    times=[]
    for i in range(40):
        values={}
        for k in [0,1] if i%2==0 else [1,0]:
            start=perf_counter()
            layer(x,full=bool(k))
            values[k]=(perf_counter()-start)*1000
        times.append([i+1,values[1],values[0]])
    data=np.array(times)[:,1:]
    full,last=np.median(data,axis=0)
    r=dict(threads=torch.get_num_threads(),shape=list(x.shape),repeats=len(times),
           max_difference=err,full_median_ms=full,last_median_ms=last,
           ratio_of_medians=full/last)
    (ROOT/'evidence/attention.json').write_text(json.dumps(r,indent=2))
    workbook(ROOT/'evidence/attention.xlsx',[('交替计时',['轮次','原全量 ms','仅末步 ms'],times),
                                           ('口径',['字段','值'],[[k,str(v)] for k,v in r.items()])])
    print(r)
if __name__=='__main__':main()
