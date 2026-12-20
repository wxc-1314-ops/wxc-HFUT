"""Streaming cache builder: only verified, complete UTA videos and explicit UTA labels."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import time,sys,traceback,argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from vision import cache
def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('data',type=Path)
    arg.add_argument('out',type=Path)
    arg.add_argument('--workers',type=int,default=2)
    arg.add_argument('--watch',type=int,default=0,help='Exit after N idle seconds without new clips')
    arg.add_argument('--reuse',type=Path)
    a=arg.parse_args()
    done=set()
    pool={}
    timer=time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        while True:
            if not a.data.is_dir():raise FileNotFoundError(a.data)
            for p in sorted(a.data.rglob('*.*'),key=lambda f:f.name):
                if p.stem not in ('0','5','10','10_1','10_2') or p.suffix.lower() not in ('.mp4','.mov','.avi','.m4v','.mkv') or not p.parent.name.isdigit():continue
                target=a.out/f'{int(p.parent.name):02}_{p.stem}.npz'
                if target in done or target.exists():continue
                if a.reuse and (a.reuse/target.name).exists():
                    from vision import cv2,Mesh,np
                    import shutil
                    src=a.reuse/target.name
                    cap=cv2.VideoCapture(str(p))
                    mesh=Mesh()
                    for i in range(60):
                        ok,img=cap.read()
                        if not ok:break
                        mesh.observe(img,i)
                        if mesh.angle is not None:break
                    cap.release()
                    mesh.close()
                    before=int(np.load(src)['angle'])
                    print('orientation',target.name,before,mesh.angle,flush=True)
                    if before==mesh.angle:
                        a.out.mkdir(exist_ok=True,parents=True)
                        tmp=target.with_suffix('.copy.npz')
                        shutil.copyfile(src,tmp)
                        tmp.replace(target)
                        continue
                if a.reuse and not (a.reuse/target.name).exists() and a.watch:continue
                print('queue',p,flush=True)
                done.add(target)
                pool[ex.submit(cache,p,target)]=p
            if pool:
                ready,_=wait(pool,timeout=8,return_when=FIRST_COMPLETED)
                for f in ready:
                    p=pool.pop(f)
                    try:f.result()
                    except Exception:traceback.print_exc()
                timer=time.time()
            elif time.time()-timer>=a.watch:break
            else:time.sleep(4)
if __name__=='__main__':main()
