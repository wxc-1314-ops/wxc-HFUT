"""Build verified read-only UTA caches. Any failed clip makes the command fail."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
os.environ.setdefault('OPENCV_FFMPEG_THREADS','2')
os.environ.setdefault('GLOG_minloglevel','2')
from pathlib import Path
import time, traceback, argparse, json
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from vision import cache, fingerprint

def read_index(folder):
    if folder is None:
        return None
    index = {}
    for p in sorted(folder.glob('index*.json')):
        for row in json.loads(p.read_text('utf-8')):
            index[row['path'].lower()] = row
    if not index:
        raise ValueError('No reference index*.json in '+str(folder))
    return index

def discover(root,index=None):
    if not root.is_dir(): raise FileNotFoundError(root)
    videos={}
    for p in sorted(root.rglob('*'), key=lambda f: str(f).lower()):
        if p.suffix.lower() not in ('.mp4','.mov','.avi','.m4v','.mkv') or not p.parent.name.isdigit():
            continue
        if p.stem not in ('0','5','10','10_1','10_2'):continue
        row=index['/'.join(p.parts[-3:]).lower()] if index is not None else {}
        key=f'{int(p.parent.name):02}_{p.stem}'
        if key in videos:
            first=videos[key][0]
            if first.stat().st_size!=p.stat().st_size or fingerprint(first)!=fingerprint(p):
                raise ValueError('Conflicting copies for '+key)
            continue
        stat=p.stat()
        videos[key]=(p,row,(stat.st_size,stat.st_mtime_ns))
    return videos

def confirm_source(path,stat,ref,digest,crc,original,rehash=False):
    """Revalidate copied files without invalidating content-identical feature caches."""
    if ref and (original[0],crc)!=(ref['size'],ref['crc']):raise ValueError('索引不符')
    if path is None:return
    if not stat or stat[0]!=original[0]:raise ValueError('视频大小已变动')
    if rehash or stat!=original:
        if fingerprint(path)!=(digest,crc):raise ValueError('视频内容与缓存不符')
    actual=path.stat()
    if (actual.st_size,actual.st_mtime_ns)!=stat:raise ValueError('检查期间文件发生变化')


def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('data',type=Path)
    arg.add_argument('out',type=Path)
    arg.add_argument('--workers',type=int,default=2)
    arg.add_argument('--watch',type=int,default=0,help='Exit after N idle seconds without new clips')
    arg.add_argument('--index',type=Path,help='Folder containing reference archive indexes (size + CRC)')
    arg.add_argument('--skip-verified',action='store_true',help='Fast resume only for trusted unchanged files, using prior CRC and stat')
    a=arg.parse_args()
    index=read_index(a.index)
    done, errors, pool={}, {}, {}
    timer=0
    with ProcessPoolExecutor(a.workers) as ex:
        while True:
            videos=discover(a.data,index)
            for key,(p,row,stat) in sorted(videos.items(),key=lambda pair:((a.out/(pair[0]+'.npz')).exists(),pair[1][2][0])):
                if len(pool)>=a.workers:break
                if key in pool.values() or done.get(key)==stat:continue
                target=a.out/(key+'.npz')
                done[key]=stat
                if a.skip_verified and row and target.exists():
                    from vision import np,extraction_id
                    try:
                        with np.load(target,allow_pickle=False) as d:
                            if (int(d['size']),int(d['mtime']))==stat and int(d['crc'])==row['crc'] and str(d['extraction'])==extraction_id() and len(d['raw']):
                                continue
                    except Exception:pass
                print('extract',key,p,flush=True)
                pool[ex.submit(cache,p,target,expected_crc=row.get('crc'),expected_size=row.get('size'))]=key
            if pool:
                ready,_=wait(pool,timeout=15,return_when=FIRST_COMPLETED)
                for f in ready:
                    key=pool.pop(f)
                    try:
                        f.result()
                        errors.pop(key,None)
                    except Exception as exc:
                        traceback.print_exc()
                        errors[key]=str(exc)
                timer=time.monotonic()
            elif not a.watch or (timer and time.monotonic()-timer>=a.watch):break
            else:
                timer=timer or time.monotonic()
                time.sleep(5)
    if errors: raise RuntimeError(f'Failed clips: {errors}')
    if not videos:raise ValueError('No complete UTA videos')
    print('verified',len(videos),'clips',len({k.split('_')[0] for k in videos}),'people',flush=True)
if __name__=='__main__':main()
