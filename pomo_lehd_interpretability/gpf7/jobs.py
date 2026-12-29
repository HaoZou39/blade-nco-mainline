from .base import *
import resource
def output(tag,stage,i):
    return R/tag/stage/(str(i)+'.json.gz')
def task(args):
    tag,key,idx=args
    f=output(tag,key,idx)
    if f.exists():return None
    from . import oracle
    oracle.clear()
    t=time.time()
    try:
        check(tag)
        rec=work(idx)
        rec.update(wall=time.time()-t,peak_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,code=code,**oracle.trace())
        save(f,rec)
        return rec['wall'],f.stat().st_size,rec['peak_kb'],rec['calls']
    except Exception as exc:
        err=dict(tag=tag,task=key,i=idx,err=traceback.format_exc(),when=now())
        save('logs/failures/'+tag+'_'+key+'_'+str(idx)+'.json',err)
        return err
def batch(tag,key,func,ids,workers=CPU):
    global work,code
    check(tag);work=func
    code=sha(b''.join(f.read_bytes() for f in sorted(SRC.glob('*.py'))))
    ids=list(ids);jobs=[(tag,key,i) for i in ids if not output(tag,key,i).exists()]
    if not jobs:return
    timer=time.time()
    progress=[];errors=[]
    with mp.get_context('fork').Pool(min(workers,len(jobs)),maxtasksperchild=100) as pool:
        for r in pool.imap_unordered(task,jobs):
            if isinstance(r,dict):
                errors.append(r)
                if len(errors)==1:print(r,flush=True)
                if len(errors)>=max(4,len(ids)//40):break
            elif r:progress.append(r)
            if len(progress)%64==0:save(f'logs/{tag}_{key}.json',dict(done=len(progress),total=len(jobs),elapsed=time.time()-timer,errors=len(errors)))
    summary=dict(tag=tag,stage=key,seconds=time.time()-timer,n=len(ids),new=len(progress),errors=len(errors))
    if progress:
        summary.update(mean=np.mean([r[0] for r in progress]),bytes=sum(r[1] for r in progress),peak_kb=max(r[2] for r in progress),calls={k:sum(r[3].get(k,0) for r in progress) for k in ['CC','HK','reuse']})
    save(f'logs/{tag}_{key}.json',summary);print(summary,flush=True)
    if errors:raise RuntimeError(errors[0]['err'])
    assert all(output(tag,key,i).exists() for i in ids)
