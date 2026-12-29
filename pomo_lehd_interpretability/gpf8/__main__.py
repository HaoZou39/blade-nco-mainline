"""Independent restartable V8 queue. All scientific decisions come from separate modules."""
from .base import *
def progress(**kw):
    kw.pop('utc',None)
    cap=shutil.disk_usage(Z/'cache');local=shutil.disk_usage(Z)
    z=dict(start=START,utc=now(),elapsed=time.time()-START,remaining=DEAD-time.time(),pid=os.getpid(),unit=os.getenv('GPF_UNIT'),rss_free_cache_gib=cap.free/2**30,local_free_gib=local.free/2**30,**kw)
    save('status.json',z,pretty=True)
    assert cap.free>max(.2*cap.total,30*2**30) and local.free>max(30*2**30,900*2**30) and time.time()<DEAD
def execute(name,tasks):
    lock=(Z/'logs/queue.lck').open('ab');fcntl.flock(lock,fcntl.LOCK_EX)
    if (Z/'cache').is_symlink() and not (Z/'cache').exists():
        assert os.readlink(Z/'cache')=='/dev/shm/gpf8-1798537839'
        Path(os.readlink(Z/'cache')).mkdir(mode=0o700,exist_ok=True)
    if name in ('run','resume','verify'):
        from .formal import validate
        validate()
    if name=='pairdev':assert (Z/'logs/ok/resources_cal.json').is_file()
    if name=='expand':assert (Z/'logs/ok/continuations_cal.json').is_file()
    tasks=[t.split() for t in tasks]
    save(f'logs/{name}.plan.json',tasks);total=len(tasks)
    for i,cmd in enumerate(tasks):
        module,*args=cmd;key='_'.join(cmd);log=Z/f'logs/{key}.log';done=Z/f'logs/ok/{key}.json'
        if done.is_file():continue
        if name in ('run','resume','verify'):
            from .formal import hashes
            lock0=read('design_lock.json')['code']
            for q in sorted((Z/'changes').glob('*.json')):lock0=read(q)['after']
            assert lock0==hashes()
        st=time.time();fail=Z/f'logs/error/{key}.json'
        for trial in range(read(fail)['attempt'] if fail.is_file() else 0,3):
            args0=[sys.executable,'-B','-u','-m',__package__+'.'+module,*args]
            state=dict(schedule=name,task=key,step=i,total=total,started=st,attempt=trial+1)
            progress(**state)
            with log.open('ab') as g:
                proc=subprocess.Popen(args0,stdout=g,stderr=g,env=dict(os.environ,TASK=key))
                while True:
                    try:code=proc.wait(60);break
                    except subprocess.TimeoutExpired:progress(**state,child=proc.pid)
            state.update(rc=code,wall=time.time()-st,log=log.name,utc=now(),sha=digest(SRC/(module+'.py')))
            if code==0:
                save(done,state);break
            save(fail,state);progress(**state,failed=True)
            if trial<2:time.sleep(5)
        if not done.exists():raise RuntimeError(key)
    progress(schedule=name,phase_done=True,step=total,total=total)
def plan(sets,modules):
    return [m+' '+t for t in sets for m in modules.split()]
if __name__=='__main__':
    command=sys.argv[1];core='panels net challenge lines resources'
    if command=='status':print(read('status.json'))
    elif command=='preflight':execute(command,['tests','preflight'])
    elif command in ['pilot','develop','initial']:
        execute(command,plan({'pilot':['pilot'],'develop':['dev','cal'],'initial':['pilot','dev','cal']}[command],core))
    else:
        from .schedule import dispatch
        dispatch(command,execute,plan)
