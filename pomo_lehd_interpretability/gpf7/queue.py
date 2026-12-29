import os, subprocess, sys, fcntl, time, traceback, shutil, signal
from .base import *
from .intake import run as verify
def run(phase):
    verify()
    lane='challenge_lane/' if phase in ('pairdev','devplus') else ''
    (Z/lane).mkdir(exist_ok=True)
    lock=(Z/lane/'queue.lck').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    args=phase.split(',')
    stages=[]
    for tag in args:
        if tag=='devplus':
            for part in ['dev','cal']:
                stages+=[a+' '+part for a in ['shared','extra','supplement','ledger','discovery','statistics']]
            stages.append('repair cal')
        elif tag=='pairdev':
            for part in ('dev','cal'):
                stages+=[k+' '+part for k in ['challenge','design_pairs','behavior','internal']]
        elif tag=='early':
            stages+=['lines pilot','panels dev','net dev','panels cal','net cal','lines dev','lines cal','resources pilot','resources dev','resources cal']
        elif tag in ('pilot','dev','cal','confirm','replica','ood'):
            check(tag)
            if tag in ['confirm','replica','ood']:
                lockspec=read('design_lock.json')
                for name,h in lockspec['prior'].items():assert digest(Z/name)==h,name
                for name,h in lockspec['implementation'].items():
                    if (Z/'logs/repairs.jsonl').exists():
                        for line in (Z/'logs/repairs.jsonl').read_text().splitlines():
                            delta=json.loads(line)
                            if delta['file']==name:
                                assert h==delta['prior'];h=delta['new']
                    assert digest(SRC/name)==h,name
            stages+=[k+' '+tag for k in ('panels','net','lines','resources','challenge','design_pairs','behavior','internal','shared','extra','supplement','ledger','probing','discovery','repair','bstudy','statistics','extensions','audit')]
        else:stages.append(tag)
    errlist=read((lane+'failed_tasks.json')) if (Z/(lane+'failed_tasks.json')).exists() else []
    summary=read((lane+'progress_summary.json')) if (Z/(lane+'progress_summary.json')).exists() else {}
    def post(stage,st,idx):
        save((lane+'queue_status.json'),dict(now=now(),pid=os.getpid(),unit=os.getenv('GPF_UNIT'),deadline=DEAD,status=st,current=stage,remaining=stages[idx:],completed=list(summary),phase=phase))
        save((lane+'progress_summary.json'),summary,pretty=True);save((lane+'failed_tasks.json'),errlist)
        save((lane+'resource_usage.json'),dict(start=START,deadline=DEAD,updated=now(),hours=(time.time()-START)/3600,free=shutil.disk_usage(Z).free,cpu=CPU,device=os.getenv('CUDA_VISIBLE_DEVICES')))
    for idx,stage in enumerate(stages):
        if stage in summary:continue
        name=stage.replace(' ','_')
        if stage.split()[0] in ('panels','net') and (R/stage.split()[1]/('identities.json' if stage.startswith('panels') else 'native.json')).exists():continue
        if phase=='devplus' and stage.split()[0] in ('shared','supplement'):
            need=('lines ' if stage.startswith('shared') else 'resources ')+stage.split()[1]
            post(stage,'waiting on '+need,idx)
            while need not in read('progress_summary.json'):
                if read('queue_status.json')['status']=='failed':
                    post(stage,'dependency_failed',idx)
                    raise RuntimeError(need)
                check()
                time.sleep(120)
        post(stage,'running',idx)
        before=time.time()
        log=Z/f'logs/{name}_{int(before)}.log'
        try:
            assert shutil.disk_usage(Z).free>120*2**30
            with log.open('xb') as f:
                cmd=[sys.executable,'-B','-u','-m','pomo_lehd_interpretability.gpf7.'+stage.split()[0],*stage.split()[1:]]
                subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=max(1,DEAD-time.time()))
        except BaseException as e:
            errlist.append(dict(task=stage,log=log,at=now(),error=str(e)))
            post(stage,'failed',idx)
            raise
        summary[stage]=dict(at=now(),seconds=time.time()-before,log=log)
        post(stage,'stage_done',idx+1)
    post(None,'done',len(stages))
if __name__=='__main__':run(sys.argv[1])
