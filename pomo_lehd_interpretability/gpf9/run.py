"""Isolated V9 entry point with atomic per-block and per-round recovery."""
from .base import *
import fcntl, argparse, traceback, sys
from contextlib import contextmanager

def status(task,state='running',**extra):
    info=read('execution_status.json') if (OUT/'execution_status.json').exists() else dict(started=now())
    counts={phase:{k:len(list((OUT/'costs'/phase/k).glob('*.json'))) for k in 'PL'} for phase in PHASES}
    info.update(protocol=PROTOCOL,updated=now(),state=state,stage=task,blocks=counts,code=codes(),
                timed_records=len(list((OUT/'timing').glob('*/*/*/*.json'))),**extra)
    save('execution_status.json',info)
    return info

def event(task,state,**extra):
    with (OUT/'logs/events.jsonl').open('a') as f:
        f.write(json.dumps(dict(utc=now(),task=task,state=state,**extra),ensure_ascii=False)+'\n')
    print(now(),task,state,flush=True)

def call(module,*args,gpu=False):
    cmd=[sys.executable,'-B','-u','-m',__package__+'.'+module,*args]
    env=os.environ.copy()
    if gpu:
        assert env.get('CUDA_VISIBLE_DEVICES')=='0'
    else:
        env['CUDA_VISIBLE_DEVICES']=''
    subprocess.run(cmd,env=env,cwd=ROOT,check=True)

def audit():
    from .audit import audit as verify
    verify()
def generate():
    from .panels import generate,features
    generate()
    features()
def dev():
    call('inference','smoke','dev9',gpu=True)
def freeze():
    from .scoring import freeze
    freeze()
def test():
    call('inference',*TEST,gpu=True)
def analyze():
    call('quality')
    call('recompute')
def timing():
    assert read('audit/recompute.json')['verified']
    call('timing',gpu=True)
def report():
    call('timing_check')
    call('report')
    call('recompute')
    subprocess.run([sys.executable,'-B','-m','pytest','-q','-p','no:cacheprovider',
        '--basetemp='+str(OUT/'cache/test-temporary'),str(SRC/'tests')],check=True,cwd=ROOT)

TASKS=dict(audit=audit,panels=generate,dev=dev,freeze=freeze,test=test,analyze=analyze,timing=timing,report=report)
def run(stage,resume):
    f=OUT/'PROTOCOL.md'
    if not f.exists():
        write(f,git('docs/experiments/GP_FUNCTIONAL_V9.md'))
    assert digest(f)==PROTOCOL
    (OUT/'logs').mkdir(exist_ok=True)
    tasks=list(TASKS) if stage=='all' else [stage]
    for t in tasks:
        receipt=OUT/'logs'/('done_'+t+'.json')
        if resume and receipt.exists() and t not in ('report','freeze'):
            data=read(receipt)
            if all(digest(OUT/p)==h for p,h in data['artifacts'].items() if (OUT/p).is_file()) and all((OUT/p).is_file() for p in data['artifacts']):
                print('verified existing stage',t,flush=True)
                continue
        event(t,'start')
        status(t)
        try:
            TASKS[t]()
        except BaseException as e:
            event(t,'failure',error=repr(e))
            status(t,'failed',last_failure=traceback.format_exc())
            raise
        patterns={'audit':['audit/v7*','audit/history.json'],'panels':['panels/*'],'dev':['costs/smoke/*/*','costs/dev9/*/*','audit/smoke*'],
          'freeze':['*lock.json'],'test':['costs/confirm9/*/*','costs/replica9/*/*'],
          'analyze':['paired.csv.gz','manifest.csv','tables/*.csv','tables/*.npz','audit/recompute.json'],
          'timing':['timing/*/*/*/*','time_lock.json'],'report':['研究报告.md','README.md','scientific_verdict.json']}
        artifacts={str(p.relative_to(OUT)):digest(p) for pat in patterns[t] for p in OUT.glob(pat) if p.is_file()}
        assert artifacts
        save(receipt,dict(utc=now(),stage=t,protocol=PROTOCOL,artifacts=artifacts))
        event(t,'done')
        status(t,'stage_complete')
    if stage in ('all','report'):
        status('complete','complete',remaining=[],tests='passed',recompute=read('audit/recompute.json')['verified'],
               matrices_per_model=1408,official_per_model=1024,smoke_per_model=32,online_replay='verified')
        from .report import checksums
        checksums()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=[*TASKS,'all','status'],required=True)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.stage=='status':
        print(read('execution_status.json'))
    else:
        with (OUT/'run.lck').open('a') as guard:
            fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(args.stage,args.resume)
