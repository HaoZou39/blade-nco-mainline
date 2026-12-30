"""Read-only terminal monitor, including live receipts during long stages."""
from .base import *
from collections import Counter

def snapshot():
    state=read('execution_status.json') if (OUT/'execution_status.json').exists() else {}
    rows=[]
    for stage,blocks in PHASES.items():
        for k in 'PL':
            v=[read(p) for p in (OUT/'costs'/stage/k).glob('*.json')]
            if v:
                rows.append(dict(phase=stage,k=k,blocks=len(v),target=blocks*4,
                                 decoded=len(v)*6400,seconds=round(sum(t['seconds'] for t in v),1),
                                 near=sum(t['near'] for t in v),ties=sum(t['ties'] for t in v)))
    timing=Counter(str(p.parent.relative_to(OUT/'timing')) for p in (OUT/'timing').glob('*/*/*/*.json'))
    previous=OUT.with_name('gp_functional_v8')/'status.json'
    try:
        v8=read(previous)
    except (OSError,ValueError):
        v8={}
    print(now(),state.get('stage'),state.get('state'),'V8',v8.get('step'),v8.get('task'))
    print(pd.DataFrame(rows).to_string(index=False))
    print('timing receipts',dict(timing))
    for name in ('dev','all'):
        path=OUT/'logs'/f'{name}.log'
        if path.exists():
            print('\n'.join(path.read_text().splitlines()[-3:]))
if __name__=='__main__':
    snapshot()
