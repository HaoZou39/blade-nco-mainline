"""Verify physical trajectories, exact witnesses, A/B rank and charged action costs."""
import gzip,csv,json,sys
from pathlib import Path
import numpy as np
def test(path):
    q=json.loads(gzip.decompress(path.read_bytes()))
    z=q.get('graph',q);x=np.array(z['x']);d=np.rint(np.linalg.norm(x[:,None]-x[None],axis=2)*1e6).astype(int)
    def cost(w):
        assert sorted(w)==list(range(len(x)))
        return int(d[w,np.roll(w,-1)].sum())
    if 'graph' not in q:
        t=q['t'];v=q['line'][q['identity']['k']]['track']['V']
        assert cost(t)==v[-1] and sum(e['r'] for e in q['resources']['a']['steps'])==v[-1]-v[0]
        return
    for a in q['actions']:
        s=z['pair'][a['side']];assert a['w'][0]==a['action']
        assert cost(s['p']+a['w'])==a['q']==s['role']['V']+a['reg']
    for a in q['continuations']:
        s=z['pair'][a['side']];assert a['suffix'][0]==a['action']
        assert cost(s['p']+a['suffix'])==a['full']==s['role']['V']+a['reg']+a['tail']
    for a in q['raw']:
        if a['view']!='0':continue
        ix=a['legal'];n=ix.index(z['n']);j=ix.index(z['j'])
        assert abs(a['M']-(a['raw'][n]-a['raw'][j]))<.0001
        assert a['action']==ix[int(np.argmax(a['prob']))]
if __name__=='__main__':
    base=Path(__file__).resolve().parent
    items=list(csv.DictReader((base/'index.csv').open()))
    for z in items:test(base.parent/z['file'])
    print(len(items),'verified physical roots')
