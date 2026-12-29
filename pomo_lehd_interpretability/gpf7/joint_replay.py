"""Stand-alone exact replay for replica root 362. Needs numpy and numba, no model or vendor solver."""
import json,sys
from pathlib import Path
import numpy as np
from numba import njit
@njit
def first_action_values(D,p,u):
    m=len(u);n=1<<m;w=np.full((n,m),10**14,dtype=np.int64)
    for j,h in enumerate(u):w[1<<j,j]=D[h,p[0]]
    for mask in range(1,n):
        for h in range(m):
            if not (mask>>h)&1:continue
            rest=mask^(1<<h)
            if rest:
                best=10**14
                for j in range(m):
                    if (rest>>j)&1:
                        v=w[rest,j]+D[u[h],u[j]]
                        if v<best:best=v
                w[mask,h]=best
    prefix=0
    for j in range(len(p)-1):prefix+=D[p[j],p[j+1]]
    return w[-1]+D[p[-1],u]+prefix
def verify(root):
    doc=json.loads(Path(root).read_text());x=np.array(doc['x']);p=np.array(doc['p'])
    d=np.rint(1e6*np.linalg.norm(x[:,None,:]-x[None,:,:],axis=2)).astype(np.int64)
    u=np.setdiff1d(np.arange(len(d)),p)
    score=first_action_values(d,p,u);V=score.min()
    assert V==doc['V'] and score[list(u).index(doc['a'])]-V==doc['r']
    assert set(u[score==V])==set(doc['best'])
    avoid=set()
    for i,j in doc['B']:
        assert i==p[-1] and j in u
        assert score[u!=j].min()==V
        avoid.add(j)
    assert score[[h not in avoid for h in u]].min()-V==doc['fb']
    print('root',doc['i'],'optimal',u[score==V],'V',V,'lost set',sorted(avoid),'joint',doc['fb'],'regret',doc['r'])
    return dict(zip(map(int,u),map(int,score)))
if __name__=='__main__':verify(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name('joint_362.json'))
