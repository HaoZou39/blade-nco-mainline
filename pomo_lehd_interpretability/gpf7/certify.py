"""Independent recurrence over a two-valued role flag, with no imports from production solvers."""
from .base import *
from numba import njit
from scipy.spatial.distance import cdist
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
BIG=10**15
@njit
def conditioned(D,p,U,W):
    n=len(U);N=1<<n
    a=np.full((N,n,2),BIG,np.int64)
    for i,x in enumerate(U):a[1<<i,i,W[x,p[0]]]=D[x,p[0]]
    for S in range(1,N):
        for i,x in enumerate(U):
            if (S>>i)&1==0:continue
            left=S^(1<<i)
            for j,y in enumerate(U):
                if (left>>j)&1==0:continue
                for r in range(2):
                    k=W[x,y]|r;v=a[left,j,r]+D[x,y]
                    if v<a[S,i,k]:a[S,i,k]=v
    out=np.full((n,2),BIG,np.int64);off=0
    for i in range(len(p)-1):off+=D[p[i],p[i+1]]
    for i,x in enumerate(U):
        for r in range(2):
            k=W[x,p[-1]]|r
            out[i,k]=min(out[i,k],a[N-1,i,r]+D[p[-1],x]+off)
    return out
def validate(y):
    t,row=y;f=read(R/t/'swap'/f'{row[0]}.json.gz')
    d=np.rint(1e6*cdist(f['x'],f['x'])).astype('i8')
    l=np.array(f['l']);cnt=Counter();rows=[]
    for k in row[1]:
        h=f['cases'][k];n=h['n'];j=h['j']
        for side,s in enumerate(h['pair']):
            p=np.array(s['p']);u=np.array(s['role']['u']);assert sorted(p.tolist()+u.tolist())==list(range(len(d)))
            for nm in ['role','edge']:
                a=s[nm]
                if not a:continue
                W=np.zeros_like(d);q=next(v for v in h['e'] if v!=n) if nm=='edge' else -1
                if q<0:W[n,:]=W[:,n]=l!=l[n]
                else:W[n,q]=W[q,n]=1
                w=conditioned(d,p,u,W)
                assert w.min(1).tolist()==a['cost']
                i0=list(u).index(n);i1=list(u).index(j)
                def finite(v):return int(v) if v<BIG else None
                v={'NE':w[i0,1],'N0':w[i0,0],'DE':w[u!=n,1].min(),'D0':w[u!=n,0].min(),'J0':w[i1,0],'JE':w[i1,1],'VE':w[:,1].min(),'V0':w[:,0].min()}
                for key,c in v.items():assert finite(c)==a[key],(t,row,k,key,c,a[key])
                cnt[nm]+=1;cnt['actions']+=len(u);cnt['infeasible']+=sum(1 for key in ['NE','N0','DE','D0'] if v[key]>=BIG)
                rows.append(dict(i=f['i'],kind=k,tier=h['tier'],side=side,role=nm,finite=sum(v[key]<BIG for key in ['NE','N0','DE','D0']),n=len(u),price=a['price'],T=a['T'],T0=a['T0'],gamma=a['gamma']))
    return cnt,rows
def twice(t):
    d=tab(R/t/'selection.csv');count=Counter();out=[]
    with ProcessPoolExecutor(max_workers=16) as pool:
        for part,rows in pool.map(validate,[(t,(i,list(z.kind))) for i,z in d.groupby('i')],chunksize=15):
            count.update(part);out.extend(rows)
    assert count['role']==2*len(d);table(R/t/'condition_audit.parquet',out)
    return dict(count)
def native(i):
    node=read(R/T/'resources'/f'{i}.json.gz');line=read(R/T/'lines'/f'{i}.json.gz')
    l=LAB[i];d=np.rint(1e6*cdist(X[i],X[i])).astype('i8')
    assert line['digest']==hash_arr(d)
    def value(w):return int(d[w,np.roll(w,-1)].sum())
    q=Counter();out=[]
    for k in 'LP':
        tr=line[k]['track'];comp=line[k]['comp'];t=comp['w'][-1]
        assert min(np.diff(tr['V']))>=0
        rec=node[k]['a'];a=rec['steps'];v0=line['opt']
        units=[];lack=0;first=0
        assert len(a)==99 and tr['V'][0]==v0 and value(t)==tr['V'][-1]
        used=set()
        for j,b in enumerate(a):
            assert b['r']==tr['V'][j+1]-tr['V'][j]
            if str(j) in tr['sets']:live=tr['sets'][str(j)]['tours']
            else:live=[w for w in live if w[j]==t[j]]
            assert sorted(set(w[j+1] for w in live))==sorted(b['best'])
            assert sorted(set(w.index(b['nn'])-j-1 for w in live))==b['wait']
            assert not b['B5'] or b['B4']
            q['states']+=1
            if b['B4']:q['B4']+=1;q['B4_missing']+=int(any(b['vals'][nm] is None for nm in ['NE','N0','DE','D0']))
            if not b['union']:continue
            assert b['r']>=b['union']>0
            u=b['U'];B=set(map(tuple,b['B']));groups=[]
            for w in live:
                c=set()
                for a0,a1 in zip(w,w[1:]+w[:1]):
                    if l[a0]!=l[a1]:
                        if a0 in u:c.add(a0)
                        if a1 in u:c.add(a1)
                    e=min(a0,a1),max(a0,a1)
                    if e in B:c.add(e)
                groups.append(c);assert c
            if not set.intersection(*groups):
                units.append(j);q['joint_only']+=1
            q['priced']+=1
        # Actual path at every loss is feasible under the joint restriction.
        U=set(rec['U']);B=set(map(tuple,rec['B']))
        for u,v in zip(t,t[1:]+t[:1]):
            assert (min(u,v),max(u,v)) not in B
            if l[u]!=l[v]:assert not U&{u,v}
        for name,ix in [('u',1),('b',3)]:
            joint=node[k]['joint'];assert value(joint['w'+name])==comp['cost'][ix]+joint['z'+name]
        paths=node[k]['internal']
        assert all(value(w)==v for v,w in zip(comp['cost'],comp['w']))
        assert sum(paths['parts'])+comp['cost'][3]==value(t)
        out.append(dict(i=i,k=k,joint_only=len(units),overlap_only=100*sum(a[j]['union'] for j in units)/v0,states=len(a),b4=sum(b['B4'] for b in a),finite=sum(b['B4'] and all(b['vals'][nm]!=None for nm in ['NE','N0','DE','D0']) for b in a)))
    return q,out
def run(t):
    global T,X,LAB
    T=t;z=inputs(t);X=z['x'];LAB=z['lab'][:,0]
    count=Counter();out=[]
    with ProcessPoolExecutor(max_workers=20) as pool:
        for part,rows in pool.map(native,range(len(X)),chunksize=15):count.update(part);out.extend(rows)
    table(R/t/'ledger_audit.parquet',out)
    summary=dict(natural=dict(count),challenge=twice(t));save(Z/'independent_replay'/('all_roles_'+t+'.json'),summary)
    print(t,summary,flush=True)
if __name__=='__main__':
    conditioned(np.ones((4,4),dtype='i8'),np.array([0,1]),np.array([2,3]),np.zeros((4,4),dtype='i8'))
    for t in ['confirm','replica','ood']:run(t)
