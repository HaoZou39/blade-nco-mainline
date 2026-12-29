import numpy as np, warnings, time
from scipy.sparse.csgraph import connected_components,minimum_spanning_tree
from scipy.sparse import csc_matrix,vstack
from scipy.optimize import milp,LinearConstraint,Bounds
from functools import lru_cache
warnings.filterwarnings('ignore',message='Unrecognized options')
def dist(x):
    x=np.array(x,dtype='f8')
    return np.rint(np.linalg.norm(x[:,None]-x,axis=2)*1e6).astype('i8')
def regions(d):
    m=minimum_spanning_tree(d).tocoo()
    v=m.data.argmax()
    out=m.toarray()
    out[m.row[v],m.col[v]]=0
    nc,l=connected_components(out,directed=False)
    assert nc==2
    return l
def arc(a,b):return (min(a,b),max(a,b))
def edges(t):return set(map(arc,t,np.roll(t,1)))
def cost(d,t):return int(d[t,np.roll(t,1)].sum())
def spent(d,p):return int(d[p[:-1],p[1:]].sum()) if len(p)>1 else 0
def orient(t,p):
    t=np.roll(t,-list(t).index(p[0]))
    if len(p)>1 and t[1]!=p[1]:t=np.r_[t[0],t[:0:-1]]
    assert np.array_equal(t[:len(p)],p)
    return t
def solve(d,p,req=(),ban=(),rows=(),seconds=90):
    # Undirected degree formulation, lazy integer subtour cuts. No finite cost for infeasibility.
    n=len(d)
    force=set(req)|set(map(arc,p,p[1:]))
    if force.intersection(ban):return None
    e=[(i,j) for i in range(n) for j in range(i+1,n) if (i,j) not in ban]
    if len(e)<n:return None
    i,j=np.array(e).T
    a=csc_matrix((np.ones(len(e)*2),(np.r_[i,j],np.tile(np.arange(len(e)),2))),shape=(n,len(e)))
    lo=[2]*n;hi=lo.copy()
    for h,u,v in rows:
        a=vstack([a,csc_matrix([int(f in h) for f in e])]);lo.append(u);hi.append(v)
    bound=Bounds([float(f in force) for f in e],1)
    deadline=time.monotonic()+seconds
    for _ in range(350):
        rem=deadline-time.monotonic()
        if rem<=0:raise TimeoutError('subtour cuts')
        r=milp(d[i,j],integrality=1,bounds=bound,constraints=LinearConstraint(csc_matrix(a),lo,hi),options={'mip_rel_gap':0.,'time_limit':rem,'threads':1})
        if r.status==2:return None
        if not r.success or abs(r.fun-r.mip_dual_bound)>.25:raise TimeoutError(r.message)
        nz=r.x>.5
        g=np.zeros((n,n),bool);g[i[nz],j[nz]]=1;g|=g.T.copy()
        assert (g.sum(1)==2).all()
        nc,l=connected_components(g,directed=False)
        if nc==1:
            t=[p[0]]
            while len(t)<n:
                t.append(next(int(b) for b in np.flatnonzero(g[t[-1]]) if b not in t))
            t=orient(t,p)
            assert cost(d,t)==round(r.fun)
            es=edges(t)
            assert force<=es and not es.intersection(ban) and all(u<=len(h & es)<=v for h,u,v in rows)
            return t
        for b in range(nc if nc>2 else 1):
            a=vstack([a,csc_matrix((l[i]==b)^(l[j]==b))]);lo.append(2);hi.append(np.inf)
    raise TimeoutError('subtour iterations')
def hk4(d,p,n,role):
    # min continuation cost with/without a role, all first actions
    u=sorted(set(range(len(d)))-set(p))
    @lru_cache(None)
    def recur(c,mask):
        if not mask:
            r=int(arc(c,p[0]) in role)
            return {r:int(d[c,p[0]])}
        out={}
        whilemask=mask
        while whilemask:
            bit=whilemask&-whilemask;whilemask-=bit
            j=u[bit.bit_length()-1]
            for z,v in recur(j,mask^bit).items():
                r=int(z or arc(c,j) in role)
                v+=int(d[c,j])
                if r not in out or v<out[r]:out[r]=v
        return out
    bef=bool(set(map(arc,p,p[1:]))&role)
    out={}
    for i,j in enumerate(u):
        for z,w in recur(j,((1<<len(u))-1)^(1<<i)).items():
            a=(j,int(bef or z or arc(p[-1],j) in role))
            v=spent(d,p)+int(d[p[-1],j])+w
            if a not in out or v<out[a]:out[a]=v
    return out
