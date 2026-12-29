# Exact early wait search adapted from V6 near_wait
from .state import *
PPM=np.array([0,10,50,100,500,1000],dtype='i8')
assert np.allclose(np.array(EPS)*10000,PPM)
def unused(d,p,omit):
    n=len(d);u=np.setdiff1d(np.arange(n),p)
    # Duplicated endpoint at |p|=1 separates the two directions.
    ids=np.r_[p[-1],p[0],u]
    b=d[np.ix_(ids,ids)].copy();b[0,1]=b[1,0]=0
    ban=np.zeros_like(b,dtype=bool)
    out=np.isin(ids,list(omit));out[:2]=False
    ban[:,0]=ban[0,:]=out
    t=forced(b,{(0,1)},ban)
    if t is None:
        # The remaining successor list is nonempty. This fallback proves
        # every individual forced minimum rather than using a penalty bound.
        ys=[vp(d,np.r_[p,i]) for i in u if i not in omit]
        w=min(ys,key=lambda y:length(d,y))
    else:
        t=orient(t,[1,0])
        w=np.r_[p,ids[t[2:]]]
        assert spent(d,p)+length(b,t)==length(d,w)
    legald(n,w,p)
    assert w[len(p)] not in omit
    return w
def solve(d,l,p,nd,initial,unit,now_cost,tail_n=12,limit=18000):
    n=len(d);root=len(p);j0=root-1;start=length(d,initial)
    limits=start+PPM*int(unit)//1000000
    high=np.full(len(PPM),n)
    nodes=[];explored={};accepted=[];steps=0
    def add(value,where):
        nonlocal high
        assert value>=start
        imp=(value<=limits)&(where<high)
        if imp.any():
            high[imp]=where
            accepted.append([int(value),int(where)])
    def visit(path):
        nonlocal steps
        v=length(d,path);a=int(np.argmax(path==nd))-root
        assert a>=0
        add(v,a)
    def loop(w,h):
        nonlocal steps
        v=length(d,w);visit(w)
        if not ((limits>=v)&(high>h)).any():return
        t=w[:root+h]
        e=int(t[-1]);uf=tuple(sorted(w[root+h:].tolist()))
        x=spent(d,t)
        assert nd in uf
        if x>=explored.get((e,uf),10**15):return
        explored[e,uf]=x
        if len(uf)<=tail_n:
            g=grid(d,l,t,np.array(uf),nd).min(axis=1)
            assert int(g.min())+x==v
            for k,cost in enumerate(g):add(int(cost)+x,h+k)
            nodes.append([t[root:].tolist(),'DP',int(g.min())+x])
            return
        nxt=int(w[root+h]);excluded={nxt};children=[]
        if h==0:
            excluded.add(nd)
            add(start+now_cost,0)
        if nxt!=nd:children.append(w)
        bound=v
        while len(excluded)<len(uf):
            if not ((limits>=bound)&(high>h)).any():break
            if nd in excluded and not ((limits>=bound)&(high>h+1)).any():break
            if steps>=limit:raise OverflowError
            steps+=1
            y=unused(d,t,excluded)
            trial=length(d,y);assert trial>=bound
            bound=trial;next0=int(y[len(t)])
            nodes.append([t[root:].tolist(),sorted(excluded),int(trial),next0])
            if not ((limits>=trial)&(high>h)).any():break
            assert next0 not in excluded
            excluded.add(next0)
            visit(y)
            if next0!=nd:children.append(y)
        for candidate in children:
            if not (high>h+1).any():break
            loop(candidate,h+1)
    finished=True
    try:loop(np.asarray(initial,int),0)
    except OverflowError:finished=False
    assert (np.diff(high)<=0).all() and high[0]<n
    assert ((high==0)==(start+now_cost<=limits)).all()
    # Incomplete searches retain exact zero and one step results when
    # immediate cost is known, otherwise the witness supplies only an upper bound.
    low=high.copy()
    if not finished:
        low=np.where(high==0,0,1);low[0]=high[0]
    return dict(wait=high,lower=low,nodes=nodes,witnesses=accepted,complete=finished,calls=steps)
