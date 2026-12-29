"""Exact resource restrictions. Modified penalties never stand for infeasibility."""
from .restricted import *
from .exact import arc,edges as eset
from scipy.spatial.distance import cdist
def blocks(d,l,p,us=(),bs=(),req=()):
    """Open path, prohibited roles and edges, and optional required edges."""
    p=np.asarray(p,int)
    assert len(p)>=1
    f=ex.path(p);bs=set(bs);req=set(req)-f
    if f&bs or any(l[i]!=l[j] and (i in us or j in us) for i,j in f):return None
    if len(p)>=len(l)-1:
        t=vp(d,p)
        return None if eset(t)&bs or not req<=eset(t) or any(degree(l,t)[i] for i in us) else t
    ids,a,cross,need,used=short(d,l,p)
    h=np.isin(ids,list(us));ban=cross&(h[:,None]|h[None,:])
    ix={x:j for j,x in enumerate(ids)}
    for i,j in bs:
        if i in ix and j in ix and arc(ix[i],ix[j]) not in need:ban[ix[i],ix[j]]=ban[ix[j],ix[i]]=True
    for i,j in req:
        if i not in ix or j not in ix or arc(ix[i],ix[j]) in need:return None
        need.add(arc(ix[i],ix[j]))
    if any(ban[a,b] for a,b in need):return None
    t=forced(a,need,ban)
    if t is None:t=exact_mip(a,cross,need,ban)
    if t is None:return None
    t=expand(d,p,ids,t)
    assert not (eset(t)&bs) and req<=eset(t) and not any(degree(l,t)[q] for q in us)
    return t
def fixed_b(d,l,comp,bs):
    w=np.array(comp['w'][3]);c={tuple(e) for e in comp['cross']}
    if not eset(w)&bs:return w
    cross=l[:,None]!=l;ban=cross.copy()
    for a,b in c:ban[a,b]=ban[b,a]=False
    for a,b in bs:ban[a,b]=ban[b,a]=True
    t=forced(d,c,ban)
    if t is None:t=exact_mip(d,cross,c,ban,ub=comp['cost'][-1])
    assert set(edges(t,l))==c and not eset(t)&bs
    return t
def fixed_u(d,l,comp,us):
    w=np.array(comp['w'][1]);k=comp['k']
    if not any(degree(l,w)[q] for q in us):return w
    h=np.isin(np.arange(len(l)),list(us));cross=l[:,None]!=l
    ban=cross&(h[None,:]|h[:,None])
    t=forced(d,set(),ban)
    if t is None or len(edges(t,l))!=k:
        # Tilt objective to match crossing count under the same ban.
        low=comp['cost'][1];hi=comp['cost'][2];t0=np.array(comp['w'][2])
        assert not (ban[t0,np.roll(t0,1)]).any()
        if low==hi:return t0
        if t is not None:
            delta=len(edges(t,l))-k
            slope=(1 if delta>0 else -1)*max(1,(hi-length(d,t))//abs(delta)+1)
            for _ in range(4):
                y=forced(d+abs(slope)*(cross if slope>0 else ~cross),set(),ban)
                if y is None:break
                h=len(edges(y,l))-k
                if h==0:t=y;break
                if length(d,y)+slope*h==hi:return t0
                if h*delta<0:break
                slope*=2
        if t is None or len(edges(t,l))!=k:
            from .connected import solve
            t=solve(d,cross,set(),ban,k=k,budget=300.,ub=hi)
    assert len(edges(t,l))==k and not ban[t,np.roll(t,1)].any()
    return t
def segments(l,t):
    t=np.roll(t,-np.flatnonzero(l[t]!=l[np.roll(t,1)])[0])
    return np.split(t,1+np.flatnonzero(l[t[1:]]!=l[t[:-1]]))
def segpath(d,a):
    if len(a)<=3:return a
    b=d[np.ix_(a,a)].copy();b[0,-1]=b[-1,0]=0
    y=forced(b,{(0,len(a)-1)})
    assert y is not None
    return a[np.r_[0,orient(y,[len(a)-1,0])[2:],len(a)-1]]
def pairing(d,ss):
    # All non-singleton segments on ONE side. Endpoints degree 1, interiors 2.
    if len(ss)<2:return ss
    ids=np.concatenate(ss);n=len(ids)
    mates={int(x[0]):int(x[-1]) for x in ss}
    end=set(mates)|set(mates.values())
    i,j=np.triu_indices(n,1)
    mask=np.array([a not in end or b not in end or b==mates.get(a) or a==mates.get(b) for a,b in zip(ids[i],ids[j])])
    i=i[mask];j=j[mask];cost=d[ids[i],ids[j]];var=np.arange(len(i))
    mat=csc_matrix((np.ones(len(i)*2),(np.r_[i,j],np.tile(var,2))),shape=(n,len(i)))
    lo=[1 if a in end else 2 for a in ids];hi=lo.copy()
    timer=time.time()
    for step in range(400):
        rem=300-(time.time()-timer)
        if rem<=0:raise TimeoutError('pair')
        r=milp(cost,integrality=1,bounds=Bounds(0,1),constraints=LinearConstraint(csc_matrix(mat),lo,hi),
               options=dict(time_limit=rem,mip_rel_gap=0.,threads=1))
        if not r.success or r.fun-r.mip_dual_bound>.25:raise TimeoutError('pair '+r.message)
        h=r.x>.5;g=np.zeros((n,n),bool);g[i[h],j[h]]=True;g|=g.T.copy()
        nc,lab=connected_components(g,directed=False)
        ok={}
        for b in range(nc):
            keep=lab==b;ports=set(ids[keep])&end
            # A connected component with maximum degree two is a cycle or a path.
            assert len(ports) in (0,2)
            a=next((a for a in ports if mates.get(a) in ports),None)
            if a is None:
                mat=vstack([mat,csc_matrix(keep[i]^keep[j])]);lo.append(2);hi.append(np.inf)
            else:
                order=[list(ids).index(a)]
                while len(order)<keep.sum():order.append(next(q for q in np.flatnonzero(g[order[-1]]) if q not in order))
                ok[a]=ids[order]
        if len(ok)==nc:
            out=[ok[x[0]] for x in ss]
            assert sum(spent(d,a) for a in out)==round(r.fun)
            return out
    raise TimeoutError('pair rounds')
def internal(d,l,comp):
    t=np.asarray(comp['w'][-1]);z=np.asarray(comp['w'][3])
    ss=segments(l,t);a=[segpath(d,h) for h in ss];y=np.concatenate(a)
    assert all(set(x)==set(q) and x[0]==q[0] and x[-1]==q[-1] for x,q in zip(ss,a))
    def pairing_of(t):return {arc(x[0],x[-1]) for x in segments(l,t)}
    if pairing_of(z)==pairing_of(t):w=z
    elif length(d,y)==length(d,z):w=y
    else:
        for col in [0,1]:
            ix=[j for j,h in enumerate(ss) if l[h[0]]==col and len(h)>1]
            for j,q in zip(ix,pairing(d,[a[j] for j in ix])):a[j]=q
        w=np.concatenate(a)
    assert pairing_of(t)==pairing_of(w)
    for q in (y,w):
        legald(len(t),q)
        assert edges(q,l)==edges(t,l)
    vals=[length(d,q) for q in (z,w,y,t)]
    assert min(np.diff(vals))>=0
    return dict(cost=vals,parts=np.diff(vals),w=[w,y],sizes=list(map(len,ss)),degenerate=len(ss)==2)
def shortsets(x,l):
    n=len(x);d=cdist(x,x);i,j=np.triu_indices(n,1)
    e=list(zip(i,j))
    order=np.argsort(d[i,j],kind='stable')
    s={str(m):{e[t] for t in order[:m]} for m in (n//2,n,2*n,3*n)}
    nb=d.argsort(1,kind='stable')
    for k in (1,3,5,10):s[f'nn{k}']={arc(a,b) for a in range(n) for b in nb[a,1:1+k]}
    h=np.take_along_axis(d,nb[:,1:6],1).mean(1)
    s['norm']={e[t] for t in np.argsort(d[i,j]/np.sqrt(h[i]*h[j]))[:n]}
    return {k:{f for f in v if l[f[0]]==l[f[1]]} for k,v in s.items()}
def controls(x,l,t,B,us,bs,everU,everB,r):
    n=len(x);d=cdist(x,x);order=np.argsort(t);a=np.arange(n)
    nb=d.argsort(1,kind='stable')
    scale=np.take_along_axis(d,nb[:,1:5],1).mean(1)
    geo=np.bincount(nb[:,1:4].ravel(),minlength=n)
    stats=np.c_[order/n,x,geo/8,scale/d.mean()]
    du=np.flatnonzero(degree(l,t)==0)
    def pairs(query,cand,feat):
        dst=[]
        for it in range(20):
            new=set()
            for v in sorted(query):
                use=[z for z in cand if z not in new and l[z if isinstance(z,(int,np.integer)) else z[0]]==l[v if isinstance(v,(int,np.integer)) else v[0]]]
                if not use:break
                dist=np.linalg.norm(np.stack([feat(z) for z in use])-feat(v),axis=1)
                take=np.argsort(dist)[:5]
                new.add(use[r.choice(take,p=(1/(dist[take]+.03))/(1/(dist[take]+.03)).sum())])
            if len(new)==len(query):dst.append(new)
        return dst
    cu=pairs(us,sorted(set(du)-everU-us),lambda i:stats[i])
    pool=B-eset(t)-bs-everB
    rank=nb.argsort(1)
    def bf(e):
        i,j=e
        return np.r_[d[i,j]/d.mean()*4,rank[i,j]/10+rank[j,i]/10,min(order[i],order[j])/n,(stats[i]+stats[j])*.5]
    cb=pairs(bs,sorted(pool),bf)
    return cu,cb
