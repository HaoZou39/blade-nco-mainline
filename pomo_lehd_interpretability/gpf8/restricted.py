# Adapted from read-only gpf6/restricted.py for the separate V8 workspace.
"""Branch-specific Y and exact V_preserve. Conditioning on the physical prefix is mandatory."""
from .oracle import *
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import csc_matrix,vstack
from scipy.sparse.csgraph import connected_components
def short(d,l,p):
    # k and degree on the remaining path exclude synthetic edge s--c.
    p=np.asarray(p,int);s=p[0];c=p[-1];u=np.setdiff1d(np.arange(len(d)),p)
    ids=np.r_[c,s,u] if len(p)>1 else np.r_[p,u]
    a=d[np.ix_(ids,ids)].copy();label=l[ids];cross=label[:,None]!=label
    req=set();used=np.zeros(len(l),dtype=int)
    if len(p)>1:
        a[0,1]=a[1,0]=0;cross[0,1]=cross[1,0]=False;req={(0,1)}
        change=(l[p[:-1]]!=l[p[1:]]).astype(int)
        used[p[:-1]]+=change;used[p[1:]]+=change
    return ids,a,cross,req,used
def expand(d,p,ids,t):
    if len(p)==1:return orient(ids[t],p)
    w=orient(t,[1,0]);out=np.r_[p,ids[w[2:]]]
    legald(len(d),out,p)
    return out
def forced(a,req,ban=None):
    # Nonnegative penalties. If every constraint is attained, the additive offset is common.
    if ban is None:ban=np.zeros_like(a,dtype=bool)
    if not req and not ban.any():return tsp(a)[1]
    lo=np.zeros_like(a,bool)
    for i,j in req:
        if ban[i,j]:return None
        lo[i,j]=lo[j,i]=1
    for h in [1,2,4]:
        val=int(a.max())*h+1
        b=a+val*(~lo).astype('i8')+val*ban
        if b.max()*len(b)>=2**31:break
        z,t=tsp(b);prev=np.roll(t,1)
        if not ban[t,prev].any() and lo[t,prev].sum()==len(req):
            assert z-length(a,t)==(len(a)-len(req))*val
            return t
    return None
def exact_mip(a,cross,req,ban=None,k=None,deg=None,ub=None):
    try:return integer_sec(a,cross,req,ban,k,deg,ub)
    except TimeoutError:
        from .connected import solve
        return solve(a,cross,req,ban,k,deg,420.,ub)
def integer_sec(a,cross,req,ban=None,k=None,deg=None,ub=None):
    n=len(a);i,j=np.triu_indices(n,1)
    if ban is not None:
        keep=~ban[i,j];i=i[keep];j=j[keep]
    off=np.array([ex.arc(int(s),int(r)) in req for s,r in zip(i,j)])
    assert off.sum()==len(req)
    var=np.arange(len(i));c=a[i,j]
    inc=csc_matrix((np.ones(2*len(i)),(np.r_[i,j],np.tile(var,2))),shape=(n,len(i)))
    mat=inc;low=[2]*n
    if k is not None:mat=vstack([mat,csc_matrix(cross[i,j])]);low.append(k)
    if deg is not None:mat=vstack([mat,inc.multiply(cross[i,j])]);low.extend(deg)
    high=list(low);deadline=time.monotonic()+45
    for step in range(250):
        rem=deadline-time.monotonic()
        if rem<=0:raise TimeoutError('SEC')
        mat=csc_matrix(mat)
        res=milp(c,integrality=1,bounds=Bounds(off.astype(float),1),constraints=LinearConstraint(mat,low,high),
                 options=dict(threads=1,time_limit=rem,mip_rel_gap=0.))
        if res.status==2:return None
        if not res.success or res.fun-res.mip_dual_bound>.4:
            save(f'logs/timeout/milp_{time.time_ns()}.json',dict(task=TASK,lb=0 if getattr(res,'mip_dual_bound',None) is None else float(res.mip_dual_bound),upper=ub,message=res.message,cuts=step,key=qkey(hash_arr(a),[],hash_arr(cross),['SEC',req,hash_arr(ban) if ban is not None else None,k,deg])))
            raise TimeoutError(str(res.message))
        mask=res.x>.5;g=np.zeros_like(a,bool)
        g[i[mask],j[mask]]=True;g=g|g.T
        assert (g.sum(1)==2).all()
        nc,lab=connected_components(g,directed=False)
        if nc==1:
            w=[0]
            while len(w)<n:w.append(next(b for b in np.flatnonzero(g[w[-1]]) if b not in w))
            t=np.array(w,int);assert length(a,t)==round(res.fun)
            LOG.append(['SEC',hash_arr(a),length(a,t),step])
            return t
        for q in range(nc if nc>2 else 1):
            h=lab==q;mat=vstack([mat,csc_matrix(h[i]^h[j])]);low.append(2);high.append(np.inf)
    raise TimeoutError('SEC round limit')
def fixed_degree(d,l,p,g):
    p=np.array(p,int);g=np.array(g,int)
    if not feasible(l,p,g):return None
    if len(d)-len(p)<=1:
        w=vp(d,p);assert np.array_equal(degree(l,w),g);return w
    ids,a,cross,req,used=short(d,l,p)
    rem=g[ids]-used[ids]
    assert rem.min()>=0 and rem.max()<=2
    endpoints=2 if len(p)>1 else 0
    mixed=np.flatnonzero((rem==1)&(np.arange(len(ids))>=endpoints))
    ports=np.r_[np.arange(len(ids)),mixed];inside=rem<2
    inside[:endpoints]=rem[:endpoints]==0
    inside=np.r_[inside,np.zeros(len(mixed),bool)]
    mat=a[np.ix_(ports,ports)].copy()
    sides=l[ids[ports]]
    ban=~np.where(sides[:,None]==sides,inside[:,None]&inside,(~inside[:,None])&(~inside))
    link=req|set(zip(mixed,len(a)+np.arange(len(mixed))))
    for i,j in link:mat[i,j]=mat[j,i]=0;ban[i,j]=ban[j,i]=False
    tt=forced(mat,link,ban)
    if tt is not None:
        z=ports[tt];t=z[z!=np.roll(z,1)]
        assert len(t)==len(ids)
    else:t=exact_mip(a,cross,req,deg=rem)
    assert t is not None
    w=expand(d,p,ids,t);assert np.array_equal(degree(l,w),g)
    assert length(d,w)==spent(d,p)+length(a,t)
    return w
def fixed_set(d,l,p,t):
    p=np.array(p,int);assert np.array_equal(t[:len(p)],p)
    if len(d)-len(p)<=1:return t
    ids,a,cross,req,used=short(d,l,p)
    inv=np.full(len(l),-1);inv[ids]=np.arange(len(ids))
    ban=cross.copy()
    need=set(edges(t,l))-ex.path(p)
    for i,j in need:
        u=int(inv[i]);v=int(inv[j]);assert u>=0 and v>=0 and ban[u,v]
        ban[u,v]=ban[v,u]=False;req.add(ex.arc(u,v))
    w=forced(a,req,ban)
    if w is None:w=exact_mip(a,cross,req,ban)
    z=expand(d,p,ids,w)
    assert edges(z,l)==edges(t,l) and length(d,z)==spent(d,p)+length(a,w)
    return z
def fixed_k(d,l,p,k,opt,upper):
    k0=len(edges(opt,l))
    if k0==k:return opt
    ids,a,cross,req,used=short(d,l,p)
    target=k-int(used.sum())//2
    hi=length(d,upper)-spent(d,p);lo=length(d,opt)-spent(d,p);assert lo<=hi
    if lo==hi:return upper
    # Affine lower envelope of tilted integer objectives.
    slopes={k0-k:lo};seen=set()
    pen=(1 if k0>k else -1)*max(1,(hi-lo)//abs(k0-k)+1)
    for it in range(16):
        if pen in seen:break
        seen.add(pen)
        a2=a+abs(pen)*(cross if pen>=0 else ~cross)
        if (int(a2.max())*2+1)*len(a2)>=2**31:break
        t=forced(a2,req)
        if t is None:break
        value=length(a,t);slope=int(cross[t,np.roll(t,1)].sum())-target
        if slope==0:
            out=expand(d,p,ids,t);assert len(edges(out,l))==k
            return out
        lo=max(lo,value+pen*slope);assert lo<=hi
        if lo==hi:return upper
        slopes[slope]=value
        pos=[j for j in slopes if j>0];neg=[j for j in slopes if j<0]
        if not pos or not neg:
            pen=pen*2+np.sign(pen)
        else:
            a0=min(pos);b0=max(neg);mid=(slopes[b0]-slopes[a0])/(a0-b0)
            pen=int(np.rint(mid))
            if pen in seen:pen=int(np.floor(mid)) if int(np.floor(mid)) not in seen else int(np.ceil(mid))
    y=exact_mip(a,cross,req,k=target,ub=hi)
    assert y is not None
    out=expand(d,p,ids,y);assert len(edges(out,l))==k and lo<=length(a,y)<=hi
    return out
def component(d,l,p,w,t):
    p=np.asarray(p,int);t=np.asarray(t,int);w=np.asarray(w,int)
    legald(len(d),w,p);legald(len(d),t,p)
    e=edges(t,l);g=degree(l,t);v=length(d,w);b=length(d,t)
    assert v<=b
    c=w if e==edges(w,l) else (t if v==b else fixed_set(d,l,p,t))
    a=w if np.array_equal(g,degree(l,w)) else (c if v==length(d,c) or np.count_nonzero(g)<=3 else fixed_degree(d,l,p,g))
    h=fixed_k(d,l,p,len(e),w,a)
    assert np.array_equal(g,degree(l,a)) and edges(c,l)==e
    prices=[v,length(d,h),length(d,a),length(d,c),b]
    parts=np.diff(prices)
    assert parts.min()>=0 and sum(parts)==b-v
    return dict(cost=prices,parts=parts,w=[w,h,a,c,t],k=len(e),cross=e)
