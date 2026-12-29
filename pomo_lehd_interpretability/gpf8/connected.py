# Adapted from read-only gpf6/connected.py for the separate V7 workspace.
"""Connectivity separation before binary optimization, for hard terminal constraints.
All SEC rows are valid on a single undirected Hamiltonian cycle; every optimum is checked as such.
"""
from .oracle import *
from .cutflow import cutsets
from scipy.optimize import Bounds,LinearConstraint,milp
from scipy.sparse import csc_matrix,vstack
from scipy.sparse.csgraph import connected_components
def solve(a,cross,req,ban=None,k=None,deg=None,budget=100.,ub=None):
    start=time.monotonic()
    n=len(a);i,j=np.triu_indices(n,1)
    if ban is not None:
        allowed=~ban[i,j];i=i[allowed];j=j[allowed]
    forced=np.array([float(ex.arc(h,g) in req) for h,g in zip(i,j)])
    assert int(forced.sum())==len(req)
    w=a[i,j];e=len(i);idx=np.arange(e)
    incident=csc_matrix((np.ones(2*e),(np.r_[i,j],np.tile(idx,2))),shape=(n,e))
    mat=incident;lo=[2]*n
    if k is not None:mat=vstack([mat,csc_matrix(cross[i,j].astype(float))]);lo.append(int(k))
    if deg is not None:mat=vstack([mat,incident.multiply(cross[i,j])]);lo.extend(deg)
    hi=list(lo);seen=set();rows=[];mat=csc_matrix(mat)
    def add(v):
        u=v[i]^v[j];key=np.packbits(u).tobytes()
        if key in seen:return
        seen.add(key)
        rows.append(csc_matrix(u.reshape(1,-1).astype(float)));lo.append(2);hi.append(np.inf)
    arr=np.zeros_like(a,float);lb=0.;step=0;mode=0
    key=qkey(hash_arr(a),[],hash_arr(cross),['SEC2',req,hash_arr(ban) if ban is not None else None,k,deg])
    stop='iterations'
    while step<320:
        step+=1
        if rows:
            mat=csc_matrix(vstack([mat,*rows]));rows.clear()
        rem=budget-(time.monotonic()-start)
        if rem<=0:stop='time';break
        r=milp(w,integrality=mode,bounds=Bounds(forced,1.),constraints=LinearConstraint(mat,lo,hi),
            options=dict(threads=1,time_limit=rem,mip_rel_gap=0.))
        if r.status==2:return None
        if getattr(r,'mip_dual_bound',None) is not None and np.isfinite(r.mip_dual_bound):lb=max(lb,float(r.mip_dual_bound))
        if not r.success:stop=r.message;break
        arr[i,j]=arr[j,i]=r.x
        if not mode:
            for v in cutsets(arr,step%n):add(v)
            if rows:continue
            mode=1;continue
        if abs(r.mip_dual_bound-r.fun)>.4:stop='bound';break
        adj=arr>.5;assert (adj.sum(1)==2).all()
        nc,comp=connected_components(adj,directed=False)
        if nc>1:
            for h in range(nc):add(comp==h)
            assert rows
            continue
        path=[0]
        while len(path)<n:path.append(next(b for b in np.flatnonzero(adj[path[-1]]) if b not in path))
        t=np.asarray(path,int);v=length(a,t)
        assert v==round(r.fun) and all(adj[h,g] for h,g in req)
        if ban is not None:assert not (ban&adj).any()
        val=(adj&cross).sum(1)
        if k is not None:assert val.sum()==2*k
        if deg is not None:assert np.array_equal(val,deg)
        if ub is not None:assert v<=ub
        LOG.append(['SEC2',key,v,step,len(seen),float(r.mip_dual_bound)])
        return t
    msg=dict(query=key,task=TASK,lower=lb,upper=ub,reason=stop,niter=step,cuts=len(seen),elapsed=time.monotonic()-start)
    save(f'logs/timeout/sec2_{key}_{time.time_ns()}.json',msg)
    raise TimeoutError(str(msg))