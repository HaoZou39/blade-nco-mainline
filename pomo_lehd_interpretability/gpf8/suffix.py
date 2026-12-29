"""All action/duty values from integer path DP. Only feasible branches leave this module."""
import numpy as np
from numba import njit
INF=1<<55
@njit(cache=True)
def paired(d,events):
    # rows 0..m-1 are available, row m is c, m+1 home
    m=len(d)-2;h=1<<m
    f=np.full((h,m,2),INF,np.int64)
    for j in range(m):f[0,j,int(events[j,m+1])]=d[j,m+1]
    for mask in range(1,h):
        for j in range(m):
            if mask&(1<<j):continue
            for k in range(m):
                if mask&(1<<k):
                    r=mask^(1<<k);a=int(events[j,k])
                    v=d[j,k]+f[r,k,0]
                    if v<f[mask,j,a]:f[mask,j,a]=v
                    v=d[j,k]+f[r,k,1]
                    if v<f[mask,j,1]:f[mask,j,1]=v
    out=np.full((m,2),INF,np.int64)
    for j in range(m):
        b=int(events[m,j]);r=h-1-(1<<j)
        out[j,b]=min(INF,d[m,j]+f[r,j,0])
        out[j,1]=min(out[j,1],d[m,j]+f[r,j,1])
    return out
def details(d,l,p,u,n,j,e=None):
    from .exact import spent
    ids=np.r_[u,p[-1],p[0]]
    mat=d[np.ix_(ids,ids)]
    if e is None:
        ev=((ids[:,None]==n)|(ids==n))&(l[ids,None]!=l[ids])
    else:
        a,b=e
        ev=(ids[:,None]==a)&(ids==b);ev=ev|ev.T
    z=paired(mat,ev.astype('i1'));off=spent(d,p)
    return unpack(z,u,n,j,d[p[-1],u],off)
def unpack(z,u,n,j,dist,off):
    ids=np.asarray(u);qn=ids==n;qj=ids==j
    now=z[qn][0];later=z[~qn].min(0);alt=z[qj][0];cost=z.min(1)
    def val(b):return int(b)+off if b<INF else None
    def sub(a,b):return int(a)-int(b) if max(a,b)<INF else None
    a,b=z.min(0)
    T=sub(now.min(),alt.min());T0=sub(now[0],alt[0])
    local=int(dist[qj][0]-dist[qn][0])
    future=int(now.min()-dist[qn][0])-int(alt.min()-dist[qj][0])
    assert T==future-local
    gamma=None if T0 is None else T-T0
    if gamma is not None:assert gamma==sub(alt[0],alt.min())-sub(now[0],now.min())
    best=ids[cost==cost.min()].tolist()
    return dict(u=ids,best=best,cost=cost+off,V=val(cost.min()),NE=val(now[1]),N0=val(now[0]),DE=val(later[1]),D0=val(later[0]),
        V0=val(a),VE=val(b),price=sub(a,b),T=T,T0=T0,gamma=gamma,local=local,future=future,
        advantage=int(np.partition(cost,1)[1]-cost.min()),startcost=int(off),finite=bool(z[qn].max()<INF and later.max()<INF),
        restore=bool(now[0]<later[0]<INF),forced=bool(a==INF),forbidden=bool(b==INF),J0=val(alt[0]),JE=val(alt[1]))
