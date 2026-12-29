# Adapted from read-only gpf6/state.py for the separate V8 workspace.
"""Physical state labels. Every cost is a full integer cycle unless explicitly named suffix."""
from .restricted import *
from ..gpf4 import repair
from ..gpf4.four import classify
from ..gpf5.horizon import grid
from scipy.special import softmax
def one_cell(d,l,p,u,nd,ix):
    nd=int(nd);others=u[u!=nd];now=ix<2;use=ix%2==0
    if not len(others):
        if now and ((l[p[-1]]!=l[nd] or l[p[0]]!=l[nd])==use):return dict(status='exact',value=int(d[p[-1],nd]+d[nd,p[0]]),suffix=[nd])
        return dict(status='impossible')
    cross=l[others]!=l[nd];home=l[p[0]]!=l[nd]
    if now:valid=(((l[p[-1]]!=l[nd])|cross)==use).any()
    elif use:valid=cross.any() or home
    else:valid=(~cross).sum()>=1+int(home)
    if not valid:return dict(status='impossible')
    try:a=expanded.target_fast(d,l,p,u,nd,now,use)
    except (TimeoutError,RuntimeError,AssertionError):
        repair.tsp=tsp
        a=repair.target(d,l,p,u,nd,now,use)
    y=np.r_[p,a['suffix']]
    legald(len(l),y,p)
    assert (y[len(p)]==nd)==now and (degree(l,y)[nd]>0)==use and length(d,y)==a['value']+spent(d,p)
    return a
def code(l,y,j,nd):
    pos=int(np.argmax(y==nd))
    return 2*int(y[j+1]!=nd)+int(l[nd]==l[y[pos-1]]==l[y[(pos+1)%len(y)]])
def fourstate(d,l,p,nd,w,known=()):
    p=np.asarray(p,int);u=np.sort(w[len(p):]);m=len(u);nd=int(nd)
    off=spent(d,p);val=length(d,w);cert=[]
    if m<=12:
        mat,pos=four(d,l,p,u);ix=int(np.searchsorted(u,nd));a=cells(mat[ix]);nc=cells(mat[ix],False)
        assert a.min()+off==val
        extra=dict(no_close=nc,positions=pos[ix])
    else:
        found={code(l,w,len(p)-1,nd):dict(status='exact',value=val-off,suffix=w[len(p):])}
        for y in known:
            q=code(l,y,len(p)-1,nd)
            if q not in found:found[q]=dict(status='exact',value=length(d,y)-off,suffix=y[len(p):])
        for c in range(4):cert.append(found[c] if c in found else one_cell(d,l,p,u,nd,c))
        a=np.array([b.get('value',INF) for b in cert]);extra={}
    assert min(a)+off==val
    a=classify(a);a['certs']=cert
    return dict(**a,**extra)
def price(d,l,p,nd,w,opts=None):
    p=np.asarray(p,int);nd=int(nd);n=len(d)
    assert nd not in p
    u=w[len(p):];v=length(d,w)
    used=bool(degree(l,w)[nd]);lab=roles(l,p,u,opts if opts is not None else [w])[nd]
    t=None;other=None
    if lab==3:other=v
    elif lab<=2:
        if len(u)<=12:
            mat,_=four(d,l,p,u)
            a=cells(mat[int(np.argmax(u==nd))]);other=int(a[int(used)::2].min()+spent(d,p))
        else:
            other,t=early.relaxed(d,l,p,nd,'avoid' if used else 'use')
            if t is None:
                obj=fourstate(d,l,p,nd,w)
                item=min((e for e in obj['certs'][int(used)::2] if e['status']=='exact'),key=lambda e:e['value'])
                other=item['value']+spent(d,p);t=np.r_[p,item['suffix']]
            assert length(d,t)==other and (degree(l,t)[nd]>0)!=used
        assert other>=v
        if opts is not None:assert other>v
    ve,v0=(v,other) if used else (other,v)
    return dict(VE=ve,V0=v0,price=None if other is None else v0-ve,alt=t,code=int(lab if other!=v else 3))
def position(d,l,p,nd,opts):
    v=length(d,opts[0]);m=len(d)-len(p);places=[int(np.argmax(w==nd))-len(p) for w in opts]
    return (min(places),max(places))
def active_sets(z,t,j):
    a=z['sets'];k=max((r for r in a if int(r)<=j),key=int)
    ok=[np.asarray(w,int) for w in a[k]['tours'] if np.array_equal(w[:j+1],t[:j+1])]
    assert ok
    return ok
