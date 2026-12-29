"""New, independent factorial graphs. Local variants move c only, without rescaling."""
from .design import *
from . import challenge
from .bounds import public
from . import net
from .oracle import tailinfo
N={'pilot':32,'dev':320,'cal':160,'confirm':400,'replica':200,'ood':128,'novel':64}
def pointset(tag,i,b):
    if tag in ('ood','novel'):
        from .novel import ood,OOD
        j=b%4 if tag=='ood' else 4+b%2
        return ood(j,rng('axis',tag,i),100),OOD[j]
    return draw('factor-'+tag,i,b)
def oneaxis(i):
    b=i//8;r=rng('axis',TAG,i);x,f=pointset(TAG,i,b);l=split(x)[0];d=dist(x)
    log=Counter();m=[5,8,8,10,5][i%5];z=search(x,l,d,f,r,m,15 if m<=8 else 7,log)
    base=dict(i=i,block=b,family=f,x=x,l=l,m=m,canonical=canonical(x),log=log)
    g=next((z[k] for k in ('E1','S1','M1','M8','E2','S2','M3','M2') if k in z),None)
    if g is None:return dict(**base,fail='no protected pair')
    c,n,j,u,v=[g[k] for k in 'cnjuv'];C=g['C'].tolist();p=g['pair'][0]['p'];assert c!=0
    P=[u,*[w for w in p[1:-2] if geomok(d,c,n,j,C,w,g['protect'])]]
    assert v in P
    prefix={}
    for w in P:
        a=p.copy()
        if w!=u:a[a==w]=u
        prefix[w]=a
    candidate=[];direction=x[n].astype('d')-x[j];direction/=np.linalg.norm(direction)
    for mag in (-.35,-.15,-.06,-.02,-.005,0,.005,.02,.06,.15,.35):
        y=x.copy();y[c]+=mag*direction*d[c,n]/1e6
        if not np.all((y>=0)&(y<=1)):continue
        l0=split(y)[0]
        if not np.array_equal(l0,l) and not np.array_equal(l0,1-l):continue
        d0=dist(y);a=d0[c,j]-d0[c,n]
        if d0[c,n]>=min(d0[c,[w for w in C if w!=n]]) or d0[c,n]>=min(d0[c,P]):continue
        candidate.append((a,mag,y))
    chosen=sorted(candidate,key=lambda t:t[0])
    x0=next(t for t in chosen if t[1]==0)
    cond=[x0]
    if chosen[-1][0]>chosen[0][0]:cond+=[chosen[0],chosen[-1]]
    data=[];future={};coords=[];witness=[]
    for h,(a,mag,y) in enumerate(cond):
        d0=dist(y);wstar=vp(d0,[0]);opt=length(d0,wstar);witness.append(wstar)
        grp=[];coords.append(y)
        for node in P:
            A=prefix[node];U=np.sort(C+[node]);q=details(d0,l,A,U,n,j)
            mat,pos=four(d0,l,A,U);wait=pos[list(U).index(n)]
            if h==0:future[int(node)]=q['future']
            assert q['local']==a and q['future']==future[int(node)] and q['T']==q['future']-a
            assert np.array_equal(d0[np.ix_(U,U)],d[np.ix_(U,U)]) and np.array_equal(d0[U,0],d[U,0])
            if h and len(data)>0:assert np.array_equal(np.delete(y,c,0),np.delete(x,c,0))
            grp.append(dict(id=node,p=A,q=q,a=a,mag=mag,wait=np.flatnonzero(wait==wait.min()),opt=opt))
        data.append(grp)
    low,high=min(future,key=future.get),max(future,key=future.get)
    return dict(**base,kind=g['kind'],c=c,n=n,j=j,C=C,coords=coords,steps=data,low=low,high=high,ws=witness,spread=future[high]-future[low])
def axisrows(tag):
    for i in range(N[tag]):
        g=read(output(tag,'axes',i))
        if 'fail' in g:continue
        for b,rec in enumerate(g['steps']):
            for h in rec:
                q=h['q']
                row=dict(i=i,block=g['block'],family=g['family'],kind=g['kind'],m=g['m'],level=b,node=h['id'],low=h['id']==g['low'],high=h['id']==g['high'],move=h['mag'],c=g['c'],n=g['n'],j=g['j'],opt=h['opt'],base=g['steps'][0][0]['opt'],wait=h['wait'][0],best=q['best'],unique=len(q['best'])==1,**{s:q[s] for s in ['T','T0','price','local','future','gamma','advantage']})
                yield row,g['coords'][b],h['p'],q
def infer(tag):
    net.init();rows=[];idx=defaultdict(list)
    for row,x,p,q in axisrows(tag):idx[row['m']].append((row,x,p,q))
    with net.torch.inference_mode():
        for m,gg in idx.items():
            for offset in range(0,len(gg),128):
                ss=gg[offset:offset+128];ind=net.padded(len(ss))
                x=np.array([s[1] for s in ss],'f')[ind];ps=np.array([s[2] for s in ss])[ind]
                for k in 'LP':
                    legal,s,a,ties=public(k,x,ps)
                    for j,(r0,_,_,q) in enumerate(ss):
                        u=legal[j];c=np.array(q['cost']);assert np.array_equal(u,q['u'])
                        n,j0=[list(u).index(r0[h]) for h in ('n','j')]
                        v=c[list(u).index(a[j])]-q['V']
                        rows.append(dict(**r0,k=k,M=s[j,n]-s[j,j0],action=a[j],tie=ties[j],r=v,common_pp=100*v/r0['base'],own_pp=100*v/r0['opt']))
    table(R/tag/'axes.parquet',rows);net.verify()
if __name__=='__main__':
    tag=sys.argv[1];TAG=tag;check(tag)
    if not (R/tag/'axes_index.csv').exists():
        init();pointset(tag,0,0);batch(tag,'axes',oneaxis,range(N[tag]))
        df=pd.DataFrame([{k:z.get(k) for k in ['i','block','family','m','canonical','fail','spread']} for i in range(N[tag]) for z in [read(output(tag,'axes',i))]])
        assert df.canonical.is_unique
        table(R/tag/'axes_index.csv',df)
    infer(tag)
