"""Common physical states, true hand-offs and finite-lookahead controls."""
from .net import *
from .exact import dist,spent,cost
from .jobs import output
from collections import defaultdict
from .lines import active_sets
from .oracle import vp,allopt,length,init as initcpu,four,tailinfo,actions
from .jobs import batch
from .prices import *
from ..gpf5.roles import roles
from .suffix import details
from . import net
from . import lines as ctx
from .resources import lost
from .panels import split
from scipy.spatial import ConvexHull
def greedy(d,p,look=0):
    p=list(p);u=sorted(set(range(len(d)))-set(p))
    while u:
        a=d[p[-1],u]
        if look and len(u)>1:
            near=d[np.ix_(u,u)].copy();np.fill_diagonal(near,1<<45)
            a=a+near.min(1) if look==1 else a*2+near.min(1)
        p.append(u.pop(int(np.argmin(a))))
    return np.array(p)
def selected(tag):
    m=meta(tag);counts=dict(pilot=3,dev=4,cal=4,confirm=10,replica=8,ood=3,novel=3)
    return m.index[m.rank_draw<counts[tag]].tolist()
def inputs_for(tag,i):
    row=read(output(tag,'lines',i));w=np.array(row['w'])
    y=ctx.X[i];d=dist(y);sides={'O':w,'R':np.r_[0,w[:0:-1]],'P':ctx.T['P'][i],'L':ctx.T['L'][i],'N':greedy(d,[0])}
    return row,w,d,sides
def prepcommon(tag,ids):
    net.init();loc=R/tag
    if (loc/'shared_gpu.npz').exists():return
    rows=[];cases=[]
    for i in ids:
        row,w,d,sides=inputs_for(tag,i)
        for m in (5,8,12,20,25,40,50,75):
            for k,t in sides.items():
                rows.append(dict(i=i,m=m,src=k))
                cases.append(t[:-m])
    data=pd.DataFrame(rows);table(loc/'shared_index.csv',data)
    res={};x=ctx.X[data.i];pack=np.array([np.pad(c,(0,100-len(c)),constant_values=-1) for c in cases])
    for k in 'PL':
        y=roll(x,k,cases);scores=roll(x,k,cases,'one')
        res[k]=y;res[k+'scores']=scores
        for source in 'PL':
            h=data.src.eq(source).to_numpy()
            if k==source:assert np.array_equal(y[h],ctx.T[k][data.i[h]])
    npz(loc/'shared_gpu.npz',pref=pack,**res)
def waits(z,opt):
    return [int(np.flatnonzero(100*(z-z.min())<=e*opt)[0]) for e in EPS]
def quote(i):
    row,w,d,sides=inputs_for(TAG,i)
    opt=row['opt'];l=ctx.L[i,0];x=ctx.X[i]
    out=[];B=shortsets(x,l)['100']
    for r0 in ix[i]:
        h=F.iloc[r0];m=h.m;src=h.src;t=sides[src];p=t[:-m]
        u=np.sort(t[-m:]);c=p[-1];n=u[np.argmin(d[c,u])]
        if src in ['P','L']:paths=active_sets(row[src]['track'],t,len(p)-1)
        else:
            z=t if src in ('O','R') else vp(d,p)
            paths=allopt(d,p,z)[0]
        base=length(d,paths[0]);best=sorted({int(y[-m]) for y in paths});wait=sorted({list(y[-m:]).index(n) for y in paths})
        need=roles(l,p,u,paths)[n];req=B.intersection(*[eset(y) for y in paths])
        b6=any(n in e and set(e)<=set(u) for e in req) and n not in best
        b4=bool(need in (1,5) and n not in best and l[n]==l[c] and (d[c,u]==d[c,n]).sum()==1)
        if m<=12:
            cost=tailinfo(d,p)[2]
            assert np.array_equal(u[cost==base],best)
            vals=dict(zip(map(int,u),map(int,cost)))
            pos=four(d,l,p,u)[1][list(u).index(n)]
            assert list(np.flatnonzero(pos==pos.min()))==wait
            tau=waits(pos,opt)
        else:vals={z:base for z in best};tau=None
        zz={}
        for k,y in [('L',Y['L'][r0]),('P',Y['P'][r0]),('NN',greedy(d,p)),('look',greedy(d,p,1)),('half',greedy(d,p,2))]:
            legald(len(l),y,p)
            a=int(y[-m]);v=length(d,y)
            if a not in vals:vals[a]=length(d,vp(d,y[:len(p)+1]))
            assert (vals[a]==base)==(a in best) and base<=vals[a]<=v
            alt=next((j for j in best if j!=n),u[np.argsort(d[c,u])[1]])
            score=Y[k+'scores'][r0] if k in 'LP' else None
            zz[k]=dict(a=a,r=vals[a]-base,future=v-vals[a],full=v,hit=a in best,take=a==n,
                margin=None if score is None else float(score[n]-score[alt]),tour=y)
        out.append(dict(j=int(r0),m=int(m),src=src,nn=n,unique=(d[c,u]==d[c,n]).sum()==1,B4=b4,B6=b6,p=p,opt=opt,V=base,best=best,wait=wait,tau=tau,vals=vals,w=paths,results=zz))
    return dict(i=i,out=out)
def collect(tag,ids):
    rows=[]
    for i in ids:
        for s in read(output(tag,'common',i))['out']:
            for k,z in s['results'].items():
                rows.append(dict(i=i,m=s['m'],src=s['src'],k=k,b4=s['B4'],b6=s['B6'],wait=s['wait'][0],nn=s['nn'],nnopt=s['nn'] in s['best'],
                   a=z['a'],hit=z['hit'],take=z['take'],rpp=z['r']*100/s['opt'],tail=z['future']*100/s['opt'],gap=100*(z['full']/s['opt']-1),margin=z['margin']))
    table(R/tag/'common.parquet',rows)
def run(tag):
    global TAG,F,Y,ix
    TAG=tag;ctx.setup(tag)
    ids=selected(tag)
    if not (R/tag/'shared_gpu.npz').exists():
        prepcommon(tag,ids)
        # Keep CUDA isolated from the CPU worker group.
        os.execv(sys.executable,[sys.executable,'-B','-u','-m','pomo_lehd_interpretability.gpf8.shared',tag])
    F=tab(R/tag/'shared_index.csv');Y=load(R/tag/'shared_gpu.npz')
    ix=F.groupby('i').indices
    batch(tag,'common',quote,ids)
    collect(tag,ids)
if __name__=='__main__':run(sys.argv[1])
