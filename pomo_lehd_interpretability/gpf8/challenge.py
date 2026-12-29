"""Outcome-blind single remote swap screening. Neural libraries are never used for selection."""
from .base import *
from .panels import split,features3,math,canonical,families,points,normalize,cdist
from .prices import shortsets,arc
from .exact import dist,spent
from .jobs import batch,output
from .suffix import paired,details,unpack,INF
from .oracle import tailinfo,trace_tail,init,tail,allopt,vp,length,four
from collections import Counter
SIZES=[5,8,10,12,15]
# Random pairs considered per root. Full 100-city identity is unique to its own block.
DESIGNS={'pilot':(8,16,6,3),'dev':(40,50,15,6),'cal':(20,50,12,6),'confirm':(40,150,20,10),'replica':(24,125,17,9),'ood':(16,48,8,4)}
def gp3(x):
    z=(np.array(features3(x))-math.mu)/math.sd
    a,b,w=z;h=max(0,min(a,-b))
    return dict(z=z,h=h,H=int(h>0),F=float(math.price(*z)))
def draw(tag,i,b):
    r=rng('challenge',tag,i);kind=b%5
    if tag=='ood':
        from .panels import ood,OOD
        return ood(b%4,r,100),OOD[b%4]
    if kind<4:
        y,f=points(KEY+'/swap/'+tag+'/'+str(i),kind,1)
        return y[0],f.family[0]
    # Mirrored sockets in a split cluster. Both edges adjacent to the exchanged
    # city have exactly the same rounded cost, in either orientation.
    gap=r.uniform(.23,.6);scale=(1-gap)/2
    x=np.empty((100,2))
    x[:,0]=r.uniform(.03,scale,100)
    x[:,1]=r.uniform(.06,.94,100)
    x[:40,0]=1-x[:40,0]
    x[1:3,0]=r.uniform(1-scale,.98);x[1,1]=r.uniform(.05,.37);x[2,1]=1-x[1,1]
    x[3:5,1]=.5
    x=np.rint(x*2**21)/2**21
    return x.astype('f'),'mirror'
def greedy_prefix(d,c,C,u,v,mirror):
    pool=set(range(len(d)))-set(C)-{0,c,u,v}
    # place the differing point between common neighbours, then build a shared legal prefix
    if mirror:h,g=3,4
    else:
        h,g=sorted(pool,key=lambda i:(int(d[i,u]+d[i,v])+2*abs(int(d[i,u]-d[i,v])),i))[:2]
    pool.remove(h);pool.remove(g)
    a=[0];free=np.zeros(len(d),bool);free[list(pool)+[h]]=True
    while free.any():
        k=int(np.where(free,d[a[-1]],INF).argmin());free[k]=False;a.append(k)
        if k==h:a.append(g)
    if a[-1]==g:
        a=a[:1]+a[:0:-1]
        h,g=g,h
    j=a.index(h)
    return [np.array([*a[:j+1],q,*a[j+1:],c]) for q in [v,u]]
def geomok(d,c,n,j,C,w,radius):
    for q in [c,n,j]:
        peers=[i for i in C if i!=q]
        if d[q,w]<=np.sort(d[q,peers])[radius-1]:return False
    return True
def build(x,l,d,c,n,j,C,u,v,kind,edge,mir,protect):
    ps=greedy_prefix(d,c,C,u,v,mir);rows=[]
    for p,q in zip(ps,[u,v]):
        ids=np.sort([*C,q])
        assert len(set(p)|set(ids))==len(x) and len(p)+len(ids)==len(x)
        a=details(d,l,p,ids,n,j)
        b=details(d,l,p,ids,n,j,edge) if edge else None
        mat,pos=four(d,l,p,ids)
        from .oracle import cells,INF as unreachable
        cell=cells(mat[np.argmax(ids==n)])
        assert [None if z>=unreachable else int(z)+spent(d,p) for z in cell]==[a[k] for k in ['NE','N0','DE','D0']]
        z=pos[np.argmax(ids==n)]+spent(d,p);assert min(z)==a['V']
        wait=np.flatnonzero(z==a['V'])
        rows.append(dict(p=p,role=a,edge=b,positions=z,wait=wait))
    assert np.array_equal(ps[0][-2:],ps[1][-2:])
    tier='C0' if spent(d,ps[0])==spent(d,ps[1]) else 'C1'
    if mir:assert tier=='C0'
    assert all(geomok(d,c,n,j,C,q,protect) for q in (u,v)) or kind=='M6'
    return dict(kind=kind,c=c,n=n,j=j,u=u,v=v,C=C,m=len(C)+1,e=edge,pair=rows,tier=tier,protect=protect)
def sgn(a):return 2 if a is None else int(np.sign(a))
def search(x,l,d,family,r,m,tries,log):
    res={};nb=np.argsort(d,axis=1,kind='stable');mir=family=='mirror'
    groups=[np.flatnonzero((l==k)&(np.arange(len(x))>0)) for k in [0,1]]
    if mir:groups=[np.arange(40,100)]
    groups=[g for g in groups if len(g)>=5]
    protect=1 if m==5 else 2
    for it in range(tries):
        log['common_attempts']+=1
        side=groups[it%len(groups)];other=np.flatnonzero(l!=l[side[0]])
        if len(other):
            rank=side[np.argsort(d[side][:,other].min(1))]
            c=int(r.choice(rank[:min(14,len(rank))] if it%3 else rank))
        else:c=int(r.choice(side))
        free=[q for q in nb[c,1:] if q>0 and (not mir or q>4)]
        # Mix nearest neighbours, wider local alternatives and distant nodes.
        sz=min(m-1,int(r.integers(3,max(4,m))))
        sel=np.array([i for i in free if l[i]==l[c]])
        k0=min(len(sel),int(r.integers(0,min(10,len(sel)-2))))
        t0=int(r.choice([0,k0]))
        close=r.choice(sel[t0:min(len(sel),t0+int(r.integers(sz+1,sz+21)))],min(sz,len(sel)-t0),replace=False)
        pool=sorted(set(free)-set(close))
        same=[q for q in pool if l[q]==l[c]];dif=[q for q in pool if l[q]!=l[c]]
        q=len(close)
        if it%3==0 and len(same)>=m-q-1:pool=same
        C=np.sort(np.r_[close,r.choice(pool,m-q-1,replace=False)]).astype(int)
        local=C[np.argsort(d[c,C],kind='stable')];n=int(local[0])
        if l[c]!=l[n] or d[c,n]==d[c,local[1]]:log['nn_fail']+=1;continue
        if mir:remote=[1,2]
        else:
            candidates=np.array([a for a in free if a not in C and d[c,a]>d[c,n]])
            if len(candidates)<2:log['no_remote']+=1;continue
            remote=r.choice(candidates,min(13,len(candidates)),replace=False)
            if len(dif):remote=np.unique(np.r_[remote,r.choice(dif,min(4,len(dif)),replace=False)])
        grid=[]
        for w in remote:
            if w in C or d[c,w]<=d[c,n]:continue
            u=np.sort(np.r_[C,w]);ids=np.r_[u,c,0]
            ev=((ids[:,None]==n)|(ids==n))&(l[ids,None]!=l[ids])
            z=paired(d[np.ix_(ids,ids)],ev.astype('i1'));log['oracle_calls']+=1
            v=z.min(1);best=u[v==v.min()]
            if len(best)!=1 or best[0]==w:log['tie_or_third']+=1;continue
            grid.append((w,u,z,best[0]))
        if len(grid)<2:continue
        first=[z for z in grid if z[-1]==n];nexts=[z for z in grid if z[-1]!=n]
        if not first:continue
        for u,ua,za,_ in first:
            for v,ub,zb,j in nexts+first:
                if v==u:continue
                if j==n:j=local[1]
                if j not in local[:min(5,len(local))] or l[j]!=l[c]:continue
                good=all(geomok(d,c,n,j,C,w,protect) for w in (u,v))
                A=unpack(za,ua,n,j,d[c,ua],0);B=unpack(zb,ub,n,j,d[c,ub],0)
                flip=B['best']==[j];a=sgn(A['price']);b=sgn(B['price'])
                def add(what,e=None):
                    if what in res:return
                    log['found_'+what]+=1
                    res[what]=build(x,l,d,c,n,j,C,u,v,what,e,mir,protect)
                if not good:
                    if flip:add('M6')
                    continue
                log['eligible']+=1
                if not flip:
                    if a==b and a in [-1,1]:add('M3')
                    elif a*b==-1:add('M2')
                    continue
                if a==-1 and b==1 and B['restore'] and B['finite'] and B['T0']<0 and A['T0'] is not None and A['T0']<0 and not A['finite']:add('E1wide')
                if a==-1 and b==1 and A['finite'] and A['restore'] and B['restore'] and B['finite'] and B['T0']<0 and A['T0'] is not None and A['T0']<0:add('E1')
                elif b==1:add('E2')
                if B['T0'] is not None and B['T0']>0 and A['T0'] is not None and A['T0']<0:add('M8')
                if a==b and a in [-1,1]:
                    changed=False
                    for h in C:
                        if h==n or l[h]!=l[n] or h not in nb[n,1:11] and n not in nb[h,1:11]:continue
                        edge=arc(n,h)
                        aa=details(d,l,[0,c],ua,n,j,edge);bb=details(d,l,[0,c],ub,n,j,edge);log['edge_calls']+=2
                        if sgn(aa['price'])!=sgn(bb['price']):changed=True
                        if sgn(aa['price'])==-1 and sgn(bb['price'])==1 and bb['restore'] and bb['finite'] and aa['restore'] and aa['finite'] and aa['T0'] is not None and aa['T0']<0 and bb['T0'] is not None and bb['T0']<0:add('S1',edge)
                        elif sgn(bb['price'])==1:add('S2',edge)
                    if not changed:add('M1');add('M7')
        if {'E1','S1','M1','M3'}<=res.keys():break
    return res
def one(i):
    b=i//N;g=rng('try',TAG,i);x,f=draw(TAG,i,b);l=split(x)[0];d=dist(x)
    m=[5,8,8,10,5,8,10,12,5,8][i%10]
    if i%60==19:m=15
    tries={5:24,8:18,10:9,12:4,15:1}[m]
    log=Counter();res=search(x,l,d,f,g,m,tries,log)
    return dict(i=i,x=x,l=l,block=b,family=f,coord=hash_arr(x),canonical=canonical(x),m=m,gp=gp3(x),cases=res,screen=log)
def setup(tag):
    global N,TAG
    TAG=tag;N=DESIGNS[tag][1];check(tag);init()
    paired(np.zeros((7,7),np.int64),np.zeros((7,7),np.int8))
    x,f=draw(tag,0,0);split(x);gp3(x)
    four(dist(x),split(x)[0],np.arange(95),np.arange(95,100))
def main(tag,count=None):
    setup(tag);b,n,t,h=DESIGNS[tag]
    num=b*n if count is None else count
    batch(tag,'swap',one,range(num))
    counts=Counter();tiers=Counter();st=Counter()
    for i in range(num):
        row=read(output(tag,'swap',i))
        counts.update(row['cases'].keys());st.update(row['screen'])
        for k,g in row['cases'].items():tiers[k+'_'+g['tier']]+=1
    report=dict(roots=num,counts=counts,tiers=tiers,screen=st)
    print(report);save(R/tag/'swap_screen.json',report)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else None)
