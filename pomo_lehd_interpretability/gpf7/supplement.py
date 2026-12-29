from .shared import *
from .state import active_sets
from . import near
from .resources import dyn,globalprice
from .prices import *
from .oracle import step_trace
from . import exact
from . import state as st
from .suffix import details
from .challenge import geomok,greedy_prefix
def edgeaudit(d,l,x,p,paths,B):
    u=paths[0][len(p):];v=length(d,paths[0])
    st0=ex.path(p);all_used=set.union(*(eset(w) for w in paths));required=set.intersection(*(eset(w) for w in paths))
    pool=set.union(*B.values())
    y=x[u];g=cdist(y,y);i,j=np.triu_indices(len(u),1)
    local={arc(u[i[z]],u[j[z]]) for z in np.argsort(g[i,j])[:len(u)] if l[u[i[z]]]==l[u[j[z]]]}
    B['dynamic']=local
    pool|=local
    allowed=set(u)|{p[-1],p[0]}
    out=[]
    for q in sorted(pool):
        use=all_used.__contains__(q)
        a=b=None
        if q in st0:kind='fixed';a=v
        elif not set(q)<=allowed or q==arc(p[0],p[-1]):kind='impossible';b=v
        else:
            a=length(d,blocks(d,l,p,req=[q])) if not use else v
            b=length(d,blocks(d,l,p,bs={q})) if q in required else v
            kind='required' if b>v else 'unused' if a>v else 'tie'
            assert v==min(a,b) and (kind=='required')==(q in required)
        out.append([q,kind,None if a is None else a-v,None if b is None else b-v,[k for k in B if q in B[k]]])
    return out
def challenge_long(d,l,x,t,m,r):
    # Preselect a connected local conflict and evaluate remote candidates with Concorde.
    n=len(d);p0=t[:-m];c=p0[-1];u=t[-m:];s=p0[0]
    rank=u[np.argsort(d[c,u])];q=rank[0];z=rank[-1];C=u[u!=z];j=rank[1]
    outside=sorted(set(p0[1:-2])-set(C))
    pool=[i for i in outside+[z] if geomok(d,c,q,j,C,i,2)]
    if len(pool)<2:return dict(status='support')
    take=r.choice(pool,min(6,len(pool)),replace=False)
    base=[]
    for v in take:
        pp=np.r_[0,sorted(set(range(n))-{0,c,v}-set(C)),c].astype(int)
        w=vp(d,pp);best=allopt(d,pp,w)[0]
        act=sorted(set(t[-m] for t in best))
        base.append(dict(remote=v,act=act,duty=int(roles(l,pp,w[-m:],best)[q]),w=w))
    pair=None
    for a in base:
        for b in base:
            if len(a['act'])==len(b['act'])==1 and a['act']==[q] and b['act'][0]!=q and b['act'][0] in C:
                j=b['act'][0]
                if all(geomok(d,c,q,j,C,w['remote'],2) for w in (a,b)):
                    pair=(a,b);break
        if pair:break
    if pair is None:return dict(status='no reversal',attempts=base)
    ps=greedy_prefix(d,c,C,a['remote'],b['remote'],False);rows=[]
    for h,(p,k) in enumerate(zip(ps,pair)):
        w=vp(d,p);u=np.sort(w[-m:]);v=length(d,w)
        vals={int(g):length(d,vp(d,np.r_[p,g])) for g in u}
        assert [g for g in vals if vals[g]==v]==k['act']
        a0=st.fourstate(d,l,p,q,w)
        j0=blocks(d,l,np.r_[p,j],us={q})
        t0=None if j0 is None or a0['N0'] is None else a0['N0']+spent(d,p)-length(d,j0)
        T=vals[q]-vals[j]
        assert (T>0)==bool(h)
        rows.append(dict(p=p,price=a0['EndpointValue'],cells=[a0[b] for b in ['NE','N0','DE','D0']],b5=a0['B5_finite'],cost=vals,w=w,T=T,T0=t0))
    a,b=rows
    E1=bool(a['price'] is not None and a['price']<0 and b['price'] is not None and b['price']>0 and b['b5'] and b['T0'] is not None and b['T0']<0 and l[q]==l[c])
    return dict(status='E1' if E1 else 'other',attempts=base,A=a,B=b,n=q,j=j)
def supplement(i):
    row,w,d,sides=inputs_for(TAG,i);x=ctx.X[i];l=ctx.L[i,0];r=rng('sup',TAG,i)
    out=dict(i=i)
    for k in 'PL':
        t=sides[k];z=read(output(TAG,'resources',i))[k]['a']
        q=row[k]['track'];opts=row['opt']
        waits=[];rivals=[];setvals=[]
        for h in z['steps']:
            j=h['j'];p=t[:j+1];m=h['m'];n=h['nn'];a=h['a'];c=h['c']
            if not h['B4'] and not (h['B6'] and m<=12) and j not in [24,49,74,87,91,94]:continue
            paths=active_sets(q,t,j)
            if m<=12:
                g=four(d,l,p,np.sort(t[j+1:]))[1][list(np.sort(t[j+1:])).index(n)]
                b=globals()['waits'](g,opts)
                waits.append(dict(j=j,wait=b,lower=b,complete=True))
            elif h['B4']:
                b=near.solve(d,l,p,n,paths[0],opts,h['vals']['nn_regret'],limit=600)
                waits.append(dict(j=j,**b))
            if m>=2:
                if len(h['best'])>1:adv=0
                else:
                    y=near.unused(d,p,set(h['best']))
                    adv=length(d,y)-h['V']
                    assert adv>0
                rivals.append(dict(j=j,adv=adv))
            if m in [5,8,12]:setvals.append(dict(m=m,values=edgeaudit(d,l,x,p,paths,shortsets(x,l))))
        alt=[]
        for rank,l2 in enumerate(ctx.L[i,1:],1):
            comp=component(d,l2,[0],w,t)
            B=shortsets(x,l2)['100'];u=dyn(d,l2,t,q,B,False,k,extra=True)
            price=globalprice(d,l2,t,comp,u['U'],u['B'])
            alt.append(dict(rank=rank,comp=comp,globalparts=price,n_u=len(u['U']),n_b=len(u['B'])))
        out[k]=dict(waits=waits,alt=alt,rivals=rivals,setvals=setvals)
    m=[20,25,40,50,75][i%5]
    out['long']=dict(m=m,**challenge_long(d,l,x,sides['L'],m,r))
    return out
def run(tag):
    global TAG
    TAG=tag;ctx.setup(tag)
    subs=dict(pilot=1,dev=1,cal=1,confirm=4,replica=3,ood=1)
    ids=ctx.M.index[ctx.M.rank_draw<subs[tag]]
    batch(tag,'supplement',supplement,ids)
if __name__=='__main__':run(sys.argv[1])
