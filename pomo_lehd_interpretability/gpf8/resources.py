from .lines import *
from . import lines as ctx
from .prices import *
def lost(l,p,u):
    # Feasible future incidences in a complete graph: c-U, U-U, U-s. Once one edge
    # c-a is selected only c-(U-a), a-s can disappear, except when c=s.
    c=p[-1];a=u[0];s=p[0]
    if len(u)<=1:return set(),set()
    lostedges={arc(c,b) for b in u[1:]}|{arc(a,s)} if len(p)>1 else set()
    # All vertices in each crossing edge which disappears are potential losses.
    cand=set()
    for h,g in lostedges:
        if l[h]!=l[g]:cand.update([h,g])
    after=set()
    for h in cand:
        if h in p[1:-1]:continue
        if h==c:
            if l[h]==l[p[-2]]==l[a]:after.add(h)
        elif h==s:
            if l[h]==l[p[1]] and (l[u[1:]]==l[h]).all():after.add(h)
        elif h==a:
            if l[h]==l[c] and (l[u[1:]]==l[h]).all():after.add(h)
        elif l[h]==l[s] and (l[u]==l[h]).all():after.add(h)
    return after,lostedges
def loss(d,l,p,v,paths,us,bs,ub=None):
    if not us and not bs:return 0,None
    for w in paths:
        if not (eset(w)&bs) and not any(degree(l,w)[i] for i in us):return 0,None
    y=blocks(d,l,p,us,bs)
    if y is None:
        assert ub is None
        return None,None
    delta=length(d,y)-v
    assert delta>=0 and (ub is None or delta<=ub),(delta,ub)
    return delta,y
def dyn(d,l,t,q,B,deep,k,extra=False):
    n=len(l);v=q['V'];opt=v[0];gap=v[-1]-opt;rg=np.diff(v);out=[];proof=[]
    us=set();bs=set();evu=set();evb=set();two=[];last=set();lastb=set()
    actual=eset(t);deg=degree(l,t);union=set();bad=set();hist=set()
    flags0=None;price_memo={}
    for j in range(n-1):
        p=t[:j+1];u=t[j+1:];s=p[0];c=p[-1];a=u[0];m=len(u)
        opts=active_sets(q,t,j)
        assert opts and all(length(d,w)==v[j] for w in opts)
        flags=roles(l,p,u,opts)
        if not j:flags0=flags.copy()
        necessary=set(np.flatnonzero(np.isin(flags,[1,5])))
        short=B.intersection(*[eset(w) for w in opts])
        evu|=necessary;evb|=short
        best=sorted({int(w[j+1]) for w in opts})
        r=rg[j];assert (a in best)==(r==0)
        nn=u[np.argsort(d[c,u],kind='stable')];b=nn[0];same=l[c]==l[b]
        unique=m==1 or d[c,b]<d[c,nn[1]]
        need=b in necessary
        b4=unique and same and b not in best and need
        b6edges=sorted(e for e in short if b in e and e[0] in u and e[1] in u)
        b6=bool(b6edges) and b not in best and unique
        b5=False;b7=False;vals={};b7proof=[]
        if b4 and not extra:
            f=fourstate(d,l,p,b,opts[0])
            assert f['B4']
            b5=f['B5_finite']
            vals={h:None if f[h] is None else int(f[h])+spent(d,p) for h in ['NE','N0','DE','D0']}
            vals['price']=f['EndpointValue'];vals['proof']=f['certs']
            vals['nn_regret']=f['R_now']
        if b6 and not extra:
            for edge in b6edges:
                y=blocks(d,l,p,bs={edge})
                if y is None:continue
                new=length(d,y)
                assert new>v[j]
                if y[j+1]==b:
                    if len(p)==1:continue
                    z=blocks(d,l,p,bs={edge,arc(c,b)})
                    if z is not None and length(d,z)>new:b7=True
                    b7proof.append(dict(e=edge,now=y,later=z))
                else:b7proof.append(dict(e=edge,later=y))
        wait=sorted({list(o).index(b)-j-1 for o in opts})
        lostU,lostE=lost(l,p,u);lostB=B&lostE
        assert not lostB&actual and not any(deg[vv] for vv in lostU)
        assert not (bad&lostB)
        bad|=lostB
        bs|=evb&lostB
        entry=(a in necessary and l[c]==l[a]==l[t[(j+2)%n]])
        if entry:
            us.add(a)
            assert j<n-2 or l[s]==l[a]
            nxt=rg[j+1] if j<n-2 else 0;union.update([j,min(j+1,n-2)])
            fee,w=loss(d,l,p,v[j],opts,{a},set(),r+nxt)
            assert fee>0
            two.append(dict(j=j,q=a,first=r,leave=nxt,fee=fee,remaining=r+nxt-fee,initial=int(flags0[a]),w=w))
        if c in lostU and c in last:us.add(c)
        if c in lostU and any(degree(l,w)[c] for w in opts) and all(degree(l,w)[c] for w in opts):us.add(c)
        fu=fb=fub=0
        if r and not extra:
            fu,wu=loss(d,l,p,v[j],opts,lostU,set(),r)
            fb,wb=loss(d,l,p,v[j],opts,set(),lostB,r)
            if not lostB:fub,wub=fu,wu
            elif not lostU:fub,wub=fb,wb
            else:fub,wub=loss(d,l,p,v[j],opts,lostU,lostB,r)
            if fu or fb or fub:proof.append(dict(j=j,u=wu,b=wb,both=wub))
            assert 0<=max(fu,fb)<=fub<=r
        au=(fu+fub-fb)*.5;ab=fub-au
        lostprice=lostB&short
        if not extra:
            assert (not lostprice or fb>0) and (not (lostU&necessary) or fu>0)
        chosen=bool(a==b)
        b1=b in best and len(best)==1 and unique
        b2=b in best and len(best)>1 and unique
        b3=(not need) and b not in best and unique
        b8=b6 and need
        btag='ambiguous'
        for flag,num in [(b8,8),(b5,5),(b4,4),(b7,7),(b6,6),(b1,1),(b2,2),(b3,3)]:
            if flag:btag='B'+str(num);break
        h=int(flags0[b]);fresh=bool(j and b in necessary and b not in last)
        starts={int(z):int(flags0[z]) for z in necessary-last};assert not any(val==2 and v[j]==opt for val in starts.values())
        fields=dict(j=j,m=m,c=c,a=a,nn=b,unique=unique,nn_same=same,taken=chosen,nopt=len(best),best=best,label=btag,
             B1=b1,B2=b2,B3=b3,B4=b4,B5=b5,B6=b6,B7=b7,B8=b8,B4any=need and unique and b not in best,
             starts=starts,vals=vals,wait=wait,origin=h,fresh=fresh,need=need,entry=entry,b7proof=b7proof,
             r=r,U=lostU,B=lostB,necessary=necessary,required=short,sb=lostprice,fu=fu,fb=fb,union=fub,au=au,ab=ab,other=r-fub,
             prev=int((rg[:j]>0).sum()),cum=int(v[j]-opt),V=v[j])
        out.append(fields)
        last=necessary
    assert sum(row['au']+row['ab']+row['other'] for row in out)==gap
    assert not us.intersection(np.flatnonzero(deg)) and not bs&actual
    assert evb-actual==bs, (evb-actual,bs)
    return dict(steps=out,witness=proof,two=two,U=us,B=bs,everU=evu,everB=evb,union_cost=sum(rg[j] for j in union))
def globalprice(d,l,t,comp,us,bs):
    a,b,c,f,z=comp['cost']
    assert length(d,t)==z
    wu=fixed_u(d,l,comp,us);wb=fixed_b(d,l,comp,bs)
    zu=length(d,wu)-b;zb=length(d,wb)-f
    v=[b-a,zu,c-b-zu,f-c,zb,z-f-zb]
    assert min(v)>=0 and sum(v)==z-a,(v,comp['cost'])
    return dict(parts=v,zu=zu,zb=zb,wu=wu,wb=wb)
def run(i):
    x=ctx.X[i];l=ctx.L[i,0];d=distance(x)
    q0=read(output(ctx.TAG,'lines',i));assert hash_arr(d)==q0['digest']
    out=dict(i=i,hash=q0['identity']);sets=shortsets(x,l);B=sets[str(len(x))]
    for k in 'LP':
        t=ctx.T[k][i];q=q0[k]['track'];comp=q0[k]['comp']
        a=dyn(d,l,t,q,B,True,k);u=a['U'];b=a['B']
        joint=globalprice(d,l,t,comp,u,b)
        counter=controls(x,l,t,B,u,b,a['everU'],a['everB'],rng('controls',ctx.TAG,i,k))
        null={}
        for key,g,fn,offset in [('u',counter[0],fixed_u,1),('b',counter[1],fixed_b,3)]:
            memo={};controls0=[]
            for chosen in g:
                idx=tuple(sorted(chosen))
                if idx not in memo:
                    w=fn(d,l,comp,chosen);price=length(d,w)-comp['cost'][offset]
                    assert 0<=price<=comp['parts'][offset]
                    memo[idx]=len(controls0)
                    controls0.append(dict(price=price,set=chosen,w=w))
            null[key]=dict(sets=controls0,assignment=[memo[tuple(sorted(h))] for h in g])
        summary=internal(d,l,comp)
        out[k]=dict(a=a,joint=joint,internal=summary,null=null)
    return out
def main(tag,count=None):
    setup(tag)
    batch(tag,'resources',run,range(len(ctx.X) if count is None else count))
 
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else None)
