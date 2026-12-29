"""Natural B and legal counterfactual A. No scores, chosen actions or regret enter the sampler."""
from .resources import *
from .suffix import details
from .oracle import init
from .challenge import geomok
from collections import defaultdict,Counter
from itertools import combinations
CATS=(4,8,12,19,39,59,79,99)
def bucket(m):return int(np.searchsorted(CATS,m))
def order(d,l,p,u,n,j,e,rr):
    c=p[-1];m=len(u);prot=1 if m==5 else 2
    if m<5 or len(p)<4:return []
    seen=p[1:-2];cand=np.array(sorted(set(u)-{n,j}-set(e or [])),int)
    if not len(cand):return []
    def test(h,r):
        avail=np.ones(100,bool)
        for q in h:
            others=u[u!=q];peers=np.sort(d[q,others])
            if len(peers)<=r:return np.zeros(100,bool)
            avail&=d[q]>peers[r-1]
        return avail
    base=test([c,n,j],prot)
    protect=test([c,n,j,0],4);wider=test([c,n,j,0],10)
    cp=np.flatnonzero(base[seen])+1;vs=cand[base[cand]]
    if not len(cp) or not len(vs):return []
    pos=np.repeat(cp,len(vs));v=np.tile(vs,len(cp));a=p[pos];left=p[pos-1];right=p[pos+1]
    delta=d[left,v]+d[v,right]-d[left,a]-d[a,right]
    rank=(protect[a]&protect[v]).astype(int)+(wider[a]&wider[v])
    priority=np.lexsort((rr.uniform(size=len(v)),d[a,v],abs(delta),-rank))
    choose=priority[:32].tolist()
    if len(priority)>32:
        rem=priority[32:];dist=d[c,a]+d[c,v];bins=np.searchsorted(np.quantile(dist,[.33,.66]),dist)
        groups=defaultdict(list)
        for i in rr.permutation(rem):groups[int(4*bins[i]+2*l[a[i]]+l[v[i]])].append(i)
        ids=[h for g in zip_long(*groups.values()) for h in g if h is not None]
        choose.extend(ids[:16])
    rest=np.setdiff1d(np.arange(len(a)),choose)
    arms=['min' if h<32 else 'random' for h in range(len(choose))]
    if m<=8 and len(rest):
        restset=set(rest);choose.extend(i for i in priority if i in restset);arms+=['exhaust']*len(rest)
    elif m>=20 and len(rest):
        z=np.minimum.reduce([d[n,a],d[n,v],d[j,a],d[j,v]])
        guide=rest[np.argsort(z[rest]+(l[a[rest]]==l[v[rest]])*int(d.mean()),kind='stable')]
        cnt=min(len(rest)//2,12)
        choose.extend(guide[:cnt]);choose.extend(rr.choice(rest,cnt,False));arms+=['guided']*cnt+['shuffle']*cnt
        audit=rr.choice(rest,min(len(rest),int(np.ceil(.1*min(120,len(rest))))),False)
        choose.extend(audit);arms+=['audit']*len(audit)
    return [dict(slot=pos[i],u=a[i],v=v[i],dc=delta[i],protect=prot,extra=rank[i],near5=int((d[c,u]<d[c,j]).sum()-(d[c,v[i]]<d[c,j]))<5,arm=g,pool=len(a)) for i,g in zip(choose,arms)]
from itertools import zip_longest as zip_long
def getedge(s):
    for z in s['b7proof']:
        if z.get('now') and z.get('later'):yield tuple(z['e'])
def sign(v):return None if v is None else int(np.sign(v))
def full(d,l,p,n,j,e=None,known=None):
    u=np.setdiff1d(np.arange(len(d)),p);c=p[-1]
    if len(u)<=12:return details(d,l,p,u,n,j,e)
    w=vp(d,p) if known is None else known;v=length(d,w);cert={'V':w};b=int(w[len(p)])
    z=blocks(d,l,p,bs=[arc(c,b)])
    assert z is not None
    increase=length(d,z)-v;assert increase>=0
    cert['second']=z
    if not increase:return None
    def calc(key,pref=p,ban=(),require=(),us=()):
        y=blocks(d,l,pref,us,ban,require)
        if y is None:return None
        cert[key]=y;return length(d,y)
    if e:
        ne=calc('NE',np.r_[p,n],require=[e]);n0=calc('N0',np.r_[p,n],ban=[e])
        de=calc('DE',ban=[arc(c,n)],require=[e]);d0=calc('D0',ban=[arc(c,n),e])
        j0=calc('J0',np.r_[p,j],ban=[e])
    else:
        a=fourstate(d,l,p,n,w)
        ne,n0,de,d0=[None if a[key] is None else int(a[key])+spent(d,p) for key in ['NE','N0','DE','D0']]
        cert['four']=a['certs'];j0=calc('J0',np.r_[p,j],us=[n])
    def finite(*vals):return min((q for q in vals if q is not None),default=None)
    qn=finite(ne,n0);qj=v if b==j else calc('Qj',np.r_[p,j]);ve=finite(ne,de);v0=finite(n0,d0)
    assert min(z0 for z0 in [ne,n0,de,d0] if z0 is not None)==v
    T=qn-qj;T0=n0-j0 if None not in [n0,j0] else None;local=int(d[c,j]-d[c,n])
    if T0 is not None:assert T-T0==(j0-qj)-(n0-qn)
    if b==n:assert T<0
    if b==j:assert T>0
    return dict(u=u,best=[b],V=v,NE=ne,N0=n0,DE=de,D0=d0,V0=v0,VE=ve,Qn=qn,Qj=qj,J0=j0,price=v0-ve if None not in (v0,ve) else None,T=T,T0=T0,gamma=None if T0 is None else T-T0,local=local,future=(qn-d[c,n])-(qj-d[c,j]),advantage=increase,startcost=spent(d,p),finite=None not in [ne,n0,de,d0],restore=None not in [n0,d0] and n0<d0,cert=cert)
def status(z):
    if z is None:return False
    return z['finite'] and z['restore'] and z['T0'] is not None and z['T0']<0
def strict(a,b):return status(a) and status(b) and a['price']<0<b['price'] and a['T']<0<b['T']
def short_signature(l,p,w,d,n,edges0):
    ts=allopt(d,p,w)[0]
    def cat(test):
        q=set(test(t) for t in ts)
        return 0 if len(q)>1 else int(q.pop())*2-1
    ee=[eset(t) for t in ts]
    return cat(lambda t:degree(l,t)[n]>0),[sum(e in f for f in ee) in (0,len(ee)) and (1 if e in ee[0] else -1) or 0 for e in edges0]
def anchor(d,l,p,n,j,typ,edge,rr,base_w,shorts):
    c=p[-1];u=np.setdiff1d(np.arange(len(d)),p);m=len(u)
    B=full(d,l,p,n,j,edge,base_w)
    assert B and B['best']==[j] and B['T']>0
    qs=order(d,l,p,u,n,j,edge,rr)
    trials=[];hits=Counter();res=[];Bsig=None
    same=l[c]==l[n]==l[j]
    if qs and typ in ('S1','M1'):
        short0=sorted(q for q in shorts if n in q and set(q)<=set(u))
        Bsig=short_signature(l,p,base_w,d,n,short0)
    for h,q in enumerate(qs):
        a=q['u'];v=q['v'];trial=dict(q,index=h);trials.append(trial);w=p.copy();w[q['slot']]=v
        assert len(np.unique(w))==len(w) and spent(d,w)-spent(d,p)==q['dc'] and p[-2:].tolist()==w[-2:].tolist()
        C=u[u!=v];assert all(geomok(d,c,n,j,C,t,q['protect']) for t in [v,a])
        comp=same and q['near5'];tier='C1' if q['dc'] else 'C0'
        truearm=q['arm'] in ['min','random','exhaust']
        if m<=12:
            A=details(d,l,w,np.sort(np.r_[C,a]),n,j,edge);best=A['best'];opt0=A['V'];wa=None
        else:
            wa=vp(d,w);best=[int(wa[len(w)])];opt0=length(d,wa);A=None
            trial['tail']=wa[len(w):]
        trial.update(value=opt0,first=best)
        flip=best==[n]
        aux=(best==[j] and (hits['stable']<1 or h<3))
        if not flip and not aux:
            trial.update(reason='no_flip');continue
        if A is None:
            if flip and typ=='E1' and degree(l,wa)[n] and hits['relax']>=1:
                trial.update(reason='crossing_witness');continue
            if flip and typ=='S1' and edge in eset(wa) and hits['relax']>=1:
                trial.update(reason='uses_edge');continue
            A=full(d,l,w,n,j,edge,wa)
        if not A or len(A['best'])!=1:trial.update(reason='tie');continue
        trial.update(pa=A['price'],T=A['T'],T0=A['T0'],finite=A['finite'],restore=A['restore'])
        x,y=sign(A['price']),sign(B['price']);kind=None
        if flip and typ in ('E1','S1') and strict(A,B):
            if typ=='S1':
                if wa is None:wa=vp(d,w)
                if short_signature(l,w,wa,d,n,[])[0]!=Bsig[0]:
                    trial.update(reason='endpoint_changed');continue
            kind=typ
        elif flip and typ=='M1' and x==y and x in [-1,1]:
            if wa is None:wa=vp(d,w)
            sig=short_signature(l,w,wa,d,n,short0)
            # M1 for E1 holds the focal endpoint role fixed. Distinguish changed incidental
            # short edges, including those removed from the legal set, in a separate audit.
            trial.update(all_short_stable=sig==Bsig,short_edges=short0,Asig=sig,Bsig=Bsig)
            assert sig[0]==Bsig[0]==x
            if sig==Bsig or ctx.TAG!='pilot':kind='M1'
        if flip and kind is None:
            kind='M8' if A['T0'] is not None and A['T0']<0 and B['T0'] is not None and B['T0']>0 else 'relaxed'
            hits['relax']+=1
        elif not flip:
            hits['stable']+=1
            if x==y and x in [-1,1]:kind='M3'
            elif x in [-1,1] and y==-x:kind='M2'
        trial.update(reason=kind or 'other')
        if not kind:continue
        key=(kind,bool(comp),tier,truearm)
        num=hits[key];hits[key]+=1
        if num>=(5 if kind==typ and truearm else 1):continue
        if wa is None:wa=vp(d,w)
        res.append(dict(index=h,A=A,kind=kind,comp=comp,tier=tier,donor=num,main=truearm,wait=allwait(d,w,wa,n)))
    return dict(m=m,p=p,n=n,j=j,c=c,edge=edge,role=typ,B=B,trials=trials,out=res,wait=allwait(d,p,base_w,n),same=same)
def allwait(d,p,w,n):
    return sorted(set(t.tolist().index(n)-len(p) for t in allopt(d,p,w)[0]))
def run(i):
    tag=ctx.TAG;x=ctx.X[i];d=distance(x);l=ctx.L[i,0];rec=read(output(tag,'resources',i));q=read(output(tag,'lines',i))
    out={};sh=shortsets(x,l)['nn10']
    for k in 'LP':
        t=ctx.T[k][i];steps=rec[k]['a']['steps'];proof=q[k]['track'];lst=[];sam=[]
        for s in steps:
            j0=s['j'];p=t[:j0+1];n=s['nn'];j=s['best'][0];m=s['m']
            if not (s['B5'] or s['B7'] or s['B3']):continue
            if len(p)==1 or len(s['best'])!=1:continue
            targets=[]
            if s['B5']:targets.append(('E1',None,1.))
            if s['B7']:
                e=next(getedge(s),None)
                if e is not None:targets.append(('S1',e,1. if m<13 else .12))
            if s['B3'] and not s['B7'] and s['nn_same'] and l[j]==l[n] and m>=5:
                targets.append(('M1',None,.32 if m<=12 else .11))
            for typ,e,pi in targets:
                rr=rng(tag,'nat',i,k,j0,typ)
                sampled=rr.uniform()<pi
                sam.append([j0,typ,pi,sampled])
                if not sampled:continue
                base_w=active_sets(proof,t,j0)[0]
                z=anchor(d,l,p,n,j,typ,e,rr,base_w,sh)
                assert z['B']['V']==s['V']
                if typ=='E1':assert z['B']['finite'] and z['B']['restore'] and z['B']['price']>0
                z.update(step=j0,pi=pi);lst.append(z)
        out[k]=dict(records=lst,sampling=sam)
    return dict(i=i,panel=tag,**out)
def main(tag,count=None):
    setup(tag)
    batch(tag,'anchors',run,range(len(ctx.X) if count is None else count))
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else None)
