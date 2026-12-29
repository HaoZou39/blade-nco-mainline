from .resources import *
from .accept import main as checkmath
from .prices import pairing
from itertools import permutations
from .exact import hk4
def verify():
    checkmath()
    r=rng('tiny');cnt=0;hit={};eps=[]
    for k in range(128):
        n=int(r.integers(6,10));x=r.uniform(size=(n,2))
        l=r.permutation(n)%2
        d=np.rint(distance(x)/(1e5 if k%2 else 1.)).astype('i8')
        t=r.permutation(n);p=t[:1+k%3];u=t[len(p):]
        ss=[np.r_[p,b] for b in permutations(u)]
        z=np.array([length(d,y) for y in ss]);opt=[q for q,v in zip(ss,z) if v==z.min()]
        aa={s[len(p)] for s in opt}
        if len(aa)>1:hit['multiple optimal actions']=k
        mat,pos=four(d,l,p,u)
        for j,b in enumerate(u):
            ev={arc(b,q) for q in range(n) if l[q]!=l[b]}
            a=hk4(d,p,b,ev);cnt+=1
            c=cells(mat[j])
            ref=[min((v for (q,take),v in a.items() if (q==b)==now and take==use),default=None) for now in [1,0] for use in [1,0]]
            assert ref==[int(v+spent(d,p)) if v<INF else None for v in c]
            if None in ref:hit['impossible']=k
            if len({int(degree(l,q)[b]>0) for q in opt})==2:hit['multiple role optima']=k
        # Compare all disappearing edges and crossing feasibility with enumeration.
        b=ss[0][len(p)]
        choices=[q for q in ss if q[len(p)]==b]
        eu,eb=lost(l,p,u)
        old=set.union(*(eset(q) for q in ss));new=set.union(*(eset(q) for q in choices))
        assert eb==old-new,(p,u,eb,old-new)
        cross=lambda es:set(q for e in es if l[e[0]]!=l[e[1]] for q in e)
        assert eu==cross(old)-cross(new),(p,u,l,eu,cross(old)-cross(new))
        # Evaluate two-step and overlap events on all distinct alternatives.
        need=set.intersection(*(cross(eset(q)) for q in opt))
        must=set.intersection(*(eset(q) for q in opt))
        for a in u:
            opt1=[q for q in opt if q[len(p)]==a]
            if l[p[-1]]!=l[a]:continue
            if len((must & lost(l,p,np.r_[a,u[u!=a]])[1])&{e for e in must if l[e[0]]==l[e[1]]})>=2:hit['simultaneous short edges']=k
            if a in need and opt1:
                hit['free entry']=k
                if any(l[q[len(p)+1]]!=l[a] for q in opt1):hit['valid immediate exit']=k
                if any(l[v]==l[a] and v!=a for v in u):hit['loss at departure']=k
            if a in need and any(l[v]==l[a] and v!=a for v in u):hit['overlap of entry and departure']=k
        for k0 in [x[:,::-1],-x,x@np.array([[0,-1],[1,0]])]:
            assert np.array_equal(distance(x),distance(k0))
        assert np.array_equal(distance(x[t]),distance(x)[np.ix_(t,t)])
        if k<10:
            a=pairing(d,[t[:3],t[3:]])
            interior=list(t[1:2])+list(t[4:-1])
            v=min(spent(d,np.array([t[0],*w[:h],t[2]]))+spent(d,np.array([t[3],*w[h:],t[-1]])) for w in permutations(interior) for h in range(len(w)+1))
            assert v==sum(spent(d,q) for q in a)
    assert len(hit)==8,hit
    hit.update(checked=cnt,remote_swap='AA-AB, BA-BB',permutations_and_rotations=128)
    print(hit);save('checks/program.json',hit)
if __name__=='__main__':verify()
