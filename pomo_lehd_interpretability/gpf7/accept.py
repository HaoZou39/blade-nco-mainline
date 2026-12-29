from .exact import *
from . import Z
from itertools import permutations
import json, math
def calc(name,x,p,expected):
    # Recover exact nearest integers independently using integer square roots
    d=dist(x);l=regions(d);n=len(x)
    def rnd(a,b):
        sq=((a[0]-b[0])**2+(a[1]-b[1])**2)*10**12
        q=math.isqrt(sq)
        return q+int(4*sq>(2*q+1)**2)
    w=[[rnd(a,b) for b in x] for a in x]
    assert np.array_equal(d,w)
    if name[0]=='A':assert set(np.flatnonzero(l!=l[0]))==set(range(1,6))
    u=sorted(set(range(n))-set(p));assert min(u,key=lambda q:w[1][q])==2
    straddle={arc(2,q) for q in range(n) if l[2]!=l[q]}
    role=straddle if name[0]=='A' else {(2,3)}
    allrows=[]
    for tail in permutations(u):
        t=p+tail
        es={tuple(sorted([a,b])) for a,b in zip(t,t[1:]+t[:1])}
        allrows.append((sum(w[a][b] for a,b in zip(t,t[1:]+t[:1])),tail[0],int(bool(es & role)),t,bool(es&straddle)))
    enum={(j,r):min(a[0] for a in allrows if a[1:3]==(j,r)) for j,r in {a[1:3] for a in allrows}}
    assert hk4(d,p,2,role)==enum
    sec={}
    for j in u:
        for r in (0,1):
            t=solve(d,p+(j,),rows=[(role,r,2*r)])
            if t is not None:sec[j,r]=cost(d,t)
    assert sec==enum
    a={j:min(v for (k,r),v in sec.items() if j==k) for j in u}
    v=min(a.values())
    best=[j for j in u if a[j]==v]
    opt=[row for row in allrows if row[0]==v]
    if name[0]=='B':assert not any(row[-1] for row in opt)
    vals=[min(v for (j,k),v in sec.items() if (j==2)==now and k==r) for now in (True,False) for r in (1,0)]
    T=a[2]-a[3];T0=sec[2,0]-sec[3,0]
    local=int(d[1,3]-d[1,2]);future=a[2]-int(d[1,2])-a[3]+int(d[1,3])
    assert T==future-local and T-T0==(sec[3,0]-a[3])-(sec[2,0]-a[2])
    check=[spent(d,p),local,*vals,T,T0]
    assert check==expected,(name,check,expected)
    price=min(vals[1::2])-min(vals[0::2])
    assert (price>0 if name[-1]=='B' else price<0) and best==[3 if name[-1]=='B' else 2] and vals[1]<vals[3]
    print(name,check,'price',price,'winner',best)
    return dict(case=name,x=x,p=p,u=u,labels=l.tolist(),prefix=check[0],local=local,future=future,NE=vals[0],N0=vals[1],DE=vals[2],D0=vals[3],T=T,T0=T0,Gamma=T-T0,price=price,optimal=opt,actions=a,by_role={str(k):v for k,v in sec.items()},permutations=len(allrows),independent='enum=HK=SEC')
def main():
    xa=[(17,5),(4,3),(3,4),(2,0),(0,3),(5,4),(16,2),(16,8),(18,3),(16,5)]
    xb=[(20,5),(0,2),(1,3),(4,0),(1,8),(0,9),(18,1),(18,9),(21,5),(3,7),(18,5)]
    data=[calc('AA',xa,(0,7,9,5,1),[18621853,2191337,71172768,45418168,46620315,48521509,-1202147,-4597976]),
        calc('AB',xa,(0,6,9,5,1),[18621853,2191337,72521033,50549644,50217937,53652985,331707,-3347432]),
        calc('BA',xb,(0,7,10,9,1),[29435834,3057922,70740537,66926698,67128358,73066194,-3105666,-6139496]),
        calc('BB',xb,(0,6,10,9,1),[29435834,3057922,69050907,69534346,68564825,73976707,486082,-4442361])]
    path=Z/'checks/math.json'
    if path.exists():assert json.loads(path.read_text())==json.loads(json.dumps(data))
    else:path.write_text(json.dumps(data,indent=1))
if __name__=='__main__':main()
