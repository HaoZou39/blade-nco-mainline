"""Re-enumerate the additional 11-node grid fixtures, without the models or solvers."""
from itertools import permutations,combinations
from pathlib import Path
import numpy as np,gzip,json
def solve(z):
    x=np.array(z["x"],float);D=np.rint(1e6*np.linalg.norm(x[:,None]-x[None],axis=2)).astype(int)
    group=set(map(tuple,z["group"]));N=z["n"];J=z["j"]
    trace=[]
    for h,rec in enumerate(z["pair"]):
        p=rec["p"];u=rec["role"]["u"]
        assert len(p)+len(u)==len(x) and sorted(p+u)==list(range(len(x)))
        paths=[]
        for t in permutations(u):
            w=p+list(t);e={tuple(sorted((w[i-1],w[i]))) for i in range(len(w))}
            paths.append((int(D[w,np.roll(w,-1)].sum()),t,e&group))
        def v(S=(),a=None):
            return min(r for r,w,e in paths if not e.intersection(S) and (a is None or w[0]==a))
        val=v();q={a:v(a=a) for a in u};best=[a for a in u if q[a]==val];vb=v(group)
        assert best==([J] if h else [N]) and vb==rec["role"]["V0"]
        assert [q[a] for a in u]==rec["role"]["cost"] and val==rec["role"]["V"]
        assert [a for a in u if v(group,a)==vb]==[N]
        assert (vb>val)==bool(h)
        for e in group:assert v(group-{e})==val
        opt=[(t,s) for r,t,s in paths if r==val];examples=[]
        if h:
            for w,used in opt:
                for l in range(1,len(w)):
                    old=[s for t,s in opt if t[:l-1]==w[:l-1]]
                    left=[s for t,s in opt if t[:l]==w[:l]]
                    new=set.intersection(*left)-set.intersection(*old)
                    for edge in new:
                        examples.append(dict(prefix=p+list(w[:l]),edge=edge,price=val,unvisited=set(edge)<=set(w[l:])))
        trace.append(dict(group_price=vb-val,nopt=len(opt),free_change=len(examples),future=sum(s["unvisited"] for s in examples)))
    return trace
if __name__=="__main__":
    base=Path(__file__).resolve().parent
    for f in sorted((base/"grid").glob("*.json.gz")):
        print(f.name,solve(json.loads(gzip.decompress(f.read_bytes()))))
