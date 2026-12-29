"""Stand-alone casebook verifier using only Python's standard library."""
import sys,json,math,functools,itertools
from pathlib import Path

def verify(doc):
    x=doc['x'];lab=doc['lab'];n=doc['n'];j=doc.get('j')
    N=len(x);d=[[round(1_000_000*math.dist(s,t)) for t in x] for s in x]
    def path(p):return sum(d[a][b] for a,b in zip(p,p[1:]))
    def tour(p):
        assert len(p)==N and sorted(p)==list(range(N))
        return path(p+[p[0]])
    assert tour(doc['optimum'])==doc['opt']
    results=[]
    for z in doc['states']:
        p=z['p'];s=p[0];c=p[-1];U=tuple(sorted(set(range(N))-set(p)))
        assert len(U)+len(p)==N and min((d[c][v],v) for v in U)[1]==n
        e=doc.get('e')
        def role(a,b):return (n in (a,b) and lab[a]!=lab[b]) if not e else {a,b}==set(e)
        @functools.lru_cache(None)
        def enumerate_roles(cur,left):
            if not left:return {role(cur,s):(d[cur][s],())}
            best={}
            for k,q in enumerate(left):
                rest=left[:k]+left[k+1:]
                for r,(v,t) in enumerate_roles(q,rest).items():
                    rr=r or role(cur,q)
                    y=d[cur][q]+v
                    if rr not in best or y<best[rr][0]:best[rr]=(y,(q,)+t)
            return best
        cells=[None]*4;cost={};witness={}
        for k,q in enumerate(U):
            for r,(v,t) in enumerate_roles(q,U[:k]+U[k+1:]).items():
                value=path(p)+d[c][q]+v
                if q not in cost or value<cost[q]:cost[q]=value;witness[q]=[q,*t]
                h=2*int(q!=n)+int(not r)
                if cells[h] is None or cells[h]>value:cells[h]=value
        V=min(cost.values());best=[q for q in U if cost[q]==V]
        assert V==z['V'] and sorted(best)==sorted(z['best'])
        for model,rec in z['models'].items():
            assert cost[rec['a']]-V==rec['reg']
            assert rec['tail'][0]==rec['a'] and tour(p+rec['tail'])==rec['tour']
            for h in rec.get('edits',{}).values():assert cost[h['a']]-V==h['reg']
        if 'truth' in z:
            h=z['truth'];assert [cost[v] for v in h['u']]==h['cost']
            assert cells==[h[key] for key in ('NE','N0','DE','D0')]
            assert cost[n]-cost[j]==h['T']==h['future']-h['local']
            if h['T0'] is not None:
                ban=enumerate_roles(j,tuple(i for i in U if i!=j))[False][0]+d[c][j]+path(p)
                assert h['T0']==cells[1]-ban and h['gamma']==h['T']-h['T0']
        results.append(dict(cost=cost,best=best,V=V,cells=cells,tail=witness[best[0]]))
    if len(doc['states'])==2:
        a,b=[set(z['p']) for z in doc['states']]
        assert len(a-b)==len(b-a)==1
    return results
if __name__=='__main__':
    loc=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent
    files=sorted(loc.glob('case_*.json')) if loc.is_dir() else [loc]
    assert files
    for fn in files:
        doc=json.loads(fn.read_text());q=verify(doc)
        print(fn.name,doc['category'],[h['best'] for h in q])
    print(len(files),'verified')
