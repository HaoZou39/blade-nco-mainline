"""Full closure and independent stratified resolution, with fresh matrix permutations."""
from .anchors import *
from .paired import allrec
from . import oracle as o
from .independent import independent
from .suffix import details
from functools import lru_cache
from .exact import arc
def intd(x):
    x=np.asarray(x,dtype='d')
    return np.rint(np.hypot(np.subtract.outer(x[:,0],x[:,0]),np.subtract.outer(x[:,1],x[:,1]))*1.e6).astype(np.int64)
def sum0(d,w):
    return sum(int(d[w[i-1],w[i]]) for i in range(len(w)))
def hk(d,p,nd,edge,l):
    u=np.setdiff1d(np.arange(len(d)),p);m=len(u);c=p[-1];home=p[0];big=10**16
    def test(i,j):return int((nd in (i,j) and l[i]!=l[j]) if not edge else arc(i,j)==tuple(edge))
    @lru_cache(None)
    def f(i,mask):
        if not mask:return [d[i,home],big] if not test(i,home) else [big,d[i,home]]
        h=[big,big];mm=mask
        while mm:
            bit=mm&-mm;mm^=bit;j=u[bit.bit_length()-1];b=test(i,j);z=f(j,mask^bit)
            for r in [0,1]:h[r|b]=min(h[r|b],d[i,j]+z[r])
        return h
    vals={};cost=spent(d,p)
    for i,node in enumerate(u):
        s=f(node,((1<<m)-1)^(1<<i));b=test(c,node)
        for r,z in enumerate(s):
            if z<big:vals[int(node),r|b]=min(vals.get((node,r|b),big),int(z)+int(d[c,node])+cost)
    f.cache_clear();return vals
def verify_pairs(pid):
    z=Z0[pid];l=np.asarray(z['l']);d=intd(z['x']);n=z['n'];j=z['j'];edge=z['edge'];cases=[]
    for h,a in enumerate(z['pair']):
        p=np.asarray(a['p']);role=a['role'];assert np.array_equal(d,distance(np.asarray(z['x'])))
        if z['m']<=12:
            q=hk(d,p,n,edge,l)
            cells0=[min((v for (u,b),v in q.items() if b==r and (u==n)==now),default=None) for now in (True,False) for r in (1,0)]
            assert cells0==[role[s] for s in ['NE','N0','DE','D0']]
            costs={u:min(v for (t,b),v in q.items() if t==u) for u in role['u']}
            assert [costs[u] for u in role['u']]==role['cost']
            cases.append(dict(side=h,method='memoized independent recursion',cells=cells0))
        else:
            perm=rng('audit',tag0,pid,h).permutation(len(d));inv=np.argsort(perm)
            nd=inv[n];j0=inv[j];p0=inv[p];l0=l[perm];d0=d[np.ix_(perm,perm)];e=arc(*inv[edge]) if edge else None
            rec=full(d0,l0,p0,nd,j0,e)
            assert all(rec[f]==role[f] for f in ('V','NE','N0','DE','D0','T','T0','price','gamma'))
            cases.append(dict(side=h,method='fresh permutation',inv=inv,result=rec))
    return dict(pid=pid,cases=cases)
def audit(i):
    x=ctx.X[i];l=ctx.L[i,0];d=intd(x)
    assert np.array_equal(d,distance(x))
    g=read(output(ctx.TAG,'lines',i));rec=read(output(ctx.TAG,'resources',i));opt=g['opt']
    assert sorted(g['w'])==list(range(len(x))) and sum0(d,g['w'])==opt
    result={}
    for k in 'LP':
        t=ctx.T[k][i];v=g[k]['track']['V'];q=rec[k]['a']['steps'];c=g[k]['comp'];u=rec[k]['joint']
        assert v[0]==opt and v[-1]==sum0(d,t) and sorted(t)==list(range(100))
        assert sum(r['r'] for r in q)==sum(u['parts'])==v[-1]-v[0]
        assert all(a<=b for a,b in zip(c['cost'],c['cost'][1:]))
        for j,r in enumerate(q):
            assert 0<=r['union']<=v[j+1]-v[j]==r['r']
            assert r['a']==t[j+1] and r['j']==j and r['m']==99-j and r['V']==v[j]
        for index,a0 in g[k]['track']['sets'].items():
            for w in a0['tours']:
                j=int(index);assert sum0(d,w)==v[j] and np.array_equal(t[:j+1],w[:j+1]) and sorted(w)==list(range(100))
        if i in VERIFY:
            perm=rng('reshuffle',ctx.TAG,i,k).permutation(100);inv=np.argsort(perm);z=d[np.ix_(perm,perm)]
            w=perm[vp(z,[inv[0]])]
            assert sum0(d,w)==opt
            q0=[]
            for step in [0,20,40,60,74,79,88,94,98]:
                p=t[:step+1];y=perm[vp(z,inv[p])]
                assert sum0(d,y)==v[step];q0.append(y)
            result[k]=dict(permutation=perm,solutions=q0)
    return dict(i=i,deep=i in VERIFY,proof=result)
def main(tag):
    global Z0,tag0,VERIFY
    tag0=tag;setup(tag);root=R/tag
    wide=tab(root/'behavior.parquet');raw=wide[wide.view=='0']
    assert not wide.duplicated(['pid','k','view']).any()
    if tag not in ('novel','dev'):
        result,hit=independent(Z,tag)
        table(root/'bootstrap/recalculated.csv',result);save(root/'bootstrap/check.json',hit)
    f=tab(root/'savings.parquet');ids=set()
    VERIFY=set(ctx.M.i[ctx.M.rank_draw==0]);z=raw[raw.primary&(raw.kind.isin(['S1','M1','E1']))]
    for key,a in z.groupby(['src','kind','k','block']):
        ids.update(a.nlargest(1,'rB').pid);ids.update(a.pid.iloc[:1])
    for key,a in z.groupby(['k','kind','cls']):
        med=a.rB.median();ids.update(a.nlargest(1,'rB').pid);ids.update(a.loc[(a.rB-med).abs().idxmin():].pid.head(1))
    ids.update(f[(f.arm.isin(['amplify','ordinary','e0_l0','restore_same']))&f.change].pid)
    ids.update(z[(z.cls=='AT')|z.tiedB|(z.wide!=z.cls)].pid)
    ids.update(z[(z.rB>z.rB.quantile(.99))].pid)
    ids.update(z.pid.sample(frac=.015,random_state=741))
    Z0={z['pid']:z for z in allrec(tag) if z['pid'] in ids}
    VERIFY.update(z['i'] for z in Z0.values() if z['src']!='C')
    assert len(VERIFY)>=.01*len(ctx.M)
    batch(tag,'checkroot',audit,range(len(ctx.X)));batch(tag,'checkpair',verify_pairs,Z0.keys())
    for name in ['lines','resources','anchors','account','prior','checkroot']:
        if name=='prior' and not (root/name).exists():continue
        assert len(list((root/name).glob('*.json.gz')))==len(ctx.X)
    save(root/'audit.json',dict(n=len(ctx.X),resolved=len(VERIFY),pairs=len(Z0),receipts=len(f),time=now()))
    print(tag,'rechecked',len(VERIFY),len(Z0))
if __name__=='__main__':main(sys.argv[1])
