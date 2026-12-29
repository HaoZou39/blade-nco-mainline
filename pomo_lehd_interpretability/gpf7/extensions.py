"""Additional frozen contrasts. Coordinate symmetry and long-prefix hand-off replays."""
from .shared import *
from . import net
from .prices import *
from .internal import capture
from .statistics import data
from .resources import loss
def long_run(tag):
    xs=inputs(tag)['x'];obs=[]
    for f in sorted((R/tag/'supplement').glob('*.json.gz')):
        q=read(f);i=q['i'];z=q['long']
        if z['status'] not in ('E1','other'):continue
        d=dist(xs[i]);v=read(output(tag,'lines',i))['opt']
        for j,name in enumerate('AB'):
            a=z[name];obs.append(dict(i=i,side=j,x=xs[i],m=z['m'],p=np.array(a['p']),T=a['T'],T0=a['T0'],nn=z['n'],j=z['j'],V=min(a['cost'].values()),opt=v,
                  type=z['status'],cost=a['cost']))
    if not obs:return
    rows=[]
    for k in 'LP':
        for m in sorted({o['m'] for o in obs}):
            g=[o for o in obs if o['m']==m]
            for start in range(0,len(g),128):
                q=g[start:start+128];p=np.stack([a['p'] for a in q]);x=np.stack([a['x'] for a in q])
                from .behavior import forward
                t=roll(x,k,p);a,u,z,_=forward(x,p,k)
                assert np.array_equal(t[:,-m],a)
                for idx,o in enumerate(q):
                    raw=z[idx];leg=list(u[idx]);v=o['cost'][str(a[idx])]
                    rows.append({**{y:s for y,s in o.items() if y not in ('p','x','cost')},**dict(k=k,M=raw[leg.index(o['nn'])]-raw[leg.index(o['j'])],a=a[idx],
                         r=v-o['V'],rpp=(v-o['V'])*100/o['opt'],tour=cost(dist(o['x']),t[idx]),hit=v==o['V'])})
    table(R/tag/'long_behavior.csv',rows)
def d4_states(tag):
    ix=selected(tag);f=tab(R/tag/'steps.parquet')
    g=f[f.i.isin(ix)&f.unique&(f.m>1)&(f.B4|f.B6|f.m.isin([5,8,12,20,25,40,50,75]))].copy()
    xs=inputs(tag)['x'];out=[];records=[]
    for modelk in 'LP':
        t=load(R/tag/f'native_{modelk}.npz')['t']
        for a in g[g.k==modelk].itertuples():
            p=t[a.i,:a.j+1]
            records.append((a,p))
    x=np.stack([xs[a.i] for a,p in records]);prefs=[p for a,p in records]
    for k in 'PL':
        for h in range(9):
            order=rng('perm100').permutation(100) if h==8 else np.arange(100)
            z=d4(x.astype('d'),h%8)[:,order]
            f=roll(z.astype('f'),k,[np.argsort(order)[p] for p in prefs],'one')
            for idx,(a,p) in enumerate(records):
                y=order[f[idx].argmax()];score=f[idx,np.argsort(order)]
                d=dist(x[idx]);r=dist(z[idx])
                assert np.array_equal(d[np.ix_(order,order)],r)
                if h==0 and k==a.k:
                    if y!=a.a:assert abs(score[y]-score[a.a])<.0001
                out.append(dict(i=a.i,src=a.k,k=k,j=a.j,m=a.m,n=a.nn,view=h,nn_score=score[a.nn],a=y,take=y==a.nn,B4=a.B4,B6=a.B6,original=a.a))
    table(R/tag/'natural_d4_plan.parquet',out)
def assignment(i):
    z=read(output(TAG,'lines',i));d=dist(X[i]);l=L[i,0];out=[];cache={}
    for r in D.iloc[IX[i]].itertuples():
        key=r.src,r.j,r.a
        if key not in cache:
            q=z[r.src]['track'];v=q['V'][r.j];t=T[r.src][i];p=t[:r.j+1]
            if r.a==r.original:b=q['V'][r.j+1]
            elif any(w[r.j+1]==r.a for w in active_sets(q,t,r.j)):b=v
            else:b=length(d,vp(d,np.r_[p,r.a]))
            assert b>=v;cache[key]=b-v
        out.append((r.Index,cache[key],100*cache[key]/z['opt']))
    return dict(i=i,values=out)
def run(tag):
    global TAG,X,L,D,T,IX
    check(tag);TAG=tag
    if not (R/tag/'natural_d4_plan.parquet').exists():
        net.init();long_run(tag);d4_states(tag)
        os.execv(sys.executable,[sys.executable,'-B','-u','-m','pomo_lehd_interpretability.gpf7.extensions',tag])
    ctx.setup(tag);X=ctx.X;L=ctx.L;T=ctx.T
    D=tab(R/tag/'natural_d4_plan.parquet');IX=D.groupby('i').indices
    batch(tag,'orient_cost',assignment,sorted(IX))
    values=[w for i in IX for w in read(output(tag,'orient_cost',i))['values']]
    y=pd.DataFrame(values,columns=['idx','r','rpp']).set_index('idx').sort_index()
    assert np.array_equal(y.index,D.index)
    table(R/tag/'natural_d4.parquet',D.join(y))
if __name__=='__main__':run(sys.argv[1])
