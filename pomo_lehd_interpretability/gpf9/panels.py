"""Blind identity generation, original F85 and fast independent pre-solve features."""
from .base import *
from scipy.sparse.csgraph import minimum_spanning_tree,connected_components
from scipy.spatial import ConvexHull
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
from ..kul_v3.protocol import points,seed as source_seed

GEO=['nn','nn_cv','mst_ratio','hull','eigen_ratio']

def ancestry():
    files=[V6/'checks/ancestry.parquet',OUT.with_name('gp_functional_v1')/'data_roles.csv']
    for v in range(6,9):
        files+=sorted(OUT.with_name('gp_functional_v'+str(v)).glob('run/*/views.csv'))
    data=[];sources=[]
    for p in files:
        d=pd.read_parquet(p) if p.suffix=='.parquet' else pd.read_csv(p,dtype={'seed':str})
        data.append(d[['coord','canonical','seed','block']].astype(str))
        sources.append(dict(path=str(p.relative_to(ROOT)),n=len(d),sha256=digest(p)))
    z=pd.concat(data,ignore_index=True)
    return {c:set(z[c]) for c in z.columns},sources

def parameters(s,f):
    g=np.random.default_rng(s)
    if f=='uniform':
        return {'bounds':[.02,.98]}
    centers=g.uniform(.15,.85,(g.integers(3,9),2))
    g.integers(len(centers),size=100)
    g.normal(size=(100,2))
    return dict(centers=centers,sigma=[.125,.022] if f=='anisotropic' else [.04,.04],
                theta=g.uniform(-np.pi,np.pi),uniform=25 if f=='mixture' else 0)

def symmetry(x):
    # Coarse screen in addition to V7 canonical distance hashes.
    return min(arrhash(np.sort_complex(np.round(d4(x,v)@[1,1j],5))) for v in range(8))

def generate():
    if (OUT/'panels/identity.json').exists():
        return
    old,sources=ancestry()
    rows=[];collisions=[];y=[];syms=set()
    for phase,n in PHASES.items():
        for b in range(n):
            for f in FAMILIES:
                key=(phase,f,b)
                block='/'.join(map(str,(KEY,*key)))
                assert block not in old['block']
                prefix=block+'/source'
                x,m=points(prefix,0,50)
                j=0
                for ii in m.index[m.family==f]:
                    i=int(ii)
                    a=x[i]
                    s=source_seed(prefix,i,100)
                    vals=dict(coord=arrhash(a),canonical=canonical(a),seed=str(s))
                    fp=symmetry(a)
                    if any(v in old[c] for c,v in vals.items()) or fp in syms:
                        collisions.append(dict(block=block,source_index=i,**vals))
                        continue
                    syms.add(fp)
                    for c,v in vals.items():
                        old[c].add(v)
                    r=dict(idx=len(rows),phase=phase,family=f,block=block,b=b,j=j,source_index=i,
                           root=prefix+'/'+str(i),symmetry=fp,**vals,
                           params=json.dumps(parameters(s,f),default=enc,separators=(',',':')))
                    for purpose in ('sample','history','permutation','timing','mix'):
                        r[purpose+'_seed']=seed(*key,purpose,j)
                    for v in range(8):
                        assert np.array_equal(distance(d4(a,v)),distance(a))
                    rows.append(r)
                    y.append(a)
                    j+=1
                    if j==8:
                        break
                assert j==8
    npz('panels/inputs.npz',x=np.stack(y))
    csv('panels/roots.csv',rows)
    save('panels/identity.json',dict(sources=sources,collisions=collisions,n=len(rows),protocol=PROTOCOL,
         generator=digest(SRC.parent/'kul_v3/protocol.py'),generator_key=KEY,
         coordinates=digest(OUT/'panels/inputs.npz'),manifest=digest(OUT/'panels/roots.csv')))
    print('identity',len(rows),'collisions',len(collisions),flush=True)

def panel():
    ident=read('panels/identity.json')
    assert digest(OUT/'panels/inputs.npz')==ident['coordinates']
    assert digest(OUT/'panels/roots.csv')==ident['manifest']
    roots=tab('panels/roots.csv',dtype={'seed':str})
    x=load('panels/inputs.npz')['x']
    assert len(roots)==len(x)==1440 and (roots.idx==roots.index).all()
    assert all(arrhash(a)==h for a,h in zip(x,roots.coord))
    return roots,x

def extract(x,which='PL',geom=False):
    """Only active features plus optional geometry, FP64 on original FP32 input."""
    a=x.astype('d')
    f=np.zeros(85)
    d=cdist(a,a)
    e=minimum_spanning_tree(d).data
    w,h=np.ptp(a,axis=0)
    diag=np.hypot(w,h)
    if 'P' in which:
        r=pdist(a)
        half=(w+h)/2
        dm=(half+np.sqrt(half**2+2*99*w*h/np.sqrt(3)))/99
        u,c=np.unique(r,return_counts=True)
        modes=u[c==c.max()]
        f[11]=(np.linalg.norm(a-a.mean(0),axis=1).mean()/diag-.01)/.49
        f[23]=ConvexHull(a).volume/(w*h)
        f[36]=(len(modes)-1)/4949
        f[37]=modes.mean()/diag
        f[38]=np.partition(r,99)[:100].sum()/(100*dm)
        f[39]=(r.mean()-2*diag/100)/(100*(w+h+diag)/(4*99)-2*diag/100)
        f[50]=(e.sum()-diag)/(99*dm-diag)
    if 'L' in which:
        low=2*np.pi/(100*99*1.27/2)
        f[53]=(e.max()/diag-1/99)/(1-1/99)
        f[55]=(e.sum()/d.sum()-low)/(1/99-low)
        graph=np.zeros_like(d)
        graph[np.arange(100)[:,None],np.argpartition(d,7,axis=1)[:,:8]]=1
        f[77]=(connected_components(graph,connection='weak')[0]-1)/11
    if geom:
        nn=np.partition(d,1,axis=1)[:,1]
        v=np.linalg.eigvalsh(np.cov(a.T))
        g=[nn.mean(),nn.std()/nn.mean() if nn.mean() else 0,e.max()/e.sum() if e.sum() else 0,
           ConvexHull(a).volume,v[1]/v[0] if v[0]>0 else 0]
        return f,g
    return f

def f85(x):
    from ..c1.generate import extract_chunk
    from ..gpf.data import names
    assert names==gpdoc()['names']
    with TemporaryDirectory(dir=OUT/'panels') as td, ThreadPoolExecutor(4) as pool:
        base=Path(td)
        col=base/'order'
        col.write_text('\n'.join(names)+'\n')
        f=pd.concat(pool.map(extract_chunk,[(x,i,min(len(x),i+120),base,col) for i in range(0,len(x),120)]))
        assert (f.geometry_index==np.arange(len(x))).all()
        return f[names].to_numpy()

def features():
    if (OUT/'panels/check.json').exists():
        return
    roots,x=panel()
    check=[]
    ix=sorted(ACTIVE['P']+ACTIVE['L'])
    t=time.monotonic()
    hist=V7/'run/confirm'
    old=load(hist/'features.npz')['f'][:128]
    oldx=load(hist/'inputs.npz')['x'][:128]
    if not (OUT/'panels/full.npz').exists():
        allf=f85(np.concatenate([oldx,x]))
        npz('panels/full.npz',f=allf,seconds=time.monotonic()-t)
    data=load('panels/full.npz')
    allf=data['f']
    assert np.isfinite(allf).all()
    delta=np.max(abs(allf[:len(old)]-old),0)
    f=allf[len(old):]
    t=time.monotonic()
    fast,g=map(np.stack,zip(*(extract(a,geom=True) for a in x)))
    diff=abs(fast-f).max(0)
    for j,name in enumerate(gpdoc()['names']):
        check.append(dict(index=j,name=name,V7_F85=delta[j],new_fast=diff[j] if j in ix else None))
    csv('audit/feature_validation.csv',check)
    print('F85',float(data['seconds']),delta.max(),'active',diff[ix],flush=True)
    assert delta.max()<1e-10 and diff[ix].max()<1e-10
    gp=forecasts(f)
    q=roots[['idx','root','phase','family','block']].copy()
    for name,v in gp.items():
        q[name]=v
    for j in ix:
        q['f'+str(j)]=f[:,j]
    q[GEO]=g
    assert np.isfinite(q.select_dtypes('number')).all().all()
    csv('panels/presolve.csv',q)
    drift=[]
    for v in range(9):
        vals=np.stack([extract(d4(a,v).astype('f') if v<8 else a[np.random.default_rng(s).permutation(100)])
                       for a,s in zip(x,roots.permutation_seed)])
        result=forecasts(vals)
        if v==0:
            for name,p in result.items():
                np.testing.assert_allclose(p,gp[name],rtol=1e-10,atol=1e-10)
        drift.append(pd.DataFrame(dict(idx=roots.idx,operation=str(v) if v<8 else 'perm',**result)))
    csv('panels/symmetry.csv.gz',pd.concat(drift))
    save('panels/check.json',dict(original_n=len(old),active=ix,new_n=len(x),seconds_full=float(data['seconds']),
         seconds_replay_with_symmetry=time.monotonic()-t,extractor=digest(ROOT/'tools/g4a_f85.R'),
         f85=digest(OUT/'panels/full.npz'),presolve=digest(OUT/'panels/presolve.csv'),
         symmetry=digest(OUT/'panels/symmetry.csv.gz'),gp=GP_HASH))
if __name__=='__main__':
    generate()
    features()
