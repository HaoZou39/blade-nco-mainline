# Adapted from read-only gpf6/panels.py for the separate V8 workspace.
"""Blind, lineage-checked design. No model calls. Versioned generators use exactly the V1 generator function."""
from .base import *
from ..gpf.data import points,families,canonical,names
from ..kul_v3.protocol import seed as point_seed
from ..gpf2formal.core import cuts,normalize,split,features3,prim
from ..gpf5 import mathgp as math
from ..gpf import gp,design
from ..c1.generate import extract_chunk
from scipy.spatial.distance import cdist
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
from functools import lru_cache
import warnings
PLANS={'pilot':(8,16),'dev':(32,50),'cal':(16,50),'confirm':(32,75),'replica':(24,50),'ood':(32,24),'novel':(16,16)}
from .novel import OOD,ood
def geom(y):
    ll,h=cuts(y);check,edge=split(y);assert np.array_equal(ll[0],check)
    yc=y.astype('d')-y.mean(0)
    vec=np.linalg.eigh(yc.T@yc)[1][:,-1]
    ex=[np.argsort(np.argsort(g,kind='stable'))>=len(y)//2 for g in (yc[:,0],yc[:,1],yc@vec)]
    d=cdist(y,y);w=prim(d)[1];l=ll[0]
    q=d[l==0][:,l==1];local=np.sort(d,axis=1)[:,1:7]
    par=prim(d)[0];nn=np.argsort(-w,kind='stable')
    # Third cut chosen for matching the short tail of the inter-side distance distribution.
    from scipy.sparse.csgraph import connected_components
    tree=np.zeros_like(d);tree[par,np.arange(1,len(y))]=1
    def descr(k):
        i,j=par[k],k+1;tree[i,j]=0
        count,s=connected_components(tree,directed=False);tree[i,j]=1
        assert count==2
        vals=d[s==0][:,s==1];return np.r_[vals.min(),np.quantile(vals,[.05,.25,.5,.75]),min(s.sum(),len(y)-s.sum())/len(y)],s
    main,_=descr(nn[0])
    score,alt,jj=min(((np.linalg.norm((a-main)/[.1,.15,.2,.25,.25,.15]),j,b) for j in nn[1:] for a,b in [descr(j)]),key=lambda e:e[0])
    h.update(a=edge[0],b=edge[1],match_score=score,match_idx=int(alt),mst_total=w.sum(),ratio=w.max()/w.sum(),mst_in=(w.sum()-w.max())/(len(w)-1),
             median_nn=np.median(local[:,0]),mean_nn=local[:,0].mean(),mean_5=local[:,:5].mean(),sd_nn=local[:,0].std(),
             mean_d=d.sum()/(len(y)*(len(y)-1)),sd_d=d[np.triu_indices(len(y),1)].std(),mean_cross=q.mean(),
             bridge_rank2=np.sort(q.ravel())[1],spread=np.linalg.norm(np.ptp(y.astype('d'),axis=0)),
             balance=min(l.sum(),len(y)-l.sum())/len(y),sep=w.max()/np.mean(local[:,0]),density_ratio=local[l==0,0].mean()/local[l==1,0].mean())
    return np.vstack([ll,*ex,jj]).astype('i1'),h
def generate(arg):
    tag,b,n=arg;prefix=f'{KEY}/{tag}/{b}';g=rng('draw',prefix);ranks=g.permutation(n)
    if tag in ('ood','novel'):
        ix=b%4 if tag=='ood' else 4+b%2
        f=OOD[ix];ids=np.arange(n)
        seeds=[seed('ood',prefix,j) for j in ids]
        ys=np.stack([ood(ix,np.random.default_rng(s),100) for s in seeds])
    else:
        f=families[b%4];x,m=points(prefix,0,5*n+10)
        ids=m.index[m.family==f].to_numpy()[:n];ys=x[ids];seeds=[point_seed(prefix,int(j),100) for j in ids]
    assert ys.shape==(n,100,2) and ys.dtype=='f'
    labels=[];rows=[]
    for j,y in enumerate(ys):
        lab,h=geom(y);labels.append(lab)
        rows.append(dict(i=b*n+j,root=prefix+'/'+str(ids[j]),family=f,block=prefix,blockno=b,j=j,rank_draw=ranks[j],source_index=ids[j],seed=str(seeds[j]),role=tag,coord=hash_arr(y),canonical=canonical(y),**h))
    return rows,ys,labels
def fresh(d,tag):
    src=[tab(V6/'checks/ancestry.parquet')]+[tab(f) for f in (V6/'run').glob('*/views.csv')]
    src.extend(tab(f,dtype={'seed':str}) for f in (V7/'run').glob('*/views.csv'))
    for u in PLANS:
        if u!=tag and (R/u/'views.csv').is_file():src.append(tab(R/u/'views.csv',dtype={'seed':str}))
    old=pd.concat(src,ignore_index=True);e={}
    for col in ['coord','canonical','block','root','seed']:
        if col!='block':assert d[col].is_unique,col
        e[col]=len(set(d[col].astype(str))&set(old[col].dropna().astype(str)))
    assert not any(e.values()),e
    return dict(comparisons=len(old),distinct_roots=len(d),collisions=e)
def features(x):
    with TemporaryDirectory() as td:
        base=Path(td);fp=base/'order';fp.write_text('\n'.join(names)+'\n')
        with ThreadPoolExecutor(max_workers=CPU) as ex:
            step=max(48,(len(x)+19)//20)
            f=pd.concat(ex.map(extract_chunk,[(x,i,min(len(x),i+step),base,fp) for i in range(0,len(x),step)]))
    assert (f.geometry_index==np.arange(len(x))).all()
    y=f[names].to_numpy()
    assert np.isfinite(y).all()
    np.testing.assert_allclose(y[:,math.IX],[features3(a) for a in x],atol=1e-10,rtol=1e-10)
    return y
def predict(f,d):
    tr,z=gp.prepare();fit=tr.role.eq('fit')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        s,_,idx,valid=design.signals(d,f,tr[fit],z[fit],math.doc,None,'extreme',math.lock['policy']['L']['j_cap'])
    ix=np.flatnonzero(fit)[idx]
    z3=(f[:,math.IX]-math.mu)/math.sd
    full=math.formula(z3)
    full.rename(columns={'H':'GP_floor_branch','second':'GP_second','first':'GP_first'},inplace=True)
    full['H']=((full.x>0)&(full.t<0)).astype(int)
    assert np.array_equal(full.H==1,full.h>0)
    full['quad']=np.where(full.x>0,'+','-')+np.where(full.t<0,'-','+')
    np.testing.assert_allclose(gp.value(math.doc,f),full.F,rtol=0,atol=2e-12)
    full['F']=gp.value(math.doc,f)
    for j in math.IX:full['F'+str(j)]=f[:,j]
    for g in gp.models('L','main'):full['seed'+str(g['seed'])]=gp.value(g,f)
    a,b=math.lock['policy']['L']['jG'][:2];full['G']=(s.G-a)/b;full['G_raw']=s.G;full['donors']=valid.sum(1)
    assert ((full.donors>=8)==full.G.notna()).all()
    return full,ix,valid
from types import SimpleNamespace
docs=read(OLD[1]/'formula_lock.json')['docs']
def formulae():
    bq=read(gp.BQ/'f85_feature_definition_registry.json')
    f=next(m for m in read(gp.D1/'02_historical_bq_knowledge_provenance.json')['complete_formulas'] if m['formula']==gp.GP)
    tasks=docs.copy()
    tasks['BQ']=dict(tree=f['tree'],mu=bq['scaler']['input_center'],sd=bq['scaler']['input_scale'],center=f['target']['center'],scale=f['target']['scale'],formula=gp.GP)
    return tasks
def forecasts(f):
    result={}
    for k,doc in formulae().items():
        result['GP_'+k]=gp.value(doc,f)
    reg=read(gp.D1/'03_structural_feature_registry.json')['features']
    doc=formulae()['BQ']
    for k in ['K01','K04','K05']:
        ix=reg[k]['raw_f85_inputs'][0]['feature_index']
        result[k]=(f[:,ix]-doc['mu'][ix])/doc['sd'][ix]
    return pd.DataFrame(result)
def build(tag):
    check(tag)
    dst=R/tag;dst.mkdir(parents=True,exist_ok=True)
    blocks,n=PLANS[tag]
    if (dst/'identities.json').exists():return
    split(np.random.default_rng(3).random((100,2)))
    with mp.get_context('fork').Pool(min(20,blocks)) as workers:
        rec=workers.map(generate,[(tag,b,n) for b in range(blocks)])
    x=np.vstack([it[1] for it in rec]);l=np.vstack([it[2] for it in rec])
    d=pd.DataFrame([q for it in rec for q in it[0]])
    assert (d.i==d.index).all() and l.shape==(len(x),7,100)
    info=fresh(d,tag)
    npz(dst/'inputs.npz',x=x,lab=l)
    table(dst/'views.csv',d)
    f=load(dst/'features.npz')['f'] if (dst/'features.npz').is_file() else features(x)
    npz(dst/'features.npz',f=f)
    v,ids,valid=predict(f,d)
    npz(dst/'donors.npz',ids=ids,valid=valid)
    table(dst/'meta.parquet',pd.concat([d,v,forecasts(f)],axis=1))
    result=dict(tag=tag,blocks=blocks,n=len(d),inputs=digest(dst/'inputs.npz'),forecast=digest(dst/'meta.parquet'),registry=info,features=digest(dst/'features.npz'))
    save(dst/'identities.json',result)
    print(tag,result,flush=True)
if __name__=='__main__':build(sys.argv[1])
