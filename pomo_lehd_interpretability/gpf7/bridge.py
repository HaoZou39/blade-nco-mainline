"""Secondary transfer to the fixed challenge roots. Fits use only the dev partition."""
from .panels import features,forecasts,cdist,gp
from .base import *
from .discovery import Ridge,make_pipeline,StandardScaler,HistGradientBoostingRegressor,r2_score,spearmanr
from .exact import dist,cost
from .diagnostics import PHASES,val,wr
from scipy.spatial import ConvexHull
from scipy.sparse.csgraph import minimum_spanning_tree
def gen(tag):
    root=R/tag
    if (root/'bridge.parquet').exists():return
    data=val(tag,'selection.csv');ids=sorted(data.i.unique())
    x=np.stack([read(root/'swap'/f'{i}.json.gz')['x'] for i in ids])
    f=features(x);p=forecasts(f);p['i']=ids
    ratios=[];rows=[];extra=[];px=[]
    for i,coord in zip(ids,x):
        doc=read(root/'swap'/f'{i}.json.gz')
        z=cdist(coord,coord);d=dist(coord);tree=minimum_spanning_tree(z).data
        ratios.append(tree.max()/tree.sum())
        hull=set(ConvexHull(coord).vertices);l=np.array(doc['l'])
        for key in data.kind[data.i==i]:
            case=doc['cases'][key];n,j,c=[case[h] for h in 'njc']
            for side,y in enumerate(case['pair']):
                pref=np.array(y['p']);role=y['role'];u=np.asarray(role['u'])
                prev=pref[-2];last=coord[c]-coord[prev];to=coord[n]-coord[c];home=coord[0]-coord[c]
                def sign(v,w):return np.sign(v[0]*w[1]-v[1]*w[0])
                def dot(v,w):return (v@w)/(np.linalg.norm(v)*np.linalg.norm(w))
                arr=coord[pref];b=np.roll(arr,-1,0);a=arr[:,0]@b[:,1]-arr[:,1]@b[:,0]
                rows.append(dict(i=i,kind=key,side=side,home=dot(to,home),forward=dot(last,to),angle=sign(last,to),direction=int(np.sign(a)),home_side=sign(home,to),hull=n in hull,
                      rank=int((z[c,u]<z[c,j]).sum()+1),absolute=z[c,n],advantage=role['advantage'],wait=min(y['wait']),freq=l[u].mean(),pre=role['startcost']))
                if key in ('E1','S1','M1','M2','M3','M8'):
                    endpoint=case['e']
                    if endpoint is not None:r=next(v for v in endpoint if v!=n)
                    else:r=min([h for h in u if h!=n and l[h]==l[n]],key=lambda h:z[n,h],default=j)
                    remote=case['u' if side==0 else 'v']
                    ix=[n,j,c,0,r,remote]
                    extra.append(dict(i=i,kind=key,side=side,position=len(px)))
                    px.append(np.r_[z[np.ix_(ix,ix)].ravel(),(l[ix]==l[n]).astype(float),np.sort(z[r,u])[1:5],np.mean(z[r,u]),np.std(z[r,u]),np.mean(l[u]==l[n])])
                for k0,name in enumerate(['NN','look','half']):
                    path=pref.tolist();left=list(u)
                    while left:
                        v=d[path[-1],left].copy()
                        if k0 and len(left)>1:
                            near=d[np.ix_(left,left)].copy();np.fill_diagonal(near,10**12)
                            v=v*k0+near.min(1)
                        path.append(left.pop(int(v.argmin())))
                    h=path[len(pref)];rows[-1].update({name+'_a':h,name+'_reg':role['cost'][list(u).index(h)]-role['V'],name+'_tour':cost(d,path)})
    p['ratio']=ratios
    table(root/'bridge_state.parquet',rows);table(root/'bridge_key.parquet',extra)
    npz(root/'bridge_features.npz',f=f,ids=ids,explicit=np.stack(px))
    table(root/'bridge.parquet',p);print(tag,len(ids),'feature rows',flush=True)
def dataset(tag):
    root=R/tag;g=val(tag,'bridge');u=load(root/'bridge_features.npz')
    assert np.array_equal(u['ids'],g.i)
    X={k:g[[k]].to_numpy() for k in ['GP_P','GP_L','GP_BQ','ratio','K05']}
    X.update(geometry=u['f'][:,gp.basic],relational=u['f'][:,gp.strong],short=u['f'][:,gp.groups['short']],both=g[['GP_P','GP_L','ratio']].to_numpy(),full=u['f'])
    ix=val(tag,'pairs');ix=ix[(ix.view=='0')&(ix.variant=='original')].copy()
    ix['row']=np.searchsorted(u['ids'],ix.i);ix['failure']=1-ix.both.astype(float)
    pri=ix[['i','kind','k','opt','tier','block','hitA','hitB','both','loss','correct','change','takeB']]
    h=val(tag,'bridge_state');r=pri[pri.k=='P'][['i','kind','opt','tier','block']].merge(h,on=['i','kind'])
    res=[]
    for k in ['NN','look','half']:
        z=r[['i','kind','opt','tier','block','side']].copy();z['k']=k
        z['loss']=100*r[k+'_reg']/r.opt;z['hit']=r[k+'_reg']==0;z['act']=r[k+'_a']
        res.append(z)
    z=pd.concat(res);z=z.groupby(['i','kind','tier','block','k']).agg(loss=('loss','mean'),both=('hit','min'),hit=('hit','mean'),change=('act','nunique')).reset_index()
    z['change']=z.change>1;pri=pri.copy();pri['hit']=(pri.hitA.astype(int)+pri.hitB)/2
    wr(tag,'alternatives',pd.concat([pri,z]).groupby(['kind','tier','k']).agg(n=('i','size'),hit=('hit','mean'),both=('both','mean'),loss=('loss','mean'),change=('change','mean')).reset_index())
    A=h[h.side==0].drop(columns=['side']);z=ix.merge(A,on=['i','kind'])
    z['turnaligned']=z.direction==z.angle;z['faces_home']=z.home>0;z['ahead']=z.forward>0
    res=[]
    for nm in ['turnaligned','faces_home','ahead','hull']:
        z['indicator']=z[nm];p=z.groupby(['kind','tier','k','indicator']).agg(n=('i','size'),both=('both','mean'),correct=('correct','mean'),loss=('loss','mean'),takeB=('takeB','mean')).reset_index()
        p['variable']=nm;res.append(p)
    wr(tag,'direction',pd.concat(res))
    return X,ix
def compare():
    X,dev=dataset('dev')
    for tag in PHASES:
        x,d=dataset(tag);out=[]
        for (k,kind,tier),v in dev[dev.kind.isin(['E1','S1','M1','M3'])].groupby(['k','kind','tier']):
            q=d[(d.kind==kind)&(d.k==k)&(d.tier==tier)]
            if len(q)<2:continue
            for key in [*X,'HGB']:
                name='full' if key=='HGB' else key
                model=HistGradientBoostingRegressor(max_iter=60,learning_rate=.08,max_leaf_nodes=12,l2_regularization=4.,random_state=44,early_stopping=False) if key=='HGB' else make_pipeline(StandardScaler(),Ridge(alpha=40))
                for target in ['failure','loss']:
                    a=model.fit(X[name][v.row],v[target]).predict(x[name][q.row]);b=q[target].to_numpy()
                    out.append(dict(kind=kind,tier=tier,k=k,n=len(b),method=key,target=target,R2=r2_score(b,a) if np.std(b)>0 else np.nan,MAE=np.mean(abs(a-b)),rho=spearmanr(a,b).statistic))
        wr(tag,'bridge',out)
def edge_probe():
    from .probing import reg,metrics
    def arrays(tag):
        y=val(tag,'truth');u=val(tag,'bridge_key')
        ix=y[['i','kind','side']].merge(u,on=['i','kind','side'],validate='one_to_one',how='left').position.to_numpy()
        z=load(R/tag/'bridge_features.npz')['explicit'][ix]
        g=load(R/tag/'geo_features.npz')['strong']
        X={'explicit':np.c_[g,z]}
        for k,w in [('L','D5'),('L','D6'),('P','product')]:
            with np.load(R/tag/f'features_{k}.npz') as f:X['explicit_'+w]=np.c_[g,z,f[w]]
        return X,y
    X,y=arrays('dev')
    for tag in PHASES:
        Z,u=arrays(tag);e=val(tag,'edits_P');res=[]
        for key,z in X.items():
            mu=z.mean(0);sd=z.std(0).clip(1e-6)
            labels=['endpoint','price','edge','short','future','T','gamma','wait']
            pred=reg(((z-mu)/sd).astype('d'),y[labels].to_numpy(),((Z[key]-mu)/sd).astype('d'))
            for j,col in enumerate(labels):
                for kind in ('E1','S1'):
                    for tier in ('C0','C1'):
                        mask=(e.kind==kind)&(e.tier==tier)
                        result=metrics(u[col].to_numpy(),pred[:,j],mask.to_numpy(),col in ['edge','endpoint'])
                        if result:res.append(dict(site=key,kind=kind,tier=tier,target=col,**result))
        wr(tag,'explicit',res)
if __name__=='__main__':
    for t in ['dev',*PHASES]:gen(t)
    compare();edge_probe()
