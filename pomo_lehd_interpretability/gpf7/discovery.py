"""Predeclared one nomination per training draw and method. Independent model-by-target prediction."""
from .statistics import data
from .base import *
from .panels import gp
from sklearn.preprocessing import StandardScaler,PolynomialFeatures,SplineTransformer
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor,ExtraTreesRegressor
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from scipy.stats import spearmanr
from scipy.linalg import solve
import warnings
warnings.filterwarnings('ignore')
OUT=['gap','endpoint','zu','zb','connection','allocation','order','stepU','stepB','anyB4','anyB6']
def arrays(tag):
    y=data(tag);z=load(R/tag/'features.npz')['f']
    a=y[y.k=='P'].sort_values('i').reset_index(drop=True)
    cols=['GP_P','GP_L','GP_P100','GP_L100','GP_BQ','K01','K04','K05','ratio','h','G','mean_nn','sd_nn','mean_5','balance','mean_cross','sep','mst_total','density_ratio']
    v={k:a[[k]].to_numpy() for k in cols}
    v.update(geometry=z[:,gp.basic],relational=z[:,gp.strong],short=z[:,gp.groups['short']],mst_density=a[['ratio','mean_nn','sd_nn','mean_5','balance','mean_cross','sep','density_ratio']].to_numpy(),full=z)
    v['both']=np.c_[v['ratio'],v['GP_L'],v['GP_P']]
    v['interaction']=np.c_[v['mst_density'],v['both'],v['K05']]
    targets={k:y[y.k==k].sort_values('i')[OUT].to_numpy() for k in 'PL'}
    return v,targets,a
def evaluate(tag):
    xt,train,meta0=arrays('dev');xtest,truth,meta1=arrays(tag);rows=[];raw={}
    for k in 'PL':
        final=np.empty_like(truth[k])
        for key in ['GP_P','GP_L','GP_BQ','K05','ratio','geometry','relational','short','mst_density','both','interaction','full','HGB']:
            X=xt['full' if key=='HGB' else key];z=xtest['full' if key=='HGB' else key]
            assert len(X)==len(train[k])
            if key=='HGB':
                for j,col in enumerate(OUT):
                    h=HistGradientBoostingRegressor(max_iter=60,learning_rate=.08,max_leaf_nodes=12,l2_regularization=4.,random_state=44,early_stopping=False)
                    final[:,j]=h.fit(X,train[k][:,j]).predict(z)
            else:
                pipe=[StandardScaler()]
                if key=='interaction':pipe+=[SplineTransformer(n_knots=4,degree=2),PolynomialFeatures(2,interaction_only=True)]
                model=make_pipeline(*pipe,Ridge(alpha=40))
                final=model.fit(X,train[k]).predict(z)
            raw[k+'_'+key]=final.copy()
            for j,col in enumerate(OUT):
                a=truth[k][:,j];b=final[:,j]
                rows.append(dict(k=k,target=col,method=key,R2=r2_score(a,b),MAE=np.mean(abs(a-b)),rho=spearmanr(a,b).statistic))
    table(R/tag/'discovery.csv',rows);npz(R/tag/'predictions.npz',**raw)
def active(q):
    return [q] if isinstance(q,int) else active(q[1])+active(q[2])
def expression(x,q):
    if isinstance(q,int):return x[:,q]
    a,b=expression(x,q[1]),expression(x,q[2])
    if q[0]==0:return a+b
    if q[0]==1:return a-b
    if q[0]==2:return np.clip(a*b,-12,12)
    if q[0]==3:return np.maximum(a,b)
    return np.minimum(a,b)
def score(x,y):
    z=x-x.mean(0);t=y-y.mean()
    return ((t@z)**2)/np.maximum(.0001,(z*z).sum(0)*(t@t))
def gp_search(x,y,g):
    # Tiny bounded symbolic search with tournament selection and subtree regrowth.
    def leaf():return int(g.integers(85))
    def mutation(a,b):return [int(g.integers(5)),a,b]
    pop=[mutation(leaf(),leaf()) for _ in range(64)];best=None
    for gen in range(12):
        X=np.column_stack([expression(x,q) for q in pop]);s=score(X,y)
        keep=np.argsort(-s)[:12];elite=[pop[j] for j in keep];best=elite[0];pop=elite.copy()
        while len(pop)<64:
            a=elite[int(g.integers(12))];b=elite[int(g.integers(12))] if g.random()<.3 else leaf()
            if len(active(a))+len(active(b))>7:a=leaf()
            pop.append(mutation(a,b))
    return best
def nominate():
    X,Y,m=arrays('dev');raw=X['full']
    mu=raw.mean(0);sd=raw.std(0).clip(1.e-5);z=(raw-mu)/sd
    from sklearn.tree import DecisionTreeRegressor
    out=[]
    for k,target in [('L','zu'),('P','zb')]:
        for draw in range(20):
            g=rng('nominate',k,draw)
            ids=m.block.isin(g.choice(m.block.unique(),int(.8*m.block.nunique()),replace=False))
            a=z[ids];y=Y[k][ids,OUT.index(target)]
            pred=gp_search(a,y,g)
            def modelq(method,q):
                v=expression(a,q);coef=np.polyfit(v,y,1) if v.std()>1e-7 else [0.,y.mean()]
                out.append(dict(k=k,target=target,method=method,seed=draw,q=q,beta=coef,complexity=2*len(active(q))-1))
            modelq('GP',pred)
            modelq('random',[int(g.integers(5)),int(g.integers(85)),int(g.integers(85))])
            modelq('expert',[1,53,55] if k=='L' else int([38,50,52,55,56][draw%5]))
            # One explicit formula/variable goes forward for each method.
            lin=Ridge(alpha=30.).fit(a,y)
            ix=np.argsort(-abs(lin.coef_))[:9]
            candidates=[int(j) for j in ix]+[[2,int(i),int(j)] for i in ix for j in ix if i<j]
            best=score(np.column_stack([expression(a,p) for p in candidates]),y).argmax()
            modelq('linear_interaction',candidates[best])
            h=SplineTransformer(n_knots=3,degree=2).fit_transform(a).reshape(len(a),85,-1)
            reg=Ridge(alpha=10).fit(h.reshape(len(a),-1),y)
            modelq('GAM',int(np.std((h*reg.coef_.reshape(85,-1)).sum(2),0).argmax()))
            t=ExtraTreesRegressor(n_estimators=24,max_depth=6,random_state=draw,n_jobs=1).fit(a,y)
            modelq('tree',int(t.feature_importances_.argmax()))
    freeze('nominations.json',dict(mu=mu,sd=sd,selection=out,primary='one test nomination per method, seed and target'))
def nominations(tag):
    X,Y,m=arrays(tag);cfg=read('nominations.json')
    z=(X['full']-cfg['mu'])/cfg['sd'];out=[]
    for item in cfg['selection']:
        a,b=item['beta'];v=a*expression(z,item['q'])+b
        for k in 'PL':
            target=item['target'];y=Y[k][:,OUT.index(target)]
            nz=v-v.mean();d=nz.std()
            if d:nz/=d
            r=(nz*y).mean()
            out.append(dict(k=k,source=item['k'],method=item['method'],target=target,draw=item['seed'],complexity=item['complexity'],
              r2=r2_score(y,v),price_cov=r,effective=r>.02,formula=str(item['q']),rho=spearmanr(y,v).statistic))
    table(R/tag/'nominations.csv',out)
if __name__=='__main__':
    tag=sys.argv[1]
    if tag=='dev':
        if not (Z/'nominations.json').exists():nominate()
    else:evaluate(tag);nominations(tag)
