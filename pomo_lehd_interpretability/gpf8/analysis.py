"""Secondary checks. Blocks and mother graphs stay intact in all train/test contrasts."""
from .base import *
from itertools import permutations
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler,SplineTransformer
from sklearn.metrics import r2_score,mean_absolute_error,roc_auc_score,brier_score_loss
from sklearn.model_selection import GroupKFold
from scipy.stats import norm
from scipy.special import expit
from threadpoolctl import threadpool_limits
from .bank import configuration
def regress(tag):
    dst=R/tag;roots=tab(dst/'roots.parquet');steps=tab(dst/'steps.parquet');beh=tab(dst/'behavior.parquet');m=meta(tag)
    assert set(m.i)==set(roots.i)
    cost=[];slopes=[];mechanism=[];sensitivity=[]
    for k in 'LP':
        paths=steps[steps.k==k]
        r=roots[roots.k==k].sort_values('i').copy().set_index('i')
        out=r[['gap','count','zu','u_rem','pair','zb','b_rem','u0','up','b0','bp','zero','inter']].copy()
        out['dynamic_resid']=out.gap-out[['u0','up','b0','bp']].sum(1)
        out['endpoint']=out.zu+out.u_rem;out['internal']=out.zb+out.b_rem
        b5=paths[paths.B5];strict=beh[(beh.src==k)&(beh.k==k)&beh.primary&(beh.kind=='E1')&(beh.tier=='C1')&(beh.view=='0')]
        def add(key,q,val='rpp'):out[key]=q.groupby('i')[val].sum().reindex(out.index,fill_value=0)
        for key in ['B4','B5','B6','B7','entry','leave','inside']:
            add(key,paths[paths[key]])
        for key,v in [('U_only',paths.B5&~paths.B7),('S_only',~paths.B5&paths.B7),('shared',paths.B5&paths.B7),('other',~paths.B5&~paths.B7),
            ('old',paths.B4&paths.origin.isin([1,5])),('excluded',paths.B4&paths.origin.isin([2,4])),('optional',paths.B4&paths.origin.eq(3)),('born',paths.B4&paths.fresh),('ongoing',paths.B4&~paths.fresh),
            ('enter_same',paths.B4&paths.taken&~paths.crossnext),('enter_cross',paths.B4&paths.taken&paths.crossnext)]:
            add(key,paths[v])
        cats=['A0','AT','A1','A2n','A2k','A3','A4']
        for key in cats:add(key,strict[strict.cls==key],'rB')
        out['unmatched']=out.B5-out[cats].sum(1);out['outside']=out.gap-out.B5
        for cols in [['U_only','S_only','shared','other'],['count','zu','u_rem','pair','zb','b_rem'],['u0','up','b0','bp','dynamic_resid'],cats+['unmatched','outside']]:
            assert np.max(abs(out[cols].sum(1)-out.gap))<1.e-8
        assert out.unmatched.min()>-1.e-8
        for key in ['H','h','G','F','GP_P','GP_L','ratio','balance','mst_max','mean_nn','blockno','family','F77']:
            if key in m:out[key]=m[key]
        out['i']=out.index;out['k']=k;cost.append(out)
        fields=[u for u in out if u not in ('H','h','G','F','GP_P','GP_L','ratio','balance','mst_max','mean_nn','blockno','family','F77','i','k')]
        for pop,sub in [('all',out),('G_support',out.dropna(subset=['G'])),('near',out[out.h<=out.h[out.h>0].median()])]:
            for target in ['GP_P','GP_L','G','h','H','ratio','F77']:
                if target not in sub:continue
                y=sub.dropna(subset=[target]);sd=y[target].std(ddof=0)
                if len(y)<10 or sd<=1e-12:continue
                for adjust in ['none','blockno','family']:
                    values=y[[target]+fields]
                    u=values-values.mean() if adjust=='none' else values-values.groupby(y[adjust]).transform('mean')
                    X=u[target].values/(sd if target!='H' else 1)
                    if X@X<1e-10:continue
                    coef=X@u[fields].values/(X@X)
                    assert abs(sum(coef[fields.index(key)] for key in cats+['unmatched','outside'])-coef[0])<1.e-8
                    slopes.extend(dict(k=k,x=target,support=pop,adjust=adjust,n=len(y),component=g,b=b) for g,b in zip(fields,coef))
        for desc,w in [('all',paths.B4),('fresh',paths.B4&paths.fresh),('ongoing',paths.B4&~paths.fresh),('short',paths.B4&(paths.wait<=3)),('long',paths.B4&(paths.wait>=4))]:
            vec=[]
            for h in [0,1]:
                num=(m.H==h).sum();g=paths[w&(paths.H==h)];bad=g[g.taken]
                a=(len(g)/num if num else np.nan,len(bad)/len(g) if len(g) else np.nan,bad.rpp.mean())
                vec.append(a)
                mechanism.append(dict(k=k,subset=desc,H=h,roots=num,n=len(g),mistakes=len(bad),action_errors=(~g.hit).sum(),frequency=a[0],err=a[1],severity=a[2],loss=np.prod(a),other=g[~g.taken].rpp.sum()/max(1,num)))
            delta=np.zeros(3)
            for order in permutations(range(3)):
                state=list(vec[0])
                for j in order:
                    prev=np.prod(state);state[j]=vec[1][j];delta[j]+=(np.prod(state)-prev)/6
            if np.isfinite(delta).all():assert abs(delta.sum()-(np.prod(vec[1])-np.prod(vec[0])))<1.e-10
            mechanism.append(dict(k=k,subset=desc,H='difference',frequency=delta[0],err=delta[1],severity=delta[2],loss=delta.sum()))
        for h in [0,1]:
            total=b5[b5.H==h];z=strict[strict.H==h];n=z.ar.sum()
            sensitivity.append(dict(k=k,H=h,den=len(total),matched=len(z),ar=n,a2=(z.cls=='A2n').sum(),b5=total.rpp.sum(),cost=z[z.cls=='A2n'].rB.sum()))
    table(dst/'costs.parquet',pd.concat(cost));table(dst/'slopes.csv',slopes);table(dst/'b4_shapley.csv',mechanism);table(dst/'probabilities.csv',sensitivity)
def predict(tag):
    dst=R/tag;q=tab(dst/'steps.parquet');d=tab(dst/'costs.parquet');m=meta(tag)
    reg=tab(dst/'reduced.parquet');opts=tab(dst/'behavior.parquet');a=opts[(opts.view=='0')&(opts.src==opts.k)].drop_duplicates(['k','i','step'])
    models={'ridge':make_pipeline(StandardScaler(),Ridge(alpha=10.)),'HGB':HGB(max_iter=50,max_leaf_nodes=8,l2_regularization=5,learning_rate=.12,random_state=21),
            'spline':make_pipeline(StandardScaler(),SplineTransformer(n_knots=4,degree=2),Ridge(alpha=10.))}
    results=[];predictions=[]
    def cv(name,k,source,x,target,y,b,category=False,modelnames=None):
        keep=np.isfinite(y);x0=np.nan_to_num(x[keep]);y0=y[keep];b0=b[keep]
        if len(y0)<30 or len(set(b0))<4 or y0.std()<1e-10:return
        for key,model in models.items():
            if modelnames and key not in modelnames:continue
            estimate=np.full(len(y0),np.nan)
            for tr,te in GroupKFold(n_splits=4).split(x0,y0,b0):
                estimate[te]=model.fit(x0[tr],y0[tr]).predict(x0[te])
            results.append(dict(k=k,pop=name,model=key,x=source,y=target,n=len(y0),R2=r2_score(y0,estimate),MAE=mean_absolute_error(y0,estimate),
                AUROC=roc_auc_score(y0,estimate) if category else np.nan,Brier=brier_score_loss(y0,estimate.clip(0,1)) if category else np.nan))
    for k in 'LP':
        df=d[d.k==k].sort_values('i').set_index('i');b=m.blockno.values
        weak=['mean_nn','mean_d','sd_d','spread','balance','sd_nn']
        strong=weak+['mean_cross','bridge_rank2','sep','density_ratio','mst_total','ratio','mst_in']
        for target in ['gap','B4','B5','A2n','zu','zb','zero','inter','endpoint','internal']:
            for name,cols in [('ratio',['ratio']),('geo',weak),('strong',strong),('GP',['GP_'+k]),('strong+GP',strong+['GP_'+k])]:
                cv('root',k,name,m[cols].values,target,df[target].values,b,modelnames=['ridge','HGB'])
        sub=q[(q.k==k)&q.unique].copy()
        sub['rarity']=sub.wait/sub.m;sub['costlevel']=100*sub.cum/sub.opt
        sub['family_id']=sub.family.astype('category').cat.codes
        sub['H4']=sub.H*sub.B4.astype(int)
        sub['own']=sub.M
        # Candidate-rich diagnostics never use the actual B action or margin as an adjacent-state predictor.
        geom=['family_id','m','local','dn','density','dnj','home','nhome','jhome','sd','angle']
        for typ in ['B4','B5','B7','B3']:
            f=sub[sub[typ]].copy()
            if f.empty:continue
            adj=a[a.k==k][['i','step','MA','rnA','pA','gap3A']].rename(columns={'step':'j'})
            f=f.merge(adj,on=['i','j'],how='inner')
            # MA uses the pair fixed by the problem. The leak-free check excludes all j-indexed quantities.
            if len(f)>30:
                for name,cols in [('basic',['m','dn','home']),('strong',['m','dn','density','home','nhome','sd','angle','prev','cum']),('adjacent',['m','dn','density','home','nhome','sd','angle','prev','cum','rnA','pA']),('native',['m','dn','density','home','nhome','sd','angle','prev','cum','conf'])]:
                    for y0 in ['taken','rpp']:
                        cv('adjacent_'+typ,k,name,f[cols].values,y0,f[y0].values.astype(float),f.block.values,y0=='taken',['ridge','HGB'])
        sel=sub[sub.B4].copy()
        for name,cols in [('baseline',['H','family_id','m']),('geometry',['H',*geom]),('value',['H',*geom,'rnn']),('wait',['H',*geom,'rnn','wait','price']),('history',['H',*geom,'rnn','wait','price','cum','prev','fresh']),('native',['H',*geom,'rnn','wait','price','cum','prev','fresh','conf'])]:
            cv('B4',k,name,sel[cols].values.astype(float),'take',sel.taken.values.astype(float),sel.block.values,True)
        b=tab(dst/'anchors.parquet');b=b[b.k==k].merge(sub,on=['i','j','block','m','k','stage','family','H'],suffixes=('_A',''))
        if len(b):
            b['f']=b['T']+b.local
            for name,cols in [('geometry',geom),('axes',geom+['f']),('adjusted',geom+['f','wait','price_A','cum'])]:
                cv('natural_axes',k,name,b[cols].values.astype(float),'minusM',-b.M.values,b.block.values)
    table(dst/'cv.csv',results)
def adjust(tag):
    root=R/tag;all0=tab(root/'steps.parquet');out=[]
    for k in 'LP':
        y=all0[(all0.k==k)&all0.B4].copy();y['gen']=y.family.astype('category').cat.codes
        cols=['gen','m'];panels={}
        for stage,extra in enumerate([[],['dn','local','dnj','density','angle','home','nhome','jhome'],['rnn','nopt'],['price','wait'],['fresh','prev','cum'],['conf']]):
            cols=cols+extra
            if len(y)<20 or y.H.nunique()<2:continue
            x=np.nan_to_num(y[cols].values.astype(float));p=np.zeros(len(y))
            for tr,te in GroupKFold(4).split(x,groups=y.block):
                if y.H.values[tr].std()==0:p[te]=y.H.values[tr].mean()
                else:p[te]=make_pipeline(StandardScaler(),LogisticRegression(max_iter=500,C=.5)).fit(x[tr],y.H.values[tr]).predict_proba(x[te])[:,1]
            panels[stage]=p
        if not panels:continue
        common=np.all([(v>.05)&(v<.95) for v in panels.values()],axis=0)
        for i,p in panels.items():
            for mode,mask in [('each',(p>.05)&(p<.95)),('fixed',common)]:
                vals=[]
                for h in (0,1):
                    good=mask&(y.H.values==h)
                    if good.sum()<5:vals.append(np.nan);continue
                    vals.append(np.average(y.taken.values[good],weights=(1-p[good]) if h else p[good]))
                out.append(dict(k=k,stage=i,pop=mode,n=mask.sum(),fraction=mask.mean(),low=vals[0],high=vals[1],difference=vals[1]-vals[0]))
    table(root/'overlap.csv',out)
def factorial(tag):
    x=tab(R/tag/'axes.parquet');out=[]
    for (k,i),g in x.groupby(['k','i']):
        b=g[g.level==0].sort_values('future');f=b.future.values;y=-b.M.values
        valid=np.diff(f)!=0;slopes=np.diff(y)[valid]/(np.diff(f)[valid]/1.e6)
        dx=g[g.level==1].set_index('node');dy=g[g.level==2].set_index('node')
        local=np.nan;future=np.nan
        if len(dx):
            assert np.array_equal(dx.future,dy.future)
            local=np.mean((-dy.M+dx.M)/(dy.local-dx.local)*1.e6)
            if np.ptp(f)>0:future=np.mean([(float(q.M[q.low].iloc[0])-float(q.M[q.high].iloc[0]))*1.e6/np.ptp(f) for q in [dx,dy]])
        out.append(dict(k=k,i=i,block=g.block.iloc[0],m=g.m.iloc[0],n=len(b),four=np.isfinite(local+future),a=local,f=future,both=float(local<0 and future>0) if np.isfinite(local+future) else np.nan,
            minority=np.mean(slopes<0) if len(slopes) else np.nan,nonmono=(slopes<0).any() and (slopes>0).any(),crosses=min(b['T'])<0<max(b['T']),near=(abs(b['T'])<.0005*b.opt).any(),slope=np.polyfit(f/1.e6,y,1)[0] if np.ptp(f)>0 else np.nan))
    table(R/tag/'factorial.csv',out)
def main(tag):
    with threadpool_limits(limits=1):
        regress(tag);factorial(tag);adjust(tag);predict(tag)
if __name__=='__main__':main(sys.argv[1])
