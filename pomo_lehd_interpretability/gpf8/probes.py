"""Frozen cross-panel scores from geometry, native activations and three independent random networks."""
from .bank import *
from .suffix import details
from .oracle import four
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score,mean_absolute_error,roc_auc_score,average_precision_score,brier_score_loss
from scipy.stats import spearmanr
from scipy.special import expit
from threadpoolctl import threadpool_limits
def alternate(z):
    q=z['pair'][0]['role'];r=z['pair'][1]['role']
    return bool(q['best']!=r['best'])
def candidates(tag):
    data=inputs(tag);df=meta(tag);ids=df[df.rank_draw< (2 if tag in ('pilot','dev','cal','novel') else 4)]
    groups0=defaultdict(list)
    for k in 'LP':
        t=load(R/tag/f'native_{k}.npz')['t']
        for i,h in ids.iterrows():
            x=data['x'][i];l=data['lab'][i,0];m=[5,8,10,12][(int(h.blockno)+int(h.rank_draw))%4];p=t[i,:-m];u=np.sort(t[i,-m:])
            d=dist(x);c=p[-1];order=u[np.argsort(d[c,u])];values=four(d,l,p,u)[1]
            for j0,n in enumerate(u):
                j=next(a for a in order if a!=n);a=next(w for w in order[::-1] if w not in (j,n))
                g=details(d,l,p,u,n,j);wait=np.flatnonzero(values[j0]==values[j0].min())
                side=dict(p=p,role=g,wait=wait)
                groups0[m].append(dict(pid=f'all{i}-{k}-{n}',i=i,src=k,kind='all',block=h.blockno,m=m,H=h.H,n=n,j=j,c=c,u=a,v=a,x=x,l=l,pair=[side,side],chosen=int(t[i,-m]==n)))
    for mm,x in groups0.items():
        for j in range(0,len(x),64):yield x[j:j+64]
def targets(h):
    data=[]
    for side,t in enumerate(h['pair']):
        z=t['role'];n=h['n'];v={'pid':h['pid'],'i':h['i'],'src':h['src'],'kind':h['kind'],'block':h['block'],'m':h['m'],'side':side,'n':n,'chosen':h.get('chosen',None),'switch':alternate(h)}
        for key in ('local','future','T','T0','gamma','price'):
            v[key]=np.nan if z[key] is None else z[key]/1.e6
        v.update(wait=min(t['wait']),member=int(n in z['best']),necessary=float(z['price']>0) if z['price'] is not None else np.nan)
        if 'cost' in z:v['regret']=(z['cost'][list(z['u']).index(n)]-z['V'])/1.e6
        else:v['regret']=(z['Qn']-z['V'])/1.e6
        data.append(v)
    return data
def fetch(tag,k,name):
    path=R/tag/f'probe/{name}_{k}.parquet';store0=R/tag/f'probe/{name}_{k}.npz'
    if path.exists() and store0.exists():return
    crit=lambda z:z['src']=='C' and z['kind'] in ('M1','M2','M3','S1','E1','M8') or z['primary'] and z['kind'] in ('E1','M1','S1')
    calls=groups(tag,crit) if name=='pairs' else candidates(tag)
    obs0=[];values=defaultdict(list);maps={}
    for obs in calls:
        for h in obs:
            obs0.extend(targets(h))
        g=Engine(k,obs)
        mx=np.array([strength(h)[0] for h in obs]);v=np.array([strength(h)[1] for h in obs]);rel=np.array([strength(h)[2] for h in obs])
        values['simple'].append(mx);values['strong'].append(v);values['cut'].append(rel)
        for rnd in (0,191,283,397):
            e=g if not rnd else Engine(k,obs,random=rnd)
            for site,y0 in e.feat.items():
                if rnd and site not in ['D5','D6','site','P6','heads','glimpse','product','logits_raw','query','D3']:continue
                y=e.cpu(y0.flatten(1))
                if y.shape[2]>96:
                    if site not in maps:maps[site]=rng('project',k,site).normal(size=(y.shape[2],96)).astype('f')/np.sqrt(y.shape[2])
                    y=y@maps[site]
                values[site+('_'+str(rnd) if rnd else '')].append(y)
    if not obs0:return
    table(path,obs0);npz(store0,**{s:np.concatenate(y).astype('f') for s,y in values.items()})
@torch.inference_mode()
def capture_all(tag):
    init();check(tag)
    for k in 'LP':
        for name in ['pairs','all']:fetch(tag,k,name)
    verify()
def feature(x):
    for site in x:
        yield site,x[site]
        if site in ['site','D5','D6','heads','glimpse','product','logits_raw','D3','P6','E','site_191','D5_191','heads_191']:
            yield 'strong+'+site,np.concatenate((x['strong'],x[site]),2)
def quality(y,p,cl=False):
    mask=np.isfinite(y)&np.isfinite(p);y=y[mask];p=p[mask]
    if len(y)<3 or y.std()<1.e-10:return {'n':len(y)}
    out=dict(n=len(y),r2=r2_score(y,p),mae=mean_absolute_error(y,p),rho=spearmanr(y,p).statistic if np.std(p)>1.e-10 else np.nan,mean=y.mean(),
        direction=np.mean((np.sign(y)==np.sign(p))[y!=0]),p95=np.quantile(abs(y-p),.95))
    if cl:
        pred=np.clip(p,0.,1.);out.update(auroc=roc_auc_score(y,p),auprc=average_precision_score(y,p),brier=brier_score_loss(y,pred))
    return out
def readout(tag,k,name):
    train='pilot' if tag=='pilot' else 'dev'
    def get(tag):
        x=load(R/tag/f'probe/{name}_{k}.npz');d=tab(R/tag/f'probe/{name}_{k}.parquet')
        assert not d.duplicated(['pid','side']).any()
        a=d[d.side==0].pid.values;b=d[d.side==1].pid.values
        assert (a==b).all() and all(len(a)==len(y) for y in x.values())
        return d,dict(feature(x))
    a,x=get(train);b,y=get(tag);result=[];score=[]
    names=['local','future','T','T0','gamma','price','wait','member','necessary','regret']+(['chosen'] if name=='all' else [])
    # Explicit key reordering, no assumption that adjacent rows have the same parent.
    def key(d,side):return d[d.side==side].set_index('pid',drop=False).loc[d[d.side==0].pid]
    a0,a1=[key(a,z) for z in (0,1)];b0,b1=[key(b,z) for z in (0,1)]
    for change in ([False,True] if name=='pairs' else [False]):
        def design(v):
            if change:return v[:,0]-v[:,1]
            return np.concatenate([v[:,0],v[:,1]]) if name=='pairs' else v[:,0]
        def values(d0,d1):
            if change:return d0[names].astype(float).values-d1[names].astype(float).values
            return pd.concat([d0,d1] if name=='pairs' else [d0])[names].astype(float).values
        X=values(a0,a1);Y=values(b0,b1)
        agree=b0['switch'].values;order=np.tile(agree,2) if name=='pairs' and not change else agree
        if change:
            ix=rng('sign',k,train).choice([-1.,1.],len(X));iy=rng('sign',k,tag).choice([-1.,1.],len(Y));X*=ix[:,None];Y*=iy[:,None]
        for site,z in x.items():
            A=design(z).astype(float);B=design(y[site]).astype(float)
            if change:A*=ix[:,None];B*=iy[:,None]
            mu=A.mean(0);sd=A.std(0).clip(1.e-6)
            if change:mu=0.
            A=(A-mu)/sd;B=(B-mu)/sd
            for j,nm in enumerate(names):
                mask=np.isfinite(X[:,j])
                if mask.sum()<10:continue
                model0=Ridge(alpha=20.,fit_intercept=not change).fit(A[mask],X[mask,j]);pred=model0.predict(B)
                if change:assert np.allclose(model0.predict(-B),-pred)
                which=[('all',np.ones(len(Y),bool))]
                if name=='pairs':which.append(('switch',order))
                for grp,sel in which:
                    stat=quality(Y[sel,j],pred[sel],not change and nm in ('chosen','necessary','member'))
                    result.append(dict(k=k,sample=name,group=grp,feature=site,target=nm,change=change,**stat))
                if site in ['strong','cut','D5','D6','product','heads','glimpse','site','logits_raw','strong+site'] and nm in ['future','T','member','necessary','regret']:
                    ps=pred*iy if change else pred
                    # For each candidate, compare the frozen readout with the independently computed cost and the actual choice.
                    if name=='all':
                        df=b0[['pid','i','src','block','m','n','member','regret','chosen']].copy();df['pred']=ps;df['target']=nm;df['site']=site
                        score.append(df)
                    elif site in ['D5','product','strong','site'] and nm in ['T','necessary']:
                        df=b0[['pid','i','src','block','m','n','member','regret']].copy();df['pred']=ps[:len(b0)]
                        if not change:df['predB']=ps[len(b0):]
                        df['target']=nm;df['site']=site;df['change']=change;score.append(df)
    table(R/tag/f'probe/scores_{name}_{k}.parquet',pd.concat(score,ignore_index=True))
    return result
def main(tag):
    capture_all(tag)
    if tag=='dev':return
    rows=[]
    for k in 'LP':
        with threadpool_limits(limits=1):
            for sample in ('pairs','all'):rows+=readout(tag,k,sample)
    table(R/tag/'probe.parquet',rows)
if __name__=='__main__':main(sys.argv[1])
