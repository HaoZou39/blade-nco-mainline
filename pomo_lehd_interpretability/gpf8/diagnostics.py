"""Exploratory, fixed cross-fitting and non-target checks. Training controls use development only."""
from .paired import *
from .bank import configuration,geom
from .bounds import public
from .anchors import full
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score,r2_score,brier_score_loss,average_precision_score
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
def mirror(z,v):
    x=d4(np.array(z['x'],'d'),v);p=z['pair'][1]['p'];c=z['c'];n=z['n'];j=z['j'];h=p[-2];s=p[0]
    locals=x[[n,j,s,h]]-x[c];angle=np.arctan2(locals[:,1],locals[:,0]);r=np.linalg.norm(locals,axis=1)
    mean=x.mean(0);q=x[p]-mean
    sweep=(q[:-1,0]*q[1:,1]-q[:-1,1]*q[1:,0])
    go=x[c]-x[h];dot=locals[:3]@go;cross=locals[:3,0]*go[1]-locals[:3,1]*go[0]
    return np.r_[r,np.sin(angle-angle[3])[:3],np.cos(angle-angle[3])[:3],dot,cross,np.sign(sweep).mean(),sweep.sum(),np.sin(angle),np.cos(angle),x[c],x[n],x[j],x[s],x[h]]
def prepare(tag):
    dst=R/tag;rows=[]
    for z in allrec(tag):
        if not z['primary']:continue
        for v in range(8):
            row=dict(pid=z['pid'],view=str(v),src=z['src'],m=z['m']);row.update({f'x{i}':y for i,y in enumerate(mirror(z,v))});rows.append(row)
    table(dst/'angles.parquet',rows)
def direction(tag):
    def frame(root):
        x=tab(root/'angles.parquet');y=tab(root/'behavior.parquet')
        return y[y.view.isin(list('01234567'))&y.primary].merge(x,on=['pid','view','src','m'],validate='many_to_one')
    train=frame(R/('dev' if tag!='pilot' else 'pilot'));test=frame(R/tag);out=[]
    for k in 'LP':
        for typ in ['E1','S1','M1']:
            tr=train[(train.k==k)&(train.kind==typ)&train.view.isin(list('0123'))];te=test[(test.k==k)&(test.kind==typ)&test.view.isin(list('4567'))]
            if not len(te) or len(tr)<20:continue
            for name,cols in [('geometry',['m','dn','dnj','a','density','home','nhome','jhome']),('invariant',['m','dn','dnj','a','density','home','nhome','jhome',*[f'x{i}' for i in range(10)]]),('sweep',['m','dn','dnj','a','density','home','nhome','jhome',*[u for u in tr if u.startswith('x')]])]:
                for target in ['br','rB','g','b']:
                    y=te[target].values.astype(float);Y=tr[target].values.astype(float)
                    if target=='br':
                        if len(np.unique(Y))<2 or len(np.unique(y))<2:continue
                        prob=make_pipeline(StandardScaler(),LogisticRegression(max_iter=500,C=.5)).fit(tr[cols],Y).predict_proba(te[cols])[:,1]
                    else:prob=make_pipeline(StandardScaler(),Ridge(20)).fit(tr[cols],Y).predict(te[cols])
                    out.append(dict(k=k,kind=typ,x=name,y=target,n=len(y),r2=r2_score(y,prob),auc=roc_auc_score(y,prob) if target=='br' else np.nan))
    table(R/tag/'angle_prediction.csv',out)
def material(tag):
    root=R/tag;g=tab(root/'group_sets.parquet');fg=tab(root/'fade.parquet')
    if len(fg):
        data=[]
        for key,h in fg.groupby(['i','src','m','dictionary','mask']):
            first=h.step.min();counts=np.stack(h.counts)
            a=dict(zip(['i','k','m','set','mask'],key))
            d0=h.price.diff().dropna()
            a.update(up=(d0>0).sum(),down=(d0<0).sum(),peak=h.price.max(),last=h.step.max(),n=len(h))
            for b in range(4):
                sel=counts[:,b]<=1
                a['loss'+str(b)]=int(h.step.values[sel][0]-first) if sel.any() else None
                a['start'+str(b)]=counts[0,b]
            data.append(a)
        table(root/'depletion.parquet',data)
    if g.empty:return
    # Distinct neutral candidate matched only on geometry within same panel.
    a=g[g.k.isin([2,3])].copy();rows=[]
    for key,h in a.groupby(['src','m','k','dictionary','shared','exit','home','mixed','remote']):
        t=h[h.alt];z=h[~h.alt]
        if t.empty or z.empty:continue
        z=z.sort_values('avg');v=z.avg.values
        ids=np.searchsorted(v,t.avg).clip(0,len(z)-1);p=np.maximum(0,ids-1)
        idx=np.where(abs(v[ids]-t.avg.values)<abs(v[p]-t.avg.values),ids,p)
        match=z.iloc[idx]
        rows.append(dict(zip(['src','m','k','dictionary','shared','exit','home','mixed','remote'],key),n=len(t),ordinary=len(z),strict=t.exact.mean(),alternative_mean=t.price.mean(),ordinary_mean=match.price.mean(),distance=abs(t.avg.values-match.avg.values).mean()))
    table(root/'resource_match.csv',rows)
def alternatives(tag):
    root=R/tag;info=tab(root/'recipients.parquet');q=tab(root/'behavior.parquet')
    stats=[];out=[]
    for k in 'LP':
        f=q[(q.k==k)&(q.view=='0')&(q.src==k)&q.kind.isin(['E1','S1'])&q.comp&(q.tier=='C1')]
        for key,g in f.groupby(['i','step','role']):
            h=g.sort_values(['donor','pid']);r=h.iloc[0];rr=h.iloc[rng(tag,k,*key).integers(len(g))]
            stats.append(dict(k=k,role=r.role,i=r.i,step=r.step,n=len(g),anchor=r.cls,cost=r.rB,random=rr.cls,consistent=g.cls.nunique()==1,
                rate=g.cls.eq('A2n').mean(),lowest=g.UM.min(),maximum=g.UM.max()))
        y=tab(root/f'support_{k}.parquet');meta0=info[info.k==k]
        a=tab(root/f'edit_{k}.parquet');v=tab(root/'quotes.parquet').drop(columns='w');a=a.merge(v,on=['pid','side','action'],validate='many_to_one')
        for quantile in ['q95','q99','q995']:
            for g1,g2,arm1,arm2 in [('amplify','ordinary','amplify','ordinary'),('flat','flat_ctrl','e0_l0','m1_e0_l0')]:
                ids=set(meta0[meta0.eligible].pid)
                for m in [g1,g2,'original']:ids&=set(y[(y.arm==m)&y[quantile]].pid)
                for s in [0,1]:
                    env=a[(a.side==s)&a.pid.isin(ids)];ta=env[env.arm==arm1];tb=env[env.arm==arm2]
                    r=ta[['pid','reg']].merge(tb[['pid','reg']],on='pid').merge(meta0[['pid','opt','rB','rA']],on='pid')
                    out.append(dict(k=k,q=quantile,side=s,arm=arm1,n=len(r),eligible=meta0.eligible.sum(),effect=(100*(r.reg_y-r.reg_x)/r.opt).mean(),vs0=(r['rB' if s else 'rA']-100*r.reg_x/r.opt).mean()))
    table(root/'sensitivity_donor.csv',stats);table(root/'sensitivity_support.csv',out)
def precision(tag):
    dst=R/tag;q=tab(dst/'behavior.parquet');d=tab(dst/'drift.parquet');a=tab(dst/'pairs.parquet')
    drift=d.groupby('pid').changed.max()
    v=q[q.view.isin(list('01234567'))&q.primary].merge(d,on=['pid','view'])
    exact=q[q.view.str.startswith('dbl')].copy();exact['view']=exact.view.str[3:]
    u=v.merge(exact[['pid','k','view','actionB','MB','cls']],on=['pid','view','k'],suffixes=('','64'))
    u['same64']=u.actionB==u.actionB64;u['delta64']=abs(u.MB-u.MB64);u['exact_grid']=u.pid.map(drift)==0
    out=[]
    for key,g in u.groupby(['k','src','kind','tier','exact_grid']):
        a=g[g.view=='0'].set_index('pid')
        out.append(dict(zip(['k','src','kind','tier','grid'],key),n=len(g),roots=g.i.nunique(),mat_changed=(g.changed>0).mean(),cut=g.cut.mean(),physical=g.physical_cut.mean(),changed64=1-g.same64.mean(),error=g.delta64.mean(),
          stable=(g.groupby('pid').actionB.nunique()==1).mean(),stable64=(g.groupby('pid').actionB64.nunique()==1).mean()))
    table(dst/'d4precision.csv',out)
def branches(tag):
    dst=R/tag;ix=meta(tag);data=[];cases=defaultdict(list);xx=inputs(tag)['x']
    for i in ix.index[ix.rank_draw<(2 if tag in ['pilot','dev','cal','novel'] else 5)]:
        h=read(output(tag,'prior',i))
        for r in h['branch']:
            for j,b in r['pairs']:
                a=next((alt for alt in b['out'] if alt['kind']=='E1' and alt['tier']=='C1' and alt['main'] and alt['comp']),None)
                if not a:continue
                q=b['trials'][a['index']];p=b['p'].copy();p[q['slot']]=q['v']
                cases[b['m']].append(dict(i=i,k=r['k'],step=j,source=r['step'],kind=r['kind'],p=[p,b['p']],n=b['n'],j=b['j']))
    init();eps=read('design_lock.json')['epsilon'] if (Z/'design_lock.json').exists() else {'L':1.e-6,'P':1.e-6}
    with torch.inference_mode():
        for m,items in cases.items():
            for k in 'LP':
                for off in range(0,len(items),64):
                    g=items[off:off+64];rows=[(ix,t,b) for b in [0,1] for ix,t in enumerate(g)];lookup={(i,h):j for j,(i,t,h) in enumerate(rows)}
                    sel=padded(len(rows));ps=np.array([t['p'][b] for i,t,b in rows])[sel];x=xx[[t['i'] for i,t,b in rows]][sel]
                    u,raw,a,ties=public(k,x,ps)
                    for row,t in enumerate(g):
                        n,j=t['n'],t['j'];v=[lookup[row,h] for h in [0,1]]
                        M=[raw[h,list(u[h]).index(n)]-raw[h,list(u[h]).index(j)] for h in v];aa,bb=a[v]
                        cat=label(aa,bb,n,j,float(M[0]),float(M[1]),ties[v].any(),eps[k])
                        data.append(dict(i=t['i'],src=t['k'],k=k,kind=t['kind'],step=t['step'],distance=t['step']-t['source'],cls=cat))
    table(dst/'branch_actions.parquet',data)
if __name__=='__main__':
    tag=sys.argv[1];check(tag)
    with threadpool_limits(limits=1):
        if tag in ('pilot','dev'):prepare(tag)
        if tag!='dev':
            if tag!='pilot':prepare(tag)
            direction(tag);material(tag);alternatives(tag);precision(tag);branches(tag)
