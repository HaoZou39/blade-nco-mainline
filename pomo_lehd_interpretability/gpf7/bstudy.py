"""Nearest-neighbour discrimination, shared-support diagnostics and prospective comparisons."""
from .statistics import *
from sklearn.ensemble import HistGradientBoostingClassifier
from scipy.special import ndtri
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
def discriminate(s):
    q=s[s.nn_same&s.unique&(s.m>1)]
    out=[]
    for (k,H),f in q.groupby(['k','H']):
        a=f[f.B1];b=f[f.B4]
        if a.empty or b.empty:continue
        t=a.taken.mean();v=b.taken.mean()
        dp=ndtri((a.taken.sum()+.5)/(len(a)+1))-ndtri((b.taken.sum()+.5)/(len(b)+1))
        out.append(dict(k=k,H=H,now=t,wait=v,role=t-v,preference=(t+v)/2,sensitivity=t,specificity=1-v,balanced=(t+1-v)/2,dprime=dp,real_success=(b.r==0).mean(),alternative_failure=((b.r>0)&~b.taken).mean()))
    return out
def support(s):
    out=[];preds=[]
    for k,rows in s.groupby('k'):
        a=bsample(rows).reset_index(drop=True)
        if a.H.nunique()<2:continue
        a['stage10']=a.m//10
        a['density_bin']=pd.qcut(a.density,4,labels=False,duplicates='drop')
        a['attraction']=pd.qcut(a.nnlen/(a.d2+1.e-7),4,labels=False,duplicates='drop')
        for key,cols in [('stage',['family','stage10']),('geometry',['family','stage10','density_bin','attraction'])]:
            p=a.groupby(cols+['H','now']).taken.agg(['mean','count']).reset_index()
            counts=p.pivot(index=cols,columns=['H','now'],values='count').dropna()
            z=p.pivot(index=cols,columns=['H','now'],values='mean').loc[counts.index]
            if len(z)==0:continue
            w=counts.min(1);w=w/w.sum()
            for H in (0,1):
                v=(w*z[H,1]).sum();q=(w*z[H,0]).sum()
                out.append(dict(k=k,H=H,kind=key,rows=len(a),support=counts.sum().sum()/len(a),cells=len(counts),now=v,wait=q,role=v-q,preference=.5*(v+q)))
        # Block-cross-fitted prediction. H overlap is conditional on observational covariates.
        a['adv']=a.rnn*100/a.opt
        a['F']=a.family.astype('category').cat.codes
        a['pricepp']=a.price*100/a.opt
        a.loc[a.B1,['adv','pricepp']]=0
        cols=['F','m','nnlen','rel','d2','density','start','home','radius','x','y','sx','sy','angle']
        hold=[]
        for stage,ext in enumerate([[],['nopt','adv'],['wait','wf','pricepp'],['prev','newcum','fresh'],['confidence','margin','pnn']]):
            cols=cols+ext
            for what in ['B1','B4']:
                v=a[a[what]].copy().reset_index(drop=True);X=v[cols].astype('d').to_numpy()
                if len(v)<80 or v.H.nunique()<2:continue
                y=v.taken.to_numpy(int);h=v.H.to_numpy(int);hat=np.zeros(len(v));props=hat.copy();risk0=hat.copy();risk1=hat.copy()
                for tr,te in GroupKFold(n_splits=4).split(X,y,groups=v.block):
                    def fit(x,z):
                        return HistGradientBoostingClassifier(max_iter=38,max_leaf_nodes=8,min_samples_leaf=25,l2_regularization=2.,early_stopping=False,random_state=546).fit(x,z)
                    prop=fit(X[tr],h[tr])
                    props[te]=prop.predict_proba(X[te])[:,1]
                    model=fit(np.c_[X[tr],h[tr]],y[tr])
                    risk0[te]=model.predict_proba(np.c_[X[te],np.zeros(len(te))])[:,1]
                    risk1[te]=model.predict_proba(np.c_[X[te],np.ones(len(te))])[:,1]
                keep=(props>=.05)&(props<=.95)
                for H in [0,1]:
                    mask=keep&(h==H)
                    w=1-props[mask] if H else props[mask];q=(risk1 if H else risk0)[keep]
                    if not len(w):continue
                    out.append(dict(k=k,H=H,kind=what+'_M'+str(2+stage),rows=len(v),support=keep.mean(),n=mask.sum(),ess=w.sum()**2/(w@w),standardized=q.mean(),overlap=np.average(y[mask],weights=w),risk=y[h==H].mean()))
                if stage==0:
                    hold.append(pd.DataFrame(dict(k=k,i=v.i,j=v.j,b4=what=='B4',block=v.block,prop=props,ok=keep,H=h,y=y,q0=risk0,q1=risk1)))
        preds+=hold
    return out,pd.concat(preds)
def compare(tag):
    a=groups(tag)
    z=discriminate(a);table(R/tag/'discrimination.csv',z)
    controls,preds=support(a);table(R/tag/'support.csv',controls);table(R/tag/'crossfit.parquet',preds)
    b=Boot(tag,'secondary',int(a.block.max()+1))
    common=tab(R/tag/'common.parquet')
    m=meta(tag)[['i','H','blockno','family','ratio']].rename(columns={'blockno':'block'})
    common=common.merge(m,on='i')
    table(R/tag/'common_rates.csv',common.groupby(['src','k','m']).agg(n=('i','size'),mean=('rpp','mean'),accuracy=('hit','mean'),B4=('b4','mean'),future=('tail','mean'),gap=('gap','mean')).reset_index())
    f=common[common.k.isin(['P','L'])&common.src.isin(['P','L'])]
    p=f.pivot(index=['i','m','block'],columns=['src','k'],values='rpp')
    modelP=p['P','L']-p['P','P'];modelL=p['L','L']-p['L','P']
    sourceP=p['L','P']-p['P','P'];sourceL=p['L','L']-p['P','L']
    z=pd.concat([modelP,modelL,sourceP,sourceL,(modelP+modelL)/2,(sourceP+sourceL)/2,modelL-modelP,p['L','L']-p['P','P']],axis=1)
    z.columns=['modelP','modelL','sourceP','sourceL','ability','exposure','interaction','total']
    assert abs(z.ability+z.exposure-z.total).max()<1.e-8
    z=z.reset_index().groupby(['i','block'],as_index=False).mean()
    for name in z.columns[3:]:b.mean('D_'+name,z,name)
    summary=[]
    for k,u in a.groupby('k'):
        for nm,q in [('B4',u[u.B4]),('B6',u[u.B6]),('B1',u[u.B1])]:
            q=q.copy();q['quartile']=q.m//25;q['waiting']=pd.cut(q.wait,[-1,0,1,3,8,20,100],labels=False)
            z=q.groupby(['H','waiting','quartile','fresh_origin']).agg(n=('i','size'),roots=('i','nunique'),rate=('taken','mean'),loss=('rpp','mean'),wait=('wait','mean')).reset_index()
            z['k']=k;z['group']=nm;summary.append(z)
            if nm!='B4':continue
            q['log_wait']=np.log1p(q.wait);q['pricepp']=q.price*100/q.opt;q['rnnpp']=q.rnn*100/q.opt
            # Partial association by residualising on a prespecified linear basis within block.
            unit=q.dropna(subset=['pricepp','rnnpp']).copy()
            for target in ['log_wait','fresh_origin','fresh']:
                v=unit[['m','rnnpp','rel','nnlen','d2','density','home','start','H','prev',target,'taken']].astype(float)
                v-=v.groupby(unit.block).transform('mean')
                X=v.iloc[:,:-2].to_numpy();Y=v.iloc[:,-2:].to_numpy()
                r=Y-X@np.linalg.lstsq(X,Y,rcond=1.e-9)[0]
                w=unit[['i','block']].copy();w['res_x']=r[:,0];w['res_y']=r[:,1]
                b.slope(k+'_'+target,w,'res_x',['res_y'],unit='risk',scale=1.)
    table(R/tag/'stage_wait.csv',pd.concat(summary))
    b.save()
    # D4 and permutation. Calculate directions on the same paired unit.
    f=tab(R/tag/'pairs.parquet');g=f[(f.variant=='original')&f.view.isin(list('01234567'))].copy()
    group=['i','kind','tier','k']
    a0=g[g.view=='0'][group+['aA','aB']].rename(columns={'aA':'baseA','aB':'baseB'})
    v=g.merge(a0,on=group);v['wrong_shift']=(v.aA!=v.baseA)|(v.aB!=v.baseB)
    zz=v.groupby(group).agg(stable=('wrong_shift','max'),shift=('wrong_shift','mean'),average=('both','mean'),low=('loss','min'),high=('loss','max'),mean=('loss','mean'),dmin=('delta','min'),dmax=('delta','max'),direction=('correct','mean')).reset_index()
    zz['stable']=~zz.stable
    table(R/tag/'d4.parquet',zz)
def control_summary(tag):
    edit=tab(R/tag/'edit_effects.parquet');controls=[]
    for (k,kind,tier),q in edit.groupby(['k','kind','tier']):
        for chosen,sub in [('all',q),('both',q[q.both])]:
            for col in q:
                if not col.endswith('_transfer'):continue
                name=col[:-9]
                controls.append(dict(k=k,kind=kind,tier=tier,subset=chosen,op=name,n=len(sub),migration=sub[col].mean(),
                   action=sub[name+'_change'].mean(),loss=sub[name+'_loss'].mean(),accuracy=sub[name+'_both'].mean()))
    table(R/tag/'control_effects.csv',controls)
if __name__=='__main__':compare(sys.argv[1])
