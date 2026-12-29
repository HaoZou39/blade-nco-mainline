"""Block and family isolated readout. No tuning on held-out labels."""
from .base import *
from sklearn.metrics import roc_auc_score,average_precision_score,balanced_accuracy_score,r2_score
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPRegressor
from scipy.linalg import solve
from scipy.special import expit
from scipy.stats import rankdata
import warnings
warnings.filterwarnings('ignore',category=RuntimeWarning)
binary=['endpoint','edge','nnopt','jopt']
labels=['GP','h','f53','f55','f77','mst','local','future','T','T0','gamma','price','short','wait','regret','margin',*binary]
def data(tag,k):
    root=R/tag
    a=tab(root/'truth.parquet');t=tab(root/f'edits_{k}.parquet')
    assert np.array_equal(a[['i','kind','side']],t[['i','kind','side']]) and np.array_equal(a.side.to_numpy().reshape(-1,2),np.tile([0,1],(len(a)//2,1)))
    a['regret']=t.native_reg/1e6;a['margin']=t.native_M
    g=load(root/'geo_features.npz');x=load(root/f'features_{k}.npz')
    sig=['P'+str(i) for i in range(1,7)]+['heads','glimpse','product','remote'] if k=='P' else ['D'+str(i) for i in range(7)]+['E']
    z=x['product' if k=='P' else 'D5']
    score=x['raw' if k=='P' else 'score']
    var=rng('project',k).normal(size=(z.shape[1],128))
    y=z@var
    x.update(random_project=y,scoreplus=np.c_[z,score])
    for site in sig:x['geo_'+site]=np.c_[g['strong'],x[site]]
    if k=='P':
        # Pooling on available nodes adds dynamic information.
        x['masked']=np.c_[x['static'],x['att'],g['remaining']]
    else:
        for i in range(1,7):
            v=x['D'+str(i)]
            x['bilin'+str(i)]=(v[:,:128]@var[:128,:32])*(v[:,128:256]@var[128:256,:32])
    return a,{**g,**x}
def reg(x,y,u):
    f=np.zeros((len(u),y.shape[1]))
    masks={}
    for j,col in enumerate(y.T):masks.setdefault(np.isfinite(col).tobytes(),[]).append(j)
    for cols in masks.values():
        ok=np.isfinite(y[:,cols[0]])
        z=y[ok][:,cols]
        if not len(z):f[:,cols]=np.nan;continue
        mu=z.mean(0);v=x[ok];xm=v.mean(0);v=v-xm
        A=v.T@v
        A.flat[::len(A)+1]+=max(1,.025*len(v))
        beta=solve(A,v.T@(z-mu),assume_a='pos')
        f[:,cols]=mu+(u-xm)@beta
    return f
def metrics(y,t,idx,binflag):
    keep=idx&np.isfinite(y)&np.isfinite(t)
    if keep.sum()<8:return {}
    a=y[keep];b=t[keep];z=dict(n=len(a),mean=a.mean(),mae=np.mean(abs(a-b)),R2=r2_score(a,b) if np.std(a)>1e-11 else np.nan)
    if binflag:
        pred=b>=.5;tp=(a*pred).sum();p=np.clip(b,0,1);m=np.minimum((10*p).astype(int),9)
        z.update(recall=tp/max(1,a.sum()),precision=tp/max(1,pred.sum()),ece=sum(abs((p-a)[m==j].sum()) for j in range(10))/len(a))
        if a.min()!=a.max():
            ranks=rankdata(b);A=a.sum()
            z.update(auc=((ranks*a).sum()-A*(A+1)/2)/(A*(len(a)-A)),auprc=average_precision_score(a,b),balanced=(tp/A+((a==0)&~pred).sum()/(len(a)-A))/2)
    pair=keep[::2]&keep[1::2]
    p=y[1::2]-y[::2];q=t[1::2]-t[::2]
    if pair.any():
        z['pair_mae']=np.mean(abs(p[pair]-q[pair]))
        z['pair_R2']=r2_score(p[pair],q[pair]) if np.std(p[pair])>1.e-11 else np.nan
        active=pair&(abs(p)>1.e-10)
        z['changed']=active.sum()
        if active.any():
            z['direction']=np.mean((p*q)[active]>0)
            z['constant']=np.mean(abs(q[active])<1e-8)
            if binflag:
                hit=y==(t>=.5)
                z['paired_correct']=np.mean((hit[::2]&hit[1::2])[active])
    return z
def fit(tag,k,train='dev'):
    a,x=data(train,k);b,u=data(tag,k)
    if train!=tag:
        assert not set(tab(R/train/'swap_index.csv').canonical)&set(tab(R/tag/'swap_index.csv').canonical)
    y=a[labels].to_numpy('d');t=b[labels].to_numpy('d')
    out=[];allpred={};ix=b.kind.to_numpy()
    sets={'all':np.ones(len(b),bool),'E1':ix=='E1','S1':ix=='S1','M1':ix=='M1','M3':ix=='M3'}
    def add(site,method,v,cols=labels):
        allpred[site+'__'+method]=v.astype('f')
        for j,name in enumerate(cols):
            target=t[:,labels.index(name)]
            for mask,idx in sets.items():
                if mask!='all' and name not in ('T','endpoint','edge','nnopt','price','future','regret','wait','gamma'):continue
                rec=metrics(target,v[:,j],idx,name in binary)
                if rec:out.append(dict(k=k,site=site,method=method,group=mask,target=name,**rec))
    for site,arr in x.items():
        v=arr.astype('d');z=u[site].astype('d');mu=v.mean(0);sd=v.std(0).clip(1.e-6)
        v=(v-mu)/sd;z=(z-mu)/sd
        assert np.isfinite(v).all() and np.isfinite(z).all(),site
        add(site,'ridge',reg(v,y,z))
        if site in ['strong','glimpse','product','heads','D2','D4','D5','D6','geo_D5','geo_product','rand_D5','rand_product']:
            result=[]
            for col in binary:
                i=labels.index(col);ok=np.isfinite(y[:,i])
                pred=LogisticRegression(C=.02,max_iter=300).fit(v[ok],y[ok,i]).predict_proba(z)[:,1] if len(np.unique(y[ok,i]))>1 else np.zeros(len(z))
                result.append(pred)
            add(site,'logit',np.stack(result,1),binary)
            cols=['T','future','wait','regret','nnopt']
            ids=[labels.index(col) for col in cols]
            model=MLPRegressor(hidden_layer_sizes=(32,),alpha=2,random_state=177,max_iter=55,learning_rate_init=.003,batch_size=128)
            sy=y[:,ids];avg=sy.mean(0);scale=sy.std(0).clip(.0001)
            model.fit(v,(sy-avg)/scale)
            add(site,'mlp',model.predict(z)*scale+avg,cols)
    table(R/tag/f'probe_{k}.parquet',out);npz(R/tag/f'readouts_{k}.npz',**allpred)
    print(k,tag,len(out),len(x),flush=True)
def main(tag):
    check(tag)
    for k in 'PL':
        if not (R/tag/f'probe_{k}.parquet').exists():fit(tag,k,'pilot' if tag=='pilot' else 'dev')
if __name__=='__main__':main(sys.argv[1])
