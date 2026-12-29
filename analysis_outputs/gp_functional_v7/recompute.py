"""Portable recalculation of the eight estimands from primary rows. No GPU or training dependency.
Requires NumPy and pandas for the GitHub CSV subset. Parquet input also needs pyarrow.
"""
from pathlib import Path
import os,sys,json,hashlib
for v in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:os.environ[v]='1'
import numpy as np
import pandas as pd
def design(tag,panel,n):
    message='/'.join(['GPF7-20261229-roles-r1','block10000',tag,panel])
    seed=int(hashlib.sha256(message.encode()).hexdigest()[:15],16)
    return np.vstack([np.ones(n),np.random.default_rng(seed).multinomial(n,[1/n]*n,size=10000)])
def stats(tag,root):
    folder=root/'run'/tag
    def table(name):
        public = folder / (name + '.csv.gz')
        if public.exists():
            return pd.read_csv(public, dtype={'view': str}, float_precision='round_trip')
        return pd.read_parquet(folder / (name + '.parquet'))
    prior=pd.read_csv(folder/'primary.csv').set_index('key')
    meta=table('meta');r=table('roots').merge(meta[['i','G','GP_P','blockno']],on='i')
    np.testing.assert_allclose(r.gap,r['count']+r.zu+r.extraU+r.pair+r.zb+r.extraB,atol=1.e-9)
    np.testing.assert_allclose(r.gap,r.stepU+r.stepB+r.residual,atol=1.e-9)
    np.testing.assert_allclose(r.internal,r.connection+r.allocation+r.order,atol=1.e-9)
    blocks=int(meta.blockno.max()+1);w=design(tag,'natural',blocks)
    ans={}
    def coeff(X,t):
        return np.linalg.solve(X[:,:-1,:-1]+np.eye(X.shape[1]-1)*1e-8,X[:,:-1,-1:])[:,t,0]
    for key,k,g,y,c in [('H1','L','G','zu','nullu'),('H2','P','GP_P','zb','nullb')]:
        h=r[r.k==k].dropna(subset=[g,y,c]);x=(h[g]-h.groupby('blockno')[g].transform('mean'))/h[g].std(ddof=0)
        ans[key]=(w@np.bincount(h.blockno,x*(h[y]-h[c]),minlength=blocks))/(w@np.bincount(h.blockno,x*x,minlength=blocks))
    a=table('steps');s=a[(a.k=='L')&(a.B1|a.B4)&a.unique&a.nn_same&(a.m>=2)].merge(meta[['i','H','blockno']],on='i')
    g=s[['H','m','nnlen','d2','rel','density','start','home','x','y','sx','sy','radius']].astype(float)
    g=pd.concat([g,pd.get_dummies(s.m//10,dtype=float,drop_first=True)],axis=1)
    g['visit']=s.B1.astype(float);g['effect']=s.H*g.visit;g['outcome']=s.taken.astype(float)
    scale=g.std().clip(lower=1e-7);scale[['visit','effect','H','outcome']]=1.
    v=((g-g.groupby(s.blockno).transform('mean'))/scale).to_numpy()
    gram=np.stack([v[s.blockno==b].T@v[s.blockno==b] for b in range(blocks)])
    ans['H3']=-100*coeff((w@gram.reshape(blocks,-1)).reshape(-1,v.shape[1],v.shape[1]),-1)
    cfg=json.loads((root/'run/dev/localize.json').read_text())
    b=table('behavior');b=b[(b.view=='0')&(b.tier=='C1')].copy();b['sd']=b.k.map({h:cfg[h+'_scale'] for h in 'LP'})
    b['earn']=(1-2*b.side)*b.M/b.sd;b['cost']=50*b.reg/b.opt
    z=b.groupby(['block','i','k','variant','kind'],as_index=False).agg(delta=('earn','sum'),loss=('cost','sum'),H=('H','first'))
    m=pd.read_csv(folder/'swap_index.csv');n=int(m.block.max()+1)
    w=design(tag,'challenge',n)
    def avg(b,v):
        return (w@np.bincount(b,weights=v,minlength=n))/(w@np.bincount(b,minlength=n))
    f=z[z.variant=='original'];e=f[f.kind=='E1']
    matches=table('matches')
    for key,ref,y in [('H4','M3','delta'),('H5','M1','loss')]:
        merge=matches[(matches.control==ref)&~matches.same][['i','kind','ci']]
        q=e.merge(merge,on=['i','kind']).merge(f[f.kind==ref],left_on=['block','ci','k'],right_on=['block','i','k'],suffixes=('','_ref'))
        ans[key]=avg(q.block,q[y]-q[y+'_ref'])
    q=e.merge(z[z.variant=='treatment'],on=['block','i','k','kind'],suffixes=('','_t'))
    q=q[q.H!=q.H_t];ans['H6']=avg(q.block,(q.H_t-q.H)*(q.delta_t-q.delta))
    edits=pd.concat([table('edits_P'),table('edits_L')])
    e=edits[(edits.kind=='E1')&(edits.tier=='C1')]
    score=e[['random_M','same_projection_M','other_head_M','other_real_M']].astype(float).mean(axis=1)-e.swap_M
    ans['H7']=avg(e.block,score*(1-2*e.side)/e.k.map({h:cfg[h+'_scale'] for h in 'LP'}))
    ans['H8']=avg(e.block,100*(e.g_target_reg-e.g_equal_reg)/e.opt)
    out=[]
    for key,a in ans.items():
        t=a[0];v=a[1:];l,h=np.quantile(v,[.025,.975]);p=(1+sum(abs(v-t)>=abs(t)))/10001
        out.append(dict(phase=tag,key=key,estimate=t,low=l,high=h,p=p))
    q=pd.DataFrame(out).sort_values('p').reset_index(drop=True)
    q['holm']=np.minimum(1,np.maximum.accumulate(q.p.to_numpy()*np.arange(8,0,-1)))
    v=q.sort_values('key').set_index('key')
    for c in ['estimate','low','high','p','holm']:np.testing.assert_allclose(v[c],prior.loc[v.index,c],atol=1e-6)
    for line in v.to_string(float_format=lambda v:f'{v:.6f}').splitlines():
        print(line.rstrip())
if __name__=='__main__':
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent
    for tag in ['confirm','replica']:stats(tag,root)
    print('16 estimates, intervals and Holm adjustments verified')
