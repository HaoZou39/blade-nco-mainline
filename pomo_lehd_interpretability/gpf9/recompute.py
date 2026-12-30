"""Independent CPU replay. Inputs: locks, identities, pre-solve rows and integer C.

No decoder imports, no fitted model calls and no stored decision or statistic as
input. Published outputs are opened only after the independent calculations.
"""
from .base import *
from itertools import combinations
from scipy.stats import spearmanr

def mean_min(x,t):
    # Sum lengths of order-statistic spacings times their survival probabilities.
    n=x.shape[-1]
    y=np.sort(x,axis=-1)
    survival=np.array([comb(n-j,t)/comb(n,t) for j in range(1,n)])
    return y[...,0]+np.einsum('...j,j->...',np.diff(y,axis=-1),survival)

def replay_costs(c,m,s):
    if m==1:
        return mean_min(c,s).mean(1)
    if m==8:
        return mean_min(c.min(1),s)
    return np.mean([mean_min(np.min(c[:,list(ix)],axis=1),s) for ix in combinations(range(8),m)],axis=0)

def rebuild(phase,k,design,fit,features):
    x=features[features.phase==phase].copy()
    count=design['phase_blocks_per_family'][phase]
    C=[]
    for (b,f),t in x.groupby(['b','family'],sort=False):
        p=OUT/f'costs/{phase}/{k}/{b:02d}_{f}.npz'
        with np.load(p,allow_pickle=False) as a:
            assert a['executed'].all() and np.array_equal(a['idx'],t.idx) and np.array_equal(a['coord'],t.coord)
            assert a['model']==design['hardware']['params'][k]
            assert a['protocol']==PROTOCOL and digest(p)==read(p.with_suffix('.json'))['sha256']
            C.extend(a['C'])
    C=np.stack(C)
    assert C.shape==(32*count,8,100)
    for m,config in design['fixed_configs'].items():
        x[m]=replay_costs(C,*config)
    x['D']=200*(x.B-x.A)/(x.A+x.B)
    x['S']=.5*(x.A+x.B)
    x['k']=k
    for m,a in fit['models'].items():
        v=np.full(len(x),a['raw_intercept'])
        for column,coefficient in zip(a['features'],a['raw_coef']):
            v+=coefficient*x[column].values
        x['pred_'+m]=v
        x['q_'+m]=((v>0)|((v==0)&(fit['global_fixed']=='A'))).astype(int)
        x['cost_'+m]=100*np.where(x['q_'+m],x.A,x.B)/x.S
    x['regret']=x.cost_GP-100*np.minimum(x.A,x.B)/x.S
    if phase=='dev9':
        assert fit['input_matrices']==[arrhash(v) for v in C]
        for a in fit['models'].values():
            assert set(a['requested']) in [set(cols) for cols in design['regressions'][k].values()]
            z=(x[a['features']].values-a['mu'])/a['sd']
            coef=np.asarray(a['coef'])
            residual=x.D.values-a['intercept']-z@coef
            np.testing.assert_allclose(residual.mean(),0,atol=1e-11)
            np.testing.assert_allclose(z.T@residual,coef,atol=1e-9)
    return x

def joint_replay(df,phase,design):
    b=design['phase_blocks_per_family'][phase]
    n=design['reps']
    gen=np.random.default_rng(design['seeds'][phase]['bootstrap'])
    ix=gen.integers(0,b,size=(4,n,b),dtype='i2')
    seed_shuffle=design['seeds'][phase]['shuffle']
    perm=np.random.default_rng(seed_shuffle).random((4,design['shuffles'],b,8)).argsort(-1)
    values={};shuffles={}
    for k in 'PL':
        ranks=[]
        for j,f in enumerate(FAMILIES):
            g=df[(df.k==k)&(df.phase==phase)&(df.family==f)].sort_values(['b','j'])
            d=g.D.to_numpy().reshape(b,8)
            q=g.q_GP.to_numpy().reshape(b,8)
            pred=g.pred_GP.to_numpy().reshape(b,8)
            rank=np.array([spearmanr(a,v).statistic if np.ptp(a) and np.ptp(v) else 0. for a,v in zip(d,pred)])
            ranks.append(np.r_[rank.mean(),rank[ix[j]].mean(1)])
            for name,y in [('P',np.clip(d,0,None)),('N',np.clip(-d,0,None)),
                           ('gain_A',np.where(q,0.,-d)),('gain_B',np.where(q,d,0.))]:
                values[k,f,name]=np.r_[y.mean(),y.mean(1)[ix[j]].mean(1)]
            perm_q=q[np.arange(b)[None,:,None],perm[j]]
            shuffles[k+'_'+f]=((q-perm_q)*d).mean((1,2))
        values[k,'equal','R']=np.mean(ranks,0)
    assert len(values)==34
    z=np.stack(list(values.values()))
    se=z[:,1:].std(1,ddof=1)
    ok=np.ptp(z[:,1:],axis=1)>1e-14
    crit=np.quantile(np.max(np.abs((z[ok,1:]-z[ok,:1])/se[ok,None]),axis=0),.95)
    ranges={}
    for i,(key,x) in enumerate(values.items()):
        if ok[i] or (key[-1] in ['gain_A','gain_B'] and x[0]==0):
            ranges[key]=x[0]+np.array([0,-1,1])*crit*se[i]
        else:
            ranges[key]=np.array([x[0],np.nan,np.nan])
    rows=[]
    for k in 'PL':
        row=dict(k=k,phase=phase,critical=crit)
        for name,m in [('W',['P','N']),('U',['gain_A','gain_B']),('R',None)]:
            a=ranges[k,'equal','R'] if m is None else np.mean([
                np.minimum(ranges[k,f,m[0]],ranges[k,f,m[1]]) for f in FAMILIES],axis=0)
            row[name],row[name+'_sim_lo'],row[name+'_sim_hi']=a
        rows.append(row)
    return rows,shuffles,z

def main():
    import sys
    assert 'torch' not in sys.modules
    for name in ['design_lock.json','fit_lock.json']:
        assert digest(OUT/name)==(OUT/(name+'.sha256')).read_text().split()[0]
    design=read('design_lock.json')
    fit=read('fit_lock.json')
    assert design['protocol']==PROTOCOL==digest(OUT/'PROTOCOL.md')
    assert fit['design']==digest(OUT/'design_lock.json') and fit['training']=='dev9'
    assert digest(OUT/'panels/roots.csv')==design['generator']['manifest']
    assert digest(OUT/'panels/presolve.csv')==design['features']['presolve']
    roots=tab('panels/roots.csv')
    features=roots.merge(tab('panels/presolve.csv'),on=['idx','root','block','phase','family'],validate='1:1')
    assert len(features)==1440 and features.coord.is_unique and features.canonical.is_unique
    phases=['dev9',*TEST]
    q=pd.concat([rebuild(p,k,design,fit['fit'][k],features) for p in phases for k in 'PL'])
    replay={p:joint_replay(q,p,design) for p in phases}
    # Only compare against released tables after reconstructing all quantities.
    rows=[];errors={}
    for phase,(r,shuff,z) in replay.items():
        rows.extend(r)
        u=tab(f'tables/permutation_{phase}.csv.gz')
        for name,v in shuff.items():
            np.testing.assert_allclose(v,u[name],rtol=0,atol=1e-10)
        b=load(f'tables/bootstrap_{phase}.npz')
        np.testing.assert_allclose(z[:,1:].T,b['draws'],atol=1e-10,rtol=0)
    s=pd.DataFrame(rows)
    keys=['phase','k']
    a=s.set_index(keys).sort_index()
    b=tab('tables/overall.csv').set_index(keys).sort_index()
    for m in a.columns.drop('critical'):
        np.testing.assert_allclose(a[m],b[m],atol=1e-10,rtol=0,equal_nan=True)
    csv('audit/recomputed.csv',s)
    cols=['k','root']
    qr=q.set_index(cols).sort_index()
    observed=tab('paired.csv.gz').set_index(cols).sort_index()
    assert qr.index.equals(observed.index)
    for name in [*design['fixed_configs'],'D','S','regret',*[a for a in qr if a.startswith(('cost_','q_','pred_'))]]:
        if name.startswith('cost_') and name[5:] in design['fixed_configs']:
            continue
        err=(qr[name]-observed[name]).abs().max()
        assert err<(1e-6 if name in design['fixed_configs'] or name=='S' else 1e-10),(name,err)
        errors[name]=err
    save('audit/recompute.json',dict(protocol=PROTOCOL,code=digest(__file__),n=len(q),errors=errors,
         paired_matrices=len(q),joint_draws=design['reps'],permutations=design['shuffles'],
         model_loaded='torch' in sys.modules,verified=True))
    print(s.to_string(index=False))
if __name__=='__main__':
    main()
