"""Offline evaluation and dev-only Ridge calibration. No neural library imports."""
from itertools import combinations
from .base import *

GRID={'A':(1,8),'B':(8,1),'mix24':(2,4),'mix42':(4,2),
      'v1s1':(1,1),'v1s4':(1,4),'v1s16':(1,16),'v1s32':(1,32),
      'v1s100':(1,100),'v8s4':(8,4),'v8s100':(8,100)}
FOUR=list(GRID)[:4]
GEO=['nn','nn_cv','mst_ratio','hull','eigen_ratio']
PRIMARY={'P':['GP_P','GP_P100'],'L':['GP_L']}
BATCHES=(1,8)
REPS=10
WARM=5
RESAMPLES=20000
SHUFFLES=2000

def expected(C,views,starts):
    """Vectorized over all leading axes. Share physical starts across views."""
    m,n=C.shape[-2:]
    assert 1<=views<=m and 1<=starts<=n
    w=weights(n,starts)
    def row(x):
        if starts==1:
            return x.mean(-1)
        if starts==n:
            return x.min(-1).astype('d')
        return np.sort(x,axis=-1)@w
    if views==1:
        return row(C).mean(-1)
    if views==m:
        return row(C.min(-2))
    return np.mean([row(C[...,v,:].min(-2)) for v in combinations(range(m),views)],axis=0)

def deployments(c,source,s):
    # 256 pairs, each member samples its own common anchor for A and B.
    g=np.random.default_rng(source)
    v=g.integers(0,8,(256,2))
    r=g.random((256,2,100))
    ix=np.argpartition(r,7,axis=2)[:,:,:8]
    start=r.argmin(2)
    a=c[v[...,None],ix].min(2)
    b=c.min(0)[start]
    d=100*(b-a)/s
    # Conditional repeat at the same anchor (only the other 7 starts change).
    other=g.random((256,100))
    other[np.arange(256),start[:,0]]=-1
    y=c[v[:,:1],np.argpartition(other,7,axis=1)[:,:8]].min(1)
    z=100*(b[:,0]-y)/s
    result=dict(draw_min=np.minimum(a,b).mean(),draw_A=a.mean(),draw_B=b.mean(),
                draw_win=(d>.05).mean(),draw_loss=(d<-.05).mean(),draw_tie=(abs(d)<=.05).mean())
    for t in [0,.05,.10]:
        sign=lambda x:np.where(x>t,1,np.where(x< -t,-1,0))
        u=sign(d)
        result['agreement_'+str(t)]=(u[:,0]==u[:,1]).mean()
        result['anchor_repeat_'+str(t)]=(u[:,0]==sign(z)).mean()
    return result

def measure(C,meta):
    res=pd.DataFrame({m:expected(C,*config) for m,config in GRID.items()})
    res['S']=(res.A+res.B)/2
    res['D']=contrast(res.A,res.B)
    res['a']=100*res.A/res.S
    res['b_cost']=100*res.B/res.S
    res['oracle']=np.minimum(res.a,res.b_cost)
    res['improve_A']=100*(res.v1s1-res.A)/res.S
    res['improve_B']=100*(res.v1s1-res.B)/res.S
    res['improve_100']=100*(res.v1s1-res.v1s100)/res.S
    res['fix_v0']=np.sort(C[:,0],axis=-1)@weights(100,8)
    res['fix_s0']=C[:,:,0].min(1)
    res['fix_A0']=fixed0(C[:,0])
    res['fix_A8']=[min(c[0,0],c[0,np.random.default_rng(s).choice(np.arange(1,100),7,replace=False)].min())
                  for c,s in zip(C,meta.history_seed)]
    res['D_hist']=contrast(res.fix_A8,res.fix_s0)
    res['D_hist_int']=contrast(res.fix_A0,res.fix_s0)
    draws=pd.DataFrame([deployments(c,sd,s) for c,sd,s in zip(C,meta.sample_seed,res.S)])
    res=pd.concat([res,draws],axis=1)
    res['draw_extra']=100*(np.minimum(res.A,res.B)-res.draw_min)/res.S
    return res

def inputs(phase):
    roots=tab('panels/roots.csv',dtype={'seed':str})
    presolve=tab('panels/presolve.csv')
    assert roots.root.equals(presolve.root)
    z=roots.merge(presolve,on=['idx','root','family','phase','block'],validate='1:1')
    return z[z.phase==phase].reset_index(drop=True)

def matrices(phase,k,roots,verify_tours=False):
    """Keep CPU-only replay possible, and fail closed on partial or corrupt blocks."""
    result=[]
    paths=[]
    if verify_tours:
        x=load('panels/inputs.npz')['x']
    env=read('environment.json')
    for (b,f),q in roots.groupby(['b','family'],sort=False):
        p=Path('costs')/phase/k/f'{b:02d}_{f}.npz'
        header=read(p.with_suffix('.json'))
        assert header['complete'] and header['coord']==q.coord.tolist() and header['k']==k
        assert header['sha256']==digest(OUT/p) and header['protocol']==PROTOCOL
        with np.load(OUT/p,allow_pickle=False) as z:
            assert z['protocol']==PROTOCOL and z['block']==q.block.iloc[0] and z['executed'].all()
            assert header['model']==env['params'][k]==z['model']
            assert np.array_equal(z['idx'],q.idx) and np.array_equal(z['coord'],q.coord)
            C=z['C']
            assert C.shape==(8,8,100) and C.dtype==np.int64 and (C>0).all()
            assert header['matrices']==[arrhash(c) for c in C]
            if verify_tours:
                for j,t in enumerate(z['t']):
                    c=prices(x[q.idx.iloc[j]],t,np.broadcast_to(np.arange(100),(8,100)))
                    assert np.array_equal(c,C[j])
            result.extend(C)
            paths.extend([str(p)]*len(q))
    return np.stack(result),paths

def raw(phase,k):
    q=inputs(phase)
    C,paths=matrices(phase,k,q)
    q['matrix']=paths
    q['matrix_sha256']=[arrhash(c) for c in C]
    q['k']=k
    return pd.concat([q,measure(C,q)],axis=1)

def specs(k):
    g=PRIMARY[k]
    a=['f'+str(j) for j in ACTIVE[k]]
    u=dict(GP=g,geometry=GEO,active=a,active_GP=a+g)
    if k=='P':
        u.update(P_only=g[:1],P100_only=g[1:])
    else:
        u.update(H=['H'],h=['h'],H_GP=['H']+g,h_GP=['h']+g)
    return u

def linear(q,k,cols):
    assert set(q.phase)=={'dev9'} and set(q.k)=={k}
    assert cols in specs(k).values()
    x=q[cols].to_numpy(float)
    assert np.isfinite(x).all()
    sd=x.std(0)
    mask=(np.ptp(x,axis=0)>0)&(sd>0)
    used=list(np.array(cols)[mask])
    m=x.mean(0)[mask]
    sd=sd[mask]
    z=(x[:,mask]-m)/sd
    # Center a second time for an exactly unpenalized intercept.
    u=z-z.mean(0)
    d=q.D.to_numpy()
    b=np.linalg.solve(u.T@u+np.eye(len(used)),u.T@(d-d.mean()))
    it=d.mean()-z.mean(0)@b
    weights=b/sd
    return dict(requested=cols,features=used,mu=m.tolist(),sd=sd.tolist(),alpha=1,
                intercept=float(it),coef=b.tolist(),raw_intercept=float(it-m@weights),
                raw_coef=weights.tolist(),equation=f'{it-m@weights:.17g}'+''.join(
                  f' {w:+.17g} × {c}' for w,c in zip(weights,used)))

def score_input(x,model):
    x=np.asarray(x,dtype=float)
    assert x.shape[-1]==len(model['features']) and np.isfinite(x).all()
    return model['intercept']+((x-model['mu'])/model['sd'])@np.array(model['coef'])
def predict(q,k,model):
    assert model['requested'] in specs(k).values()
    assert set(model['features']).issubset(model['requested'])
    return score_input(q[model['features']].to_numpy(),model)
def choose(p,fixed):
    return (p>0)|((p==0)&(fixed=='A'))
def best(q,options):
    return min(options,key=lambda m:float(np.mean(100*q[m]/q.S)))
def fit(q,k):
    assert len(q)==384 and q.root.is_unique and set(q.phase)=={'dev9'}
    assert set(q.k)=={k} and q.block.nunique()==48 and (q.groupby('family').size()==96).all()
    models={method:linear(q,k,cols) for method,cols in specs(k).items()}
    fields={}
    for f,g in q.groupby('family'):
        fields[f]=dict(fixed=best(g,['A','B']),mean=g.D.mean(),
           quartiles=np.unique(np.quantile(g['GP_'+k],[.25,.5,.75])).tolist())
    return dict(models=models,global_fixed=best(q,['A','B']),static=best(q,FOUR),families=fields,n=len(q),
        roots=arrhash(q.idx.to_numpy()),blocks=q.block.unique().tolist(),input_matrices=q.matrix_sha256.tolist(),
        quality={m:float((100*q[m]/q.S).mean()) for m in GRID})

def apply(q,k,fit):
    out=q.copy()
    methods={}
    for method,model in fit['models'].items():
        p=predict(q,k,model)
        pick=choose(p,fit['global_fixed'])
        out['pred_'+method]=p
        out['q_'+method]=pick.astype(int)
        methods[method]=np.where(pick,q.a,q.b_cost)
    methods.update({m:100*q[m]/q.S for m in FOUR})
    methods['dev_fixed']=methods[fit['global_fixed']]
    methods['dev_static']=methods[fit['static']]
    info=fit['families']
    out['dev_mean']=q.family.map({f:i['mean'] for f,i in info.items()})
    af=q.family.map({f:i['fixed'] for f,i in info.items()})
    methods['dev_family']=np.where(af=='A',q.a,q.b_cost)
    methods['post_family']=np.where(q.groupby('family').D.transform('mean')>=0,q.a,q.b_cost)
    for m,c in methods.items():
        out['cost_'+m]=c
    out['strategy']=np.where(out.q_GP,'A','B')
    out['GP_length']=np.where(out.q_GP,q.A,q.B)
    out['regret']=out.cost_GP-q.oracle
    out['difficulty']=[np.searchsorted(info[f]['quartiles'],p,side='left')
                       for p,f in zip(q['GP_'+k],q.family)]
    out['GP_diff']=q.GP_P-q.GP_P100 if k=='P' else np.nan
    return out

def freeze():
    if (OUT/'fit_lock.json').exists():
        for p in ['design_lock.json','fit_lock.json']:
            assert digest(OUT/p)==(OUT/(p+'.sha256')).read_text().split()[0]
        return
    design=dict(protocol=PROTOCOL,protocol_commit=REV,local_head=subprocess.check_output(
        ['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),namespace=KEY,code=codes(),
        generator=read('panels/identity.json'),features=read('panels/check.json'),hardware=read('environment.json'),
        audit=digest(OUT/'audit/v7_pairs.csv'),gp=GP_HASH,phase_blocks_per_family=PHASES,
        roots_file='panels/roots.csv',root_seeds='panels/roots.csv',feature_order=gpdoc()['names'],
        active=ACTIVE,regressions={k:specs(k) for k in 'PL'},fixed_configs=GRID,selection='dev9 only. Dhat>0 A, <0 B, =0 dev fixed then A',
        constants='remove exact constants. geometry max/min eigenvalue and NN ratios zero if denominator vanishes',
        invalid='fail incomplete blocks, retry identical keys. No imputation, no exclusions by performance.',
        metrics='S=(A+B)/2. D=100(B-A)/S. W,U within family then equal family. R constant block contributes 0.',
        eps=.02,bands=[0,.05,.1],primary_band=.05,trim='ceil(n*.01) largest regret of family best fixed, original index breaks ties',
        reps=RESAMPLES,shuffles=SHUFFLES,stability_pairs=256,
        seeds={phase:{purpose:seed(phase,purpose) for purpose in ('bootstrap','shuffle')} for phase in PHASES},
        timing=dict(batches=BATCHES,reps=REPS,warm=WARM,order='block order, j=0. rotate by round. smoke warmups per configuration',
           configs=list(GRID)+['GP_online','GP_cached'],use='synchronized mean ms per graph, online',
           match='dev lower convex time-cost envelope, seeded independent per-root allocation, remeasure before any equal-time claim',
           tolerance=.05,dev='first root of each block',quality='all roots. no matrix access in timed path'))
    lock('design_lock.json',design)
    fits={k:fit(raw('dev9',k),k) for k in 'PL'}
    lock('fit_lock.json',dict(protocol=PROTOCOL,design=digest(OUT/'design_lock.json'),
                              training='dev9',fit=fits))
    print('locked',digest(OUT/'fit_lock.json'))

def paired():
    fits=read('fit_lock.json')['fit']
    parts=[apply(raw(phase,k),k,fits[k]) for phase in ('dev9',*TEST) for k in 'PL']
    frame=pd.concat(parts,ignore_index=True)
    assert len(frame)==2816 and not frame.duplicated(['root','k']).any()
    csv('paired.csv.gz',frame)
    return frame
if __name__=='__main__':
    freeze()
