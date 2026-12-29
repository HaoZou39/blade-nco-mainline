from .panels import *
import re
def history():
    e=read(V6/'locks/environment.json')
    ck={}
    def confirm(p,h):
        if any(b in str(p).lower() for b in ['kul_v4','tsplib22']):return
        assert digest(p)==h,p
        ck[str(p)]=h
    for name in e['model'].values():confirm(name['path'],name['sha256'])
    confirm(e['back']['binary'],e['back']['binary_hash'])
    for reg in [e['history'],read(V6/'checks/historical_inputs.json')['files']]:
        for p,h in reg.items():confirm(HOME/p,h)
    for key in ['design_lock','confirm_lock','replication_lock','integrity_manifest','protocol_full','locks/GP','locks/environment']:
        p=V6/(key+'.sha256')
        for row in p.read_text().splitlines():
            h,n=row.split(None,1);confirm(p.parent/n.strip(),h)
    confirm(OLD[1]/'formula_lock.json',read(V6/'locks/GP.json')['formula_hash'])
    roots={}
    for p in Z.parent.iterdir():
        if re.match(r'(gp_functional_v[1-6]$|p[12][rs]?_|d[1-3]_|c1_pomo|pomo_encoder_|pomo_l3_|skis_|aku_|kul_(knowledge|v[23])|ckua_|kft_|kfa_|ple_|dsku_)',p.name):
            candidates=sorted([x for x in p.iterdir() if x.suffix in ('.json','.md','.csv') and not re.search('tsplib|sealed|kul.v4',x.name,re.I)],key=lambda y:(not bool(re.search('manifest|report|registry|summary|lock|frozen|audit',y.name)),y.stat().st_size))
            roots[p.name]={q.name:digest(q) for q in candidates[:3]}
    freeze('checks/historical.json',dict(inherited=ck,inventory=roots))
    tr,f=gp.prepare(True)
    g=forecasts(f);q=tab(OLD[1]/'pred_new_P.csv')
    out=[]
    for k,doc in formulae().items():
        ref=q['BQ_'+gp.GP] if k=='BQ' else tab(OLD[1]/f'pred_new_{k}.csv').GP
        v=g['GP_'+k]
        if len(ref)!=len(v):
            t=tab(OLD[1]/f'pred_new_{k}.csv');v=pd.Series(v.to_numpy(),index=tr.id).loc[t.id].reset_index(drop=True)
        z=abs(v-ref)
        print(k,len(z),z.max(),flush=True)
        np.testing.assert_allclose(v,ref,atol=5e-10,rtol=1e-10,equal_nan=True)
        assert len(doc['mu'])==len(doc['sd'])==85
        out.append(dict(model=k,n=len(ref),max_error=z.max(),minimum=v.min(),maximum=v.max(),nval=v.nunique(),active=str(doc.get('active')),target_center=doc['center'],scale=doc['scale'],seed=doc.get('seed',gp.GP)))
    freeze('checks/gp.json',dict(asts=formulae(),names=names,policies=math.lock['policy'],registry=digest(gp.BQ/'f85_feature_definition_registry.json'),engine=digest(gp.engine.__file__)))
    table('checks/gp.csv',out)
def b4():
    rows=[]
    def add(stage,tag,k,h,N,b,e,cost):
        for t in (0,1):
            idx=b&(h==t)
            fail=e&idx
            rows.append(dict(version=stage,phase=tag,k=k,H=t,roots=N[t],events=idx.sum(),errors=fail.sum(),rate=fail.sum()/idx.sum(),exposure=idx.sum()/N[t],severity=cost[fail].mean(),loss=cost[fail].sum()/N[t]))
    for tag in ['confirm','replica']:
        y=V6/'run'/tag
        d=tab(y/'meta.parquet');s=tab(y/'steps.parquet')
        h=(d.x.gt(0)&d.t.lt(0)).astype(int)
        assert (h==d.H).all()
        opt=load(y/'opt.npz')['v']
        assert (s.b4err==(s.b4&s.nn_taken)).all() and (s.nn_same|~s.b4).all()
        for k in 'LP':
            a=s[s.model==k]
            assert len(a)==len(h)*99
            t=load(y/f'native_{k}.npz')['t'];x=load(y/'inputs.npz')['x'];dxy=np.linalg.norm(np.diff(x.astype('d')[np.arange(len(t))[:,None],np.c_[t,t[:,0]]],axis=1),axis=2)
            np.testing.assert_array_equal(a.groupby('i').r.sum(),np.rint(dxy*1e6).sum(1)-opt)
            add(6,tag,k,h.to_numpy()[a.i],h.value_counts(),a.b4,a.b4err,a.r*100/opt[a.i])
    y=V5/'natural'
    v=tab(y/'views.csv');d=tab(y/'forecast.csv');s=tab(y/'nearest.parquet')
    h=(d.x.gt(0)&d.t.lt(0)).astype(int)
    for tag in ['confirm','replica']:
        for k in 'LP':
            a=s[(s.model==k)&(s.role==tag)]
            add(5,tag,k,h.to_numpy()[a.i],h[v.role==tag].value_counts(),a.strong_nn & a.B4 & a.same,a.took,a.r*100/a.opt)
    r=pd.DataFrame(rows)
    print(r.to_string(index=False))
    table('checks/historyB4.csv',r)
    t=r[(r.version==6)&(r.k=='L')]
    np.testing.assert_allclose(t.rate,[.2243,.6920,.2291,.6758],atol=.00005)
    np.testing.assert_allclose(np.diff(t.loss)[::2],[.5818,.5900],atol=.00005)
if __name__=='__main__':
    b4();history()
