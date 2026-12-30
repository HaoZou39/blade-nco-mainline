"""Evidence summaries, diagnostic strata and coverage checks, independent of time."""
from .statistics import *
from .panels import panel, ancestry

def manifest():
    roots,x=panel()
    rows=[];near=[]
    hw=read('environment.json')
    for phase in PHASES:
        g=roots[roots.phase==phase]
        for k in 'PL':
            C,paths=matrices(phase,k,g,verify_tours=True)
            for (b,f),t in g.groupby(['b','family'],sort=False):
                p=Path('costs')/phase/k/f'{b:02d}_{f}.npz'
                r=read(p.with_suffix('.json'))
                z=load(p)
                for ii,(j,v,s,h) in enumerate(z['near']):

                    near.append(dict(phase=phase,k=k,root=t.iloc[j].root,v=v,s=s,step=h+1,
                                     action=z['t'][j,v,s,h+1],margin=z['gaps'][ii]))
                for j,(_,a) in enumerate(t.iterrows()):
                    rows.append(dict(**a.to_dict(),k=k,matrix=r['matrices'][j],npz=str(p),sha256=r['sha256'],
                      protocol=PROTOCOL,design=digest(OUT/'design_lock.json'),fit=digest(OUT/'fit_lock.json'),
                      model=hw['params'][k],status='complete',cells=800,tours=800,
                      near=int((z['near'][:,0]==j).sum()),source='fresh',decoder=r['decoder']))
    df=pd.DataFrame(rows)
    assert len(df)==2880 and not df.duplicated(['root','k']).any()
    assert df.groupby('root').coord.nunique().eq(1).all()
    csv('manifest.csv',df)
    csv('audit/near_ties.csv',near)
    old,sources=ancestry()
    counts={c:int(roots[c].astype(str).isin(v).sum()) for c,v in old.items()}
    assert not any(counts.values())
    save('audit/final_identity.json',dict(sources=sources,overlap=counts,unique={c:roots[c].nunique() for c in ['root','seed','canonical','coord','symmetry']}))

def drift():
    d=tab('panels/presolve.csv')
    v=tab('panels/symmetry.csv.gz',dtype={'operation':str})
    fits=read('fit_lock.json')['fit']
    rows=[];full=[]
    for k in 'PL':
        model=fits[k]['models']['GP']
        fixed=fits[k]['global_fixed']
        p=predict(d,k,model)
        q=choose(p,fixed)
        for op,g in v.groupby('operation'):
            assert np.array_equal(g.idx,d.idx)
            t=predict(g,k,model)
            change=q!=choose(t,fixed)
            for phase in PHASES:
                idx=d.phase.eq(phase).values
                for formula in ['GP_'+k,'GP_'+k+'100','Dhat']:
                    delta=t-p if formula=='Dhat' else g[formula].values-d[formula].values
                    z=abs(delta[idx])
                    rows.append(dict(phase=phase,k=k,operation=op,formula=formula,n=idx.sum(),
                             max_change=z.max(),mean_change=z.mean(),over_1e_10=(z>1e-10).mean(),switch=change[idx].mean()))
            full.append(pd.DataFrame(dict(idx=d.idx,operation=op,k=k,pred=t,switch=change)))
    csv('tables/symmetry.csv',rows)
    csv('tables/symmetry_decisions.csv.gz',pd.concat(full))

def legacy_strata():
    # Only V7 has opt. This is a 100-start mean at a single orientation.
    q=tab('audit/v7_pairs.csv')
    rows=[]
    for (phase,k,f),g in q.groupby(['phase','k','family']):
        for level,sub in g.groupby(pd.qcut(g.mean100_gap,4,labels=False,duplicates='drop')):
            for col in ('D','D_int'):
                v=sub[col].to_numpy()
                rows.append(dict(phase=phase,k=k,family=f,n=len(sub),group=level,version=col,
                                 A_count=(v>.05).sum(),B_count=(v<-.05).sum(),
                                 low=sub.mean100_gap.min(),high=sub.mean100_gap.max(),**win(v),
                                 rho=rho(sub['GP_'+k].to_numpy(),v)))
    csv('audit/v7_opt_strata.csv',rows)

def pooled_extra(frame):
    predictions=[];correlations=[];stability=[];losses=[];static=[]
    for (phase,k),g in frame.groupby(['phase','k']):
        draws=draw_plan(phase,PHASES[phase])
        w=np.hstack([np.repeat(replicate_weights(z),8,axis=1) for z in draws])
        g=pd.concat([g[g.family==f].sort_values(['b','j']) for f in FAMILIES])
        base=dict(phase=phase,k=k,n=len(g),blocks=g.block.nunique())
        d=g.D.to_numpy()
        for name in specs(k):
            p=g['pred_'+name].values
            q=g['q_'+name].values
            row=dict(**base,method=name)
            r,num=block_ranks(g,name)
            row['constant_blocks']=num
            target=(g.dev_mean.values-d)**2
            e=(p-d)**2
            means(row,dict(MAE=abs(d-p),MSE=e,dev_family_MSE=target,MSE_gain=target-e,
                   R=np.repeat(r,8),select_A=q,regret=g['cost_'+name]-g.oracle),w)
            interval(row,'relative_MSE_gain',1-e.mean()/target.mean(),1-(w@e)/(w@target))
            balanced(g,name,row,w)
            predictions.append(row)
        for name in (['GP_P','GP_P100','GP_diff'] if k=='P' else ['GP_L','GP_L100']):
            for target in ['D','improve_A','improve_B','improve_100']:
                values=[];valid=[]
                for i,f in enumerate(FAMILIES):
                    s=g[g.family==f]
                    x=s[name].to_numpy()
                    y=s[target].to_numpy()
                    u=rho(x,y)
                    if np.isfinite(u):
                        values.append(u)
                        valid.append(bootstrap_rho(x,y,w[:,g.family==f]))
                row=dict(**base,formula=name,target=target,defined_families=len(values))
                if len(values)==4:
                    interval(row,'mean_family_rho',np.mean(values),np.mean(valid,axis=0))
                correlations.append(row)
        row=base.copy()
        means(row,{m:g[m] for m in ['agreement_0','agreement_0.05','agreement_0.1','anchor_repeat_0.05',
            'draw_extra','draw_win','draw_loss','draw_tie','D_hist','D_hist_int']},w)
        stability.append(row)
        for f,t in [('equal',g),*g.groupby('family')]:
            reg=t.regret.values
            losses.append(dict(phase=phase,k=k,family=f,n=len(t),wrong=int((reg>1e-12).sum()),
                wrong_clear=int((reg>.05).sum()),loss_mean=reg.mean(),mean_wrong=reg[reg>1e-12].mean() if (reg>1e-12).any() else np.nan,
                worst=reg.max(),worst_root=t.iloc[np.argmax(reg)].root,tail_rate=(reg>.1).mean(),
                tail_contribution=np.mean(reg*(reg>.1))))
            for name in GRID:
                static.append(dict(phase=phase,k=k,family=f,n=len(t),method=name,
                    mean_length=t[name].mean(),cost=(100*t[name]/t.S).mean()))
    for p,a in [('prediction_equal',predictions),('zero_fit_equal',correlations),('stability_equal',stability),
                ('errors',losses),('static',static)]:
        csv('tables/'+p+'.csv',a)

def verdict(timing=False):
    overall=tab('tables/overall.csv')
    fam=tab('tables/family.csv')
    results={}
    for k in 'PL':
        q=overall[(overall.k==k)&overall.phase.isin(TEST)]
        assert set(q.phase)==set(TEST)
        w=(q.W_sim_lo>.02).all()
        r=(q.R_sim_lo>0).all()
        u=(q.U_sim_lo>0).all()
        practical=u and (q.U>=.02).all()
        families=[]
        for f in FAMILIES:
            ff=fam[(fam.k==k)&fam.phase.isin(TEST)&(fam.family==f)]
            if (ff.W_sim_lo>.02).all():
                families.append(f)
        comparisons={m:bool((q['vs_'+m+'_lo']>0).all()) for m in ['dev_static','geometry','active','shuffled']}
        times=None
        if timing:
            v=tab('tables/time_controls.csv')
            times={str(b):bool(((v.k==k)&(v.batch==b)&(v.method=='matched')&v.within_5pct&
                               (v.gain_lo>0)&v.phase.isin(TEST)).sum()==2) for b in BATCHES}
        results[LABELS[k]]=dict(W_supported=w,W_limited=bool((q.W_sim_hi<.02).all()),families_supported=families,
                    R_supported=r,U_supported=u,practical=practical,paired_controls=comparisons,time_matched=times,
                    competitive=bool(practical and all(comparisons.values()) and times and all(times.values())),
                    estimates=json.loads(q[['phase','n','blocks']+[z+t for z in ('W','R','U') for t in ('','_sim_lo','_sim_hi')]].to_json(orient='records',double_precision=15)))
    save('scientific_verdict.json',dict(protocol=PROTOCOL,fit=digest(OUT/'fit_lock.json'),epsilon=.02,models=results,
         timing=timing,secondary='Static, simple geometry, active-feature and randomization comparisons use ordinary paired intervals.'))
    return results

def main():
    manifest()
    drift()
    legacy_strata()
    frame=paired()
    out=analyze(frame)
    pooled_extra(frame)
    verdict()
    print(out[['phase','k','W','W_sim_lo','W_sim_hi','R','R_sim_lo','R_sim_hi','U','U_sim_lo','U_sim_hi']].to_string(index=False))
if __name__=='__main__':
    main()
