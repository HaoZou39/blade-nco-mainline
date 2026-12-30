"""Descriptive diagnostics only. No selection, calibration or rule changes."""
from .statistics import *
from .quality import verdict

def contrasts(frame):
    results=[];freq=[];rates=[];fitted=[]
    for (phase,k),u in frame.groupby(['phase','k'],sort=False):
        draws=draw_plan(phase,PHASES[phase])
        all_f=[]
        for j,f in enumerate(FAMILIES):
            g=u[u.family==f].sort_values(['b','j'])
            label=dict(phase=phase,k=k,family=f,n=len(g))
            w=np.repeat(replicate_weights(draws[j]),8,axis=1)
            z=label.copy()
            values={}
            for name in ['D_hist','D_hist_int','D']:
                d=g[name].values
                p=np.maximum(d,0)
                n=np.maximum(-d,0)
                W=min(p.mean(),n.mean())
                boot=np.minimum(w@p,w@n)/len(g)
                interval(z,name+'_W',W,boot)
                values[name+'_W']=(W,boot)
                if name!='D':
                    z[name+'_sign_agreement']=np.mean(np.sign(d)==np.sign(g.D))
                    z[name+'_rho']=rho(d,g.D.to_numpy())
            delta=g.draw_extra.values
            single=values['D_W'][0]+delta.mean(),values['D_W'][1]+w@delta/len(g)
            values['draw_W']=single
            interval(z,'draw_W',*single)
            z['anchor_extra']=z['D_hist_int_W']-z['D_W']
            results.append(z)
            all_f.append(values)
            for col in ['GP_'+k,'GP_'+k+'100']:
                v=g[col].values
                train=frame.query('phase=="dev9" and family==@f and k==@k')[col].values
                freq.append(dict(**label,formula=col,nonfinite=(~np.isfinite(v)).sum(),unique=np.unique(v).size,
                       mode_share=np.unique(v,return_counts=True)[1].max()/len(v),dev_mean=train.mean(),
                       dev_sd=train.std(),mean=v.mean(),delta_mean=v.mean()-train.mean(),min=v.min(),max=v.max(),
                       outside_dev=((v<train.min())|(v>train.max())).mean()))
            for m in specs(k):
                pred=g['pred_'+m].values
                rates.append(dict(**label,rule=m,nA=int((g['q_'+m]==1).sum()),nB=int((g['q_'+m]==0).sum()),
                                  pred_lo=pred.min(),pred_hi=pred.max(),nExactZero=(pred==0).sum()))
        z=dict(phase=phase,k=k,family='equal',n=len(u))
        for name in all_f[0]:
            interval(z,name,np.mean([a[name][0] for a in all_f]),np.mean([a[name][1] for a in all_f],0))
        z['anchor_extra']=z['D_hist_int_W']-z['D_W']
        results.append(z)
    for k,v in read('fit_lock.json')['fit'].items():
        for name,m in v['models'].items():
            fitted.append(dict(k=k,method=name,n=v['n'],equation=m['equation'],fixed=v['global_fixed'],static=v['static']))
    for key,rows in [('randomness',results),('gp_output',freq),('switches',rates),('equations',fitted)]:
        csv('tables/'+key+'.csv',rows)

def support_table(frame):
    # A zero empirical component does not show that its population value must be zero.
    metrics=tab('tables/joint34.csv')
    rows=[]
    for (phase,k),g in frame.groupby(['phase','k']):
        for f,t in g.groupby('family'):
            a=metrics[(metrics.phase==phase)&(metrics.k==k)&(metrics.family==f)]
            r=dict(phase=phase,k=k,family=f,n=len(t),nA=int((t.D>0).sum()),nB=int((t.D<0).sum()),
                   exact_tie=int((t.D==0).sum()),A_clear=int((t.D>.05).sum()),B_clear=int((t.D<-.05).sum()),
                   min_D=t.D.min(),max_D=t.D.max(),mean_abs=t.D.abs().mean())
            r['cannot_bound']=','.join(a[a.status=='undefined'].metric)
            r['zero_identity']=','.join(a[a.status=='zero_identity'].metric)
            rows.append(r)
    csv('tables/support.csv',rows)

def main():
    frame=tab('paired.csv.gz')
    contrasts(frame)
    support_table(frame)
    fam=tab('tables/family.csv')
    out=tab('tables/overall.csv')
    details=[]
    final=read('scientific_verdict.json')['models']
    for k in 'PL':
        for phase in TEST:
            r=out[(out.k==k)&(out.phase==phase)].iloc[0]
            f=fam[(fam.k==k)&(fam.phase==phase)]
            g=frame[(frame.phase==phase)&(frame.k==k)]
            criteria=[('W',.02,'W_supported'),('R',0,'R_supported'),('U',0,'U_supported')]
            for name,eps,test in criteria:
                lo=r[name+'_sim_lo'];hi=r[name+'_sim_hi']
                details.append(dict(k=k,phase=phase,n=len(g),blocks=g.block.nunique(),question=name,
                    estimate=r[name],ordinary_low=r[name+'_lo'],ordinary_high=r[name+'_hi'],lower=lo,upper=hi,
                    threshold=eps,passes=bool(np.isfinite(lo) and lo>eps),replicated=final[LABELS[k]][test],
                    opposite_or_missed=int((g.regret>1e-10).sum()),chosen_A=int(g.q_GP.sum()),
                    min_abs_D_root=g.loc[g.D.abs().idxmin(),'root'],
                    largest_miss=g.loc[g.regret.idxmax(),'root'] if g.regret.max()>1e-10 else None,
                    unsupported_families=','.join(f[f.W_sim_lo.isna()].family)))
    csv('tables/decisions.csv',details)
if __name__=='__main__':
    main()
