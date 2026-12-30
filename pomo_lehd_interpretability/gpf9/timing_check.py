"""Audit online execution only after synchronized clocks have stopped.

Reconstruct the complete, pre-committed candidate sets from root seeds. Verify
legality, objective and selected branch, then compare against batch-128 paths.
"""
from .base import *
from .scoring import GRID, BATCHES, REPS, inputs, predict, choose
from .statistics import draw_plan, interval
from .timing import METHODS, folder, allocation
from .quality import verdict

def check_runs(phase,k,batch,info,plan,x,fit,rule):
    ids=info.idx.to_numpy()
    methods=METHODS+(['matched'] if rule is not None else [])
    extra=allocation(phase,k,batch,len(ids)//batch,rule) if rule else None
    expected_selection=np.where(choose(predict(info,k,fit['models']['GP']),fit['global_fixed']),'A','B')
    rows=[];diffs=[]
    # C, tours, and distances are available only to this separate auditing job.
    cache=[]
    for s in info.itertuples():
        p=OUT/f'costs/{phase}/{k}/{s.b:02d}_{s.family}.npz'
        with np.load(p) as z:
            cache.append((z['t'][0],z['C'][0]))
    t0,c0=map(np.stack,zip(*cache))
    ds=np.stack([distance(x[i]) for i in ids])
    t_hash=digest(SRC/'timing.py')
    fh=digest(OUT/'fit_lock.json')
    for p in sorted((OUT/folder(phase,k,batch)).glob('*.json')):
        meta=read(p)
        assert meta['fit']==fh and meta['timing_code']==t_hash and meta['protocol']==PROTOCOL
        assert meta['sha256']==digest(p.with_suffix('.npz'))
        item=load(p.with_suffix('.npz'))
        assert np.array_equal(item['idx'],ids)
        assert len(meta['rows'])==len(ids)//batch
        for row in meta['rows']:
            r,m,b=row['round'],row['method'],row['request']
            z=extra[r,b] if m=='matched' else m
            assert z==row['executed']
            sl=slice(b*batch,(b+1)*batch)
            assert row['first_idx']==ids[sl][0] and row['ms']>0
            def get(name):
                return item[str(b)+'_'+name] if m=='matched' else item[name][sl]
            chosen=expected_selection[sl] if m.startswith('GP') else np.full(batch,z)
            assert np.array_equal(chosen,get('decision'))
            tour,s,v,cost=[get(col) for col in ('tour','s','v','cost')]
            assert np.array_equal(tour[...,0],s)
            assert (np.sort(tour,axis=-1)==np.arange(100)).all()
            for j,(idx,d) in enumerate(zip(ids[sl],chosen)):
                nv,ns=GRID[d]
                assert np.array_equal(v[j],np.repeat(plan[idx][0][:nv],ns))
                assert np.array_equal(s[j],np.tile(plan[idx][1][:ns],nv))
            u=np.arange(batch)[:,None]
            prices0=ds[sl][u[:,:,None],tour,np.roll(tour,-1,axis=-1)].sum(2)
            assert np.array_equal(prices0,cost) and np.array_equal(cost.min(1),get('best'))
            ref=t0[sl][u,v,s]
            delta=cost-c0[sl][u,v,s]
            bad=np.any(ref!=tour,axis=-1)
            for j,lane in np.argwhere(bad):
                step=int(np.flatnonzero(ref[j,lane]!=tour[j,lane])[0])
                diffs.append(dict(phase=phase,k=k,batch=batch,method=m,round=r,idx=ids[sl][j],v=v[j,lane],s=s[j,lane],
                    first_step=step,delta=int(delta[j,lane]),reference_node=ref[j,lane,step],actual_node=tour[j,lane,step],
                    record=str(p.with_suffix('.npz').relative_to(OUT))))
            bestdiff=cost.min(1)-c0[sl][u,v,s].min(1)
            rows.append(dict(**row,n_tours=int(s.size),different_paths=int(bad.sum()),different_costs=int((delta!=0).sum()),
                             changed_best=int((bestdiff!=0).sum()),max_best_diff=int(abs(bestdiff).max()),
                             max_abs_diff=int(abs(delta).max()),A_count=int((chosen=='A').sum()),B_count=int((chosen=='B').sum())))
    data=pd.DataFrame(rows)
    assert set(data.method)==set(methods) and not data.duplicated(['method','request','round']).any()
    assert len(data)==len(methods)*REPS*len(ids)//batch
    return data,diffs

def summarize_times(q,phase,k,batch,paired,rule,devbest):
    labels=dict(phase=phase,k=k,batch=batch)
    groups=q.groupby('method')
    t=groups.ms_graph.mean()
    r=paired[(paired.phase==phase)&(paired.k==k)]
    r=pd.concat([r[r.family==f].sort_values(['b','j']) for f in FAMILIES])
    draws=draw_plan(phase,PHASES[phase])
    summaries=[];checks=[]
    gp=t.GP_online
    for method,s in groups:
        latency=s.ms.values
        p_right=None
        if method=='matched':
            p_right=rule['p_right']
            length=(1-p_right)*r[rule['left']]+p_right*r[rule['right']]
            observed=(s.executed==rule['right']).mean()
        elif method.startswith('GP'):
            length=r.GP_length
            observed=None
        else:
            length=r[method]
            observed=None
        quality=100*length/r.S
        delta=(quality-r.cost_GP).to_numpy()
        bb=delta.reshape(4,-1,8).mean(2)
        reps=np.mean([c[ix].mean(1) for c,ix in zip(bb,draws)],0)
        row=dict(**labels,method=method,mean_ms=t[method],median_ms_graph=np.median(s.ms_graph),
            p90_ms_graph=np.quantile(s.ms_graph,.9),median_ms_request=np.median(latency),
            p90_ms_request=np.quantile(latency,.9),graphs_s=1000/t[method],calls=len(s),n=len(s)*batch,
            roots=len(s)*batch//REPS,rounds=REPS,peak_MB=s.peak_bytes.max()/1e6,method_MB=s.method_bytes.max()/1e6,
            choice_ms=s.cpu_choice_ms.mean()/batch,price=quality.mean(),length=length.mean(),
            time_delta_pct=100*(t[method]/gp-1),within_5pct=bool(abs(t[method]/gp-1)<=.05),
            matched_p=p_right,actual_fraction=observed,is_dev_best=method==devbest,actual_tours=int(s.n_tours.sum()),
            differing_paths=int(s.different_paths.sum()),differing_costs=int(s.different_costs.sum()),changed_best=int(s.changed_best.sum()))
        interval(row,'gain',delta.mean(),reps)
        # Paired temporal dispersion over synchronized rounds, distinct from block inference for quality.
        diff=s.groupby('round').ms_graph.mean()-q[q.method=='GP_online'].groupby('round').ms_graph.mean()
        row.update(ms_minus_GP=diff.mean(),min_round_delta=diff.min(),max_round_delta=diff.max())
        summaries.append(row)
        if method=='matched' or method==devbest or method in ('A','B','GP_cached'):
            checks.append(row)
    return summaries,checks

def main():
    fits=read('fit_lock.json')['fit']
    config=read('time_lock.json')
    assert config['fit']==digest(OUT/'fit_lock.json') and config['phase']=='dev9'
    x=load('panels/inputs.npz')['x']
    paired=tab('paired.csv.gz')
    all_times=[];all_diff=[];summary=[];controls=[]
    for phase in ('dev9',*TEST):
        q=inputs(phase)
        q=q[q.j==0]
        plan={}
        for a in q.itertuples():
            u=np.random.default_rng(a.timing_seed)
            plan[a.idx]=(u.permutation(8),u.permutation(100))
        for k in 'PL':
            for batch in BATCHES:
                r=config['rules'][k][str(batch)]
                rule=r['match'] if phase in TEST else None
                times,diffs=check_runs(phase,k,batch,q,plan,x,fits[k],rule)
                all_times.append(times)
                all_diff.extend(diffs)
                rows,checks=summarize_times(times,phase,k,batch,paired,rule,r['best'])
                summary+=rows
                controls+=checks
                print(now(),'validated replay',phase,k,batch,'differences',len(diffs),flush=True)
    df=pd.concat(all_times)
    csv('tables/time_requests.csv.gz',df)
    csv('tables/time_curves.csv',summary)
    csv('tables/time_controls.csv',controls)
    csv('audit/timing_differences.csv',pd.DataFrame(all_diff,columns=[
        'phase','k','batch','method','round','idx','v','s','first_step','delta','reference_node','actual_node','record']))
    save('audit/time_validation.json',dict(checked=int(df.n_tours.sum()),clocked_requests=len(df),legality=True,
           pricing=True,locked_selection=True,plan=True,path_differences=int(df.different_paths.sum()),
           cost_differences=int(df.different_costs.sum()),max_abs_delta=int(df.max_abs_diff.max()),
           best_differences=int(df.changed_best.sum()),gp_best_differences=int(df[df.method=='GP_online'].changed_best.sum()),
           source='Independent schedule, closure and physical ID verification after clocks stopped.'))
    verdict(True)
    if os.environ.get('CUDA_VISIBLE_DEVICES')=='0':
        from .precision import main as replay
        replay()
if __name__=='__main__':
    main()
