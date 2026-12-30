"""Paired inference with a common set of family-stratified block draws."""
from .scoring import *
from collections import defaultdict
from scipy.stats import rankdata

def interval(row,name,value,samples):
    x=np.asarray(samples)
    good=np.isfinite(x)
    row[name]=value
    if good.any():
        row[name+'_lo'],row[name+'_hi']=np.quantile(x[good],[.025,.975])
    if not good.all():
        row[name+'_valid_draws']=good.sum()

def draw_plan(phase,blocks,count=RESAMPLES):
    return rng(phase,'bootstrap').integers(blocks,size=(4,count,blocks),dtype='i2')

def replicate_weights(draws):
    n=draws.shape[1]
    count=np.zeros((len(draws),n))
    np.add.at(count,(np.arange(len(draws))[:,None],draws),1)
    return count

def weighted_ranks(x,w):
    """Average ranks for a multiset; repeated blocks multiply the masses of ties."""
    val,inv=np.unique(x,return_inverse=True)
    mass=np.zeros((len(w),len(val)))
    np.add.at(mass.T,inv,w.T)
    return (np.cumsum(mass,axis=1)-.5*mass)[:,inv]

def bootstrap_rho(x,y,w):
    if len(x)<2 or np.ptp(x)==0 or np.ptp(y)==0:
        return np.full(len(w),np.nan)
    u=[]
    for start in range(0,len(w),1000):
        a=w[start:start+1000]
        m=a.sum(1,keepdims=True)*.5
        s=weighted_ranks(x,a)-m
        t=weighted_ranks(y,a)-m
        num=(s*t*a).sum(1)
        den=np.sqrt((s*s*a).sum(1)*(t*t*a).sum(1))
        u.append(np.divide(num,den,out=np.full_like(num,np.nan),where=den>0))
    return np.concatenate(u)

def rank_interval(row,key,x,y,w):
    v=rho(x,y)
    interval(row,key,v,bootstrap_rho(np.asarray(x),np.asarray(y),w))

def safe_ratio(num,den):
    a,b=np.broadcast_arrays(np.asarray(num,dtype='d'),np.asarray(den,dtype='d'))
    return np.divide(a,b,out=np.full_like(a,np.nan),where=b>0)

def formulas(d,q):
    return dict(P=np.maximum(d,0),N=np.maximum(-d,0),gain_A=(q-1)*d,gain_B=q*d)

def summarize(d,q):
    vals={name:x.mean() for name,x in formulas(d,q).items()}
    vals.update(W=min(vals['P'],vals['N']),U=min(vals['gain_A'],vals['gain_B']))
    return vals

def shuffled_choices(q,perms):
    """Gather whole vectors by row. Applying a fixed readout commutes with this action."""
    return np.take_along_axis(q[None,:,:],perms,axis=2)

def permutation(g,perms):
    q=g.q_GP.to_numpy().reshape(-1,8)
    d=g.D.to_numpy().reshape(-1,8)
    picks=shuffled_choices(q,perms)
    assert (picks.sum(2)==q.sum(1)).all()
    draws=((q-picks)*d).mean((1,2))
    exact=((q-q.mean(1,keepdims=True))*d).flatten()
    se=draws.std(ddof=1)/np.sqrt(len(draws))
    assert abs(draws.mean()-exact.mean())<=6*se+1e-12
    return draws,exact

def balanced(g,key,row,w):
    p=g['q_'+key].to_numpy().astype(bool)
    hit=g.D.to_numpy()>.05
    miss=g.D.to_numpy()<-.05
    for name,x in [('AA',hit&p),('AB',hit&~p),('BA',miss&p),('BB',miss&~p)]:
        row[name]=int(x.sum())
    a=safe_ratio(w@(hit&p),w@hit)
    b=safe_ratio(w@(miss&~p),w@miss)
    point=.5*((hit&p).sum()/hit.sum()+(miss&~p).sum()/miss.sum()) if hit.any() and miss.any() else np.nan
    interval(row,'balanced_accuracy',point,(a+b)*.5)
    row['support']=int(hit.sum()+miss.sum())

def block_ranks(g,key):
    x=g['pred_'+key].to_numpy().reshape(-1,8)
    y=g.D.to_numpy().reshape(-1,8)
    r=np.array([rho(a,b) for a,b in zip(x,y)])
    return np.nan_to_num(r),int(np.isnan(r).sum())

def means(row,cols,w):
    for name,x in cols.items():
        a=np.asarray(x)
        interval(row,name,a.mean(),w@a/a.size)

def strata(g,w,labels,output):
    for lev,sub in g.groupby('difficulty'):
        m=g.index.isin(sub.index)
        d=sub.D.to_numpy()
        ww=w[:,m]
        n=ww.sum(1)
        row=dict(**labels,group=int(lev),n=len(sub),blocks=sub.block.nunique(),
                 A_count=int((d>.05).sum()),B_count=int((d<-.05).sum()),
                 gp_min=sub['GP_'+labels['k']].min(),gp_max=sub['GP_'+labels['k']].max())
        a=safe_ratio(ww@np.maximum(d,0),n)
        b=safe_ratio(ww@np.maximum(-d,0),n)
        interval(row,'W',win(d)['W'],np.minimum(a,b))
        for name,v in [('A_win',d>.05),('B_win',d<-.05),('tie',abs(d)<=.05)]:
            interval(row,name,v.mean(),safe_ratio(ww@v,n))
        rank_interval(row,'rho',sub.pred_GP.to_numpy(),d,ww)
        output['difficulty'].append(row)

def zero_fit(g,w,labels,output):
    k=labels['k']
    for name in (['GP_P','GP_P100','GP_diff'] if k=='P' else ['GP_L','GP_L100']):
        x=g[name].to_numpy()
        row=dict(**labels,formula=name,n=len(x),nonfinite=int((~np.isfinite(x)).sum()),
                 unique=len(np.unique(x)),mode_fraction=np.unique(x,return_counts=True)[1].max()/len(x),
                 average=x.mean(),minimum=x.min(),maximum=x.max())
        for key in ['D','improve_A','improve_B','improve_100','v1s1']:
            rank_interval(row,'rho_'+key,x,g[key].to_numpy(),w)
        output['zero_fit'].append(row)

def family(g,draw,perms,labels,output):
    d=g.D.to_numpy()
    q=g.q_GP.to_numpy()
    a=g.a.to_numpy()
    b=g.b_cost.to_numpy()
    n=len(d)
    blocks=n//8
    assert g.block.nunique()==blocks and (g.groupby('block').size()==8).all()
    assert (g.block.values.reshape(-1,8)==g.block.values.reshape(-1,8)[:,:1]).all()
    wb=replicate_weights(draw)
    w=np.repeat(wb,8,axis=1)
    ix=(draw[:,:,None]*8+np.arange(8)).reshape(len(draw),n)
    base=dict(**labels,n=n,blocks=blocks)
    desc=base.copy()
    stats=formulas(d,q)
    ur={}
    for name,x in stats.items():
        ur[name]=(x.mean(),w@x/n)
        interval(desc,name,*ur[name])
    p,N,ga,gb=[ur[m] for m in ('P','N','gain_A','gain_B')]
    W=np.minimum(p[1],N[1])
    U=np.minimum(ga[1],gb[1])
    W0=min(p[0],N[0])
    U0=min(ga[0],gb[0])
    assert np.isclose(W0,min(a.mean(),b.mean())-g.oracle.mean(),atol=1e-11)
    assert np.isclose(U0,min(a.mean(),b.mean())-g.cost_GP.mean(),atol=1e-11)
    assert np.isclose(W0-U0,g.regret.mean(),atol=1e-11)
    assert np.max(U-W)<1e-10
    interval(desc,'W',W0,W)
    interval(desc,'U',U0,U)
    cols=dict(A=g.A,B=g.B,a=a,b=b,D=d,GP_cost=g.cost_GP,oracle=g.oracle,regret=g.regret,
              select_A=q,improve_A=g.improve_A,improve_B=g.improve_B)
    means(desc,cols,w)
    for name,v in [('A',g.A.values),('B',g.B.values),('a',a),('b',b),('D',d)]:
        for level in ([.1,.5,.9] if name=='D' else [.5]):
            interval(desc,name+'_p'+str(int(100*level)),np.quantile(v,level),
                     np.quantile(v[ix],level,axis=1))
    for t in (0,.05,.10):
        row=dict(**base,threshold=t)
        for sign,key in [(1,'A'),(-1,'B')]:
            x=d*sign
            mask=x>t
            interval(row,key+'_win',mask.mean(),w@mask/n)
            interval(row,key+'_margin',x[mask].mean() if mask.any() else np.nan,safe_ratio(w@(x*mask),w@mask))
        interval(row,'tie',(abs(d)<=t).mean(),w@(abs(d)<=t)/n)
        output['sensitivity'].append(row)
        if t==.05:
            desc.update(row)
    output['family'].append(desc)
    extra=base.copy()
    m=['D_hist','D_hist_int','fix_v0','fix_s0','fix_A0','fix_A8','draw_extra','draw_min','draw_win','draw_loss',
         'draw_tie','agreement_0','agreement_0.05','agreement_0.1','anchor_repeat_0','anchor_repeat_0.05','anchor_repeat_0.1']
    means(extra,{k:g[k] for k in m},w)
    for s in ['D_hist','D_hist_int']:
        z=g[s].values
        interval(extra,s+'_W',win(z)['W'],np.minimum(w@np.maximum(z,0),w@np.maximum(-z,0))/n)
        means(extra,{s+'_A_win':z>.05,s+'_B_win':z<-.05},w)
    interval(extra,'single_W',W0+extra['draw_extra'],W+w@g.draw_extra.to_numpy()/n)
    output['stability'].append(extra)

    # Winner at family level, then trim its largest missed opportunities.
    loss=np.where(d.mean()>=0,np.maximum(-d,0),np.maximum(d,0))
    keep=np.argsort(-loss,kind='stable')[int(np.ceil(n*.01)):]
    trim=summarize(d[keep],q[keep])
    db=d[ix]
    signs=np.where(db.mean(1)>=0,-1,1)
    order=np.argsort(-np.maximum(db*signs[:,None],0),axis=1,kind='stable')[:,n-len(keep):]
    td=np.take_along_axis(db,order,axis=1)
    tq=np.take_along_axis(q[ix],order,axis=1)
    tv={m:v.mean(1) for m,v in formulas(td,tq).items()}
    bt=[]
    for name,t in g.groupby('block',sort=False):
        item=summarize(t.D.values,t.q_GP.values)
        bt.append(item)
        output['blocks'].append(dict(**labels,block=name,n=8,**item))
    for field,u,v in [('W','P','N'),('U','gain_A','gain_B')]:
        z=np.array([t[field] for t in bt])
        interval(desc,'block_'+field,z.mean(),wb@z/blocks)
        interval(desc,'trim_'+field,trim[field],np.minimum(tv[u],tv[v]))
    desc['trim_n']=len(keep)

    zero_fit(g,w,labels,output)
    strata(g,w,labels,output)
    y0=(d-g.dev_mean.to_numpy())**2
    methods=specs(labels['k'])
    agg={}
    for key in methods:
        r,num=block_ranks(g,key)
        pred=g['pred_'+key].to_numpy()
        sq=(d-pred)**2
        reg=g['cost_'+key].to_numpy()-g.oracle.to_numpy()
        row=dict(**base,method=key,constant_blocks=num)
        rank_interval(row,'rho',pred,d,w)
        interval(row,'R',r.mean(),wb@r/blocks)
        means(row,dict(MAE=abs(d-pred),MSE=sq,dev_family_MSE=y0,MSE_gain=y0-sq,
                        select_A=g['q_'+key],regret=reg,large_error=(reg>.1)*reg,large_rate=reg>.1),w)
        interval(row,'relative_MSE_gain',1-safe_ratio(sq.sum(),y0.sum()),1-safe_ratio(w@sq,w@y0))
        balanced(g,key,row,w)
        output['prediction'].append(row)
        if key=='GP':
            ur['R']=(r.mean(),wb@r/blocks)
            agg.update(MAE=abs(d-pred),MSE=sq,dev_family_MSE=y0,MSE_gain=y0-sq)
    pdist,analytic=permutation(g,perms)
    row=dict(**base,mc_mean=pdist.mean(),mc_sd=pdist.std(ddof=1),mc_error=pdist.mean()-analytic.mean(),
              mc_p025=np.quantile(pdist,.025),mc_p975=np.quantile(pdist,.975),permutations=len(pdist))
    interval(row,'analytic',analytic.mean(),w@analytic/n)
    output['permutation'].append(row)
    delta={key[5:]:g[key].values-g.cost_GP.values for key in g if key.startswith('cost_') and key!='cost_GP'}
    delta['shuffled']=analytic
    for name,x in delta.items():
        row=dict(**base,baseline=name)
        interval(row,'gain',x.mean(),w@x/n)
        output['comparisons'].append(row)
    vals={**cols,**agg,**{'vs_'+m:v for m,v in delta.items()}}
    result={name:(np.mean(x),w@np.asarray(x)/n) for name,x in vals.items()}
    result.update(W=(W0,W),U=(U0,U),R=ur['R'])
    for key in ['block_W','block_U','trim_W','trim_U']:
        if key.startswith('block'):
            z=np.array([t[key[-1]] for t in bt])
            result[key]=(desc[key],wb@z/blocks)
        else:
            result[key]=(desc[key],np.minimum(tv['P'],tv['N']) if key[-1]=='W' else np.minimum(tv['gain_A'],tv['gain_B']))
    return ur,result,pdist

def simultaneous(basic,phase,output):
    """Two-sided joint band across the 34 paired base estimators."""
    assert len(basic)==34
    names=list(basic)
    point=np.array([v[0] for v in basic.values()])
    draws=np.column_stack([v[1] for v in basic.values()])
    sd=draws.std(0,ddof=1)
    dynamic=np.ptp(draws,axis=0)>1e-14
    mx=np.max(abs((draws[:,dynamic]-point[dynamic])/sd[dynamic]),1)
    crit=np.quantile(mx,.95)
    limits={}
    for j,key in enumerate(names):
        k,f,m=key
        structural=not dynamic[j] and point[j]==0 and m in ['gain_A','gain_B']
        l,h=point[j]-crit*sd[j],point[j]+crit*sd[j]
        if structural:
            l=h=0.
        if not dynamic[j] and not structural:
            l=h=np.nan
        limits[key]=(l,h)
        output['joint34'].append(dict(phase=phase,k=k,family=f,metric=m,estimate=point[j],
            sd=sd[j],critical=crit,lo=l,hi=h,status='varying' if dynamic[j] else ('zero_identity' if structural else 'undefined')))
    npz(f'tables/bootstrap_{phase}.npz',draws=draws,names=np.array(names),point=point,max_abs=mx)
    return limits

def pool(phase,k,parts,limits,q,output):
    row=dict(phase=phase,k=k,n=len(q),blocks=q.block.nunique())
    pooled={}
    for name in parts[0]:
        point=np.mean([a[name][0] for a in parts])
        draws=np.mean([a[name][1] for a in parts],0)
        pooled[name]=(point,draws)
        interval(row,name,point,draws)
        if name.startswith('vs_'):
            b=dict(phase=phase,k=k,family='equal',n=len(q),blocks=q.block.nunique(),baseline=name[3:])
            interval(b,'gain',point,draws)
            output['comparisons'].append(b)
    for label,key1,key2 in [('W','P','N'),('U','gain_A','gain_B')]:
        lohi=[]
        for f in FAMILIES:
            bounds=np.minimum(limits[k,f,key1],limits[k,f,key2])
            lohi.append(bounds)
            t=next(r for r in output['family'] if (r['phase'],r['k'],r['family'])==(phase,k,f))
            t[label+'_sim_lo'],t[label+'_sim_hi']=bounds
        row[label+'_sim_lo'],row[label+'_sim_hi']=np.mean(lohi,0)
    row['R_sim_lo'],row['R_sim_hi']=limits[k,'equal','R']
    row['U_over_W']=row['U']/row['W'] if row['W_sim_lo']>.02 else np.nan
    row['constant_blocks']=sum(r['constant_blocks'] for r in output['prediction'] if r['phase']==phase and r['k']==k and r['method']=='GP')
    row['relative_MSE_gain']=1-row['MSE']/row['dev_family_MSE']
    interval(row,'relative_MSE_gain',row['relative_MSE_gain'],1-pooled['MSE'][1]/pooled['dev_family_MSE'][1])
    global0=min(row['a'],row['b'])-row['oracle']
    allspace=np.minimum(pooled['a'][1],pooled['b'][1])-pooled['oracle'][1]
    interval(row,'global_to_oracle',global0,allspace)
    interval(row,'global_to_family',global0-row['W'],allspace-pooled['W'][1])
    assert abs(row['W']-row['U']-row['regret'])<1e-10 and row['U']<=row['W']+1e-10
    assert abs(row['global_to_family']+row['W']-row['global_to_oracle'])<1e-10
    assert np.max(abs(pooled['W'][1]-pooled['U'][1]-pooled['regret'][1]))<1e-10
    output['overall'].append(row)

def analyze(frame):
    out=defaultdict(list)
    for phase in ('dev9',*TEST):
        n=PHASES[phase]
        draw=draw_plan(phase,n)
        shuffle=rng(phase,'shuffle').random((4,SHUFFLES,n,8)).argsort(3)
        pooled={};basic={};distributions={}
        for k in 'PL':
            q=frame[(frame.phase==phase)&(frame.k==k)]
            parts=[]
            for i,f in enumerate(FAMILIES):
                g=q[q.family==f].sort_values(['b','j'])
                u,part,dist=family(g,draw[i],shuffle[i],dict(phase=phase,k=k,family=f),out)
                for name,v in u.items():
                    if name!='R':
                        basic[k,f,name]=v
                parts.append(part)
                distributions[k+'_'+f]=dist
            basic[k,'equal','R']=(np.mean([p['R'][0] for p in parts]),np.mean([p['R'][1] for p in parts],0))
            pooled[k]=(parts,q)
            distributions[k+'_equal']=np.mean([distributions[k+'_'+f] for f in FAMILIES],0)
        limits=simultaneous(basic,phase,out)
        for k in 'PL':
            parts,q=pooled[k]
            pool(phase,k,parts,limits,q,out)
        npz('tables/plans_'+phase+'.npz',draw=draw,shuffle=shuffle.astype('i1'))
        csv('tables/permutation_'+phase+'.csv.gz',distributions)
        print('inference complete',phase,flush=True)
    for path,rows in out.items():
        csv('tables/'+path+'.csv',rows)
    return pd.DataFrame(out['overall'])
