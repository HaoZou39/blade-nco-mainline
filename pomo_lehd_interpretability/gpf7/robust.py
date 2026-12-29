"""Post-lock sensitivities. No new roots, no changes to confirmatory comparisons."""
from .diagnostics import *
from scipy.stats import rankdata
from .exact import dist
def evalprobe(tag,bs):
    for k in 'PL':
        a=val(tag,'edits_'+k);truth=val(tag,'truth')
        q=load(R/tag/f'readouts_{k}.npz')
        for kind,tc,yr in [('E1','endpoint','price'),('S1','edge','short')]:
            mask=(a.kind==kind)&(a.tier=='C1');t=a[mask].iloc[::2][['i','block']].reset_index(drop=True)
            for site in (['D5','D6'] if k=='L' else ['product']):
                for left,right in [(site,'rand_'+site),(site,'strong'),('geo_'+site,'strong')]:
                    for j in [tc,yr,'future','T','gamma','wait']:
                        obs=truth[j].to_numpy()[mask];first=q[left+'__ridge'][mask,labels.index(j)];second=q[right+'__ridge'][mask,labels.index(j)]
                        def d(v):return v[1::2]-v[::2]
                        t['direction']=(d(obs)*d(first)>0).astype(float)-(d(obs)*d(second)>0).astype(float)
                        t['reduced_mae']=abs(d(obs)-d(second))-abs(d(obs)-d(first))
                        for v in ['direction','reduced_mae']:
                            bs.mean('_'.join([kind,left,'vs',right,j,v]),t,v,'difference')
def aggregate(tag):
    raw=val(tag,'behavior')
    f=val(tag,'pairs');p=f[(f.variant=='original')&(f.view=='0')].copy()
    bs=Boot(tag,'posthoc_support',int(val(tag,'swap_index.csv').block.max()+1))
    evalprobe(tag,bs)
    # Exact state geometry and neutral checks on supported roots.
    y=val(tag,'geomcontrast')
    z=f[(f.variant=='neutral')&(f.view=='0')]
    a=y.merge(z[['i','k','kind','delta','loss','both']],on=['i','kind','k'],suffixes=('','_neutral'),how='left')
    a['dh']=abs(a.h_g-a.h)
    a['net']=np.sign(a.h_g-a.h)*(a.delta_g-a.delta_neutral)/a.scale
    a['neutral']=(a.delta_neutral-a.delta)/a.scale
    a['dose']=a.response/a.dh
    a['sameHigh']=(a.h>0)&(a.h_g>0)
    a['third_delta']=np.sign(a.h_g-a.h)*(a.third_g.astype(float)-a.third.astype(float))
    a['disc']=np.sign(a.h_g-a.h)*(a.takeA_g.astype(float)-a.takeB_g.astype(float)-a.takeA.astype(float)+a.takeB.astype(float))
    wr(tag,'geometry',a.groupby(['k','tier','kind','cross']).agg(n=('i','nunique'),neutral_n=('neutral','count'),neutral=('neutral','mean'),theta=('response','mean'),net=('net','mean'),delta_h=('dh','mean'),slope=('dose','mean'),both=('direction','mean'),cost=('cost','mean'),third=('third_delta','mean'),disc=('disc','mean')).reset_index())
    for (k,kind,cross),v in a[a.tier=='C1'].groupby(['k','kind','cross']):
        for v0 in ['net','response','direction','cost','disc','third_delta','dose']:bs.mean(f'{k}_{kind}_{cross}_{v0}',v,v0,'difference')
    # Conditional C1 reaction in bins of incoming angle/return, and response relative to matched M1.
    F=val(tag,'bridge_state');R0=F[F.side==0];A=R0[['i','kind','forward','home','angle','direction','home_side','hull','pre','absolute','rank']].copy()
    B=F[F.side==1][['i','kind','pre']];J=A.merge(B,on=['i','kind'],suffixes=('','_b'));J['costdiff']=abs(J.pre-J.pre_b)
    base=p.merge(J,on=['i','kind']);mat=val(tag,'matches')
    match=mat[(~mat.same)&(mat.control=='M1')][['i','kind','ci']]
    z=base[base.tier=='C1'].merge(match,on=['i','kind']);ref=base[(base.kind=='M1')&(base.tier=='C1')].rename(columns={'i':'ci'})
    z=z.merge(ref,on=['ci','k','block'],suffixes=('','_ref'))
    for (kind,k),s in z.groupby(['kind','k']):
        s=s.copy()
        s['bothgap']=s.both.astype(float)-s.both_ref.astype(float);s['correctgap']=s.correct.astype(float)-s.correct_ref.astype(float);s['excess']=s.loss-s.loss_ref
        cols=['forward','home','direction','angle','home_side','hull','rank','absolute','m','costdiff','advantageA','advantageB','distanceA','distanceB']
        x=np.column_stack([s[c].astype(float)-s[c+'_ref'].astype(float) for c in cols])
        x=x/x.std(0).clip(1.e-6)
        x=np.c_[np.ones(len(x)),x]
        for c in ['bothgap','correctgap','excess']:
            y=np.c_[x,s[c]];H=np.stack([y[s.block==g].T@y[s.block==g] for g in range(bs.b)])
            Q=(bs.w@H.reshape(bs.b,-1)).reshape(-1,y.shape[1],y.shape[1])
            coef=np.linalg.solve(Q[:,:-1,:-1]+np.eye(x.shape[1])*1e-7,Q[:,:-1,-1:])[:,0,0]
            bs.stat(k+'_'+kind+'_adjusted_'+c,coef,len(s),s.block.nunique(),None,1.,'exploratory paired regression')
    wr(tag,'behavior',p.groupby(['k','kind','tier']).agg(n=('i','size'),blocks=('block','nunique'),direction=('correct','mean'),delta=('delta','mean'),median=('delta','median'),flip=('flip','mean'),A=('hitA','mean'),B=('hitB','mean'),B_nn=('takeB','mean'),both=('both','mean'),changed=('change','mean'),third=('third','mean'),loss=('loss','mean'),rankA=('rank_nA','mean'),rankB=('rank_nB','mean'),boundary=('type4','mean')).reset_index())
    wr(tag,'behavior_byfamily',p.groupby(['k','kind','tier','family']).agg(n=('i','size'),direction=('correct','mean'),flip=('flip','mean'),both=('both','mean'),third=('third','mean'),loss=('loss','mean')).reset_index())
    wr(tag,'failure',p.groupby(['k','kind','tier','type']).agg(n=('i','size'),loss=('loss','mean')).reset_index())
    g=val(tag,'d4')
    wr(tag,'d4',g.groupby(['k','kind','tier']).agg(n=('i','size'),stable=('stable','mean'),shift=('shift','mean'),mean_both=('average','mean'),direction=('direction','mean'),best=('low','mean'),worst=('high','mean'),loss=('mean','mean')).reset_index())
    # Common-control imbalance per field. M3 cannot have positive B wait when n must be chosen.
    for (kind,k),g in p[(p.tier=='C1')&p.kind.isin(['E1','S1'])].groupby(['kind','k']):
        z=g.copy();z['departure']=z.hitB.astype(float)
        z['back']=z.hitA.astype(float)
        for v in ['hitB','hitA']:
            q=z[z['hitA' if v=='hitB' else 'hitB']]
            if len(q):bs.mean(k+'_'+kind+'_conditional_'+v,q,v,'probability',len(g))
        for level in [0,1]:
            q=z[z.H==level]
            if len(q):bs.mean(k+'_'+kind+'_H'+str(level),q,'both','probability')
    bs.save()
    ev=[]
    for n,kd in [(5,'E1'),(8,'E1'),(10,'E1'),(12,'E1'),(15,'E1'),(5,'S1'),(8,'S1'),(10,'S1'),(12,'S1'),(15,'S1')]:
        z=p[(p.kind==kd)&(p.m==n)]
        for (k,tier),v in z.groupby(['k','tier']):ev.append(dict(k=k,kind=kd,tier=tier,m=n,n=len(v),loss=v.loss.mean(),direction=v.correct.mean(),both=v.both.mean()))
    wr(tag,'stage_pairs',ev)
def naturalmore(tag):
    q=groups(tag);a=data(tag);out=[]
    # Loss ratios from event-weighted and maternal-root-weighted perspectives.
    for k,z in q.groupby('k'):
        g=a[a.k==k];N=len(g)
        for H,f in z.groupby('H'):
            for group,y in f.groupby('label'):
                out.append(dict(k=k,H=H,label=group,n=len(y),roots=y.i.nunique(),take=y.taken.mean(),hit=y.r.eq(0).mean(),loss=y.rpp.sum()/f.i.nunique()))
    wr(tag,'exclusive',out)
    f=val(tag,'near');s=f.merge(q[['k','i','j','opt','m','H','taken','r','wait']],on=['k','i','j'])
    assert (s.t0[s.complete]==s.wait[s.complete]).all()
    out=[]
    for (k,b4),z in s.groupby(['k','B4']):
        for j,eps in enumerate(EPS):
            complete=z[z.complete];v=complete['t'+str(j)]
            out.append(dict(k=k,B4=b4,eps=eps,n=len(z),complete=len(v),mean=v.mean(),positive=(v>0).mean(),still_taken=complete.loc[v>0,'taken'].mean()))
    wr(tag,'near',out)
    z=val(tag,'two');z['origin']=np.where(z.initial.isin([1,5]),'initial','emergent')
    z['group']=np.select([z['first'].eq(0),z.leave.eq(0)],['departure','entry'],'both')
    for key in ['first','leave','fee','remaining']:z[key]=100*z[key]/z.opt
    wr(tag,'two',z.groupby(['k','group','origin']).agg(n=('i','size'),roots=('i','nunique'),first=('first','mean'),leave=('leave','mean'),price=('fee','mean'),rest=('remaining','mean'),overlap=('overlap','mean')).reset_index())
    f=val(tag,'edges');out=[]
    for key in ['50','100','200','300','nn1','nn3','nn5','nn10','dynamic','norm']:
        for (k,status),v in f[f[key]].groupby(['k','status']):
            out.append(dict(k=k,edge_set=key,status=status,n=len(v),force=v.force.mean(),forbid=v.ban.mean()))
    wr(tag,'edges',out)
    # Alternative cuts and rates of non-additive resource failures.
    out=[]
    for k,z in q.groupby('k'):
        n=z.i.nunique();f=z[(z.fu==0)&(z.fb==0)&(z.joint>0)]
        out.append(dict(k=k,roots=n,joint_only=len(f),weight=(100*f.joint/f.opt).sum()/n,multiple=z.destroyed.gt(1).sum(),any=z.destroyed.gt(0).sum(),waitties=z.wcount.gt(1).sum(),overlap=(z.B4&z.B6).sum(),b4_any=z.B4any.sum(),b4=z.B4.sum(),b4_mult=(z.B4&(z.wcount>1)).sum(),unidentified=(~z.unique).sum()))
    wr(tag,'events',out)
    multi=val(tag,'multi.csv');cols=['one','best8','best25','best100','mean100','bestD','worstD','meanD']
    for c in cols:multi[c]=100*(multi[c]/multi.opt-1)
    wr(tag,'multi',multi.groupby('k')[cols].mean().reset_index())
    y=val(tag,'common')
    wr(tag,'common',y.groupby(['k','src']).agg(n=('i','size'),roots=('i','nunique'),hit=('hit','mean'),rpp=('rpp','mean'),future=('tail','mean'),gap=('gap','mean'),b4=('b4','mean'),b6=('b6','mean')).reset_index())
    for target,name in [('b4','common_B4'),('b6','common_B6')]:
        wr(tag,name,y[y[target]].groupby(['k','src']).agg(n=('i','size'),roots=('i','nunique'),hit=('hit','mean'),take=('take','mean'),rpp=('rpp','mean'),tail=('tail','mean')).reset_index())
    d=[]
    for (k,fam),z in a.groupby(['k','family']):
        for var in ['gap','count','endpoint','zu','pair','internal','zb','order','stepU','stepB','anyB4']:
            x=z[var];d.append(dict(k=k,family=fam,measure=var,roots=len(z),mean=x.mean(),trim=x.clip(x.quantile(.01),x.quantile(.99)).mean(),median=x.median(),zero=(x==0).mean()))
    wr(tag,'stratify',d)
    out=[]
    for k,z in a.groupby('k'):
        for val1 in ['returns','zig','long','intersections','hull','cosine','NU','NB','window']:
            for val2 in ['gap','internal','endpoint','zb','zu']:
                out.append(dict(k=k,feature=val1,target=val2,rho=spearmanr(z[val1],z[val2]).statistic))
    wr(tag,'competitors',out)
if __name__=='__main__':
    for tag in PHASES:
        aggregate(tag);naturalmore(tag);print(tag,'support analyses done',flush=True)
