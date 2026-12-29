"""Tail sensitivity, uncertainty bounds, common-support diagnostics and independent donor reuse."""
from .base import *
from .primary import blocks,draws
from .bank import configuration
from scipy.stats import norm
from collections import Counter
from .jobs import output
def frac(x,y):return x/y if y>1e-12 else np.nan
def flow(tag):
    dst=R/tag;q=tab(dst/'steps.parquet');f=tab(dst/'behavior.parquet')
    y=f[(f.view=='0')&f.primary&(f.src==f.k)&f.tier.eq('C1')];t=tab(dst/'anchors.parquet')
    recipients=tab(dst/'recipients.parquet');r=tab(dst/'roots.parquet');out=[];eff=[];intervals=[];sensitivity=[];over=[]
    for k in 'LP':
        g=q[q.k==k].copy();a=y[(y.k==k)&(y.kind=='E1')].rename(columns={'step':'j','j':'rival'})
        z=t[(t.k==k)&t.role.eq('E1')]
        g=g.merge(z[['i','j','same','pool','attempts','exhaustive','ever','main','T0','stage']],how='left',on=['i','j','stage'],validate='one_to_one')
        g=g.merge(a[['i','j','pid','cls','ar','br','fail','extra3','third','common','new','zero','wide','clip']].rename(columns={'zero':'strictzero'}),how='left',on=['i','j'],validate='one_to_one')
        g=g.merge(recipients[recipients.k==k][['pid','eligible','trigger']],on='pid',how='left',validate='many_to_one')
        assert g.pid.notna().sum()==len(a)
        b5=g.B5;pay=g.rpp.sum();cost=g[b5].rpp.sum();aa=g.cls.eq('A2n');lower=g[aa].rpp.sum();dropped=g[b5&g.pid.isna()].rpp.sum()
        exact_no=g[b5&(g.exhaustive==True)&g.pid.isna()&(g.m>=5)&(g.j>=3)&(g.same==True)].rpp.sum()
        assert 0<=lower<=cost+.00001
        subset=g[g.pid.notna()];fail=g[g.fail==True]
        subsets={'all':np.ones(len(g),bool),'B4':g.B4,'B5':b5,'unique':b5&(g.nopt==1),'same':b5&(g.same==True),'finite':b5&(g.same==True)&g.T0.notna(),'attempt':b5&(g.attempts>0),'exhausted_no_match':b5&(g.exhaustive==True)&g.pid.isna(),'any_hit':b5&(g.ever==True),'identified':g.pid.notna(),'A_correct':g.ar==True,'A_correct_B_wrong':g.fail==True,'supported':g.eligible==True,'trigger':g.trigger==True,'B7':g.B7,'S1':pd.MultiIndex.from_frame(g[['i','j']]).isin(pd.MultiIndex.from_frame(y[(y.k==k)&y.kind.eq('S1')][['i','step']])),'nonNN':g.nonnn>0,'multisolution':b5&(g.nopt>1)}
        for name,m in subsets.items():
            for stage in [-1,*range(8)]:
                v=g[m&((g.stage==stage) if stage>=0 else True)]
                out.append(dict(k=k,name=name,stage=stage,n=len(v),roots=v.i.nunique(),blocks=v.block.nunique(),errors=(v.r>0).sum(),positive_roots=v[v.r>0].i.nunique(),loss=v.rpp.sum(),mean_pp=v.rpp.sum()/g.i.nunique(),share=frac(v.rpp.sum(),pay),target_share=frac(v.rpp.sum(),cost),A2n=v[v.cls=='A2n'].rpp.sum()))
        for name,row in subset.groupby('cls'):
            graph=row.groupby('i').rpp.sum().reindex(g.i.unique(),fill_value=0);gap=r[r.k==k].set_index('i').gap
            eff.append(dict(k=k,cls=name,n=len(row),roots=row.i.nunique(),events=row.rpp.sum(),mean=graph.mean(),root_fraction=(graph/gap).replace([np.inf,-np.inf],np.nan).mean(),
                share_fail=frac(row.rpp.sum(),fail.rpp.sum()),share_all=frac(row.rpp.sum(),pay),share_b5=frac(row.rpp.sum(),cost),
                first=row.sort_values('j').drop_duplicates('i').rpp.sum(),trim=row.nsmallest(int(np.floor(.99*len(row))),'rpp').rpp.sum()))
        for name,den in [('B5',cost),('Gap',pay)]:
            intervals.append(dict(k=k,denom=name,allroots=g.i.nunique(),eligible=subset.i.nunique(),total=den,A2n=lower,unknown=dropped,proved_absent=exact_no,low=frac(lower,den),upper=frac(lower+dropped,den),narrow=frac(lower+dropped-exact_no,den)))
        for name in ['cls','wide','clip','strictzero']:
            for threshold in (0,.001,.005,.01,.05,.1):
                h=g[g.rpp>threshold];v=h[h[name]=='A2n']
                sensitivity.append(dict(k=k,definition=name,epsilon=threshold,n=len(v),shareB5=frac(v.rpp.sum(),h[h.B5].rpp.sum()),gap=frac(v.rpp.sum(),h.rpp.sum())))
        g0=g[g.B4&g.taken];h0=g[g.leave];enter=g[g.entry];cases=g[g.entry&g.r.eq(0)]
        leave=g.set_index(['i','j']).rpp
        def follows(df):
            return sum(leave.get((i,j+1),0) for i,j in zip(df.i,df.j))
        over.append(dict(k=k,n=len(g0),same=(~g0.crossnext).sum(),cross=g0.crossnext.sum(),enter=g0.rpp.sum(),same_loss=g0[~g0.crossnext].rpp.sum(),cross_loss=g0[g0.crossnext].rpp.sum(),
            two_all=len(enter),free=len(cases),free_leave=follows(cases),all_leave=follows(enter),union=g[g.inside].rpp.sum(),overlap=g[g.entry&g.leave].rpp.sum()))
    for key,v in [('flow',out),('coverage_cost',eff),('unknown',intervals),('sensitivity',sensitivity),('enter',over)]:table(dst/(key+'.csv'),v)
def events(tag):
    dst=R/tag;f=tab(dst/'behavior.parquet');q=f[f.view=='0'].copy()
    g=q[q.primary].copy();g['pop']=np.where(g.src=='C','challenge',np.where(g.src==g.k,'natural','exchange'))
    stable=g[g.kind.isin(['M2','M3'])].copy()
    stable['changed']=stable.actionA!=stable.actionB
    stable['erratic']=stable.hitA&~stable.hitB
    table(dst/'stable.csv',stable.groupby(['pop','src','k','kind','tier']).agg(n=('i','size'),roots=('i','nunique'),accuracy_A=('hitA','mean'),accuracy_B=('hitB','mean'),changed=('changed','mean'),new_error=('erratic','mean'),cost=('rB','mean')).reset_index())
    g=g[~g.kind.isin(['M2','M3'])]
    rows=[];top=[];st=[];direction=[];profiles=[]
    for (pop,k,kind,tier),d in g.groupby(['pop','k','kind','tier']):
        keys=dict(pop=pop,k=k,kind=kind,tier=tier)
        for den,h in [('all',d),('A',d[d.ar]),('common',d[d.common]),('fail',d[d.fail]),('common_fail',d[d.common&d.fail])]:
            for typ in ['A0','A1','A2n','A2k','A3','A4','AT']:
                t=h[h.cls==typ]
                rows.append(dict(**keys,den=den,cls=typ,n=len(t),denominator=len(h),parents=h.i.nunique(),blocks=h.block.nunique(),share=frac(len(t),len(h)),A=h.ar.mean(),B=h.br.mean(),both=h.both.mean(),update=(h.UM>0).mean(),flip=h.flip.mean(),ties=int((t.tiedA|t.tiedB).sum()),third=t.third.sum(),mean=t.rB.mean(),median=t.rB.median(),sumcost=t.rB.sum(),cost_share=frac(t.rB.sum(),h.rB.sum()),unconditional=frac(t.rB.sum(),len(h)),A0_correct=t.br.sum()))
            if den not in ('fail','common_fail'):continue
            groups=[('third',h.third),('remote',h.new),('common',h.third&~h.new),('rank2_5',h.third&h.prior.between(2,5)),('rank6plus',h.third&(h.prior>5)),('cheaper',h.third&(h.extra3<0)),('cross',h.third&h.crossB),('endpoint',h.third&h.endpointB),('A1',h.cls.eq('A1')),('A2n',h.cls.eq('A2n'))]
            for attr,mask in groups:
                x=h[mask];n=len(x)
                top.append(dict(**keys,den=den,group=attr,n=n,denom=len(h),loss=x.rB.sum(),share=frac(x.rB.sum(),h.rB.sum()),extra=x.extra3.sum(),more=(x.extra3>0).sum(),less=(x.extra3<0).sum(),
                    tail1=frac(x.nlargest(int(np.ceil(n*.01)),'rB').rB.sum(),x.rB.sum()),tail5=frac(x.nlargest(int(np.ceil(n*.05)),'rB').rB.sum(),x.rB.sum())))
        for stage,t in d.groupby('stage'):st.append(dict(**keys,stage=stage,n=len(t),roots=t.i.nunique(),B=t.br.mean(),A=t.ar.mean(),fail=t.fail.sum(),A2n=(t.cls=='A2n').sum(),loss=t.rB.sum(),loss2=t[t.cls=='A2n'].rB.sum()))
        profiles.append(dict(**keys,n=len(d),**{key:d[key].mean() for key in ['m','a','dn','density','costdelta','cum','TA','TB','priceB','advantageB','waitB','pA','pB','b','g','slack']}))
    for (k,kind),a in g[(g.src=='C')&(g.tier=='C1')].groupby(['k','kind']):
        x=f[(f.k==k)&f.pid.isin(a.pid)&f.view.isin(list('01234567'))]
        y=x.groupby('pid');base=x[x.view=='0'].set_index('pid')
        d=x.join(base[['actionA','actionB','cls','MA','MB','rB']],on='pid',rsuffix='0');d=d[d.view!='0']
        direction.append(dict(k=k,kind=kind,n=len(base),always=y.br.min().mean(),never=(~y.br.max()).mean(),change=(d.actionB!=d.actionB0).mean(),more_cost=(d.rB-d.rB0).mean(),stable=(y.actionB.nunique()==1).mean(),g=y.g.mean().mean(),b_sd=y.b.std(ddof=0).mean(),
            g_sd=y.g.std(ddof=0).mean(),A2nA4=(d[d.cls0=='A2n'].cls=='A4').mean(),A4A2n=(d[d.cls0=='A4'].cls=='A2n').mean(),
            small_change=int(((abs(d.MB-d.MB0)<1.e-5)&(d.actionB0!=d.actionB)).sum())))
    alt=q[(q.src==q.k)&q.kind.isin(['E1','S1'])&q.comp&q.tier.eq('C1')]
    z=alt.groupby(['i','src','step','role','kind']).agg(n=('pid','size'),agreement=('cls','nunique'),avg=('UM','mean'),lo=('UM','min'),hi=('UM','max'),a2n=('cls',lambda s:(s=='A2n').mean())).reset_index()
    table(dst/'multiple.csv',z)
    for key,data in [('classes',rows),('third',top),('stages',st),('profile',profiles),('direction',direction)]:table(dst/(key+'.csv'),data)
def trajectories(tag):
    root=R/tag;y=tab(root/'savings.parquet');out=[];r=tab(root/'roots.parquet')
    for k in 'LP':
        base=r[r.k==k];pop=y[(y.k==k)&y.eligible]
        for t,df in [('events',pop),('first',pop[pop.trigger])]:
            for (h,arm),g in df.groupby(['side','arm']):
                out.append(dict(k=k,pop=t,side=h,arm=arm,n=len(g),roots=g.i.nunique(),repair=g.repair.sum(),damage=g.harm.sum(),changed=g.change.sum(),unchanged=(~g.change).sum(),still_better=((g.reg>0)&(g.reg<g.reg0)).sum(),still_worse=((g.reg0>0)&(g.reg>g.reg0)).sum(),equal=(g.reg==g.reg0).sum(),
                    save=g.reg_save.mean(),later=g.tail_save.mean(),total=g.full_save.mean(),per_graph=g.full_save.sum()/len(base) if t=='first' else np.nan))
    table(root/'repairs.csv',out)
    cc=tab(root/'continuations.parquet');h=tab(root/'behavior.parquet');h=h[(h.view=='0')&h.primary&h.fail]
    output0=[]
    for k0 in 'LP':
        data=cc[(cc.k==k0)&(cc.side==1)]
        y=h.merge(data,on='pid',suffixes=('','_cont'))
        for act,col in [('NN','n'),('optimal','j'),('competitor','thirdB'),('actual','actionB')]:
            v=y[y.action==y[col]].copy();v['src0']=np.where(v.src=='C','C',np.where(v.src==v.k,'native','exchange'))
            v['full_pp']=100*(v.full-v.VB)/v.opt;v['extra_pp']=100*v['tail']/v.opt
            for (src,k,kind,tier),g in v.groupby(['src0','k','kind','tier']):
                output0.append(dict(src=src,k=k,kind=kind,tier=tier,follow=k0,arm=act,n=len(g),full=g.full_pp.mean(),later=g.extra_pp.mean()))
    table(root/'forced.csv',output0)
if __name__=='__main__':
    tag=sys.argv[1];flow(tag);events(tag);trajectories(tag)
