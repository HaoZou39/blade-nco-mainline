"""Secondary contrasts and robustness. One record per block-resampled endpoint."""
from .base import *
from .bank import configuration
from .primary import blocks,draws
from scipy.stats import norm
def adjusted(p):
    order=np.argsort(p);q=np.zeros(len(order));q[order]=np.minimum(1,np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]);return q
def run(tag):
    dst=R/tag
    families=[];reports=[];balance=[]
    pairs=tab(dst/'behavior.parquet');df=pairs[pairs.view=='0'].copy()
    natural=tab(dst/'steps.parquet');ed=tab(dst/'recipients.parquet');ctrl=tab(dst/'compare.parquet');net=tab(dst/'savings.parquet')
    for pop in ['N','C']:
        if pop=='C' and tag=='novel':continue
        index=blocks(tag,pop);w=draws(tag,pop,index)
        def effect(route,k,name,g,y):
            y=np.asarray(y,float);ok=np.isfinite(y)
            if not ok.any():return
            f=pd.DataFrame(dict(block=g.block.values[ok],i=g.i.values[ok],y=y[ok]))
            sums=f.groupby('block').y.agg(['sum','count']).reindex(index.block,fill_value=0)
            denom=w@sums['count'].values;den=denom>0;est=f.y.mean();sim=(w[den]@sums['sum'].values)/denom[den]
            p=(1+np.count_nonzero(abs(sim-est)>=abs(est)-1.e-13))/(1+len(sim))
            if sim.std()<1.e-13:p=1.
            reports.append(dict(pop=pop,route=route,k=k,name=name,n=len(f),roots=f.i.nunique(),blocks=f.block.nunique(),effect=est,se=sim.std(),lo=np.quantile(sim,.025),hi=np.quantile(sim,.975),p=p,rootwise=f.groupby('i').y.mean().mean()))
        target=df[df.primary & ((df.src=='C') if pop=='C' else (df.src==df.k))]
        views=pairs[pairs.primary & pairs.view.isin(list('01234567')) & ((pairs.src=='C') if pop=='C' else (pairs.src==pairs.k))]
        for kind in (['E1','S1','M1','M2','M3'] if pop=='C' else ['E1','S1','M1']):
            h=target[(target.kind==kind)&(target.tier=='C1')]
            if kind in ('M2','M3'):
                for k in 'LP':
                    g=h[h.k==k]
                    effect('A',k,kind+'_changed',g,g.actionA!=g.actionB)
                    effect('A',k,kind+'_newerror',g,g.hitA&~g.hitB)
                continue
            for k in 'LP':
                g=h[h.k==k]
                if not len(g):continue
                q=g[g.fail]
                for name,t,x in [('A2n',q,q.cls=='A2n'),('A2k',q,q.cls=='A2k'),('third',q,q.third),('third_cost',q[q.third],q[q.third].extra3),('UM',g,g.UM>0),('both',g,g.both),('B_loss',g,g.rB),('commonB',g[g.common],g[g.common].br),('delta',g,g.UM)]:
                    effect('A',k,kind+'_'+name,t,x)
                f=views[(views.k==k)&(views.kind==kind)&(views.tier=='C1')].copy()
                v=f.groupby('pid');z=g.set_index('pid');sd=configuration(tag,k)['sd']
                if len(z):
                    for name,u in [('rchange',v.rB.mean()-z.rB),('stableB',v.br.min()),('neverB',~v.br.max()),('stdev_b',v.b.std(ddof=0)/sd),('stdev_g',v.g.std(ddof=0)/sd),('sign',v.UM.min()>0),('meang',v.g.mean()/sd),('costmax',v.rB.max())]:
                        effect('D',k,kind+'_'+name,z,u.loc[z.index])
                # Each intervention is evaluated on its unchanged recipient, including the initially correct choices.
                y=net[(net.k==k)&(net.kind==kind)&(net.pid.isin(g.pid))&(net.side==1)]
                for arm,aa in y.groupby('arm'):
                    if arm=='noop':continue
                    effect('C',k,kind+'_'+arm+'_gain',aa,aa.reg_save)
                    effect('C',k,kind+'_'+arm+'_tour',aa,aa.full_save)
            if pop=='C':
                m,n=[h[h.k==k].set_index('pid') for k in 'LP'];ids=m.index.intersection(n.index)
                m=m.loc[ids];n=n.loc[ids]
                for name,delta in [('both',m.both.astype(float)-n.both),('r',m.rB-n.rB),('signed',(m.g>0).astype(float)-(n.g>0).astype(float)),('common',(m.br.astype(float)-n.br).where(m.common))]:
                    effect('A','L-P',kind+'_'+name,m,delta)
        if pop=='C':
            match=tab(dst/'matches.parquet')
            for kind in ['E1','S1']:
                h=match[(match.kind==kind)&(match.control=='M1')];effects=[]
                for k in 'LP':
                    d=df[(df.k==k)&(df.src=='C')].set_index('pid')
                    ix=['C%d-%s'%(a,kind) for a in h.i];j=['C%d-M1'%a for a in h.ci]
                    if not ix:continue
                    a=d.loc[ix];b=d.loc[j]
                    effects.append(a.rB.values-b.rB.values)
                    effect('A',k,kind+'_M1_loss',a,effects[-1])
                    effect('A',k,kind+'_M1_success',a,a.both.astype(float).values-b.both.values)
                if len(effects)==2:effect('A','L-P',kind+'_M1_cost_interaction',a,effects[0]-effects[1])
        else:
            for k in 'LP':
                t=natural[natural.k==k];a=t[t.B4]
                for name,cond in [('B4',a),('B5',a[a.B5]),('B7',t[t.B7])]:
                    effect('B',k,name+'_rate',cond,cond.taken);effect('B',k,name+'_r',cond,cond.rpp)
                effect('E',k,'zero_joint',t,t.zero*100/t.opt)
                effect('E',k,'price_interaction',t,t.inter*100/t.opt)
                effect('E',k,'newB4',a,a.fresh)
                e=ed[ed.k==k].set_index('pid')
                for style,c in ctrl[(ctrl.k==k)&(ctrl.src==k)&(ctrl.kind=='E1')].groupby('style'):
                    left=e.loc[c.pid.to_list()];right=e.loc[c.ctrl.to_list()]
                    for x in ['m','dn','dnj','a','density','uv','du','dv','home','prefix','costdelta','TA','TB','advantageA','advantageB','cum','waitB','MA']:
                        u=left[x].astype(float);v=right[x].astype(float);sd=np.sqrt((u.var()+v.var())/2)
                        balance.append(dict(k=k,style=style,x=x,n=len(c),smd=(u.mean()-v.mean())/sd if sd else np.nan))
                z=tab(dst/'common.parquet')
                for src,t in z[z.k==k].groupby('src'):
                    t=t.assign(block=t.i.map(natural.drop_duplicates('i').set_index('i').block))
                    effect('B',k,'common_'+src,t,t.rpp)
                cross=tab(dst/'cross8.parquet');cross=cross[(cross.k==k)&(cross.src!=cross.dst)].copy();cross['block']=cross.i.map(natural.drop_duplicates('i').set_index('i').block)
                for m,b in cross.groupby('m'):effect('D',k,'8x8_'+str(m),b,b.margin)
                multi=tab(dst/'multi.parquet');multi=multi[multi.k==k].copy();multi['block']=multi.i.map(natural.drop_duplicates('i').set_index('i').block)
                for (name,n),b in multi.groupby(['kind','n']):effect('D',k,name+'_best'+str(n),b,b.best)
    result=pd.DataFrame(reports);result['BH']=result.groupby('route').p.transform(lambda s:adjusted(s.values))
    table(dst/'secondary.csv',result);table(dst/'balance.csv',balance)
def mechanism(tag):
    dst=R/tag;out=[];norms=[];donors=[]
    for k in 'LP':
        eps=configuration(tag,k)['sd']*.05
        x=tab(dst/f'edit_{k}.parquet');pr=tab(dst/'quotes.parquet',columns=['pid','side','action','reg'])
        x=x.merge(pr,on=['pid','side','action'],validate='many_to_one')
        info=tab(dst/'recipients.parquet');info=info[(info.k==k)&info.primary].set_index('pid')
        a,b=[x[(x.side==h)&x.pid.isin(info.index)].set_index(['pid','arm']) for h in [0,1]]
        assert a.index.is_unique and b.index.is_unique
        u=a[['M','action','reg','dose','hidden','rms']].join(b[['M','action','reg','dose','hidden','rms']],lsuffix='A',rsuffix='B').reset_index()
        u=u.join(info[['block','kind','src','n','j','opt','b','g','ar','br','rA','rB','support','i','tier']],on='pid')
        u['db']=(u.MA+u.MB)/2-u.b;u['dg']=(u.MA-u.MB)/2-u.g;u['gainA']=u.rA-u.regA*100/u.opt;u['gainB']=u.rB-u.regB*100/u.opt
        u['both']=(u.actionA==u.n)&(u.actionB==u.j);u['A']=u.actionA==u.n;u['B']=u.actionB==u.j
        u['repair']=(~u.br)&u.B;u['damage']=u.br&(~u.B)
        u['pop']=np.where(u.src=='C','challenge',np.where(u.src==k,'natural','other'))
        for (pop,kind,arm),g in u[u.tier=='C1'].groupby(['pop','kind','arm']):
            rec=dict(k=k,pop=pop,kind=kind,arm=arm,n=len(g),blocks=g.block.nunique(),equiv=eps)
            for col in ['db','dg','A','B','both','gainA','gainB','repair','damage','doseA','doseB','hiddenA','hiddenB','rmsA','rmsB']:
                rec[col]=g[col].mean()
            for col in ['db','dg']:
                z=g[col];mu=z.mean();d=(z-mu).groupby(g.block).sum();ng=len(d)
                se=np.sqrt(np.sum(d*d)*ng/(ng-1))/len(g) if ng>1 else np.nan
                rec[col+'95']=mu+1.96*se;rec[col+'05']=mu-1.96*se
                rec[col+'_tost']=max(norm.sf((eps-mu)/se),norm.sf((eps+mu)/se)) if se>0 else np.nan
            out.append(rec)
        for arm,control,key in [('amplify','ordinary','dose'),('e0_l0','m1_e0_l0','dose'),('amplify','rms_aug','rms'),('e0_l0','rms_flat','rms')]:
            a=u[u.arm==arm].set_index('pid');b=u[u.arm==control].set_index('pid');c=a.index.intersection(b.index)
            for side in 'AB':
                y=a.loc[c,key+side];x=b.loc[c,key+side];good=abs(x-y)<=.1*y
                norms.append(dict(k=k,arm=arm,control=control,side=side,n=len(a),paired=len(c),success=good.sum(),zero=(y<1e-8).sum(),mean=y.mean(),control_mean=x.mean()))
        c=info[info.eligible]
        if len(c):
            maxuses=c.groupby(['block','donor_id']).size().max();assert maxuses<=3
            p=u[(u.arm.isin(['ordinary','amplify','aug_alternate']))&u.pid.isin(c.index)].pivot(index='pid',columns='arm',values='gainB')
            y=p.amplify-p.ordinary;sd=(y-y.mean()).groupby(c.donor_id).sum()
            donors.append(dict(k=k,n=len(y),n_unique=len(sd),maximum=maxuses,cluster_se=np.linalg.norm(sd)/len(y),effect=y.mean(),alternate=(p.amplify-p.aug_alternate).mean() if 'aug_alternate' in p else np.nan,
                collinear=(c.cos.abs()>=.999).mean(),pcos=c.project_cos.mean(),q99=c.q99.mean(),capped=(c.factor<1).mean()))
    table(dst/'mechanism.csv',out);table(dst/'match_dose.csv',norms);table(dst/'donors_check.csv',donors)
if __name__=='__main__':run(sys.argv[1]);mechanism(sys.argv[1])
