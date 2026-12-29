"""H01-H12. Point estimates are pooled ratios of sums. Inference is paired over generation blocks."""
from .base import *
from scipy.stats import norm
from .panels import PLANS
from .challenge import DESIGNS
from .bank import configuration
from collections import defaultdict
def components(tag):
    root=R/tag;df=tab(root/'behavior.parquet');z=df[(df.src=='C')&(df.kind=='E1')&(df.tier=='C1')]
    s=tab(root/'steps.parquet');r=tab(root/'roots.parquet')
    y=tab(root/'recipients.parquet');e=tab(root/'primary_arms.parquet')
    v=tab(root/'savings.parquet');c=tab(root/'compare.parquet')
    rows=[]
    def add(j,k,arm,data,x,den=1,offset=0.,active=None):
        xx=data[['i','block','family']].copy()
        xx['num']=np.asarray(x,dtype=float);xx['den']=np.asarray(den,dtype=float)
        xx['active']=xx.den>0 if active is None else np.asarray(active,dtype=bool)
        xx['opt']=data.opt.values;xx['offset']=offset
        xx['pid']=data.pid.values if 'pid' in data else [str(i) for i in data.i]
        xx['arm']=arm;xx['hyp']=j;xx['k']=k
        rows.append(xx)
    for a,k in enumerate('LP'):
        q=z[(z.k==k)&(z.view=='0')&z.fail]
        add(1+a,k,'A2n-A1',q,q.rB*np.where(q.cls=='A2n',1,np.where(q.cls=='A1',-1,0)),q.rB)
        view=z[(z.k==k)&z.view.isin(list('01234567'))].copy()
        assert (view.groupby('pid').size()==8).all()
        u=view[view.view=='0'].copy().set_index('pid',drop=False);b=view.groupby('pid')
        u['normed']=(abs(b.g.mean())-b.b.std(ddof=0))/configuration(tag,k)['sd']
        add(9+a,k,'response-orientation',u,u.normed)
        p=s[(s.k==k)&s.B5];a2=df[(df.k==k)&(df.src==k)&df.primary&(df.kind=='E1')&(df.tier=='C1')&(df.view=='0')&(df.cls=='A2n')]
        assert not a2.duplicated(['i','step']).any()
        b5=p.set_index(['i','j']);ix=pd.MultiIndex.from_frame(a2[['i','step']]);assert np.array_equal(b5.loc[ix,'r'].to_numpy(),a2.regB.to_numpy())
        rg=r[r.k==k].copy();rg['den']=rg.i.map(p.groupby('i').rpp.sum()).fillna(0)
        rg['known']=rg.i.map(a2.groupby('i').rB.sum()).fillna(0)
        add(3+a,k,'A2n/B5',rg,rg.known,rg.den,-.10)
        recv=y[(y.k==k)&y.eligible].copy().set_index('pid',drop=False)
        assert not recv.duplicated(['i','step']).any()
        arms=e[e.k==k].pivot(index='pid',columns=['side','arm'],values='reg')
        for arm in ['noop','ordinary','amplify','e0_l0','m1_e0_l0']:assert arms.loc[recv.index,(1,arm)].notna().all()
        def cost(arm,side,group=recv):return arms.loc[group.index,(side,arm)]*100/group.opt
        for arm in ['noop','ordinary']:add(5+a,k,arm,recv,cost(arm,1)-cost('amplify',1))
        noninfer=(cost('amplify',0)==0).astype(float)-(cost('noop',0)==0).astype(float)
        add(5+a,k,'A_noninferior',recv,noninfer,offset=.02)
        matches=c[(c.k==k)&(c.src==k)&(c.kind=='E1')&(c['style']=='task')].set_index('pid')
        rec=recv.loc[recv.index.intersection(matches.index)]
        ordinary=y[y.k==k].set_index('pid',drop=False).loc[matches.loc[rec.index,'ctrl'].values]
        assert np.array_equal(rec.block.values,ordinary.block.values)
        def impact(group,arm):
            return np.mean([np.asarray(cost('e0_l0',q,group))-np.asarray(cost(arm,q,group)) for q in [0,1]],axis=0)
        add(7+a,k,'role_interaction',rec,impact(rec,'m1_e0_l0')-impact(ordinary,'m1_e0_l0'))
        add(7+a,k,'erasure_damage',rec,impact(rec,'noop'))
        u=v[(v.k==k)&v.trigger&(v.side==1)].pivot(index='i',columns='arm',values='full')
        assert len(u)==recv.i.nunique()
        for arm in ['ordinary','noop']:
            if u.empty:delta=np.zeros(len(rg))
            else:
                assert u[[arm,'amplify']].notna().all().all()
                delta=rg.i.map(u[arm]-u.amplify).fillna(0).values*100/rg.opt
            add(11+a,k,arm,rg,delta,active=rg.i.isin(u.index))
    return pd.concat(rows,ignore_index=True)
def blocks(tag,source):
    if source=='C':
        d=tab(R/tag/'swap_index.csv')[['block','family']].drop_duplicates()
    else:d=tab(R/tag/'roots.parquet')[['block','family']].drop_duplicates()
    assert d.block.is_unique;return d.sort_values('block').reset_index(drop=True)
def draws(tag,source,b,n=10000):
    G=rng(tag,source,'multinomial');w=np.zeros((n,len(b)),int)
    for _,z in b.groupby('family'):
        w[:,z.index]=G.multinomial(len(z),np.full(len(z),1/len(z)),size=n)
    return w
def holm(p):
    seq=np.argsort(p);a=np.zeros(len(p));a[seq]=np.minimum(1,np.maximum.accumulate(p[seq]*(len(p)-np.arange(len(p)))));return a
def estimate(tag,f):
    root=R/tag;rows=[];extra=[];samples={};clusters=[];out=[];power=[]
    for source in 'CN':
        b=blocks(tag,source);w=draws(tag,source,b);samples[source]=w.astype('i2')
        table(root/f'block_index_{source}.csv',b)
        for h in ([1,2,9,10] if source=='C' else [3,4,5,6,7,8,11,12]):
            group=f[f.hyp==h];signed=h in (1,2,9,10)
            seen=[]
            arm_names={1:['A2n-A1'],3:['A2n/B5'],5:['noop','ordinary','A_noninferior'],7:['role_interaction','erasure_damage'],9:['response-orientation'],11:['ordinary','noop']}[h if h%2 else h-1]
            for key in arm_names:
                g=group[group.arm==key]
                z=g.groupby('block')[['num','den']].sum().reindex(b.block,fill_value=0)
                x=z.num.to_numpy();d=z.den.to_numpy();off={3:-.10,4:-.10}.get(h,.02 if key=='A_noninferior' else 0.)
                mask=d>0;active=g[g.active];r0=g.groupby('i')[['num','den']].sum()
                nroot=active.i.nunique();pos=(r0.den>0).sum();nonzero=(r0.num.abs()>1e-12).sum()
                nzblk=(abs(x)>1e-12).sum();nb=active.block.nunique()
                for j in range(len(b)):
                    clusters.append(dict(hyp=h,arm=key,block=b.block[j],family=b.family[j],num=x[j],den=d[j]))
                if d.sum()==0:
                    rows.append(dict(hyp=h,k='L' if h%2 else 'P',arm=key,roots=nroot,blocks=nb,positive=pos,n=len(g),nonzero=nonzero,status='UNSUPPORTED',p=np.nan))
                    seen.append(np.nan);continue
                numerator=w@x;den=w@d;valid=den>0
                theta=x.sum()/d.sum()+off;sample=numerator[valid]/den[valid]+off;err=sample-theta
                samples[str(h)+key]=np.where(valid,numerator/np.maximum(den,1.e-15)+off,np.nan)
                p=(1+np.count_nonzero((abs(err)>=abs(theta)-1.e-13) if signed else (err>=theta-1.e-13)))/(1+len(err))
                se=sample.std(ddof=1)
                if se<1.e-14:p=1.
                status='ESTIMABLE'
                if nb<12 or nroot<80 or (h<=4 and (pos<30 or valid.mean()<.95)):status='UNSUPPORTED'
                elif (h not in (1,2,3,4,9,10) and (nonzero<30 or nzblk<8)) or se<1e-14:status='LIMITED'
                lo,hi=np.quantile(sample,[.025,.975])
                leave=(d.sum()-d)>0;loo=(x.sum()-x[leave])/(d.sum()-d[leave])+off
                resid=x-(theta-off)*d
                for _,v0 in b.groupby('family'):resid[v0.index]-=resid[v0.index].mean()
                wild=(rng(tag,h,key,'wild').choice([-1,1],size=w.shape)@resid)/d.sum()
                alt=(1+(abs(wild)>=abs(theta)-1e-13).sum())/(len(wild)+1)
                raw=(g.num*g.opt/100).sum()/((g.den*g.opt/100).sum() if h<=4 else g.den.sum())+off if key!='A_noninferior' and h not in (9,10) else theta
                rows.append(dict(hyp=h,k='L' if h%2 else 'P',arm=key,n=len(g),roots=nroot,blocks=nb,positive=pos,nonzero=nonzero,nzblocks=nzblk,den=d.sum(),theta=theta,lo=lo,hi=hi,p=p,se=se,wild2=alt,offset=off,raw=raw,
                    zero_share=1-nonzero/max(1,len(r0)),effective=valid.mean(),block_equal=np.mean(x[mask]/d[mask])+off,loo_min=min(loo,default=np.nan),loo_max=max(loo,default=np.nan),status=status))
                seen.append(p)
                power.append(dict(hyp=h,arm=key,sd=se,quantile80=(norm.ppf(1-.05/12/(2 if signed else 1))+norm.ppf(.80))*se if se>1.e-14 else np.nan,roots=nroot,blocks=nb))
                for family,sub in g.groupby('family'):
                    if sub.den.sum()>0:extra.append(dict(hyp=h,arm=key,family=family,value=sub.num.sum()/sub.den.sum()+off,n=sub.i.nunique()))
            out.append(dict(hyp=h,p_joint=max(seen) if np.isfinite(seen).all() else np.nan))
    results=pd.DataFrame(out).sort_values('hyp');results['holm']=holm(results.p_joint.fillna(1).to_numpy())
    results.loc[results.p_joint.isna(),'holm']=np.nan
    result=pd.DataFrame(rows).merge(results,on='hyp').sort_values('hyp')
    return result,clusters,samples,extra,power
def main(tag):
    root=R/tag;f=components(tag)
    table(root/'contributions.parquet',f)
    stats,clusters,samples,extra,power=estimate(tag,f)
    pt=root/'bootstrap';table(pt/'main.csv',stats);table(pt/'blocks.csv',clusters);npz(pt/'samples.npz',**samples);table(pt/'family.csv',extra);table(pt/'mde.csv',power)
    print('estimated',tag,len(stats))
if __name__=='__main__':main(sys.argv[1])
