"""Root-weighted contrasts and paired cluster resampling. Positive values favour H1-5/7/8."""
from .base import *
from scipy.stats import t as student
from scipy.special import ndtri
from itertools import permutations
DRAWS=10000
def helm(p):
    p=np.asarray(p);q=np.ones(len(p));ix=np.argsort(p)
    q[ix]=np.minimum(1,np.maximum.accumulate(p[ix]*np.arange(len(p),0,-1)));return q
class Boot:
    def __init__(self,tag,kind,blocks):
        self.tag=tag;self.kind=kind;self.b=int(blocks);self.results=[];self.samples={};self.loo=[];self.perblock=[]
        g=rng('block10000',tag,kind)
        self.w=np.vstack([np.ones(self.b),g.multinomial(self.b,[1/self.b]*self.b,size=DRAWS),np.ones((self.b,self.b))-np.eye(self.b)])
    def stat(self,key,v,n,b,zero,support,scale='pp',primary=False,positive=True):
        v=np.array(v);point=v[0];dist=v[1:1+DRAWS];loo=v[1+DRAWS:]
        obs=dist[np.isfinite(dist)];stat=dict(phase=self.tag,panel=self.kind,key=key,estimate=point,n=n,blocks=b,zero=zero,support=support,unit=scale,draws=len(obs))
        enough=n>=32 and b>=8 and support>=.5 and len(obs)>=.99*DRAWS
        if len(obs) and np.isfinite(point):
            lo,hi=np.quantile(obs,[.025,.975]);sd=np.std(obs,ddof=1)
            p=(1+(np.abs(obs-point)>=abs(point)).sum())/(1+len(obs))
            stderr=np.sqrt((self.b-1)/self.b*np.nansum((loo-np.nanmean(loo))**2))
            pfinite=2*student.sf(abs(point)/stderr,max(1,b-1)) if stderr>0 else 1.
            stat.update(low=lo,high=hi,sd=sd,p=p,finite_p=pfinite,jackse=stderr,loo_min=np.nanmin(loo),loo_max=np.nanmax(loo),
                status='unsupported' if not enough else 'degenerate' if sd<1.e-12 else 'opposite' if hi<0 and positive else 'direction' if lo>0 or hi<0 else 'uncertain')
            self.loo.extend(dict(key=key,omit=i,estimate=vv) for i,vv in enumerate(loo))
        else:stat.update(status='unidentified',p=1.)
        self.samples[key]=v;self.results.append(stat)
        return v
    def mean(self,key,f,value,unit='pp',total=None,weight=None):
        ok=f[np.isfinite(f[value].astype(float))]
        blocks=ok.block.to_numpy(int);y=ok[value].to_numpy(float)
        w=np.ones(len(y)) if weight is None else ok[weight].to_numpy(float)
        n=ok.i.nunique();tot=total if total is not None else f.i.nunique()
        num=np.bincount(blocks,y*w,minlength=self.b);den=np.bincount(blocks,w,minlength=self.b)
        with np.errstate(invalid='ignore',divide='ignore'):
            v=(self.w@num)/(self.w@den)
        self.perblock.extend(dict(key=key,block=i,n=den[i],estimate=num[i]/den[i]) for i in range(self.b) if den[i])
        return self.stat(key,v,n,np.count_nonzero(den),np.mean(y==0) if n else None,n/max(1,tot),unit)
    def slope(self,key,f,col,ys,unit='pp / SD',scale=None):
        # Within-block slopes with a common sample across components.
        h=f.dropna(subset=[col,*ys]);g=h.groupby('block')
        x=h[col].to_numpy('d');sd=x.std() if scale is None else scale
        x=(x-g[col].transform('mean').to_numpy())/max(1e-10,sd)
        h0=h.block.to_numpy(int);den=np.bincount(h0,x*x,minlength=self.b)
        ret={}
        for y in ys:
            num=np.bincount(h0,x*h[y].to_numpy(),minlength=self.b)
            with np.errstate(invalid='ignore',divide='ignore'):v=(self.w@num)/(self.w@den)
            self.perblock.extend(dict(key=key+y,block=i,n=den[i],estimate=num[i]/den[i]) for i in range(self.b) if den[i]>1e-12)
            ret[y]=self.stat(key+y,v,len(h),np.count_nonzero(den>1e-12),h[y].eq(0).mean(),len(h)/max(1,len(f)),unit)
        return ret
    def save(self):
        dst=R/self.tag
        table(dst/(self.kind+'_stats.csv'),self.results);npz(dst/(self.kind+'_draws.npz'),**self.samples)
        table(dst/(self.kind+'_loo.parquet'),self.loo);table(dst/(self.kind+'_byblock.parquet'),self.perblock)
def data(tag):
    m=meta(tag);d=tab(R/tag/'roots.parquet');d=d.merge(m.drop(columns='block').rename(columns={'blockno':'block'}),on='i',validate='many_to_one',suffixes=('','_g'))
    return d
def groups(tag):
    s=tab(R/tag/'steps.parquet')
    h=meta(tag)[['i','blockno','family','H','h','G','ratio']].rename(columns={'blockno':'block'})
    return s.merge(h,on='i',validate='many_to_one')
def bsample(s):
    u=s[(s.B1|s.B4)&s.unique&s.nn_same&(s.m>=2)].copy()
    u['now']=u.B1.astype('d')
    u['interaction']=u.now*u.H
    u['stage']=u.m//10
    return u
def h3raw(b,s,k,levels):
    # Event linear probability model, high vs low discrimination. Cluster FE by within-block centering.
    cov=['H','now','interaction']
    sets=[[],['stage','m'],['nnlen','d2','rel','density','start','home','x','y','sx','sy','radius'],['nopt','rnnpp'],['wait','wf','pricepp'],['prev','newcum','fresh'],['confidence','margin','pnn']]
    u=bsample(s);u['rnnpp']=np.where(u.B4,u.rnn*100/u.opt,0.);u['pricepp']=np.where(u.B4,u.price*100/u.opt,0.)
    for level in range(levels):
        cov+=sets[level]
        g=u.dropna(subset=cov).copy();group=g.groupby('block')
        h=g[cov].astype(float)
        if level>0:
            h=h.drop(columns='stage').join(pd.get_dummies(g.stage,prefix='stage',dtype='d',drop_first=True))
        h['taken']=g.taken.astype('d')
        norms=h.std().clip(lower=1.e-7);norms[['H','now','interaction','taken']]=1
        v=h/norms
        if level==0:
            v=v-v.mean()
            v['intercept']=1.;v=v[[col for col in v.columns if col!='taken']+['taken']]
        else:v=v-v.groupby(g.block).transform('mean')
        z=np.zeros((b.b,v.shape[1],v.shape[1]))
        for ix,ind in group.indices.items():
            q=v.to_numpy()[ind];z[ix]=q.T@q
        G=(b.w@z.reshape(b.b,-1)).reshape(-1,z.shape[1],z.shape[2])
        beta=np.linalg.solve(G[:,:-1,:-1]+np.eye(G.shape[1]-1)*1.e-8,G[:,:-1,-1:])
        result=-100*beta[:,2,0]
        label='H3' if k=='L' and level==2 else f'{k}_M{level}'
        b.stat(label,result,g.i.nunique(),g.block.nunique(),g.taken.eq(0).mean(),g.i.nunique()/u.i.nunique(),'percentage points')
def natural(tag):
    a=data(tag);s=groups(tag);b=Boot(tag,'natural',a.block.max()+1)
    results=[]
    for k in 'LP':
        g=a[a.k==k].copy();g['netu']=g.zu-g.nullu;g['netb']=g.zb-g.nullb
        parts=['count','zu','extraU','pair','zb','extraB']
        for val in ['gap',*parts,'endpoint','internal','connection','allocation','order','stepU','stepB','residual','anyB4','anyB5','anyB6','anyB7','oldB4','newB4','overlapped','broken','enter','leave','window','nullu','nullb','netu','netb']:
            b.mean(k+'_'+val,g,val)
        for col in ['G','GP_L','GP_P','h','H','ratio']:
            if not g[col].notna().any():continue
            p0=b.slope(k+'_'+col+'_',g,col,['gap',*parts,'endpoint','internal','connection','allocation','order'],scale=1 if col=='H' else None)
            err=p0['gap']-sum(p0[j] for j in parts)
            assert np.nanmax(abs(err))<1.e-7
        key,col,y,fee,placebo=('H1','G','netu','zu','nullu') if k=='L' else ('H2','GP_P','netb','zb','nullb')
        if col=='G' and tag=='ood':
            b.stat(key,np.full(len(b.w),np.nan),0,0,None,0.,'no V1 generator support')
            t=None
        else:t=b.slope(key+'_',g,col,[y,fee,placebo])
        if t is not None:b.results[-3]['key']=key;b.samples[key]=b.samples.pop(key+'_'+y)
        if t is not None:assert np.nanmax(abs(t[fee]-t[placebo]-t[y]))<1.e-7
        u=s[s.k==k]
        h3raw(b,u,k,7)
        mix=[]
        for H in [0,1]:
            f=u[u.H==H]
            roots=f.i.nunique();j=g[g.H==H]
            for col in ['gap','anyB4','anyB5','anyB6','anyB7','oldB4','newB4','enter','leave','window','overlapped','stepU','stepB']:
                b.mean(k+str(H)+'_'+col,j,col)
            for name in ['B1','B2','B3','B4','B5','B6','B7','B8','B4any']:
                v=f[f[name]]
                if v.empty:continue
                take=v[v.taken]
                r4=dict(k=k,H=H,label=name,N=roots,exposed=v.i.nunique(),events=len(v),taken=len(take),rate=len(take)/len(v),hit=(v.r==0).mean(),
                   exposure=len(v)/roots,severity=take.rpp.mean(),loss=take.rpp.sum()/roots,all_cost=v.rpp.sum()/roots,wait=v.wait.mean(),new=v.fresh.mean())
                results.append(r4)
                if name in ('B1','B4','B5','B6'):
                    b.mean(k+str(H)+'_'+name+'_rate',v,'taken','probability')
                if name=='B4':mix.append(np.array([r4['exposure'],r4['rate'],r4['severity']]))
        if len(mix)==2:
            z=np.zeros(3)
            for perm in permutations(range(3)):
                t=mix[0].copy()
                for j in perm:
                    old=t.prod();t[j]=mix[1][j];z[j]+=(t.prod()-old)/6
            save(R/tag/f'mix_{k}.json',dict(exposure=z[0],rate=z[1],severity=z[2],sum=z.sum()))
        for key in ['gap','anyB4','anyB5','anyB6','anyB7','oldB4','newB4','enter','leave','window','overlapped','stepU','stepB','B1_rate','B4_rate']:
            if k+'1_'+key in b.samples and k+'0_'+key in b.samples:
                v=b.samples[k+'1_'+key]-b.samples[k+'0_'+key]
                b.stat(k+'_diff_'+key,v,len(g),b.b,None,1.,'probability' if 'rate' in key else 'pp')
        for H in (0,1):
            if k+str(H)+'_B1_rate' not in b.samples or k+str(H)+'_B4_rate' not in b.samples:continue
            now=b.samples[k+str(H)+'_B1_rate'];wait=b.samples[k+str(H)+'_B4_rate']
            for nm,v in [('role',now-wait),('preference',(now+wait)/2),('balanced',(1+now-wait)/2)]:
                b.stat(k+str(H)+'_'+nm,v,len(g),b.b,None,1.,'probability')
    b.save();table(R/tag/'Bclasses.csv',results)
def paired(tag):
    f=tab(R/tag/'pairs.parquet');p=f[(f.view=='0')&(f.variant=='original')].copy()
    b=Boot(tag,'challenge',int(p.block.max()+1));cfg=read(R/'dev/localize.json')
    p['scale']=p.k.map({k:cfg[k+'_scale'] for k in 'PL'});p['signed']=p.delta/p.scale
    modes=['E1','S1','E2','S2','M1','M2','M3','M6','M8']
    for (k,kind,tier),z in p.groupby(['k','kind','tier']):
        for nm in ['correct','both','change','delta','signed','hitA','hitB','takeB','flip','loss','third','reg','rppA','rppB']:
            b.mean(f'{k}_{kind}_{tier}_{nm}',z,nm,'original' if nm in ['delta','reg'] else 'pp' if nm in ['loss','rppA','rppB'] else 'SD' if nm=='signed' else 'probability')
    matches=tab(R/tag/'matches.parquet')
    contrasts=[]
    for ctrl,hyp in [('M3','H4'),('M1','H5')]:
        sub=matches[(matches.kind=='E1')&(matches.control==ctrl)]
        tmp=p.merge(sub,on=['i','kind','block']).merge(p,left_on=['ci','control','block','k'],right_on=['i','kind','block','k'],suffixes=('','_ref'))
        tmp=tmp[(tmp.tier=='C1')&(tmp.tier_ref=='C1')&~tmp.same]
        tmp['direction']=tmp.signed-tmp.signed_ref
        tmp['excess']=tmp.loss-tmp.loss_ref
        tmp['ability']=tmp.both.astype('d')-tmp.both_ref.astype('d')
        for k in 'PL':
            s=tmp[tmp.k==k]
            for v in ['direction','excess','ability']:b.mean(k+'_'+ctrl+'_'+v,s,v,'original')
        z=tmp.groupby(['block','i'],as_index=False)[['direction','excess','ability']].mean()
        b.mean(hyp,z,'direction' if ctrl=='M3' else 'excess','SD' if ctrl=='M3' else 'pp',total=p[(p.tier=='C1')&(p.kind=='E1')].i.nunique())
        piv=tmp.pivot(index=['block','i'],columns='k',values='ability').reset_index();piv['contrast']=piv.L-piv.P
        b.mean('S5_'+ctrl,piv,'contrast','probability')
        contrasts.append(tmp)
    table(R/tag/'contrasts.parquet',pd.concat(contrasts))
    geom=f[(f.view=='0')&(f.variant=='treatment')].merge(p,on=['i','kind','block','k','tier'],suffixes=('_g',''))
    geom['response']=np.sign(geom.h_g-geom.h)*(geom.delta_g-geom.delta)/geom.scale
    geom['direction']=np.sign(geom.h_g-geom.h)*(geom.both_g.astype(float)-geom.both.astype(float))
    geom['cost']=np.sign(geom.h_g-geom.h)*(geom.loss_g-geom.loss)
    geom['cross']=geom.H_g!=geom.H
    for (kind,k,c),g in geom.groupby(['kind','k','cross']):
        for v in ('response','direction','cost'):b.mean(f'geo_{kind}_{k}_{c}_{v}',g,v,'original')
    primary=geom[geom.cross&(geom.tier=='C1')&(geom.kind=='E1')]
    z=primary.groupby(['block','i'],as_index=False).response.mean()
    b.mean('H6',z,'response','SD')
    table(R/tag/'geomcontrast.parquet',geom)
    all_edits=[]
    for k in 'PL':
        edits=tab(R/tag/f'edits_{k}.parquet')
        A=edits.iloc[::2].reset_index(drop=True);B=edits.iloc[1::2].reset_index(drop=True)
        assert np.array_equal(A.i,B.i)
        ed=A[['k','i','kind','block','tier','opt']].copy()
        scales=cfg[k+'_scale']
        delta=A.native_M-B.native_M
        ed['both']=(A.native_reg==0)&(B.native_reg==0)
        ed['baseline']=delta/scales
        for name in [k[:-2] for k in edits if k.endswith('_M')]:
            ed[name+'_transfer']=(delta-(A[name+'_M']-B[name+'_M']))*.5/scales
            ed[name+'_change']=((A[name+'_a']!=A.native_a).astype(float)+(B[name+'_a']!=B.native_a).astype(float))*.5
            ed[name+'_loss']=(A[name+'_rpp']+B[name+'_rpp']-A.native_rpp-B.native_rpp)*.5
            ed[name+'_both']=(A[name+'_reg']==0)&(B[name+'_reg']==0)
        ed['H7']=ed.swap_transfer-(ed.random_transfer+ed.same_projection_transfer+ed.other_head_transfer+ed.other_real_transfer)/4
        ed['H8']=ed.g_target_loss-ed.g_equal_loss
        ed['restoration']=ed.matched_restore_loss-ed.restore_loss
        all_edits.append(ed)
        for kind in ['E1','S1','M1','M3']:
            v=ed[(ed.kind==kind)&(ed.tier=='C1')]
            for q in ['H7','H8','restoration','swap_transfer','swap_loss','block_loss','g_target_transfer','g_target_loss','g_equal_loss','g_residual_loss','random_loss','other_head_loss','other_real_loss','matched_restore_loss','wrong_restore_loss','block_change','swap_change']:
                b.mean(k+'_'+kind+'_'+q,v,q,'pp' if 'loss' in q or q=='H8' else 'original')
    all_edits=pd.concat(all_edits,ignore_index=True)
    table(R/tag/'edit_effects.parquet',all_edits)
    z=all_edits[(all_edits.kind=='E1')&(all_edits.tier=='C1')].groupby(['block','i'],as_index=False)[['H7','H8']].mean()
    for key in ['H7','H8']:b.mean(key,z,key,'SD' if key=='H7' else 'pp')
    b.save()
def report(tag):
    v=pd.concat([tab(R/tag/f'{k}_stats.csv') for k in ('natural','challenge')],ignore_index=True)
    w=v[v.key.isin(['H'+str(i) for i in range(1,9)])].sort_values('key').copy();assert len(w)==8
    w['holm']=helm(w.p.fillna(1))
    w['supported']=(w.holm<.05)&w.status.eq('direction')
    w.loc[w.key=='H6','supported']=(w.holm<.05)&w.status.isin(['direction','opposite'])
    w['support_gate']=True
    if tag=='ood':w['support_gate']=False
    if (R/tag/'support.csv').exists():
        f=tab(R/tag/'support.csv')
        t=f[f.k.eq('L')&f.kind.isin(['B1_M2','B4_M2'])]
        w.loc[w.key=='H3','support_gate']=bool(len(t)==4 and t.support.min()>=.5)
    for key,component in [('H1','H1_zu'),('H2','H2_zb')]:
        ref=v[v.key.eq(component)]
        w.loc[w.key==key,'support_gate']=bool(len(ref) and ref.estimate.iloc[0]>0)
    w['supported']&=w.support_gate
    table(R/tag/'primary.csv',w)
    print(w[['key','estimate','low','high','p','holm','n','blocks','support','status']].to_string(index=False))
if __name__=='__main__':
    tag=sys.argv[1];natural(tag)
    if tag!='dev' and tag!='pilot':
        paired(tag);report(tag)
        from .bstudy import control_summary
        control_summary(tag)
