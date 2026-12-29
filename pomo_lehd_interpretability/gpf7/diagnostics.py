"""Post-lock diagnostics. Frozen phase contrasts and their multiplicity decisions remain untouched."""
from .statistics import Boot,groups,data
from .base import *
from .probing import labels,binary,metrics
from itertools import permutations
from scipy.stats import spearmanr
PHASES=['confirm','replica','ood']
def val(t,s):return tab(R/t/(s if '.' in s else s+'.parquet'))
def wr(t,s,f):table(R/t/('detail_'+s+'.csv'),f)
def strict(tag):
    out=[]
    for k in 'PL':
        a=val(tag,'truth');e=val(tag,'edits_'+k);f=load(R/tag/f'readouts_{k}.npz')
        assert (a.i==e.i).all() and (a.side==e.side).all()
        a['regret']=e.native_reg*1e-6;a['margin']=e.native_M
        for kind,target,pr in [('E1','endpoint','price'),('S1','edge','short')]:
            for tier in ['C0','C1']:
                mask=((e.kind==kind)&(e.tier==tier)).to_numpy()
                assert (a.loc[mask,target]==a.loc[mask,'side']).all()
                for key,z in f.items():
                    site,method=key.split('__')
                    if site not in ['D'+str(j) for j in range(7)]+['E','geo_D5','geo_D6','geo_product','heads','att','glimpse','remote','product','strong','remaining','local','P6','static','masked','rand_D5','rand_D6','rand_product','rand_heads','raw','score','scoreplus','random_project','dist','coord','D0','rand_D3']:continue
                    for col in [target,pr,'future','T','gamma','wait','regret','T0','nnopt']:
                        cols={'ridge':labels,'logit':binary,'mlp':['T','future','wait','regret','nnopt']}[method]
                        if col not in cols:continue
                        y=a[col].to_numpy();j=cols.index(col)
                        r=metrics(y,z[:,j],mask,col in binary)
                        if r:out.append(dict(k=k,kind=kind,tier=tier,site=site,method=method,target=col,**r))
    wr(tag,'probe',out)
def splithead(tag):
    u=val(tag,'edits_P')
    a=u.iloc[::2].reset_index(drop=True);b=u.iloc[1::2].reset_index(drop=True)
    def arr(z,t):return z[[f'info_{t}_{j}' for j in range(8)]].to_numpy(float)
    v=arr(b,'head');att=arr(b,'attention');con=arr(b,'content')
    assert np.max(abs(v-att-con))<1.e-5
    f=b[['i','block','kind','tier','m','opt']].copy()
    f['direction']=a.native_M>b.native_M;f['signed_flip']=(a.native_M>0)&(b.native_M<0)
    f['boundary']=(a.native_M>0)&(b.native_M>=0)&f.direction
    f['reverse']=~f.direction;f['athird']=(a.native_a!=a.n)&(a.native_a!=a.j)
    f['third_after_flip']=f.signed_flip&((b.native_a!=b.j)|f.athird)
    f['net']=v.sum(1);f['positive']=np.maximum(v,0).sum(1);f['negative']=np.minimum(v,0).sum(1)
    f['gross']=abs(v).sum(1);f['cancel']=1-abs(f.net)/f.gross.clip(lower=1e-12);f['maxhead']=abs(v).max(1)
    f['nearzero']=f.gross<.01*read(R/'dev/localize.json')['P_scale']
    f['attention']=att.sum(1);f['content']=con.sum(1);f['redistribution']=arr(b,'redistribute').sum(1)
    f['anti']=f.negative.abs()>f.positive
    f['role']=b.gamma-a.gamma;f['future']=b.future-a.future
    f['cost']=(a.native_rpp+b.native_rpp)*.5
    f['err']=abs(b.info_reconstruction)
    f['high_cancel']=f.cancel>.8
    table(R/tag/'head_diagnostics.parquet',f)
    out=[]
    def cor(x,y):
        z=pd.DataFrame(dict(x=x,y=y)).dropna()
        return spearmanr(z.x,z.y).statistic if z.x.nunique()>1 and z.y.nunique()>1 else None
    for (kind,tier),z in f.groupby(['kind','tier']):
        ix=z.index
        for h in range(8):
            q=v[ix,h];y=dict(kind=kind,tier=tier,head=h,n=len(ix),mean=q.mean(),positive=(q>0).mean(),mean_abs=abs(q).mean(),
              massA=arr(a,'mass')[ix,h].mean(),massB=arr(b,'mass')[ix,h].mean(),attention=att[ix,h].mean(),content=con[ix,h].mean(),
              redistribution=arr(b,'redistribute')[ix,h].mean(),alignment=arr(b,'align')[ix,h].mean(),rho_role=cor(q,z.role),rho_future=cor(q,z.future),rho_reg=cor(q,z.cost))
            out.append(y)
    wr(tag,'heads',out)
    wr(tag,'head_summary',f.groupby(['kind','tier']).mean(numeric_only=True).reset_index())
    u=val(tag,'edits_L');a=u.iloc[::2].reset_index(drop=True);b=u.iloc[1::2].reset_index(drop=True)
    scale=read(R/'dev/localize.json')['L_scale'];out=[]
    for (kind,tier),z in a.groupby(['kind','tier']):
        w=b.loc[z.index]
        for j in range(1,7):
            d=z['info_read'+str(j)]-w['info_read'+str(j)]
            def eff(t):return ((z.native_M-w.native_M-z[t+str(j)+'_M']+w[t+str(j)+'_M'])/2/scale).mean()
            out.append(dict(kind=kind,tier=tier,layer=j,n=len(z),msg=z['info_msg'+str(j)].mean(),response=z['info_response'+str(j)].mean(),
                proxy=d.mean(),proxy_direction=(d>0).mean(),rho=cor(d,w.future-z.future),**{t:eff(t) for t in ['route','cur','home','pair','common','att','ff']}))
    wr(tag,'layer',out)
def natural(tag):
    a=data(tag);n=a.block.max()+1;bt=Boot(tag,'posthoc_natural',n)
    y=val(tag,'origin').merge(a[['i','k','block','zu','zb','gap']],on=['i','k'])
    for (k,role),z in y.groupby(['k','role']):
        assert np.allclose(z.old+z.new,z['z'+role.lower()])
        for name in ['old','new','paid','free','at_current','joint_only']:bt.mean(k+'_'+role+'_'+name,z,name,'pp' if name in ('old','new') else 'per root')
    u=val(tag,'repair');d=['k','i','group','m','block','opt']
    base=u[u.condition=='native'][d+['regret','tour','a','ep','inside']];f=u.merge(base,on=d,validate='many_to_one',suffixes=('','_0'))
    f['changed']=f.a!=f.a_0;f['fixed']=(f.regret==0)&(f.regret_0>0);f['broken']=(f.regret>0)&(f.regret_0==0);f['fail0']=f.regret_0>0
    for name in ['regret','tour','ep','inside']:f['d_'+name]=100*(f[name]-f[name+'_0'])/f.opt
    out=[]
    for (k,g,name),v in f.groupby(['k','group','condition']):
        out.append(dict(k=k,group=g,condition=name,n=len(v),errors=v.fail0.sum(),fixed=v.fixed.sum(),broken=v.broken.sum(),**v[['changed','d_regret','d_tour','d_ep','d_inside','dose']].mean().to_dict()))
    wr(tag,'repairs',out)
    for k,z in f.groupby('k'):
        for c in ['native','noise','non_target','opposite']:
            m=z[z.condition=='donor'].merge(z[z.condition==c],on=d,suffixes=('','_ctrl'))
            for name in ['d_regret','d_tour','d_ep','d_inside']:
                m['contr']=m[name]-m[name+'_ctrl']
                root=m.groupby(['block','i'],as_index=False).contr.mean()
                bt.mean(k+'_donor_minus_'+c+'_'+name,root,'contr')
    s=groups(tag)
    # All-draw independent residual check of the preregistered H3 interaction, using a different design ordering.
    h=s[(s.k=='L')&(s.B1|s.B4)&s.unique&s.nn_same&(s.m>=2)].copy()
    X=h[['H','m','nnlen','d2','rel','density','start','home','x','y','sx','sy','radius']].astype('d')
    X=pd.concat([X,pd.get_dummies(h.m//10,drop_first=True,dtype=float)],axis=1)
    X['now']=h.B1.astype('d');X['slope']=X.H*X.now;X['out']=h.taken.astype('d')
    std=X.std();std[['now','H','slope','out']]=1.
    z=((X-X.groupby(h.block).transform('mean'))/std.clip(lower=1e-7)).to_numpy()
    M=np.stack([z[h.block==j].T@z[h.block==j] for j in range(n)])
    w=rng('block10000',tag,'natural').multinomial(n,[1/n]*n,size=10000)
    K=(w@M.reshape(n,-1)).reshape(10000,M.shape[1],M.shape[1]);af=np.linalg.solve(K[:,:-1,:-1]+1e-8*np.eye(M.shape[1]-1),K[:,:-1,-1:])[:,-1,0]
    dr=load(R/tag/'natural_draws.npz')
    err=abs(-100*af-dr['H3'][1:10001]);assert np.nanmax(err)<.0001,(tag,err.max())
    save(Z/'independent_replay'/('H3_'+tag+'.json'),dict(max_error=err.max(),n=len(err)))
    out=[]
    for k,g in s.groupby('k'):
        for v in ['B4','B5','B6','B7','B4any']:
            for H,q in g[g[v]].groupby('H'):
                roots=q.groupby(['i','block'],as_index=False).taken.mean()
                bt.mean(f'{k}_{v}_{H}_equal_root',roots,'taken','risk')
        y=g[g.B4].copy()
        for b,z in y.groupby('fresh_origin'):
            bt.mean(f'{k}_B4_formed_{b}',z,'taken','risk')
        f=g[g.B4 & ~g.taken]
        for w1,u0 in [('skipped',f),('took',g[g.B4 & g.taken])]:
            bt.mean(k+'_B4_'+w1,u0,'rpp')
        for pair in [('zu','endpoint'),('zb','internal'),('G_zu','G_endpoint'),('GP_P_zb','GP_P_internal'),('newB4','anyB4'),('diff_anyB4','diff_gap'),('diff_anyB5','diff_gap'),('diff_stepU','diff_gap'),('diff_stepB','diff_gap')]:
            if k+'_'+pair[0] not in dr:continue
            v,t=[dr[k+'_'+key][:10001] for key in pair];mask=(~np.isfinite(t))|(np.abs(t)<1e-8)
            sample=t[~mask];lo,hi=np.nanquantile(t[1:],[.025,.975]);stable=lo*hi>0 and (~mask).mean()>.99
            ratio=np.divide(v,t,where=~mask,out=np.full_like(v,np.nan))
            l0,h0=np.nanquantile(ratio[1:],[.025,.975])
            out.append(dict(k=k,num=pair[0],den=pair[1],estimate=ratio[0],low=l0,high=h0,denlow=lo,denhigh=hi,sign_change=(t*t[0]<=0).mean(),stable=stable))
    wr(tag,'ratios',out)
    v=val(tag,'natural_d4')
    ids=['i','src','k','j'];f=v.merge(v[v.view==0][ids+['a','rpp']],on=ids,suffixes=('','_0'))
    f['changed']=f.a!=f.a_0;f['positive']=f.rpp>0;f['delta']=f.rpp-f.rpp_0;f['perm']=f.view==8
    z=f[f.view!=0]
    out=[]
    for sub,y in [('all',z),('B4',z[z.B4]),('B6',z[z.B6])]:
        for (k,src,perm),g in y.groupby(['k','src','perm']):
            out.append(dict(subset=sub,k=k,src=src,perm=perm,n=len(g),roots=g.i.nunique(),**g[['changed','take','positive','rpp','delta']].mean().to_dict()))
    wr(tag,'natural_d4',out)
    bt.save()
def challenge(tag):
    e=val(tag,'edit_effects');f=val(tag,'pairs');p=f[(f.view=='0')&(f.variant=='original')].copy()
    b=Boot(tag,'posthoc_challenge',int(val(tag,'swap_index.csv').block.max()+1))
    f1=e.merge(p[['k','kind','i','loss','third','takeB','flip','correct','hitA','hitB','delta','change']],on=['k','kind','i'])
    f1['bothf']=f1.both.astype(float)
    matches=val(tag,'matches')
    out=[]
    for (name,ctrl),m in matches.groupby(['kind','control']):
        z=m[~m.same].merge(f1[f1.kind==name],on=['i','block','kind']).merge(f1[f1.kind==ctrl].rename(columns={'i':'ci'}),on=['ci','block','k'],suffixes=('','_ref'))
        assert (z.tier==z.tier_ref).all()
        for (tier,k),q in z.groupby(['tier','k']):
            for field in ['H7','H8','restoration','loss','bothf','swap_transfer','swap_loss','correct','block_loss','change']:
                tab0=q.copy();tab0['difference']=tab0[field].astype(float)-tab0[field+'_ref'].astype(float)
                b.mean('_'.join([k,tier,name,ctrl,field]),tab0,'difference','difference')
            a1=np.stack(q.target);a2=np.stack(q.reference);sd=np.sqrt((a1.var(0)+a2.var(0))/2)
            out.append(dict(kind=name,control=ctrl,k=k,tier=tier,n=len(q),cost=q.cost.mean(),max_std=np.max(abs(a1.mean(0)-a2.mean(0))/sd.clip(1e-8)),**{'difference_'+str(j):v for j,v in enumerate((a1-a2).mean(0))}))
    wr(tag,'balance',out)
    out=[]
    for (k,kind,tier),z in f1.groupby(['k','kind','tier']):
        if kind not in ('E1','S1','M1','M3'):continue
        for name,v in [('correct',z[z.both]),('all',z)]:
            if v.empty:continue
            q=v.copy()
            for col in ['block','matched_restore','wrong_restore','restore','swap','random','g_target','g_equal','other_head','other_real']:
                q['d']=q.both.astype(float)-q[col+'_both'].astype(float)
                out.append(dict(k=k,kind=kind,tier=tier,subset=name,op=col,n=len(q),drop=q.d.mean(),migration=q[col+'_transfer'].mean(),cost=q[col+'_loss'].mean(),action=q[col+'_change'].mean(),both=q[col+'_both'].mean()))
                if tier=='C1' and kind in ['E1','S1'] and name=='correct':
                    b.mean(k+'_'+kind+'_correct_'+col,q,'d','risk')
    wr(tag,'necessity',out)
    out=[];doses=[]
    for k in 'PL':
        q=val(tag,'edits_'+k)
        for (kind,tier),v in q.groupby(['kind','tier']):
            for c in [a[:-5] for a in q if a.endswith('_dose')]:
                x=v[c+'_dose'];y=v[c+'_projection']
                doses.append(dict(k=k,kind=kind,tier=tier,op=c,n=len(v),dose=x.mean(),project=y.mean(),zero=x.eq(0).mean(),loss=(v[c+'_rpp']-v.native_rpp).mean()))
        q=val(tag,'conditional_'+k);ids=['i','kind','tier','side']
        f=q[q.op=='native'].copy()
        names=['count','endpoint','pair','internal','tour'];h=q.merge(f[ids+names],on=ids,suffixes=('','_0'))
        for nm in names:
            h['d'+nm]=100*(h[nm]-h[nm+'_0'])/h.opt
            h[nm]=100*(h[nm]-(h.V if nm=='tour' else 0))/h.opt
        assert np.allclose(h.dcount+h.dendpoint+h.dpair+h.dinternal,h.dtour)
        out.append(h.groupby(['k','kind','tier','op'],as_index=False)[names+['d'+c for c in names]].mean())
    wr(tag,'conditional',pd.concat(out));wr(tag,'dose',doses)
    t=val(tag,'behavior');s=t[t.variant=='original'].copy();ids=['i','kind','tier','k','side']
    s=s.merge(s[s.view=='0'][ids+['a','rpp','M']],on=ids,suffixes=('','_0'));s['change']=s.a!=s.a_0;s['regshift']=s.rpp-s.rpp_0;s['sdM']=abs(s.M-s.M_0)
    s['family_view']=s.view.where(~s.view.isin(list('1234567')),'D4sans0')
    wr(tag,'swap_d4',s.groupby(['k','kind','tier','family_view']).agg(n=('i','size'),change=('change','mean'),regshift=('regshift','mean'),margin=('sdM','mean'),float_drift=('drift_edges','mean')).reset_index())
    b.save()
def run(t):
    strict(t);splithead(t);challenge(t);natural(t);print(t,'diagnostics complete',flush=True)
if __name__=='__main__':
    for t in sys.argv[1:] or PHASES:run(t)
