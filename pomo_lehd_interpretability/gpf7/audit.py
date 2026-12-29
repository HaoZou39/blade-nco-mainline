"""Independent path DP, raw pair re-evaluation and block resampling from the stored unit data."""
from .base import *
from .jobs import output
from scipy.spatial.distance import cdist
from numba import njit
from .exact import arc
from itertools import permutations
@njit(cache=True)
def check_costs(d):
    # index 0 = home, 1 = current, 2.. = free, reverse growing paths.
    n=len(d)-2;h=1<<n
    a=np.full((h,n),2**55,np.int64)
    for j in range(n):a[1<<j,j]=d[0,2+j]
    for w in range(1,h):
        for j in range(n):
            if not w&(1<<j):continue
            for k in range(n):
                if w&(1<<k):continue
                p=w|(1<<k);v=a[w,j]+d[2+j,2+k]
                if v<a[p,k]:a[p,k]=v
    return a[-1]+d[1,2:]
def checkpair(d,l,g,exhaustive=False):
    n=g['n'];c=g['c'];j=g['j'];q=g['e']
    for b,y in enumerate(g['pair']):
        p=np.array(y['p']);h=y['role'];u=np.array(h['u'])
        assert np.array_equal(np.sort(np.r_[p,u]),np.arange(len(l))) and p[0]==0 and p[-1]==c
        zone=np.r_[0,c,u];fixed=int(d[p[:-1],p[1:]].sum());a=check_costs(d[np.ix_(zone,zone)])+fixed
        np.testing.assert_array_equal(a,h['cost']);assert u[d[c,u].argmin()]==n
        assert h['T']==h['future']-h['local']==a[list(u).index(n)]-a[list(u).index(j)]
        assert h['V']==a.min()
        if g['kind'] in ('E1','S1'):
            assert h['best']==[j if b else n]
            w=y['edge'] or h
            if b:assert w['price']>0 and w['N0']<w['D0'] and w['finite'] and w['T0']<0
            else:assert w['price']<0
        for w in [h,y['edge']]:
            if not w:continue
            if w['T0'] is not None:assert w['gamma']==w['T']-w['T0']==(w['J0']-a[list(u).index(j)])-(w['N0']-a[list(u).index(n)])
        if exhaustive:
            vals=[None]*4
            for tail in permutations(u):
                idx=tail.index(n);before=tail[idx-1] if idx else c;after=tail[idx+1] if idx+1<len(tail) else 0
                role=(tuple(q) in (arc(n,before),arc(n,after))) if q else (l[before]!=l[n] or l[after]!=l[n])
                ix=2*int(idx>0)+int(not role)
                cost=fixed+sum(int(d[v,w]) for v,w in zip((c,*tail),(*tail,0)))
                if vals[ix] is None or cost<vals[ix]:vals[ix]=cost
            y0=y['edge'] or h
            assert vals==[y0[k] for k in ['NE','N0','DE','D0']]
def replay(tag):
    f=tab(R/tag/'selection.csv')
    count=0;small=0
    for i,z in f.groupby('i'):
        obj=read(output(tag,'swap',i));x=np.asarray(obj['x']);d=np.rint(cdist(x,x)*1e6).astype('i8')
        assert hash_arr(x.astype('f'))==obj['coord']
        for k in z.kind:
            g=obj['cases'][k];deep=g['m']==5 and small<256
            checkpair(d,obj['l'],g,deep)
            count+=2;small+=2*int(deep)
    return dict(pairs=count//2,independent_states=count,full_enumeration_states=small)
def independent(tag):
    from .statistics import data
    r=data(tag);errors={}
    for key,k,c,y,ctr in [('H1','L','G','zu','nullu'),('H2','P','GP_P','zb','nullb')]:
        if key=='H1' and tag=='ood':continue
        x=r[r.k==k].dropna(subset=[c,ctr,y])
        centered=x[c]-x.groupby('block')[c].transform('mean')
        u=centered/x[c].std(ddof=0)
        n=int(r.block.max()+1)
        numerator=np.bincount(x.block,(x[y]-x[ctr])*u,minlength=n)
        denominator=np.bincount(x.block,u**2,minlength=n)
        w=rng('block10000',tag,'natural').multinomial(n,[1/n]*n,size=10000)
        direct=(w*numerator).sum(1)/(w*denominator).sum(1)
        t=load(R/tag/'natural_draws.npz')[key]
        errors[key]=max(abs(numerator.sum()/denominator.sum()-t[0]),np.nanmax(abs(t[1:10001]-direct)))
    a=tab(R/tag/'steps.parquet');q=a[(a.k=='L')&(a.B1|a.B4)&a.nn_same&a.unique&(a.m>=2)]
    m=meta(tag)[['i','H','blockno']];q=q.merge(m,on='i')
    H=q.H.to_numpy();g=q.B1.to_numpy(float)
    x=np.c_[H,g,H*g,q.m,q[['nnlen','d2','rel','density','start','home','x','y','sx','sy','radius']].to_numpy('d'),
        pd.get_dummies(q.m//10,drop_first=True).to_numpy('d'),pd.get_dummies(q.blockno).to_numpy('d')]
    beta=np.linalg.lstsq(x,q.taken.astype('d'),rcond=None)[0]
    errors['H3']=abs(-beta[2]*100-load(R/tag/'natural_draws.npz')['H3'][0])
    d=tab(R/tag/'behavior.parquet');d=d[d.view=='0'];cfg=read(R/'dev/localize.json')
    diffs={}
    for key,z in d.groupby(['i','kind','variant','k']):
        z=z.sort_values('side');assert len(z)==2
        diffs[key]=[(z.M.iloc[0]-z.M.iloc[1])/cfg[key[-1]+'_scale'],50*z.reg.sum()/z.opt.iloc[0],z.H.iloc[0],z.tier.iloc[0]]
    start=tab(R/tag/'swap_index.csv');block=dict(zip(start.i,start.block))
    mat=tab(R/tag/'matches.parquet');q=mat[(mat.kind=='E1')&~mat.same]
    vals={f'H{h}':[] for h in range(4,9)}
    for t in q.itertuples():
        j=0 if t.control=='M3' else 1
        for k in 'PL':
            a=diffs[t.i,'E1','original',k];b=diffs[t.ci,t.control,'original',k]
            if a[3]==b[3]=='C1':vals['H'+str(4+j)].append((t.block,a[j]-b[j]))
    for (i,s,v,k),a in diffs.items():
        if v!='treatment' or s!='E1' or a[3]!='C1':continue
        b=diffs[i,s,'original',k]
        if a[2]!=b[2]:vals['H6'].append((block[i],(a[0]-b[0])*(a[2]-b[2])))
    for k in 'PL':
        e=tab(R/tag/f'edits_{k}.parquet')
        e=e[(e.kind=='E1')&(e.tier=='C1')]
        ctrl=(e.random_M+e.same_projection_M+e.other_head_M+e.other_real_M)/4
        vals['H7']+=list(zip(e.block,(ctrl-e.swap_M)*(1-2*e.side)/cfg[k+'_scale']))
        vals['H8']+=list(zip(e.block,100*(e.g_target_reg-e.g_equal_reg)/e.opt))
    n=int(start.block.max()+1)
    w=rng('block10000',tag,'challenge').multinomial(n,[1/n]*n,size=10000)
    ref=load(R/tag/'challenge_draws.npz')
    for key,v in vals.items():
        if not v and tag=='ood':continue
        b,x=np.array(v).T
        f=np.bincount(b.astype(int),minlength=n);g=np.bincount(b.astype(int),x,minlength=n)
        draws=(w*g).sum(1)/(w*f).sum(1)
        errors[key]=max(abs(x.mean()-ref[key][0]),np.nanmax(abs(draws-ref[key][1:10001])))
    assert max(errors.values())<2.e-5,errors
    return errors
def run(tag):
    check(tag);h=replay(tag);h['stat_error']=independent(tag)
    for k in 'PL':
        data=tab(R/tag/f'edits_{k}.parquet')
        assert data.native_a.equals(data.noop_a) and data.native_a.equals(data.restore_a)
        h[k]=dict(states=len(data),restored=True)
        if k=='P':
            h['P']['max_abs']=data.info_reconstruction.abs().max()
            assert h['P']['max_abs']<.001
    save('independent_replay/'+tag+'.json',h);print(h)
if __name__=='__main__':run(sys.argv[1])
