"""Rebuild all primary tests from individual scores, integer quotes, edited actions and physical branches.
Standalone. No analysis package imports. From repository root run /usr/bin/python3 -B analysis_outputs/gp_functional_v8/recompute.py confirm replica
"""
import numpy as np,pandas as pd,sys,hashlib,json,gzip
from pathlib import Path
def read(f):
    if f.name.endswith('.gz'):
        with gzip.open(f,'rt') as h:return json.load(h)
    return json.loads(f.read_bytes())
def classify(z,a,b,c,d,tol,amb):
    if a!=z.n:return 'A0'
    if b==z.j:return 'A4'
    if amb or abs(c)<=tol or abs(d)<=tol or abs(c-d)<=tol or c<0 or b==z.n and d<0:return 'AT'
    if c<d:return 'A1'
    if d>0:return 'A2n' if b==z.n else 'A2k'
    return 'A3'
def independent(base,tag):
    path=base/'run'/tag
    def load(key,cols=None):return pd.read_parquet(path/(key+'.parquet'),columns=cols)
    lock=read(base/'design_lock.json') if (base/'design_lock.json').exists() else None
    natural=load('roots');trial=load('pairs')
    prices=load('quotes',['pid','side','action','reg']).set_index(['pid','side','action']).reg.to_dict()
    baseline=load('steps',['i','j','k','B5','r','opt','a'])
    comparisons=load('compare')
    outputs={};labels=[];checks={}
    for idx,k in enumerate(['L','P']):
        epsilon=lock['epsilon'][k] if lock else 1e-6
        sd=lock['site'][k]['sd'] if lock else read(base/f'checks/config_{tag}_{k}.json')['sd']
        raw=load('raw_'+k)
        keep=trial[trial.primary&(trial.kind=='E1')&(trial.tier=='C1')&(trial.src.isin(['C',k]))].set_index('pid')
        raw=raw[raw.pid.isin(keep.index)&raw.view.isin(list('01234567'))]
        values={}
        for row in raw.itertuples():
            data=keep.loc[row.pid];sc=row.raw;u=list(row.legal)
            ix=int(np.argmax(row.prob));act=u[ix];assert act==row.action
            tied=(row.prob==row.prob.max()).sum()>1 or sc[ix]<sc.max()
            values[row.pid,row.view,row.side]=[act,float(np.float32(sc[u.index(data.n)])-np.float32(sc[u.index(data.j)])),tied]
        all0={};lookup=baseline[baseline.k==k].set_index(['i','j'])
        donors={v['pid']:v['donor'] for v in read(path/f'matching_{k}.json.gz')}
        pairs=[];idents=[]
        for z in keep.itertuples():
            p=z.Index
            (aa,ma,ta),(bb,mb,tb)=[values[p,'0',h] for h in (0,1)]
            label=classify(z,aa,bb,ma,mb,epsilon,ta or tb)
            labels.append([p,k,label])
            cost=prices[p,1,bb]*100/z.opt
            if z.src=='C':
                if label not in ['A0','A4']:pairs.append([z.block,z.i,cost*((label=='A2n')-(label=='A1')),cost])
                m=np.array([[values[p,str(i),h][1] for h in [0,1]] for i in range(8)])
                strength=abs(np.diff(m,axis=1).mean()/2)
                idents.append([z.block,z.i,(strength-np.std(m.mean(1)))/sd,1])
            else:
                r=lookup.loc[z.i,z.step];assert r.B5 and r.a==bb and r.r==prices[p,1,bb]
                assert (z.i,z.step) not in all0
                all0[z.i,z.step]=(p,label,donors[p],cost)
        outputs[1+idx,'A2n-A1']=pairs;outputs[9+idx,'response-orientation']=idents
        rg=natural[natural.k==k].set_index('i');d=lookup[lookup.B5];tot=(100*d.r/d.opt).groupby(level=0).sum()
        known={};first={};supported=set()
        for (i,j),(p,lab,donor,val) in sorted(all0.items()):
            if lab=='A2n':known[i]=known.get(i,0)+val
            if donor:
                first.setdefault(i,p);supported.add(p)
        outputs[3+idx,'A2n/B5']=[[r.block,r.Index,known.get(r.Index,0),tot.get(r.Index,0)] for r in rg.itertuples()]
        comp=comparisons[(comparisons.src==k)&(comparisons.k==k)&(comparisons.kind=='E1')&(comparisons['style']=='task')].set_index('pid').ctrl.to_dict()
        q=load('edit_'+k,['pid','arm','side','action']);q=q[q.arm.isin(['noop','amplify','ordinary','e0_l0','m1_e0_l0'])]
        edited=q.set_index(['pid','side','arm']).action.to_dict()
        h=trial.set_index('pid')
        def fee(p,b,a):return 100*prices[p,b,edited[p,b,a]]/h.at[p,'opt']
        def damage(p,ctrl):
            return sum(fee(p,side,'e0_l0')-fee(p,side,ctrl) for side in (0,1))/2
        for t,a in [(5,'noop'),(5,'ordinary'),(5,'A_noninferior'),(7,'role_interaction'),(7,'erasure_damage')]:
            rows=[]
            for p in sorted(supported):
                if t==7:
                    if p not in comp:continue
                    y=damage(p,'noop') if a=='erasure_damage' else damage(p,'m1_e0_l0')-damage(comp[p],'m1_e0_l0')
                elif a=='A_noninferior':y=int(fee(p,0,'amplify')==0)-int(fee(p,0,'noop')==0)
                else:y=fee(p,1,a)-fee(p,1,'amplify')
                rows.append([h.at[p,'block'],h.at[p,'i'],y,1])
            outputs[t+idx,a]=rows
        tails=load('continuations',['pid','side','k','action','suffix','full'])
        t=tails[(tails.side==1)&(tails.k==k)&tails.pid.isin(first.values())].set_index(['pid','action'])
        xy=np.load(path/'inputs.npz')['x'];native=np.load(path/f'native_{k}.npz')['t']
        ll={}
        for i,p in first.items():
            step=h.at[p,'step'];x=xy[i].astype(float)
            for arm in ['noop','amplify','ordinary']:
                a=edited[p,1,arm];row=t.loc[p,a];tour=np.r_[native[i,:step+1],row.suffix]
                assert sorted(tour)==list(range(100)) and tour[step+1]==a
                if arm=='noop':assert np.array_equal(tour,native[i])
                length=np.rint(np.linalg.norm(np.diff(x[np.r_[tour,tour[0]]],axis=0),axis=1)*1e6).sum()
                assert length==row.full;ll[i,arm]=length
        for arm in ['ordinary','noop']:
            outputs[11+idx,arm]=[[z.block,z.Index,(ll[z.Index,arm]-ll[z.Index,'amplify'])*100/z.opt if z.Index in first else 0.,1] for z in rg.itertuples()]
        checks[k]=dict(identified=len(all0),supported=len(supported),trigger=len(first))
    out=[]
    for pop in ['C','N']:
        blocks=(pd.read_csv(path/'swap_index.csv') if pop=='C' else natural)[['block','family']].drop_duplicates().sort_values('block')
        b=blocks.block.tolist();w=np.zeros((10000,len(b)))
        seed='GPF8-role-to-cost-v1/'+tag+'/'+pop+'/multinomial'
        r=np.random.default_rng(int(hashlib.sha256(seed.encode()).hexdigest()[:15],16))
        for family in sorted(blocks.family.unique()):
            ix=np.where(blocks.family.to_numpy()==family)[0];w[:,ix]=r.multinomial(len(ix),[1/len(ix)]*len(ix),10000)
        for (n,key),rec in sorted(outputs.items()):
            if (n in (1,2,9,10))!=(pop=='C'):continue
            y=np.zeros((len(b),2))
            for block,i,num,den in rec:y[b.index(block)]+=[num,den]
            add=.02 if key=='A_noninferior' else -.10 if n in (3,4) else 0
            if y[:,1].sum()==0:
                out.append([n,key,*([np.nan]*4)]);continue
            estimate=y[:,0].sum()/y[:,1].sum()+add
            a=w@y;sample=a[a[:,1]>0,0]/a[a[:,1]>0,1]+add
            lo,hi=np.percentile(sample,[2.5,97.5])
            null=sample-estimate;crit=estimate
            if pop=='C':null=np.abs(null);crit=abs(estimate)
            prob=(1+sum(null>=crit-1.e-13))/(1+len(null))
            if sample.std(ddof=1)<1.e-14:prob=1.
            out.append([n,key,estimate,lo,hi,prob])
    result=pd.DataFrame(out,columns=['hyp','arm','theta','lo','hi','p'])
    p=result.groupby('hyp').p.apply(lambda a:np.nan if a.isna().any() else a.max())
    values=p.fillna(1).sort_values();factor=0.;corrected={}
    for i,(n,val) in enumerate(values.items()):
        factor=max(factor,(12-i)*val);corrected[n]=min(1,factor) if pd.notna(p[n]) else np.nan
    result['holm']=result.hyp.map(corrected);result['p_joint']=result.hyp.map(p)
    idx=['hyp','arm'];fields=['theta','lo','hi','p','p_joint','holm']
    original=pd.read_csv(path/'bootstrap/main.csv').set_index(idx)
    final=result.set_index(idx).sort_index()
    np.testing.assert_allclose(final[fields],original.loc[final.index,fields],equal_nan=True,atol=2.e-10,rtol=0)
    return result,checks
if __name__=='__main__':
    base=Path(__file__).resolve().parent
    if not (base/'run').exists():base=Path('analysis_outputs/gp_functional_v8')
    for tag in sys.argv[1:] or ['confirm','replica']:
        result,z=independent(base,tag)
        print(tag,'independent check passed',z);print(result.round(6).to_string(index=False))
