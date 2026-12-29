from .challenge import *
from scipy.optimize import linear_sum_assignment
def select(tag):
    setup(tag)
    b,n,t,h=DESIGNS[tag]
    data=[read(output(tag,'swap',i)) for i in range(b*n)]
    assert len(set(row['canonical'] for row in data))==len(data)
    for f in list(R.glob('*/views.csv'))+list(R.glob('*/swap_index.csv'))+list((V6/'run').glob('*/views.csv')):
        if f==R/tag/'swap_index.csv':continue
        assert not set(q['canonical'] for q in data)&set(tab(f).canonical)
    anc=set(tab(V6/'checks/ancestry.parquet',columns=['canonical']).canonical)
    assert not anc&set(q['canonical'] for q in data)
    table(R/tag/'swap_index.csv',[{s:r[s] for s in ('i','coord','canonical','family','block','m')} for r in data])
    def stats(i,k):
        r=data[i];x=np.array(r['x']);d=dist(x);a=r['cases'][k];c,q,j,u,v=[a[z] for z in 'cnjuv']
        A,B=a['pair']
        return np.array([a['m']/3,d[c,q]/1e5,d[c,j]/1e5,d[q,j]/1e5,
            np.log1p(A['role']['advantage']/10000),np.log1p(B['role']['advantage']/10000),
            d[c,u]/4e5,d[c,v]/4e5,d[u,v]/4e5,B['wait'][0]/3,(A['role']['startcost']-B['role']['startcost'])/2e5,
            A['role']['startcost']/5e6,2*(a['tier']=='C0')])
    use=[];matches=[]
    for block in range(b):
        inds=range(n*block,n*(block+1))
        group={k:[i for i in inds if k in data[i]['cases']] for k in ('E1','S1','M1','M3','E2','S2','M2','M6','M8')}
        for role in ('E1','S1'):
            targets=group[role][:t]
            if not targets:continue
            for target in targets:use.append((target,role))
            for k in ['M1','M3']:
                other=group[k]
                if not other:continue
                a=np.vstack([stats(i,role) for i in targets]);z=np.vstack([stats(i,k) for i in other])
                cost=cdist(a,z)
                same=np.equal.outer(targets,other)
                cost+=same*10.
                # only reuse when within-block pool is smaller than target count
                nt=(len(targets)+len(other)-1)//len(other)
                rows,cols=linear_sum_assignment(np.hstack([cost+5*q for q in range(nt)]))
                for u,v in zip(rows,cols):
                    w=v%len(other);i=targets[u];j=other[w]
                    matches.append(dict(i=i,kind=role,ci=j,control=k,block=block,cost=cost[u,w],same=i==j,target=a[u].tolist(),reference=z[w].tolist()))
                    use.append((j,k))
        for k in ['M2','M6','M8','E2','S2']:
            use.extend((j,k) for j in group[k][:max(2,t//4)])
    chosen=sorted(set(use))
    table(R/tag/'matches.parquet',matches)
    table(R/tag/'selection.csv',[dict(i=i,kind=k,tier=data[i]['cases'][k]['tier'],block=data[i]['block'],m=data[i]['m']) for i,k in chosen])
    print('selected',dict(Counter(k for i,k in chosen)))
    return chosen
def condition(x,l,g,r,attempts=40):
    base=gp3(x);d=dist(x);c,n,j=g['c'],g['n'],g['j']
    # move previously visited remote points only. The whole remaining subproblem is fixed.
    fixed=set([0,c,n,j,g['u'],g['v'],*g['C']]);ix=np.array(sorted(fixed))
    for q in [0,c,n,j]:fixed.update(d[q].argsort()[:5])
    free=np.array(sorted(set(range(len(x)))-fixed))
    y0=np.asarray(x,dtype='d');best=None;neutral=None;log=Counter()
    baseknn=np.argsort(d[[0,c,n,j]],axis=1)[:,1:5]
    for k in range(attempts):
        y=y0.copy();mode=k%5
        for side in (0,1):
            ids=free[l[free]==side]
            if not len(ids):continue
            z=y0[ids];center=z.mean(0)
            if mode in (0,1):
                k0=r.integers(2,6)
                hubs=r.choice(ids,min(k0,len(ids)),replace=False)
                point=y0[hubs][cdist(z,y0[hubs]).argmin(1)]
                y[ids]=point+(z-point)*r.uniform(.12,.72)
            elif mode==2:
                y[ids]=center+(z-center)*r.uniform(1.02,1.5)
            elif mode==3:
                a=r.uniform(-.5,.5);y[ids]=center+(z-center)@np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
            else:y[ids]=z+r.uniform(-.015,.015,2)
        y=(np.rint(y.clip(0,1)*2**23)/2**23).astype('f');y[list(fixed)]=x[list(fixed)]
        if len(np.unique(y,axis=0))!=len(y):log['duplicate']+=1;continue
        dy=dist(y)
        if not np.array_equal(np.argsort(dy[[0,c,n,j]],axis=1)[:,1:5],baseknn):log['local']+=1;continue
        lab=split(y)[0]
        if not np.array_equal(l[ix],lab[ix]):log['cut']+=1;continue
        assert np.array_equal(d[np.ix_(ix,ix)],dy[np.ix_(ix,ix)])
        o=gp3(y);dh=o['h']-base['h']
        rms=float(np.sqrt(((y-x)**2).sum(1).mean()))
        z=dict(x=y,l=lab,gp=o,op=mode,dh=dh,rms=rms)
        log['accepted']+=1
        if abs(dh)<.006 and abs(base['F']-o['F'])<.02 and np.max(abs(o['z']-base['z']))<.22:
            if neutral is None or rms>neutral['rms']:neutral=z
        if abs(dh)<.03:continue
        score=abs(dh)+10*(o['H']!=base['H'])
        if best is None or score>best[0]:best=(score,z)
    if best is None:return None,neutral,log
    return best[1],neutral,log
def record(i):
    row=read(output(TAG,'swap',i));x=np.asarray(row['x'],'f');l=np.asarray(row['l'])
    out={};d=dist(x);w=vp(d,[0]);opt=length(d,w)
    for kind in chosen[i]:
        g=row['cases'][kind]
        if kind not in ['E1','S1']:continue
        y,z,log=condition(x,l,g,rng('geo',TAG,i,kind))
        changes={}
        for name,j in [('treatment',y),('neutral',z)]:
            if j is None:continue
            dy=dist(j['x']);o=vp(dy,[0])
            j.update(w=o,opt=length(dy,o))
            for a in g['pair']:
                for e in [None,g['e']] if g['e'] else [None]:
                    a0=a['role' if e is None else 'edge']
                    b=details(dy,j['l'],np.asarray(a['p']),np.asarray(a0['u']),g['n'],g['j'],e)
                    assert all(a0[k]==b[k] for k in ['price','local','T','T0','future','best','gamma','advantage'])
                    assert np.array_equal(np.asarray(a0['cost'])-a0['V'],b['cost']-b['V'])
            changes[name]=j
        out[kind]=dict(variants=changes,attempts=log)
    return dict(i=i,w=w,opt=opt,geo=out)
def main(tag):
    global TAG,chosen
    TAG=tag;sel=select(tag);chosen={}
    for i,k in sel:chosen.setdefault(i,[]).append(k)
    batch(tag,'geo',record,sorted(chosen))
    counts=Counter()
    data=[];b,n,t,h=DESIGNS[tag];seen=Counter()
    for i,k in sel:
        if k not in ['E1','S1']:continue
        a=read(output(tag,'geo',i))['geo'][k]['variants']
        if 'treatment' not in a:continue
        y=a['treatment'];a0=read(output(tag,'swap',i))['gp']
        kind='cross' if a0['H']!=y['gp']['H'] else 'dose'
        counts[k+'_'+kind]+=1
        data.append(dict(i=i,kind=k,comparison=kind,block=i//n,dh=y['dh'],has_neutral='neutral' in a))
    table(R/tag/'geometry.csv',data)
    print(dict(counts))
if __name__=='__main__':main(sys.argv[1])
