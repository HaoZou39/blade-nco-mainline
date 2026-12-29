"""Cross-check supplements directly from integer witnesses and physical first scores."""
from .base import *
from scipy.spatial.distance import cdist
from collections import Counter
from .statistics import Boot
def physical(t):
    root=R/t;reg=tab(root/'companion85.parquet')
    auc=Boot(t,'companion_physical',int(tab(root/'swap_index.csv').block.max())+1)
    out=[]
    for r in reg.itertuples():
        d=read(root/'swap'/f'{r.i}.json.gz');c=d['cases'][r.kind]
        q=read(root/'companion'/f'{r.i}.json.gz')['cases'][r.kind]['variants']['total']
        x=np.asarray(d['x']);z=np.asarray(q['x'])
        ids=[0,c['c'],c['n'],c['j']]
        def local(x):return np.argsort(np.rint(cdist(x[ids],x)*1.e6),axis=1,kind='stable')[:,:5]
        ix=local(x);assert np.array_equal(ix,local(z))
        fixed=(x[ix]==z[ix]).all((1,2))
        out.append(dict(i=r.i,kind=r.kind,all4=fixed.all(),local3=fixed[1:].all(),home=fixed[0]))
    f=pd.DataFrame(out);table(root/'companion_knn.parquet',f)
    for k in ['E1','S1']:
        a=tab(root/f'companion_geo_{k}.parquet').merge(f,on=['kind','i'])
        for s in ['all4','local3']:
            v=a[(a.group=='cross')&a[s]]
            for z in ['response','both','loss','reg','disc','price_changed']:
                w=v.groupby(['i','block'])[z].mean().reset_index()
                auc.mean(k+'_'+s+'_'+z,w,z,dict(response='SD',loss='pp',reg='integer').get(z,'probability'))
    auc.save()
    print(t,len(f),f.all4.sum(),f.local3.sum())
def validate(t):
    root=R/t
    summary=read(root/'companion_done.json')
    assert summary['model']==digest(SRC/'companion_score.py') and summary['original']==digest(root/'primary.csv')
    assert read(root/'companion_forward.json')['params']==read(root/'native.json')['params']
    data=tab(root/'companion_behavior.parquet')
    assert data.M.equals(data.reverse_margin)
    index=data.set_index(['i','kind','variant','side','k'])
    assert index.index.is_unique
    b=tab(root/'behavior.parquet')
    b=b[(b.view=='0')&(b.variant=='original')&(b.kind.isin(['E1','S1']))&(b.tier=='C1')].set_index(['i','kind','side','k'])
    l=read(R/'dev/localize.json')
    comp=tab(root/'detail_companion.csv')
    hits=Counter();scale={'L':l['L_scale'],'P':l['P_scale']}
    def matrix(x,y):
        d=np.rint(cdist(x,x)*1e6).astype('i8')
        assert len(set(y['w']))==len(x) and value(d,y['w'])==y['opt']
        return d
    def value(d,t):return int(d[t,np.roll(t,1)].sum())
    agg=[]
    for src in sorted((root/'companion').glob('*.json.gz')):
        f=read(src);i=f['i'];base=read(root/'swap'/src.name);geo=read(root/'geo'/src.name);hits['roots']+=1
        d0=matrix(base['x'],geo)
        for kind,case in f['cases'].items():
            g=base['cases'][kind];n,j,c=g['n'],g['j'],g['c']
            for typ,u in case['variants'].items():
                d=matrix(u['x'],u) if typ=='total' else d0
                pairs=u['pair'];hits[typ]+=1
                a,h=[set(z['role']['u']) for z in pairs]
                assert len(a-h)=={'total':1,'C2':2,'C3':3,'C4':0}[typ] and len(a)==len(h)==g['m']
                assert (pairs[0]['p'][0]!=pairs[1]['p'][0])==(typ=='C4')
                dkeys=[n,j,c]
                assert np.array_equal(d[np.ix_(dkeys,dkeys)],d0[np.ix_(dkeys,dkeys)])
                moves=[]
                for side,y in enumerate(pairs):
                    p=y['p'];target=y['edge'] or y['role'];U=target['u']
                    assert sorted(p+U)==list(range(100)) and p[-1]==c
                    assert target['price']*(2*side-1)>0
                    costs=dict(zip(U,target['cost']));opt=[n,j][side]
                    assert costs[opt]==min(costs.values()) and list(costs.values()).count(costs[opt])==1
                    assert target['T']==costs[n]-costs[j]==target['future']-(d[c,j]-d[c,n])
                    if side:assert target['N0']<target['D0']
                    for k in 'LP':
                        row=index.loc[i,kind,typ,side,k];orig=b.loc[i,kind,side,k]
                        assert row.home==p[0] and row.a in U and row.reg==costs[row.a]-costs[opt]
                        tail=list(row['tail'])
                        assert set(tail)==set(U) and row.a==tail[0] and value(d,p+tail)==row.tour
                        hits['decisions']+=1
                        if typ=='total':
                            sg=int(np.sign(row.h-orig.h))
                            if int(row.H)!=int(orig.H):
                                moves.append((row.M-orig.M)*sg*(1-2*side)/scale[k]/2)
                if moves:agg.append(dict(kind=kind,i=i,delta=sum(moves)))
    assert hits['decisions']==summary['rows']==len(index)
    for kind,g in pd.DataFrame(agg).groupby('kind'):
        r=comp[(comp.kind==kind)&(comp.typ=='total')&(comp.k=='avg')&(comp.band=='cross')].iloc[0]
        assert len(g)==r.n and abs(g.delta.mean()-r.response)<1e-10
    save(f'independent_replay/companion_{t}.json',dict(hits),pretty=True)
    print(t,dict(hits))
if __name__=='__main__':
    for t in ['confirm','replica','ood']:
        validate(t);physical(t)
