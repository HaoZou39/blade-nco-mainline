from .challenge import *
from .anchors import strict,bucket
from scipy.optimize import linear_sum_assignment
from collections import defaultdict
def select(tag):
    setup(tag);b,n,t,h=DESIGNS[tag]
    data=[read(output(tag,'swap',i)) for i in range(b*n)]
    keys=set(row['canonical'] for row in data)
    assert len(keys)==len(data)
    for root in (R,V7/'run',V6/'run'):
        for f in [*root.glob('*/views.csv'),*root.glob('*/swap_index.csv')]:
            if f==R/tag/'swap_index.csv':continue
            assert not keys&set(tab(f).canonical)
    assert not keys&set(tab(V6/'checks/ancestry.parquet',columns=['canonical']).canonical)
    table(R/tag/'swap_index.csv',[{s:r[s] for s in ('i','coord','canonical','family','block','m')} for r in data])
    def features(i,k):
        rec=data[i];g=rec['cases'][k];p,q=g['pair'];d=dist(rec['x']);c,a,j,u,v=[g[k] for k in 'cnjuv']
        return np.r_[g['m'],(d[c,j]-d[c,a])/40000,d[c,a]/1e5,d[c,j]/1e5,d[a,j]/1e5,d[0,c]/3e5,d[0,a]/3e5,d[0,j]/3e5,
            d[c,u]/3e5,d[c,v]/3e5,d[u,v]/2e5,abs(p['role']['startcost']-q['role']['startcost'])/5e4,
            [np.log1p(abs(z['role'][f])/10000) for z in [p,q] for f in ('T','advantage')]]
    use=set();matches=[]
    for b0 in range(b):
        ids=range(n*b0,n*(b0+1))
        group={k:[i for i in ids if k in data[i]['cases']] for k in ('E1','S1','M1','M3','M2','M6','M8','E2','S2','E1wide')}
        for k in ['M1','M3','M2','M6','M8','E2','S2','E1wide']:
            use.update((i,k) for i in group[k][:(t if k in ('M1','M3') else max(t//3,3))])
        for k in ['E1','S1']:
            a=group[k][:t]
            use.update((i,k) for i in a)
            for g in ['M1','M3']:
                if not a or not group[g]:continue
                cand=group[g]
                d=cdist(np.array([features(i,k) for i in a]),np.array([features(i,g) for i in cand]))
                d+=10*np.equal.outer(a,cand)
                r,c=linear_sum_assignment(np.hstack([d+q*5 for q in range(3)]))
                for ia,ib in zip(r,c%len(cand)):
                    use.add((cand[ib],g));matches.append(dict(i=a[ia],kind=k,block=b0,control=g,ci=cand[ib],dist=d[ia,ib]))
    table(R/tag/'selection.csv',[dict(i=i,kind=k,block=data[i]['block'],m=data[i]['m'],tier=data[i]['cases'][k]['tier']) for i,k in sorted(use)])
    table(R/tag/'matches.parquet',matches)
def optimum(i):
    x=read(output(TAG,'swap',i));d=dist(x['x']);w=vp(d,[0])
    return dict(i=i,w=w,opt=length(d,w))
def prep(tag):
    global TAG
    TAG=tag
    if tag=='novel':return
    select(tag);sel=tab(R/tag/'selection.csv')
    batch(tag,'opt',optimum,sel.i.unique())
    print(sel.groupby(['kind','tier']).size().to_string())
def nature(tag):
    vals=meta(tag);x=inputs(tag)
    for i,z in vals.iterrows():
        q=read(output(tag,'lines',i))
        doc=read(output(tag,'anchors',i))
        assert q['identity']==z.coord
        for src in 'LP':
            for h,hit in enumerate(doc[src]['records']):
                for ix,alt in enumerate(hit['out']):
                    ia=alt['index'];p=hit['p'];v=hit['trials'][ia]
                    ac=p.copy();ac[v['slot']]=v['v']
                    pair=[dict(p=ac,role=alt['A'],wait=alt['wait']),dict(p=p,role=hit['B'],wait=hit['wait'])]
                    main=bool(alt['main'] and alt['comp'] and alt['tier']=='C1' and alt['donor']==0)
                    primary=main and alt['kind']==hit['role']
                    if not (primary or (alt['main'] and (alt['kind']==hit['role'] or alt['donor']==0))):continue
                    pid=f'N{i}-{src}-{h}-{ix}'
                    yield dict(pid=pid,i=i,src=src,kind=alt['kind'],role=hit['role'],block=z.blockno,family=z.family,H=z.H,opt=q['opt'],m=hit['m'],n=hit['n'],j=hit['j'],c=hit['c'],u=v['u'],v=v['v'],step=hit['step'],edge=hit['edge'],tier=alt['tier'],main=main,primary=primary,pi=hit['pi'],donor=alt['donor'],comp=alt['comp'],arm=v['arm'],protect=v['protect'],extra=v['extra'],all_short_stable=v.get('all_short_stable'),x=x['x'][i],l=x['lab'][i,0],pair=pair)
def artificial(tag):
    if tag=='novel':return
    for i,group in tab(R/tag/'selection.csv').groupby('i'):
        r=read(output(tag,'swap',i));val=read(output(tag,'opt',i))
        for k in group.kind:
            g=r['cases'][k];pair=[dict(p=t['p'],role=t['edge'] or t['role'],wait=t['wait']) for t in g['pair']]
            yield dict(pid=f'C{i}-{k}',i=i,src='C',kind=k,role=k,block=r['block'],family=r['family'],H=r['gp']['H'],opt=val['opt'],m=g['m'],n=g['n'],j=g['j'],c=g['c'],u=g['u'],v=g['v'],step=99-g['m'],edge=g['e'],tier=g['tier'],main=True,primary=True,pi=1.,donor=0,comp=True,arm='challenge',protect=g['protect'],extra=0,x=np.asarray(r['x'],'f'),l=np.array(r['l']),pair=pair)
def pairs(tag):
    yield from artificial(tag);yield from nature(tag)
def checkpair(z):
    a,b=z['pair'];A=a['role'];B=b['role'];n,j=z['n'],z['j'];u,v=z['u'],z['v'];d=dist(z['x']);c=z['c']
    assert len(a['p'])==len(b['p']) and a['p'][-2:]==b['p'][-2:] and c==a['p'][-1]
    assert set(A['u'])-set(B['u'])=={u} and set(B['u'])-set(A['u'])=={v}
    for side in [a,b]:
        r=side['role'];p=side['p']
        assert len(p)+len(r['u'])==len(d)==len(set(p)|set(r['u'])) and spent(d,p)==r['startcost']
        assert r['T']==r['future']-r['local'] and d[c,j]-d[c,n]==r['local']
        assert np.flatnonzero(d[c,r['u']]==d[c,n]).size==1 and d[c,n]==min(d[c,r['u']])
    if z['kind'] in ('E1','S1'):
        assert strict(A,B) and A['best']==[n] and B['best']==[j]
def summary(z):
    d=dist(z['x']);c,n,j,u,v=[z[k] for k in 'cnjuv'];A,B=[q['role'] for q in z['pair']]
    row={k:y for k,y in z.items() if k not in ('x','l','pair','edge')}
    row.update(edge=str(z['edge']),stage=bucket(z['m']),a=int(d[c,j]-d[c,n]),dn=d[c,n],dnj=d[n,j],du=d[c,u],dv=d[c,v],uv=d[u,v],home=d[0,c],nhome=d[0,n],jhome=d[0,j],density=np.sort(d[c,B['u']])[:4].mean(),side=z['l'][c]==z['l'][v],costdelta=int(A['startcost']-B['startcost']),prefix=B['startcost'],cum=B['V']-z['opt'])
    for side,x in zip('AB',z['pair']):
        row['wait'+side]=min(x['wait'])
        for k in ['T','T0','future','price','gamma','advantage','V','startcost','local']:row[k+side]=x['role'][k]
    return row
def run(tag):
    prep(tag);out=[];lookup=defaultdict(list)
    for z in pairs(tag):
        checkpair(z);row=summary(z);out.append(row);lookup[z['m']].append(z)
    df=pd.DataFrame(out);assert df.pid.is_unique
    table(R/tag/'pairs.parquet',df)
    for m,y in lookup.items():save(R/tag/f'paired/m{m}.json.gz',y)
    print(df[df.primary].groupby(['src','kind','tier']).size().to_string())
if __name__=='__main__':run(sys.argv[1])
