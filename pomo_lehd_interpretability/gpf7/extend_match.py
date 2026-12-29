"""100-repeat secondary sensitivity on exactly the original matching support."""
from .resources import *
from .statistics import Boot
def work100(i):
    root=read(output(ctx.TAG,'resources',i));line=read(output(ctx.TAG,'lines',i))
    x=ctx.X[i];l=ctx.L[i,0];D=distance(x);B=shortsets(x,l)['100'];n=len(l)
    d=cdist(x,x);nb=d.argsort(1,kind='stable');rank=nb.argsort(1)
    scale=np.take_along_axis(d,nb[:,1:5],1).mean(1)
    geo=np.bincount(nb[:,1:4].ravel(),minlength=n)
    out=dict(i=i,hash=root['hash'],opt=line['opt'])
    for k in 'LP':
        t=ctx.T[k][i];order=np.argsort(t)
        a=root[k]['a'];seen=set(a['everU']);seenb=set(map(tuple,a['everB']))
        u=set(a['U']);b=set(map(tuple,a['B']));comp=line[k]['comp']
        stats=np.c_[order/n,x,geo/8,scale/d.mean()]
        def row(e):
            i1,j=e
            return np.r_[d[i1,j]/d.mean()*4,(rank[i1,j]+rank[j,i1])/10,min(order[i1],order[j])/n,(stats[i1]+stats[j])*.5]
        def draw(key,query,candidates,feat,fn,idx):
            ref=root[k]['null'][key]
            if len(ref['assignment'])!=20:return None
            g=rng('extra80',ctx.TAG,i,k,key)
            candidates=sorted(candidates)
            prices={};w=[];code={}
            for h in ref['sets']:
                group=sorted(h['set'] if key=='u' else map(tuple,h['set']))
                prices[tuple(group)]=h['price']
            actions=ref['assignment'].copy()
            entries=[dict(price=h['price'],group=h['set'],w=h['w']) for h in ref['sets']]
            for j,h in enumerate(entries):code[tuple(sorted(h['group'] if key=='u' else map(tuple,h['group'])))]=j
            lookup=lambda v:l[v] if key=='u' else l[v[0]]
            opts={z:[v for v in candidates if lookup(v)==lookup(z)] for z in query}
            delta={z:np.linalg.norm(np.stack([feat(v) for v in opts[z]])-feat(z),axis=1) for z in query}
            for repeat in range(80):
                r=set()
                for item in sorted(query):
                    ok=[j for j,v in enumerate(opts[item]) if v not in r]
                    scores=delta[item][ok];best=scores.argsort()[:5];p=1/(scores[best]+.03)
                    r.add(opts[item][ok[g.choice(best,p=p/p.sum())]])
                ident=tuple(sorted(r))
                if ident not in code:
                    a1=fn(D,l,comp,r);price=length(D,a1)-comp['cost'][idx]
                    assert 0<=price<=comp['parts'][idx]
                    code[ident]=len(entries);entries.append(dict(price=price,group=ident,w=a1))
                actions.append(code[ident])
            assert len(actions)==100
            return dict(sets=entries,ix=actions)
        out[k]=dict(u=draw('u',u,set(np.flatnonzero(degree(l,t)==0))-seen-u,lambda v:stats[v],fixed_u,1),
                    b=draw('b',b,B-eset(t)-b-seenb,row,fixed_b,3))
    return out
def run100(tag):
    setup(tag);batch(tag,'match100',work100,range(len(ctx.X)),workers=60)
    root=R/tag
    rows=[]
    for i in range(len(ctx.X)):
        h=read(output(tag,'match100',i))
        for k in 'LP':
            row=dict(i=i,k=k)
            for key in 'ub':
                z=h[k][key]
                if z:
                    p=np.array([z['sets'][j]['price']*100/h['opt'] for j in z['ix']])
                    row.update({key+'20':p[:20].mean(),key+'100':p.mean(),key+'distinct':len(z['sets'])})
            rows.append(row)
    f=tab(root/'roots.parquet').merge(pd.DataFrame(rows),on=['k','i']).merge(meta(tag)[['i','G','GP_P','blockno']].rename(columns={'blockno':'block'}),on='i')
    for key in 'ub':np.testing.assert_allclose(f[key+'20'],f['null'+key],equal_nan=True)
    table(root/'match100.parquet',rows)
    b=Boot(tag,'posthoc_match100',int(f.block.max()+1))
    for k,g in f.groupby('k'):
        for key in 'ub':
            a=g.copy();a['net']=a['z'+key]-a[key+'100']
            if tag=='ood' and k=='L':continue
            b.slope(k+'_'+key+'_',a,'G' if k=='L' else 'GP_P',['net','z'+key,key+'100'])
    b.save()
if __name__=='__main__':
    for tag in sys.argv[1:]:run100(tag)
