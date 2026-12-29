"""Within-root prefix-cost controls and independently generated finite-grid resource challenges."""
from .oracle import distance,degree
from .paired import *
from .anchors import ctx,setup,active_sets
from .prices import shortsets
from .panels import split
from .suffix import details,paired as evdp,unpack
from .bounds import public
from .jobs import batch
from .oracle import trace_tail
from .exact import arc,spent
from itertools import combinations
from collections import Counter
def alternative(z):
    a,b=z['pair'];p=np.array(a['p']);q=np.array(b['p']);d=dist(z['x']);diff=np.flatnonzero(p!=q)
    if len(diff)!=1 or diff[0]==0 or len(p)<6:return None
    h=diff[0];free=np.setdiff1d(np.arange(1,len(p)-2),[h]);v=z['v'];u=z['u']
    delta=d[p[free],v]-d[p[free],u]
    ix=np.triu_indices(len(free),1);val=delta[ix[0]]+delta[ix[1]]
    use=np.flatnonzero(val!=0 if z['tier']=='C0' else val==0)
    if not len(use):return None
    i=use[np.argmin(abs(val[use]))]
    left=free[ix[0][i]];right=free[ix[1][i]]
    keep=np.delete(np.arange(1,len(p)-2),np.flatnonzero(np.isin(np.arange(1,len(p)-2),[left,right,h])))
    seq=np.r_[0,left,h,right,keep,len(p)-2,len(p)-1]
    assert len(np.unique(seq))==len(p)
    aa=p[seq];bb=q[seq]
    assert (spent(d,aa)==spent(d,bb))==(z['tier']=='C1')
    assert set(p)==set(aa) and set(q)==set(bb) and np.array_equal(aa[-2:],bb[-2:])
    return aa,bb
def tiny(i):
    # Eight-unit grid increases the chance of exact, independently verifiable equal solutions.
    g=rng('group-small',stage,i)
    n0=11;xy=g.choice(100,n0,False);x=np.stack([xy//10,xy%10],1).astype('f')/8
    x=x*.5
    d=dist(x);l=split(x)[0];B=shortsets(x,l)['nn5'];q=Counter()
    for it in range(32):
        order=g.permutation(np.arange(1,n0));p=np.r_[0,order[:4]];c=p[-1];a=p.copy()
        v=order[4];u=p[1];a[1]=v;C=order[5:]
        nn=C[np.argsort(d[c,C])];n=nn[0]
        if d[c,n]>=min(d[c,u],d[c,v],d[c,nn[1]]):continue
        q['eligible']+=1
        ua,fa,ca=tailinfo(d,a);ub,fb,cb=tailinfo(d,p)
        if sum(ca==ca.min())!=1 or ua[ca.argmin()]!=n:continue
        j=ub[cb.argmin()]
        if sum(cb==cb.min())!=1 or j==n or j==v:continue
        q['flip']+=1
        w=trace_tail(d,p,ub,fb,np.flatnonzero(cb==cb.min()),True)
        if len(w)<2:continue
        q['ties']+=1
        all_edges=[edges(t) for t in w];pool=sorted(e for e in B if set(e)<=set(C) and any(e in t for t in all_edges) and not all(e in t for t in all_edges))
        for size in [2,3]:
            for ee in combinations(pool,size):
                q['joint']+=1
                if not all(set(ee)&t for t in all_edges):continue
                if any(all((set(ee)-{e})&t for t in all_edges) for e in ee):continue
                q['minimal']+=1
                series=[]
                for pref,legal in [(a,ua),(p,ub)]:
                    ids=np.r_[legal,c,0];lookup={h:s for s,h in enumerate(ids)}
                    E=np.zeros((len(ids),len(ids)),np.int8)
                    for x0,y in ee:E[lookup[x0],lookup[y]]=E[lookup[y],lookup[x0]]=1
                    r=unpack(evdp(d[np.ix_(ids,ids)],E),legal,n,j,d[c,legal],spent(d,pref))
                    series.append(dict(p=pref,role=r))
                A,D=[z['role'] for z in series]
                if A['V0']!=A['V'] or D['V0'] is None or D['V0']<=D['V'] or not (A['restore'] and D['restore']):continue
                q['hit']+=1
                return dict(i=i,screen=q,hit=dict(pid=f'grid{i}',i=i,x=x,l=l,c=c,n=n,j=j,u=u,v=v,m=6,group=ee,pair=series,w=w))
    return dict(i=i,screen=q)
def counter(i):
    tag=ctx.TAG;l0=ctx.L[i];d=distance(ctx.X[i]);cou=read(output(tag,'lines',i));ans=[]
    for k in 'LP':
        tr=cou[k]['track'];t=ctx.T[k][i];raw=read(output(tag,'resources',i))[k]['a']['steps']
        for q in raw:
            j=q['j'];n=q['nn'];p=t[:j+1];u=t[j+1:]
            if not q['unique'] or n in q['best']:continue
            paths=active_sets(tr,t,j);e=np.array(paths)
            for label,l in enumerate(l0):
                if l[n]!=l[p[-1]]:continue
                code=[int(degree(l,w)[n]>0) for w in paths]
                if label==0:assert bool(q['B4'])==all(code)
                if all(code):ans.append([k,j,label,q['r'],n==u[0],q['B4'],q['B5']])
    return dict(i=i,results=ans)
@torch.inference_mode()
def forecast(tag,small):
    init();out=[];count=Counter();hit=defaultdict(list)
    for obs in groups(tag,lambda q:q['src']=='C' and q['kind'] in ['E1','S1']):
        cases=[]
        for z in obs:
            count[z['tier'],z['kind']]+=1
            alt=alternative(z)
            if alt is not None:cases.append((z,alt))
        if not cases:continue
        ids=padded(len(cases)*2);u=[(q,h) for q in range(len(cases)) for h in [1,0]]
        x=np.array([cases[i][0]['x'] for i,h in u],'f')[ids];p=np.array([cases[i][1][h] for i,h in u])[ids]
        for k in 'LP':
            legal,raw,a,ties=public(k,x,p)
            for idx,(i,h) in enumerate(u):
                z=cases[i][0];n,j=z['n'],z['j'];w=raw[idx];ix=list(legal[idx]);M=w[ix.index(n)]-w[ix.index(j)]
                out.append(dict(k=k,pid=z['pid'],tier=z['tier'],kind=z['kind'],p=p[idx],side=h,M=M,action=a[idx]))
    if out:
        q=pd.DataFrame(out);raw=pd.concat([tab(R/tag/f'raw_{k}.parquet',columns=['pid','side','view','k','M','action']) for k in 'LP'])
        q=q.merge(raw[raw.view=='0'],on=['pid','k','side'],suffixes=('','0'),validate='one_to_one')
        assert (q.action==q.action0).all() and (q.M-q.M0).abs().max()<.001
        table(R/tag/'cost_pairs.parquet',q)
    sel=[]
    for st in range(0,len(small),64):
        obs=small[st:st+64]
        for k in 'LP':
            e=Engine(k,obs);e.audit();raw=e.cpu(e.gather(e.raw));a=e.cpu(e.u[e.r,e.base.softmax(1).argmax(1)])
            edit=e.edit(-.25*e.dy(e.z))[0];t=e.cpu(e.u[e.r,e.project(edit).softmax(1).argmax(1)])
            for i,z in enumerate(obs):
                ma,mb=raw[i,:,0]-raw[i,:,1];nn=z['n'];j=z['j']
                sel.append(dict(k=k,pid=z['pid'],A=a[i,0],B=a[i,1],edit=t[i,1],MA=ma,MB=mb,cls=label(*a[i],nn,j,ma,mb),dose=norm(e.z)[e.idx[i,0]].item()))
    table(R/tag/'grid_behavior.parquet',sel)
    return count
def main(tag):
    global stage
    stage=tag;setup(tag)
    n=dict(pilot=128,cal=1024,confirm=4096,replica=2048,ood=512,novel=256)[tag]
    batch(tag,'grid',tiny,range(n));hits=[];counts=Counter()
    for i in range(n):
        z=read(output(tag,'grid',i));counts.update(z['screen'])
        if 'hit' in z:hits.append(z['hit'])
    batch(tag,'cuts',counter,range(len(ctx.X)))
    rows=[]
    for i in range(len(ctx.X)):
        v=read(output(tag,'lines',i))['opt']
        for k,j,label0,r,err,was,b5 in read(output(tag,'cuts',i))['results']:
            rows.append(dict(i=i,block=ctx.M.blockno[i],k=k,j=j,split=label0,rpp=100*r/v,error=err,original=was,b5=b5))
    table(R/tag/'cuts.parquet',rows)
    counts0=forecast(tag,hits);save(R/tag/'sensitivity.json',dict(grid=n,geometry=counts,cost_pairs={str(k):n for k,n in counts0.items()}))
if __name__=='__main__':main(sys.argv[1])
