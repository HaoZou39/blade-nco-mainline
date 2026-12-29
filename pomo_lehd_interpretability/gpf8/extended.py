"""Additional socket counts, reference-port controls, calibrated stage budgets, and retrospective pool truth."""
from .exact import dist
from .anchors import *
from .bounds import pool,public,eligible,groups
from .paired import allrec
from . import net
from .preflight import label
def wider(i):
    tag=ctx.TAG;d=distance(ctx.X[i]);l=ctx.L[i,0];rec=read(output(tag,'anchors',i))
    logs=[]
    for k in 'LP':
        for u in rec[k]['records']:
            B=u['B'];m=u['m'];p=np.array(u['p']);n=u['n'];j=u['j'];c=u['c']
            if m<5 or len(p)<4 or u['role']!='E1':continue
            if not u['same']:continue
            rr=rng('wider',tag,i,k,m)
            swaps=u['trials'][:48]
            for tier,r in [('C2',2),('C3',3),('C4',0)]:
                tried=set();accepted=False
                for it in range(32):
                    A=p.copy()
                    if r:
                        if len(swaps)<r:break
                        q=rr.choice(swaps,r,replace=False)
                        vs=[h['v'] for h in q];us=[h['u'] for h in q]
                        if len(set(vs))!=r or len(set(us))!=r:continue
                        A[[h['slot'] for h in q]]=vs
                        C=sorted(set(B['u'])-set(vs))
                        if len(C)<3 or not all(geomok(d,c,n,j,C,h,1) for h in vs+us):continue
                    else:
                        idx=int(rr.integers(1,len(p)-2));A[0],A[idx]=A[idx],A[0]
                    if tuple(A) in tried:continue
                    tried.add(tuple(A));assert len(np.unique(A))==len(A)
                    w=vp(d,A);v=length(d,w);rec0=dict(k=k,tier=tier,p=A,step=u['step'],w=w,V=v,n=n,j=j,match=False,wrong=False)
                    if w[len(p)]==n and not degree(l,w)[n]:
                        q=full(d,l,A,n,j,known=w)
                        if strict(q,B):rec0.update(match=True,A=q,B=B,original=p);accepted=True
                    logs.append(rec0)
                    if accepted or len(tried)>=5:break
    return dict(i=i,log=logs)
def posterior(i):
    z=CASE[i];x=z['x'];d=dist(x);l=np.array(z['l']);omega,C=pool(z);p=np.array(z['pair'][0]['p'])
    A=z['pair'][0]['role'];n,j=z['n'],z['j'];ans=[]
    if z['kind']=='M1':return dict(pid=i,post=[])
    e=tuple(z['edge']) if z['edge'] else None
    for v in omega:
        y=p.copy()
        if v!=z['u']:y[y==v]=z['u']
        w=vp(d,y);obj=dict(v=v,w=w[len(p):],V=length(d,w),reverse=False)
        if w[len(p)]==j:
            b=full(d,l,y,n,j,e,known=w)
            if b:
                valid=bool(strict(A,b))
                if valid and e:
                    wa=vp(d,p);valid=short_signature(l,p,wa,d,n,[])[0]==short_signature(l,y,w,d,n,[])[0]
                obj.update(reverse=valid,B=b)
        if v==z['v']:assert obj['reverse']
        ans.append(obj)
    return dict(pid=i,post=ans)
def readbound(tag):
    root=R/tag;out=[]
    for idx,z in enumerate(groups(tag,eligible)):
        f=read(root/f'bounds/v{idx}.json.gz')
        for y in f:
            g=z[y['index']];pid=g['pid']
            if g['kind']=='M1':continue
            vals=read(output(tag,'posterior',pid))['post']
            assert len(vals)==len(y['values'])
            orig=y['values'][0][1]
            for (node,margin,act,tie,alt),w in zip(y['values'],vals):
                assert w['v']==node
                out.append(dict(pid=pid,k=y['k'],node=node,reverse=w['reverse'],delta=orig-margin,margin=margin,hit=act==g['j'],tie=tie,flip=orig>0>margin))
    table(root/'posterior.parquet',out)
@net.torch.inference_mode()
def forward(tag,ids):
    net.init();packs=defaultdict(list);tot=Counter();out=[]
    for i in ids:
        y=read(output(tag,'wider',i))
        for q in y['log']:
            tot[q['tier'],q['k'],q['match']]+=1
            if q['match']:
                for h,p in enumerate([q['p'],q['original']]):packs[len(p)].append((i,q,p,h))
    for size,tasks in packs.items():
        for st in range(0,len(tasks),128):
            sub=tasks[st:st+128];ix=net.padded(len(sub))
            x=ctx.X[[q[0] for q in sub]][ix];p=np.array([q[2] for q in sub])[ix]
            for k in 'LP':
                u,sc,a,tie=public(k,x,p)
                for h,(i,y,p0,s) in enumerate(sub):
                    n,j=y['n'],y['j'];side=y['AB'[s]]
                    v=dict(zip(u[h],sc[h]));d=dist(ctx.X[i]);r=length(d,vp(d,np.r_[p0,a[h]]))-side['V']
                    out.append(dict(i=i,step=y['step'],src=y['k'],k=k,tier=y['tier'],h=s,n=n,j=j,M=v[n]-v[j],action=a[h],r=r,tie=tie[h]))
    table(R/tag/'wider.parquet',out);table(R/tag/'wider_counts.csv',[dict(tier=t,src=k,hit=w,n=n) for (t,k,w),n in tot.items()])
def main(tag):
    global CASE
    setup(tag);ids=ctx.M.index[ctx.M.rank_draw<(4 if tag in ['pilot','dev','cal','novel'] else 10)].tolist()
    batch(tag,'wider',wider,ids)
    CASE={z['pid']:z for z in allrec(tag) if eligible(z)}
    batch(tag,'posterior',posterior,CASE.keys())
    readbound(tag);forward(tag,ids)
if __name__=='__main__':main(sys.argv[1])
