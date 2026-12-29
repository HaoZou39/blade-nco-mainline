"""Finite, geometry-only replacement certificates, written before pool validation."""
from .paired import *
def pool(z):
    n,j,c,u,v=[z[k] for k in 'njcuv'];p=z['pair'][0]['p'];d=dist(z['x'])
    C=sorted(set(z['pair'][0]['role']['u'])-{u});m=z['m']
    assert v in p[1:-2]
    pool=np.array([u,*p[1:-2]])
    for q in [n,j,c]:
        r=np.sort(d[q,[h for h in C if h!=q]])[z['protect']-1]
        pool=pool[d[q,pool]>r]
    assert u in pool and v in pool and pool[0]==u
    return pool,np.asarray(C)
def eligible(z):return z['primary'] and z['kind'] in ['E1','S1','M1']
def cert(z,e,h):
    pool0,C=pool(z);n,j,c,u,v=[z[k] for k in 'njcuv']
    ids=tensor(pool0);r=e.idx[h,0]
    a=e.logits[r];alpha=(a[:,ids]-torch.logsumexp(a[:,tensor(C)],1,keepdim=True)).sigmoid()
    val=e.v[r,:,ids]-e.gc[r,:,None]
    message=alpha[:,:,None]*val
    dh=(message*e.w[r,:,None]).sum(-1);max2=(alpha*norm0(e.w[r])[:,None]*norm0(val)).max(1).values
    x=e.h[r];g=e.gc[r]
    gl=e.W((g[:,None]+message).transpose(0,1).flatten(1))
    allscores=gl@x.T/np.sqrt(128)
    margin=allscores[:,n]-allscores[:,j];d0=dh.sum(0)
    raw0=(e.W(g.flatten())@x.T)/np.sqrt(128)
    err=(margin-raw0[n]+raw0[j]-d0).abs().max()
    assert err<1.e-8
    other=[h for h in C if h!=n];other0=allscores[:,n,None]-allscores[:,other]
    assert abs(float(margin[0]-e.raw[r,e.n[r]]+e.raw[r,e.j[r]]))<1.e-7
    z0=dict(pid=z['pid'],C=C,pool=pool0,d=array(dh),alpha=array(alpha),margin=array(margin),common=float(raw0[n]-raw0[j]),maxerror=float(err),size=len(ids),rn=array((other0<0).sum(1)),wins=int((other0.min(0).values>1.e-7).sum()))
    for name,idx in [('A',0),('B',list(pool0).index(v))]:
        for side,sgn in [('pos',1),('neg',-1)]:
            d=sgn*dh;initial=d[:,idx];D=(initial.sum()-d.sum(0)).max();B1=(initial-d.min(1).values).sum();B2=(initial.abs()+max2).sum()
            assert D<=B1+1.e-10 and B1<=B2+1.e-10
            z0[name+side]=[float(x) for x in [sgn*margin[idx],D,B1,B2]]
    return z0
def norm0(x):return x.norm(dim=-1)
@torch.inference_mode()
def write_bound(tag):
    dst=R/tag/'bounds'
    for k,obs in enumerate(groups(tag,eligible)):
        path=dst/f'b{k}.json.gz'
        if path.exists():continue
        e=Engine('P',obs,dbl=True)
        save(path,[cert(z,e,h) for h,z in enumerate(obs)])
    keys=sorted(dst.glob('b*.json.gz'))
    save(dst/'precheck.json',{f.name:digest(f) for f in keys})
def public(k,x,p):
    # Rebuild a complete physical state, including the original encoder for every proposal.
    E=tensor(x);h=nw.finish(k,nw.encode(k,E)[0]);bs=len(x);r=torch.arange(bs,device=h.device)
    p=tensor(p);first=p[:,0];current=p[:,-1]
    mask=torch.ones(h.shape[:2],dtype=torch.bool,device=h.device).scatter_(1,p,False)
    u=(torch.arange(h.shape[1],device=h.device)[None]+h.shape[1]*~mask).sort(1).values[:,:h.shape[1]-p.shape[1]]
    if k=='P':
        raw=nw.net.context(nw.net.pack(None,h),first[:,None],current[:,None],mask[:,None])['raw'][:,0].gather(1,u);score=10*raw.tanh()
    else:
        dec=nw.adapters['L'].model.decoder
        a=torch.cat([dec.embedding_first_node(h[r,first])[:,None],h[r[:,None],u],dec.embedding_last_node(h[r,current])[:,None]],1)
        for layer in dec.layers:a=layer(a)
        raw=dec.Linear_final(a)[:,1:-1,0];score=raw
    prob=score.softmax(1);act=u[r,prob.argmax(1)]
    return array(u),array(raw),array(act),array((prob==prob.max(1,keepdim=True).values).sum(1)>1)
def states(obs,certs):
    f=[]
    for i,(z,a) in enumerate(zip(obs,certs)):
        assert a['pid']==z['pid']
        for v in a['pool']:
            p=z['pair'][0]['p'].copy()
            if v!=z['u']:p[p.index(v)]=z['u']
            assert sorted(p+a['C']+[v])==list(range(100))
            f.append((i,v,p))
    return f
@torch.inference_mode()
def verify_bound(tag):
    dst=R/tag/'bounds';checks=read(dst/'precheck.json');rows=[]
    for k,obs in enumerate(groups(tag,eligible)):
        f=dst/f'b{k}.json.gz';assert checks[f.name]==digest(f)
        data=read(f);tasks=states(obs,data);qs=defaultdict(list)
        for st in range(0,len(tasks),BS):
            t=tasks[st:st+BS];ix=padded(len(t));p=np.array([a[2] for a in t])[ix];x=np.array([obs[g[0]]['x'] for g in t],'f')[ix]
            for policy in 'PL':
                u,r,act,tie=public(policy,x,p)
                for h,(i,v,_) in enumerate(t):
                    z=obs[i];n,j=z['n'],z['j'];sc=r[h];vals=dict(zip(u[h],sc))
                    qs[i,policy].append((v,float(vals[n]-vals[j]),int(act[h]),bool(tie[h]),float(vals[n]-max(vals[m] for m in data[i]['C'] if m!=n))))
        for i,(z,a) in enumerate(zip(obs,data)):
            for policy in 'PL':
                t=qs[i,policy];assert [q[0] for q in t]==a['pool']
                margin=np.array([q[1] for q in t]);b=a['pool'].index(z['v']);err=abs(margin-a['margin']).max() if policy=='P' else np.nan
                row=dict(pid=z['pid'],k=policy,size=len(t),minM=margin.min(),maxM=margin.max(),MA=margin[0],MB=margin[b],tie=sum(q[3] for q in t),all_n=sum(q[2]==z['n'] for q in t),never_flip=margin.min()>0 or margin.max()<0,always_above_common=all(q[4]>0 for q in t),error=err)
                if policy=='P':
                    assert err<.001
                    for a0 in ['Apos','Bpos','Aneg','Bneg']:
                        m,d,b1,b2=a[a0];extreme=margin.min() if a0.endswith('pos') else -margin.max()
                        for typ,y in zip(['D','B1','B2'],[d,b1,b2]):
                            safe=m>y+.001
                            if safe:assert extreme>0
                            row[a0+typ]=safe;row[a0+typ+'_slack']=m-y
                rows.append(row)
        save(dst/f'v{k}.json.gz',[dict(index=i,k=p,values=a) for (i,p),a in qs.items()])
    table(R/tag/'bounds.parquet',rows)
if __name__=='__main__':
    tag=sys.argv[1];check(tag);init();write_bound(tag);verify_bound(tag);verify()
