"""Other sizes, 8 by 8 continuation, all starts, real diagnostics and frozen checkpoint sensitivity."""
from .paired import *
from .panels import points,families
from . import net
from scipy.spatial.distance import cdist
from .suffix import details
from .oracle import trace_tail
from .bounds import public
def scaleopt(i):
    d=dist(SCALE[i]);w=vp(d,[0])
    return dict(w=w,v=length(d,w),hash=hash_arr(d))
def scale(tag):
    global SCALE
    dst=R/tag
    if tag not in ('pilot','confirm','replica','ood'):return
    p=dst/'scale.npz'
    if not p.exists():
        cpuinit();SCALE=[];data=[]
        for n in (50,150,200):
            for b in range(4 if tag=='pilot' else 16):
                xy,f=points(KEY+'/scale/'+tag+f'/{n}/{b}',0,8 if tag=='pilot' else 32,n)
                ix=f.index[f.family==families[b%4]]
                for i in ix:
                    data.append(dict(i=len(SCALE),family=f.family[i],block=b,n=n))
                    SCALE.append(xy[i])
        batch(tag,'scaleopt',scaleopt,range(len(SCALE)))
        table(dst/'scale.csv',data);npz(p,**{str(i):x for i,x in enumerate(SCALE)})
    net.init();data=load(p);rows=[]
    for n,group in tab(dst/'scale.csv').groupby('n'):
        xs=np.stack([data[str(i)] for i in group.i])
        for k in 'PL':
            ts=roll(xs,k)
            for i,y,x in zip(group.i,ts,xs):
                d=dist(x);opt=read(output(tag,'scaleopt',i))['v'];cost0=length(d,y)
                assert cost0>=opt
                vals=[cost0-length(d,vp(d,y[:-m])) for m in (5,8,12)]
                rows.append(dict(i=i,k=k,n=n,cost=cost0,opt=opt,gap=100*(cost0/opt-1),t=y.tolist(),residual=vals))
    table(dst/'scale.parquet',rows)
def common_pair(x,p,d,pid):
    s,c=p[0],p[-1];u=np.setdiff1d(np.arange(len(x)),p);order=u[np.argsort(d[c,u],kind='stable')]
    n,j=order[:2];v=order[-1]
    if d[c,n]==d[c,j]:return
    C=np.setdiff1d(u,[v]);pool=[a for a in p[1:-2] if d[c,a]>d[c,j]]
    if not pool:return
    a0=min(pool,key=lambda i:(int(d[i,v]),int(i)));a=p.copy();a[a==a0]=v
    pairs=[]
    for y in [a,p]:
        uu=np.setdiff1d(np.arange(len(x)),y)
        v0=tailinfo(d,y)[2]
        pairs.append(dict(p=y,role=dict(u=uu,cost=v0,V=v0.min(),best=uu[v0==v0.min()])))
    return dict(pid=pid,pair=pairs,x=x,n=n,j=j,u=a0,v=v,m=len(u),c=c)
def edit_one(obs,k,bs=128):
    e=Engine(k,obs,bs=bs);e.audit()
    y=e.z;chg=-.25*e.dy(y)
    raw,h=e.edit(chg);t=e.u.gather(1,e.project(raw).softmax(1).argmax(1,keepdim=True))[:,0]
    old=e.u[e.r,e.base.softmax(1).argmax(1)]
    return e.cpu(t),e.cpu(old),e.cpu(e.gather(e.raw)),e.cpu(e.gather(raw))
@torch.inference_mode()
def multi(tag):
    init();root=R/tag;x=inputs(tag)['x'];df=meta(tag)
    ix=df.sort_values(['rank_draw','blockno']).i.to_numpy()[:8 if tag=='pilot' else 128]
    opt=np.array([read(output(tag,'lines',i))['opt'] for i in ix]);rows=[];cross=[];changes=[]
    for k in 'PL':
        for j0 in range(0,len(ix),16):
            sample=ix[j0:j0+16];xx=x[sample];b=len(xx)
            starts=np.array([np.r_[0,1,2,rng('starts',tag,i).permutation(np.arange(3,100))] for i in sample])
            t=roll(np.repeat(xx,100,axis=0),k,starts.reshape(-1,1)).reshape(-1,100,100)
            v8=np.stack([d4(xx.astype('d'),w).astype('f') for w in range(8)],1)
            y=roll(v8.reshape(-1,100,2),k).reshape(-1,8,100)
            assert np.array_equal(t[:,0],y[:,0])
            eta=t.copy();tasks=[]
            for i,h in enumerate(sample):
                d=dist(xx[i])
                for step in range(100):
                    z=common_pair(xx[i],t[i,step,:92],d,f'{i}-{step}')
                    if z:tasks.append(z)
            for b0 in range(0,len(tasks),64):
                obs=tasks[b0:b0+64];a,u,mb,ma=edit_one(obs,k)
                pref=[];idx=[]
                for s,z in enumerate(obs):
                    i,h=map(int,z['pid'].split('-'));assert u[s,1]==t[i,h,92]
                    if a[s,1]!=u[s,1]:
                        idx.append((i,h));pref.append(np.r_[t[i,h,:92],a[s,1]])
                    changes.append(dict(i=sample[i],k=k,start=starts[i,h],a=a[s,1],old=u[s,1],M=mb[s,1,0]-mb[s,1,1],M1=ma[s,1,0]-ma[s,1,1]))
                if pref:
                    out=roll(xx,k,pref,ids=[i for i,h in idx])
                    for (i,h),w in zip(idx,out):eta[i,h]=w
            for i,rootid in enumerate(sample):
                d=dist(xx[i]);v=opt[j0+i]
                for count in [1,3,8,25,100]:
                    for typ,paths in [('starts',t[i,:count]),('edited',eta[i,:count]),('D4',y[i])]:
                        if typ=='D4' and count!=8:continue
                        cost0=np.array([length(d,path) for path in paths]);assert min(cost0)>=v
                        rows.append(dict(i=rootid,k=k,n=count,kind=typ,opt=v,mean=100*(cost0.mean()/v-1),best=100*(cost0.min()/v-1),worst=100*(cost0.max()/v-1),vals=cost0))
            for m in [8,25,50,75]:
                all0=np.tile(np.arange(b),64);source=np.repeat(np.repeat(np.arange(8),8),b);target0=np.tile(np.repeat(np.arange(8),b),8)
                prefix=y[all0,source,:100-m];z=roll(v8[all0,target0],k,prefix)
                for h,(i,s,t0) in enumerate(zip(all0,source,target0)):
                    if s==t0:assert np.array_equal(z[h],y[i,s])
                    d=dist(xx[i]);v=opt[j0+i];v0=length(d,y[i,s]);v1=length(d,z[h]);assert v1>=v
                    cross.append(dict(i=sample[i],k=k,src=s,dst=t0,m=m,margin=100*(v1-v0)/v,gap=100*(v1-v)/v,change=y[i,s,-m]!=z[h,-m],suffix=z[h,-m:]))
            npz(root/f'multi/{k}{j0}.npz',ids=sample,starts=starts,T=t,D=y,edited=eta)
    table(root/'multi.parquet',rows);table(root/'cross8.parquet',cross);table(root/'starts_edit.parquet',changes)
    verify()
@torch.inference_mode()
def real():
    check('real');init();df=tab(V6/'run/real/data.parquet');assert len(df)==46
    result=[];local=[]
    for a in df.itertuples():
        f=load(V6/f'run/real/input/{a.i}.npz');x=f['x'].astype('f');d=np.floor(cdist(f['raw'],f['raw'])+.5).astype('i8')
        assert hash_arr(f['x'])==a.coord and np.array_equal(d,f['d'])
        for k in 'LP':
            dest=Z/f'real/{a.i}_{k}.json'
            if not dest.is_file():
                y=roll(x[None],k,bs=1)[0];c=length(d,y);assert c>=a.opt
                tau=[]
                for m in (5,8,10,12):
                    p=y[:-m];u,dp,vals=tailinfo(d,p);w=trace_tail(d,p,u,dp,[vals.argmin()])[0]
                    assert length(d,w)==vals.min()<=c
                    tau.append(dict(m=m,V=vals.min(),w=w,r=vals[list(u).index(y[-m])]-vals.min(),all=vals,ids=u))
                save(dest,dict(i=a.i,k=k,name=a.id,n=a.n,opt=a.opt,t=y,cost=c,gap=100*(c/a.opt-1),same_tour=np.array_equal(y,f[k]),coord=a.coord,tau=tau))
            row=read(dest);result.append({key:q for key,q in row.items() if key!='tau'})
            y=np.asarray(row['t'])
            for m in (8,10,12):
                rec=common_pair(x,y[:-m],d,f'R{a.i}{k}{m}')
                if not rec:continue
                for k0 in 'LP':
                    u,o,b,h=edit_one([rec],k0,2)
                    for i0,q in enumerate(rec['pair']):
                        v=q['role'];val=dict(zip(v['u'],v['cost']));ac=o[0,i0];new=u[0,i0]
                        local.append(dict(i=a.i,src=k,k=k0,m=m,side=i0,act=ac,new=new,r=val[ac]-v['V'],r1=val[new]-v['V'],M=b[0,i0,0]-b[0,i0,1],M1=h[0,i0,0]-h[0,i0,1]))
                break
    assert len(result)==92
    table('tsplib46.parquet',result);table('tsplib46_local.parquet',local);verify()
def scores(mo,xx,seq,decision):
    b,n=xx.shape[:2];r=torch.arange(b,device=xx.device);dec=mo.decoder
    h=mo.encoder(xx)
    H=dec.model_params['head_num'];A=dec.model_params['qkv_dim']
    Q=dec.Wq_first(h)[r,seq[:,0]][:,None]
    K=heads(dec.Wk(h),H);V=heads(dec.Wv(h),H)
    mask=torch.ones((b,n),device=xx.device,dtype=torch.bool);mask.scatter_(1,seq,False)
    t=seq[:,-1];p=[seq]
    for j in range(seq.size(1),n):
        q=heads(Q+dec.Wq_last(h)[r,t][:,None],H)
        logits=(q@K.transpose(-1,-2))*A**-.5
        w=logits.masked_fill(~mask[:,None,None],-torch.inf).softmax(-1)
        z=dec.multi_head_combine((w@V).transpose(1,2).flatten(2))
        y=(z@h.transpose(1,2))[:,0]/np.sqrt(128)
        u=(torch.arange(n,device=xx.device)[None]+n*(~mask)).sort(1).values[:,:n-j]
        score=10*y.gather(1,u).tanh()
        t=u[r,score.softmax(1).argmax(1)]
        if decision:return array(t),array(y)
        mask[r,t]=False;p.append(t[:,None])
    return array(torch.cat(p,1))
@torch.inference_mode()
def epochs(tag):
    init();saved=Path(read('run_manifest.json')['model']['P']['path']);out=[]
    for p in sorted(saved.parent.parent.glob('saved_tsp100*/checkpoint-*.pt')):
        obj=torch.load(p,map_location='cpu',weights_only=True);epoch=obj['epoch']
        mo=deepcopy(model('P',0));mo.load_state_dict(obj['model_state_dict'],strict=True);mo.eval().requires_grad_(False)
        data=[];sha0=digest(p)
        for g in groups(tag,lambda z:z['src']=='C' and z['kind'] in ['E1','S1','M1','M3']):
            pairs=[(z,h) for h in (0,1) for z in g];sel=padded(len(pairs))
            x=np.array([z['x'] for z,h in pairs],'f');pr=np.array([z['pair'][h]['p'] for z,h in pairs])
            a,b=scores(mo,tensor(x[sel]),tensor(pr[sel]),True)
            for i,(z,h) in enumerate(pairs):
                y=z['pair'][h]['role'];r=y['cost'][y['u'].index(a[i])]-y['V']
                data.append(dict(epoch=epoch,pid=z['pid'],block=z['block'],tier=z['tier'],kind=z['kind'],side=h,a=a[i],M=b[i,z['n']]-b[i,z['j']],r=r*100/z['opt'],hit=r==0))
        df=pd.DataFrame(data);out.append(df)
        if sha0==digest(saved):
            native=tab(R/tag/'behavior.parquet').query("k=='P' and view=='0'").set_index('pid')
            for h,k in enumerate(['actionA','actionB']):
                q=df[df.side==h];assert np.array_equal(native.loc[q.pid,k],q.a)
    table(R/tag/'snapshots.parquet',pd.concat(out,ignore_index=True));verify()
if __name__=='__main__':
    tag=sys.argv[1];check(tag);scale(tag);multi(tag)
    if tag in ('confirm','replica'):epochs(tag)
    if tag=='confirm':real()
