# Adapted from read-only gpf6/net.py for the separate V8 workspace.
"""Frozen official model forward pass and on-policy continuation on legal physical prefixes."""
from .base import *
from ..gpf4.tensors import nw,initialize,tensor,array,torch,model,prep
from ..adapters import parameter_hash
BS=128
ready=False
def init():
    global ready
    if not ready:
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.manual_seed(1426);initialize()
        for a in nw.adapters.values():a.model.eval().requires_grad_(False)
        ready=True
    return verify()
def verify():
    m=read(V6/'locks/environment.json')
    for k,a in nw.adapters.items():
        assert a.checkpoint_sha==m['model'][k]['sha256']
        assert parameter_hash(a.model)==m['params'][k]['param']
        assert not a.model.training and not any(p.requires_grad for p in a.model.parameters())
    return dict(device=torch.cuda.get_device_name(),batch=BS,precision='float32_no_tf32',params={k:parameter_hash(a.model) for k,a in nw.adapters.items()})
def padded(n,bs=BS):return np.minimum(np.arange(bs),n-1)
def validate(p,t):
    assert all(np.array_equal(t[i,:len(v)],v) for i,v in enumerate(p))
    assert (np.sort(t,axis=1)==np.arange(t.shape[1])).all()
@torch.inference_mode()
def one(x,k,pref,mode='tour',bs=BS):
    """mode tour=finish, full=finish and every masked score, one=just next physical score, trace=replay a given tour."""
    b,n=x.shape[:2];idx=padded(b,bs)
    length=np.array(list(map(len,pref)))
    assert 1<=b<=bs and length.min()>0 and length.max()<=n
    start=1 if mode=='trace' else length.min()
    if mode=='one':assert length.max()==start<n
    forced=np.full((b,n),-1,'i8')
    for i,p in enumerate(pref):forced[i,:len(p)]=p
    f=tensor(forced[idx]);aa=tensor(x[idx]);r=torch.arange(bs,device=aa.device)
    e=nw.finish(k,nw.encode(k,aa)[0]);dec=nw.adapters[k].model.decoder
    t=f.clone();first=t[:,0].clone()
    legal=torch.ones((bs,n),dtype=torch.bool,device=aa.device)
    legal.scatter_(1,t[:,:start],False)
    avail=(torch.arange(n,device=aa.device)[None]+n*(~legal)).sort(1).values[:,:n-start]
    if k=='P':pack=nw.net.pack(None,e)
    if mode in ('trace','full'):
        out=torch.full((bs,n-1,n),-torch.inf,device=aa.device)
    if mode=='trace':act=t.clone()
    for j in range(start,n):
        cur=t[:,j-1]
        if j==n-1:
            z=torch.zeros((bs,1),device=aa.device)
        elif k=='L':
            h=torch.cat([dec.embedding_first_node(e[r,first])[:,None],e[r[:,None],avail],dec.embedding_last_node(e[r,cur])[:,None]],1)
            for layer in dec.layers:h=layer(h)
            z=dec.Linear_final(h)[:,1:-1,0]
        else:
            u=nw.net.context(pack,first[:,None],cur[:,None],legal[:,None])['raw'][:,0].gather(1,avail)
            z=10*torch.tanh(u)
        if mode=='one':
            q=torch.full((bs,n),-torch.inf,device=aa.device)
            return array(q.scatter_(1,avail,z)[:b])
        if mode in ('trace','full'):out[:,j-1].scatter_(1,avail,z)
        chosen=avail.gather(1,z.softmax(1).argmax(1,keepdim=True))[:,0]
        if mode=='trace':act[:,j]=chosen
        take=torch.where(f[:,j]<0,chosen,f[:,j]);t[:,j]=take
        legal[r,take]=False
        avail=(avail+n*(avail==take[:,None])).sort(1).values[:,:-1]
    y=array(t[:b])
    validate(pref,y)
    if mode=='trace':return array(act[:b]),array(out[:b])
    if mode=='full':return y,array(out[:b])
    return y
def roll(x,k,prefs=None,mode='tour',bs=BS,ids=None):
    if ids is None:ids=np.arange(len(x))
    else:ids=np.asarray(ids,dtype=int)
    if prefs is None:prefs=[[0]]*len(ids)
    assert len(ids)==len(prefs)>0
    counts=np.array([len(a) for a in prefs])
    order=np.argsort(counts,kind='stable')
    groups=np.split(order, np.flatnonzero(np.diff(counts[order]))+1) if mode=='one' else [order]
    ans=[];q=[]
    for gg in groups:
        for j in range(0,len(gg),bs):
            ix=gg[j:j+bs];b=one(x[ids[ix]],k,[prefs[i] for i in ix],mode,bs)
            if isinstance(b,tuple):b,v=b;q.append(v)
            ans.append(b)
    z=np.concatenate(ans)[np.argsort(order)]
    return (z,np.concatenate(q)[np.argsort(order)]) if q else z
@torch.inference_mode()
def official(x,k,pref):
    """Independent vendor teacher-forced path in the official environment."""
    ad=nw.adapters[k];b=len(x);ix=padded(b)
    t=tensor(np.asarray(pref,dtype=int)[ix]);xx=tensor(x[ix])
    ad.initialize_instance(xx,torch.arange(100,device=xx.device).expand(BS,-1))
    ad.initialize_start(t[:,0])
    if k=='L' and t.size(1)>1:ad.forward_action_distribution(False)
    for j in range(1,99):
        a=t[:,j] if j<t.size(1) else ad.forward_action_distribution(False).reshape(-1)
        ad.advance_state(a,check=False)
    y=ad.prefix().long();res=array(torch.cat([y,4950-y.sum(1,keepdim=True)],1)[:b])
    validate(pref,res)
    return res
def d4(x,i):
    y=x.copy()
    if i&4:y=y[...,::-1].copy()
    if i&1:y[...,0]=1-y[...,0]
    if i&2:y[...,1]=1-y[...,1]
    return y
def native(tag):
    check(tag);v=init()
    x=inputs(tag)['x']
    rows=[]
    for k in 'LP':
        dst=R/tag/f'native_{k}.npz'
        if not dst.exists():
            t,s=roll(x,k,mode='full')
            npz(dst,t=t,score=s)
        a=load(dst);t=a['t'];s=a['score']
        assert np.all(np.isfinite(s).sum(2)==np.arange(99,0,-1))
        assert np.all(t[:,0]==0)
        gap=np.diff(np.sort(s,axis=2)[:,:-1,-2:],axis=2)
        rows.append(dict(k=k,hash=digest(dst),near=int((gap<1e-5).sum()),ties=int((gap==0).sum())))
        if tag=='pilot':
            a,b=roll(x,k,t,'trace')
            np.testing.assert_array_equal(t,a);np.testing.assert_array_equal(s,b)
            assert np.array_equal(roll(x,k,t[:,:50]),t)
            forced=t.copy();forced[:,12:14]=forced[:,[13,12]]
            for j in [1,14,88]:
                y=official(x,k,forced[:,:j]);r=roll(x,k,forced[:,:j]);wrong=(y!=r).any(1)
                rows.append(dict(k=k,official=j,tourdiff=int(wrong.sum())))
                for i in np.flatnonzero(wrong):
                    h=np.flatnonzero(y[i]!=r[i])[0];score=roll(x,k,[y[i,:h]],'one',ids=[i])[0]
                    assert abs(score[y[i,h]]-score[r[i,h]])<1e-4
            for bs in [1,8,64]:
                y=roll(x[:bs],k,bs=bs);rows.append(dict(k=k,batch=bs,diff=int(np.any(y!=t[:bs],1).sum())))
            pp=rng('order').permutation(100);ind=np.argsort(pp)
            y=pp[roll(x[:,pp],k,ind[t[:,:1]])]
            rows.append(dict(k=k,permuted=int(np.any(y!=t,1).sum())))
            for j in [1,44,89,95]:
                legal=np.sort(t[:,j:],axis=1)
                direct=prep(tensor(x),tensor(t[:,None,:j]),tensor(legal),k,model(k,0),True)
                y=array(direct['score'][:,:,0]);truth=np.take_along_axis(s[:,j-1],legal,axis=1)
                np.testing.assert_allclose(y,truth,atol=1e-4,rtol=1e-4)
                rows.append(dict(k=k,capture=j,error=float(abs(y-truth).max()),actions=int((truth.argmax(1)!=y.argmax(1)).sum())))
    ans=dict(**verify(),rows=rows)
    save(R/tag/'native.json',ans)
    print(ans)
if __name__=='__main__':native(sys.argv[1])
