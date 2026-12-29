"""Expanded secondary readouts. Full covariance uses all independent entries, once per physical root."""
from .internal import *
from .probing import reg,metrics,labels,binary
from .diagnostics import PHASES,wr,val
from scipy.linalg import solve
from scipy.stats import spearmanr
import warnings
warnings.filterwarnings('ignore',category=RuntimeWarning)
def record(out,k,site,q,pred,cols):
    for j,name in enumerate(cols):
        for kind,tier in [('all','both'),('E1','C1'),('S1','C1'),('E1','C0'),('S1','C0')]:
            flag=np.ones(len(q),bool) if kind=='all' else ((q.kind==kind)&(q.tier==tier)).to_numpy()
            a=metrics(q[name].to_numpy(),pred[:,j],flag,name in binary)
            if a:out.append(dict(k=k,site=site,kind=kind,tier=tier,target=name,**a))
def truth(t,k):
    d=val(t,'truth');e=val(t,'edits_'+k);d['tier']=e.tier;d['margin']=e.native_M;d['regret']=e.native_reg/1e6
    return d
@torch.inference_mode()
def matrices(X,layer):
    model0=model('P',0)
    ind=torch.triu_indices(128,128,device=nw.device)
    cov=[]
    for lo in range(0,len(X),BS):
        b=X[lo:lo+BS];x=tensor(b[padded(len(b))]);y=model0.encoder.embedding(x)
        for i,ll in enumerate(model0.encoder.layers,1):
            if i==layer:
                buf=[];handle=ll.addAndNormalization2.norm.register_forward_pre_hook(lambda m,args:buf.append(args[0].transpose(1,2)))
                y=ll(y);handle.remove()
                def cv(z):
                    f=z-z.mean(1,keepdim=True);w=(f.transpose(1,2)@f)/99
                    return w[:len(b),ind[0],ind[1]]
                cov.append(torch.stack([cv(buf[0]),cv(y)]));break
            y=ll(y)
    return torch.cat(cov,1)
def fullcov():
    qs={};xs={};inds={}
    for t in ['dev',*PHASES]:
        q=truth(t,'P');a,ix=np.unique(q.i,return_inverse=True)
        xs[t]=np.array([read(R/t/'swap'/f'{i}.json.gz')['x'] for i in a],dtype='f')
        qs[t]=q;inds[t]=ix
    out={t:[] for t in PHASES};ix=inds['dev'];cols=['GP','h','f53','f55','f77','mst','local','future','T','wait','regret','margin','nnopt','jopt']
    y=qs['dev'][cols].to_numpy(float);mu=y.mean(0);cnt=np.bincount(ix);v=np.zeros((len(cnt),len(cols)));np.add.at(v,ix,y-mu)
    roots=xs['dev'];g=np.sqrt(cnt);assert np.isfinite(v).all()
    for layer in range(1,7):
        a=matrices(roots,layer)
        wt=tensor(cnt.astype('f'))[None,:,None]
        center=(a*wt).sum(1,keepdim=True)/len(ix)
        sd=(((a-center)**2*wt).sum(1,keepdim=True)/len(ix)).sqrt().clamp_min(1.e-6)
        train=(a-center)/sd
        # Weighted dual Ridge is algebraically equivalent to repeating every root by its observed row count.
        A=array(train@train.transpose(1,2)).astype('d');A*=g[:,None]*g[None,:]
        coeff=[]
        for z in A:coeff.append(solve(z+np.eye(len(g))*(.025*len(ix)),v/g[:,None],assume_a='pos')*g[:,None])
        for t in PHASES:
            B=(matrices(xs[t],layer)-center)/sd;K=array(B@train.transpose(1,2))
            for j,nm in enumerate(['pre_cov','post_cov']):
                pred=(K[j].astype('d')@coeff[j]+mu)[inds[t]]
                assert np.array_equal(pred[::2],pred[1::2])
                record(out[t],'P',nm+str(layer),qs[t],pred,cols)
    for t in PHASES:wr(t,'fullcov',out[t])
@torch.inference_mode()
def relational(t):
    root=R/t
    if (root/'messages.npz').is_file():return
    obs=targets(t);mo=model('L',0);dec=mo.decoder
    mvec=np.array([s['key']['m'] for s in obs]);r0=torch.arange(BS,device=nw.device);r=r0[:,None]
    features=defaultdict(list)
    for m in np.unique(mvec):
        for start in range(0,(mvec==m).sum(),BS):
            lo=np.flatnonzero(mvec==m)[0]+start
            batch=obs[lo:min(lo+BS,np.flatnonzero(mvec==m)[-1]+1)]
            x=tensor(np.stack([s['x'] for s in batch])[padded(len(batch))])
            u=tensor(np.stack([s['u'] for s in batch])[padded(len(batch))])
            p=tensor(np.stack([s['p'] for s in batch])[padded(len(batch))])
            a=tensor(np.array([[s['key'][key] for key in ['n','j','remote']] for s in batch])[padded(len(batch))])
            idx=(u[:,:,None]==a[:,None,:]).long().argmax(1)+1
            e=mo.encoder(x);z=torch.cat([dec.embedding_first_node(e[r,p[:,:1]]),e[r,u],dec.embedding_last_node(e[r,p[:,-1:]])],1)
            for h,ll in enumerate(dec.layers,1):
                num=ll.model_params['head_num']
                q,key,val=[heads(line(z),num) for line in (ll.Wq,ll.Wk,ll.Wv)]
                att=(q@key.transpose(-1,-2)/np.sqrt(q.size(-1))).softmax(-1)
                tot=(att@val).transpose(1,2).flatten(2)
                sel=torch.cat([idx[:,:2],idx[:,:1]*0,idx[:,:1]*0+m+1],dim=1)
                # Index by recipient first, sender second. Keep all eight heads for each directed path.
                w=att.permute(0,2,3,1);vv=val.transpose(1,2)
                src=idx[:,2:3].expand(-1,4)
                def msg(a,b):
                    weight=w[r,a,b]
                    message=F.linear((weight[:,:,:,None]*vv[r,b]).flatten(2),ll.multi_head_combine.weight)
                    return weight,message
                remote,vec=msg(sel,src);pair,mess=msg(sel[:,:2],idx[:,[1,0]])
                def capture(n,x):features[n+str(h)].append(array(x[:len(batch)].flatten(1)))
                # Keep all candidate-side, current and return receiver weights, legal tokens in sorted physical order.
                uall=w[r,sel].permute(0,1,3,2);capture('alleligible',F.pad(uall,(0,17-uall.shape[-1])))
                capture('candidate_attention',pair);capture('candidate_messages',mess)
                capture('remote_end_attention',remote[:,2:]);capture('remote_end_message',vec[:,2:])
                capture('remote_candidate',vec[:,:2])
                capture('remote_kg',key.transpose(1,2)[r,idx]);capture('remote_v',vv[r,idx])
                z=z+ll.multi_head_combine(tot);z=z+ll.feedForward(z)
    data={k:np.concatenate(y) for k,y in features.items()}
    with np.load(root/'features_L.npz') as f:
        for h in range(1,7):np.testing.assert_allclose(f['msg'+str(h)],data['remote_candidate'+str(h)],atol=1.e-4)
    npz(root/'messages.npz',**data)
def fit_extra():
    q=truth('dev','L');y=q[labels].to_numpy(float)
    train=load(R/'dev/messages.npz')
    for tag in PHASES:
        test=load(R/tag/'messages.npz');b=truth(tag,'L');out=[]
        for key,x in train.items():
            mu=x.mean(0);sd=x.std(0).clip(1e-5)
            v=reg(((x-mu)/sd).astype('d'),y,((test[key]-mu)/sd).astype('d'))
            record(out,'L',key,b,v,labels)
        wr(tag,'messages',out)
if __name__=='__main__':
    init()
    if not all((R/t/'detail_fullcov.csv').exists() for t in PHASES):fullcov()
    for t in ['dev',*PHASES]:relational(t)
    fit_extra();verify()
