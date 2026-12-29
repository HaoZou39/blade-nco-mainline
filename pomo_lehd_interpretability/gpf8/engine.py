"""Native receivers and projected messages. The donor mapping is a key join, including partial batches."""
from .net import *
from ..gpf3.net import heads
import torch.nn.functional as F
from .exact import dist
from .anchors import bucket
from collections import defaultdict
from functools import lru_cache
from copy import deepcopy
HEADS=[4,3]
def groups(tag,filter0=None):
    for f in sorted((R/tag/'paired').glob('m*.json.gz')):
        records=read(f)
        if filter0:records=[r for r in records if filter0(r)]
        for start in range(0,len(records),64):
            yield records[start:start+64]
def norm(x):return x.flatten(1).norm(dim=1)
def scale(x,s):return x*s.view((-1,)+(1,)*(x.ndim-1))
def match(x,y):return scale(x,norm(y)/norm(x).clamp_min(1.e-12))
def unit(x):return scale(x,1/norm(x).clamp_min(1.e-12))
def dot(x,y):return (x*y).flatten(1).sum(1)
def projection(x,y):return scale(y,dot(x,y)/dot(y,y).clamp_min(1.e-20))
@lru_cache(maxsize=10)
def mod(k,random,dbl):
    a=model(k,random)
    return deepcopy(a).double() if dbl else a
class Engine:
    def __init__(self,k,obs,random=0,view=0,dbl=False,shuffle=False,bs=128):
        self.k=k;self.batch=obs;self.device=nw.device;self.mo=mod(k,random,dbl);self.dec=self.mo.decoder
        assert len(obs)<=bs//2
        seq=[(a,i) for a in (0,1) for i in range(len(obs))]
        if shuffle:rng('shuffle',len(obs)).shuffle(seq)
        seen={(obs[i]['pid'],a):h for h,(a,i) in enumerate(seq)}
        assert len(seen)==len(seq)
        self.idx=tensor(np.array([[seen[z['pid'],a] for a in (0,1)] for z in obs],dtype=int))
        seq=seq+[seq[-1]]*(bs-len(seq))
        self.seq=seq
        self.opp=tensor(np.array([seen[obs[i]['pid'],1-a] for a,i in seq]))
        self.ori=tensor(np.array([1.-2*a for a,i in seq],'f'))
        x=np.stack([obs[i]['x'] for a,i in seq]).astype('d')
        p=np.stack([obs[i]['pair'][a]['p'] for a,i in seq])
        u=np.stack([obs[i]['pair'][a]['role']['u'] for a,i in seq])
        self.actual=u.copy()
        ids=np.array([[obs[i]['n'],obs[i]['j'],obs[i]['v' if a else 'u']] for a,i in seq])
        self.inv=None
        if view=='perm':
            new=rng('perm',len(x[0])).permutation(len(x[0]));back=np.argsort(new)
            p=back[p];u=back[u];x=x[:,new];ids=back[ids]
            self.inv=tensor(np.argsort(np.argsort(u,axis=1),axis=1));u=np.sort(u)
        elif view=='order':p[:,1:-2]=p[:,1:-2][:,::-1]
        elif view:x=d4(x,view)
        self.x=torch.as_tensor(x,dtype=torch.float64 if dbl else torch.float32,device=nw.device)
        self.u=tensor(u);self.p=tensor(p);self.ids=tensor(ids);self.b=bs;self.m=u.shape[1]
        self.r=torch.arange(bs,device=nw.device);self.rr=self.r[:,None];self.fixed=torch.cat([self.p[:,:1],self.p[:,-1:],self.ids[:,:2]],1)
        self.loc=(self.u[:,:,None]==self.ids[:,None,:]).long().argmax(1)
        assert torch.equal(self.u[self.rr,self.loc],self.ids)
        self.n,self.j,self.rem=self.loc.T;self.feat={};self.info={};self.hidden={};self.layer={}
        if k=='P':self.pomo()
        else:self.lehd()
        self.base=self.project(self.raw)
    def dy(self,x):return x[self.opp]-x
    def conv(self,x):return x[self.idx]
    def cpu(self,x):return array(self.conv(x))
    def gather(self,x):return x[self.rr,self.loc[:,:2]]
    def project(self,raw):return 10*raw.tanh() if self.k=='P' else raw
    def score(self,x):
        return (x[:,None]@self.h.transpose(1,2))[:,0].gather(1,self.u)/np.sqrt(128)
    def pomo(self):
        dec=self.dec;x=self.x;h=self.mo.encoder.embedding(x);r=self.r;rr=self.rr
        for i,layer in enumerate(self.mo.encoder.layers,1):
            h=layer(h);pick=h[rr,self.fixed];a,b=pick[:,2],pick[:,3]
            self.feat['P'+str(i)]=torch.cat([a,b,a-b],1)
        self.h=h;self.W=dec.multi_head_combine
        nh=dec.model_params['head_num'];sz=dec.model_params['qkv_dim']
        first=dec.Wq_first(h)[rr,self.p[:,:1]];cur=dec.Wq_last(h)[rr,self.p[:,-1:]]
        q=heads(first+cur,nh);k=heads(dec.Wk(h),nh);v=heads(dec.Wv(h),nh)
        mask=torch.zeros(h.shape[:2],device=h.device,dtype=torch.bool).scatter_(1,self.u,True)
        logits=q@k.transpose(-1,-2)*sz**-.5
        w=logits.masked_fill(~mask[:,None,None],-torch.inf).softmax(-1)
        g=(w@v).squeeze(2);common=mask.clone();common[r,self.ids[:,2]]=False
        gc=(logits.masked_fill(~common[:,None,None],-torch.inf).softmax(-1)@v).squeeze(2)
        alpha=w[r,:,0,self.ids[:,2]];val=v[r,:,self.ids[:,2]]
        msg=alpha[:,:,None]*(val-gc)
        self.z=msg[:,HEADS];self.g=g;self.msg=msg;self.gc=gc;self.alpha=alpha;self.val=val
        self.v=v;self.logits=logits[:,:,0];self.common=common
        diff=h[r,self.ids[:,0]]-h[r,self.ids[:,1]]
        self.w=(diff@self.W.weight).reshape(self.b,nh,-1)/np.sqrt(128)
        gl=self.W(g.flatten(1));self.gl=gl;self.raw=self.score(gl)
        self.feat.update(static=pick,first=first,cur=cur,query=q,key=k[r,:,self.ids[:,0]],value=v[r,:,self.ids[:,0]],heads=g,
            att=alpha,glimpse=gl,product=gl*diff,diff=diff,remote=msg,logits_raw=self.gather(self.raw),site=self.z)
        if self.batch[0].get('axes'):return
        for h0 in (h,q,k,v,gc):assert self.dy(h0).abs().max()<1.e-4
        dm=-(self.dy(msg)*self.w).sum(-1)
        mass=-(self.dy(alpha)[:,:,None]*((val+val[self.opp])*.5-gc)*self.w).sum(-1)
        content=-((alpha+alpha[self.opp])[:,:,None]*.5*self.dy(val)*self.w).sum(-1)
        total=self.raw[r,self.n]-self.raw[r,self.j]
        rec=self.dy(total)+dm.sum(-1)
        self.info.update(head=dm,mass=mass,content=content,alpha=alpha,reallocation=(self.dy(alpha)[:,:,None]*gc*self.w).sum(-1),
            align=F.cosine_similarity(-self.dy(msg),self.w,dim=2),err=rec,cancel=1-dm.sum(1).abs()/dm.abs().sum(1).clamp_min(1e-12))
        assert rec.abs().max()<.001 and (mass+content-dm).abs().max()<.001
    def attention(self,z,ll):
        nh=ll.model_params['head_num'];r=self.r
        q,key,val=[heads(w(z),nh) for w in (ll.Wq,ll.Wk,ll.Wv)]
        att=(q@key.transpose(-1,-2)/np.sqrt(q.size(-1))).softmax(-1)
        out=att@val;mass=att.permute(0,3,2,1)[r,self.rem+1];content=val.transpose(1,2)[r,self.rem+1]
        msg=mass[:,:,:,None]*content[:,None]
        return z+ll.multi_head_combine(out.transpose(1,2).flatten(2)),F.linear(msg.flatten(2),ll.multi_head_combine.weight),mass,content,out.transpose(1,2)
    def logitsL(self,z):return self.dec.Linear_final(z)[:,1:-1,0]
    def lehd(self):
        dec=self.dec;e=self.mo.encoder(self.x);r=self.r;rr=self.rr
        z=torch.cat([dec.embedding_first_node(e[rr,self.p[:,:1]]),e[rr,self.u],dec.embedding_last_node(e[rr,self.p[:,-1:]])],1)
        self.z0=z;self.idxL=self.loc[:,:2]+1
        self.feat.update(E=e[rr,self.fixed],D0=z[rr,self.idxL])
        ids=torch.cat([self.p[:,:1],self.u,self.p[:,-1:]],1)
        self.shared=ids!=self.ids[:,2,None]
        self.align=(ids[:,:,None]==ids[self.opp,None,:]).long().argmax(-1)
        if not self.batch[0].get('axes'):assert (ids[self.opp][rr,self.align][self.shared]==ids[self.shared]).all()
        for i,ll in enumerate(dec.layers,1):
            res,msg,mass,content,out=self.attention(z,ll)
            z=res+ll.feedForward(res);pair=z[rr,self.idxL];pmsg=msg[rr,self.idxL]
            a,b=pair.unbind(1);diff=a-b
            self.layer[i]=(res,msg,mass,content,z,out)
            self.feat['D'+str(i)]=torch.cat([a,b,diff],1)
            self.feat['msg'+str(i)]=pmsg;self.feat['end'+str(i)]=z[:,[0,-1]]
            self.feat['rel'+str(i)]=torch.cat([z[:,0]*diff,z[:,-1]*diff,a*b],1)
            self.info.update({f'weight{i}':mass[rr,self.idxL].mean(1),f'read{i}':F.linear(diff,dec.Linear_final.weight)[:,0],f'msg{i}':norm(self.dy(pmsg)),f'response{i}':norm(self.dy(pair)),
                f'home{i}':norm(self.dy(z[:,0])),f'cur{i}':norm(self.dy(z[:,-1]))})
            if i==5:self.z=pmsg
        self.last=z;self.raw=self.logitsL(z);self.feat.update(site=self.z,logits_raw=self.gather(self.raw))
    def finish(self,z,i,pre=False):
        if pre:z=z+self.dec.layers[i-1].feedForward(z)
        for ll in self.dec.layers[i:]:z=ll(z)
        return self.logitsL(z),norm(z-self.last)
    def edit(self,d):
        if self.k=='P':
            q=torch.zeros_like(self.g);q[:,HEADS]=d
            return self.pout(q)
        z=self.layer[5][0].clone();z[self.rr,self.idxL]+=d
        return self.finish(z,5,True)
    def pout(self,q):
        dz=F.linear(q.flatten(1),self.W.weight)
        return self.score(self.gl+dz),norm(dz)
    def non_target(self,y):
        mask=torch.ones_like(self.raw,dtype=torch.bool);mask[self.rr,self.loc]=False
        z=(y-self.raw)[mask].reshape(self.b,-1);return z.std(1,unbiased=False)
    def sortedraw(self,y):return y if self.inv is None else y.gather(1,self.inv)
    def audit(self):
        q=self.edit(torch.zeros_like(self.z))[0]
        assert torch.equal(self.raw,q)
        assert torch.equal(self.base.softmax(1).argmax(1),self.project(q).softmax(1).argmax(1))
        raw=self.raw
        assert torch.equal(raw.argmax(1),(raw*1.1).argmax(1))
        return True
