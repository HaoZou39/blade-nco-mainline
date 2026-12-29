"""Physical-ID intervention. Swap only on shared coordinates, never the identity of a remote token."""
from .behavior import *
from .suffix import details
from .exact import arc
from ..gpf3.net import heads
import torch.nn.functional as F
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import minimum_spanning_tree
from .panels import features3,math
from .oracle import tailinfo
from .prices import shortsets
def norms(x):return x.flatten(1).norm(dim=1)
def swap(x):return x.reshape(-1,2,*x.shape[1:]).flip(1).reshape_as(x)
def delta(x):return swap(x)-x
def unit(x):
    return x/x.norm(dim=-1,keepdim=True).clamp_min(1.e-12)
def match(x,h):
    shape=(-1,)+(1,)*(x.ndim-1)
    return x*(norms(h)/norms(x).clamp_min(1e-12)).view(shape)
def weighted(z,v):return (z[...,None]*v).sum(-2)
def probevalues(rec):
    a=rec['key'];n,j,c=a['n'],a['j'],a['c'];u=rec['u'];x=rec['x'].astype(float)
    d=cdist(x,x);lab=rec['l'];p=rec['p'];remote=a['remote']
    others=[q for q in u if q!=n and lab[q]==lab[n]]
    e=rec['e'] or (arc(n,min(others,key=lambda h:d[n,h])) if others else None)
    s=rec['edge'] or (details(dist(x),lab,p,u,n,j,e) if e else {})
    role=rec['role']
    def vec(t):return np.sort(t)[:4]
    nx=np.r_[0,c,n,j];ix=np.r_[nx,remote,sorted(set(u)-set(nx)-{remote})]
    mat=d[np.ix_(ix,ix)];sub=d[np.ix_(u,u)];m=len(u)
    mstv=minimum_spanning_tree(sub).data
    feature=np.r_[np.quantile(sub,[.1,.3,.5,.75,.9]),sub.mean(),sub.std(),mstv.max(),mstv.sum(),np.ptp(x[u],axis=0),x[u].mean(0),x[u].std(0)]
    geo=np.r_[d[c,n],d[c,j],d[n,j],d[0,c],d[0,n],d[0,j],d[c,j]-d[c,n],m/10,
              np.concatenate([vec(d[q,u]) for q in nx])]
    strong=np.r_[geo,feature,mat[0:4,4],np.ravel(x[ix[:5]]),np.ravel(x[nx]-x[c]),x[n]-x[j],
                 np.ravel(np.quantile(d[np.ix_(nx,u)],[.25,.5,.75],axis=1)),np.ravel(d[np.ix_(nx,u)].mean(1)),
                 np.ravel([d[q,u].std() for q in nx]),d[n,remote]-d[j,remote],d[0,n]-d[0,j],np.min(d[n,u]+d[0,u]),np.min(d[j,u]+d[0,u])]
    xy=np.zeros((17,2));xy[:len(ix)]=x[ix]
    dm=np.zeros((17,17));dm[:len(ix),:len(ix)]=mat
    q=np.array([a['F'],a['h'],*features3(x)])
    target=dict(GP=a['F'],h=a['h'],f53=q[2],f55=q[3],f77=q[4],mst=mstv.max(),local=a['local']/1e6,future=a['future']/1e6,T=a['T']/1e6,
        T0=None if a['T0'] is None else a['T0']/1e6,gamma=None if a['gamma'] is None else a['gamma']/1e6,
        price=None if role['price'] is None else role['price']/1e6,short=None if s.get('price') is None else s['price']/1e6,
        endpoint=None if role['price'] is None else int(role['price']>0),edge=None if s.get('price') is None else int(s['price']>0),
        wait=a['wait'],nnopt=int(a['best']==n),jopt=int(a['best']==j),side=a['side'],i=a['i'],block=a['block'],kind=a['kind'])
    ret=dict(coord=xy.ravel(),dist=dm.ravel(),local=geo,remaining=feature,globalgp=q,strong=strong)
    return target,ret
def probe_rows(obs):
    truth=[];var=defaultdict(list)
    for rec in obs:
        y,z=probevalues(rec);truth.append(y)
        for k,x in z.items():var[k].append(x)
    return truth,{k:np.array(x,'f') for k,x in var.items()}
def aligned(z,r,loc):return z[r,loc]
def capture(k,obs,random=0,doedit=False,config=None):
    q=np.arange(BS)%len(obs);batch=[obs[j] for j in q]
    x=tensor(np.stack([row['x'] for row in batch]));b=len(x);dev=x.device
    u=tensor(np.stack([row['u'] for row in batch]))
    p=tensor(np.stack([row['p'] for row in batch]))
    a=tensor(np.array([[z['key'][f] for f in ('n','j','remote')] for z in batch]))
    row=torch.arange(b,device=dev);m=u.size(1);loc=(u[:,:,None]==a[:,None,:]).long().argmax(1)
    n,j,v=loc.T
    r=row[:,None]
    feats={};pred={};info={};over={}
    def inject(name,raw,dose=None,projection=None):
        score=10*raw.tanh() if k=='P' else raw
        physical=u[row,score.softmax(1).argmax(1)]
        pred[name]=torch.stack([raw[row,n]-raw[row,j],physical.float(),norms(dose) if dose is not None else row*0,
                                norms(projection) if projection is not None else row*0,score[row,n]-score[row,j]],1)
    mo=model(k,random);dec=mo.decoder
    fixed=torch.cat([p[:,:1],p[:,-1:],a[:,:2]],1)
    def features(name,t):
        feats[name]=t.flatten(1)
    def controls(change,original,key,axis=None):
        v=change.flatten(1);z=original.flatten(1)
        g=torch.Generator(device=dev);g.manual_seed(seed('control',key))
        noise=torch.randn(v.shape,device=dev,generator=g)
        centered=z-z.mean(0)
        noise2=noise*centered.std(0,unbiased=False)
        parts={'swap':change,'noop':change*0,'random':match(noise,v).view_as(change),'variance':match(noise2,v).view_as(change),
            'other_real':match(v.roll(2,0),v).view_as(change),'wrong':-change,'shuffle':match(v.roll(3,0),v).view_as(change)}
        if axis is not None:
            w=unit(axis.view(1,-1));proj=(v@w.T)*w
            z0=unit(noise-(noise@w.T)*w)
            parts.update(target=proj.view_as(change),residual=(v-proj).view_as(change),equal=match(z0,proj).view_as(change),
                         offaxis=match(v-proj,proj).view_as(change),neg=-proj.view_as(change))
        return parts
    if k=='P':
        h=mo.encoder.embedding(x)
        for i,layer in enumerate(mo.encoder.layers,1):
            pre=[]
            handle=layer.addAndNormalization2.norm.register_forward_pre_hook(lambda m,args:pre.append(args[0].transpose(1,2)))
            h=layer(h);handle.remove()
            pick=h[r,fixed];a1,b1=pick[:,2],pick[:,3]
            features(f'P{i}',torch.cat([a1,b1,a1-b1],1))
            if not random:
                features(f'Mean{i}',pre[0].mean(1))
                for name,act in [('Pre',pre[0]),('Post',h)]:
                    q0=act-act.mean(1,keepdim=True);cov=q0.transpose(1,2)@q0/99
                    features(f'{name}{i}',torch.cat([cov.diagonal(dim1=1,dim2=2),cov[:,::8,::8].flatten(1)],1))
        num=dec.model_params['head_num'];hh=dec.model_params['qkv_dim']
        f=dec.Wq_first(h[r,p[:,:1]]);cur=dec.Wq_last(h[r,p[:,-1:]])
        Q=heads(f+cur,num);K=heads(dec.Wk(h),num);V=heads(dec.Wv(h),num)
        mask=torch.zeros((b,100),device=dev,dtype=torch.bool).scatter_(1,u,True)
        logits=Q@K.transpose(-1,-2)*hh**-.5
        att=logits.masked_fill(~mask[:,None,None],-torch.inf).softmax(-1)
        g=(att@V).squeeze(2)
        W=dec.multi_head_combine
        cc=mask.clone();cc[row,a[:,2]]=False
        ac=logits.masked_fill(~cc[:,None,None],-torch.inf).softmax(-1)
        gc=(ac@V).squeeze(2)
        alpha=att[row,:,0,a[:,2]]
        value=V[row,:,a[:,2],:]
        message=alpha[:,:,None]*(value-gc)
        assert torch.equal(swap(f),f) and torch.equal(swap(cur),cur) and torch.equal(swap(h),h)
        assert torch.equal(swap(gc),gc)
        diff=h[row,a[:,0]]-h[row,a[:,1]]
        weights=(diff@W.weight).reshape(b,num,-1)/np.sqrt(128)
        proj=lambda e:F.linear(e.flatten(1),W.weight)
        def score(e):return (e[:,None]@h.transpose(1,2))[:,0].gather(1,u)/np.sqrt(128)
        gl=W(g.flatten(1));raw=score(gl);inject('native',raw)
        gap=raw[row,n]-raw[row,j];dm=(delta(g)*weights).sum(-1)
        left=(delta(message)*weights).sum(-1)
        info.update(mass=alpha,head=dm,reconstruction=delta(gap)-left.sum(1),deviation=norms(delta(g)-delta(message)),
                  content=(.5*(alpha+swap(alpha))[:,:,None]*delta(value)*weights).sum(-1),
                  attention=(delta(alpha)[:,:,None]*(.5*(value+swap(value))-gc)*weights).sum(-1),
                  redistribute=(-delta(alpha)[:,:,None]*gc*weights).sum(-1),
                  align=F.cosine_similarity(delta(g),weights,dim=2),msg=message.norm(dim=-1))
        assert info['reconstruction'].abs().max()<.001 and info['deviation'].abs().max()<.001
        for name,y in [('first',f),('current',cur),('query',Q),('static',pick),('key',K[row,:,a[:,0]]),('value',V[row,:,a[:,0]]),('heads',g),('att',alpha),('glimpse',gl),('diff',diff),('product',gl*diff),('remote',message),('raw',gap[:,None]),('clipped',(10*raw.tanh())[r,loc[:,:2]])]:
            features(name,y)
        if not random:
            for j0 in range(num):features('head'+str(j0),g[:,j0])
        if doedit:
            sel=torch.zeros_like(g);sel[:,config['heads']]=1
            rest=torch.zeros_like(g);rest[:,config['other']]=1
            for j0 in range(num):
                d=delta(g)*0;d[:,j0]=delta(g)[:,j0];inject('head'+str(j0),score(gl+proj(d)),d,proj(d))
            changes=controls(delta(g)*sel,g*sel,'P',None)
            for key in ('random','variance'):changes[key]=match(changes[key]*sel,changes['swap'])
            block=-message*sel
            changes.update(full=delta(g),mass=delta(alpha)[:,:,None]*(value-gc)*sel,value=alpha[:,:,None]*delta(value)*sel,
                block=block,restore=block+message*sel,wrong_restore=block+swap(message)*sel,
                matched_restore=block+match(message.roll(2,0)*sel,block),other_head=match(delta(g)*rest,changes['swap']))
            changes['same_projection']=match(changes['random']*(norms(proj(changes['swap']))/norms(proj(changes['random'])).clamp_min(1e-12))[:,None,None],changes['random'])
            changes['same_projection']=changes['random']*(norms(proj(changes['swap']))/norms(proj(changes['random'])).clamp_min(1e-12))[:,None,None]
            for key,dose in changes.items():inject(key,score(gl+proj(dose)),dose,proj(dose))
            for key,dose in controls(delta(gl),gl,'G',config.get('axis')).items():inject('g_'+key,score(gl+dose),dose,dose)
    else:
        e=mo.encoder(x);z=torch.cat([dec.embedding_first_node(e[r,p[:,:1]]),e[r,u],dec.embedding_last_node(e[r,p[:,-1:]])],1)
        features('E',e[r,fixed]);idx=loc[:,:2]+1
        features('D0',z[r,idx])
        identity=torch.cat([p[:,:1],u,p[:,-1:]],1)
        remote=v+1
        align=(identity[:,:,None]==swap(identity)[:,None,:]).long().argmax(-1)
        common=identity!=a[:,2,None]
        assert torch.equal(swap(identity)[r,align][common],identity[common])
        def logits(z):return dec.Linear_final(z)[:,1:-1,0]
        def finish(z,i):
            for ll in dec.layers[i:]:z=ll(z)
            return logits(z)
        def to_pair(w):return w[r,idx]
        def replace(z,edit):
            y=z.clone();y[r,idx]+=edit;return y
        for i,ll in enumerate(dec.layers,1):
            num=ll.model_params['head_num']
            q,key,val=[heads(line(z),num) for line in (ll.Wq,ll.Wk,ll.Wv)]
            att=(q@key.transpose(-1,-2)/np.sqrt(q.size(-1))).softmax(-1)
            tot=(att@val).transpose(1,2).flatten(2)
            mass=att.permute(0,3,2,1)[row,remote]
            content=val.transpose(1,2)[row,remote]
            part=(mass[:,:,:,None]*content[:,None]).flatten(2)
            msg=F.linear(part,ll.multi_head_combine.weight)
            zw=z+ll.multi_head_combine(tot);ff=ll.feedForward(zw);z=zw+ff
            hn,hj=to_pair(z).unbind(1);pair=hn-hj
            features('D'+str(i),torch.cat([hn,hj,pair],1))
            if not random:
                for key,y in [('end',z[:,[0,-1]]),('home',pair*z[:,0]),('cur',pair*z[:,-1]),('pair',hn*hj),('res',to_pair(zw)),('ff',to_pair(ff)),('att',to_pair(mass)),('msg',to_pair(msg)),('fullmsg',to_pair(ll.multi_head_combine(tot)))]:
                    features(key+str(i),y)
            info['msg'+str(i)]=norms(delta(to_pair(msg)))
            info['response'+str(i)]=norms(delta(to_pair(z)))
            info['read'+str(i)]=dec.Linear_final(pair)[:,0]
            info['weight'+str(i)]=to_pair(mass).mean(1)
            if not doedit:continue
            def test(name,dose,pre=True):
                out=(zw if pre else z)+dose
                if pre:out=out+ll.feedForward(out)
                inject(name,finish(out,i),dose,dose)
            physical=swap(msg)[r,align]-msg;physical[~common]=0
            for name,ix in [('route',idx),('home',torch.zeros_like(idx[:,:1])),('cur',torch.full_like(idx[:,:1],m+1))]:
                dose=torch.zeros_like(physical);dose[r,ix]=physical[r,ix]
                test(name+str(i),dose)
            dc=delta(to_pair(z));zero=torch.zeros_like(z)
            test('pair'+str(i),replace(zero,dc),False)
            test('att'+str(i),replace(zero,delta(to_pair(zw))),True)
            test('ff'+str(i),replace(zero,delta(to_pair(ff))),False)
            test('common'+str(i),(swap(z)[r,align]-z)*common[:,:,None],False)
            if i==config['layer']:
                h=to_pair(msg);changes=controls(delta(h),h,'L')
                changes.update(block=-h,restore=-h+h,matched_restore=-h+match(h.roll(2,0),h),wrong_restore=-h+swap(h),
                    same_projection=changes['random'],other_head=match(delta(to_pair(ll.multi_head_combine(tot)))-delta(h),delta(h)))
                for key,dose in changes.items():test(key,replace(zero,dose))
                for key,dose in controls(dc,to_pair(z),'D',config.get('axis')).items():test('g_'+key,replace(zero,dose),False)
        raw=logits(z);inject('native',raw)
        features('score',raw[r,loc[:,:2]])
    def arrays(rec):return {q:array(v[:len(obs)]) for q,v in rec.items()}
    return arrays(feats),arrays(pred),arrays(info)
def accum(out,a):
    for name,x in a.items():out[name].append(x)
def combine(blob):return {k:np.concatenate(v) for k,v in blob.items()}
def get_cfg(tag):
    cfg=dict(heads=[0,1],other=[2,3],layer=3)
    if tag not in ('pilot','dev'):cfg=read(R/'dev'/'localize.json')
    return cfg
def targets(tag):
    groups=defaultdict(list)
    for rec in dataset(tag,False):
        if rec['key']['kind'] in ['M1','M3','E1','S1','M2','M8']:
            groups[rec['key']['m']].append(rec)
    return sum([groups[v] for v in sorted(groups)],[])
def interventions(tag,k,obs,pred,info):
    base=pd.DataFrame([s['key'] for s in obs]);j=['i','kind','side']
    f=tab(R/tag/'behavior.parquet')
    f=f[(f.k==k)&(f.view=='0')&(f.variant=='original')].set_index(j).loc[base.set_index(j).index].reset_index()
    assert np.array_equal(pred['native'][:,1],f.a),(k,tag,int((pred['native'][:,1]!=f.a).sum()))
    np.testing.assert_allclose(pred['native'][:,0],f.M,atol=.01 if k=='L' else .0003,rtol=1e-4)
    outcomes=base.copy();outcomes['k']=k
    reg=np.full((len(obs),100),-1,'i8')
    for i,s in enumerate(obs):reg[i,s['u']]=s['regret']
    values={};ix=np.arange(len(obs));change=[]
    for action,w in pred.items():
        idx=w[:,1].astype(int)
        rr=reg[ix,idx]
        assert (rr>=0).all()
        cost=100*rr/base.opt.to_numpy()
        values.update({action+'_'+s:v for s,v in zip(['M','a','dose','projection','reg','rpp'],[w[:,0],idx,w[:,2],w[:,3],rr,cost])})
    assert np.array_equal(values['noop_a'],values['native_a']) and np.array_equal(values['restore_a'],values['native_a'])
    assert np.max(abs(values['restore_M']-values['native_M']))<.01
    prefix=['native','swap','block','restore','wrong_restore','matched_restore','random','other_head','g_target','g_equal','g_residual']
    for key in prefix:
        if key not in pred:continue
        # Counterfactual first action, followed by the unchanged frozen policy.
        changed=np.flatnonzero(values[key+'_a']!=values['native_a'])
        end=f.tour.to_numpy().copy()
        if len(changed):
            x=np.stack([obs[i]['x'] for i in changed])
            p=[np.r_[obs[i]['p'],values[key+'_a'][i]] for i in changed]
            y=roll(x,k,p)
            for idx,i in enumerate(changed):end[i]=cost_tour(dist(x[idx]),y[idx])
        values[key+'_tour']=end
    for key,y in info.items():
        if y.ndim==1:values['info_'+key]=y
        else:
            for h in range(y.shape[1]):values[f'info_{key}_{h}']=y[:,h]
    q=pd.concat([outcomes,pd.DataFrame(values)],axis=1)
    table(R/tag/f'edits_{k}.parquet',q)
    return q
cost_tour=cost
def learn(tag):
    if tag!='dev':return
    # Frozen route localisation by average signed transfer across the two structural families.
    def effect(k,column):
        q=tab(R/tag/f'edits_{k}.parquet')
        score=q.native_M-q[column+'_M']
        return float((score*np.where(q.side==0,1,-1))[q.kind.isin(['E1','S1'])].mean())
    h=[effect('P','head'+str(i)) for i in range(8)];l=[effect('L','route'+str(i)) for i in range(1,7)]
    cfg=dict(heads=np.argsort(h)[-2:].tolist(),other=np.argsort(h)[2:4].tolist(),layer=1+int(np.argmax(l)),h=h,l=l)
    from sklearn.linear_model import Ridge
    for k in 'PL':
        q=tab(R/tag/f'edits_{k}.parquet')
        a=load(R/tag/f'features_{k}.npz')
        X=a['glimpse'] if k=='P' else a['D'+str(cfg['layer'])][:,:256]
        use=q.kind.eq('E1').to_numpy()[::2]
        # Class axis on within-root pairs, controlling the mean ordinary reversal change.
        y=np.where(use,1.,-1.)
        use=use|q.kind.eq('M1').to_numpy()[::2]
        features=(X[1::2]-X[::2])[use]
        x=np.vstack([features,-features])
        modelr=Ridge(alpha=10,fit_intercept=False).fit(x,np.r_[y[use],-y[use]])
        cfg[k]=modelr.coef_.astype('f')
        cfg[k+'_scale']=float(np.std(q.native_M))
    save(R/tag/'localize.json',cfg);print('path',cfg['heads'],cfg['layer'],cfg['h'],cfg['l'])
@torch.inference_mode()
def run(tag):
    check(tag);init();cfg=get_cfg(tag)
    obs=targets(tag);assert len(obs)%2==0
    if not (R/tag/'truth.parquet').exists():
        y,x=probe_rows(obs);table(R/tag/'truth.parquet',y);npz(R/tag/'geo_features.npz',**x)
    ix=np.array([z['key']['m'] for z in obs]);ends=np.r_[0,np.flatnonzero(np.diff(ix))+1,len(ix)]
    for k in 'PL':
        if (R/tag/f'edits_{k}.parquet').exists():continue
        if k in cfg:cfg['axis']=tensor(np.asarray(cfg[k],dtype='f'))
        f,p,a=[defaultdict(list) for _ in range(3)]
        for lo,hi in zip(ends,ends[1:]):
            for j0 in range(lo,hi,BS):
                chunk=obs[j0:min(j0+BS,hi)]
                X,Y,A=capture(k,chunk,0,True,cfg)
                M,_,_=capture(k,chunk,191,False,cfg)
                accum(f,X);accum(f,{'rand_'+s:w for s,w in M.items()});accum(p,Y);accum(a,A)
        x=combine(f);npz(R/tag/f'features_{k}.npz',**x)
        result=interventions(tag,k,obs,combine(p),combine(a))
        print(k,len(result),'native, swap',float(result.native_reg.mean()),float(result.swap_reg.mean()),flush=True)
    learn(tag)
if __name__=='__main__':run(sys.argv[1])
