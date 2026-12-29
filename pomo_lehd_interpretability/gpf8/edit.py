"""Projected local paths and held-out donors. Scores are always native readouts of the resulting states."""
from .bank import *
def intervention(e,obs,refs,cfg,rows,sites):
    z=e.z;x=z.flatten(1);r=e.r;rr=e.rr;s=e.ori;inv=e.opp;shape=z.shape
    def T(vec):return tensor(np.array(vec,dtype='f'))
    def pairkey(i):return rows[obs[i]['pid']]
    def pack(name):
        lst=[];flags=[]
        for i,t in enumerate(obs):
            h=pairkey(i)[name]
            if name=='neutral':tmp=np.mean([refs[q] for q in h],0) if h else np.zeros((2,*shape[1:]))
            else:tmp=refs[h] if h else np.zeros((2,*shape[1:]))
            lst.append(tmp);flags.append(bool(h))
        a=T(lst);ix=tensor(np.array([i for side,i in e.seq]))
        h=a[ix]
        return h.mean(1),scale((h[:,0]-h[:,1])/2,s),tensor(np.array(flags))[ix]
    c=(z+z[inv])/2;d=(z-z[inv])/2
    base=(norm(z)+norm(z[inv]))/2
    ratio=norm(d)/base.clamp_min(1.e-9)
    factor=(cfg['cap']/ratio.clamp_min(1e-10)).clamp_max(1.)
    ordinary,dc,ok=pack('donor');cref,neu,neutral=pack('neutral')
    dc=match(dc,d)
    assert ((norm(dc)-norm(d)).abs()[ok]<1.e-4).all()
    commons=cref-c
    zeros=torch.zeros_like(z);scale0=scale(d,factor);scale1=scale(dc,factor)
    g=(c-z+d).abs().max();assert g<1.e-4
    assert ((z-d)-(z-d)[inv]).abs().max()<1e-4
    axis=T(cfg['axis']).view((1,)+shape[1:]).expand_as(z)
    proj=projection(d,axis);cos=F.cosine_similarity(d.flatten(1),dc.flatten(1))
    def project0(y):
        if e.k=='L':return y.flatten(1)
        a=torch.zeros_like(e.g);a[:,HEADS]=y
        return F.linear(a.flatten(1),e.W.weight)
    cosa=F.cosine_similarity(project0(d),project0(dc))
    def identity(y):return y.flatten(1)
    # Output RMS is measured only outside n,j and the substituted token.
    entries={};masks={}
    def put(name,dose,mask=None,raw=None,hidden=None,scale_d=None):
        if raw is None:raw,hidden=e.edit(dose)
        p=e.project(raw).softmax(1);act=e.u[r,p.argmax(1)]
        gap=raw[r,e.n]-raw[r,e.j];third=e.non_target(raw)
        na=raw[r,e.n];ja=raw[r,e.j]
        q=raw.clone();q[r,e.n]=-torch.inf;q[r,e.j]=-torch.inf
        top=q.max(1).values
        entries[name]=torch.stack([gap,act.float(),norm(dose),hidden,third,(raw>na[:,None]).sum(1)+1,(raw>ja[:,None]).sum(1)+1,ja-top,na-top,
            (p==p.max(1,keepdim=True).values).sum(1),p[r,e.n],p[r,e.j],scale_d if scale_d is not None else norm(dose)],1)
        masks[name]=torch.ones_like(ok) if mask is None else mask
        return raw
    hold=put('noop',zeros)
    assert torch.equal(hold,e.raw)
    for eta in (0,.5,1):
        for lam in (-1,0,.5,1,1.25,1.5,2):
            w=commons*eta+(lam-1)*d
            name=f'e{eta:g}_l{lam:g}'
            put(name,w,neutral if eta else None)
            if not eta:
                put('m1_'+name,(lam-1)*dc,ok)
    put('amplify',.5*scale0,scale_d=.5*norm(d))
    put('ordinary',.5*scale1,ok,scale_d=.5*norm(d))
    put('common',.5*commons,neutral)
    put('joint',.5*commons+.5*scale0,neutral)
    oc=match(ordinary-c,commons)
    put('common_ctrl',.5*oc,ok&neutral)
    put('joint_ctrl',match(.5*oc+.5*scale1,.5*commons+.5*scale0),ok&neutral)
    put('zero',-z);put('refill',zeros)
    put('reverse',-scale0*.5);put('raw_swap',-2*d)
    put('gain',z*.1);put('site_proj',.5*proj);put('site_resid',.5*(d-proj))
    put('site_orth',.5*match(d-proj,d))
    put('only_first',.5*scale0*T([1,0])[None,:,None]);put('only_second',.5*scale0*T([0,1])[None,:,None])
    put('same_dose_projection',.5*scale(scale1,norm(project0(scale0))/norm(project0(scale1)).clamp_min(1e-10)),ok)
    for donor in ['same','wrong','shuffle','other','alternate','neutral','donor']:
        cc,dd,mask=pack(donor)
        put('restore_'+donor,-d+match(dd,d),mask)
        put('aug_'+donor,.5*match(dd,scale0),mask)
        if donor=='same':
            put('interpolate',.5*(cc+dd-z),mask);put('donor_raw',cc+dd-z,mask)
    gfeat=T(np.array([geom(obs[i])[:13] for a,i in e.seq]))
    cpred=(gfeat/T(cfg['gs'])@T(cfg['coef']).T+T(cfg['bias'])).view_as(z)
    put('geo_minus',.5*match(-cpred,commons),neutral);put('geo_plus',.5*match(cpred,commons),neutral)
    # Duplicate roots receive the same random draw and signs are reversed by physical side.
    for q in range(5):
        vec=T(np.stack([rng('random',h['pid'],q).normal(size=shape[1:]) for h in obs]))
        ix=tensor(np.array([i for a,i in e.seq]));b=scale(vec[ix],s)
        put('random'+str(q),.5*match(b-projection(b,d),scale0))
        high=(b.flatten(1)@T(cfg['pca']).T@T(cfg['pca'])).view_as(z)
        put('high'+str(q),.5*match(high,scale0))
        put('recover_random'+str(q),-d+match(b,d))
    if e.m>=6:
        for name,base0,ctrl in [('rms_aug',.5*scale0,.5*scale1),('rms_flat',-d,-dc)]:
            target0=e.non_target(e.edit(base0)[0]);lo=torch.zeros_like(s);hi=lo+4
            for _ in range(9):
                mid=(lo+hi)/2;cur=e.non_target(e.edit(scale(ctrl,mid))[0])
                side=cur<target0;lo=torch.where(side,mid,lo);hi=torch.where(side,hi,mid)
            put(name,scale(ctrl,(lo+hi)/2),ok&(target0>1.e-7))
    # A second valid A for exactly the same B can restore a half-difference without replaying z.
    own=[];valid=[]
    for h in obs:
        key=(h['i'],h['src'],h['step'],h['role'])
        alt=sites.get(key)
        valid.append(alt is not None and h['donor']==0)
        own.append(alt if alt is not None else np.zeros(shape[1:]))
    put('restore_local',-d+match(scale(T(own)[ix],s),d),tensor(np.array(valid))[ix])
    if e.k=='P':
        alt=e.dy(e.msg)
        for i in range(8):
            a=torch.zeros_like(alt);a[:,i]=alt[:,i]
            put('head'+str(i),a,None,*e.pout(a))
            a[:,i]=-e.msg[:,i];put('drop'+str(i),a,None,*e.pout(a))
        q=torch.zeros_like(alt);q[:,[0,1]]=match(alt[:,[0,1]],-2*d)
        for name,w in [('mass',e.dy(e.alpha)[:,:,None]*(e.val-e.gc)),('content',e.alpha[:,:,None]*e.dy(e.val)),('otherheads',q),('allheads',alt),('glimpse',e.dy(e.g))]:
            if name in ('mass','content'):
                a=torch.zeros_like(w);a[:,HEADS]=w[:,HEADS];w=a
            put(name,w,None,*e.pout(w))
    else:
        for i,(res,msg,mass,content,h,att) in e.layer.items():
            ll=e.dec.layers[i-1];b=e.idxL;shared=e.shared
            def align(t):return t[inv][rr,e.align]
            def run(name,y,pre):put(name+str(i),y,None,*e.finish((res if pre else h)+y,i,pre))
            change=align(msg)-msg;change[~shared]=0
            for name,id0 in [('msg',b),('current',b[:,:1]*0+e.m+1),('return',b[:,:1]*0)]:
                dose=torch.zeros_like(msg);dose[rr,id0]=change[rr,id0];run(name,dose,True)
            q=change.clone();q[rr,b]=0;q[:,[0,-1]]=0;run('others',q,True)
            for key,t,ind in [('freeze_pair',h,b),('freeze_ends',h,b.clone().fill_(0)),('freeze_all',h,None)]:
                if key=='freeze_ends':ind[:,1]=e.m+1
                ch=align(t)-t;ch[~shared]=0;dose=torch.zeros_like(msg)
                if ind is None:dose=ch
                else:dose[rr,ind]=ch[rr,ind]
                run(key,dose,False)
            ma=mass[rr,b];co=content[:,None];tot=att[rr,b]
            renorm=ma[:,:,:,None]*(co-tot)/(1-ma[:,:,:,None]).clamp_min(1e-7)
            for name,delta in [('mass',e.dy(ma)[:,:,:,None]*co),('content',ma[:,:,:,None]*e.dy(co)),('renorm',e.dy(renorm))]:
                dose=torch.zeros_like(h);dose[rr,b]=F.linear(delta.flatten(2),ll.multi_head_combine.weight);run(name,dose,True)
        for targets in [(4,5),(5,6),(3,4,5,6)]:
            h=e.z0;total=[]
            for i,ll in enumerate(e.dec.layers,1):
                if i not in targets:h=ll(h);continue
                res,msg,_,_,_=e.attention(h,ll);dose=e.layer[i][1][rr,b][inv]-msg[rr,b]
                total.append(dose);res[rr,b]+=dose;h=res+ll.feedForward(res)
            put('clamp'+''.join(map(str,targets)),torch.cat(total,1),None,e.logitsL(h),norm(h-e.last))
    keys=list(entries);q0=torch.stack(list(entries.values()),1)
    vals=e.cpu(q0);masks0=e.cpu(torch.stack(list(masks.values()),1))
    assert torch.equal(entries['noop'],entries['e0_l1'])
    assert torch.equal(entries['noop'][ok],entries['m1_e0_l1'][ok])
    assert torch.allclose(entries['ordinary'][ok,2],entries['amplify'][ok,2],atol=.00001)
    meta0=e.cpu(torch.stack([cos,cosa,factor,ratio,norm(z),norm(d),norm(dc),norm(commons),norm(ordinary-c)],1))
    out=[];info=[]
    for i,h in enumerate(obs):
        v=pairkey(i);pid=h['pid']
        info.append(dict(pid=pid,k=e.k,**dict(zip(['cos','project_cos','factor','ratio','native','signal','ctrl','common','ordinary'],meta0[i,0]))))
        for a in [0,1]:
            for j,key in enumerate(keys):
                if not masks0[i,a,j]:continue
                out.append((pid,a,key,*vals[i,a,j]))
    return out,info
def support(tag,k,cfg,x,data,matching):
    train='pilot' if tag=='pilot' else 'dev'
    base=load(R/train/f'site_{k}.npz')
    ref={pid:y for pid,y in zip(base['pid'],base['z'])}
    mu=np.array(cfg['mu']);sd=np.array(cfg['scale'])
    def std(y):return (y.reshape(-1,len(sd))-mu)/sd
    tree=cKDTree(std(base['z']));out=[]
    for start in range(0,len(x['pid']),512):
        y=x['z'][start:start+512];ids=x['pid'][start:start+512];dn=(y[:,0]-y[:,1])/2
        alt=np.array([(ref[matching[p]['donor']][0]-ref[matching[p]['donor']][1])/2 if matching[p]['support'] else np.zeros_like(dn[0]) for p in ids])
        alt*=((normal(dn)/normal(alt).clip(1e-9))[:,None,None])
        factor=np.minimum(1,cfg['cap']*(normal(y[:,0])+normal(y[:,1]))/2/normal(dn).clip(1.e-9))
        for name,delta in [('original',0*dn),('amplify',.5*dn*factor[:,None,None]),('ordinary',.5*alt*factor[:,None,None]),('flat',-dn),('flat_ctrl',-alt)]:
            z=std(y+np.stack([delta,-delta],1));w=normal(z);mx=np.abs(z).max(1)
            a=tree.query(z,workers=6)[0]
            for i,p in enumerate(ids):
                if not matching[p]['support'] and name in ('ordinary','flat_ctrl'):continue
                ix=slice(i*2,i*2+2);d=a[ix].max();b=w[ix].max();c=mx[ix].max()
                bits=[d<=cfg['nearest'][j] and b<=cfg['whiten'][j] and c<=cfg['peak'][j] for j in range(3)]
                out.append((p,name,d,b,c,*bits))
    table(R/tag/f'support_{k}.parquet',pd.DataFrame(out,columns='pid arm distance whiten peak q95 q99 q995'.split()))
@torch.inference_mode()
def main(tag):
    check(tag);init()
    for k in 'LP':
        dst=R/tag;cfg=configuration(tag,k);train='pilot' if tag=='pilot' else 'dev'
        x=load(dst/f'site_{k}.npz');bank=load(R/train/f'site_{k}.npz')
        refs=dict(zip(bank['pid'],bank['z']));rows={z['pid']:z for z in read(dst/f'matching_{k}.json.gz')}
        data=tab(dst/'pairs.parquet').set_index('pid').loc[x['pid']];sites={}
        for v,h in zip(x['z'],data.itertuples()):
            if h.donor==1 and h.tier=='C1' and h.comp:sites[h.i,h.src,h.step,h.role]=(v[0]-v[1])/2
        columns='pid side arm M action dose hidden rms rank_n rank_j j_other n_other ties pn pj nominal'.split()
        frames=[];diagnostics=[]
        for idx,obs in enumerate(groups(tag,target)):
            e=Engine(k,obs);e.audit()
            vals,info=intervention(e,obs,refs,cfg,rows,sites)
            a=pd.DataFrame(vals,columns=columns);a['action']=a.action.astype('i2');frames.append(a)
            diagnostics.extend(info)
        table(dst/f'edit_{k}.parquet',pd.concat(frames,ignore_index=True));table(dst/f'dose_{k}.parquet',diagnostics)
        support(tag,k,cfg,x,data,rows)
        print(tag,k,len(rows),len(diagnostics))
    verify()
if __name__=='__main__':main(sys.argv[1])
