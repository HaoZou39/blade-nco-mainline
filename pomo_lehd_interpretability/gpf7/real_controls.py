"""Supplement. Geometry-matched M1/M3 real message substitutions, at an equal projected dose.
No donor identity ever enters the receiver. Only post-attention messages are used as controls.
"""
from .internal import *
from .statistics import Boot
def aligned_index(tag,k):
    q=tab(R/tag/f'edits_{k}.parquet')
    f=q[['i','kind','tier','side','k','block','opt','m']].reset_index(names='idx')
    ix=f[f.kind.isin(['E1','S1'])].copy();d=tab(R/tag/'matches.parquet')
    for label in ['M1','M3']:
        r=d[d.control==label]
        a=f[f.kind==label][['i','idx','side','tier']].rename(columns={'i':'ci','idx':label})
        y=ix.merge(r[['i','kind','ci']],on=['i','kind'],validate='many_to_one').merge(a,on=['ci','side','tier'],validate='many_to_one').sort_values('idx')
        ix=y.drop(columns='ci')
    return q,ix
def edits(tag,k,obs):
    cfg=get_cfg(tag);root=R/tag
    q,ix=aligned_index(tag,k)
    with np.load(root/f'features_{k}.npz') as f:
        x=f['remote' if k=='P' else 'msg5'].copy()
        if k=='P':
            x=x.reshape(-1,8,16);x[:,[i for i in range(8) if i not in cfg['heads']]]=0
        else:x=x.reshape(-1,2,128)
    assert len(obs)==len(q)==len(x)
    mo=model(k,0);dec=mo.decoder
    rows=[];dev=nw.device;row=torch.arange(BS,device=dev);r=row[:,None]
    for m,z in ix.groupby('m'):
        for index in range(0,len(z),BS):
            y=z.iloc[index:index+BS].reset_index(drop=True);n0=len(y);idx=y.idx.to_numpy()[np.arange(BS)%n0]
            t=[obs[i] for i in idx];xx=tensor(np.stack([s['x'] for s in t]));p=tensor(np.stack([s['p'] for s in t]))
            u=tensor(np.stack([s['u'] for s in t]));a=tensor(np.array([[s['key'][f] for f in ['n','j']] for s in t]))
            loc=(u[:,:,None]==a[:,None,:]).long().argmax(1);cn,cj=loc.T
            if k=='P':
                h=mo.encoder(xx);H=dec.model_params['head_num']
                sq=heads(dec.Wq_first(h[r,p[:,:1]])+dec.Wq_last(h[r,p[:,-1:]]),H)
                key=heads(dec.Wk(h),H);val=heads(dec.Wv(h),H)
                mask=torch.zeros((BS,100),device=dev,dtype=torch.bool).scatter_(1,u,True)
                scores=(sq@key.transpose(-1,-2))/np.sqrt(16.)
                g=(scores.masked_fill(~mask[:,None,None],-torch.inf).softmax(-1)@val).squeeze(2)
                W=dec.multi_head_combine;gl=W(g.flatten(1))
                def proj(v):return F.linear(v.flatten(1),W.weight)
                def run(v):return (((gl+proj(v))[:,None]@h.transpose(1,2))[:,0]/np.sqrt(128)).gather(1,u)
            else:
                h=mo.encoder(xx)
                v=torch.cat([dec.embedding_first_node(h[r,p[:,:1]]),h[r,u],dec.embedding_last_node(h[r,p[:,-1:]])],1)
                layer=cfg['layer']
                for ll in dec.layers[:layer-1]:v=ll(v)
                ll=dec.layers[layer-1];H=ll.model_params['head_num']
                Q,K,V=[heads(fn(v),H) for fn in (ll.Wq,ll.Wk,ll.Wv)]
                A=(Q@K.transpose(-1,-2)/np.sqrt(Q.size(-1))).softmax(-1)
                zw=v+ll.multi_head_combine((A@V).transpose(1,2).flatten(2))
                def proj(v):return v
                def run(z):
                    inp=zw.clone();inp[r,loc+1]+=z
                    out=inp+ll.feedForward(inp)
                    for mod in dec.layers[layer:]:out=mod(out)
                    return dec.Linear_final(out)[:,1:-1,0]
            def target(v,w):
                return v*(norms(proj(w))/norms(proj(v)).clamp_min(1e-10))[:,None,None]
            original=tensor(x[idx]);delta0=tensor(x[idx^1])-original
            doses={'native':0*original,'swap':delta0,'block':-original,'restore':-original+original}
            for name in ['M1','M3']:
                j=y[name].to_numpy()[np.arange(BS)%n0]
                same=tensor(x[j]);d=tensor(x[j^1])-same
                doses[name+'_matched']=target(d,delta0)
                doses[name+'_raw']=d
                doses[name+'_recover']=target(same,original)-original
            values=y.copy()
            costs=np.full((n0,100),-1,dtype=np.int64)
            for j,item in enumerate(t[:n0]):costs[j,item['u']]=item['regret']
            results={}
            for name,dose in doses.items():
                logits=run(dose)
                actions=array(u[row,(10*logits.tanh() if k=='P' else logits).softmax(1).argmax(1)][:n0])
                margins=array((logits[row,cn]-logits[row,cj])[:n0])
                reg=costs[np.arange(n0),actions]
                assert (reg>=0).all()
                if name in ['native','block','restore','swap']:
                    ref=q.iloc[idx[:n0]];assert np.array_equal(ref[name+'_a'],actions),(tag,k,name)
                    assert np.max(abs(ref[name+'_M']-margins))<.001
                results.update({name+'_M':margins,name+'_a':actions,name+'_reg':reg,name+'_dose':array(norms(dose)[:n0]),name+'_projected':array(norms(proj(dose))[:n0])})
            rows.append(pd.concat([values,pd.DataFrame(results)],axis=1))
    f=pd.concat(rows,ignore_index=True)
    for name in ['M1','M3']:
        x0=f[name+'_matched_projected'];ix=x0>1e-9
        assert np.max(abs(x0[ix]-f.swap_projected[ix]))<1.e-3
    table(root/f'path_control_{k}.parquet',f)
def analyze(tag):
    n=int(tab(R/tag/'swap_index.csv').block.max()+1);b=Boot(tag,'posthoc_route',n);rows=[]
    for k in 'PL':
        f=tab(R/tag/f'path_control_{k}.parquet').sort_values('idx')
        a=f[f.side==0].reset_index(drop=True);d=f[f.side==1].reset_index(drop=True)
        assert np.array_equal(a.idx+1,d.idx)
        g=a[['i','block','kind','tier','k']].copy()
        cfg=get_cfg(tag)
        ok=(a.native_reg+d.native_reg)==0
        for name in [z[:-2] for z in a.columns if z.endswith('_M')]:
            g[name+'_transfer']=(a.native_M-d.native_M-a[name+'_M']+d[name+'_M'])/(2*cfg[k+'_scale'])
            g[name+'_drop']=ok.astype(float)-((a[name+'_reg']+d[name+'_reg'])==0).astype(float)
            g[name+'_cost']=50*(a[name+'_reg']+d[name+'_reg']-a.native_reg-d.native_reg)/a.opt
            g[name+'_dose']=(a[name+'_projected']+d[name+'_projected'])/2
            for (kind,tier),z in g.groupby(['kind','tier']):
                for sub,r0 in [('all',z),('both',z[ok.loc[z.index]])]:
                    if len(r0):rows.append(dict(k=k,kind=kind,tier=tier,subset=sub,n=len(r0),op=name,**{w:r0[name+'_'+w].mean() for w in ['transfer','drop','cost','dose']}))
        for (kind,tier),z in g.groupby(['kind','tier']):
            if tier!='C1':continue
            for ref in ['M1','M3']:
                q=z.copy()
                q['contrast']=q.swap_transfer-q[ref+'_matched_transfer']
                b.mean(k+'_'+kind+'_swapMinus'+ref,q,'contrast','SD')
                b.mean(k+'_'+kind+'_realRecoveryVs'+ref,q,ref+'_recover_cost')
                h=q[ok.loc[q.index]]
                if len(h):
                    b.mean(k+'_'+kind+'_bothRecoveryVs'+ref,h,ref+'_recover_drop','probability')
    table(R/tag/'detail_real_controls.csv',rows);b.save()
@torch.inference_mode()
def main(t):
    init();obs=targets(t)
    for k in 'PL':
        if not (R/t/f'path_control_{k}.parquet').is_file():edits(t,k,obs)
    analyze(t);print(t,'real message controls done',flush=True)
if __name__=='__main__':
    for tag in sys.argv[1:]:main(tag)
