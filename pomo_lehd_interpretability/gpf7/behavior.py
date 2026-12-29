"""Complete, physical, batch-frozen rollouts for both orientations and D4."""
from .net import *
from .exact import dist,cost,spent
from .jobs import output
from .challenge import DESIGNS
from collections import defaultdict
def dataset(tag,geo=True):
    select=tab(R/tag/'selection.csv')
    for i,group in select.groupby('i'):
        rec=read(output(tag,'swap',i));cond=read(output(tag,'geo',i))
        for k in group.kind:
            g=rec['cases'][k]
            variants={'original':dict(x=rec['x'],l=rec['l'],gp=rec['gp'],opt=cond['opt'])}
            if geo and k in ('E1','S1'):variants.update(cond['geo'][k]['variants'])
            for name,z in variants.items():
                x=np.asarray(z['x'],dtype='f');d=dist(x)
                for a,item in enumerate(g['pair']):
                    params=dict(i=i,kind=k,variant=name,side=a,block=rec['block'],family=rec['family'],tier=g['tier'],m=g['m'],c=g['c'],n=g['n'],j=g['j'],remote=g['u' if a==0 else 'v'],opt=z['opt'],h=z['gp']['h'],H=z['gp']['H'],F=z['gp']['F'])
                    p=np.array(item['p']);b=item['edge'] or item['role']
                    assert len(p)==100-g['m'] and p[0]==0 and p[-1]==g['c']
                    params.update({nm:b[nm] for nm in ('T','T0','gamma','price','local','future','advantage')})
                    params.update(wait=min(item['wait']),prefix=spent(d,p),V=b['V']+spent(d,p)-b['startcost'],best=b['best'][0],distance=int(d[g['c'],params['remote']]))
                    yield dict(key=params,x=x,p=p,l=np.asarray(z['l']),u=np.asarray(b['u']),regret=np.asarray(b['cost'])-b['V'],role=item['role'],edge=item['edge'],e=g['e'])
@torch.inference_mode()
def forward(x,p,k,bs=128):
    # physical scores. POMO is clipped only after capturing its native raw logits.
    r=torch.arange(bs,device=nw.device);q=padded(len(x),bs)
    xx=tensor(x[q]);pp=tensor(p[q]);b,n=xx.shape[:2]
    h=nw.finish(k,nw.encode(k,xx)[0])
    first=pp[:,0];cur=pp[:,-1]
    mask=torch.ones((b,n),device=xx.device,dtype=torch.bool).scatter_(1,pp,False)
    u=(torch.arange(n,device=xx.device)[None]+n*~mask).sort(1).values[:,:n-pp.shape[1]]
    dec=nw.adapters[k].model.decoder
    if k=='P':
        raw=nw.net.context(nw.net.pack(None,h),first[:,None],cur[:,None],mask[:,None])['raw'][:,0].gather(1,u)
        z=10*torch.tanh(raw)
    else:
        v=torch.cat([dec.embedding_first_node(h[r,first])[:,None],h[r[:,None],u],dec.embedding_last_node(h[r,cur])[:,None]],1)
        for layer in dec.layers:v=layer(v)
        raw=dec.Linear_final(v)[:,1:-1,0];z=raw
    a=u.gather(1,z.softmax(1).argmax(1,keepdim=True))[:,0]
    return tuple(array(t[:len(x)]) for t in (a,u,raw,z))
def vector(k,records,mode):
    x=np.stack([z['x'] for z in records]);p=np.stack([z['p'] for z in records])
    ids=np.arange(100);raw64=x.astype('d')
    if mode=='perm':
        ids=rng('perm100').permutation(100);p=np.argsort(ids)[p];x=x[:,ids]
    elif mode=='order':p[:,1:-2]=p[:,1:-2][:,::-1]
    elif mode=='reverse':p=p[::-1].copy();x=x[::-1].copy()
    elif mode:
        y=d4(raw64,mode)
        for i in range(len(x)):assert np.array_equal(dist(y[i]),dist(x[i]))
        x=y.astype('f')
    a,u,raw,z=forward(x,p,k)
    tours=roll(x,k,p)
    if mode=='reverse':a,u,raw,z,tours=(q[::-1] for q in (a,u,raw,z,tours))
    assert np.array_equal(tours[:,p.shape[1]],a)
    for h,obj in enumerate(records):
        row=obj['key'].copy()
        v=ids[u[h]];t=ids[tours[h]];d=dist(obj['x'])
        n,j=row['n'],row['j'];bn=list(v).index(n);bj=list(v).index(j)
        assert set(v)==set(obj['u'])
        act=int(ids[a[h]]);reg=int(obj['regret'][list(obj['u']).index(act)])
        assert (reg==0)==(act==row['best'])
        full=cost(d,t)
        if mode!='order':assert full>=row['V']+reg
        y=x[h] if mode!='reverse' else x[-1-h]
        diff=int(np.count_nonzero(dist(y)!=d[np.ix_(ids,ids)])//2)
        row.update(k=k,view=str(mode),a=act,reg=reg,rpp=100*reg/row['opt'],M=float(raw[h,bn]-raw[h,bj]),clipped=float(z[h,bn]-z[h,bj]),
            rank_n=int(1+(z[h]>z[h,bn]).sum()),rank_j=int(1+(z[h]>z[h,bj]).sum()),hit=act==row['best'],take=act==n,
            third=act not in (n,j),tour=full,cross=int((obj['l'][t]!=obj['l'][np.roll(t,1)]).sum()),gap=100*(full/row['opt']-1),
            drift_edges=diff,tail=t[len(obj['p']):].tolist(),suffix_regret=full-row['V'] if mode!='order' else None)
        yield row
def pairs(table,cols=('i','kind','variant','k','view')):
    a=table[table.side==0].set_index(list(cols)).sort_index()
    b=table[table.side==1].set_index(list(cols)).sort_index()
    assert a.index.is_unique and a.index.equals(b.index)
    f=a[['block','family','tier','m','n','j','h','H','opt']].copy()
    for k in ['M','hit','reg','a','take','rank_n','rpp','third','wait','T','price','gamma','advantage','V','distance','tour','gap','prefix','suffix_regret']:
        if k in a:
            for side,w in zip('AB',[a,b]):f[k+side]=w[k]
    f['delta']=a.M-b.M;f['correct']=f.delta>0;f['flip']=(a.M>0)&(b.M<0)
    f['both']=a.hit&b.hit;f['change']=a.a!=b.a;f['third']=a.third|b.third
    f['loss']=(a.rpp+b.rpp)/2;f['reg']=(a.reg+b.reg)/2
    f['type']=np.select([f.both,(a.a!=a.n),f.delta<=0,b.third,(b.M>=0)&(f.delta>0)],['correct','A_failed','wrong_direction','third','insufficient'],'tie')
    f['type4']=(a.M>0)&(b.M>=0)&(f.delta>0)
    return f.reset_index()
def run(tag):
    check(tag);init()
    groups=defaultdict(list)
    for rec in dataset(tag):groups[rec['key']['m'],rec['key']['variant']].append(rec)
    result=[]
    for (m,name),obs in sorted(groups.items()):
        for k in 'PL':
            f=R/tag/'behavior'/f'{name}_{m}_{k}.parquet'
            if not f.exists():
                rows=[]
                for lo in range(0,len(obs),BS):
                    chunk=obs[lo:lo+BS]
                    for mode in ([*range(8),'perm','order','reverse'] if name=='original' else [0,'reverse']):
                        rows.extend(vector(k,chunk,mode))
                table(f,rows)
            result.append(tab(f))
    f=pd.concat(result,ignore_index=True)
    ix=['i','kind','variant','k','side']
    g=f.set_index(ix).sort_index()
    for mode in ('reverse','order'):
        u=g[g.view==mode];v=g[g.view=='0'].loc[u.index]
        assert np.array_equal(v.a,u.a) and np.allclose(v.M,u.M,rtol=1e-5,atol=2e-4)
    table(R/tag/'behavior.parquet',f)
    q=pairs(f);table(R/tag/'pairs.parquet',q)
    print(dict(rows=len(f),pairs=len(q),distinct=f.i.nunique()))
    print(q[(q.view=='0')&(q.variant=='original')].groupby(['k','kind']).agg({'both':['mean','size'],'delta':'mean','loss':'mean'}))
if __name__=='__main__':run(sys.argv[1])
