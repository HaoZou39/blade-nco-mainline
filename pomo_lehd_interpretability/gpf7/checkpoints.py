"""Local, read-only TSP100 checkpoint inventory and real-instance replays."""
from .internal import *
from .statistics import Boot
import copy
def real():
    base=tab('tsplib46.parquet')
    df=tab(V6/'run/real/data.parquet');assert len(df)==46
    rows=[]
    for a in df.itertuples():
        f=load(V6/f'run/real/input/{a.i}.npz');d=np.floor(cdist(f['raw'],f['raw'])+.5).astype('i8')
        assert hash_arr(f['x'])==a.coord and np.array_equal(d,f['d'])
        for k in 'PL':
            old=base[(base.name==a.id)&(base.k==k)].iloc[0]
            dest=Z/'tsplib_rerun'/f'{a.i}_{k}.json'
            if not dest.exists():
                y=old.t if old.rerun else roll(f['x'][None].astype('f'),k,bs=1)[0]
                c=cost(d,y);assert c>=a.opt
                save(dest,dict(i=a.i,k=k,name=a.id,n=a.n,opt=a.opt,t=y,cost=c,historical=old.historical,gap=100*(c/a.opt-1),same_tour=np.array_equal(y,f[k]),coord=a.coord))
            rows.append(read(dest))
    table('tsplib_rerun.parquet',rows)
    print(len(rows),'real tours complete',flush=True)
def scores(mo,xx,seq,decision):
    b,n=xx.shape[:2];r=torch.arange(b,device=xx.device);dec=mo.decoder
    h=mo.encoder(xx)
    H=dec.model_params['head_num'];A=dec.model_params['qkv_dim']
    Q=dec.Wq_first(h[r,seq[:,0,None].flatten()][:,None])
    K=heads(dec.Wk(h),H);V=heads(dec.Wv(h),H)
    mask=torch.ones((b,n),device=xx.device,dtype=torch.bool);mask.scatter_(1,seq,False)
    t=seq[:,-1];p=[seq]
    for j in range(seq.size(1),n):
        q=heads(Q+dec.Wq_last(h[r,t][:,None]),H)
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
def replay(tag,mo,epoch,obs):
    root=R/tag;X=inputs(tag)['x'];out=[]
    for i in range(0,len(X),BS):
        x=X[i:i+BS];ix=padded(len(x));pref=np.zeros((BS,1),int)
        out.append(scores(mo,tensor(x[ix]),tensor(pref),False)[:len(x)])
    y=np.concatenate(out);assert (np.sort(y,axis=1)==np.arange(100)).all()
    if epoch==3100:assert np.array_equal(y,load(root/'native_P.npz')['t'])
    q=tab(root/'roots.parquet');opt=q[q.k=='P'].sort_values('i').opt.to_numpy()
    v=np.array([cost(dist(x),t) for x,t in zip(X,y)]);assert (v>=opt).all()
    npz(root/f'epoch{epoch}.npz',t=y,cost=v,opt=opt)
    g=defaultdict(list);rows=[]
    for z in obs:
        if z['key']['kind'] in ['E1','S1','M1','M3']:g[len(z['p'])].append(z)
    for m,batch in g.items():
        for i in range(0,len(batch),BS):
            chunk=batch[i:i+BS];ix=padded(len(chunk));x=np.stack([z['x'] for z in chunk]);p=np.stack([z['p'] for z in chunk])
            a,M=scores(mo,tensor(x[ix]),tensor(p[ix]),True)
            for j,z in enumerate(chunk):
                f=z['key'];n=f['n'];q=f['j'];r=z['regret'][list(z['u']).index(a[j])]
                rows.append(dict(**{k:f[k] for k in ['i','kind','tier','block','m','side']},a=int(a[j]),M=M[j,n]-M[j,q],hit=r==0,take=a[j]==n,rpp=100*r/f['opt']))
    res=pd.DataFrame(rows);a=res.iloc[::2].reset_index(drop=True);b=res.iloc[1::2].reset_index(drop=True)
    assert (a.i==b.i).all()
    if epoch==3100:
        u=tab(root/'behavior.parquet');key=['i','kind','side']
        q=u[(u.k=='P')&(u.variant=='original')&(u.view=='0')].set_index(key).loc[res.set_index(key).index]
        assert np.array_equal(q.a,res.a)
    table(root/f'epoch{epoch}_action.parquet',res)
    z=a[['i','block','tier','kind']].copy();z['correct']=a.M>b.M;z['both']=a.hit&b.hit;z['flip']=(a.M>0)&(b.M<0);z['takeB']=b['take'];z['rpp']=(a.rpp+b.rpp)/2
    summary=z.groupby(['kind','tier']).agg(n=('i','size'),direction=('correct','mean'),both=('both','mean'),flip=('flip','mean'),takeB=('takeB','mean'),loss=('rpp','mean')).reset_index()
    summary['epoch']=epoch;summary['gap']=np.mean(100*(v/opt-1))
    table(root/f'epoch{epoch}.csv',summary)
@torch.inference_mode()
def run():
    init()
    target=Path(read('design_lock.json')['source']['P']['path']);inventory=[]
    files=sorted(target.parent.parent.glob('saved_tsp100*/checkpoint-*.pt'))
    for path in files:
        obj=torch.load(path,map_location='cpu',weights_only=True);epoch=obj['epoch'];copy_model=copy.deepcopy(model('P',0))
        copy_model.load_state_dict(obj['model_state_dict'],strict=True);copy_model.requires_grad_(False).eval()
        inventory.append(dict(path=str(path),sha=digest(path),epoch=epoch,params=parameter_hash(copy_model)))
    save('checks/additional_weights.json',inventory)
    for tag in ['confirm','replica','ood']:
        obs=targets(tag)
        for rec in reversed(inventory):
            epoch=rec['epoch']
            if (R/tag/f'epoch{epoch}.csv').is_file():continue
            obj=torch.load(rec['path'],map_location='cpu',weights_only=True)
            copy_model.load_state_dict(obj['model_state_dict'],strict=True);assert parameter_hash(copy_model)==rec['params']
            replay(tag,copy_model,epoch,obs)
        table(R/tag/'detail_epochs.csv',pd.concat([tab(R/tag/('epoch'+str(r['epoch'])+'.csv')) for r in inventory]))
        print(tag,'checkpoint cross-check complete',flush=True)
    verify();real();verify()
if __name__=='__main__':run()
