"""Frozen development-only donor bank. Alignment by endpoint/NN/competitor role, never by a fictitious ID."""
from .internal import *
from . import net
from . import lines as ctx
from .jobs import batch
from .oracle import vp,allopt,init as initcpu,length
from .restricted import component
from .exact import dist
from .statistics import groups
def choose(s):
    a=s[s.unique&s.nn_same&(s.m>=3)&(s.m<=75)&(s.B1|s.B4|s.B6)].copy()
    a['group']=np.select([a.B4,a.B6],['B4','B6'],'B1')
    a['stage']=a.m//15
    return a
def donor_plan(tag,k):
    dev=choose(groups('dev'));dev=dev[(dev.k==k)&dev.r.eq(0)].reset_index(drop=True)
    target=choose(groups(tag));target=target[target.k==k]
    m=meta(tag)
    eligible=set(m.index[m.rank_draw<dict(cal=6,confirm=15,replica=10,ood=4,pilot=2)[tag]])
    target=target[target.i.isin(eligible)].copy()
    target['order']=rng('draw_repairs',tag,k).permutation(len(target))
    target=target.sort_values('order').drop_duplicates(['i','group'])
    cols=['nnlen','d2','rel','density','start','home','x','y','sx','sy','radius','m']
    scale=dev[cols].std().to_numpy().clip(.00001)
    out=[]
    for q,r in target.iterrows():
        candidates=dev[(dev.group==r.group)&(abs(dev.m-r.m)<=12)]
        if candidates.empty:continue
        distance=np.linalg.norm((candidates[cols].to_numpy()-r[cols].to_numpy(float))/scale,axis=1)
        d=candidates.iloc[distance.argmin()]
        out.append(dict(i=r.i,k=k,m=r.m,j=r.j,group=r.group,block=r.block,H=r.H,donor=d.i,donorm=d.m,match=distance.min(),r=r.r,opt=r.opt))
    return pd.DataFrame(out)
def items(tag,k,plan,bank=False):
    name='dev' if bank else tag
    x=inputs(name)['x'];t=load(R/name/f'native_{k}.npz')['t']
    out=[]
    for r in plan.itertuples():
        i,m=(r.donor,r.donorm) if bank else (r.i,r.m)
        p=t[i,:-m];u=np.sort(t[i,-m:]);d=dist(x[i])
        n,j=u[np.argsort(d[p[-1],u],kind='stable')[:2]]
        out.append(dict(x=x[i],p=p,u=u,n=n,j=j))
    return out
@torch.inference_mode()
def edit(k,records,config,donors=None):
    ix=padded(len(records));b=len(ix);rr=[records[j] for j in ix]
    x=tensor(np.stack([s['x'] for s in rr]))
    pad=np.full((b,100),-1,'i8')
    for j,z in enumerate(rr):pad[j,:len(z['p'])]=z['p']
    h=nw.finish(k,nw.encode(k,x)[0]);dec=model(k,0).decoder
    row=torch.arange(b,device=x.device);r=row[:,None]
    idx=tensor(np.array([[a['n'],a['j']] for a in rr]))
    cur=tensor(np.array([[a['p'][-1]] for a in rr]));first=tensor(pad[:,:1])
    legal=torch.ones((b,101),dtype=torch.bool,device=x.device).scatter_(1,tensor(pad%101),False)[:,:100]
    if k=='P':
        pack=nw.net.pack(None,h)
        native=nw.net.context(pack,first,cur,legal[:,None])
        g=(native['att']@pack.v).squeeze(2)
        loc=config['heads'];act=g[:,loc];W=dec.multi_head_combine
        def forward(dose):
            q=g.clone();q[:,loc]+=dose;gl=W(q.flatten(1))
            logits=(gl[:,None]@h.transpose(-1,-2))[:,0]/np.sqrt(128)
            return (10*logits.tanh()).masked_fill(~legal,-torch.inf).softmax(1).argmax(1)
    else:
        # Mixed m are handled outside with grouping by cardinality.
        u=tensor(np.stack([s['u'] for s in rr]))
        z=torch.cat([dec.embedding_first_node(h[r,first]),h[r,u],dec.embedding_last_node(h[r,cur])],1)
        layer=config['layer']
        for ll in dec.layers[:layer]:z=ll(z)
        at=(u[:,:,None]==idx[:,None,:]).long().argmax(1)+1
        act=z[r,at]
        def forward(dose):
            y=z.clone();y[r,at]+=dose
            for ll in dec.layers[layer:]:y=ll(y)
            q=dec.Linear_final(y)[:,1:-1,0].softmax(1).argmax(1)
            return u[row,q]
    if donors is None:return array(act[:len(records)])
    v=tensor(donors[ix]);a=(v-act)*.5
    noise=torch.randn_like(a)
    results={}
    for label,dose in [('native',a*0),('donor',a),('noise',match(noise,a)),('non_target',match(v.roll(1,0)-act,a)),('opposite',-a)]:
        results[label]=array(forward(dose)[:len(records)])
    results['dose']=array(norms(a)[:len(records)])
    return results
def edits(tag,k,plan):
    cfg=read(R/'dev/localize.json');torch.manual_seed(20261229)
    obs=items(tag,k,plan);bank=items(tag,k,plan,True)
    def batcher(records):
        for m in sorted(set(len(s['u']) for s in records)):
            where=[j for j,s in enumerate(records) if len(s['u'])==m]
            for i in range(0,len(where),BS):
                a=np.array(where[i:i+BS]);yield a,[records[j] for j in a]
    hidden={}
    for ix,w in batcher(bank):
        h=edit(k,w,cfg)
        hidden.update(dict(zip(ix,h)))
    values=defaultdict(lambda:np.zeros(len(plan)))
    for ix,w in batcher(obs):
        for key,v in edit(k,w,cfg,np.stack([hidden[j] for j in ix])).items():values[key][ix]=v
    t=load(R/tag/f'native_{k}.npz')['t']
    assert np.array_equal(t[plan.i,-plan.m],values['native'])
    tours={'native':t[plan.i]}
    x=inputs(tag)['x']
    for key,r in values.items():
        if key=='dose':continue
        r=r.astype('i8');y=t[plan.i].copy()
        idx=np.flatnonzero(r!=values['native'])
        if len(idx):
            y[idx]=roll(x,k,[np.r_[obs[j]['p'],r[j]] for j in idx],ids=plan.i.to_numpy()[idx])
        tours[key]=y
    npz(R/tag/f'donor_{k}.npz',dose=values['dose'],**tours)
    table(R/tag/f'donor_{k}.csv',plan)
def price(i):
    d=dist(X[i]);l=L[i,0];a=read(output(TAG,'lines',i));w=np.array(a['w'])
    rows=[]
    for k in 'PL':
        data,plan=REC[k]
        for j in plan.index[plan.i==i]:
            q=plan.loc[j];m=int(q.m);u={}
            changed={}
            for key,ts in data.items():
                if key=='dose':continue
                y=ts[j];act=int(y[-m])
                if act not in changed:
                    if key=='native':r=int(q.r);cs=a[k]['comp']
                    else:
                        r=length(d,vp(d,y[:len(y)-m+1]))-a[k]['track']['V'][len(y)-m-1]
                        cs=component(d,l,[0],w,y)
                    changed[act]=(r,cs['parts'])
                r,parts=changed[act];assert r>=0
                rows.append(dict(i=i,k=k,m=m,group=q.group,condition=key,donor=q.donor,match=q.match,dose=data['dose'][j],a=act,regret=r,tour=length(d,y),opt=q.opt,ep=parts[1],inside=parts[3],block=q.block))
    return dict(rows=rows)
def run(tag):
    global TAG,REC,X,L
    TAG=tag;check(tag)
    if any(not (R/tag/f'donor_{k}.csv').exists() for k in 'PL'):
        net.init()
        for k in 'PL':edits(tag,k,donor_plan(tag,k))
        os.execv(sys.executable,[sys.executable,'-B','-m','pomo_lehd_interpretability.gpf7.repair',tag])
    initcpu();q=inputs(tag);X=q['x'];L=q['lab']
    REC={k:(load(R/tag/f'donor_{k}.npz'),tab(R/tag/f'donor_{k}.csv')) for k in 'PL'}
    ids=sorted(set.union(*(set(p.i) for t,p in REC.values())))
    batch(tag,'repair',price,ids)
    table(R/tag/'repair.parquet',[row for i in ids for row in read(output(tag,'repair',i))['rows']])
if __name__=='__main__':run(sys.argv[1])
