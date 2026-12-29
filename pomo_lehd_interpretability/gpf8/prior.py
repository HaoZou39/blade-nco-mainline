"""Cross-source action matrix and first-mistake total effects. Counterfactual costs never enter a native Gap."""
from .shared import *
from .anchors import full,anchor,bucket
from . import oracle
from .state import fourstate
from .suffix import details
def choose(i):
    row,w,d,sides=inputs_for(ctx.TAG,i);ans=[]
    for k in 'LP':
        t=sides[k];q=row[k]['track'];idx=np.flatnonzero(np.diff(q['V'])>0)
        if not len(idx):continue
        step=idx[0];a=active_sets(q,t,step)[0][step+1];p=t[:step+1]
        ans.append(dict(k=k,step=step,kind='first',prefix=np.r_[p,a],cost=0))
        # Pre-specified rank-limited candidates on the same physical prefix, never by neural scores.
        candidates=[]
        for j in list(idx[:3])+[j for j in (74,89,91) if j<len(t)-2]:
            p=t[:j+1];u=t[j+1:];nn=u[np.argsort(d[p[-1],u])[:5]]
            vals=[]
            for h in nn:
                y=vp(d,np.r_[p,h]);r=length(d,y)-q['V'][j];assert r>=0
                vals.append((int(h),int(r)))
            for a0,ca in vals:
                for b,cb in vals:
                    if a0>=b:continue
                    bins=[1,*[round(x*row['opt']/100) for x in (.01,.05,.1,.25,.5,1,2)]]
                    if np.searchsorted(bins,ca,side='right')!=np.searchsorted(bins,cb,side='right'):continue
                    candidates.append((abs(ca-cb),j,min(ca,cb),a0,b,ca,cb))
        if candidates:
            diff,j,_,a0,b,ca,cb=min(candidates)
            for h,cost0,label in [(a0,ca,'matched0'),(b,cb,'matched1')]:
                ans.append(dict(k=k,step=j,prefix=np.r_[t[:j+1],h],cost=cost0,kind=label))
        for z in active_sets(q,t,0):
            if z[1]!=t[1] and d[0,z[1]]:ans.append(dict(k=k,step=0,prefix=[0,z[1]],cost=0,kind='opposite'));break
    return dict(i=i,branches=ans)
def prep(tag,ids):
    root=R/tag
    if not (root/'prior_choices.json.gz').exists():
        batch(tag,'prior_cases',choose,ids)
        table0=[dict(i=i,**a) for i in ids for a in read(output(tag,'prior_cases',i))['branches']]
        save(root/'prior_choices.json.gz',table0)
    if (root/'teacher.npz').exists():return
    x=ctx.X;net.init();out={}
    w=np.array([read(output(tag,'lines',i))['w'] for i in range(len(x))])
    sides={'P':ctx.T['P'],'L':ctx.T['L'],'O':w,'R':np.c_[w[:,0],w[:,1:][:,::-1]],'N':np.stack([greedy(dist(z),[0]) for z in x])}
    props=read(root/'prior_choices.json.gz')
    for source,t in sides.items():
        out[source]=t
        for k in 'LP':
            if source==k:continue
            acts,scores=roll(x,k,t,'trace')
            out[source+k]=acts
            # Selected identity, not a cumulative switching loss.
            out[source+k+'conf']=np.diff(np.sort(scores[:,:-1,:],axis=2)[:,:,-2:],axis=2)[:,:,0]
    for k in 'LP':
        group=[t for t in props if t['k']==k]
        yy=roll(x,k,[q['prefix'] for q in group],ids=[q['i'] for q in group])
        for t,q in zip(yy,group):q['t']=t
    save(root/'branches.json.gz',props)
    npz(root/'teacher.npz',**out)
def cross(i):
    row=read(output(ctx.TAG,'lines',i));x=ctx.X[i];d=distance(x);l=ctx.L[i,0];opt=row['opt'];w=np.array(row['w']);crossed=[];tracks={}
    B=shortsets(x,l)['100'];part=i in ISET;cover=read(output(ctx.TAG,'resources',i))
    for source in 'PLORN':
        t=ids0[source][i]
        if source in 'PL':tr=row[source]['track']
        elif source=='N':tr=oracle.step_trace(d,t,w,full=True)
        else:tr=oracle.step_trace(d,t,t,full=True)
        tracks[source]=tr
        vals=[]
        for j in range(99):
            p=t[:j+1];u=t[j+1:];paths=active_sets(tr,t,j);v=tr['V'][j]
            assert length(d,paths[0])==v
            good=sorted({a[j+1] for a in paths});nn=u[np.argsort(d[p[-1],u],kind='stable')];n=nn[0];need=roles(l,p,u,paths)
            b4=bool(n not in good and len(nn)>1 and d[p[-1],n]<d[p[-1],nn[1]] and need[n] in [1,5] and l[p[-1]]==l[n])
            b6=bool(n not in good and any(n in e and set(e)<=set(u) for e in B.intersection(*[eset(y) for y in paths])))
            q={t[j+1]:tr['V'][j+1]};q.update({a:v for a in good});w0={}
            for k in 'LP':
                a=t[j+1] if source==k else ids0[source+k][i,j+1]
                if a not in q:
                    y=vp(d,np.r_[p,a]);q[a]=length(d,y);w0[int(a)]=y[j+1:]
                assert (a in good)==(q[a]==v)
                vals.append([j,int(k=='P'),a,int(b4),int(b6),n,q[a]-v,int(a in good),min(list(o).index(n)-j-1 for o in paths),len(good)])
            if w0:crossed.append([source,j,w0])
        tracks[source]=dict(vals=vals,tr=tr if source not in 'PL' else None)
    ret=[];discount=[]
    for k in 'LP':
        t=ctx.T[k][i];steps=cover[k]['a']['steps'];tr=row[k]['track']
        for s in steps:
            if not (s['B5'] or s['B7'] or s['B3'] and s['j'] in B3[i,k]):continue
            j=s['j'];n=s['nn'];p=t[:j+1];x0=s['best'][0];base=s['V']
            if x0==n:continue
            if s['B4']:qn=s['vals']['nn_regret']
            else:qn=length(d,vp(d,np.r_[p,n]))-base
            ban=[];ws=active_sets(tr,t,j);u=t[j+1:]
            # A B7 state has at least one strict ban witness. Other incident bans can tie.
            prices=[('B5',None)] if s['B5'] else []
            if s['B7']:
                for b in s['b7proof']:
                    if not (b.get('now') and b.get('later')):continue
                    diff=length(d,np.asarray(b['now']))-length(d,np.asarray(b['later']))
                    assert diff<=0
                    prices.append(('B7' if diff<0 else 'B6_tied_ban',tuple(b['e'])))
            elif s['B3']:prices.append(('B3',None))
            for typ,e in prices:
                if len(p)>1:
                    opts=dict(us=[n]) if e is None else dict(bs=[e])
                    w1=blocks(d,l,np.r_[p,n],**opts);w2=blocks(d,l,np.r_[p,x0],**opts)
                    value=length(d,w1)-length(d,w2) if w1 is not None and w2 is not None else None
                    if typ in ['B5','B7'] and value is not None:assert value<0
                    ban.append(dict(kind=typ,e=e,T0=value,wn=w1,wj=w2))
            discount.append(dict(k=k,j=j,best=x0,n=n,Qn=qn,T0=ban,wait=s['wait']))
    for z in records[i]:
        k=z['k'];step=z['step'];p=np.array(z['prefix']);t=np.array(z['t'])
        y=vp(d,p);assert length(d,y)-row[k]['track']['V'][step]==z['cost']
        tr=oracle.step_trace(d,t,y,len(p)-1,True);shift=len(p)-1
        base=read(output(ctx.TAG,'resources',i))[k]['a']['steps']
        chain=[];prev=set(base[step]['necessary']);witness=[]
        for j in range(shift,99):
            r0=j-shift;paths=active_sets(tr,t,j);u=t[j+1:];p=t[:j+1];n=u[np.argmin(d[t[j],u])]
            need=set(np.flatnonzero(np.isin(roles(l,p,u,paths),[1,5])))
            best=sorted({int(w[j+1]) for w in paths});wait=min(list(w).index(n)-j-1 for w in paths)
            b4=n in need and n not in best and l[n]==l[t[j]] and (d[t[j],u]==d[t[j],n]).sum()==1
            r=tr['V'][r0+1]-tr['V'][r0];a2test=None
            if b4 and len(best)==1 and len(u)>=5 and j>=3:
                values=fourstate(d,l,p,n,paths[0])
                if values['B5_finite'] and l[n]==l[best[0]]:
                    a2test=anchor(d,l,p,n,best[0],'E1',None,rng(ctx.TAG,i,k,j,'branch',z['kind']),paths[0],B)
                    witness.append((j,a2test))
            chain.append(dict(j=j,r=r,b4=b4,wait=wait,nn=n,new=len(need-prev),matched=bool(a2test and any(alt['kind']=='E1' and alt['tier']=='C1' and alt['main'] and alt['comp'] for alt in a2test['out']))))
            prev=need
        ret.append(dict(k=k,step=step,kind=z['kind'],cost=z['cost'],chain=chain,pairs=witness,proof=tr,full=length(d,t)))
    return dict(i=i,cross=crossed,tracks=tracks,discount=discount,branch=ret)
def gather(tag):
    out=[];cases=[];branches=[];qs=[];df=meta(tag)
    for i in range(len(df)):
        row=read(output(tag,'prior',i));opt=read(output(tag,'lines',i))['opt']
        for src,g in row['tracks'].items():
            vals=np.array(g['vals'])
            for k in 'LP':
                a=vals[vals[:,1]==int(k=='P')];assert len(a)==99
                for key,ix0 in [('all',np.ones(99,bool)),('B4',a[:,3]>0),('B6',a[:,4]>0)]:
                    x=a[ix0]
                    out.append(dict(i=i,block=df.blockno[i],src=src,k=k,kind=key,n=len(x),right=x[:,7].sum(),nn=(x[:,2]==x[:,5]).sum(),sum_single_pp=x[:,6].sum()*100/opt))
        for z in row['discount']:
            for q in z['T0']:qs.append(dict(i=i,k=z['k'],j=z['j'],kind=q['kind'],T=z['Qn'],T0=q['T0'],edge=str(q['e'])))
        for h in row['branch']:
            k=h['k'];step=h['step'];origin=read(output(tag,'resources',i))[k]['a']['steps'];base=length(dist(ctx.X[i]),ctx.T[k][i])
            for count in [1,3,5,10,99]:
                y=h['chain'][:count];p=origin[step+1:step+1+count]
                branches.append(dict(i=i,k=k,block=df.blockno[i],j=step,kind=h['kind'],window=count,n=len(y),initial=h['cost'],base=origin[step]['r'],
                    future=sum(q['r'] for q in y),future0=sum(q['r'] for q in p),new=sum(q['new'] for q in y),new0=sum(len(q['starts']) for q in p),b4=sum(q['b4'] for q in y),b40=sum(q['B4'] for q in p),wait=sum(q['wait'] for q in y),wait0=sum(min(q['wait']) for q in p),save=100*(base-h['full'])/opt))
    for key,a in [('cross_policy',out),('previous',branches),('reduced',qs)]:table(R/tag/(key+'.parquet'),a)
def main(tag):
    global ISET,records,ids0,B3
    ctx.setup(tag);ids=ctx.M.index[ctx.M.rank_draw<(2 if tag in ['pilot','dev','cal','novel'] else 5)].tolist()
    if not (R/tag/'teacher.npz').exists():
        prep(tag,ids);os.execv(sys.executable,[sys.executable,'-B','-u','-m',__package__+'.prior',tag])
    ids0=load(R/tag/'teacher.npz');records=defaultdict(list);ISET=set(ids);B3=defaultdict(set)
    for z in read(R/tag/'branches.json.gz'):records[z['i']].append(z)
    step=tab(R/tag/'steps.parquet')
    for (i,k),h in step.groupby(['i','k']):
        g=h[h.B3&~h.B7];ref=h[h.B5|h.B7]
        if len(g) and len(ref):
            cols=['m','dn','local','density','home'];d=cdist(ref[cols]/[15,1e5,1e5,1e5,5e5],g[cols]/[15,1e5,1e5,1e5,5e5])
            B3[i,k]=set(g.j.values[d.argmin(1)])
    batch(tag,'prior',cross,range(len(ctx.X)))
    gather(tag)
if __name__=='__main__':main(sys.argv[1])
