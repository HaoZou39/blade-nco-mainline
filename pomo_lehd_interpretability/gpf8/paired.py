from .engine import *
from .preflight import label
from .design import summary
from .panels import split
from .jobs import output,batch
from .oracle import init as cpuinit,vp,tailinfo,legald,length,degree
from .exact import edges
def allrec(tag):
    for obs in groups(tag):yield from obs
def dimensions(z):
    return [z['pid'],z['src'],z['kind'],z['tier'],z['i'],z['block'],z['m'],z['step']]
def rawrows(net0,obs,view,raw=None):
    E=net0;raw=E.raw if raw is None else raw
    y=E.sortedraw(raw);prob=E.sortedraw(E.project(raw).softmax(1))
    a=E.cpu(y);b=E.cpu(E.sortedraw(E.project(raw)));pr=E.cpu(prob)
    idx=E.cpu(E.project(raw).softmax(1).argmax(1));ids=E.cpu(E.u)
    if E.inv is not None:idx=E.cpu(prob.argmax(1))
    for i,z in enumerate(obs):
        for h,t in enumerate(z['pair']):
            r=t['role'];u=np.asarray(r['u']);n,j=z['n'],z['j'];w=a[i,h];v=b[i,h];p=pr[i,h]
            q=int(idx[i,h]);act=int(u[q]);o=np.argsort(-w,kind='stable');rank=np.argsort(o)+1;an,aj=[list(u).index(g) for g in [n,j]]
            other=next(t0 for t0 in o if u[t0] not in (n,j));third=int(u[other])
            res=dict(pid=z['pid'],k=E.k,view=str(view),side=h,action=act,M=float(w[an]-w[aj]),clip=float(v[an]-v[aj]),
                tied=bool((p==p[q]).sum()>1),mismatch=bool(w[q]<w.max()),saturate=bool(v[q]==10 and E.k=='P'),
                rn=rank[an],rj=rank[aj],third=third,gap3=float(w[an if h==0 else aj]-w[other]),p=p[q],pnn=p[an],choice=int((w>w.max()-1).sum()),
                hit=act in r['best'],raw=w.astype('d'),actual=v.astype('d'),prob=p.astype('d'),legal=u)
            yield res
def replay(tag):
    init();check(tag);dst=R/tag;stats=[];scores=[];drifts=[]
    for k in 'LP':
        path=dst/f'raw_{k}.parquet'
        if path.exists():continue
        for num,obs in enumerate(groups(tag)):
            E=Engine(k,obs);E.audit()
            scores.extend(rawrows(E,obs,'0'))
            xx=array(E.x);pp=array(E.p)
            pred=one(xx,k,pp,'one')
            pred=np.take_along_axis(pred,array(E.u),1)
            h=np.abs(pred-array(E.base));match0=(pred.argmax(1)==array(E.base).argmax(1))
            assert h.max()<.01 and match0.all(),(h.max(),tag,num)
            if tag in ['pilot','dev','cal']:
                repeat=Engine(k,obs,shuffle=True)
                delta=np.abs(E.cpu(E.raw)-repeat.cpu(repeat.raw));assert delta.max()<.005
                assert np.array_equal(repeat.cpu(repeat.base.softmax(1).argmax(1)),E.cpu(E.base.softmax(1).argmax(1)))
                dm=E.cpu(E.gather(E.raw))-repeat.cpu(repeat.gather(repeat.raw))
                stats.extend([dict(k=k,pid=z['pid'],err=np.abs(dm[i,:,0]-dm[i,:,1]).max(),repeat=delta[i].max(),raw=h.max()) for i,z in enumerate(obs)])
            more=[z for z in obs if z['primary'] or (z['main'] and z['kind'] in ['M2','M3'])]
            if not more:continue
            for v in [1,2,3,4,5,6,7,'perm','order']:
                E=Engine(k,more,view=v)
                scores.extend(rawrows(E,more,v))
            if k=='P':
                for z in more:
                    x=np.array(z['x'],'d');d=dist(x);l=np.array(z['l'])
                    for v in range(8):
                        y=d4(x,v);assert np.array_equal(d,dist(y))
                        f=y.astype('f');dm=dist(f)-d
                        ll=split(f)[0];orig=split(y)[0]
                        drifts.append(dict(pid=z['pid'],view=str(v),changed=int(np.count_nonzero(dm)//2),max=int(abs(dm).max()),cut=not(np.all(l==ll) or np.all(l!=ll)),physical_cut=not(np.all(l==orig) or np.all(l!=orig))))
            if tag=='pilot' or any(z['kind']=='E1' for z in more):
                for v in range(8):
                    E=Engine(k,more,view=v,dbl=True)
                    scores.extend(rawrows(E,more,'dbl'+str(v)))
        if k=='P':table(dst/'drift.parquet',drifts)
        table(dst/f'numeric_{k}.parquet',stats);table(path,scores)
        print(tag,k,len(scores));scores=[];stats=[]
    verify()
def solve(i):
    rec=ROWS[i];ans=[]
    for z in rec:
        d=dist(z['x']);pid=z['pid'];l=np.array(z['l'])
        for h,t in enumerate(z['pair']):
            p=np.asarray(t['p'],int);q=t['role'];v=q['V']
            acts=QUERIES.get((pid,h),set())|{z['n'],z['j']}
            for a in sorted(acts):
                path=np.r_[p,a];w=vp(d,path);cost=length(d,w)
                assert cost>=v and (cost==v)==(a in q['best'])
                if 'cost' in q:assert cost==q['cost'][q['u'].index(a)]
                ans.append(dict(pid=pid,side=h,action=a,q=cost,reg=cost-v,endpoint=bool(degree(l,w)[a]),cross=l[z['c']]!=l[a],w=w[len(p):]))
    return dict(i=i,answers=ans)
def prepare(tag):
    global ROWS,QUERIES
    cpuinit();check(tag);dst=R/tag
    frames=[]
    for k in 'LP':
        f=tab(dst/f'raw_{k}.parquet',columns=['pid','side','action','view','third'])
        frames+=[f[['pid','side','action']],f[f.view=='0'][['pid','side','third']].rename(columns={'third':'action'})]
        if (dst/f'edit_{k}.parquet').exists():frames.append(tab(dst/f'edit_{k}.parquet',columns=['pid','side','action']))
    QUERIES=pd.concat(frames).groupby(['pid','side']).action.agg(set).to_dict()
    ROWS=defaultdict(list)
    for z in allrec(tag):ROWS['%s%d'%('C' if z['src']=='C' else 'N',z['i'])].append(z)
    batch(tag,'quotes',solve,ROWS.keys())
    a=pd.DataFrame([p for i in ROWS for p in read(output(tag,'quotes',i))['answers']])
    assert not a.duplicated(['pid','action','side']).any()
    table(dst/'quotes.parquet',a)
def classify(tag):
    root=R/tag;info=tab(root/'pairs.parquet');fees=tab(root/'quotes.parquet').drop(columns='w')
    data=[];prices=fees.set_index(['pid','side','action']).reg.to_dict()
    eps=read(Z/'design_lock.json')['epsilon'] if (Z/'design_lock.json').exists() else {'P':1e-6,'L':1e-6}
    for k in 'LP':
        raw=tab(root/f'raw_{k}.parquet')
        raw=raw.merge(fees,how='left',on=['pid','side','action'],validate='many_to_one')
        assert raw.reg.notna().all()
        a,b=[raw[raw.side==side].set_index(['pid','view']).sort_index() for side in [0,1]]
        assert a.index.is_unique and a.index.equals(b.index)
        ix=['action','M','clip','rn','rj','hit','p','third','gap3','choice','tied','mismatch','saturate','reg','endpoint','cross']
        f=a[ix].join(b[ix],lsuffix='A',rsuffix='B').reset_index().merge(info,on='pid',validate='many_to_one')
        f['k']=k;f['UM']=f.MA-f.MB;f['g']=f.UM/2;f['b']=(f.MA+f.MB)/2;f['slack']=f.g-f.b.abs()
        f['ar']=f.actionA==f.n;f['br']=f.actionB==f.j;f['both']=f.ar&f.br;f['fail']=f.ar&~f.br
        f['third']=~(f.br|(f.actionB==f.n));f['new']=f.actionB==f.v
        f['rA']=100*f.regA/f.opt;f['rB']=100*f.regB/f.opt
        f['rpair']=[prices[pid,1,a0]*100/opt for pid,a0,opt in zip(f.pid,np.where(f.MB>0,f.n,f.j),f.opt)]
        f['extra3']=f.rB-f.rpair;f['near']=f.rB<=.01
        f['flip']=(f.MA>0)&(f.MB<0)
        f['v7']=np.select([f.both,~f.ar,f.UM<=0,f.third,(f.MB>=0)&(f.UM>0)],['correct','A_failed','wrong_direction','third','insufficient'],'tie')
        ties=f.tiedA|f.tiedB|f.mismatchA|f.mismatchB
        for name,th in [('cls',eps[k]),('zero',0),('wide',eps[k]*10),('clip',eps[k])]:
            ma,mb=(f.clipA,f.clipB) if name=='clip' else (f.MA,f.MB)
            f[name]=[label(*args,th) for args in zip(f.actionA,f.actionB,f.n,f.j,ma,mb,ties)]
        rank={(pid,view):dict(zip(row.legal,np.argsort(np.argsort(-row.raw,kind='stable'))+1)) for (pid,view),row in zip(a.index,a.itertuples())}
        f['prior']=[rank[pid,v].get(act,0) for pid,v,act in zip(f.pid,f.view,f.actionB)]
        assert (f[f.primary&f.kind.isin(['E1','S1','M1'])].eval('hitA==ar and hitB==br')).all()
        data.append(f)
    f=pd.concat(data,ignore_index=True)
    f['common']=f.groupby(['pid','view']).ar.transform('all')
    table(root/'behavior.parquet',f)
    print(tag,'n',len(f))
@torch.inference_mode()
def pilot():
    init();x=inputs('pilot')['x'];d=[]
    for k in 'LP':
        y=load(R/'pilot'/f'native_{k}.npz');t=y['t']
        for bs in [1,8,128]:
            z=roll(x,k,bs=bs);diff=np.flatnonzero((z!=t).any(1))
            for i in diff:
                j=np.nonzero(z[i]!=t[i])[0][0];a=t[i,j];b=z[i,j]
                d.append(dict(k=k,bs=bs,i=i,step=j,gap=y['score'][i,j-1,a]-y['score'][i,j-1,b],native=a,other=b))
        for m in (5,8,20,40,75):
            yy=[]
            for i,w in enumerate(t):
                u=sorted(w[-m:]);p=w[:-m]
                yy.append(dict(pid=str(i),x=x[i],n=u[0],j=u[1],u=u[-1],v=u[-1],pair=[dict(p=p,role={'u':u,'best':[]})]*2))
            for a in [yy[:64],yy[64:]]:
                for view in [0,'order','perm','fp64']:
                    E=Engine(k,a,view=0 if view=='fp64' else view,dbl=view=='fp64')
                    E.audit()
                    for idx,r in enumerate(rawrows(E,a,view)):
                        if r['side']:continue
                        i=int(r['pid']);act=r['action']
                        if act!=t[i,-m]:
                            gap=y['score'][i,99-m,t[i,-m]]-y['score'][i,99-m,act]
                            d.append(dict(i=i,k=k,m=m,view=view,gap=gap,native=t[i,-m],other=act))
    save('checks/replays.json',d);assert not any(a['gap']>.01 for a in d)
if __name__=='__main__':
    func,tag=sys.argv[1:]
    if func=='infer':
        with torch.inference_mode():
            if tag=='pilot' and not (Z/'checks/replays.json').exists():pilot()
            replay(tag)
    if func=='price':prepare(tag);classify(tag)
