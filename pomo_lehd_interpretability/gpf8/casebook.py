"""Deterministic contrasting cases. Physical graph uniqueness is independent of source and dose."""
from .base import *
from .paired import allrec
from .jobs import output
def cases(tags):
    picks=[];searched=[];seen=set()
    for tag in tags:
        dst=R/tag;f=tab(dst/'behavior.parquet')
        a=f[(f.view=='0')&f.primary&f.kind.isin(['E1','S1','M1'])].copy()
        a['graph']=np.where(a.src=='C','C','N')+a.i.astype(str)
        a['key']=a.pid+'_'+a.k
        net=tab(dst/'savings.parquet');net=net[(net.side==1)&net.primary].copy()
        net['key']=net.pid+'_'+net.k
        cp=f[f.view.isin(list('01234567'))].groupby(['pid','k']).actionB.nunique()
        a['sensitive']=[cp.get((r.pid,r.k),1)>1 for r in a.itertuples()]
        def choose(key,g,metric='rB',comment='',arm=None):
            searched.append(dict(tag=tag,case=key,hits=len(g),searched=len(a),arm=arm))
            for mode in ('median','extreme'):
                if g.empty:continue
                order=(g[metric]-g[metric].median()).abs().sort_values().index if mode=='median' else g[metric].abs().sort_values(ascending=False).index
                for h in order:
                    r=g.loc[h]
                    if (tag,r.graph) in seen:continue
                    seen.add((tag,r.graph));picks.append(dict(tag=tag,graph=r.graph,pid=r.pid,i=int(r.i),k=r.k,kind=r.kind,case=key,mode=mode,cls=r.cls,explanation=comment,arm=arm,src=r.src,rB=r.rB,extra3=r.extra3))
                    break
        for name,text in [('A2k','n 仍高于 j，但公共或新候选在全体排序中胜出。'),('A3','j 已超过 n，第三候选仍胜出。'),('A1','分差朝相反方向变化。'),('A2n','偏好更新方向正确，模型仍访问 n。'),('A4','模型在两侧均选择唯一最优动作。')]:
            choose(name,a[(a.cls==name)&(a.kind=='E1')],comment=text)
        choose('A0_to_correct',a[(a.cls=='A0')&a.br],comment='B 侧正确不能抵消 A 侧的错误。')
        choose('entered',a[a.new&a.third],comment='换入的远端节点胜出。')
        choose('common',a[~a.new&a.third],comment='共同候选中有节点排在 n 和 j 前面。')
        choose('third_cheaper',a[(a.extra3<0)&a.third&~a.tiedB],'extra3','第三候选比仅从 n 和 j 中按偏好选点更便宜。')
        choose('view',a[a.sensitive],comment='同一物理前缀随坐标方向改变了动作。')
        choose('ordinary',a[a.kind=='M1'],comment='普通动作反转也形成偏好冲突。')
        choose('short',a[a.kind=='S1'],comment='禁止指定短边后动作恢复。')
        for goal,mask in [('restore_gain',net.reg_save>0),('restore_harm',net.reg_save<0)]:
            h=net[(net.arm=='restore_same')&mask];q=a[a.key.isin(h.key)].copy()
            q['change']=q.key.map(h.set_index('key').reg_save)
            choose(goal,q,'change','独立同类供体恢复后受体动作损失发生变化。','restore_same')
        for k in 'LP':
            choose('natural_'+k,a[(a.src==k)&(a.k==k)&(a.kind=='E1')],comment='B 为模型自身未改动的真实前缀。')
        tasks=[p for p in picks if p['tag']==tag]
        wanted={h['pid'] for h in tasks};records={z['pid']:z for z in allrec(tag) if z['pid'] in wanted}
        quote=tab(dst/'quotes.parquet');cont=tab(dst/'continuations.parquet')
        def dump(df,pid):
            h=df[df.pid==pid].copy()
            return json.loads(h.to_json(orient='records',double_precision=15))
        for k in 'LP':
            raw=tab(dst/f'raw_{k}.parquet');edit=tab(dst/f'edit_{k}.parquet')
            for r in tasks:
                if r['k']!=k:continue
                pid=r['pid'];rec=records[pid]
                i=r['i'];r['file']=f"casebook/{tag}_{pid}_{k}.json.gz"
                record=dict(identity=r,graph=rec,raw=dump(raw,pid),actions=dump(quote,pid),continuations=dump(cont,pid),interventions=dump(edit,pid))
                if r['src']!='C':
                    t=load(dst/f'native_{k}.npz')['t'][i];record['native']=t
                    record['step']=read(output(tag,'resources',i))[r['src']]['a']['steps'][rec['step']]
                save(r['file'],record)
        trans=tab(dst/'transitions.parquet');q=tab(dst/'steps.parquet');x=inputs(tag)
        for label,h,comment in [('new',trans[(trans.initial==2)&(trans.j>0)],'初始解全部排斥该职责，形成新职责前已有损失。'),
            ('free',trans[(trans.initial==3)&(trans.prior==0)&(trans.j>0)],'初始可替代职责在无损动作后成为必要。'),('joint',q[q.zero>0],'一组单价为零的资源具有正联合价格。')]:
            searched.append(dict(tag=tag,case=label,hits=len(h),searched=len(q) if label=='joint' else len(trans)))
            for v in h.sort_values('r',ascending=False).itertuples():
                i=v.i;g='N'+str(i);k=v.k
                if (tag,g) in seen:continue
                seen.add((tag,g));key=f'casebook/{tag}_N{i}_{k}_{label}.json.gz'
                item=dict(tag=tag,graph=g,i=i,k=k,case=label,mode='extreme',explanation=comment,src=k,file=key);picks.append(item)
                native=load(dst/f'native_{k}.npz');t=native['t'][i]
                save(key,dict(identity=item,x=x['x'][i],l=x['lab'][i,0],t=t,step=v.j,line=read(output(tag,'lines',i)),resources=read(output(tag,'resources',i))[k],account=read(output(tag,'account',i))[k],scores=native['score'][i,v.j,t[v.j+1:]]))
                break
    table('casebook/index.csv',picks);table('casebook/search.csv',searched)
    assert len(seen)==len(picks)>=20
    write('casebook/replay.py',(SRC/'case_replay.py').read_bytes())
    subprocess.run([sys.executable,'-B',str(Z/'casebook/replay.py')],check=True)
if __name__=='__main__':cases(['confirm','replica'])

def recertify():
    """Re-solve the exact optimization behind every published case, including median cases."""
    from . import verification as audit
    from . import oracle
    oracle.init()
    rows=[]
    for tag,g in tab('casebook/index.csv').groupby('tag'):
        audit.tag0=tag
        for row in g.itertuples():
            z=read(row.file);oracle.clear()
            if 'graph' in z:
                audit.Z0={row.pid:z['graph']}
                valid=audit.verify_pairs(row.pid)
                method=valid['cases'][0]['method']
            else:
                d=audit.intd(z['x'])
                perm=rng(tag,row.file,'recertify').permutation(100);inv=np.argsort(perm)
                vals=z['line'][row.k]['track']['V']
                ids=sorted({0,z['step']-1,z['step'],z['step']+1} & set(range(100)))
                paths=[perm[oracle.vp(d[np.ix_(perm,perm)],inv[z['t'][:j+1]])] for j in ids]
                assert all(audit.sum0(d,w)==vals[j] for w,j in zip(paths,ids))
                valid=dict(ids=ids,paths=paths,perm=perm);method='fresh prefix permutation'
            save('checks/cases/'+Path(row.file).name,valid)
            rows.append(dict(tag=tag,graph=row.graph,case=row.case,method=method,verified=True))
    table('casebook/rechecked.csv',rows)

GRID_TEST='''"""Re-enumerate the additional 11-node grid fixtures, without the models or solvers."""
from itertools import permutations,combinations
from pathlib import Path
import numpy as np,gzip,json
def solve(z):
    x=np.array(z["x"],float);D=np.rint(1e6*np.linalg.norm(x[:,None]-x[None],axis=2)).astype(int)
    group=set(map(tuple,z["group"]));N=z["n"];J=z["j"]
    trace=[]
    for h,rec in enumerate(z["pair"]):
        p=rec["p"];u=rec["role"]["u"]
        assert len(p)+len(u)==len(x) and sorted(p+u)==list(range(len(x)))
        paths=[]
        for t in permutations(u):
            w=p+list(t);e={tuple(sorted((w[i-1],w[i]))) for i in range(len(w))}
            paths.append((int(D[w,np.roll(w,-1)].sum()),t,e&group))
        def v(S=(),a=None):
            return min(r for r,w,e in paths if not e.intersection(S) and (a is None or w[0]==a))
        val=v();q={a:v(a=a) for a in u};best=[a for a in u if q[a]==val];vb=v(group)
        assert best==([J] if h else [N]) and vb==rec["role"]["V0"]
        assert [q[a] for a in u]==rec["role"]["cost"] and val==rec["role"]["V"]
        assert [a for a in u if v(group,a)==vb]==[N]
        assert (vb>val)==bool(h)
        for e in group:assert v(group-{e})==val
        opt=[(t,s) for r,t,s in paths if r==val];examples=[]
        if h:
            for w,used in opt:
                for l in range(1,len(w)):
                    old=[s for t,s in opt if t[:l-1]==w[:l-1]]
                    left=[s for t,s in opt if t[:l]==w[:l]]
                    new=set.intersection(*left)-set.intersection(*old)
                    for edge in new:
                        examples.append(dict(prefix=p+list(w[:l]),edge=edge,price=val,unvisited=set(edge)<=set(w[l:])))
        trace.append(dict(group_price=vb-val,nopt=len(opt),free_change=len(examples),future=sum(s["unvisited"] for s in examples)))
    return trace
if __name__=="__main__":
    base=Path(__file__).resolve().parent
    for f in sorted((base/"grid").glob("*.json.gz")):
        print(f.name,solve(json.loads(gzip.decompress(f.read_bytes()))))
'''
def grids(tags):
    """Post-run verification and D4 replays on all diagnostic grid hits, for reporting only."""
    from .engine import Engine,torch,init,norm
    from .preflight import label
    from .paired import rawrows
    write('casebook/grid_replay.py',GRID_TEST)
    import runpy
    solve=runpy.run_path(str(Z/'casebook/grid_replay.py'))['solve']
    assert init()['params']==read('checks/gpu.json')['params']
    rows=[]
    for tag in tags:
        file=R/tag/'grid_behavior.parquet';summary=tab(file)
        if not len(summary):continue
        obs=[read(output(tag,'grid',int(idx[4:])))['hit'] for idx in summary.pid.unique()]
        verify={}
        for z in obs:
            verify[z['pid']]=solve(z)
            save(f"casebook/grid/{tag}_{z['pid']}.json.gz",z)
        with torch.inference_mode():
            for k in 'LP':
                for view in range(8):
                    e=Engine(k,obs,view=view);e.audit()
                    for name,fac in [('native',0.),('erase',.5),('gain',-.25),('swap',1.)]:
                        move=e.dy(e.z)*fac
                        raw=e.edit(move)[0];q=list(rawrows(e,obs,view,raw))
                        for i,z in enumerate(obs):
                            a,b=q[i*2:i*2+2];state=verify[z['pid']][1]
                            if view==0 and name in ('native','gain'):
                                g=summary[(summary.k==k)&(summary.pid==z['pid'])].iloc[0]
                                assert b['action']==g['B' if name=='native' else 'edit']
                                if name=='native':assert g.A==a['action']
                            r=z['pair'][1]['role']
                            item=dict(tag=tag,k=k,pid=z['pid'],view=view,arm=name,n=z['n'],j=z['j'],MA=a['M'],MB=b['M'],A=a['action'],B=b['action'],dose=float(e.cpu(norm(move))[i,1]),cls=label(a['action'],b['action'],z['n'],z['j'],a['M'],b['M']),reg=r['cost'][r['u'].index(b['action'])]-r['V'],**state)
                            if name=='native':
                                for elem in (['cancel','err','head'] if k=='P' else [f'msg{ix}' for ix in range(1,7)]):
                                    val=e.cpu(e.info[elem])[i,0]
                                    if elem=='head':item.update({f'h{ii}':float(v) for ii,v in enumerate(val)})
                                    else:item[elem]=float(val)
                            rows.append(item)
    table('casebook/grid_summary.csv',rows)
    subprocess.run([sys.executable,'-B',str(Z/'casebook/grid_replay.py')],check=True)

def realviews():
    """Additional common-state orientation audit. The original integer matrix remains authoritative."""
    from .general import common_pair
    from .engine import Engine,torch,init,verify
    rows=[]
    with torch.inference_mode():
        assert init()['params']==read('checks/gpu.json')['params']
        orig=tab('tsplib46_local.parquet')
        for i,q in orig.groupby('i'):
            f=load(V6/f'run/real/input/{i}.npz');d=f['d']
            x=f['x'].astype('f')
            for (src,m),g in q.groupby(['src','m']):
                t=read(f'real/{i}_{src}.json')['t']
                rec=common_pair(x,np.array(t[:-m]),d,f'R{i}{src}{m}')
                assert rec
                for k in 'LP':
                    for view in range(8):
                        e=Engine(k,[rec],view=view,bs=2);e.audit()
                        for name,factor in [('original',0.),('gain',-.25),('swap',1.),('erase',.5)]:
                            y=e.edit(factor*e.dy(e.z))[0]
                            act=e.cpu(e.u[e.r,e.project(y).softmax(1).argmax(1)])[0]
                            score=e.cpu(e.gather(y))[0]
                            for h in (0,1):
                                v=rec['pair'][h]['role'];r=v['cost'][list(v['u']).index(act[h])]-v['V']
                                if view==0 and name in ['original','gain']:
                                    saved=g[(g.k==k)&(g.side==h)].iloc[0]
                                    assert act[h]==(saved.act if name=='original' else saved.new)
                                rows.append(dict(i=i,k=k,src=src,m=m,side=h,arm=name,view=view,action=act[h],r=r,M=score[h,0]-score[h,1]))
        verify()
    out=pd.DataFrame(rows)
    assert out.i.nunique()==46
    table('tsplib46_views.parquet',out)

def mask_diagnostic(tags):
    """Drop the winning distractor only at the current score calculation. Price every new action on the intact TSP."""
    from .engine import Engine,torch,groups,init,verify
    from .oracle import vp,length,init as cpu,clear
    from .exact import dist
    cpu();init()
    with torch.inference_mode():
        for tag in tags:
            dest=Z/'checks'/f'mask_{tag}.json.gz'
            if dest.is_file():continue
            root=R/tag;rec=[]
            b=tab(root/'behavior.parquet',filters=[('view','=','0'),('primary','=',True),('third','=',True),('tier','=','C1')])
            b=b[b.kind.isin(['E1','S1','M1'])]
            for k in 'PL':
                a=b[(b.k==k)&b.fail].set_index('pid')
                keys=set(a.index)
                for obs in groups(tag,lambda h:h['pid'] in keys):
                    e=Engine(k,obs);e.audit()
                    to_drop=e.base.softmax(1).argmax(1)
                    use=torch.ones_like(e.raw,dtype=torch.bool)
                    use[e.r,to_drop]=False
                    left=e.u[use].view(e.b,-1)
                    if k=='L':
                        keep=torch.ones_like(e.z0[:,:,0],dtype=torch.bool)
                        keep[e.r,to_drop+1]=False
                        z=e.z0[keep].view(e.b,e.m+1,-1)
                        for layer in e.dec.layers:z=layer(z)
                        raw=e.logitsL(z)
                    else:
                        mask=torch.zeros_like(e.h[:,:,0],dtype=torch.bool).scatter_(1,left,True)
                        alpha=e.logits.masked_fill(~mask[:,None],-torch.inf).softmax(-1)
                        raw=e.score(e.W((alpha[:,:,None,:]@e.v).flatten(1)))[use].view(e.b,-1)
                    orig=e.base[use].view(e.b,-1)
                    ranking=e.cpu(left[e.r,orig.softmax(1).argmax(1)])
                    edited=e.cpu(left[e.r,e.project(raw).softmax(1).argmax(1)])
                    dropped=e.cpu(e.u[e.r,to_drop])
                    for i,z in enumerate(obs):
                        h=a.loc[z['pid']];r=z['pair'][1]['role'];p=z['pair'][1]['p'];d=dist(z['x']);clear()
                        assert h.actionB==dropped[i,1] and h.actionB not in (z['n'],z['j'])
                        record=dict(phase=tag,k=k,pid=z['pid'],src=z['src'],i=z['i'],kind=z['kind'],cls=h.cls,original=h.actionB,r=h.rB,rpair=h.rpair,entered=h.new)
                        for name,value in [('ranking',ranking[i,1]),('masked',edited[i,1])]:
                            assert value in r['u'] and value!=h.actionB
                            w=vp(d,np.r_[p,value]);loss=length(d,w)-r['V']
                            assert loss>=0
                            record.update({name:value,name+'_r':100*loss/h.opt,name+'_w':w[len(p):]})
                        rec.append(record)
                assert sum(row['k']==k for row in rec)==len(keys)
            save(dest,rec)
    verify()
    r=pd.DataFrame([a for tag in tags for a in read(f'checks/mask_{tag}.json.gz')])
    r['shift']=r.ranking!=r.masked
    table('checks/mask.csv',r.groupby(['phase','k','src','kind','cls']).agg(n=('i','size'),original=('r','sum'),fixed_pair=('rpair','sum'),drop_rank=('ranking_r','sum'),drop_message=('masked_r','sum'),different=('shift','sum')).reset_index())
