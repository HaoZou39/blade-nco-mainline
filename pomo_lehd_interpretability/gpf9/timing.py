"""Prospective deployment replay. No offline cost or route matrix is opened here."""
from .scoring import GRID, BATCHES, WARM, REPS, PRIMARY, choose, score_input
from .inference import init, Graph, torch, nw
from .panels import extract, panel
from .base import *
from collections import OrderedDict

METHODS=[*GRID,'GP_cached','GP_online']
MAX_LANES=800

def plan(s):
    g=np.random.default_rng(s)
    return g.permutation(8),g.permutation(100)

def locked_choice(x,cache,k,fit):
    # Cached case starts from the stored F85, both cases include the frozen GP calculation.
    f=cache if cache is not None else np.stack([extract(a,k) for a in x])
    model=fit['models']['GP']
    assert model['requested']==PRIMARY[k]
    z=np.column_stack([evaluate(name[3:],f) for name in model['features']])
    return np.where(choose(score_input(z,model),fit['global_fixed']),'A','B')

def frontier(points,budget):
    """Lower convex envelope over static methods. No extrapolation."""
    good=[m for m,(t,q) in points.items() if t<=budget]
    best=min(good,key=lambda m:points[m][1]) if good else None
    front=[]
    for key in sorted(points,key=lambda m:points[m]):
        t,c=points[key]
        if front and c>=points[front[-1]][1]:
            continue
        while len(front)>1:
            x,y=points[front[-2]]
            u,v=points[front[-1]]
            if (c-v)*(u-x)>(v-y)*(t-u):
                break
            front.pop()
        front.append(key)
    match=None
    for l,r in zip(front,front[1:]):
        a=points[l][0]
        b=points[r][0]
        if a<=budget<=b:
            match=dict(left=l,right=r,p_right=(budget-a)/(b-a))
            break
    return dict(budget=budget,best=best,front=front,match=match,points=points)

def allocation(phase,k,batch,n,rule):
    # Systematic randomized rounding at the request level. One method per request.
    u=rng(phase,k,'allocation',batch)
    total=n*REPS
    right=u.permutation((np.arange(total)+u.random())/total<rule['p_right'])
    return np.where(right,rule['right'],rule['left']).reshape(REPS,n)

class Runner:
    def __init__(self,k,fit):
        self.k=k
        self.fit=fit
        self.graphs={}
        self.private={}
        self.base=torch.cuda.memory_allocated()
        self.hits=0

    def prepare(self,nx,b):
        shape=(nx,b)
        if shape in self.graphs:
            return
        torch.cuda.synchronize()
        start=torch.cuda.memory_allocated()
        self.graphs[shape]=Graph(self.k,nx,b)
        torch.cuda.synchronize()
        self.private[shape]=int(torch.cuda.memory_allocated()-start)

    def solve(self,x,cache,plans,method):
        # Entry clock includes CPU feature extraction, readout, dispatch, H2D,
        # greedy rollouts, D2H, closed scoring, argmin and order restoration.
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base=torch.cuda.memory_allocated()
        tic=time.perf_counter_ns()
        if method.startswith('GP'):
            decisions=locked_choice(x,cache if method=='GP_cached' else None,self.k,self.fit)
        else:
            decisions=np.full(len(x),method)
        feature_ns=time.perf_counter_ns()-tic
        order=np.argsort(decisions,kind='stable')
        restore=np.argsort(order)
        views=[];starts=[];enc=[];ids=[]
        for j in order:
            nv,ns=GRID[decisions[j]]
            v,s=plans[j]
            views.append(np.repeat(v[:nv],ns))
            starts.append(np.tile(s[:ns],nv))
            ids.append(np.repeat(np.arange(len(enc),len(enc)+nv),ns))
            enc.extend(d4(x[j],int(vv)) for vv in v[:nv])
        v=np.stack(views)
        s=np.stack(starts)
        a=np.asarray(enc,dtype='f')
        ids=np.concatenate(ids)
        sub=[]
        shapes=set()
        for start in range(0,ids.size,MAX_LANES):
            local=ids[start:start+MAX_LANES]
            first=int(local[0])
            y=a[first:local[-1]+1]
            shape=(len(y),len(local))
            shapes.add(shape)
            # Graphed shapes are warmed on smoke before the clock starts.
            t,_=self.graphs[shape](y,s.ravel()[start:start+MAX_LANES],local-first)
            sub.append(t.clone())
        tt=torch.cat(sub).cpu().numpy().reshape(len(x),-1,100)
        pr=np.stack([distance(x[i])[t,np.roll(t,-1,axis=1)].sum(1) for i,t in zip(order,tt)])
        pick=pr.argmin(1)
        selected=tt[np.arange(len(x)),pick][restore]
        values=pr[np.arange(len(x)),pick][restore]
        torch.cuda.synchronize()
        elapsed=time.perf_counter_ns()-tic
        peak=torch.cuda.max_memory_allocated()
        # Below is audit and serialization only.
        tours=tt[restore]
        s=s[restore]
        v=v[restore]
        assert (tours[:,:,0]==s).all() and (np.sort(tours,axis=-1)==np.arange(100)).all()
        assert (selected==tours[np.arange(len(x)),pick[restore]]).all()
        info=dict(ms=elapsed/1e6,ms_graph=elapsed/1e6/len(x),cpu_choice_ms=feature_ns/1e6,
                  peak_bytes=peak,method_bytes=self.base+sum(self.private[z] for z in shapes)+max(0,peak-base))
        return info,dict(decision=decisions,tour=tours,s=s.astype('u1'),v=v.astype('u1'),cost=pr[restore],best=values)

    def warm(self,batch,sx,cache,plans):
        for m,(v,s) in GRID.items():
            count=min(batch,MAX_LANES//(v*s))
            self.prepare(v*count,v*s*count)
        for i in range(batch+1):
            self.prepare(batch+7*i,8*batch)
        for r in range(WARM):
            for m in METHODS[r:]+METHODS[:r]:
                self.solve(sx[:batch],cache[:batch],plans[:batch],m)
        print(now(),'warm',self.k,batch,len(self.graphs),'graphs',torch.cuda.memory_allocated(),flush=True)

def folder(phase,k,batch):
    return Path('timing')/phase/k/f'b{batch}'

def batch_record(phase,k,batch,r,method):
    return folder(phase,k,batch)/f'{r:02d}_{method}'

def bench(runner,phase,batch,roots,x,f,plans,rule):
    k=runner.k
    sample=roots[(roots.phase==phase)&(roots.j==0)].idx.to_numpy()
    ids=sample.reshape(-1,batch)
    n=len(ids)
    todo=METHODS.copy()
    mixed=None
    if rule is not None:
        mixed=allocation(phase,k,batch,n,rule)
        todo.append('matched')
    for r in range(REPS):
        for meth in todo[r:]+todo[:r]:
            p=batch_record(phase,k,batch,r,meth)
            stamp=p.with_suffix('.json')
            if (OUT/stamp).exists() and (OUT/p.with_suffix('.npz')).exists():
                info=read(stamp)
                if info['sha256']==digest(OUT/p.with_suffix('.npz')) and info['timing_code']==digest(__file__):
                    continue
            rows=[];pieces=[]
            for j,ix in enumerate(ids):
                chosen=mixed[r,j] if meth=='matched' else meth
                detail,executed=runner.solve(x[ix],f[ix] if chosen=='GP_cached' else None,
                                             [plans[i] for i in ix],chosen)
                rows.append(dict(phase=phase,k=k,batch=batch,round=r,method=meth,executed=str(chosen),
                                request=j,first_idx=int(ix[0]),**detail))
                pieces.append(executed)
            if meth=='matched':
                pack={str(j)+'_'+m:y for j,part in enumerate(pieces) for m,y in part.items()}
            else:
                pack={m:np.concatenate([p0[m] for p0 in pieces]) for m in pieces[0]}
            npz(p.with_suffix('.npz'),idx=sample,**pack)
            save(stamp,dict(rows=rows,sha256=digest(OUT/p.with_suffix('.npz')),time=now(),
                 protocol=PROTOCOL,fit=digest(OUT/'fit_lock.json'),timing_code=digest(__file__),
                 model=read('environment.json')['params'][k]))
            print(now(),phase,k,batch,r,meth,round(np.mean([z['ms_graph'] for z in rows]),4),flush=True)
    return read_bench(phase,k,batch)

def read_bench(phase,k,batch):
    return pd.DataFrame([r for p in sorted((OUT/folder(phase,k,batch)).glob('*.json')) for r in read(p)['rows']])

def load_online():
    # No access to outcomes on either holdout, S or any offline solution.
    roots,x=panel()
    f=load('panels/full.npz')['f'][-len(roots):]
    plans=[plan(i) for i in roots.timing_seed]
    fit=read('fit_lock.json')['fit']
    return roots,x,f,plans,fit

@torch.inference_mode()
def run_timing():
    import gc
    init()
    roots,x,f,plans,fit=load_online()
    for phase in ['dev9',*TEST]:
        rules={}
        for k in 'PL':
            runner=Runner(k,fit[k])
            rules[k]={}
            for batch in BATCHES:
                rule=read('time_lock.json')['rules'][k][str(batch)]['match'] if phase in TEST else None
                count=len(METHODS)+(rule is not None)
                if len(list((OUT/folder(phase,k,batch)).glob('*.json')))<REPS*count:
                    runner.warm(batch,x,f,plans)
                rows=bench(runner,phase,batch,roots,x,f,plans,rule)
                avg=rows.groupby('method').ms_graph.mean()
                if phase=='dev9':
                    pt={m:(float(avg[m]),fit[k]['quality'][m]) for m in GRID}
                    rules[k][str(batch)]=frontier(pt,float(avg['GP_online']))
            del runner
            gc.collect()
            torch.cuda.empty_cache()
        if phase=='dev9':
            lock('time_lock.json',dict(protocol=PROTOCOL,rules=rules,phase=phase,fit=digest(OUT/'fit_lock.json'),
                 scheduler=digest(__file__),allocations={p:{k:{str(b):seed(p,k,'allocation',b) for b in BATCHES}
                                                          for k in 'PL'} for p in TEST}))
    for a in nw.adapters.values():
        a.verify_unchanged()
if __name__=='__main__':
    run_timing()
