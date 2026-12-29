# Adapted from read-only gpf6/oracle.py for the separate V8 workspace.
"""Integer certificates shared across physical query types. Matrix memoization is below the query ledger."""
from .base import *
from src.oracle import concorde
from ..gpf3 import exact as ex,early
from ..gpf4 import expanded,roleproof as ur,tied_incidence as ties,keep
from ..gpf4.four import solve as four,cells,INF
from ..gpf5.coord import hk
from ..gpf5.horizon import exactopt
from ..gpf5.roles import roles
from ..gpf5.degreecheck import feasible
from numba import njit
from tempfile import TemporaryDirectory
from functools import lru_cache
import sqlite3,warnings,re
warnings.filterwarnings('ignore',message='Unrecognized options')
BACK=concorde.resolve_backend()
VERSION=(VER+'-'+BACK['binary_hash']+'-dp14-gpf5-hk').encode()
distance=concorde.integer_distance_matrix
length=ex.length
edges=ex.edges
def orient(t,p):
    t=np.asarray(t,dtype='i8')
    p=np.asarray(p,dtype='i8')
    u=np.roll(t,-int(np.argmax(t==p[0])))
    if len(p)==1:
        if u[1]>u[-1]:u=np.r_[u[0],u[:0:-1]]
    elif u[1]!=p[1]:u=np.r_[u[0],u[:0:-1]]
    assert np.array_equal(u[:len(p)],p)
    return u
def orientable(t,p):
    if len(p)==1:return True
    a=np.roll(t,-int(np.argmax(t==p[0])))
    return np.array_equal(a[:len(p)],p) or np.array_equal(a[np.arange(0,-len(p),-1)],p)
def legald(n,y,p=()):
    assert len(y)==n and np.array_equal(np.sort(y),np.arange(n)) and np.array_equal(y[:len(p)],p)
def degree(l,t):
    e=l[t]!=l[np.roll(t,1)]
    return (e.astype(np.int8)+np.roll(e,-1))[np.argsort(t)]
def spent(d,p):return int(d[p[1:],p[:-1]].sum()) if len(p)>1 else 0
def qkey(x,p,lab,query,model='shared',cost='v5_rint1e6'):
    return sha(VERSION+asjson([x,tuple(p),lab,query,cost,model,'f32g128.v1']))
def bounds(a):
    near=np.where(np.eye(len(a),dtype=bool),np.iinfo('int64').max,a)
    lo=(int(np.partition(near,1,axis=1)[:,:2].sum())+1)//2
    return lo,length(a,np.arange(len(a)))
# Lower cache of certified pure matrix minima. It knows no model outputs. Upper keys retain all physical identities.
DB={};LOG=[];CALLS={}
def clear():
    LOG.clear();CALLS.clear()
def trace():return dict(calls=CALLS.copy(),receipts=LOG[:])
def db(key):
    part=key[0]%64
    if part not in DB:
        f=Z/'cache'/f'v_{part:02}.db'
        c=sqlite3.connect(f,timeout=45,isolation_level=None)
        c.execute('pragma busy_timeout=45000')
        for _ in range(30):
            try:c.execute('pragma journal_mode=WAL');break
            except sqlite3.OperationalError as error:
                if 'locked' not in str(error):raise
                time.sleep(.05)
        else:raise TimeoutError('WAL initialization')
        c.execute('pragma synchronous=NORMAL')
        c.execute('pragma cache_size=-320')
        c.execute('create table if not exists exact(k BLOB primary key,value INTEGER,tour BLOB,proof BLOB,seconds REAL) WITHOUT ROWID')
        DB[part]=c
    return DB[part]
def reset():
    for c in DB.values():c.close()
    DB.clear();clear()
os.register_at_fork(after_in_child=reset)
def write_matrix(path,a):
    n=len(a)
    with open(path,'w') as f:
        f.write(f'NAME: i\nTYPE: TSP\nDIMENSION: {n}\nEDGE_WEIGHT_TYPE: EXPLICIT\nEDGE_WEIGHT_FORMAT: FULL_MATRIX\nEDGE_WEIGHT_SECTION\n')
        f.write('\n'.join(' '.join(map(str,row)) for row in a.tolist())+'\nEOF\n')
def runcli(a,seconds,order):
    loc='/dev/shm' if os.access('/dev/shm',os.W_OK) else None
    with TemporaryDirectory(prefix='v8_',dir=loc) as td:
        wd=Path(td);b=a[np.ix_(order,order)]
        write_matrix(wd/'i.tsp',b)
        q=subprocess.run([BACK['binary'],'-s','175','-x','-o','i.sol','i.tsp'],cwd=wd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=seconds,text=True,errors='replace')
        if q.returncode not in (0,255) or 'Optimal Solution:' not in q.stdout or not (wd/'i.sol').is_file():
            raise RuntimeError('No optimal solution: '+q.stdout[-450:])
        w=order[concorde._parse_tour(wd/'i.sol',len(a))]
        v=concorde._reported(q.stdout)
        assert v==concorde.tour_cost_int(a,w)
        sig=hashlib.sha256(q.stdout.encode()).digest()
        return v,w,sig
def tsp(a):
    a=np.ascontiguousarray(a,dtype=np.int64)
    if a.diagonal().any():a=a.copy();np.fill_diagonal(a,0)
    n=len(a);assert a.min()>=0 and np.array_equal(a,a.T) and n>=1
    key=hashlib.sha256(VERSION+n.to_bytes(2,'little')+a.tobytes()).digest()
    small=n<=14
    proof=b'HK14';mode='HK' if small else 'CC'
    if small:
        v,w=hk(a);v=int(v);cached=False
    else:
        assert a.max()*n<2**31,(a.max(),n)
        c=db(key);record=c.execute('select value,tour,proof from exact where k=?',(key,)).fetchone()
        cached=record is not None
        if record is not None:v,blob,proof=record;w=np.frombuffer(blob,dtype='<u2').astype('i8')
        else:
            tic=time.monotonic()
            for retry,sec in enumerate((12,24,60)):
                order=np.arange(n) if not retry else np.random.default_rng([int.from_bytes(key[:4],'little'),retry]).permutation(n)
                try:
                    v,w,proof=runcli(a,sec,order)
                    legald(n,w)
                    assert length(a,w)==v and v==sum(int(a[int(w[j-1]),int(w[j])]) for j in range(n))
                    break
                except (RuntimeError,subprocess.TimeoutExpired,AssertionError):
                    lo,hi=bounds(a);dest=Z/'logs/timeout'/f'{key.hex()}_{time.time_ns()}'
                    npz(dest.with_suffix('.npz'),a=a,order=order)
                    save(dest.with_suffix('.json'),dict(mat=key.hex(),task=TASK,lower=lo,upper=hi,status='unclosed matrix',attempt=retry,seconds=sec,err=traceback.format_exc()[-1000:]))
            else:raise TimeoutError(key.hex())
            c.execute('insert or ignore into exact values(?,?,?,?,?)',(key,v,w.astype('<u2').tobytes(),proof,time.monotonic()-tic))
    legald(n,w)
    assert length(a,w)==int(v)==concorde.tour_cost_int(a,w)
    label='reuse' if cached else mode
    CALLS[label]=CALLS.get(label,0)+1
    LOG.append([mode,key.hex(),v,proof.hex()[:24]])
    return v,w
def init():
    expanded.enable()
    early.tsp=tsp
    for mod in (ex,ur,ties,keep,expanded):mod.tsp=tsp
    # Prime numba outside worker pool. All V6 cache paths are separate.
    hk(np.zeros((3,3),dtype=np.int64))
@njit(cache=True)
def tail(d,c,s):
    m=len(c)
    f=np.full((1<<m,m),1<<55,np.int64)
    for i in range(m):f[0,i]=s[i]
    for mask in range(1,1<<m):
        for j in range(m):
            if mask&(1<<j):continue
            for k in range(m):
                if mask&(1<<k):
                    val=d[j,k]+f[mask^(1<<k),k]
                    if val<f[mask,j]:f[mask,j]=val
    vals=np.empty(m,dtype=np.int64)
    for j in range(m):vals[j]=c[j]+f[(1<<m)-1-(1<<j),j]
    return f,vals
def tailinfo(d,p):
    p=np.asarray(p,dtype=int)
    u=np.setdiff1d(np.arange(len(d)),p)
    f,v=tail(d[np.ix_(u,u)],d[p[-1],u],d[p[0],u])
    return u,f,v+spent(d,p)
def trace_tail(d,p,u,f,choices,allties=False,limit=20000):
    paths=[]
    def dfs(z,i,mask):
        if len(paths)>limit:raise OverflowError('optimal-set multiplicity')
        if not mask:paths.append(np.r_[p,u[z]]);return
        for j in range(len(u)):
            if mask&(1<<j) and d[u[i],u[j]]+f[mask^(1<<j),j]==f[mask,i]:
                dfs(z+[j],j,mask^(1<<j))
                if not allties:break
    for i in choices:
        i=int(i);dfs([i],i,(1<<len(u))-1-(1<<i))
    return paths
def vp(d,p):
    p=np.asarray(p,dtype='i8')
    m=len(d)-len(p)
    if m<=1:return np.r_[p,np.setdiff1d(np.arange(len(d)),p)]
    if m<=12:
        u,f,v=tailinfo(d,p)
        w=trace_tail(d,p,u,f,[np.argmin(v)])[0];assert length(d,w)==v.min()
    elif len(p)==1:w=orient(tsp(d)[1],p)
    else:w=ex.va(d,p)
    legald(len(d),w,p)
    return w
def allopt(d,p,w):
    p=np.asarray(p,int);n=len(d);m=n-len(p);value=length(d,w)
    if m==0:return [w],dict(mode='terminal')
    if m<=12:
        u,f,v=tailinfo(d,p);assert value==v.min()
        paths=trace_tail(d,p,u,f,np.flatnonzero(v==value),True)
        cert=dict(mode='tail',action_costs=v,legal=u)
    else:paths,cert=exactopt(d,p,w)
    for q in paths:legald(n,q,p);assert length(d,q)==value
    assert len(paths)>0
    return paths,cert
def actions(d,p,w):
    # Duplicate a singleton start into current/home ports so banning one first action cannot ban the return edge.
    n=len(d);p=np.asarray(p,int);m=n-len(p);base=length(d,w);j=len(p)
    if m<=12:
        if m==0:return {},dict(mode='terminal')
        u,f,v=tailinfo(d,p);idx=np.flatnonzero(v==base)
        assert len(idx) and v.min()==base
        return dict(zip(map(int,u[idx]),trace_tail(d,p,u,f,idx))),dict(mode='tail',candidate=u,v=v)
    ix=np.r_[p[0],w[j-1:]]
    a=d[np.ix_(ix,ix)].copy();idx=1
    if idx:a[0,1]=a[1,0]=0
    block=np.zeros_like(a,bool);req={(0,1)} if idx else set()
    result={};proof=[]
    def add(y):
        legald(n,y,p)
        assert length(d,y)==base
        node=int(y[j]);assert node not in result
        result[node]=y
        h=np.flatnonzero(ix==node)[0]
        block[idx,h]=block[h,idx]=True
    add(w)
    while True:
        if m==len(result):break
        # A suffix with no additional first action is certified by a relaxation lower bound.
        penalty=int(d.max())+1
        b=a+penalty*block
        if idx:
            b[0,2:]+=penalty;b[2:,0]+=penalty
        val,sol=tsp(b)
        bound=val+spent(d,p)-idx*penalty
        proof.append(dict(minimum=bound,w=ix[sol]))
        assert bound>=base
        if bound>base:break
        assert not block[sol,np.roll(sol,-1)].any()
        z=orient(sol,[0,1] if idx else [0])
        y=np.r_[p,ix[z[idx+1:]]]
        add(y)
    return result,dict(mode='exclusion',steps=proof)
def certificate_val(d,p,w):
    legald(len(d),w,p)
    lo=length(d,w)
    assert lo==concorde.tour_cost_int(d,w)
    return lo
def step_trace(d,t,w,offset=0,full=False):
    """Reuse a witness up to first divergence only. Optionally certify all optimal completions on plateaus."""
    n=len(d);legald(n,t);p=t[:offset+1];w=orient(w,p);cur=length(d,w)
    prices=[cur];proof={offset:w};sets={};alive=None
    for j in range(offset,n):
        if j>offset and w[j]!=t[j]:
            w=vp(d,t[:j+1]);val=certificate_val(d,t[:j+1],w)
            assert val>=cur
            if val>cur:alive=None
            cur=val;proof[j]=w
        if j>offset:prices.append(cur)
        if full and j<n-1:
            if alive is None:
                alive,cert=allopt(d,t[:j+1],w)
                sets[j]=dict(tours=alive,proof=cert)
            else:
                alive=[r for r in alive if r[j]==t[j]]
                assert alive
            w=alive[0]
    assert prices[-1]==length(d,t)
    return dict(V=prices,w=proof,sets=sets)
def at(rec,j,key='w'):
    table=rec[key]
    return np.array(table[max(table,key=lambda k:int(k) if int(k)<=j else -1)],dtype='i8')
def witness(rec,t,j):
    y=rec['w']
    for k in sorted(y,key=int,reverse=True):
        if int(k)<=j and np.array_equal(y[k][:j+1],t[:j+1]):return np.array(y[k],int)
    # If all-opt path rotated inside an equal plateau, an alternative path must be recorded.
    z=rec['sets'];k=max([a for a in z if int(a)<=j],key=int)
    return next(np.array(a,int) for a in z[k]['tours'] if np.array_equal(a[:j+1],t[:j+1]))
def astar_path(d,t,j,rec):
    p=t[:j+1];w=witness(rec,t,j);a,b=actions(d,p,w)
    return a,b
