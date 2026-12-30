from . import SRC, ROOT, OUT
import json, hashlib, io, gzip, os, subprocess, time
from pathlib import Path
from datetime import datetime, timezone
from math import comb
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, cdist
from scipy.stats import rankdata

KEY = 'GPF9-start-view-v1'
PHASES = dict(smoke=1,dev9=12,confirm9=16,replica9=16)
TEST = ('confirm9','replica9')
FAMILIES = ('uniform','clustered','anisotropic','mixture')
REV = 'cd0d22aeb99aab282b23b425ac3ca904f574446e'
PROTOCOL = '6bebfbfc5fcca0509eceb6b0f224863a5c2ec17d2d1b89477f0eb2751a9e91ed'
V7 = OUT.with_name('gp_functional_v7')
V6 = OUT.with_name('gp_functional_v6')
GPFILE = V7/'checks/gp.json'
GP_HASH = '1ff324514cdac1294c22ed4abc8c7e280b4ee7e8c0205e92ab9ab0965f254265'
GPS = dict(P=[11,23,36,37,39],P100=[23,37,38,50],L=[53,55,77],L100=[])
ACTIVE = {k:sorted(set(GPS[k]+GPS[k+'100'])) for k in 'PL'}
LABELS = {'P':'POMO','L':'LEHD'}
ENVFILE = V6/'locks/environment.json'

def now():
    return datetime.now(timezone.utc).isoformat()
def sha(x):
    return hashlib.sha256(x).hexdigest()
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''):
            h.update(b)
    return h.hexdigest()
def arrhash(a):
    return sha(np.ascontiguousarray(a).tobytes())
def seed(*a):
    return int(sha('/'.join(map(str,(KEY,*a))).encode())[:15],16)
def rng(*a):
    return np.random.default_rng(seed(*a))
def git(p):
    return subprocess.check_output(['git','show',REV+':'+str(p)],cwd=ROOT)
def read(p):
    return json.loads((OUT/p).read_bytes())
def enc(o):
    if isinstance(o,(np.generic,np.ndarray)):
        return o.tolist()
    if isinstance(o,Path):
        return str(o)
    raise TypeError(type(o))
def dump(obj):
    return (json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False,default=enc,sort_keys=True)+'\n').encode()
def write(p,b,freeze=False):
    f=(OUT/p).resolve()
    assert f.is_relative_to(OUT)
    f.parent.mkdir(exist_ok=True,parents=True)
    t=f.with_name('.'+str(os.getpid())+'.'+f.name)
    t.write_bytes(b if isinstance(b,bytes) else b.encode())
    if freeze:
        t.chmod(0o444)
        try:
            os.link(t,f)
        except FileExistsError:
            assert t.read_bytes()==f.read_bytes(),f
        finally:
            t.unlink()
    else:
        t.replace(f)
def save(p,v):
    write(p,dump(v))
def lock(p,v):
    b=dump(v)
    write(p,b,True)
    write(str(p)+'.sha256',sha(b)+'  '+Path(p).name+'\n',True)
def csv(p,rows):
    b=pd.DataFrame(rows).to_csv(index=False).encode()
    write(p,gzip.compress(b,compresslevel=4,mtime=0) if str(p).endswith('.gz') else b)
def tab(p,**kw):
    return pd.read_csv(OUT/p,float_precision='round_trip',**kw)
def npz(p,**a):
    f=io.BytesIO()
    np.savez(f,**a)
    write(p,f.getvalue())
def load(p):
    with np.load(OUT/p,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}
def codes():
    return {str(p.relative_to(SRC)):digest(p) for p in sorted(SRC.rglob('*.py'))}
def canonical(x):
    d=np.sort(pdist(x))
    return arrhash(np.rint(d/d[-1]*1e5).astype('i4'))
def d4(x,v):
    y=x.astype(np.float64)
    if v&4:
        y=y[...,::-1].copy()
    for j in (0,1):
        if v&(1<<j):
            y[...,j]=1-y[...,j]
    return y
def distance(x):
    return np.rint(1e6*cdist(x,x)).astype('i8')
def prices(x,t,starts):
    n=len(x)
    assert t.shape==(*starts.shape,n) and t.dtype.kind in 'iu'
    assert (t[...,0]==starts).all() and (np.sort(t,axis=-1)==np.arange(n)).all()
    return distance(x)[t,np.roll(t,-1,axis=-1)].sum(-1,dtype=np.int64)
@lru_cache(None)
def weights(n,t):
    w=np.array([comb(n-j,t-1)/comb(n,t) for j in range(1,n+1)])
    assert abs(w.sum()-1)<1e-14
    return w
def fixed0(c,t=8):
    s=np.sort(c[...,1:],axis=-1)
    return np.minimum(c[...,:1],s)@weights(s.shape[-1],t-1)
def contrast(a,b):
    return 200*(b-a)/(a+b)
def rho(x,y):
    if len(x)<2 or np.ptp(x)==0 or np.ptp(y)==0:
        return np.nan
    return np.corrcoef(rankdata(x),rankdata(y))[0,1]
def win(d,t=.05):
    p=np.maximum(d,0).mean()
    n=np.maximum(-d,0).mean()
    return dict(D_mean=d.mean(),A_win=(d>t).mean(),B_win=(d< -t).mean(),tie=(abs(d)<=t).mean(),
                P=p,N=n,W=min(p,n))

@lru_cache(None)
def gpdoc():
    assert digest(GPFILE)==GP_HASH
    doc=read(GPFILE)
    assert len(doc['names'])==85
    for k,ix in GPS.items():
        assert ix==doc['asts'][k]['active']
    return doc
def evaluate(k,f):
    """Use the original AST, including nested signed protected divisions."""
    a=gpdoc()['asts'][k]
    z=(np.asarray(f)-a['mu'])/a['sd']
    def ev(node):
        op=node['op']
        if op=='feature':
            return z[...,int(node['value'])]
        if op=='const':
            return np.float64(node['value'])
        return ops[op](*(ev(c) for c in node['args']))
    ops={'tanh':np.tanh,'square':np.square,'abs':np.abs,'log1p_abs':lambda x:np.log1p(np.abs(x)),
         'add':np.add,'subtract':np.subtract,'multiply':np.multiply,'min':np.minimum,'max':np.maximum,
         'protected_divide':lambda x,y:x/np.where(np.abs(y)<1e-6,np.where(y>=0,1e-6,-1e-6),y)}
    q=ev(a['tree'])
    v=np.where(np.abs(q)<=1e8,a['center']+a['scale']*np.clip(q,-10,10),np.nan)
    return np.broadcast_to(v,z.shape[:-1])
def forecasts(f):
    res={'GP_'+k:evaluate(k,f) for k in GPS}
    a=gpdoc()['asts']['L']
    z=(f-a['mu'])/a['sd']
    res['h']=np.maximum(0,np.minimum(z[:,53],-z[:,55]))
    res['H']=(res['h']>0).astype(float)
    return res
