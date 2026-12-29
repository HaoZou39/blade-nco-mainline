# Adapted from read-only gpf6/base.py for the separate V8 workspace.
"""GP_FUNCTIONAL_V8: confined output, atomic artifacts, certificates and block-level tasks."""
import os,sys,json,hashlib,contextlib,datetime,time,traceback,multiprocessing as mp,gzip,fcntl,io,shutil,signal,subprocess
from pathlib import Path
import numpy as np,pandas as pd
SRC=Path(__file__).resolve().parent
HOME=SRC.parents[1]
Z=HOME/'analysis_outputs'/'gp_functional_v8'
R=Z/'run'
OLD={i:Z.with_name(f'gp_functional_v{i}') for i in range(1,6)}
V5=OLD[5]/'run'
V6=Z.with_name('gp_functional_v6')
V7=Z.with_name("gp_functional_v7")
START=1798537839
DEAD=START+72*3600
KEY='GPF8-role-to-cost-v1'
SEED=2026122908
CPU=int(os.environ.get('NCPU',56))
TAG=os.environ.get('TAG','pilot')
TASK=os.environ.get('TASK','adhoc')
VER='GPF8-v5distance-r1'
EPS=(0.,.001,.005,.01,.05,.10)
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
def sha(obj):return hashlib.sha256(obj).hexdigest()
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def hash_arr(a):return sha(np.ascontiguousarray(a).tobytes())
def seed(*a):return int(sha(('/'.join(map(str,(KEY,*a)))).encode())[:15],16)
def rng(*a):return np.random.default_rng(seed(*a))
def enc(o):
    if isinstance(o,(Path,)):return str(o)
    if isinstance(o,(set,frozenset)):return sorted(o)
    if isinstance(o,(np.generic,np.ndarray)):return o.tolist()
    raise TypeError(type(o))
def asjson(obj,pretty=False):
    return (json.dumps(obj,default=enc,allow_nan=False,ensure_ascii=False,indent=2 if pretty else None,separators=None if pretty else (',',':'))+'\n').encode()
def read(p):
    p=Z/p
    if p.name.endswith('.gz'):
        with gzip.open(p,'rb') as f:return json.load(f)
    return json.loads(p.read_bytes())
def temp(p):
    p=Z/p
    assert p.is_relative_to(Z) and '..' not in p.parts
    p.parent.mkdir(exist_ok=True,parents=True)
    return p.with_name('.'+str(os.getpid())+'.'+p.name)
def write(p,data,lock=False):
    p=Z/p;t=temp(p);t.write_bytes(data if isinstance(data,bytes) else data.encode())
    if lock:
        t.chmod(0o444)
        try:os.link(t,p)
        except FileExistsError:assert t.read_bytes()==p.read_bytes(),p
        finally:t.unlink()
    else:t.replace(p)
def save(p,obj,lock=False,pretty=False):
    raw=asjson(obj,lock or pretty)
    if str(p).endswith('.gz'):raw=gzip.compress(raw,compresslevel=2,mtime=0)
    write(p,raw,lock)
def freeze(p,obj):
    save(p,obj,True)
    f=Z/p
    write(f.with_suffix('.sha256'),digest(f)+'  '+f.name+'\n',True)
def npz(p,**a):
    f=Z/p;t=temp(f)
    with t.open('wb') as g:np.savez(g,**a)
    t.replace(f)
def load(p):
    with np.load(Z/p,allow_pickle=False) as f:return {k:f[k] for k in f.files}
def table(p,rows):
    p=Z/p;t=temp(p)
    f=pd.DataFrame(rows)
    if p.suffix=='.parquet':f.to_parquet(t,index=False,compression='zstd')
    elif p.suffix=='.tsv':f.to_csv(t,index=False,sep='\t')
    else:f.to_csv(t,index=False)
    t.replace(p)
def tab(p,**kw):
    p=Z/p
    if p.suffix=='.parquet':return pd.read_parquet(p,**kw)
    if p.suffix=='.tsv':kw['sep']='\t'
    return pd.read_csv(p,**kw)
def meta(tag=TAG):return tab(R/tag/'meta.parquet')
def inputs(tag=TAG):return load(R/tag/'inputs.npz')
def check(tag=TAG):
    if tag in ('novel','confirm','replica','ood','real','scale','formal','natural'):
        for q in ('design','confirm','replication'):
            p=Z/(q+'_lock.json')
            assert p.is_file() and digest(p)==p.with_suffix('.sha256').read_text().split()[0]
    assert time.time()<DEAD
