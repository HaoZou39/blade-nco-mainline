"""Donors are frozen independently of the receiver panel. Only unsigned geometry and Oracle features are used."""
from .paired import *
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree
def target(z):
    return z['primary'] and z['kind'] in ('E1','S1','M1','M2','M3','M8') or (z['main'] and z['kind'] in ('M2','M3')) or z['kind'] in ('E1','S1') and z['donor']==1
def geom(z):
    q=summary(z);d=dist(z['x']);u=z['pair'][1]['role']['u'];c=q['c'];a=q['n'];j=q['j']
    k0=['m','a','dn','dnj','du','dv','uv','home','nhome','jhome','density','costdelta','prefix','TA','TB','advantageA','advantageB']
    vec=np.array([abs(q[h]) for h in k0],float)
    return np.r_[q['m']/4,np.log1p(vec[1:]/20000),q['side'],q['protect'],q['H']]
def strength(z):
    x=np.array(z['x']);l=np.array(z['l']);d=dist(x)/1.e6;ix=[0,z['c'],z['n'],z['j']]
    X=[]
    for side,p in enumerate(z['pair']):
        v=z['v' if side else 'u'];b=p['role'];u=b['u'];a=np.ix_(ix,u)
        simple=np.r_[d[np.ix_(ix,ix)][np.triu_indices(4,1)],d[ix,v],len(u)/100,np.sort(d[a])[:,:4].ravel()]
        strong=np.r_[simple,x[ix+[v]].ravel(),(x[ix]-x[z['c']]).ravel(),np.quantile(d[a],[.1,.25,.5,.75,.9],axis=1).ravel(),d[a].mean(1),d[a].std(1),x[u].mean(0),x[u].std(0),np.ptp(x[u],axis=0),
            np.quantile(d[np.ix_(u,u)],[.1,.25,.5,.75,.9]),np.min(d[z['n'],u]+d[0,u]),np.min(d[z['j'],u]+d[0,u])]
        aug=np.r_[strong,(l[ix+[v]]==l[z['n']]).astype(float),np.mean(l[u]==l[z['n']]),z['H']]
        X.append((simple,strong,aug))
    return [np.stack(v) for v in zip(*X)]
def select_probe(z):
    return z['src']=='C' or z['primary'] or z['main'] and z['kind'] in ('M2','M3')
def capture(tag,k):
    dest=R/tag/f'site_{k}.npz'
    if dest.exists():return
    sites=[];feat=defaultdict(list);ids=[];info=[];data=[];ms=[]
    for obs in groups(tag,target):
        e=Engine(k,obs);e.audit()
        sites.append(e.cpu(e.z));ids.extend(z['pid'] for z in obs)
        data.extend(geom(z) for z in obs);ms.append(e.cpu(e.gather(e.raw)))
        values={key:e.cpu(a) for key,a in e.info.items()}
        for j,z in enumerate(obs):
            info.append(dict(pid=z['pid'],**{key:v[j,0] for key,v in values.items()}))
    ms=np.concatenate(ms);z=np.concatenate(sites)
    assert len(set(ids))==len(ids)==len(z)
    table(R/tag/f'paths_{k}.parquet',info);npz(dest,pid=np.array(ids),z=z,g=np.stack(data),M=ms[:,:,0]-ms[:,:,1])
def normal(z):return np.linalg.norm(z.reshape(len(z),-1),axis=1)
def calibrate(k,base='dev',other='cal'):
    a=load(R/base/f'site_{k}.npz');b=load(R/other/f'site_{k}.npz')
    train=a['z'].reshape(len(a['z'])*2,-1);ref=b['z'].reshape(len(b['z'])*2,-1)
    mu=train.mean(0);sd=train.std(0).clip(1.e-7)
    v=(train-mu)/sd;w=(ref-mu)/sd
    from sklearn.decomposition import PCA
    model=PCA(n_components=min(12,v.shape[1],len(v)-1),random_state=232).fit(train)
    dists=cKDTree(v).query(w)[0]
    delta=(b['z'][:,0]-b['z'][:,1])/2
    ratio=normal(delta)/((normal(b['z'][:,0])+normal(b['z'][:,1]))*.5).clip(1e-7)
    def limits(x):return np.quantile(x,[.95,.99,.995])
    ids=tab(R/base/'pairs.parquet').set_index('pid').loc[a['pid']]
    use=ids.src.eq('C')&ids.kind.isin(['E1','M1','S1','M3'])
    z=a['z'].reshape(len(ids),2,-1)
    row=z[use & (ids.kind=='E1') & (ids.block%2==0)]
    axis=(row[:,0]-row[:,1]).mean(0)
    g=a['g'][:,:13]
    from sklearn.linear_model import Ridge
    scaleg=g.std(0).clip(.01)
    geom_model=Ridge(20).fit(g/scaleg,z.mean(1))
    return dict(sd=float(a['M'][use].std()),mu=mu,scale=sd,nearest=limits(dists),whiten=limits(normal(w)),peak=limits(np.abs(w).max(1)),cap=float(limits(ratio)[1]),doses=limits(ratio),pca=model.components_,axis=axis,gs=scaleg,coef=geom_model.coef_,bias=geom_model.intercept_)
def collect(tag,k,cfg):
    train='pilot' if tag=='pilot' else 'dev'
    dst=R/tag
    ref=load(R/train/f'site_{k}.npz');target=load(dst/f'site_{k}.npz')
    refdata=tab(R/train/'pairs.parquet').set_index('pid').loc[ref['pid']].reset_index()
    info=tab(dst/'pairs.parquet').set_index('pid').loc[target['pid']].reset_index()
    # Nonzero check excludes only a degenerate donor. No recipient response enters matching.
    dz=ref['z'][:,0]-ref['z'][:,1]
    valid=(normal(dz)>1.e-9)
    f=ref['g'];q=target['g'];s=f.std(0).clip(.25)
    pool={};chosen=[];uses=Counter()
    for typ in ['M1','M2','M3','E1','S1','M8']:
        for b in range(8):
            ix=np.where((refdata.kind==typ)&(refdata.stage==b)&(refdata.donor==0)&valid)[0]
            pool[typ,b]=ix
    priorities=(~(info.primary & info.kind.eq('E1') & info.src.isin(['L','P']))).astype(int)+(~(info.primary & info.kind.isin(['E1','M1']))).astype(int)
    for i in np.argsort(priorities.to_numpy(),kind='stable'):
        z=info.iloc[i]
        row=dict(pid=z.pid,donor='',same='',other='',wrong='',shuffle='',alternate='',support=False)
        def choose(typ,g=1,shuffle=False,limit=False,exclude=-1):
            ix=pool[typ,z.stage]
            if tag==train:ix=ix[(refdata.i.values[ix]!=z.i)]
            if not len(ix):return []
            diff=(f[ix]-q[i])/s
            ds=np.linalg.norm(diff,axis=1)+2*(refdata.m.values[ix]!=z.m)+.5*(refdata.src.values[ix]!=z.src)
            rank=rng(tag,z.pid,typ,'shuffle').permutation(len(ix)) if shuffle else np.argsort(ds,kind='stable')
            ans=[]
            for t in rank:
                a=ix[t];pid=ref['pid'][a];key=(z.src=='C',z.block,'C' if pid[0]=='C' else 'N',int(refdata.i.values[a]))
                if a==exclude or limit and uses[key]>=3:continue
                if limit:uses[key]+=1
                ans.append((a,float(ds[t])))
                if len(ans)==g:break
            return ans
        neutral=choose('M3',5)
        # Main natural E1, M1 recipients preserved before any auxiliary analysis.
        limited=z.primary and z.kind in ['E1','M1','S1']
        ordinary=choose('M1',1,limit=limited)
        row['neutral']=[ref['pid'][a] for a,d in neutral]
        if ordinary:
            a,dist0=ordinary[0];row.update(donor=ref['pid'][a],cost=dist0,support=True)
        for name,typ in [('same',z.kind if z.kind in ('E1','S1') else 'E1'),('wrong','M8'),('other','M2'),('shuffle','M1'),('alternate','M1')]:
            v=choose(typ,1,name=='shuffle',exclude=ordinary[0][0] if name in ('alternate','shuffle') and ordinary else -1)
            if v:row[name]=ref['pid'][v[0][0]]
        chosen.append(row)
    save(dst/f'matching_{k}.json.gz',chosen)
    print(tag,k,len(info),sum(q['support'] for q in chosen))
from collections import Counter
def configuration(tag,k):
    if (Z/'design_lock.json').exists():return read('design_lock.json')['site'][k]
    f=Z/f'checks/config_{tag}_{k}.json'
    if f.exists():return read(f)
    a=calibrate(k,'pilot' if tag=='pilot' else 'dev',tag)
    save(f,a);return a
@torch.inference_mode()
def main(tag):
    check(tag);init()
    for k in 'LP':
        capture(tag,k)
        if tag!='dev':collect(tag,k,configuration(tag,k))
    verify()
if __name__=='__main__':main(sys.argv[1])
