from .shared import *
from . import net
from .panels import points,families,split
from .jobs import batch
def scaleopt(i):
    d=dist(SCALE[i]);w=vp(d,[0])
    return dict(w=w,v=length(d,w),hash=hash_arr(d))
def scale(tag):
    global SCALE
    if tag not in ('pilot','confirm','replica','ood'):return
    p=R/tag/'scale.npz'
    if not p.exists():
        initcpu();SCALE=[];meta=[]
        for n in (50,150,200):
            for b in range(4 if tag=='pilot' else 12):
                xy,f=points(KEY+'/scale/'+tag+f'/{n}/{b}',0,4 if tag=='pilot' else 16,n)
                ix=f.index[f.family==families[b%4]]
                for i in ix:
                    meta.append(dict(i=len(SCALE),family=f.family[i],block=b,n=n))
                    SCALE.append(xy[i])
        batch(tag,'scaleopt',scaleopt,range(len(SCALE)))
        npz(p,**{str(i):x for i,x in enumerate(SCALE)})
        table(R/tag/'scale.csv',meta)
    net.init();data=load(p);rows=[]
    for n,group in tab(R/tag/'scale.csv').groupby('n'):
        xs=np.stack([data[str(i)] for i in group.i])
        for k in 'PL':
            ts=roll(xs,k)
            for i,y,x in zip(group.i,ts,xs):
                opt=read(output(tag,'scaleopt',i))['v'];cost0=length(dist(x),y)
                assert cost0>=opt
                rows.append(dict(i=i,k=k,n=n,cost=cost0,opt=opt,gap=100*(cost0/opt-1),t=y.tolist()))
    table(R/tag/'scale.parquet',rows)
def multistart(tag):
    x=inputs(tag)['x'];df=meta(tag)
    ix=df.index[df.rank_draw<(2 if tag=='pilot' else 6)].to_numpy()
    opt=np.array([read(output(tag,'lines',i))['opt'] for i in ix])
    out=[]
    for k in 'PL':
        result={}
        for j in range(0,len(ix),32):
            sample=ix[j:j+32];xx=x[sample]
            starts=np.array([np.r_[0,rng('start',tag,i).permutation(np.arange(1,100))] for i in sample])
            t=roll(np.repeat(xx,100,axis=0),k,starts.reshape(-1,1)).reshape(-1,100,100)
            y=np.stack([roll(d4(xx.astype('d'),w).astype('f'),k) for w in range(8)],axis=1)
            for i,root in enumerate(sample):
                d=dist(xx[i]);v=np.array([length(d,q) for q in t[i]])
                vals=[]
                for w,q in enumerate(y[i]):
                    assert np.array_equal(d,dist(d4(xx[i].astype('d'),w)))
                    vals.append(length(d,q))
                result[str(root)]=np.vstack([t[i],y[i]])
                u=opt[j+i];assert min(v)>=u and min(vals)>=u and v[0]==vals[0]
                out.append(dict(i=root,k=k,opt=u,one=v[0],best8=v[:8].min(),best25=v[:25].min(),best100=v.min(),
                                mean100=v.mean(),meanD=np.mean(vals),bestD=min(vals),worstD=max(vals),diff=sum(q!=vals[0] for q in vals)))
        npz(R/tag/f'multi_{k}.npz',**result)
    table(R/tag/'multi.csv',out)
def tsplib():
    df=tab(V6/'run/real/data.parquet')
    assert len(df)==46
    out=[]
    for a in df.itertuples():
        q=load(V6/f'run/real/input/{a.i}.npz')
        d=np.floor(cdist(q['raw'],q['raw'])+.5).astype('i8')
        assert np.array_equal(d,q['d']) and hash_arr(q['x'])==a.coord
        for k in 'PL':
            prior=length(d,q[k]);y=q[k]
            # Whitelist-only historical tours for the largest real instances.
            rerun=len(y)<=250
            if rerun:y=roll(q['x'][None].astype('f'),k,bs=1)[0]
            c=length(d,y);assert c>=a.opt
            out.append(dict(name=a.id,n=a.n,k=k,cost=c,historical=prior,opt=a.opt,rerun=rerun,gap=100*(c/a.opt-1),t=y.tolist()))
    table('tsplib46.parquet',out)
def run(tag):
    check(tag);scale(tag);net.init();multistart(tag)
    if tag=='confirm':tsplib()
if __name__=='__main__':run(sys.argv[1])
