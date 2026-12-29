"""Supplement to 07.02 and 08.04. No new roots. The H6 test and all locks stay unchanged."""
from .base import *
from .challenge import DESIGNS,setup,dist,split,gp3,sgn,geomok,details,four,spent,length,vp
from .jobs import batch,output
from .certify import conditioned,BIG
from .panels import features,forecasts
from .statistics import Boot
from collections import defaultdict,Counter
from scipy.spatial.distance import cdist

REGISTER=dict(category='Post-lock descriptive audit, kept separate from all confirmatory decisions',
    scope='All C1 E1 and S1 roots already selected in confirm, replica, ood. No opportunity to choose on neural scores. Never augment the formal sample.',
    geometry='In each original treatment, also displace the two exchange cities by one quarter of their nearest moved neighbour displacement, capped at 0.05. Single proposal, both physical prefixes retained. Protect local kNN in full and legal sets and retain strict role reversal. No matching on price, waiting, margin or related quantities. Estimate high minus low response for threshold crossings and separately positive dose pairs.',
    C2='Replace one further common remote node on B; exactly two differences from A.',
    C3='Replace two further common remote nodes on B; exactly three differences from A.',
    C4='Change only return city by swapping the start of A with a remote visited city in the prefix. Fixed legal set and c.',
    rule='Up to 6 attempts per auxiliary type. Take first strict E1 or S1 of original type. Preserve physical alternative j, n, c, and original kNN protection. No model scores. Recompute all legal costs, role prices, waiting, both frozen models, full suffixes. Do not pool types or treat repeated variants as roots.',
    stats='10,000 whole block draws. Equal models and model specific. Descriptive intervals only. Report attempts, rejections, numerators and denominator support.')
def selected(t):
    z=tab(R/t/'selection.csv')
    return z[(z.tier=='C1')&z.kind.isin(['E1','S1'])]
def reg():
    paths=['run/'+t+'/'+s for t in ('confirm','replica','ood') for s in ['primary.csv','selection.csv','geometry.csv']]
    paths+=['design_lock.json','confirm_lock.json','replication_lock.json']
    path=Z/'supplement_scope.json'
    h={p:digest(Z/p) for p in paths}
    if not path.exists():freeze(path,dict(when=now(),inputs=h,plan=REGISTER,code=digest(__file__)))
    assert read(path)['inputs']==h and read(path)['plan']==REGISTER
    assert digest(path)==path.with_suffix('.sha256').read_text().split()[0]
def protect(d,ids,keys,m):
    return [tuple(sorted((v for v in ids if v!=a),key=lambda v:(d[a,v],v))[:m]) for a in keys]
def assess(d,l,g,p,side,fail):
    c,n,j=[g[k] for k in 'cnj'];m=g['m'];e=g['e']
    U=np.setdiff1d(np.arange(len(d)),p)
    assert len(set(p))==len(p)==100-m and p[-1]==c and {j,n}.issubset(U)
    if n!=U[np.argmin(d[c,U])] or np.sum(d[c,U]==d[c,n])!=1:
        fail['nearest']+=1;return
    if j not in U[np.argsort(d[c,U],kind='stable')[:5]] or not l[n]==l[c]==l[j]:
        fail['identity']+=1;return
    if e:
        a,b=e;rows=np.argsort(d,axis=1,kind='stable')
        if not ({a,b}.issubset(U) and l[a]==l[b] and (b in rows[a,1:11] or a in rows[b,1:11])):
            fail['edge']+=1;return
    tr=details(d,l,p,U,n,j);fail['dp']+=1
    if tr['best']!=[[n],[j]][side]:fail['action']+=1;return
    target=tr
    if e:
        target=details(d,l,p,U,n,j,e);fail['dp']+=1
        if sgn(tr['price'])!=sgn(g['pair'][0]['role']['price']):fail['other_role']+=1;return
    if sgn(target['price'])!=2*side-1:fail['price_sign']+=1;return
    if side and not (target['finite'] and target['restore']):fail['restoration']+=1;return
    if not e and (tr['T0'] is None or tr['T0']>=0):fail['T0']+=1;return
    assert tr['V']==target['V'] and np.array_equal(tr['cost'],target['cost'])
    for role,a in [(None,tr)]+([(e,target)] if e else []):
        w=np.zeros_like(d)
        if role:w[e[0],e[1]]=w[e[1],e[0]]=1
        else:w[n,:]=w[:,n]=l!=l[n]
        q=conditioned(d,p,U,w)
        assert np.array_equal(q.min(1),a['cost'])
        z=q[U==n][0];v=q[U!=n].min(0)
        assert [int(b) if b<BIG else None for b in (z[1],z[0],v[1],v[0])]==[a[k] for k in ('NE','N0','DE','D0')]
        fail['independent']+=1
    _,pos=four(d,l,p,U)
    times=pos[list(U).index(n)]+spent(d,p)
    assert min(times)==target['V']
    return dict(p=p,role=tr,edge=target if e else None,wait=np.flatnonzero(times==target['V']),positions=times)
def move(x,l,g,y,log):
    z=np.array(y['x'],'f');d=dist(x)
    free=np.flatnonzero(np.any(z!=x,axis=1))
    c,n,j=g['c'],g['n'],g['j'];keys=[0,c,n,j]
    if not len(free):log['no_free']+=1;return
    for v in [g['u'],g['v']]:
        h=free[d[v,free].argmin()];step=(z[h]-x[h])*.25
        z[v]=np.rint(np.clip(x[v]+step*min(1.,.05/max(1e-10,np.linalg.norm(step))),0.,1.)*2**23)/2**23
        if np.array_equal(z[v],x[v]):log['fixed']+=1;return
    if len(np.unique(z,axis=0))<100:log['duplicate']+=1;return
    dy=dist(z);lab=split(z)[0]
    if protect(d,range(100),keys,4)!=protect(dy,range(100),keys,4):
        log['full_knn']+=1;return
    ids=keys+[g['u'],g['v']]+list(g['C'])
    if not np.array_equal(l[ids],lab[ids]):log['partition']+=1;return
    pair=[]
    for side,record in enumerate(g['pair']):
        u=record['role']['u'];p=np.asarray(record['p'])
        if protect(d,u,keys[1:],g['protect'])!=protect(dy,u,keys[1:],g['protect']):
            log['local_knn']+=1;return
        row=assess(dy,lab,g,p,side,log)
        if not row:return
        pair.append(row)
    assert np.array_equal(x[keys+g['C']],z[keys+g['C']])
    w=vp(dy,[0]);log['ok']+=1
    return dict(x=z,l=lab,gp=gp3(z),pair=pair,w=w,opt=length(dy,w),digest=hash_arr(dy),op=y['op'])
def change(d,l,g,typ,r,log):
    a,b=g['pair'];A=np.asarray(a['p']);B=np.asarray(b['p']);U=set(a['role']['u'])
    c,n,j=g['c'],g['n'],g['j'];keys=[c,n,j]
    local=protect(d,U,keys,g['protect'])
    exclude=set([n,j,*list(g['e'] or [])])
    for near in local:exclude.update(near)
    old=np.asarray(sorted(set(g['C'])-exclude),int)
    incoming=np.asarray([v for v in A[1:-2] if v in B[1:-2] and geomok(d,c,n,j,g['C'],v,g['protect'])],int)
    amount={'C2':1,'C3':2,'C4':1}[typ]
    if len(incoming)<amount or (typ!='C4' and len(old)<amount):
        log['no_pool']+=1;return
    seen=set()
    for rep in range(6):
        put=tuple(sorted(r.choice(incoming,amount,replace=False)))
        drop=tuple(sorted(r.choice(old,amount,replace=False))) if typ!='C4' else (0,)
        if (put,drop) in seen:continue
        seen.add((put,drop));log['attempts']+=1
        if typ=='C4':
            p=A.copy();idx=np.where(p==put[0])[0][0];p[0],p[idx]=p[idx],0
        else:
            p=B.copy()
            for v,h in zip(put,drop):p[p==v]=h
        other=set(range(100))-set(p)
        assert len(other-U)=={'C2':2,'C3':3,'C4':0}[typ]
        assert p[-2:].tolist()==A[-2:].tolist()
        if protect(d,other,keys,g['protect'])!=local:log['local_knn']+=1;continue
        ans=assess(d,l,g,p,1,log)
        if ans:
            log['ok']+=1
            return dict(pair=[a,ans],added=sorted(other-U),removed=sorted(U-other),home=int(p[0]))
def worker(i):
    doc=read(output(TAG,'swap',i));prior=read(output(TAG,'geo',i))
    x=np.array(doc['x'],'f');l=np.array(doc['l']);d=dist(x)
    cases={}
    for k in groups[i]:
        g=doc['cases'][k];log={typ:Counter() for typ in ['total','C2','C3','C4']};variants={}
        y=prior['geo'][k]['variants'].get('treatment')
        if y:
            log['total']['attempts']=1
            out=move(x,l,g,y,log['total'])
            if out:variants['total']=out
        else:log['total']['no_treatment']=1
        for typ in ['C2','C3','C4']:
            out=change(d,l,g,typ,rng('gpf7_supplement',TAG,i,typ,k),log[typ])
            if out:variants[typ]=out
        cases[k]=dict(log=log,variants=variants)
    return dict(i=i,cases=cases,pool=doc['canonical'],selection=hash_arr(d),tag=TAG)
def generate(t):
    global groups,TAG
    TAG=t;setup(t)
    conditioned(np.ones((4,4),int),np.array([0,1]),np.array([2,3]),np.zeros((4,4),int))
    groups=selected(t).groupby('i').kind.apply(list).to_dict()
    batch(t,'companion',worker,sorted(groups),workers=60)
    rows=[];coords=[];extra=[]
    for i in sorted(groups):
        doc=read(output(t,'companion',i))
        for k,v in doc['cases'].items():
            for typ,log in v['log'].items():
                rows.append(dict(i=i,kind=k,typ=typ,**log))
            if 'total' in v['variants']:
                y=v['variants']['total'];extra.append(dict(i=i,kind=k,h=y['gp']['h'],F=y['gp']['F'],op=y['op']))
                coords.append(y['x'])
    f=pd.DataFrame(rows).fillna(0)
    table(R/t/'companion_log.parquet',f);table(R/t/'detail_companion_screen.csv',f.groupby(['typ','kind']).sum(numeric_only=True).drop(columns='i').reset_index())
    if coords and not (R/t/'companion85.parquet').exists():
        z=features(np.stack(coords));r=forecasts(z);v=pd.DataFrame(extra)
        np.testing.assert_allclose(v.F,r.GP_L,atol=1e-8)
        table(R/t/'companion85.parquet',pd.concat([v,r,pd.DataFrame(z,columns=[f'F{i}' for i in range(z.shape[1])])],axis=1))
    print(t,'blinded structural audit',len(groups),len(extra),flush=True)
if __name__=='__main__':
    reg()
    for t in sys.argv[1:]:generate(t)
