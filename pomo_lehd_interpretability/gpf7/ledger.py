from .base import *
from .jobs import output
from .exact import dist,edges,cost,arc,spent
from scipy.spatial import ConvexHull
from scipy.special import softmax
from scipy.spatial.distance import cdist
from itertools import combinations
from concurrent.futures import ProcessPoolExecutor
def shape(x,t,l):
    n=len(t);y=x[t].astype('d')
    a=np.roll(y,-1,axis=0)-y;z=np.linalg.norm(a,axis=1)
    a=a/z[:,None];turn=(a*np.roll(a,1,axis=0)).sum(1)
    origin=y[:,None]-y[None]
    z1=origin[:,:,0]*a[:,None,1]-origin[:,:,1]*a[:,None,0]
    flag=(z1*np.roll(z1,-1,axis=1)<-1.e-15)
    cross=(flag & flag.T);np.fill_diagonal(cross,False)
    cross[np.arange(n),np.arange(n)-1]=False;cross[np.arange(n)-1,np.arange(n)]=False
    h=ConvexHull(x).vertices;ids=np.argsort(t)[h];ordr=np.argsort(ids)
    order=np.mod(ordr-np.roll(ordr,1),len(h))
    nbr=np.sort(cdist(x,x),axis=1)[:,1:4].mean(1)
    return dict(returns=max(0,int((l[t]!=l[np.roll(t,1)]).sum())//2-1),zig=int((turn<-.6).sum()),long=int((z>nbr[t]*2).sum()),
        intersections=int(cross.sum()//2),hull=int(min((order!=1).sum(),(order!=len(h)-1).sum())),cosine=float(turn.mean()))
def work(i):
    a=read(output(TAG,'resources',i));y=read(output(TAG,'lines',i))
    opt=y['opt'];x=X[i];d=dist(x);l=L[i,0]
    assert hash_arr(d)==y['digest'] and a['hash']==y['identity']==hash_arr(x)
    assert cost(d,y['w'])==opt
    rows=[];steps=[];two=[];null=[];alternatives=[];short=[];near=[];long=[]
    sp=read(output(TAG,'supplement',i)) if output(TAG,'supplement',i).exists() else {}
    for k in 'LP':
        rec=a[k];comp=y[k]['comp'];c=comp['cost'];t=T[k][i];v=y[k]['track']['V']
        assert c[0]==opt and np.array_equal(comp['w'][-1],t) and all(cost(d,t0)==z for t0,z in zip(comp['w'],c)) and min(np.diff(c))>=0
        a1=rec['a'];u=a1['U'];b={tuple(e) for e in a1['B']}
        def cr(t):return {e for e in edges(t) if l[e[0]]!=l[e[1]]}
        cc=cr(t)
        assert not edges(t)&b and not set(u)&set(q for e in cc for q in e)
        body=rec['joint'];gu,gb=body['wu'],body['wb']
        assert len(cr(gu))==len(cc) and not set(u)&set(q for e in cr(gu) for q in e)
        assert cr(gb)==cc and not edges(gb)&b
        assert cost(d,gu)-c[1]==body['zu'] and cost(d,gb)-c[3]==body['zb']
        part=body['parts'];assert sum(part)==c[-1]-opt and min(part)>=0
        w=rec['internal'];assert sum(w['parts'])==c[-1]-c[3]
        assert all(cost(d,t0)==z for t0,z in zip(w['w'],w['cost'][1:3]))
        factor=100/opt
        g=dict(i=i,k=k,opt=opt,tour=c[-1],gap=(c[-1]-opt)*factor,NU=len(u),NB=len(b),degenerate=w['degenerate'],
            endpoint=comp['parts'][1]*factor,internal=comp['parts'][3]*factor,window=a1['union_cost']*factor,
            **shape(x,t,l))
        for label,vv in zip(['count','zu','extraU','pair','zb','extraB','connection','allocation','order'],part+w['parts']):g[label]=vv*factor
        for key in 'ub':
            rr=rec['null'][key];z=[rr['sets'][h]['price'] for h in rr['assignment']]
            g['null'+key]=np.mean(z)*factor if len(z)==20 else np.nan
            g['controls'+key]=len(set(rr['assignment']))
            for h,q in enumerate(rr['sets']):null.append(dict(i=i,k=k,role=key,h=h,n=rr['assignment'].count(h),price=q['price']*factor))
        scores=S[k][i];labels=a1['steps']
        fg=[h['j'] for h in a1['two']]
        assert sum(r['r'] for r in labels)==c[-1]-opt
        for r in a1['two']:
            assert r['first']+r['leave']==r['fee']+r['remaining']
            two.append(dict(i=i,k=k,**{q:w for q,w in r.items() if q!='w'},overlap=r['j']+1 in fg or r['j']-1 in fg,opt=opt))
        scale=1e-6;d0=d[t[:,None],t]
        for r in labels:
            j=r['j'];m=r['m'];b0=r['nn'];z=t[j+1:];c0=t[j];s=t[0];q=r['a']
            assert r['V']==v[j] and r['r']==v[j+1]-v[j] and 0<=r['union']<=r['r']
            assert r['au']+r['ab']==r['union'] and r['union']+r['other']==r['r']
            assert d[c0,b0]==d[c0,z].min() and (r['r']==0)==(q in r['best'])
            val=r['vals'];ds=np.sort(d0[j,j+1:]);sco=scores[j,z];prob=softmax(sco)
            assert z[prob.argmax()]==q
            costpp=r['r']*factor
            nb=z[np.argsort(d[c0,z])[:min(5,m)]]
            nnval=int(d[c0,b0]);den=ds[:min(5,m)].mean()
            direction=x[c0]-x[t[j-1]] if j else np.zeros(2)
            rel=x[b0]-x[c0];ang=direction[0]*rel[1]-direction[1]*rel[0]
            fx={ky:r[ky] for ky in ['m','j','c','a','nn','taken','unique','nn_same','nopt','origin','fresh','entry','label','B1','B2','B3','B4','B5','B6','B7','B8','B4any','r','V','prev','cum']}
            steps.append(dict(i=i,k=k,**fx,opt=opt,rpp=costpp,raw_len=r['r']*scale,mean_edge=r['r']*len(t)/opt,
                 au=r['au']*factor,ab=r['ab']*factor,other=r['other']*factor,fu=r['fu'],fb=r['fb'],joint=r['union'],lostU=len(r['U']),lostB=len(r['B']),destroyed=len(r['sb']),
                 enter=j in fg,leave=j-1 in fg,wait=r['wait'][0],wmax=r['wait'][-1],wcount=len(r['wait']),wf=r['wait'][0]/m,
                 price=val.get('price'),rnn=val.get('nn_regret'),nnlen=nnval*scale,rel=nnval/max(1,den),d2=ds[min(1,m-1)]*scale,density=den*scale,
                 start=d[s,b0]*scale,home=d[s,c0]*scale,x=x[c0,0],y=x[c0,1],sx=x[s,0],sy=x[s,1],angle=ang,
                 confidence=prob.max(),pnn=float(prob[np.argmax(z==b0)]),margin=np.diff(np.sort(sco)[-2:])[0] if m>1 else np.nan,
                 fresh_origin=r['origin'] in [2,4],radius=float(d[b0,z].mean()*scale),newcum=r['cum']*factor))
        for label,fn in dict(stepU=lambda r:r['au'],stepB=lambda r:r['ab'],residual=lambda r:r['other'],anyB4=lambda r:r['r']*r['B4']*r['taken'],
             anyB5=lambda r:r['r']*r['B5']*r['taken'],anyB6=lambda r:r['r']*r['B6']*r['taken'],anyB7=lambda r:r['r']*r['B7']*r['taken'],
             newB4=lambda r:r['r']*r['B4']*r['taken']*(r['origin'] in [2,4]),oldB4=lambda r:r['r']*r['B4']*r['taken']*(r['origin'] in [1,5]),
             overlapped=lambda r:r['r']*r['B4']*r['B6']*r['taken'],broken=lambda r:r['r']*bool(r['sb']),
             enter=lambda r:r['r']*r['entry'],leave=lambda r:r['r']*(r['j']-1 in fg and not r['entry'])).items():
            g[label]=sum(fn(r) for r in labels)*factor
        assert abs(g['window']-g['enter']-g['leave'])<1e-7
        rows.append(g)
        if sp:
            for row in sp[k]['alt']:
                alternatives.append(dict(i=i,k=k,cut=row['rank'],zu=row['globalparts']['zu']*factor,zb=row['globalparts']['zb']*factor,nu=row['n_u'],nb=row['n_b']))
            for f in sp[k]['waits']:
                near.append(dict(i=i,k=k,j=f['j'],B4=labels[f['j']]['B4'],complete=f['complete'],**dict(zip(['t0','t1','t2','t3','t4','t5'],f['wait']))))
            for h in sp[k]['setvals']:
                for e,kind,force,ban,sets in h['values']:
                    short.append(dict(i=i,k=k,m=h['m'],a=e[0],b=e[1],status=kind,force=force,ban=ban,**{name:name in sets for name in ['50','100','200','300','nn1','nn3','nn5','nn10','dynamic','norm']}))
    if sp:long.append(dict(i=i,m=sp['long']['m'],status=sp['long']['status']))
    return rows,steps,two,null,alternatives,short,near,long
def run(tag,n=None):
    global X,L,T,S,TAG
    TAG=tag;z=inputs(tag);X=z['x'];L=z['lab']
    vals={k:load(R/tag/f'native_{k}.npz') for k in 'PL'}
    T={k:v['t'] for k,v in vals.items()};S={k:v['score'] for k,v in vals.items()}
    cols=['roots','steps','two','control','alternatives','edges','near','long']
    rows=[[] for _ in cols];length=len(X) if n is None else n
    with ProcessPoolExecutor(max_workers=min(24,length)) as pool:
        for data in pool.map(work,range(length),chunksize=4):
            for target,items in zip(rows,data):target.extend(items)
    for c,vals in zip(cols,rows):
        if vals:
            f=pd.DataFrame(vals);table(R/tag/(c+'.parquet'),f)
            print(c,len(f))
    q=tab(R/tag/'roots.parquet')
    print(q.groupby('k')[['gap','zu','zb','stepU','stepB','order','nullu','nullb']].mean())
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else None)
