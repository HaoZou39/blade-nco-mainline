"""Supplement after lock. Conditional on the physical prefix, reprice the complete continuation using independent subset DPs."""
from .internal import targets,init,roll,dist,spent,cost,check,R,Z,tab,table,np,pd,sys
from numba import njit
@njit
def constrained(d,l,c,t,home):
    # Tail crossing degree includes only slots not already committed by the prefix.
    m=len(t); ids=np.empty(m+2,np.int64);ids[:m]=t;ids[m]=c;ids[m+1]=home
    A=np.zeros((m+2,m+2),np.int64);D=np.zeros(m+2,np.int64);W=np.zeros_like(A);Q=np.zeros_like(A)
    for i,a in enumerate(ids):
        for j,b in enumerate(ids):
            W[i,j]=d[a,b];Q[i,j]=int(l[a]!=l[b])
    prev=m;num=0;actual=0
    for i in range(m+1):
        j=i if i<m else m+1
        r=Q[prev,j]
        num+=r;A[prev,j]=A[j,prev]=r;D[prev]+=r;D[j]+=r;actual+=W[prev,j];prev=j
    top=1<<m;inf=10**14
    B=np.full((top,m,num+1),inf,np.int64)
    for j in range(m):
        q=Q[m,j]
        if q<=num:B[1<<j,j,q]=W[m,j]
    out=inf
    for S in range(1,top):
        for j in range(m):
            if not (S>>j)&1: continue
            for q in range(num+1):
                h=B[S,j,q]
                if h>=inf:continue
                if S==top-1 and q+Q[j,m+1]==num:out=min(out,h+W[j,m+1])
                for v in range(m):
                    if (S>>v)&1: continue
                    a=q+Q[j,v];p=S|(1<<v)
                    if a<=num and B[p,v,a]>h+W[j,v]:B[p,v,a]=h+W[j,v]
    ret=np.array([out,inf,inf,actual])
    for mode in range(2):
        H=np.full((top,m,2),inf,np.int64)
        for j in range(m):
            q=Q[m,j]
            if q==D[m] and (mode==0 or q==A[m,j]):H[1<<j,j,q]=W[m,j]
        for S in range(1,top):
            for j in range(m):
                if not (S>>j)&1:continue
                for q in range(2):
                    h=H[S,j,q]
                    if h>=inf:continue
                    r=D[j]-q
                    if S==top-1 and r==Q[j,m+1] and r==D[m+1] and (mode==0 or r==A[j,m+1]):ret[mode+1]=min(ret[mode+1],h+W[j,m+1])
                    for v in range(m):
                        if (S>>v)&1 or Q[j,v]!=r or (mode and r!=A[j,v]):continue
                        p=S|(1<<v)
                        if H[p,v,r]>h+W[j,v]:H[p,v,r]=h+W[j,v]
    return ret
def run(tag):
    check(tag);obs=targets(tag)
    for k in 'PL':
        root=R/tag;path=root/f'conditional_{k}.parquet'
        if path.is_file():continue
        e=tab(root/f'edits_{k}.parquet')
        b=tab(root/'behavior.parquet')
        b=b[(b.k==k)&(b.view=='0')&(b.variant=='original')].set_index(['i','kind','side']).loc[e.set_index(['i','kind','side']).index].reset_index()
        ops=[c[:-5] for c in e.columns if c.endswith('_tour')]
        selected=np.flatnonzero(e.kind.isin(['E1','S1','M1','M3']).to_numpy())
        actions={(idx,int(e.at[idx,s+'_a'])) for idx in selected for s in ops}
        changed=sorted((i,a) for i,a in actions if a!=e.at[i,'native_a'])
        perm={}
        if changed:
            x=np.stack([obs[i]['x'] for i,a in changed]);p=[np.r_[obs[i]['p'],a] for i,a in changed]
            perm={(i,a):y[len(obs[i]['p']):] for (i,a),y in zip(changed,roll(x,k,p))}
        out=[];cache={}
        for i in selected:
            z=obs[i];key=z['key'];p=z['p'];c=p[-1];l=z['l'].astype(np.int64)
            mat=dist(z['x']);j=spent(mat,p)
            assert key['i']==e.at[i,'i'] and key['kind']==e.at[i,'kind'] and key['side']==e.at[i,'side']
            for s in ops:
                a=int(e.at[i,s+'_a']);q=i,a
                if q not in cache:
                    t=np.asarray(perm.get(q,b.at[i,'tail']),dtype=np.int64)
                    assert a==t[0] and set(t)==set(z['u'])
                    y=constrained(mat,l,c,t,p[0])+j
                    diff=np.diff(np.r_[key['V'],y])
                    assert min(diff)>=0 and y[-1]==cost(mat,np.r_[p,t])
                    cache[q]=y[-1],diff,t
                total,parts,t=cache[q]
                assert total==e.at[i,s+'_tour'] and total>=key['V']+e.at[i,s+'_reg']
                out.append(dict(**{h:key[h] for h in ['i','side','block','kind','tier','opt','V','m']},k=k,op=s,a=a,tour=total,tail=t,**dict(zip(('count','endpoint','pair','internal'),parts))))
        table(path,out);print(tag,k,len(out),len(cache),flush=True)
if __name__=='__main__':
    init()
    for tag in sys.argv[1:]:run(tag)
