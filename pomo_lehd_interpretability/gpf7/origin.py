"""Post-lock secondary cost attribution and start sensitivity on existing roots only."""
from .resources import *
def price_origin(i):
    x=ctx.X[i];l=ctx.L[i,0];d=distance(x)
    root=read(output(ctx.TAG,'resources',i));lines=read(output(ctx.TAG,'lines',i))
    assert lines['identity']==hash_arr(x)==root['hash']
    ans=dict(i=i,opt=lines['opt'],hash=root['hash'])
    for k in 'LP':
        a=root[k]['a'];s=a['steps'];comp=lines[k]['comp'];r={}
        for label,base,name,slot,method in [('U','necessary','zu',1,fixed_u),('B','required','zb',3,fixed_b)]:
            def items(q):return set(q) if label=='U' else set(map(tuple,q))
            v=items(a[label]);old=items(s[0][base]);new=v-old
            z=root[k]['joint'][name];agg={'old':v&old,'new':new};w={};f={}
            for g,b in agg.items():
                t=method(d,l,comp,b) if b and b!=v else root[k]['joint']['w'+name[1]] if b else comp['w'][slot]
                f[g]=length(d,t)-comp['cost'][slot];w[g]=t
                assert 0<=f[g]<=z
            assigned=(z+f['old']-f['new'])/2
            seen=old.copy();inc=[];first_current=[];last=old
            for before,after in zip(s,s[1:]):
                nowset=items(after[base])
                if label=='U' and after['c'] not in seen and l[before['c']]==l[after['c']]:
                    v0=after['c'];j=after['j']
                    # Candidate incidence excludes the current vertex. Check if its only open slot must cross.
                    if all(l[w[j+1]]!=l[v0] for w in active_sets(lines[k]['track'],ctx.T[k][i],j)):
                        nowset.add(v0);first_current.append(v0)
                born=nowset-seen
                if born:inc.append(dict(j=before['j'],r=before['r'],born=born))
                seen|=nowset;last=nowset
            assert new<=seen,(k,label,i,new-seen)
            r[label]=dict(z=z,old=assigned,new=z-assigned,f=f,w=w,groups=agg,births=inc,first_current=first_current,
                after_error=sum(len(h['born']) for h in inc if h['r']),after_free=sum(len(h['born']) for h in inc if not h['r']))
        ans[k]=r
    return ans
def sensitivity(i):
    x=ctx.X[i];l=ctx.L[i,0];d=distance(x);doc=read(output(ctx.TAG,'lines',i))
    out=dict(i=i,opt=doc['opt'],hash=doc['identity'],runs=[])
    for k in 'LP':
        for start in (1,2):
            t=MULTI[k][str(i)][start].astype(int)
            assert t[0]!=0
            q=step_trace(d,t,np.asarray(doc['w']),full=True)
            assert q['V'][0]==doc['opt']
            obs=[]
            for j in range(98):
                u=t[j+1:];p=t[:j+1];c=p[-1];v=u[np.argsort(d[c,u])];n=v[0]
                if l[c]!=l[n] or d[c,n]==d[c,v[1]]:continue
                sets=active_sets(q,t,j)
                acts=set(y[j+1] for y in sets)
                immediate=acts=={n};b4=n not in acts and roles(l,p,u,sets)[n] in (1,5)
                if immediate or b4:
                    obs.append(dict(j=j,cls='B4' if b4 else 'B1',take=n==t[j+1],hit=t[j+1] in acts,reg=q['V'][j+1]-q['V'][j]))
            out['runs'].append(dict(k=k,start=start,s=t[0],trace=q,obs=obs))
    return out
def runall(tag):
    global MULTI
    setup(tag);batch(tag,'origin_v2',price_origin,range(len(ctx.X)),workers=48)
    MULTI={k:load(R/tag/f'multi_{k}.npz') for k in 'LP'}
    ids=sorted(map(int,MULTI['P']))
    batch(tag,'otherstart',sensitivity,ids,workers=56)
    l=[];o=[]
    for i in range(len(ctx.X)):
        body=read(output(tag,'origin_v2',i))
        fac=100/body['opt']
        for k in 'LP':
            for key,z in body[k].items():
                l.append(dict(i=i,k=k,role=key,old=z['old']*fac,new=z['new']*fac,old_alone=z['f']['old']*fac,new_alone=z['f']['new']*fac,
                    nold=len(z['groups']['old']),nnew=len(z['groups']['new']),at_current=len(z["first_current"]),paid=z['after_error'],free=z['after_free'],joint_only=(z['z']>0 and not any(z['f'].values()))))
        if i in ids:
            r=read(output(tag,'otherstart',i))
            for g in r['runs']:
                for h in g['obs']:o.append(dict(i=i,k=g['k'],start=g['start'],s=g['s'],H=ctx.M.H[i],opt=r['opt'],**h))
    table(R/tag/'origin.parquet',l);table(R/tag/'otherstart.parquet',o)
if __name__=='__main__':
    for tag in sys.argv[1:]:runall(tag)
