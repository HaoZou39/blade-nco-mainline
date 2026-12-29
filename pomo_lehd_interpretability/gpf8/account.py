"""Disjoint trajectory accounts. An observed action has a single ID regardless of its labels."""
from .anchors import *
from itertools import permutations,combinations
from math import factorial
def decomposition(d,l,p,s,paths):
    v=s['V'];r=s['r'];c=p[-1];U=s['U'];B=list(map(tuple,s['B']))
    need={a for a in U if all(degree(l,w)[a] for w in paths)}
    must=B and set(B).intersection(*[eset(w) for w in paths]) or set()
    part=[set(U)-need,need,set(B)-must,must]
    val={};proof={}
    for i in range(16):
        if not r:val[i]=0;continue
        mask=sum(1<<a for a in range(4) if i>>a&1 and part[a])
        if mask in val:val[i]=val[mask];continue
        us=set.union(set(),*[part[h] for h in (0,1) if i>>h&1])
        bs=set.union(set(),*[part[h] for h in (2,3) if i>>h&1])
        y,w=loss(d,l,p,v,paths,us,bs,r)
        if w is not None:proof[i]=w[len(p):]
        val[i]=y
    assert val[0]==0 and val[3]==s['fu'] and val[12]==s['fb'] and val[15]==s['union']<=r
    sh=np.zeros(4,int)
    for ids in permutations(range(4)):
        q=0
        for h in ids:
            b=q|1<<h
            assert val[q]<=val[b];sh[h]+=val[b]-val[q];q=b
    assert sh.sum()==24*s['union'] and 24*r==sh.sum()+24*s['other']
    # All elements have just become impossible. Any original optimal witness at the next step
    # is a feasible witness under their joint prohibition.
    return dict(parts=part,values=list(val.values()),proof=proof,credit24=sh,zero=val[5],pos=val[10],interaction=val[15]-val[10]-val[5],exit=sum(c in e for e in B),closing=sum(p[0] in e for e in B),future=sum(not set(e)&set(p) for e in B))
def runaccount(i):
    t0=ctx.TAG;d=distance(ctx.X[i]);l=ctx.L[i,0];root=read(output(t0,'lines',i));h=read(output(t0,'resources',i));data={}
    for k in 'LP':
        t=ctx.T[k][i];track=root[k]['track'];f=[];steps=h[k]['a']['steps'];proof=[];origin={};trans=[]
        for s in steps:
            j=s['j'];p=t[:j+1];u=t[j+1:];n=s['nn'];a=s['a'];c=s['c'];m=s['m']
            paths=active_sets(track,t,j);v=s['V'];r=s['r']
            assert all(length(d,y)==v for y in paths)
            z=decomposition(d,l,p,s,paths)
            assert z['future']==0
            for q in paths:
                assert q[j+1] in s['best']
            nextpaths=active_sets(track,t,j+1) if m>1 else [t]
            if z['parts'][0] or z['parts'][1] or s['B']:
                w=nextpaths[0];assert length(d,w)==v+r
                assert not any(degree(l,w)[i0] for i0 in s['U']) and not set(map(tuple,s['B']))&eset(w)
                assert (v+r)-(v+s['union'])==s['other']
            if r:proof.append(dict(j=j,**z))
            for ix,initial in s['starts'].items():
                ix=int(ix);wait=min(list(y).index(ix)-j-1 for y in paths)
                origin[ix]=j
                trans.append(dict(j=j,node=ix,initial=initial,prior=steps[j-1]['r'] if j else 0,cum=v-root['opt'],wait=wait,exposed=ix==n,taken=ix==a,r=r,npaths=len(paths)))
            near=None
            if m<=12:
                mat,pos=four(d,l,p,u)
                costs=pos[list(u).index(n)]
                near=[int(np.flatnonzero(100*(costs-costs.min())<=e*root['opt'])[0]) for e in EPS]
                assert near[0]==min(s['wait'])
            f.append(dict(j=j,sh=z['credit24'],zero=z['zero'],pos=z['pos'],interaction=z['interaction'],exit=z['exit'],closing=z['closing'],near=near,age=j-origin[n] if s['need'] else None,npaths=len(paths)))
        data[k]=dict(steps=f,proof=proof,trans=trans)
    return dict(i=i,**data)
def aggregate(tag):
    rows=[];rg=[];tr=[];an=[];search=Counter();samples=[]
    for i,z in ctx.M.iterrows():
        key=dict(i=i,family=z.family,block=z.blockno,H=z.H)
        root=read(output(tag,'lines',i));h=read(output(tag,'resources',i));cc=read(output(tag,'account',i));d=distance(ctx.X[i]);opt=root['opt']
        anc=read(output(tag,'anchors',i))
        for k in 'LP':
            t=ctx.T[k][i];l=ctx.L[i,0];s=ctx.S[k][i];m0=h[k];b=m0['a']['steps'];tr.extend(dict(**key,k=k,**r) for r in cc[k]['trans'])
            gap=length(d,t)-opt;entry={v['j']:v for v in m0['a']['two']}
            union=set(j for j0 in entry for j in [j0,j0+1] if j<99)
            assert sum(b[j]['r'] for j in union)==m0['a']['union_cost']
            sums=np.zeros(6)
            for r,g in zip(b,cc[k]['steps']):
                j=r['j'];c=r['c'];m=r['m'];n=r['nn'];a=r['a'];u=t[j+1:]
                assert (j==g['j'] and a==u[0] and c==t[j] and root[k]['track']['V'][j+1]==r['V']+r['r'])
                vals=r['vals'];short=g['sh'];cost=np.array(short)/24
                sums+=np.r_[cost,g['zero'],g['interaction']]
                score=s[j,u];ss=np.sort(score);order=u[np.argsort(d[c,u])];other=u[u!=n]
                jstar=next((a0 for a0 in r['best'] if a0!=n),int(order[1]) if m>1 else n)
                hit=r['r']==0;local=int(d[c,jstar]-d[c,n]);near=g['near']
                fields={a0:r[a0] for a0 in ('j','m','c','a','nn','taken','unique','nn_same','nopt','origin','fresh','entry','label','need','prev','cum','r','V','fu','fb','union','au','ab','other',*[f'B{h0}' for h0 in range(1,9)])}
                before=t[j]-t[j-1] if j else 0
                prior=ctx.X[i,c]-ctx.X[i,t[j-1]] if j else np.zeros(2);q=ctx.X[i,n]-ctx.X[i,c]
                rows.append(dict(**key,k=k,**fields,opt=opt,rpp=r['r']*100/opt,hit=hit,stage=bucket(m),jstar=jstar,wait=min(r['wait']),waitmax=max(r['wait']),wn=len(r['wait']),price=vals.get('price'),rnn=vals.get('nn_regret'),
                    age=g['age'],npaths=g['npaths'],best=r['best'],local=local,dn=d[c,n],dnj=d[n,jstar],home=d[c,0],nhome=d[n,0],jhome=d[jstar,0],sd=d[c,u].std(),density=np.sort(d[c,u])[:5].mean(),
                    nn_margin=s[j,n]-s[j,other].max() if m>1 else 0.,M=s[j,n]-s[j,jstar],conf=ss[-1]-ss[-2] if m>1 else 0.,
                    lossU=len(r['U']),lossB=len(r['B']),required=len(r['necessary']),reqB=len(r['required']),exit=g['exit'],close=g['closing'],angle=np.arctan2(prior[0]*q[1]-prior[1]*q[0],prior@q),
                    u0=cost[0],up=cost[1],b0=cost[2],bp=cost[3],zero=g['zero'],pos=g['pos'],inter=g['interaction'],crossnext=bool(l[a]!=l[t[(j+2)%100]]),
                    entryfee=entry.get(j,{}).get('fee'),leave=j-1 in entry,inside=j in union,near=near,
                    nonnn=sum(1 for q0 in r['necessary'] if q0!=n and l[q0]==l[c]),tolerance=bool(r['r']*100<=.01*opt)))
            assert sum(q['r'] for q in b)==gap==sum(m0['joint']['parts'])
            rg.append(dict(**key,k=k,opt=opt,raw=gap,gap=gap*100/opt,**dict(zip(['count','zu','u_rem','pair','zb','b_rem'],np.array(m0['joint']['parts'])*100/opt)),**dict(zip(['u0','up','b0','bp','zero','inter'],sums*100/opt)),two=m0['a']['union_cost']*100/opt))
            for j0,typ,pi,yes in anc[k]['sampling']:samples.append(dict(**key,k=k,j=j0,typ=typ,pi=pi,included=yes))
            for z0 in anc[k]['records']:
                y=z0['trials'];h0=z0['role'];w=z0['B']
                a0=dict(**key,k=k,j=z0['step'],role=h0,pi=z0['pi'],m=z0['m'],same=z0['same'],stage=bucket(z0['m']),pool=y[0]['pool'] if y else 0,attempts=len(y),distinct=len(set((g['u'],g['v']) for g in y)),T=w['T'],T0=w['T0'],gamma=w['gamma'],price=w['price'],restore=w['restore'],finite=w['finite'],J0=w['J0'],adv=w['advantage'])
                a0['exhaustive']=a0['distinct']==a0['pool'];a0['ever']=any(a['kind']==h0 for a in z0['out']);a0['main']=any(a['kind']==h0 and a['tier']=='C1' and a['comp'] and a['main'] for a in z0['out']);an.append(a0)
                for trial in y:search[k,h0,a0['stage'],trial['arm'],trial['reason']]+=1
    for name,a in [('steps',rows),('roots',rg),('transitions',tr),('anchors',an),('sampling',samples),('search',[dict(k=k,role=h,stage=u,arm=g,result=f,n=n) for (k,h,u,g,f),n in search.items()])]:
        table(R/tag/(name+'.parquet'),a)
def main(tag):
    setup(tag);batch(tag,'account',runaccount,range(len(ctx.X)));aggregate(tag)
if __name__=='__main__':main(sys.argv[1])
