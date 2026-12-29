"""Prices of substitutions. Hit all optimum witnesses before launching a ban query."""
from .account import *
from .paired import allrec
from .oracle import init
from .suffix import paired as event_dp,unpack
def pool(d,l,p,u,w,B):
    c=p[-1];s=p[0];vs=set(u)
    b0=sorted([e for e in B if set(e)<=vs],key=lambda e:d[e])
    b1=sorted([e for e in B if (e[0] in (s,c) and e[1] in vs) or (e[1] in (s,c) and e[0] in vs)],key=lambda e:d[e])
    poolu=sorted([int(h) for h in u if l[h]==l[c]],key=lambda h:d[c,h])
    other=[(h,) for h in poolu[:2]]
    if len(p)>1 and l[p[-2]]==l[c]:other+=[(int(c),)]
    return [*b0[:4],*b1[:2],*other][:8]
def hit(w,l,e):
    if len(e)==1:return degree(l,w)[e[0]]>0
    return e in eset(w)
def query(d,l,p,ws,items):
    v=length(d,ws[0])
    for w in ws:
        if not any(hit(w,l,e) for e in items):return 0,w
    u=[e[0] for e in items if len(e)==1];b=[e for e in items if len(e)==2]
    w=blocks(d,l,p,u,b)
    return (None,None) if w is None else (length(d,w)-v,w)
def follow(d,l,t,j,items,opt):
    out=[];prior=None;tol=[int(opt*e/100) for e in [0,.01,.05,.1]]
    for q in range(j,len(t)-1):
        p=t[:q+1];w=vp(d,p);v=length(d,w);ws=allopt(d,p,w)[0]
        pr,proof=query(d,l,p,ws,items)
        if pr is not None and prior is not None:
            v0,r0=prior;assert pr-r0==((v+pr)-(v0+r0))-(v-v0)
        prior=(v,pr) if pr is not None else None
        rec=[]
        for a,b in items:
            edge=arc(a,b);wd=blocks(d,l,p,req=[edge]);price=None if wd is None else length(d,wd)-v
            rec.append(dict(e=edge,cost=price,w=None if wd is None else wd[q+1:],fixed=edge in set(map(arc,p,p[1:]))))
        counts=[sum(e['cost'] is not None and e['cost']<=th and not e['fixed'] for e in rec) for th in tol]
        out.append(dict(j=q,V=v,loss=pr,counts=counts,proof=None if proof is None else proof[q+1:],resource=rec))
        if pr is None or not any(e['cost'] is not None for e in rec):break
    return out
def evaluate(d,l,t,j,ws,B,rr,opt,track):
    p=t[:j+1];u=t[j+1:];c=p[-1];s=p[0];elems=pool(d,l,p,u,ws,B);size=len(elems)
    data={0:0};witness={};out=[];seq=[]
    def get(mask):
        if mask not in data:
            h=[e for i,e in enumerate(elems) if mask>>i&1];price,w=query(d,l,p,ws,h)
            if price is not None:
                assert price>=0
                witness[mask]=w[j+1:]
            data[mask]=price
        return data[mask]
    tol=[int(opt*e/100) for e in [0,.01,.05,.1]]
    for k in range(1,min(6,size)+1):
        comb=list(combinations(range(size),k));pi=1
        if k>3 and len(comb)>3:
            pi=3/len(comb);comb=[comb[i] for i in rr.choice(len(comb),3,False)]
        for ix in comb:
            mask=sum(1<<h for h in ix);z=get(mask)
            if z is None:continue
            omit=[get(mask^(1<<h)) for h in ix];assert max(omit)<=z
            mini=[z>th>=max(omit) for th in tol];edges0=[elems[h] for h in ix]
            remote=all(len(e)==2 and s not in e and c not in e for e in edges0)
            singles=[get(1<<h) for h in ix];alt=max(singles)==0
            shared=len(set().union(*map(set,edges0)))<sum(map(len,edges0))
            out.append(dict(mask=mask,k=k,pi=pi,price=z,minimal=mini,alt=alt,remote=remote,shared=shared,
                mixed=len({len(e) for e in edges0})>1,exit=any(c in e for e in edges0),home=any(s in e for e in edges0),
                avg=np.mean([d[e] if len(e)==2 else d[c,e[0]] for e in edges0]),single=singles,omit=omit))
            if track and k>=2 and remote and alt and (len(seq)<1 or z>0):seq.append(dict(mask=mask,times=follow(d,l,t,j,edges0,opt)))
    return dict(j=j,p=p,V=length(d,ws[0]),pool=elems,witness=witness,values=data,groups=out,fade=seq)
def candidate(d,l,z,sets):
    a,b=z['pair'];c=z['c'];n=z['n'];j=z['j'];C=sorted(set(a['role']['u'])&set(b['role']['u']))
    B=sorted((e for e in sets if set(e)<=set(C)),key=lambda e:d[e])[:8]
    evidence=[];near=Counter();screen=0
    for k in [2,3]:
        for edges0 in combinations(B,k):
            screen+=1;props=[];items=[]
            for side in [b,a]:
                p=np.asarray(side['p']);u=np.array(side['role']['u']);ids=np.r_[u,c,p[0]];ix={x:i for i,x in enumerate(ids)}
                evt=np.zeros((len(ids),len(ids)),np.int8)
                for m,r in edges0:evt[ix[m],ix[r]]=evt[ix[r],ix[m]]=1
                cur=unpack(event_dp(d[np.ix_(ids,ids)],evt),u,n,j,d[c,u],spent(d,p))
                assert cur['V']==side['role']['V']
                items.append(cur)
                if len(items)==1 and (cur['price'] is None or cur['price']<=0):near['not_joint']+=1;break
                singles=[]
                for e in edges0:
                    q=details(d,l,p,u,n,j,e);singles.append(None if q['V0'] is None else q['V0']-q['V'])
                if any(g!=0 for g in singles):near['priced_single']+=1;break
                props.append(singles)
            if len(props)<2:continue
            h,q=items
            relevant=q['V0']==q['V'] and h['restore'] and q['restore'] and h['best']==[j] and q['best']==[n]
            near['strict' if relevant else 'partial']+=1
            evidence.append(dict(edges=edges0,strict=relevant,B=h,A=q,prices=props))
    return dict(pid=z['pid'],attempts=screen,near=near,evidence=evidence)
def run(i):
    tag=ctx.TAG;d=distance(ctx.X[i]);l=ctx.L[i,0];sets=shortsets(ctx.X[i],l);raw=read(output(tag,'lines',i));opt=raw['opt']
    rec=[]
    for k in ['L','P','O','R','N']:
        if k in 'LP':t=ctx.T[k][i]
        elif k=='N':
            from .shared import greedy
            t=greedy(d,[0])
        else:t=np.r_[0,raw['w'][:0:-1]] if k=='R' else np.array(raw['w'])
        for m in ([5,8,12,20,40,75] if k in 'LP' else [8,20]):
            if m>8 and ctx.M.rank_draw[i]>= (1 if m>12 else 2):continue
            j=99-m;p=t[:j+1]
            if k in 'LP':ws=active_sets(raw[k]['track'],t,j)
            else:ws=allopt(d,p,vp(d,p))[0]
            for key in (['100','nn1','nn3','nn5','nn10','norm'] if m==8 and ctx.M.rank_draw[i]<1 else ['100']):
                row=evaluate(d,l,t,j,ws,sets[key],rng(tag,i,k,m,key),opt,m<=8 and k in 'LP')
                row.update(k=k,m=m,edges=key);rec.append(row)
    return dict(i=i,roots=rec,swaps=[candidate(d,l,z,sets['nn10']) for z in GROUPS[i]])
def main(tag):
    global GROUPS
    GROUPS=defaultdict(list);setup(tag)
    for z in allrec(tag):
        if z['src']!='C' and z['m']<=12 and z['primary']:GROUPS[z['i']].append(z)
    ids=ctx.M.index[(ctx.M.rank_draw<(3 if tag in ['pilot','dev','cal','novel'] else 6))|ctx.M.i.isin(GROUPS)].tolist()
    batch(tag,'groups',run,ids)
    rec=[];proof=[];fades=[]
    for i in ids:
        r=read(output(tag,'groups',i))
        for z in r['roots']:
            a=dict(i=i,block=ctx.M.blockno[i],m=z['m'],src=z['k'],dictionary=z['edges'])
            for q in z['groups']:
                rec.append(dict(**a,**{k:v for k,v in q.items() if k not in ['single','omit','minimal']},**dict(zip(['exact','e01','e05','e10'],q['minimal']))))
            for q in z['fade']:
                for g in q['times']:fades.append(dict(**a,mask=q['mask'],step=g['j'],price=g['loss'],V=g['V'],counts=g['counts']))
        for z in r['swaps']:proof.append(dict(pid=z['pid'],n=z['attempts'],strict=z['near'].get('strict',0),partial=z['near'].get('partial',0)))
    for k,g in [('group_sets',rec),('group_screen',proof),('fade',fades)]:table(R/tag/(k+'.parquet'),g)
if __name__=='__main__':main(sys.argv[1])
