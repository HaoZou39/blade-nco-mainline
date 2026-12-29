"""Native continuation after a single legal edit. Every receipt uses the same optimum and prefix."""
from .paired import *
from .bank import target
from .anchors import arc
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
def readarms(tag,k):
    root=R/tag
    e=tab(root/f'edit_{k}.parquet');e['k']=k
    return e
def arms(tag,k):
    root=R/tag;f=readarms(tag,k);prices=tab(root/'quotes.parquet').drop(columns='w')
    f=f.merge(prices,on=['pid','side','action'],how='left',validate='many_to_one')
    assert f.reg.notna().all()
    return f
def matches(tag,info):
    cols0=['m','dn','dnj','a','density','uv','du','dv','home','nhome','jhome','prefix','costdelta','protect']
    cols1=cols0+['TA','TB','advantageA','advantageB','cum']
    df=info[info.primary].copy()
    rows=[]
    for (src,k,block),group in df.groupby(['src','k','block']):
        for kind in ['E1','S1']:
            t=group[(group.kind==kind)&group.support];c=group[(group.kind=='M1')&group.support]
            if t.empty or c.empty:continue
            for style,cols in [('geometry',cols0),('task',cols1),('base',cols1+['MA']),('wait',cols1+['MA','waitB'])]:
                s=df.loc[df.k==k,cols].std().clip(.0001)
                x=t[cols].to_numpy()/s.values;y=c[cols].to_numpy()/s.values
                d=cdist(x,y)+2*np.not_equal.outer(t.m.values,c.m.values)+7*np.not_equal.outer(t.stage.values,c.stage.values)
                d+=np.equal.outer(t.i.values,c.i.values)*1.5
                a,b=linear_sum_assignment(np.hstack([d+5*q for q in range(3)]))
                for i,j in zip(a,b%len(c)):
                    left=t.iloc[i];right=c.iloc[j]
                    rows.append(dict(pid=left.pid,ctrl=right.pid,src=src,k=k,block=block,kind=kind,style=style,distance=d[i,j],same_stage=left.stage==right.stage,same_m=left.m==right.m,root=left.i,root0=right.i))
    return pd.DataFrame(rows,columns='pid ctrl src k block kind style distance same_stage same_m root root0'.split())
def specs(tag):
    root=R/tag;f=tab(root/'behavior.parquet');f=f[f.view=='0'].copy()
    recipients=[];allarms=[];actions=defaultdict(set);others=defaultdict(set)
    sums=[]
    for k in 'LP':
        e=arms(tag,k);y=tab(root/f'dose_{k}.parquet');u=tab(root/f'support_{k}.parquet')
        a=pd.DataFrame(read(root/f'matching_{k}.json.gz')).drop(columns=['neutral']).rename(columns=dict(donor='donor_id'))
        d=f[f.k==k].merge(a,on='pid').merge(y[['pid','factor','cos','project_cos','ratio']],on='pid')
        d=d.merge(u[u.arm=='original'][['pid','q99']],on='pid')
        pred=e[e.arm=='noop'].set_index(['pid','side'])
        for idx,t in enumerate(['A','B']):
            q=pred.xs(idx,level='side').loc[d.pid];assert np.array_equal(q.action,d['action'+t]) and np.array_equal(q.reg,d['reg'+t])
        d['eligible']=d.primary&d.kind.eq('E1')&d.tier.eq('C1')&d.support&d.src.eq(k)
        d['trigger']=False
        d.loc[d[d.eligible].sort_values(['i','step','pid']).drop_duplicates('i').index,'trigger']=True
        native=load(root/f'native_{k}.npz')['t'];w=d[d.src==k]
        assert np.array_equal(native[w.i,w.step+1],w.actionB)
        recipients.append(d)
        core=['noop','amplify','ordinary','e0_l0','m1_e0_l0','common','joint','restore_same','restore_donor','restore_local','aug_alternate','site_proj','rms_aug','rms_flat','reverse']
        allarms.append(e[e.arm.isin(core)])
        # All chosen actions used by the core causal experiments; no duplicated simulations.
        use=set(d.loc[d.primary,'pid'])
        for v in e[(e.arm.isin(core))&e.pid.isin(use)].itertuples():
            actions[v.pid,v.side,k].add(int(v.action))
        for v in f[(f.k==k)&f.primary].itertuples():
            for k1 in 'LP':
                actions[v.pid,1,k1].update([v.n,v.j,v.thirdB,v.actionB])
                actions[v.pid,0,k1].add(v.actionA)
        # All intervention-level measurements remain in edit_k and quotes.
    info=pd.concat(recipients,ignore_index=True);table(root/'recipients.parquet',info)
    table(root/'compare.parquet',matches(tag,info))
    s=pd.concat(allarms,ignore_index=True);table(root/'primary_arms.parquet',s)
    return actions,s,info
def required(i):
    z=OBS[i];d=dist(z['x']);p=np.asarray(z['pair'][1]['p']);u=z['pair'][1]['role']['u'];n,j=z['n'],z['j']
    target=abs(int(d[z['c'],n]-d[z['c'],j]))
    left=[a for a in u if a not in [n,j]]
    cost,key=min((abs(abs(int(d[z['c'],n]-d[z['c'],a]))-target),a) for a in left)
    w=vp(d,np.r_[p,key]);r=length(d,w)-z['pair'][1]['role']['V'];assert r>=0
    return dict(pid=z['pid'],ordinary=key,w=w,reg=r,delta=cost)
def quote_other(tag):
    global OBS
    cpuinit();OBS={z['pid']:z for z in allrec(tag) if z['primary']}
    batch(tag,'other',required,OBS.keys())
@torch.inference_mode()
def run(tag):
    dst=R/tag
    actions,e,info=specs(tag);init()
    obs={z['pid']:z for z in allrec(tag) if z['primary']}
    q=tab(dst/'quotes.parquet').set_index(['pid','side','action']).reg.to_dict()
    controls=[]
    for pid,z in obs.items():
        r=read(output(tag,'other',pid));a=r['ordinary']
        if (pid,1,a) in q:assert q[pid,1,a]==r['reg']
        q[pid,1,a]=r['reg']
        for k in 'LP':actions[pid,1,k].add(a)
        controls.append(dict(pid=pid,ordinary=a,diff=r['delta'],reg=r['reg']))
    table(dst/'ordinary.parquet',controls)
    rows=[];store0={}
    for k in 'LP':
        native=load(dst/f'native_{k}.npz')['t']
        tasks=[(pid,h,act) for (pid,h,k0),acts in actions.items() if k==k0 for act in sorted(acts)]
        tasks.sort(key=lambda t:obs[t[0]]['m'])
        for start in range(0,len(tasks),BS):
            pack=tasks[start:start+BS]
            pre=[np.r_[obs[pid]['pair'][h]['p'],act] for pid,h,act in pack]
            y=roll(np.array([obs[pid]['x'] for pid,h,act in pack],'f'),k,pre)
            for (pid,h,act),p,t in zip(pack,pre,y):
                z=obs[pid];i=z['i'];d=dist(z['x']);v=z['pair'][h]['role']['V'];C=length(d,t);w=q[pid,h,act];assert C>=v+w
                if h==1 and k==z['src'] and native[i,len(p)-1]==act:assert np.array_equal(t,native[i])
                l=np.asarray(z['l']);cross=int((l[t]!=l[np.roll(t,1)]).sum())
                rows.append((pid,h,k,act,w,C,C-v-w,cross,t[len(p)-1:]))
        print(tag,k,len(tasks))
    result=pd.DataFrame(rows,columns='pid side k action reg full tail crosses suffix'.split())
    table(dst/'continuations.parquet',result)
    merged=e.merge(result.drop(columns='suffix'),on=['pid','side','action','k','reg'],how='inner',validate='many_to_one')
    x=merged[merged.arm=='noop'][['pid','side','k','action','reg','full','tail']]
    net=merged.merge(x,on=['pid','side','k'],suffixes=('','0'),validate='many_to_one')
    net=net.merge(info[['pid','k','opt','eligible','trigger','src','i','step','block','family','kind','cls','primary']],on=['pid','k'],validate='many_to_one')
    assert np.array_equal(net.full0-net.full,net.reg0-net.reg+net.tail0-net['tail'])
    for col in ['full','reg','tail']:net[col+'_save']=100*(net[col+'0']-net[col])/net.opt
    net['repair']=(net.reg0>0)&(net.reg==0);net['harm']=(net.reg0==0)&(net.reg>0);net['change']=net.action0!=net.action
    table(dst/'savings.parquet',net)
    verify()
if __name__=='__main__':
    tag=sys.argv[1];check(tag);quote_other(tag);run(tag)
