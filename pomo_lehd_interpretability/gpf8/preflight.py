from .base import *
from .exact import *
import re,itertools,platform
from . import oracle as O
def label(a,b,n,j,ma,mb,tie=False,e=0):
    if a!=n:return 'A0'
    if b==j:return 'A4'
    if tie or min(abs(ma),abs(mb),abs(ma-mb))<=e or ma<0 or b==n and mb<0:return 'AT'
    if ma<mb:return 'A1'
    if mb<0:return 'A3'
    return 'A2n' if b==n else 'A2k'
def versions():
    p=Z/'PROTOCOL.md';s=p.read_text()
    assert digest(p)=='10947567e8d6adb74512976bf3dbd61c690147a0f723115305e081f0976e475e'
    ids=re.findall('^## (..)',s,re.M);assert ids==['%02d'%j for j in range(19)] and s.rstrip().endswith('END_PROTOCOL_GP_FUNCTIONAL_V8')
    assert all('H%02d'%i in s for i in range(1,13)) and all('Track '+k in s for k in 'ABCDE')
    def git(*cmd):return subprocess.check_output(['git',*cmd])
    baseline='3b1d04f19b150291026bc91d35efbc951d8da45a'
    src=SRC.with_name('gpf7')
    local={}
    for f in [*src.glob('*.py'),V7/'README.md']:
        q=f.relative_to(HOME);local[str(q)]=[digest(f),sha(git('show',baseline+':'+str(q)))]
    old=read(V6/'locks/environment.json')
    for k,epoch in zip('PL',[3100,150]):
        a=old['model'][k];assert a['epoch']==epoch and digest(a['path'])==a['sha256']
    assert O.BACK['binary_hash']==old['back']['binary_hash']
    import importlib.metadata as im
    t=time.time()
    z=dict(protocol=digest(p),sections=ids,commit=git('rev-parse','HEAD').decode().strip(),origin=git('rev-parse','origin/main').decode().strip(),ff=False,status=digest(Z/'checks/status_start.txt'),baseline=baseline,prior=local,model=old['model'],backend=O.BACK,
        libraries={k:im.version(k) for k in ['torch','pandas','scipy','numpy','numba','scikit-learn','pyarrow']},platform=platform.platform(),python=sys.version,start=START,deadline=DEAD,clock_measure=[t,time.monotonic()],reconstructed_start_monotonic=time.monotonic()-(t-START),disk=shutil.disk_usage(Z),cache=shutil.disk_usage(Z/'cache'),cpus=CPU)
    if not (Z/'run_manifest.json').exists():freeze('run_manifest.json',z)
    lines=s.splitlines();table('coverage.csv',[dict(line=i+1,item=h,progress='registered') for i,h in enumerate(lines) if h.startswith(('##','- ','**')) or re.match(r'^(\d+\.|\| (?:H|\d))',h)])
def six():
    x=np.array([[5,0],[0,0],[1,1],[1,-1],[2,0],[4,0]]);d=dist(x)
    cases=[]
    def v(p,*ban):
        t=[p+b for b in itertools.permutations(sorted(set(range(6))-set(p))) if not edges(p+b).intersection(ban)]
        m=min(cost(d,z) for z in t)
        assert hk4(d,p,2,set(ban)) and min(y for (j,r),y in hk4(d,p,2,set(ban)).items() if not r)==m
        z=solve(d,p,ban=set(ban));assert cost(d,z)==m
        w=[u for u in t if cost(d,u)==m];cases.append(dict(p=p,ban=ban,value=m,w=w))
        return m
    p=(0,1);a=p+(2,);b=a+(3,);w=v(p)
    assert len(cases[0]['w'])==2
    assert [v(p+(i,)) for i in range(2,6)]==[12828428,12828428,14576492,18537320]
    assert v(p,(1,2),(1,3))-w==1748064 and v(p,(1,2),(1,3),(1,4))-w==5708892
    ac,bc=(2,4),(3,4)
    assert v(p,ac)==v(p,bc)==w==v(a)==v(b)
    assert v(p,ac,bc)-w==v(a,bc)-w==v(b+(5,))-w==3748064
    assert solve(d,p,req={ac},ban={ac}) is None and solve(d,p,ban={(1,i) for i in range(2,6)}) is None
    v((0,));v(b);v(b+(4,))
    for aa,bb,z,t,y in [(2,2,3,0,'A1'),(2,2,1,0,'A2n'),(2,3,-1,0,'A4'),(2,4,1,0,'A2k'),(2,4,-1,0,'A3'),(4,3,-1,0,'A0'),(2,2,0,0,'AT'),(2,2,1,1,'AT')]:
        assert label(aa,bb,2,3,2,z,t)==y
    r=rng('bounds')
    for i in range(129):
        w=r.normal(size=(3,4));g=r.normal(size=(3,4));x=r.normal(size=(8,3,4));a=r.uniform(size=(8,3))
        h=a*((x-g)*w).sum(2);dmax=h[0].sum()-h.sum(1).min();b1=(h[0]-h.min(0)).sum();b2=(abs(h[0])+(a*np.linalg.norm(w,axis=1)*np.linalg.norm(x-g,axis=2)).max(0)).sum()
        assert dmax<=b1+1e-12 and b1<=b2+1e-12
        u=r.normal();assert not (u>b1 and min(u-h[0].sum()+h.sum(1))<0)
    assert min([0,-1,-1])> -1-1
    assert min([[0,0],[-1,0],[0,-1]],key=sum) and np.array([[0,0],[-1,0],[0,-1]]).min(0).sum()==-2
    save('checks/six.json',cases)
def joint():
    doc=read(V7/'casebook/joint_362.json');p=np.array(doc['p']);d=dist(doc['x']);O.init()
    u,f,q=O.tailinfo(d,p);assert q.min()==doc['V']
    z=[]
    for mask in range(8):
        ban=[b for i,(a,b) in enumerate(doc['B']) if mask>>i&1];idx=~np.isin(u,ban);m=q[idx].min()
        w=O.trace_tail(d,p,u,f,np.flatnonzero(idx&(q==m)),True)
        assert all(O.length(d,a)==m for a in w)
        z.append(dict(ban=ban,v=m,change=m-doc['V'],w=w))
    assert z[-1]['change']==9706 and sum(t['change'] for t in z[:7])>=0
    save('checks/362.json',z);print('joint',[(a['change'],len(a['w'])) for a in z])
def historical():
    out=[];raw=[]
    for tag,expected in [('confirm',[[640,111,79,213,24,213],[640,253,158,200,25,4]]),('replica',[[340,75,29,115,12,109],[340,127,88,108,14,3]])]:
        src=V7/'run'/tag;old=tab(src/'detail_failure.csv').query("kind=='E1' and tier=='C1'")
        data=tab(src/'behavior.parquet').query("kind=='E1' and tier=='C1' and variant=='original' and view=='0'")
        xy=data.sample(frac=1,random_state=122).set_index(['i','k','side']).sort_index()
        assert xy.index.is_unique
        a,b=[xy.xs(z,level='side') for z in (0,1)];assert a.index.equals(b.index)
        f=a[['n','j','block','family','M','a','rpp','hit']].join(b[['M','a','rpp','hit','remote','rank_n','rank_j']],rsuffix='B')
        f['v7']=np.select([a.hit&b.hit,~a.hit,a.M<=b.M,b.third,b.M>=0],['correct','A_failed','wrong_direction','third','insufficient'],'tie')
        f['v8']=[label(z.a,z.aB,z.n,z.j,z.M,z.MB) for z in f.itertuples()]
        f['common']=f.hit.groupby(level=0).transform('all');f['phase']=tag
        raw.append(f.reset_index())
        for k,e in zip('LP',expected):
            g=f.xs(k,level='k');a0=old[old.k==k].set_index('type')
            count=[len(g)]
            for typ in ['A_failed','wrong_direction','insufficient','third','correct']:
                h=g[g.v7==typ];count.append(len(h));assert len(h)==a0.loc[typ,'n']
                assert abs((h.rpp+h.rppB).mean()/2-a0.loc[typ,'loss'])<1e-8
            assert count==e
            err=g[g.hit&~g.hitB]
            shares=[err.loc[err.v7==tt,'rppB'].sum()/err.rppB.sum() for tt in ['insufficient','third']]
            out.append(dict(tag=tag,k=k,counts=count,common=g.common.sum(),cost=shares,event=count[3]/len(err),tail=err.nlargest(max(1,int(np.ceil(len(err)*.05))),'rppB').rppB.sum()/err.rppB.sum()))
    print(out);table('checks/oldraw.parquet',pd.concat(raw));save('checks/history.json',out)
if __name__=='__main__':
    versions();six();historical();joint()
    from .net import init
    save('checks/gpu.json',init())
