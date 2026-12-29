"""Paired descriptive replay of the four supplemental contrasts."""
from .base import *
from .companion import selected,reg,DESIGNS,output
from . import behavior as replay
from .statistics import Boot
from .exact import dist
from collections import defaultdict

def sample(t):
    for i in sorted(selected(t).i.unique()):
        rec=read(output(t,'swap',i));prior=read(output(t,'geo',i));z=read(output(t,'companion',i))
        assert z['pool']==rec['canonical']
        for k,a in z['cases'].items():
            g=rec['cases'][k]
            for typ,q in a['variants'].items():
                x=np.asarray(q.get('x',rec['x']),'f');l=np.asarray(q.get('l',rec['l']));d=dist(x)
                gp=q.get('gp',rec['gp']);opt=q.get('opt',prior['opt'])
                assert hash_arr(d)==q.get('digest',z['selection'])
                for side,obj in enumerate(q['pair']):
                    b=obj['edge'] or obj['role']
                    p=np.array(obj['p']);u=np.array(b['u']);n,j=g['n'],g['j']
                    assert sorted(p.tolist()+u.tolist())==list(range(100)) and b['best']==[[n],[j]][side]
                    assert b['price']*(2*side-1)>0
                    keys=dict(i=i,kind=k,variant=typ,side=side,block=rec['block'],family=rec['family'],tier='C1' if typ=='total' else typ,m=g['m'],c=g['c'],n=n,j=j,opt=opt,h=gp['h'],H=gp['H'],F=gp['F'],wait=min(obj['wait']),prefix=b['startcost'],V=b['V'],best=b['best'][0],home=int(p[0]))
                    keys.update({a:b[a] for a in ('T','T0','gamma','price','local','future','advantage')})
                    yield dict(key=keys,x=x,p=p,l=l,u=u,regret=np.array(b['cost'])-b['V'])
def run(t):
    check(t);reg();dst=R/t
    if (dst/'companion_behavior.parquet').exists():return
    meta=replay.init();data=defaultdict(list);results=[]
    for o in sample(t):data[o['key']['m']].append(o)
    for m,a in data.items():
        for k in 'PL':
            f=dst/'companion_forward'/f'{k}{m}.parquet'
            if not f.is_file():
                out=[]
                for offset in range(0,len(a),128):
                    for mode in (0,'reverse'):out.extend(replay.vector(k,a[offset:offset+128],mode))
                table(f,out)
            results.append(tab(f))
    b=pd.concat(results,ignore_index=True)
    b0=b[b.view=='0'].reset_index(drop=True);br=b[b.view=='reverse'].reset_index(drop=True)
    for key in ['i','kind','variant','side','k','a','reg','tour']:
        assert b0[key].equals(br[key]),key
    meta.update(rows=len(b0),margin_max=(b0.M-br.M).abs().max(),complete=True)
    replay.verify()
    b0['reverse_margin']=br.M
    table(dst/'companion_behavior.parquet',b0)
    save(dst/'companion_forward.json',meta)
    print(t,'forward + reverse',meta['rows'],meta['margin_max'],flush=True)
def summarize(t):
    d=R/t;boot=Boot(t,'explore_companion',DESIGNS[t][0])
    sel=selected(t).groupby('kind').i.nunique()
    b=tab(d/'companion_behavior.parquet');p=replay.pairs(b)
    original=tab(d/'pairs.parquet')
    base=original[(original.variant=='original')&(original.view=='0')&(original.tier=='C1')&original.kind.isin(['S1','E1'])]
    scales=read(R/'dev/localize.json')
    cols=['i','kind','k']
    def scores(q):
        v=q.copy();v['response']=v.delta/np.where(v.k=='P',scales['P_scale'],scales['L_scale'])
        v['disc']=v.takeA.astype(float)-v.takeB.astype(float)
        v['suffix']=50*(v.suffix_regretA+v.suffix_regretB)/v.opt
        return v
    p=scores(p);base=scores(base)
    table(d/'companion_pairs.parquet',p)
    rows=[]
    for (kind,typ),u in p.groupby(['kind','variant']):
        f=u.merge(base,on=cols,validate='one_to_one',suffixes=('','_0'))
        assert len(f)==len(u)
        if typ=='total':
            f['group']=np.select([f.H!=f.H_0,(f.H==1)&(f.H_0==1)],['cross','positive'],'both_zero')
            f['dh']=(f.h-f.h_0).abs();sign=np.sign(f.h-f.h_0)
            for z in ['response','disc','both','loss','reg','third','suffix','correct','flip','TA','TB','priceB','waitB','gammaB','advantageB']:
                f[z]=sign*(f[z].astype(float)-f[z+'_0'].astype(float))
            f['absT']=f.TB.abs();f['price_changed']=f.priceB!=0
            f['T_changed']=f.TB!=0
            table(d/('companion_geo_'+kind+'.parquet'),f)
            cols0=['response','disc','both','loss','reg','third','suffix','correct','flip','dh','TA','TB','priceB','waitB','gammaB','advantageB','absT','price_changed','T_changed']
        else:
            assert (f.aA==f.aA_0).all()
            f['group']='retained'
            cols0=['response','disc','both','loss','reg','third','suffix','correct','flip','hitA','hitB','takeB']
        for group,a in f.groupby('group'):
            for k in ['P','L','avg']:
                if k=='avg':w=a.groupby(['i','block'],as_index=False)[cols0].mean()
                else:w=a[a.k==k].copy()
                assert w.i.nunique()==len(w) and 2*len(w)==len(a)
                row=dict(kind=kind,typ=typ,band=group,k=k,n=len(w),blocks=w.block.nunique(),pool=sel[kind])
                for z in cols0:
                    if group=='both_zero':continue
                    unit='SD' if z=='response' else 'pp' if z in ['loss','suffix'] else 'step' if z=='waitB' else 'integer' if z in ['TA','TB','priceB','gammaB','advantageB','absT','reg'] else 'h' if z=='dh' else 'probability'
                    boot.mean('/'.join([kind,typ,group,k,z]),w,z,unit)
                    m=boot.results[-1]
                    row[z]=m['estimate'];row[z+'_lo']=m.get('low');row[z+'_hi']=m.get('high')
                rows.append(row)
    table(d/'detail_companion.csv',rows);boot.save()
    save(d/'companion_done.json',dict(t=t,at=now(),n=sel.to_dict(),rows=len(b),distinct=p.i.nunique(),views=len(b)*2,model=digest(__file__),original=digest(d/'primary.csv'),supplement=digest(Z/'supplement_scope.json')))
if __name__=='__main__':
    for t in sys.argv[1:]:
        run(t);summarize(t)
