"""Blind calibration and two prospective locks. Reporting templates are outside the analysis hash."""
from .base import *
from .panels import PLANS
from .challenge import DESIGNS
from .axes import N
def schedule(command,plan):
    from .schedule import pipeline
    if command=='lock':return ['formal freeze']
    if command=='expand':
        return ['primary cal','independent cal']+plan(['dev','cal'],'axes probes')+plan(['dev'],'diagnostics')+plan(['cal'],'general groups prior extended analysis secondary supplementary diagnostics stress verification')
    if command=='report':return ['report']
    tags=['confirm','replica','ood','novel']
    if command=='verify':return plan(tags,'verification')+['formal check']
    tasks=['formal check']
    # Both populations have identical software, estimands and sampling order. No outcomes gate later stages.
    for t in tags:
        tasks+=pipeline([t],plan,True)
        if t!='novel':tasks+=['primary '+t,'independent '+t]
        tasks+=plan([t],'axes probes groups prior extended general analysis secondary supplementary diagnostics stress verification')
    return tasks+['formal check','formal finish']
def hashes():
    return {p.name:digest(p) for p in sorted(SRC.iterdir()) if p.suffix in ('.py','.sh') and p.name not in ('report.py','book.py','archive.py','casebook.py')}
def deps():
    r=read(Z/'run_manifest.json');old={h:digest(HOME/h) for h in r['prior']}
    assert all(v==r['prior'][h][0] for h,v in old.items())
    for k in 'PL':assert digest(r['model'][k]['path'])==r['model'][k]['sha256']
    assert digest(r['backend']['binary'])==r['backend']['binary_hash']
    return old
def rate():
    data=[]
    for tag in ('pilot','dev','cal'):
        for p in sorted((Z/'logs/ok').glob('*_'+tag+'.json')):
            g=read(p);data.append(dict(name=g['task'],wall=g['wall'],start=g['started'],tries=g['attempt']))
    return data
def freeze_all():
    assert not any((R/t/'inputs.npz').exists() for t in ('confirm','replica','ood','novel'))
    check('cal');deps()
    if (Z/'replication_lock.json').is_file():return validate()
    from .power import prospective
    prospective()
    for x in ['six','program','362','gpu','history','replays']:assert (Z/f'checks/{x}.json').exists()
    assert (R/'cal/audit.json').is_file()
    prereg={};eps={};calstats={}
    for k in 'LP':
        err=tab(R/'cal'/f'numeric_{k}.parquet').err
        eps[k]=max(1e-6,5*np.quantile(err,.999))
        cfg=read(f'checks/config_cal_{k}.json')
        assert cfg['sd']>0 and cfg['cap']>0
        prereg[k]=cfg
        calstats[k]=dict(q999=float(err.quantile(.999)),error_max=float(err.max()))
    p=R/'cal'
    support=tab(p/'anchors.parquet').groupby(['k','role','stage']).agg(n=('i','size'),attempts=('attempts','sum'),paired=('main','sum')).reset_index()
    rates=rate();table('checks/timing.csv',rates);table('checks/calibration.csv',support)
    calc=tab(p/'bootstrap/mde.csv')
    c=tab(p/'swap_index.csv')
    scale=tab(p/'bootstrap/main.csv')
    tmp=digest(Z/'PROTOCOL.md')
    cal={str(q.relative_to(Z)):digest(q) for q in [p/'audit.json',p/'bootstrap/mde.csv',p/'anchors.parquet',p/'bootstrap/main.csv',p/'pairs.parquet',Z/'checks/calibration.csv',Z/'checks/timing.csv',Z/'checks/power.csv',Z/'checks/forecast.json',*sorted((R/'dev').glob('site_*.npz'))]}
    cfg=dict(version=KEY,source=digest(Z/'run_manifest.json'),protocol=tmp,epoch=now(),deadline_utc=DEAD,code=hashes(),calibration=cal,epsilon=eps,numeric=calstats,
        hypotheses='PROTOCOL.md sections 05,09,10,15 unchanged. One-sided joint intersection union, least favorable p, no gate across phases, Holm 12 separately. A accuracy A(edited)-A(native)+.02. Cross-population contrasts exploratory.',
        boot='10000 within-family paired generation block draws on full blocks. 95% percentile, centered p with +1 and 1e-13 comparisons. H01,02,09,10 two-sided. Others one-sided. Degenerate variance p=1 for adjustment. 12 blocks, 80 positive-support roots, 30 positive-cost roots, 95% nonzero denominators. <30 nonzero roots or <8 blocks for paired effects limited. Negative or insufficient evidence not proof of absence.',
        plans=PLANS,artificial=DESIGNS,axes=N,site=prereg,backend='one RTX4090, FP32 no TF32 Greedy, start=0, batch128 valid IDs sorted. Real diagnoses batch1. No weight updates.',
        controls='V7 heads [4,3] and LEHD D5 after residual before FF. lambda 1.5 capped with paired controls at calibration q99 ratio, flatten uncapped. Ordinary M1 and neutral M3 from dev only, same stage; nearest controls, no score selection. Max 3 primary per donor root within population and block. H07 ordinary recipients in same generation block via task matching. Geometric SMD and q99 activation are audits, not selection on receiver response.',
        natural='All B5 including zero loss. Only unique j, n/j same side and j among nearest five in C, single swap C1, protected radius 1 if m5 else 2, earliest successful slot. Both signs and restoration finite. All eligible states up to 32 minimal +16 stratified by distance/side, exhaustive m5-8; guided and shuffle 12 each and 10% of capped 120 nominal pre-reject pool secondary. C0 separate. All stages covered, >=20% reserved m>=20. S1 B7 pi=1 for m<=12 otherwise .12, M1 B3 excluding B7 pi=.32/.11. Signature audit. Complementary budgets fixed by module and deterministic IDs.',
        budget=dict(local=DEAD-START,core_count=CPU,available=DEAD-time.time(),working_space='tmpfs reserve >=20%, repository minimum 900 GiB remaining (pre-existing low parent free ratio)',attempts='2 retries, progressive, no effect stops',modalities=['A','B','C','D','E']))
    freeze('design_lock.json',cfg)
    for tag,lock in [('confirm','confirm'),('replica','replication')]:
        f=R/tag
        freeze(lock+'_lock.json',dict(phase=tag,code=cfg['code'],protocol=tmp,design=digest(Z/'design_lock.json'),natural=PLANS[tag],challenge=DESIGNS[tag],geometry=N[tag],seed=KEY+'/'+tag,freeze_utc=cfg['epoch'],blind=True,decision='all stages, no outcome adaptation'))
    validate()
def validate():
    check('confirm');deps();cfg=read('design_lock.json')
    assert cfg['protocol']==digest(Z/'PROTOCOL.md')
    old=cfg['code']
    for p in sorted((Z/'changes').glob('*.json')) if (Z/'changes').exists() else []:
        assert digest(p)==p.with_suffix('.sha256').read_text().split()[0]
        h=read(p);assert h['before']==old;old=h['after']
    assert old==hashes(),set(old.items())^set(hashes().items())
    for name,q in cfg['calibration'].items():assert digest(Z/name)==q
    for k in ('confirm','replication'):assert read(k+'_lock.json')['design']==digest(Z/'design_lock.json')
def finish():
    validate()
    from .net import init
    assert init()['params']==read('checks/gpu.json')['params']
    history=[tab(V6/'checks/ancestry.parquet',columns=['canonical'])]
    seen=set(history[0].canonical)
    for p in (V6/'run',V7/'run'):
        for h in ['*/views.csv','*/swap_index.csv']:
            for x in p.glob(h):seen.update(tab(x).canonical)
    counts=[]
    for h in ['pilot','dev','cal','confirm','replica','ood','novel']:
        for item in ('views','swap_index','axes_index'):
            p=R/h/(item+'.csv')
            if not p.is_file():continue
            a=tab(p);values=set(a.canonical);assert len(values)==len(a) and not (values&seen)
            seen.update(values);counts.append(dict(tag=h,pool=item,n=len(values),total=len(seen)))
    table('checks/lineage.csv',counts)
    save('checks/finished.json',dict(utc=now(),wall=time.time()-START,free_gib=shutil.disk_usage(Z).free/2**30,checks=counts,files=hashes()))
if __name__=='__main__':
    {'freeze':freeze_all,'check':validate,'finish':finish}[sys.argv[1]]()
