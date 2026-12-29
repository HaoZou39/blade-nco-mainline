"""One-time design, confirmation and independent replication admission."""
from .base import *
from .panels import PLANS
from .challenge import DESIGNS
from .intake import run as protocol
from .statistics import DRAWS
from .history import history
from scipy.stats import norm
def calibration():
    cp=tab(R/'cal/primary.csv')
    perf=[]
    for k in ['lines','resources','swap','geo','common','supplement']:
        f=[p for name in ['dev','cal'] for p in (R/name/k).glob('*.json.gz')]
        seconds=[];kb=0;bs=0;calls=0
        for p in f:
            z=read(p);seconds.append(z['wall']);kb=max(kb,z['peak_kb']);bs+=p.stat().st_size;calls+=sum(v for k,v in z['calls'].items() if k!='reuse')
        perf.append(dict(stage=k,n=len(f),mean=float(np.mean(seconds)),p95=float(np.quantile(seconds,.95)),max=max(seconds),peak_kb=kb,bytes=bs,oracles=calls))
    rates=[];mde=[]
    for tag in ['dev','cal']:
        a=read(R/tag/'swap_screen.json');rates.append(dict(tag=tag,roots=a['roots'],counts=a['counts'],tiers=a['tiers'],screen=a['screen']))
    for r in cp.itertuples():
        mde.append(dict(key=r.key,cal_sd=r.sd,unit=r.unit,approx_MDE_80pct=(norm.ppf(1-.05/16)+norm.ppf(.8))*r.sd*np.sqrt((20/32 if r.key in ['H1','H2','H3'] else 20/40))))
    return dict(performance=perf,screen=rates,detectable=mde,approximation='paired block calibration standard error times sqrt(Bcal/Bconfirm), conservative Bonferroni two-sided 5%, 80% power, assumed common block variance',disk=shutil.disk_usage(Z).free)
def lock():
    protocol()
    if (Z/'design_lock.json').exists():
        check('confirm');return
    for name in ['confirm','replica','ood']:assert not (R/name).exists()
    assert read('queue_status.json')['status']=='done' and read('challenge_lane/queue_status.json')['status']=='done'
    cfg=read(R/'dev/localize.json')
    assert all((R/'cal'/name).exists() for name in ['primary.csv','repair.parquet','probe_L.parquet','probe_P.parquet'])
    prior=read('checks/historical.json')
    for path,h in prior['inherited'].items():assert digest(path)==h,path
    prereq=[Z/'checks/math.json',Z/'checks/program.json',Z/'checks/gp.json',Z/'checks/historyB4.csv',Z/'intake.sha256',Z/'nominations.json',
            R/'dev/localize.json',R/'cal/primary.csv',Z/'independent_replay/cal.json',R/'cal/support.csv']
    costs=calibration()
    freeze('checks/calibration.json',costs)
    individual={
    'H1':'LEHD, within-block slope of Z_U minus mean same-root, same-side ordinary-never-required matched nodes under fixed k, pp per SD frozen G. Complete cases only. Also require raw Z_U positive slope.',
    'H2':'POMO, within-block slope of Z_B minus matched ordinary never-required short edges under fixed C, pp per SD of P single-start frozen GP. Complete cases only, require raw Z_B positive slope.',
    'H3':'LEHD risk of NN take in unique same-side B1 or B4, m>=2. Negative 100 times H x B1 risk interaction. M2 within generator-block centered OLS with immediate action demand, H, stage indicators and common additive geometric regressors as in statistics.h3raw. Positive means reduced discrimination. For cross-fit, require overall propensity overlap fraction >=50% in each of B1/B4. Report precise strata separately, limiting extrapolation. Other levels exploratory. OOD descriptive only. No frozen G when V1 donor families are unavailable.',
    'H4':'C1 E1. Mean A minus B raw margin in development SD minus M3 same-block matched neutral response, POMO/LEHD equally weighted at paired root. Require positive native response as well. Neither A-correct selection nor nearest classifier.',
    'H5':'C1 E1. Excess average first-action regret pp versus same-block assigned M1, both states and models equal. Conditional on achieved matching, not a controlled direct effect.',
    'H6':'C1 E1 cross-threshold geometry pairs. Mean high minus low (A minus B) standardized margin, models equal. Two-sided. Fixed all remaining coordinates, exact T and role prices. Treatment is a change of previously visited points, not an intervention on a single feature.',
    'H7':'C1 E1. Mean bidirectional standardized route transfer minus mean random, projection matched, equal-number other head / nonremote component and other-real delta transfers, models equal. Necessity on naturally correct pairs and above-control recovery required as separate evidence gates, no Level 5 from migration alone.',
    'H8':'C1 E1. Mean recipient regret increase pp under within-pair transmission along frozen development role-vs-ordinary contrast axis minus equal norm orthogonal random transmission, directions/models equal. Norm, off-axis preservation and ordinary controls audited separately; failure cannot be rescued by any other measure.'}
    spec=dict(protocol='GP_FUNCTIONAL_V7',timestamp=now(),start=START,deadline=DEAD,run='local, fixed 96 CPU workers, GPU index 1, 120 GiB free floor',seed=KEY,
        prior={str(p.relative_to(Z)):digest(p) for p in prereq},implementation={f.name:digest(f) for f in sorted(SRC.iterdir()) if f.suffix in ('.py','.sh')},
        source=read(V6/'locks/environment.json')['model'],cost='float64 Euclidean from float32 physical inputs, nearest integer at 1e6 per edge, include closure. TSPLIB46 uses original EUC_2D.',backend='CUDA FP32, TF32 off, inference batch 128 padded, ascending legal physical IDs, softmax then first max. Multi/TSPLIB separate.',
        primary=individual,stat='10000 paired multinomial resamples over all generating blocks per population. Recompute pooled paired means, within-block slopes and risk model. Percentile 95%, centered two-sided plus one bootstrap p, Holm 8 separately by phase. Positive required except H6. Confirmation and replication both required. Empirical zero variance cannot count as proof. At least 32 roots, 8 blocks and 0.50 support for main contrasts with 9900 finite draws. H3 additionally requires 50% common support after cross-fitting in each group. Complete pairs only, block FE invariant generator, no relabelling by results.',
        scope='C0, S1, E2, S2, M2/6/8, dose, OOD, orientation, HEUR, random net and trained alternatives all secondary. C1 primary because equality requires constructed geometry. No pooling C0 with C1 for primary tests.',
        gp='V1 main frozen P,L,P100,L100 and BQ. Nomination via 20 common 80%-block subsets per model, one per method, sign frozen. Nomination threshold held-out covariance >0.02 pp per SD.',
        pathways=cfg,training='dev exactly, disjoint calibration validation. Ridge alpha .025n floor 1, linear/logistic/MLP fixed. No probe admission gate. Covariances diagonal plus stride-8 submatrix. Random seed 191. Real donor independent dev, most similar correctly acting same duty type by frozen geometry, |m difference|<=12, dose 0.5. Oracle assisted.',
        natural='All roots full step and global constraints. U endpoint required at same-side entry or immediately pre-exhaustion. B same-side among first 100 full Euclidean edges, ever required and eventually lost. Joint constraints, 20 ordinary matched sets per root and type with replacement across draws. No support for insufficient pool. Attributions not additive across separate decompositions.',
        timing='B4 matches V6 same-side unique NN; B4any all distinct sides; B5 finite. B6 required target among NN and unvisited same-side partners in main set, B7 finite immediate restoration. Main precedence B8 B5 B4 B7 B6 B1 B2 B3. d-prime (hits+.5)/(N+1).',
        limits=dict(natural=PLANS,challenge=DESIGNS,random_order='By root id before model. Within block first t successful roots per category, matched M1 M3 via Hungarian costs over 13 prespecified inputs and same-family block. All eligible double geometry; maximum 40 transformations. No adaptive top-ups.',trials={'5':24,'8':18,'10':9,'12':4,'15':1},
                    per_block_common=[10,8,3],per_block_supplement=[4,3,1],per_block_repair=[15,10,4],multistart=6,near_nodes=600,near_pp=EPS),
        caveats='C0 artificial mirrored exchanges. C1 local nearest 1 for m5 or 2 for m>=8 around c,n,j protected. Short reversal edge in symmetric 10NN. Conditioned geometry must fix local top 4 full-neighbours for 0,c,n,j. M7 matched ordinary reversal computed from M1, not independent. M6 proximal, auxiliary only.',
        cal_sha=digest(Z/'checks/calibration.json'),draws=DRAWS)
    freeze('design_lock.json',spec)
    for a,name in [('confirm','confirm'),('replication','replica')]:
        freeze(a+'_lock.json',dict(design_sha=digest(Z/'design_lock.json'),tag=name,blocks=PLANS[name],challenge=DESIGNS[name],root_salt=KEY+'/'+name,ood=PLANS['ood'],timestamp=now()))
    print('Locked',digest(Z/'design_lock.json'),costs['detectable'])
if __name__=='__main__':lock()
