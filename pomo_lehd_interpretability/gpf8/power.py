"""Pre-lock operating characteristics. Cluster simulation resamples intact calibration blocks."""
from .base import *
from .primary import blocks
from .panels import PLANS
from .challenge import DESIGNS
from scipy.stats import norm
def prospective():
    p=R/'cal';effects=tab(p/'contributions.parquet');records=[];support=[];timing=[]
    prereg=tab(p/'bootstrap/main.csv')
    q=tab(p/'search.parquet')
    for k in 'LP':
        h=q[q.k==k];long=h[h.stage>=4].n.sum()/h.n.sum();assert long>.2
        support.append(dict(k=k,attempts=h.n.sum(),long=long))
    for t in ('confirm','replica'):
        for src in ('C','N'):
            b=blocks('cal',src)
            # Relative number of generator blocks, preserving the planned generator proportions.
            N=DESIGNS[t][0] if src=='C' else PLANS[t][0]
            families=b.groupby('family').indices;g=rng('prospective',t,src);count=np.zeros((10000,len(b)),int)
            for fam,ix in families.items():
                n=int(round(N*len(ix)/len(b)))
                if src=='C' and N==24 and fam=='mirror':n=4
                count[:,ix]=g.multinomial(n,np.full(len(ix),1/len(ix)),size=len(count))
            for (hyp,arm),r in effects.groupby(['hyp','arm']):
                if (hyp in (1,2,9,10))!=(src=='C'):continue
                blk=r.groupby('block')[['num','den']].sum().reindex(b.block,fill_value=0)
                samples=count@blk.to_numpy();mask=samples[:,1]>0;theta=samples[mask,0]/samples[mask,1]
                nonzero=r[r.num!=0].i.nunique();sd=theta.std(ddof=1)
                crit=norm.ppf(1-.05/12/(2 if src=='C' else 1));scale=DESIGNS[t][0]*DESIGNS[t][2]/(DESIGNS['cal'][0]*DESIGNS['cal'][2]) if src=='C' else np.prod(PLANS[t])/np.prod(PLANS['cal'])
                mde=(crit+norm.ppf(.8))*sd if sd>1e-12 else np.nan
                records.append(dict(tag=t,hyp=hyp,arm=arm,rep=10000,cal_roots=r.i.nunique(),cal_events=len(r),cal_nonzero=nonzero,forecast_nonzero=scale*nonzero,finite=mask.mean(),
                    se=sd,mde80=mde,degenerate=sd<1e-12,mode='resampled blocks; within block size held at calibration'))
    for p0 in sorted((Z/'logs/ok').glob('*_cal.json')):
        x=read(p0);timing.append(dict(stage=x['task'],seconds=x['wall'],attempts=x['attempt']))
    nbytes=sum(f.stat().st_size for f in p.rglob('*') if f.is_file())
    table('checks/power.csv',records)
    save('checks/forecast.json',dict(cap=72*3600,remaining=DEAD-time.time(),time=timing,coverage=support,stressed_runtime=sum(h['seconds'] for h in timing)*16,
        disk_used_cal=nbytes,upper_storage=nbytes*20,disclaimer='Conservative workload scenario, not a guaranteed bound. Zero-variance contrasts are not assigned an MDE of zero.'))
if __name__=='__main__':prospective()
