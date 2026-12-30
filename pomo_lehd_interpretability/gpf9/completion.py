"""Final input, receipt, stage and version accounting. No model inference."""
from .base import *
from .panels import ancestry,panel
from collections import Counter

def historical():
    p=V7/'tables/23.csv'
    assert sha(git(p.relative_to(ROOT)))==digest(p)
    original=pd.read_csv(p,float_precision='round_trip')
    results=[]
    for v in tab('audit/v7_recheck.csv').itertuples():
        mask=(original['面板']==dict(confirm='确认',replica='复验',ood='分布外')[v.phase])&(original['模型']==LABELS[v.k])
        g=original[mask].set_index('条件')
        for key in ('one','best8','best25','best100','mean100','bestD','worstD','meanD'):
            ref=g.loc[key,'完整 Gap pp']
            diff=getattr(v,key)-ref
            assert abs(diff)<=1e-8 and g.loc[key,'样本数']==v.n
            results.append(dict(k=v.k,phase=v.phase,field=key,recorded=ref,replayed=getattr(v,key),delta=diff))
    csv('audit/table23.csv',results)
    roots,_=panel()
    old,files=ancestry()
    overlap={key:int(roots[key].astype(str).isin(v).sum()) for key,v in old.items()}
    assert not any(overlap.values())
    save('audit/updated_identity.json',dict(sources=files,overlap=overlap,utc=now()))
    return max(abs(x['delta']) for x in results)

def ledger():
    m=tab('manifest.csv')
    summary=[]
    blocks=[]
    for p in sorted((OUT/'costs').glob('*/*/*.json')):
        r=read(p)
        assert r['complete'] and r['sha256']==digest(p.with_suffix('.npz'))
        blocks.append(r)
    for (phase,k),v in pd.DataFrame(blocks).groupby(['phase','k']):
        n=8*len(v)
        assert len(v)==PHASES[phase]*4 and len(v)==v.block.nunique()
        assert len(m[(m.k==k)&(m.phase==phase)])==n
        summary.append(dict(phase=phase,k=k,blocks=len(v),n=n,cells=800*n,
                            compute_seconds=v.seconds.sum(),tours_per_second=n*800/v.seconds.sum(),
                            peak_MB=v.gpu_peak.max()/1e6,near=v.near.sum(),ties=v.ties.sum()))
    csv('tables/execution.csv',summary)
    data=tab('tables/time_requests.csv.gz')
    timecounts=data.groupby(['phase','k','batch','method'])['round'].nunique()
    assert (timecounts==10).all() and len(timecounts)==164
    checks=read('audit/time_validation.json')
    events=[json.loads(l) for l in (OUT/'logs/events.jsonl').read_text().splitlines()]
    minutes={}
    for s in ['freeze','test','analyze','timing']:
        ts={r['state']:datetime.fromisoformat(r['utc']) for r in events if r['task']==s}
        minutes[s]=(ts['done']-ts['start']).total_seconds()/60
    start=(OUT/'PROTOCOL.md').stat().st_mtime
    current=read('execution_status.json')
    design=read('design_lock.json')
    diffs={p:sha for p,sha in design['code'].items() if digest(SRC/p)!=sha}
    assert not diffs,diffs
    report=dict(protocol=PROTOCOL,models=read('environment.json')['params'],locks={n:digest(OUT/(n+'_lock.json')) for n in ('design','fit','time')},
                version_at_freeze=design['code'],source=codes(),frozen_code_changed=diffs,
                git_head=design['local_head'],origin_protocol=REV,
                elapsed_minutes=(time.time()-start)/60,minutes=minutes,utc=now(),
                main_roots=1024,dev_roots=384,smoke_roots=32,matrices=len(m),cells=int(m.cells.sum()),
                measured_requests=len(data),measured_minutes=float(data.ms.sum()/60000),
                checks=checks,recorded_failures=[r for r in events if r['state']=='failure'],
                audit_recovery=['V7 compact OOD tables absent in Git, full local parquet verified',
                    'Supplemental CPU report refresh interrupted (exit 143), retried from existing results',
                    'Supplemental FP32 replay used npz path after hash/path field correction. All first splits reproduced.'],
                missing_dependencies=[],missing_blocks=[],unavailable_controls=['new panel true Gap (no opt)'],
                numerical_audit=read('audit/precision.json') if (OUT/'audit/precision.json').is_file() else None,
                timing_unmatched=tab('tables/time_controls.csv').query('phase!="dev9" and method=="matched" and within_5pct==False')[['k','phase','batch','time_delta_pct']].to_dict('records'),
                scientific_status='R replicated both. U=0. W simultaneous bounds incomplete due to zero-variance one-sided samples.',
                v7_archive='all 528 original pairs per solver verified. OOD public reduced metadata unavailable, full local data used.',
                history_pull='git pull --ff-only fetched cd0d22a, divergent main preserved')
    save('audit/ledger.json',report)
    return report
def main():
    print('Table 23 absolute error',historical())
    r=ledger()
    print('integrity',r['cells'],r['measured_requests'],r['minutes'])
if __name__=='__main__':
    main()
