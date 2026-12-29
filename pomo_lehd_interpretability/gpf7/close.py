from .tables import *
from . import intake
from .package_data import reports
from . import package_data
from collections import Counter
from zipfile import ZipFile
def audit():
    intake.run()
    status=read('protocol_status.json');lock=read('design_lock.json')
    for f in [Z/'design_lock.json',Z/'confirm_lock.json',Z/'replication_lock.json',Z/'nominations.json',Z/'checks/gp.json',Z/'checks/calibration.json',Z/'checks/historical.json']:
        assert digest(f)==f.with_suffix('.sha256').read_text().split()[0]
    for x in ['confirm','replication']:assert read(x+'_lock.json')['design_sha']==digest(Z/'design_lock.json')
    for p,h in lock['prior'].items():assert digest(Z/p)==h
    old=read('checks/historical.json')
    for p,h in old['inherited'].items():
        assert 'kul_v4' not in p.lower() and 'tsplib22' not in p.lower() and digest(p)==h,p
    for d,files in old['inventory'].items():
        for p,h in files.items():assert digest(Z.parent/d/p)==h
    patches=[json.loads(s) for s in (Z/'logs/repairs.jsonl').read_text().splitlines()]
    for name,h in lock['implementation'].items():
        for delta in patches:
            if delta['file']==name:assert h==delta['prior'];h=delta['new']
        assert digest(SRC/name)==h,name
    for doc in read('checks/additional_weights.json'):assert digest(doc['path'])==doc['sha']
    for q in ['','challenge_lane/']:
        f=read(q+'queue_status.json');assert f['status']=='done' and not f['remaining']
        for h in read(q+'failed_tasks.json'):
            if h['task']=='origin supplemental v1':
                assert h['resolved'] and read(h['log'])['new']==digest(SRC/'origin.py')
            else:assert h['task'] in f['completed']
    print('Locks, prior hashes and historical inventory passed.')
    extra=read('supplement_scope.json')
    assert extra['code']==digest(SRC/'companion.py')
    assert digest(Z/'supplement_scope.json')==(Z/'supplement_scope.sha256').read_text().split()[0]
    for path,h in extra['inputs'].items():assert digest(Z/path)==h,path
    allroots=set();idx=0;rows=[]
    for t in ['pilot','dev','cal',*PHASES]:
        a=meta(t);b=val(t,'swap_index.csv')
        for frame in (a,b):
            assert len(set(frame.canonical))==len(frame) and not allroots&set(frame.canonical)
            allroots.update(frame.canonical);idx+=len(frame)
        for label,z in [('natural',a),('swap',b)]:
            rows.append(dict(phase=t,panel=label,n=len(z),blocks=z.block.nunique(),duplicated=z.canonical.duplicated().sum()))
        if t not in PHASES:continue
        f=val(t,'primary.csv');assert list(f.key)==status['hypothesis']
        p=val(t,'selection.csv');r=val(t,'roots');assert len(r)==2*len(a)
        q=read(f'independent_replay/{t}.json');g=read(f'independent_replay/all_roles_{t}.json')
        assert q['pairs']==len(p) and q['P']['restored'] and q['L']['restored']
        assert g['natural']['states']==len(a)*198 and g['challenge']['role']==2*len(p)
        assert max(q['stat_error'].values())<1.e-6 and read(f'independent_replay/H3_{t}.json')['max_error']<1.e-4
        for name in ['lines','resources','origin_v2','match100','swap','geo','otherstart']:
            count=len(b) if name=='swap' else p.i.nunique() if name=='geo' else val(t,'multi.csv').i.nunique() if name=='otherstart' else len(a)
            assert len(list((R/t/name).glob('*.json.gz')))==count,(t,name,count)
        for f0 in ['detail_messages.csv','detail_fullcov.csv','detail_explicit.csv','detail_epochs.csv','detail_conditional.csv','detail_real_controls.csv','detail_ratios.csv','posthoc_support_stats.csv','posthoc_match100_stats.csv']:
            assert (R/t/f0).stat().st_size>1
        e=read(f'independent_replay/companion_{t}.json')
        assert e['decisions']==read(f'run/{t}/companion_forward.json')['rows']
        assert e['total']==len(val(t,'companion_knn'))==len(val(t,'companion85'))
        assert e['roots']==p[(p.tier=='C1')&p.kind.isin(['E1','S1'])].i.nunique()
    table('panel_identity.csv',rows)
    return dict(parts=8,chapters=18,tracks=6,primary=8,secondary=12,tables=24,answers=30,levels=6,core=7,end=True,lines=1504,
        unique_graphs=idx,overlap=0,received_files=len((Z/'intake.sha256').read_text().splitlines()),historical_hashes=len(old['inherited']),historical_inventories=len(old['inventory']),implementation=len(lock['implementation']),repairs=len(patches))
def coverage():
    req=tab('protocol_coverage.csv',dtype=str).fillna('')
    proof='docs/数学证明.md';report='研究报告.md';ans='docs/科学问题.md'
    maps=[(ans, '01 24'),('checks/historical.json checks/gp.json checks/historyB4.csv','03 10'),('run/pilot/native.json checks/additional_weights.json','01 23'),(proof,'02 05 06 07'),('checks/math.json checks/program.json','02'),('roots.parquet steps.parquet two.parquet origin.parquet alternatives.parquet posthoc_match100_stats.csv','04 05 06 07 08'),('Bclasses.csv discrimination.csv support.csv detail_near.csv detail_exclusive.csv secondary_stats.csv','09 10 11'),('selection.csv matches.parquet pairs.parquet behavior.parquet condition_audit.parquet detail_failure.csv long.parquet','12 13 14'),('detail_common.csv geomcontrast.parquet detail_geometry.csv detail_natural_d4.csv detail_epochs.csv','15 16 17'),('discovery.csv nominations.csv edges.parquet roots.parquet detail_bridge.csv detail_competitors.csv','03 04 06 18'),('probe_P.parquet probe_L.parquet detail_probe.csv detail_fullcov.csv detail_messages.csv detail_heads.csv detail_layer.csv detail_necessity.csv detail_real_controls.csv detail_repairs.csv','19 20 21 22'),('checks/calibration.json design_lock.json panel_identity.csv','01 23'),('design_lock.json secondary_hypotheses.csv','24'),('recompute.py independent_replay/portable.txt','24'),('scientific_conclusions.json','24'),('progress_summary.json queue_status.json resume_commands.md resource_usage.json failed_tasks.json','01'),('GP_FUNCTIONAL_V7.xlsx casebook/index.csv tables/index.csv','01 24'),(ans,'24')]
    s=read('protocol_status.json')
    refs=[];stage='';last=''
    for item in req.itertuples():
        sec=item.section
        m=re.match(r'^(\d{2}\.\d{2}) ',item.text)
        if m:stage=m[1]
        if stage[:2]!=sec:stage=sec
        source,sheets=maps[int(sec)] if sec else ('intake.sha256 protocol_full.txt','')
        if sec and 5<=int(sec)<=10:source=' '.join('run/confirm/'+p for p in source.split())
        if sec in ('07','08'):source+=' supplement_scope.json run/confirm/detail_companion.csv run/confirm/companion_physical_stats.csv'
        if sec=='16' and re.match(r'^\d\d ',item.text):sheets=item.text[:2]
        if sec=='17' and re.match(r'^\d+ ',item.text):stage='Q'+item.text.split()[0]
        if sec=='12' and re.match(r'^[HS]\d+ ',item.text):stage=item.text.split()[0]
        for p in source.split():assert (Z/p).is_file(),p
        refs.append(dict(part=item.part,line=item.line,section=sec,subsection=stage,requirement=item.text,materials=source,tables=sheets,annotation='材料索引，科学结论及支持边界以报告为准'))
    assert len(refs)==1504
    table('coverage_final.csv',refs)
    q=(Z/ans).read_text()
    assert len(re.findall(r'^## \d\d　',q,re.M))==30 and len(tab('secondary_hypotheses.csv'))==12
    for i in range(1,25):assert len(tab(f'tables/{i:02d}.csv'))>0
    entries=tab('casebook/index.csv');assert len(entries)>=20 and all((Z/'casebook'/p).is_file() for p in entries.file)
    f=load_workbook(Z/'GP_FUNCTIONAL_V7.xlsx',read_only=True);assert len(f.sheetnames)==25
    for i,sh in enumerate(f.worksheets[1:],1):
        assert sh.title.startswith(f'{i:02d}') and sh.max_row==len(tab(f'tables/{i:02d}.csv'))+4
    f.close()
    text=(Z/report).read_text()
    assert '<!--' not in text and '待填' not in text and '| H8' in text and '| S12' in text and '| L6' in text
    assert '<svg' in (Z/'研究报告.html').read_text()
    assert '16 estimates' in (Z/'independent_replay/portable.txt').read_text()
def rollup():
    items=[]
    for path in sorted((Z/'logs').glob('*.json')):
        d=read(path)
        if not isinstance(d,dict) or not d.get('stage') or 'seconds' not in d:continue
        items.append(dict(phase=d.get('tag'),stage=d['stage'],n=d.get('n'),new=d.get('new'),seconds=d.get('seconds'),mean=d.get('mean'),peak_kb=d.get('peak_kb'),errors=d.get('errors'),bytes=d.get('bytes'),**d.get('calls',{})))
    table('resource_stages.csv',items)
    resources=read('resource_usage.json')
    resources.update(final_utc=now(),elapsed_hours=(time.time()-START)/3600,disk_free=shutil.disk_usage(Z).free,registered_cpu_ceiling=96,formal_devices=read('run/confirm/native.json')['device'],calls_note='Per-stage logs count physical solver calls, DP tasks and on-disk reuses separately. Retries and additional independent checks are not in these counters.',stages=items)
    save('resource_usage.json',resources,pretty=True)
    for f in ['failed_tasks.json']:
        history=read(f)
        for x in history:x['resolved']=True
        if not any(t['task']=='origin supplemental v1' for t in history):history.append(dict(task='origin supplemental v1',resolved=True,log='logs/origin_revision.json',reason='current vertex incidence',rerun='all phases in origin_v2'))
        save(f,history,pretty=True)
    save('final_progress.json',dict(completed=now(),core=read('queue_status.json')['completed'],development=read('challenge_lane/queue_status.json')['completed'],
        postlock=['conditional', 'origin_v2','otherstart','diagnostics','bridge','real_controls','checkpoints','fullprobe','robust','certify','extend_match','recompute','casefiles','companion','companion_score','companion_check','tables','publish'],errors_open=0,remaining=[]),pretty=True)
def conclude():
    overview=audit()
    results=readall('primary.csv');passed=set.intersection(*[set(results.key[(results.phase==t)&results.supported]) for t in PHASES[:2]])
    assert passed=={'H1','H2','H3','H4','H7'}
    save('scientific_conclusions.json',dict(statistical_contrasts_passed_in_both=sorted(passed),unconfirmed=sorted(set(results.key)-passed),evidence=EVIDENCE,ood='descriptive only',
                h7='预登记平均迁移对比通过，不能推出职责选择性或否定其他几何用途。',
                h8='方向不稳定，未得到对等幅正交随机对照的选择性作用。',
                full_chain=False,causal_fraction_of_natural_gap=None,equivalence_claims=[]),pretty=True)
    coverage();rollup()
    overview.update(when=now(),main_lock=digest(Z/'design_lock.json'),intake=digest(Z/'intake.sha256'),casebook=len(tab('casebook/index.csv')),extra_joint_case=1,all_tsplib_tours=int(tab('tsplib_rerun.parquet').same_tour.sum()))
    save('final_protocol_check.json',overview,pretty=True)
    save('execution_status.json',dict(status='GP_FUNCTIONAL_V7_COMPLETE',wallclock_hours=(time.time()-START)/3600,local_deadline_utc='2027-01-01T03:26:06+00:00',ended_at=now(),data_phases=PHASES,tracks=list('ABCDEF'),tasks_remaining=[],protocol=overview,
         evidence_scope=['C1 端点为主，C0 镜像和 S1 单列。E1 长余程在设计内无命中。未放松条件或追加正式样本。','H6 识别已访问区域几何变化的条件作用。允许改变未来价格的联合操作与 C2 至 C4 为主检验后补充。','单个资源价格、对照匹配与 OOD 支持有限。POMO 多快照，LEHD 单检查点。','完整因果链未确立，科学判断另见 scientific_conclusions.json。']),pretty=True)
    print(overview,flush=True)
def seal():
    root=Z
    files={}
    for dirpath,dirnames,filenames in os.walk(root):
        loc=Path(dirpath)
        dirnames[:]=[k for k in dirnames if k not in ['cache','__pycache__','shards'] and not (loc==R/'confirm' and k=='origin')]
        for fn in sorted(filenames):
            f=loc/fn
            if fn.startswith('.') or fn.startswith('integrity_manifest') or f.suffix in ['.lck','.pyc']:continue
            files[str(f.relative_to(Z))]=digest(f)
    code={p.name:digest(p) for p in sorted(SRC.iterdir()) if p.is_file() and not p.name.startswith('.')}
    obj=dict(asof=now(),status=read('execution_status.json')['status'],output=files,code=code,excluded=['cache','shards','__pycache__','running lock files','superseded confirm/origin','integrity_manifest.*'])
    save('integrity_manifest.json',obj)
    write('integrity_manifest.sha256',digest(Z/'integrity_manifest.json')+'  integrity_manifest.json\n')
    for p in ('integrity_manifest.json','integrity_manifest.sha256'):(Z/p).chmod(0o444)
    print(len(files),'outputs,',len(code),'implementation files',flush=True)
if __name__=='__main__':
    for op in sys.argv[1:]:dict(conclude=conclude,seal=seal,reports=reports)[op]()
