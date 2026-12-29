"""Portable and extended releases from existing state. No existing dataset, solver or weights are bundled."""
from .base import *
import tempfile,zipfile
from .diagnostics import PHASES
def put(z,name,content,compress=True):
    z.writestr(name,content,compress_type=zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED,compresslevel=4 if compress else None)
def primary():
    out=Z/'primary_data.zip';f=temp(out);readme='GP FUNCTIONAL V7\n\n解压后运行 python3 -B recompute.py。依赖 numpy、pandas、pyarrow。该包提供 H1 至 H8 所需原始列及完整自然坐标。详见研究材料包。\n'
    with zipfile.ZipFile(f,'w',allowZip64=True) as z:
        put(z,'操作说明.txt',readme.encode());put(z,'recompute.py',(Z/'recompute.py').read_bytes())
        for path in ['design_lock.json','replication_lock.json','confirm_lock.json','run/dev/localize.json']:
            put(z,path,(Z/path).read_bytes())
        for tag in ['confirm','replica']:
            root=R/tag
            for fn in ['primary.csv','swap_index.csv','meta.parquet','roots.parquet','matches.parquet','inputs.npz','support.csv','selection.csv']:
                put(z,f'run/{tag}/'+fn,(root/fn).read_bytes())
            for fn in ['steps','behavior','edits_L','edits_P']:
                v=tab(root/(fn+'.parquet'))
                if fn=='steps':
                    v=v[['i','k','j','m','c','a','nn','unique','nn_same','B1','B2','B3','B4','B5','B6','B7','B8','taken','r','opt','V','au','ab','other','rpp','wait','origin','nnlen','d2','rel','density','start','home','x','y','sx','sy','radius']]
                elif fn=='behavior':v=v[v.view=='0']
                else:
                    v=v[['i','kind','block','k','tier','side','m','opt','n','j','c','native_a','native_M','native_reg','swap_a','swap_M','random_M','same_projection_M','other_head_M','other_real_M','g_target_reg','g_equal_reg']]
                bf=io.BytesIO();v.to_parquet(bf,index=False,compression='zstd');put(z,f'run/{tag}/{fn}.parquet',bf.getvalue())
    f.replace(out)
    with tempfile.TemporaryDirectory() as folder:
        with zipfile.ZipFile(out) as z:z.extractall(folder)
        s=subprocess.check_output([sys.executable,'-B',str(Path(folder)/'recompute.py')],cwd=folder)
        assert b'16 estimates' in s and s==(Z/'independent_replay/portable.txt').read_bytes()
        print(out.name,out.stat().st_size,'independent extraction verified',flush=True)
def raw():
    out=Z/'research_data.zip';f=temp(out)
    with zipfile.ZipFile(f,'w',allowZip64=True) as z:
        files=[Z/'recompute.py',Z/'README.md',Z/'tsplib_rerun.parquet',R/'dev/localize.json',Z/'design_lock.json',Z/'confirm_lock.json',Z/'replication_lock.json']
        for tag in PHASES:
            r=R/tag
            for p in r.iterdir():
                if p.is_file() and (p.suffix in ['.parquet','.csv','.json'] or p.name in ('inputs.npz','features.npz','native_P.npz','native_L.npz','scale.npz','geo_features.npz','readouts_P.npz','readouts_L.npz','bridge_features.npz','donors.npz')):files.append(p)
            for direc in ['lines','resources','origin_v2','otherstart','match100','swap','geo','common','supplement','repair','scaleopt','companion']:files.extend((r/direc).glob('*.json.gz'))
        for v in sorted(files):
            z.write(v,v.relative_to(Z),compress_type=zipfile.ZIP_STORED if v.suffix=='.gz' else zipfile.ZIP_DEFLATED,compresslevel=2 if v.suffix!='.gz' else None)
    f.replace(out)
    with zipfile.ZipFile(out) as z:
        assert not z.testzip()
        for t in PHASES:assert f'run/{t}/posthoc_match100_stats.csv' in z.namelist()
    print(out.name,len(files),out.stat().st_size,'CRC OK',flush=True)
def reports():
    out=Z/'research_materials.zip';f=temp(out)
    with zipfile.ZipFile(f,'w',allowZip64=True) as z:
        files=[p for p in Z.iterdir() if p.is_file() and p.suffix in ['.txt','.md','.json','.html','.xlsx','.csv','.py','.sha256'] and not p.name.startswith('integrity_manifest')]
        for folder in ['docs','casebook','tables','checks','independent_replay']:
            files.extend(q for q in (Z/folder).rglob('*') if q.is_file() and '__pycache__' not in q.parts)
        files.extend([Z/'logs/repairs.jsonl',Z/'logs/origin_revision.json',R/'dev/localize.json'])
        for t in PHASES:files.extend(p for p in (R/t).glob('*.csv') if p.name not in ['views.csv','swap_index.csv','shared_index.csv'])
        for p in files:
            z.write(p,p.relative_to(Z),compress_type=zipfile.ZIP_DEFLATED,compresslevel=5)
        for p in sorted(SRC.iterdir()):
            if p.suffix in ('.py','.sh','.in'):z.write(p,p.relative_to(HOME),compress_type=zipfile.ZIP_DEFLATED)
        put(z,'校验清单.sha256',''.join(digest(p)+'  '+str(p.relative_to(Z))+'\n' for p in files).encode())
    f.replace(out)
    with zipfile.ZipFile(out) as z:assert not z.testzip()
    print(out.name,out.stat().st_size,'CRC OK',flush=True)
if __name__=='__main__':
    for s in sys.argv[1:]:dict(primary=primary,raw=raw,reports=reports)[s]()
