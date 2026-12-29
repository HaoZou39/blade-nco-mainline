"""Offline SHA-256 validation of the V7 release inside the research repository."""
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parent
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()
def check():
    p=root/'integrity_manifest.json'
    assert digest(p)==(root/'integrity_manifest.sha256').read_text().split()[0]
    doc=json.loads(p.read_text())
    for name,path in [('output',root),('code',root.parents[1]/'pomo_lehd_interpretability/gpf7')]:
        for rel,expected in doc[name].items():
            f=path/rel
            assert f.is_file() and digest(f)==expected,f
        print('verified',name,len(doc[name]))
    print(doc['status'],doc['asof'])
if __name__=='__main__':check()
