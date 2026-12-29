"""GP_FUNCTIONAL_V7. Run from repository root with python -B -m."""
import os,sys
from pathlib import Path
S=Path(__file__).resolve().parent
Z=S.parents[1]/'analysis_outputs'/'gp_functional_v7'
os.environ['NUMBA_CACHE_DIR']=str(Z/'cache/numba')
os.environ['PYTHONDONTWRITEBYTECODE']='1'
sys.dont_write_bytecode=True
def guard(event,args):
    if event!='open':return
    p,_,flags=args
    if isinstance(p,(str,bytes,os.PathLike)):
        x=os.fsdecode(p).lower().replace('-','_')
        if any(k in x for k in ('tsplib22','tsplib_22','kul_v4','kulv4')):raise PermissionError('sealed '+x)
        if flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC):
            if ('analysis_outputs/' in x and 'analysis_outputs/gp_functional_v7/' not in x) or x.endswith(('.pt','.pth','.ckpt')):raise PermissionError('historical data '+x)
sys.addaudithook(guard)
