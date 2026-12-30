"""GP Functional V9. Only the V9 output directory is writable by this pipeline."""
import os, sys
from pathlib import Path

sys.dont_write_bytecode = True
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
SRC = Path(__file__).resolve().parent
ROOT = SRC.parents[1]
OUT = ROOT/'analysis_outputs/gp_functional_v9'
for name in ('MPLCONFIGDIR','NUMBA_CACHE_DIR','CUDA_CACHE_PATH'):
    os.environ[name] = str(OUT/'cache'/name)
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
