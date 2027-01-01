"""Public entry points for the two five-seed archives."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
RUNS = ROOT / 'runs'
SRC = ROOT / 'src'
sys.path.insert(0, str(SRC / 'm145'))
import shared
import diagnostics
import audit

shared.ROOT = audit.ROOT = diagnostics.ROOT = DATA
SEEDS = (42, 52, 62, 72, 82)
CFG = dict(stage='all', seeds=5, maps=5, wide=True, pair=False)
CONTRASTS = [('ELR','CE'), ('GCE','CE'), ('S','CE'), ('S','ELR'), ('S','GCE'),
             ('CE_early','CE_val5'), ('CE_matched','CE_val5'), ('S_early','S_val5'),
             ('S_val5','CE_val5'), ('S_early','CE_early'), ('S_early','CE_matched')]

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')

def require(ok, message):
    if not ok:
        raise ValueError(message)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def verify_sources():
    for tag in ('m145','m6'):
        opts = read(RUNS / f'{tag}_settings.json')
        for name, expected in opts['source'].items():
            folder = SRC / tag if name.endswith('.py') else DATA
            require(sha(folder / name)==expected, f'Changed input: {name}')
    if (ROOT/'manifest.json').exists():
        for f, h in read(ROOT/'manifest.json').items():
            require(sha(ROOT/f)==h, f'File differs from release: {f}')

def labels(ds, split='test'):
    return np.array(read(DATA / (ds+'.json'))[split]['label'],dtype=int)

def classification(y, prediction):
    p = np.asarray(prediction, dtype=int)
    n = int(y.max()) + 1
    require(y.shape == p.shape and p.min()>=0 and p.max()<n,'Prediction/label mismatch')
    counts = np.bincount(y,minlength=n) + np.bincount(p,minlength=n)
    hits = np.bincount(y[p==y],minlength=n)
    f = np.divide(2*hits,counts,out=np.zeros(n),where=counts>0)
    return float(f.mean()), float(np.mean(y==p))

def check_equal(a,b,where,tol=1e-10):
    if not np.allclose(a,b,atol=tol,rtol=0):
        raise ValueError(f'Values disagree: {where}')
