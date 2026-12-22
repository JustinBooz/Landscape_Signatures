"""Paths, identities, hashing, locks and atomic writes of the shared-geography / campaign-variation generation (2026-10-20).

Read-only reuse: the completed r3 multiscale package (biel_field_ms_r3) and the certified biel_field package are imported, never edited; their
source files are bound into this generation's code identity, so a change to any of them refuses every binding written here. Every path
except OUT (or the --out folder) is a read-only input."""
import contextlib, fcntl, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np

REPO = Path('/home/jubooz/landscape_signatures')
sys.path.insert(0, str(REPO / 'graph_pipeline/attention_lane'))
from biel_field import common as BFC                     # read-only: sha / digest / json helpers of the certified package
from biel_field_ms_r3 import common as R3C               # read-only: the r3 generation's paths and helpers

OUT = REPO / 'v2_data/biel_field_shared_campaign_20261020_r2'       # engineering generation of iteration 2 (iteration 1: ..._20261020, kept unchanged)
PRODUCTION_OUT = Path('/media/jubooz/EXTERNAL_2/biel_field_shared_campaign_production_20261020')   # planned; created only by a launched run
R3_OUT = Path('/media/jubooz/EXTERNAL_2/biel_field_multiscale_production_20261019_r3')              # the completed r3 baseline (read-only)
R3_LAUNCH = REPO / 'v2_data/biel_field_multiscale_launch_20261019_r3'
R3_RECIPE = REPO / 'config/biel_field_ms_recipe_20261019_r3.json'
CAMPAIGN2, CACHE_ROOT, FOLDS, PARTITION = R3C.CAMPAIGN2, R3C.CACHE_ROOT, R3C.FOLDS, R3C.PARTITION
IMAGES, MEASURED_VOCAB, FOOTPRINT = R3C.IMAGES, R3C.MEASURED_VOCAB, R3C.FOOTPRINT
HERE = Path(__file__).parent
R3_HERE = R3C.HERE
REQUIRED_FILES = ('__init__.py', 'common.py', 'data.py', 'overlap.py', 'scfield.py', 'fitting.py', 'laws.py', 'evaluate.py', 'stages.py', 'release.py', 'query.py', 'synthetic.py')
ENTRY_SCRIPT = REPO / 'scripts/biel_field_sc/biel_field_sc.py'

sha_file, sha_array, digest, now, load_json, mem, logger = BFC.sha_file, BFC.sha_array, BFC.digest, BFC.now, BFC.load_json, BFC.mem, BFC.logger


def code_hashes():
    """The code that runs: EVERY .py file of this package, of the read-only r3 package and of the read-only biel_field package, plus the CLI
    entry script. Fails closed when a required file is missing, so no stage can bind an incomplete identity."""
    missing = [n for n in REQUIRED_FILES if not (HERE / n).exists()] + [f'biel_field_ms_r3/{n}' for n in R3C.REQUIRED_FILES if not (R3_HERE / n).exists()]
    missing += [f'biel_field/{n}' for n in R3C.REQUIRED_DEPENDENCIES if not (BFC.HERE / n).exists()]
    if not ENTRY_SCRIPT.exists(): missing.append(str(ENTRY_SCRIPT))
    if missing: raise RuntimeError(f'code identity refused: required source files missing: {missing}')
    own = {p.name: sha_file(p) for p in sorted(HERE.glob('*.py'))}
    r3 = {f'biel_field_ms_r3/{p.name}': sha_file(p) for p in sorted(R3_HERE.glob('*.py'))}
    dep = {f'biel_field/{p.name}': sha_file(p) for p in sorted(BFC.HERE.glob('*.py'))}
    return dict(own, **r3, **dep, **{f'scripts/{ENTRY_SCRIPT.name}': sha_file(ENTRY_SCRIPT)})


def save_json(path, obj):
    """Atomic JSON write (tmp + fsync + rename)."""
    BFC.save_json(path, obj)


def save_npz(path, **arrays):
    """Atomic npz write: a temporary name in the same folder, fsynced, renamed."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name(path.name + '.tmp.npz')
    np.savez(tmp, **arrays)
    with open(tmp, 'rb') as f: os.fsync(f.fileno())
    os.replace(tmp, path)


def save_torch(path, obj):
    import torch
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name(path.name + '.tmp')
    torch.save(obj, tmp)
    with open(tmp, 'rb') as f: os.fsync(f.fileno())
    os.replace(tmp, path)


@contextlib.contextmanager
def owned(folder, name='run.lock'):
    """Exclusive ownership of a run folder (fcntl lock held for the whole stage); a second worker is refused, never queued."""
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True); f = (folder / name).open('w')
    try:
        try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError: raise SystemExit(f'another worker owns {folder} ({name})')
        f.write(f'{os.getpid()} {now()}\n'); f.flush(); yield f
    finally:
        try: fcntl.flock(f, fcntl.LOCK_UN)
        finally: f.close()


def publish_dir(tmp_dir, final_dir):
    """Atomic publication of a finished directory (an existing one is moved aside first, never deleted)."""
    tmp_dir, final_dir = Path(tmp_dir), Path(final_dir)
    if final_dir.exists():
        old = final_dir.with_name(final_dir.name + f'.superseded_{time.strftime("%Y%m%d%H%M%S")}'); os.replace(final_dir, old)
    os.replace(tmp_dir, final_dir)


def runtime():
    import torch
    return dict(torch=torch.__version__, numpy=np.__version__, deterministic=bool(torch.are_deterministic_algorithms_enabled()), cublas_workspace=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
                threads=torch.get_num_threads(), cuda=torch.cuda.is_available() and os.environ.get('CUDA_VISIBLE_DEVICES', '') != '')


def deterministic(seed):
    import torch, random
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8'); torch.use_deterministic_algorithms(True, warn_only=False); torch.backends.cudnn.benchmark = False
    random.seed(seed); np.random.seed(seed % (2 ** 32)); torch.manual_seed(seed)


def resolve(path):
    """A recipe path: absolute as given, otherwise relative to the repository."""
    p = Path(path); return p if p.is_absolute() else REPO / p
