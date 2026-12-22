"""Paths, identities, hashing, locks and atomic writes for the multiscale-field generation. Every path except OUT is a read-only input."""
import contextlib, fcntl, hashlib, json, os, shutil, sys, time
from pathlib import Path
import numpy as np

REPO = Path('/home/jubooz/landscape_signatures')
sys.path.insert(0, str(REPO / 'graph_pipeline/attention_lane'))
from biel_field import common as BFC   # read-only reuse: sha / digest / json helpers of the certified package

OUT = REPO / 'v2_data/biel_field_multiscale_20261018_r2'
CAMPAIGN2 = REPO / 'v2_data/biel_field_campaign2_20261016'
CACHE_ROOT = CAMPAIGN2 / 'cache'
FOLDS = CAMPAIGN2 / 'development_folds.npz'
PARTITION = Path('/media/jubooz/EXTERNAL_2/cloud_biel_full_20261005_bundle_copy/metadata/partition.parquet')   # verified bundle copy (its sha must equal the frozen data identity)
IMAGES = BFC.IMAGES                                                     # images ledger (captured_at); read once into a bound sidecar
MEASURED_VOCAB = BFC.MEASURED_VOCAB
FOOTPRINT = BFC.FOOTPRINT
HERE = Path(__file__).parent
REQUIRED_FILES = ('__init__.py', 'common.py', 'data.py', 'spatial.py', 'scores.py', 'prototypes.py', 'field.py', 'neighbours.py', 'reference.py', 'evaluate.py',
                  'query.py', 'synthetic.py', 'stages.py', 'relations.py', 'blocks.py', 'release.py')   # every module the stages execute (fail closed when one is missing)
REQUIRED_DEPENDENCIES = ('__init__.py', 'common.py', 'codes.py', 'targets.py', 'evaluate.py', 'calibration.py', 'model.py', 'train.py', 'readout.py')
ENTRY_SCRIPT = REPO / 'scripts/biel_field_ms_r2/biel_field_ms_r2.py'

sha_file, sha_array, digest, now, load_json, mem, logger = BFC.sha_file, BFC.sha_array, BFC.digest, BFC.now, BFC.load_json, BFC.mem, BFC.logger


def code_hashes():
    """The code that runs (review F4): EVERY .py file of this package, EVERY .py file of the read-only biel_field package (its evaluate module
    imports model / train / frozen ..., so the honest dependency closure is the whole package) and the CLI entry script. Fails closed when a
    required module or dependency is missing, so a stage can never bind an incomplete code identity."""
    missing = [n for n in REQUIRED_FILES if not (HERE / n).exists()] + [f'biel_field/{n}' for n in REQUIRED_DEPENDENCIES if not (BFC.HERE / n).exists()]
    if not ENTRY_SCRIPT.exists(): missing.append(str(ENTRY_SCRIPT))
    if missing: raise RuntimeError(f'code identity refused: required source files missing: {missing}')
    own = {p.name: sha_file(p) for p in sorted(HERE.glob('*.py'))}
    dep = {f'biel_field/{p.name}': sha_file(p) for p in sorted(BFC.HERE.glob('*.py'))}
    return dict(own, **dep, **{f'scripts/{ENTRY_SCRIPT.name}': sha_file(ENTRY_SCRIPT)})


def save_json(path, obj):
    """Atomic JSON write (tmp + fsync + rename)."""
    BFC.save_json(path, obj)


def save_npz(path, **arrays):
    """Atomic npz write: written to a temporary name in the same folder, fsynced, renamed."""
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
    """Atomic publication of a finished directory: the old one (if any) is moved aside first, then the new one renamed into place."""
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
