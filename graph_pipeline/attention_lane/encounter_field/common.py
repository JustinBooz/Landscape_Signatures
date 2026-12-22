"""Encounter field: predict an independently recorded encounter of a setting from one capture of it (design brief
v2/predictive_landscape_representation_design_brief_20261025.md, engineering handoff v2/predictive_landscape_engineering_handoff_20261025.md).

This package is separate from the completed Biel pipelines. It reads their frozen stores read-only (the verified teacher bundle, the
production capture-time / view sidecars, the images ledger, the correspondence check) and reuses the registered band measurement operator
of biel_field.targets. Paths, identity digests, atomic writes, locks, the code identity and the artefact-verifying Binding live here (r2: a
complete marker binds the required artefacts' digests and shapes; `complete()` re-verifies them, so a missing or changed artefact fails closed)."""
import contextlib, fcntl, hashlib, json, os, time
from pathlib import Path
import numpy as np

REPO = Path('/home/jubooz/landscape_signatures'); HERE = Path(__file__).resolve().parent; LANE = HERE.parent
ENG = REPO / 'v2_data/predictive_landscape_engineering_20261025'
BULK = Path('/media/jubooz/EXTERNAL_2/predictive_landscape_20261025')
BUNDLE = Path('/media/jubooz/EXTERNAL_2/cloud_biel_full_20261005_bundle_copy')
SC_INPUTS = Path('/media/jubooz/EXTERNAL_2/biel_joint_field_production_PLANNED/inputs')
IMAGES = Path('/media/jubooz/EXTERNAL_1/cloud_biel_full_20261005/images/images.parquet')
CORRESPONDENCE = Path('/media/jubooz/EXTERNAL_2/biel_native33/correspondence_20261012')
ACQ = REPO / 'v2_data/biel_acquisition_20260930'
BUNDLE_INDEX = Path('/media/jubooz/EXTERNAL_2/biel_visual_graph_20261022/bundle_index.npz')
GRID, CROP, D_FEAT = 33, 518, 1024
PROVIDERS = ('apple', 'commons', 'flickr', 'google', 'mapillary')
REQUIRED_FILES = ('__init__.py', 'common.py', 'manifest.py', 'features.py', 'model.py', 'arms.py', 'metrics.py', 'fit.py', 'evaluate.py', 'stages.py', 'synthetic.py', 'qualify_geometry.py')
ENTRY = REPO / 'scripts/encounter_field/run_encounter_field.py'


def now(): return time.strftime('%Y-%m-%dT%H:%M:%S%z')


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''): h.update(b)
    return h.hexdigest()


def sha_bytes(b): return hashlib.sha256(b).hexdigest()
def sha_array(a): return sha_bytes(np.ascontiguousarray(a).tobytes())
def digest(obj): return sha_bytes(json.dumps(obj, sort_keys=True, default=str).encode())


def code_hashes():
    missing = [n for n in REQUIRED_FILES if not (HERE / n).exists()] + ([] if ENTRY.exists() else [str(ENTRY)])
    if missing: raise RuntimeError(f'code identity refused: missing {missing}')
    own = {p.name: sha_file(p) for p in sorted(HERE.glob('*.py'))}
    deps = {'biel_field/targets.py': LANE / 'biel_field/targets.py', 'biel_field/evaluate.py': LANE / 'biel_field/evaluate.py', 'biel_visual_graph/archive.py': LANE / 'biel_visual_graph/archive.py', 'biel_visual_graph/common.py': LANE / 'biel_visual_graph/common.py', 'place_model/eval2/correspondence.py': LANE / 'place_model/eval2/correspondence.py'}
    gone = [k for k, p in deps.items() if not p.exists()]
    if gone: raise RuntimeError(f'code identity refused: reused dependencies missing: {gone}')
    return dict(own, **{k: sha_file(p) for k, p in deps.items()}, **{f'scripts/{ENTRY.name}': sha_file(ENTRY)})


def save_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name(path.name + f'.tmp{os.getpid()}')
    with open(tmp, 'w') as f: f.write(json.dumps(obj, indent=1, allow_nan=False, default=_json_default)); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def _json_default(o):
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, Path): return str(o)
    raise TypeError(f'not JSON serialisable: {type(o).__name__}')


def load_json(path): return json.loads(Path(path).read_text())


def save_npz(path, **arrays):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name(path.name + f'.tmp{os.getpid()}.npz')
    np.savez(tmp, **arrays)
    with open(tmp, 'rb') as f: os.fsync(f.fileno())
    os.replace(tmp, path)


def save_torch(path, obj):
    import torch
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name(path.name + f'.tmp{os.getpid()}')
    torch.save(obj, tmp)
    with open(tmp, 'rb') as f: os.fsync(f.fileno())
    os.replace(tmp, path)


@contextlib.contextmanager
def owned(folder, name='run.lock'):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True); f = (folder / name).open('w')
    try:
        try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError: raise SystemExit(f'another worker owns {folder} ({name})')
        f.write(f'{os.getpid()} {now()}\n'); f.flush(); yield f
    finally:
        try: fcntl.flock(f, fcntl.LOCK_UN)
        finally: f.close()


def deterministic(seed):
    import random, torch
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8'); torch.use_deterministic_algorithms(True, warn_only=False); torch.backends.cudnn.benchmark = False
    random.seed(seed); np.random.seed(seed % (2 ** 32)); torch.manual_seed(seed)


def runtime():
    import torch
    return dict(torch=torch.__version__, numpy=np.__version__, threads=torch.get_num_threads(), deterministic=bool(torch.are_deterministic_algorithms_enabled()), cuda_visible=os.environ.get('CUDA_VISIBLE_DEVICES'), cuda_available=bool(torch.cuda.is_available()))


def file_identity(p):
    """sha256 plus, for npz files, the array shapes / dtypes (so a same-size corruption and a shape change are both caught)."""
    p = Path(p); rec = dict(sha256=sha_file(p), bytes=p.stat().st_size)
    if p.suffix == '.npz':
        with np.load(p, allow_pickle=False) as z: rec['arrays'] = {k: dict(shape=list(z[k].shape), dtype=str(z[k].dtype)) for k in z.files}
    return rec


class Binding:
    """A stage folder is bound to one digest. `check()` refuses a folder bound to another digest. `mark_complete(artifacts)` records the identity of
    every required artefact; `complete()` is True only when the marker exists AND every recorded artefact is present with the recorded identity."""
    def __init__(self, folder, digest_value, record):
        self.folder, self.digest, self.record = Path(folder), digest_value, record

    def check(self, write=True):
        p = self.folder / 'binding.json'
        if p.exists():
            old = load_json(p)
            if old['digest'] != self.digest: raise RuntimeError(f'binding refused: {self.folder} is bound to {old["digest"][:12]}, this run is {self.digest[:12]}; use a new output root or restore the inputs')
        elif write: save_json(p, dict(digest=self.digest, record=self.record, written=now()))
        else: raise RuntimeError(f'{self.folder} is not bound (stage never ran)')
        return self

    def complete(self, strict=True):
        p = self.folder / 'COMPLETE.json'
        if not p.exists(): return False
        m = load_json(p)
        if m.get('digest') != self.digest: raise RuntimeError(f'complete marker of {self.folder} belongs to another binding')
        for rel, ident in m.get('artifacts', {}).items():
            q = self.folder / rel
            if not q.exists(): raise RuntimeError(f'incomplete artefact: {q} is missing although {self.folder} is marked complete; delete the stage folder to redo it')
            cur = file_identity(q)
            if cur['sha256'] != ident['sha256'] or cur.get('arrays') != ident.get('arrays'): raise RuntimeError(f'artefact {q} differs from the identity recorded at completion: refused')
        return True

    def mark_complete(self, artifacts=(), extra=None):
        arts = {rel: file_identity(self.folder / rel) for rel in artifacts}; save_json(self.folder / 'COMPLETE.json', dict(digest=self.digest, at=now(), artifacts=arts, **(extra or {})))
