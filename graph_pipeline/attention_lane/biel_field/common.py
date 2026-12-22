"""Paths, hashes and receipts shared by every Biel-field stage. Every path below is an immutable, frozen input except OUT."""
import hashlib, json, os, time
from pathlib import Path
import numpy as np

REPO = Path('/home/jubooz/landscape_signatures')
RUN = REPO / 'v2_data/biel_full_local_20261013_r2'                       # the frozen completed v3 run (never written)
TOOLS, SOURCE = RUN / 'tools', RUN / 'source/place_model'                  # frozen reader / adapter code and the frozen v3 source
CKPT = RUN / 'fit/full_model.pt'; CKPT_SHA = 'fcb413cecbf4c929a00a567ba0d6865435e10dd2b36573109c631bdf4004c622'
BUNDLE = Path('/media/jubooz/EXTERNAL_1/cloud_biel_full_20261005/recovered_volume_20261011/first_fit_20261005/bundle')
PART_TARGETS = Path('/media/jubooz/EXTERNAL_1/cloud_biel_full_20261005/v3_part_targets_full')
FOOTPRINT = REPO / 'v2_data/biel_acquisition_20260930/footprint.json'
ACQUISITION = REPO / 'v2_data/biel_acquisition_20260930'
IMAGES = Path('/media/jubooz/EXTERNAL_1/cloud_biel_full_20261005/images/images.parquet')
CAPTIONS = REPO / 'v2_data/caption_campaign'
MEASURED_VOCAB = REPO / 'graph_pipeline/outputs_v2_vitl/region_terms'    # vocabulary.parquet + text_patch_matrix.npy (+ _meta.json), F17 sha-stamped
CORRESPONDENCE = Path('/media/jubooz/EXTERNAL_2/biel_native33/correspondence_20261012')
OUT = REPO / 'v2_data/biel_field_engineering_20261014'
PY = '/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python'
HERE = Path(__file__).parent
PY_FILES = ('__init__.py', 'common.py', 'frozen.py', 'contract.py', 'model.py', 'synthetic.py', 'train.py', 'evaluate.py', 'export.py', 'codes.py', 'readout.py', 'targets.py', 'calibration.py', 'guarded.py', 'stages_20261016.py')   # 2026-10-16: the new modules enter every binding


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''): h.update(block)
    return h.hexdigest()


def sha_array(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def digest(obj): return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()
def now(): return time.strftime('%Y-%m-%dT%H:%M:%S%z')
CACHE_FILES = ('__init__.py', 'common.py', 'frozen.py', 'contract.py', 'model.py', 'evaluate.py', 'targets.py', 'codes.py')   # the modules that PRODUCE a code cache (its binding); read-out code may change without invalidating a cache


def code_hashes(names=None): return {n: sha_file(HERE / n) for n in (names or PY_FILES) if (HERE / n).exists()}


def save_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w') as f: json.dump(obj, f, indent=1, default=str); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def load_json(path): return json.loads(Path(path).read_text())


def mem():
    s = Path('/proc/self/status').read_text(); g = lambda k: int(next(l.split()[1] for l in s.splitlines() if l.startswith(k))) / 1e6
    return dict(rss_gb=round(g('VmRSS:'), 2), anon_gb=round(g('RssAnon:'), 2))


def logger(tag):
    def log(m): print(f'[{tag} {time.strftime("%m-%d %H:%M:%S")}] {m}', flush=True)
    return log


class Receipt:
    """A stage receipt binds its inputs (hashes) and records completion; a stage with a matching complete receipt is skipped."""
    def __init__(self, out, stage): self.path = Path(out) / 'receipts' / f'{stage}.json'; self.stage = stage

    def complete(self, dependencies):
        if not self.path.exists(): return None
        r = load_json(self.path)
        return r if r.get('status') == 'complete' and r.get('dependencies') == dependencies else None

    def write(self, dependencies, status='complete', **fields):
        save_json(self.path, dict(stage=self.stage, status=status, dependencies=dependencies, written=now(), **fields))
