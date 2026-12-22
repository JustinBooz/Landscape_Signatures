"""Paths, identities, hashing and atomic writes of the Biel visual-relationship graph backend (2026-10-22).

Read-only inputs: the verified teacher bundle, the campaign-2 cache and the joint field's cell store, the finished descriptive C export, the
images ledger and the teacher assets. Every write goes to the workflow folder (WF) or the bulk folder (BULK) of this task; the completed
production root is never written."""
import hashlib, json, os, time
from pathlib import Path
import numpy as np

REPO = Path('/home/jubooz/landscape_signatures')
WF = REPO / 'v2_data/biel_visual_graph_tool_20261022'
BULK = Path('/media/jubooz/EXTERNAL_2/biel_visual_graph_20261022')
BUNDLE = Path('/media/jubooz/EXTERNAL_2/cloud_biel_full_20261005_bundle_copy')
EXPORT = Path('/media/jubooz/EXTERNAL_2/biel_joint_field_production_PLANNED/export/descriptive_campaign__C')
PRODUCTION = Path('/media/jubooz/EXTERNAL_2/biel_joint_field_production_PLANNED')
CACHE = REPO / 'v2_data/biel_field_campaign2_20261016/cache/prod_geo_detached'
CELL_STORE = Path('/media/jubooz/EXTERNAL_2/biel_joint_field_engineering_20261021/cells_q64')
IMAGES_ROOT = Path('/media/jubooz/EXTERNAL_1/cloud_biel_full_20261005/images')
IMAGES = IMAGES_ROOT / 'images.parquet'
SC_OUT = Path('/media/jubooz/EXTERNAL_2/biel_field_shared_campaign_production_20261020')   # the capture-time sidecar of the table (read-only)
FOOTPRINT = REPO / 'v2_data/biel_acquisition_20260930/footprint.json'
JF_RECIPE = REPO / 'config/biel_field_jf_recipe_20261021.json'
HERE = Path(__file__).parent
SCRIPTS = REPO / 'scripts/biel_visual_graph'
CONTRACTS = dict(analysis='bvg-analysis-v1', graph='bvg-graph-v1', retrieval='bvg-retrieval-v1', api='v1')
GRID, NCELL, CROP = 33, 1089, 518
OUTER_TEST_ROWS = 55321
EXPECTED = dict(jf_manifest='c8de8e09ca5b23827ce7c8a07068501073f18dad38fd4bd4c0961036643e42e2', pooled='9f8897612e12b8596a0210f2a6161f5176509828b6dca75e09eb5442f4ab1918',
                receipt='1b307a43269ce22814a928bdefb197393553be18548d5e9c6a6515974d6116a9', bundle_manifest='0ec91e55bb26acf7d7abe948b0b815f372ee59e9e5471591da75bb58756b864c',
                teacher_index='dd9a59f40329add7f2a93c2911e341b475dfc176de781d95ace623bd955852ab', cache_content='280b584ab4a9e0d4dcf44a5ebf8572222fc1816f1914394a9ce105722060bd07',
                rows='a2e0d54490a25ff4d9ef470dd11c163407fe093d3bf598eba205952ab5471cb9', cell_store='55bfc24eb854c14175d7cca02add980d79a27b637faf4097f1f538a3e0d977c4')


def sha_file(p, block=8 << 20):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(block), b''): h.update(b)
    return h.hexdigest()


def sha_bytes(b): return hashlib.sha256(b).hexdigest()
def sha_array(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def digest(obj): return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()
def now(): return time.strftime('%Y-%m-%dT%H:%M:%S%z')
def load_json(p): return json.loads(Path(p).read_text())


def save_json(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True); tmp = p.with_name(p.name + f'.tmp{os.getpid()}')
    with open(tmp, 'w') as f: json.dump(obj, f, indent=1, default=_default); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, p)


def _default(o):
    if isinstance(o, np.generic): return o.item()
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, Path): return str(o)
    raise TypeError(f'not serialisable: {type(o)}')


def save_npy(p, a):
    p = Path(p); tmp = p.with_name(p.name + f'.tmp{os.getpid()}.npy'); np.save(tmp, a); os.replace(tmp, p)


def code_hashes():
    """EVERY .py file of this package and of scripts/biel_visual_graph (the code that serves)."""
    own = {f'biel_visual_graph/{p.name}': sha_file(p) for p in sorted(HERE.glob('*.py'))}
    scr = {f'scripts/biel_visual_graph/{p.name}': sha_file(p) for p in sorted(SCRIPTS.glob('*.py'))} if SCRIPTS.exists() else {}
    return dict(own, **scr)


def footprint():
    fp = load_json(FOOTPRINT); hw = fp['width_m'] / 2; c = fp['center']
    return dict(e_min=c[0] - hw, n_min=c[1] - hw, e_max=c[0] + hw, n_max=c[1] + hw, width_m=fp['width_m'], center=c, crs='EPSG:2056')
