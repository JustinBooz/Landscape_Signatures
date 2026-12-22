"""Paths, identities and helpers of the joint visual / geographic field engineering (2026-10-21).

Read-only reuse: the completed shared / campaign package (biel_field_sc, arm A), the r3 multiscale package (biel_field_ms_r3) and the
certified biel_field package are imported, never edited; every source file of them is bound into this package's code identity, so a change
to any of them refuses every binding written here. Every path except the --out folder of a stage is a read-only input."""
import sys
from pathlib import Path
import numpy as np

REPO = Path('/home/jubooz/landscape_signatures')
sys.path.insert(0, str(REPO / 'graph_pipeline/attention_lane'))
from biel_field_sc import common as SCC                  # read-only: arm A's paths, hashing, locks, atomic writes
from biel_field_ms_r3 import common as R3C
from biel_field import common as BFC

WF = REPO / 'v2_data/biel_joint_field_engineering_20261021'                                   # workflow root (Codex owns review_state / followup_monitor / reviews)
BULK = Path('/media/jubooz/EXTERNAL_2/biel_joint_field_engineering_20261021')                 # bulk engineering data (cell store, pilots)
SC_OUT = Path('/media/jubooz/EXTERNAL_2/biel_field_shared_campaign_production_20261020')      # arm A: the accepted production run (read-only)
SC_RECIPE = REPO / 'config/biel_field_sc_recipe_20261020.json'
SC_LAUNCH = REPO / 'v2_data/biel_field_shared_campaign_launch_20261020'
R3_OUT, FOOTPRINT, FOLDS, PARTITION, CACHE_ROOT = SCC.R3_OUT, SCC.FOOTPRINT, SCC.FOLDS, SCC.PARTITION, SCC.CACHE_ROOT
BUNDLE = Path('/media/jubooz/EXTERNAL_2/cloud_biel_full_20261005_bundle_copy')                # the verified teacher bundle copy (read-only)
OUTER_TEST_ROWS = 55321
HERE = Path(__file__).parent; SC_HERE = SCC.HERE; R3_HERE = R3C.HERE
SCRIPTS = REPO / 'scripts/biel_field_jf'

sha_file, sha_array, digest, now, load_json, mem, logger = SCC.sha_file, SCC.sha_array, SCC.digest, SCC.now, SCC.load_json, SCC.mem, SCC.logger
save_json, save_npz, save_torch, owned, publish_dir, runtime, deterministic, resolve = SCC.save_json, SCC.save_npz, SCC.save_torch, SCC.owned, SCC.publish_dir, SCC.runtime, SCC.deterministic, SCC.resolve
REQUIRED_FILES = ('__init__.py', 'common.py', 'contrast.py')


def code_hashes(required=REQUIRED_FILES):
    """EVERY .py file of this package, of arm A's package (whose own identity includes r3, biel_field and its entry script) and of this
    package's scripts folder. Fails closed when a required file is missing."""
    missing = [n for n in required if not (HERE / n).exists()]
    if missing: raise RuntimeError(f'code identity refused: required source files missing: {missing}')
    own = {f'biel_field_jf/{p.name}': sha_file(p) for p in sorted(HERE.glob('*.py'))}
    scripts = {f'scripts/biel_field_jf/{p.name}': sha_file(p) for p in sorted(SCRIPTS.glob('*.py'))} if SCRIPTS.exists() else {}
    sc = {(k if '/' in k else f'biel_field_sc/{k}'): v for k, v in SCC.code_hashes().items()}
    return dict(own, **scripts, **sc)


def quantiles(a, qs=(0.1, 0.5, 0.9)):
    a = np.asarray(a, np.float64); a = a[np.isfinite(a)]
    if not len(a): return None
    return dict(n=int(len(a)), mean=float(a.mean()), **{f'p{int(q * 100)}': float(np.quantile(a, q)) for q in qs})
