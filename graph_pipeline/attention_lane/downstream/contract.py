"""Downstream instrument of the attention scene-graph campaign: input binding, receipts and shared constants.

Registration: v2/attention_downstream_registration_20260928.md. The upstream gallery generation is READ ONLY; every
downstream receipt pins its verification, selection, code, atom-dictionary and word-reference identities and a mismatch
refuses to run. Three statuses stay separate: engineering, empirical, human_validation.
"""
import hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path('/home/jubooz/landscape_signatures')
LANE = ROOT / 'graph_pipeline/attention_lane'
sys.path[:0] = [str(LANE), str(ROOT / 'graph_pipeline')]
CAMP = ROOT / 'graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign'
GALLERY = Path(os.environ.get('SG_DOWNSTREAM_INPUT', CAMP / 'mapped_directional_galleries_U4E8_20260928'))
OUT = Path(os.environ.get('SG_DOWNSTREAM_OUT', CAMP / 'downstream/gallery_U4E8_20260928'))
VERSION = 'sg_downstream_v1_20260928'
LAYERS = (6, 12, 18, 24)
PRIMARY_LAYERS = (12, 18)
SEEDS = (20260928, 20260929, 20260930)
G = 33
E0_KM, N0_KM = 2483, 1072          # release lattice origin (EPSG:2056 km)
ROLES = ('landscape', 'mixed', 'capture', 'weak', 'tunnel')
ROLE_NAMES = {'landscape-consistent': 'landscape', 'mixed': 'mixed', 'capture-consistent': 'capture',
              'weak or uncertain': 'weak', 'tunnel-associated': 'tunnel'}
BANDS = ('near', '30m_transition', 'far', 'unknown')
TIERS = ('metric', 'rough', 'order_only', 'no_depth')
HORIZON = ('above', 'below', 'straddles', 'unknown')
ORIENT = ('up', 'towards', 'sideways', 'down', 'mixed', 'unknown')
SCORES = Path('/media/jubooz/DISK_2/v2_sparse_atom_token_scores_20260925')
ELIGIBLE = ROOT / 'graph_pipeline/outputs_v2_vitl_exterior_mask_v1_20260925/eligible.npy'
DIRECTIONS = ROOT / 'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/direction_atlas_r1024/directions.parquet'
GEODATA = ROOT / 'graph_pipeline/outputs_v2_7b/geodata_enriched.parquet'
MUNI_KEY = ROOT / 'graph_pipeline/outputs_v2_7b/labes/muni_key.parquet'
LABES_MUNI = ROOT / 'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/external_evidence/labes_2020/municipal.parquet'
LABES_ITEMS = ROOT / 'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/external_evidence/labes_2020/item_labels.json'
PARTITION = ROOT / 'v2/partition/cells.parquet'
POPULATION_CAVEAT_GALLERY = ('directional-gallery conditional sample: q5/q95 pole observations of sixteen displayed directions, '
                     'filtered by the existing U<=4 & E>=8 & Swiss-domain rule (106 of 320); not a representative national '
                     'validation population')
POPULATION_CAVEAT_PILOT = ('paired-pilot validation population: 1,000 rows stratified by source x U x E x mask topology from the candidate population; primary analysis = the 648 U4E8-eligible rows; not a random sample of Switzerland')
POPULATION_CAVEAT = POPULATION_CAVEAT_PILOT if 'pilot_population' in str(GALLERY) else POPULATION_CAVEAT_GALLERY


def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def save_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + '.tmp'
    Path(tmp).write_text(json.dumps(data, indent=1, default=_json_default))
    os.replace(tmp, path)


def _json_default(x):
    if isinstance(x, (np.integer,)): return int(x)
    if isinstance(x, (np.floating,)): return None if not np.isfinite(x) else float(x)
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, (np.bool_,)): return bool(x)
    if isinstance(x, Path): return str(x)
    return str(x)


def downstream_code_hashes():
    here = Path(__file__).parent
    return {p.name: sha_file(p) for p in sorted(here.glob('*.py'))}


# ------------------------------------------------------------------------------------------------ input binding
def bind_input(root=GALLERY):
    """Read the upstream generation's identity; refuse legacy, incomplete or code-drifted generations."""
    from scene_graph_contract import SCHEMA, code_hashes
    root = Path(root)
    verify = json.loads((root / 'verify_complete.json').read_text())
    if not verify.get('complete') or verify.get('schema') != SCHEMA:
        raise ValueError('upstream generation is not a complete current-schema verification')
    if verify.get('code') != code_hashes():
        raise ValueError('upstream code has changed since verification; re-verify before downstream use')
    status = json.loads((root / 'run_status.json').read_text())
    selection = json.loads((root / 'selection_receipt.json').read_text())
    scope = json.loads((root / 'scope.json').read_text())
    ref = json.loads((root / 'reference/reference_complete.json').read_text())
    binding = dict(root=str(root), schema=SCHEMA, scope=scope.get('kind'), rule=scope.get('rule'),
                   production_complete=bool(verify.get('production_complete')),
                   verification_sha256=sha_file(root / 'verify_complete.json'),
                   verification_recorded_sha256=status.get('verification_sha256'),
                   selection_source_sha256=selection.get('source_sha256'),
                   candidates_sha256=selection.get('candidates_sha256'),
                   scope_sha256=sha_file(root / 'scope.json'),
                   upstream_code=verify['code'], rows_expected=verify['rows_expected'], rows_covered=verify['rows_covered'],
                   word_reference=dict(version=ref.get('version'), keys=ref.get('keys'), nodes=ref.get('nodes_root'),
                                       checkpoint_shas=ref.get('checkpoint_shas'), vocab=ref.get('vocab')),
                   population_caveat=POPULATION_CAVEAT)
    if binding['verification_sha256'] != binding['verification_recorded_sha256']:
        raise ValueError('verify_complete.json differs from the sha recorded at completion')
    return binding


def stems(root=GALLERY):
    root = Path(root)
    return sorted(p.name.removesuffix('.receipt.json') for p in (root / 'graphs').glob('*.receipt.json'))


def load_tables(root=GALLERY, names=('scenes', 'nodes', 'edges', 'atoms', 'relations'), city=None):
    """Concatenate the per-shard graph tables (row order = shard order; consumers must not depend on it). A generation
    assembled in the sparse part-atom format (scene_graph_assemble_fast) has no `atoms` table: its matrices are loaded
    as `part_atoms` = (index triples, activation CSR, overlap CSR, cell-count CSR) stacked over shards. `city` restricts
    every table to the candidates of that city (the `city` column of candidates.parquet)."""
    root = Path(root); out = {}; ss = stems(root); sparse_format = not (root / 'graphs' / f'{ss[0]}.atoms.parquet').exists() if ss else False
    cand = pd.read_parquet(root / 'candidates.parquet'); keep = None
    if city is not None:
        if 'city' not in cand.columns: raise ValueError('generation has no city column')
        cand = cand[cand.city == city].reset_index(drop=True); keep = set(cand.global_index.astype(int))
    for name in names:
        if name == 'atoms' and sparse_format: continue
        parts = []
        for s in ss:
            df = pd.read_parquet(root / 'graphs' / f'{s}.{name}.parquet')
            if keep is not None: df = df[df.global_index.isin(keep)]
            if len(df): parts.append(df)
        out[name] = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if sparse_format:
        sys.path.insert(0, str(LANE)); from scene_graph_assemble_fast import load_part_atoms
        from scipy import sparse as sp
        idxs, acts, ovs, cnts = [], [], [], []
        for s in ss:
            idx, act, ov, cnt = load_part_atoms(root / 'graphs' / f'{s}.part_atoms.npz')
            if keep is not None:
                m = np.array([g in keep for g in idx[:, 0]]); idx, act, ov, cnt = idx[m], act[m], ov[m], cnt[m]
            if len(idx): idxs.append(idx); acts.append(act); ovs.append(ov); cnts.append(cnt)
        out['part_atoms'] = (np.concatenate(idxs) if idxs else np.zeros((0, 3), np.int64), sp.vstack(acts).tocsr() if acts else None, sp.vstack(ovs).tocsr() if ovs else None, sp.vstack(cnts).tocsr() if cnts else None)
    out['candidates'] = cand
    return out


def load_store_arrays(root=GALLERY, keys=('labels', 'cell_depth', 'cell_valid', 'cls_part', 'pp', 'pp_sd')):
    """{global_index: {key: array}} from the extractor store (for finer-than-node diagnostics)."""
    root = Path(root); out = {}
    for s in stems(root):
        z = np.load(root / 'store' / f'{s}.npz')
        sc = pd.read_parquet(root / 'store' / f'{s}.sidecar.parquet')
        for _, r in sc.iterrows():
            if r.status != 'ok': continue
            ar = int(r.array_row)
            out[int(r.global_index)] = {k: np.asarray(z[k][ar]) for k in keys}
    return out


def atom_dictionary_identity(scenes):
    prov = json.loads(scenes.provenance_json.iloc[0])
    ids = {json.loads(p)['atom_inputs'] == prov['atom_inputs'] for p in scenes.provenance_json}
    if ids != {True}:
        raise ValueError('scenes disagree on the atom dictionary identity')
    return dict(atom_inputs=prov['atom_inputs'], vocabulary=prov.get('vocabulary'), upstream_code=prov.get('code'))


def receipt_base(binding, tables=None, extra=None):
    rec = dict(version=VERSION, schema_upstream=binding['schema'], written=time.strftime('%Y-%m-%dT%H:%M:%S'),
               input=binding, downstream_code=downstream_code_hashes(), seeds=list(SEEDS),
               population_caveat=POPULATION_CAVEAT)
    if tables is not None:
        rec['atom_dictionary'] = atom_dictionary_identity(tables['scenes'])
        rec['row_counts'] = {k: int(len(v)) for k, v in tables.items()}
    if extra: rec.update(extra)
    return rec


def receipt_current(path, binding, modules=None):
    """True when a completed receipt at `path` was written for this exact input and downstream code."""
    path = Path(path)
    if not path.exists(): return False
    rec = json.loads(path.read_text())
    producing = (lambda h: {k: v for k, v in h.items() if k in modules}) if modules else (lambda h: {k: v for k, v in h.items() if k not in ('run_downstream.py', 'tests_downstream.py')})   # a stage depends on its producing modules only
    return bool(rec.get('complete')) and rec.get('version') == VERSION and \
        rec.get('input', {}).get('verification_sha256') == binding['verification_sha256'] and \
        producing(rec.get('downstream_code', {})) == producing(downstream_code_hashes())


def blocks_km(x, y, size_km):
    """Block id on the release lattice for coordinates in metres (EPSG:2056)."""
    ix = np.floor((np.asarray(x, float) / 1000 - E0_KM) / size_km).astype(np.int64)
    iy = np.floor((np.asarray(y, float) / 1000 - N0_KM) / size_km).astype(np.int64)
    return (iy * 100000 + ix).astype(np.int64)


def capture_key(scenes):
    """Independent-capture badge of the eligibility registration: source x capture month x camera make/model."""
    return (scenes.source.astype(str) + '|' + scenes.capture_date.astype(str) + '|' +
            scenes.camera_make.fillna('?').astype(str) + '|' + scenes.camera_model.fillna('?').astype(str))


def capture_year(capture_date):
    """Year from 'YYYY-MM' or an epoch-millisecond string; NaN when neither."""
    out = []
    for v in capture_date:
        s = str(v)
        if len(s) >= 4 and s[:4].isdigit() and '-' in s: out.append(int(s[:4]))
        elif s.isdigit() and len(s) >= 12: out.append(int(time.gmtime(int(s) / 1000).tm_year))
        else: out.append(np.nan)
    return np.asarray(out, float)


def primary_mask(candidates, images):
    """Boolean mask over `images`: the primary analysis population (U4E8-eligible rows); all True when the generation has no such column."""
    if 'eligible_U4E8' in candidates.columns:
        e = candidates.set_index('global_index').eligible_U4E8.reindex(images).fillna(False).astype(bool).to_numpy(); return e
    return np.ones(len(images), bool)
