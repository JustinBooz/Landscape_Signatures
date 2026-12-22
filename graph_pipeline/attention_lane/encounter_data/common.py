"""Shared paths, identities and atomic I/O of the data-preparation package (v2/predictive_landscape_data_preparation_20261026.md).

Separate from the accepted encounter_field package (r4), which is never modified here. Every stage binds the recipe digest, the input identities
it consumed and the code identity of this package into its receipt; outputs are written atomically; nothing downloads, fits or deploys."""
import hashlib, json, os, re, time, fcntl
from contextlib import contextmanager
from pathlib import Path
import numpy as np

REPO = Path('/home/jubooz/landscape_signatures'); HERE = Path(__file__).resolve().parent; LANE = HERE.parent
WORK = REPO / 'v2_data/predictive_landscape_data_20261026'; BULK = Path('/media/jubooz/EXTERNAL_2/predictive_landscape_data_20261026')
ACQ = REPO / 'v2_data/biel_acquisition_20260930'; CROPS_ROOT = Path('/media/jubooz/Data_1/biel_acquisition_20260930')
R4 = Path('/media/jubooz/EXTERNAL_2/predictive_landscape_20261025/r4/manifest'); CORRESPONDENCE = Path('/media/jubooz/EXTERNAL_2/biel_native33/correspondence_20261012')
IMAGES = Path('/media/jubooz/EXTERNAL_1/cloud_biel_full_20261005/images/images.parquet'); BUNDLE = Path('/media/jubooz/EXTERNAL_2/cloud_biel_full_20261005_bundle_copy')
DATASET = 'apple_later_20261026'; GRID = 33; CROP = 518; N = GRID * GRID
REQUIRED_FILES = ('__init__.py', 'common.py', 'inventory.py', 'camera.py', 'effective.py', 'teacher.py', 'qualify.py', 'cohorts.py', 'later_features.py')
CODE = dict(inventory=['encounter_data/common.py', 'encounter_data/inventory.py', 'scripts/cloud/biel/pixels.py'], camera=['encounter_data/common.py', 'encounter_data/camera.py', 'encounter_data/effective.py', 'encounter_data/inventory.py', 'gravity_inventory.py', 'scripts/encounter_data/feature_produce.py', 'scripts/cloud/biel/pixels.py'],
            teacher=['encounter_data/common.py', 'encounter_data/teacher.py', 'scripts/encounter_data/teacher_driver.py', 'scripts/biel_visual_graph/teacher_local.py', 'scripts/cloud/biel/teacher_engine.py', 'scripts/cloud/biel/teacher_batches.py', 'scripts/cloud/biel/teacher_core.py', 'scripts/cloud/biel/pixels.py', 'scripts/cloud/biel/common.py'],
            qualify=['encounter_data/common.py', 'encounter_data/qualify.py', 'encounter_data/camera.py', 'encounter_data/effective.py', 'encounter_data/later_features.py', 'place_model/eval2/correspondence.py', 'scripts/cloud/biel/pixels.py', 'scripts/encounter_data/feature_produce.py', 'gravity_inventory.py'], cohorts=['encounter_data/common.py', 'encounter_data/cohorts.py', 'encounter_data/later_features.py', 'encounter_field/features.py', 'encounter_field/arms.py', 'encounter_field/manifest.py', 'encounter_field/stages.py'])


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(16 << 20), b''): h.update(b)
    return h.hexdigest()


def sha_bytes(b): return hashlib.sha256(b).hexdigest()
def sha_array(a): a = np.ascontiguousarray(a); return hashlib.sha256(a.tobytes()).hexdigest()
def digest(obj): return sha_bytes(json.dumps(obj, sort_keys=True, default=str).encode())
def now(): return time.strftime('%Y-%m-%dT%H:%M:%S%z')
def observation_id(image_uid): return sha_bytes(f'{DATASET}|{image_uid}'.encode())


def code_paths():
    """Every file the package may bind: its own modules and the reused sources (by stable key)."""
    own = {f'encounter_data/{p.name}': p for p in sorted(HERE.glob('*.py'))}
    deps = {'scripts/encounter_data/run_encounter_data.py': REPO / 'scripts/encounter_data/run_encounter_data.py', 'scripts/encounter_data/teacher_driver.py': REPO / 'scripts/encounter_data/teacher_driver.py', 'scripts/encounter_data/feature_produce.py': REPO / 'scripts/encounter_data/feature_produce.py',
            'scripts/archive_ingestion/reproject_fix.py': REPO / 'scripts/archive_ingestion/reproject_fix.py', 'place_model/eval2/correspondence.py': LANE / 'place_model/eval2/correspondence.py', 'corpus_pass.py': LANE / 'corpus_pass.py',
            'scripts/biel_visual_graph/teacher_local.py': REPO / 'scripts/biel_visual_graph/teacher_local.py', 'scripts/cloud/biel/teacher_engine.py': REPO / 'scripts/cloud/biel/teacher_engine.py', 'scripts/cloud/biel/teacher_batches.py': REPO / 'scripts/cloud/biel/teacher_batches.py',
            'scripts/cloud/biel/teacher_core.py': REPO / 'scripts/cloud/biel/teacher_core.py', 'scripts/cloud/biel/pixels.py': REPO / 'scripts/cloud/biel/pixels.py', 'scripts/cloud/biel/common.py': REPO / 'scripts/cloud/biel/common.py', 'encounter_field/features.py': LANE / 'encounter_field/features.py', 'encounter_field/arms.py': LANE / 'encounter_field/arms.py', 'encounter_field/manifest.py': LANE / 'encounter_field/manifest.py', 'encounter_field/stages.py': LANE / 'encounter_field/stages.py',
            'gravity_inventory.py': REPO / 'graph_pipeline/outputs_v2_vitl/attention_lane/pilots/gravity/gravity_inventory.py'}
    return dict(own, **deps)


def code_hashes(names=None):
    """Digests of the package files and reused sources (all, or the given keys); a missing file fails closed."""
    paths = code_paths(); missing = [n for n in REQUIRED_FILES if f'encounter_data/{n}' not in paths]
    if missing: raise RuntimeError(f'code identity refused: missing {missing}')
    keys = list(paths) if names is None else list(names); gone = [k for k in keys if k not in paths or not paths[k].exists()]
    if gone: raise RuntimeError(f'code identity refused: missing {gone}')
    return {k: sha_file(paths[k]) for k in keys}


def save_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name(path.name + f'.tmp{os.getpid()}')
    with tmp.open('w') as f: json.dump(obj, f, indent=1, default=_default); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def _default(o):
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, (set, frozenset)): return sorted(o)
    if isinstance(o, float) and o != o: return None
    return str(o)


def load_json(path): return json.loads(Path(path).read_text())


def save_parquet(df, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name(path.name + f'.tmp{os.getpid()}'); df.to_parquet(tmp, index=False); os.replace(tmp, path); return sha_file(path)


def save_npz(path, **arrays):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name(path.name + f'.tmp{os.getpid()}.npz'); np.savez(tmp, **arrays); os.replace(tmp, path); return sha_file(path)


def file_identity(p):
    p = Path(p); rec = dict(sha256=sha_file(p), bytes=p.stat().st_size)
    if p.suffix == '.npz':
        with np.load(p, allow_pickle=False) as z: rec['arrays'] = {k: dict(shape=list(z[k].shape), dtype=str(z[k].dtype)) for k in z.files}
    return rec


def load_recipe(path=None):
    path = Path(path) if path else WORK / 'data_recipe_d1b.json'; return load_json(path), sha_file(path)


def recipe_lineage(recipe, rsha):
    """The recipe identity and its amendment chain (newest first): a stage completed under a predecessor whose rules the amendment did not change is accepted upstream, and the acceptance is recorded."""
    return [rsha] + list((recipe.get('amends') or {}).get('lineage') or ([recipe['amends']['predecessor_sha256']] if recipe.get('amends') else []))


def upstream(rec, name, recipe, rsha):
    """Refuse an upstream stage record outside the recipe lineage; return the lineage position it was bound to (0 = this recipe)."""
    lin = recipe_lineage(recipe, rsha)
    if rec.get('recipe_sha256') not in lin: raise RuntimeError(f'{name} belongs to a recipe outside this lineage ({str(rec.get("recipe_sha256"))[:12]})')
    return lin.index(rec['recipe_sha256'])


def verify_inputs(recipe, keys=None, log=print):
    """Re-hash the recipe's recorded inputs (all, or the given keys) and refuse any difference."""
    bad = {}
    for k, ent in recipe['inputs'].items():
        if keys is not None and k not in keys: continue
        p = Path(ent['path'])
        if not p.exists(): bad[k] = 'missing'; continue
        if p.stat().st_size != ent['bytes'] or sha_file(p) != ent['sha256']: bad[k] = 'differs from the recipe identity'
    if bad: raise RuntimeError(f'input authentication failed: {bad}')
    log(f'inputs verified: {len(keys) if keys is not None else len(recipe["inputs"])}'); return {k: recipe['inputs'][k]['sha256'] for k in (keys or recipe['inputs'])}


@contextmanager
def owned(folder, name='run.lock'):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True); f = (folder / name).open('w')
    try:
        try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError: raise SystemExit(f'another worker owns {folder} ({name})')
        f.write(f'{os.getpid()} {now()}\n'); f.flush(); yield f
    finally:
        try: fcntl.flock(f, fcntl.LOCK_UN)
        finally: f.close()


def update_status(**fields):
    """Atomic status.json update (merge); the file is the lane's live state for Codex and the user."""
    p = WORK / 'status.json'; st = load_json(p) if p.exists() else dict(schema='predictive-landscape-data-status-v1'); st.update(fields); st['at'] = now(); save_json(p, st); return st


def stage_receipt(name, recipe_sha, inputs, outputs, code_files, extra=None, root=None):
    """A stage receipt: recipe + the digests of the code the stage CONSUMED (its own modules and reused sources, by key) + consumed input identities +
    produced output identities. Paths are relative to the stage ROOT `root` including subdirectories (Codex d1 final review F6: the d1 cohort receipt
    recorded bare file names for outputs under cohorts/manifest/, so exact resume refused); an output outside the root refuses. Binding only the
    consumed code keeps a later edit of an unrelated module from invalidating a completed stage, while any edit of a consumed module refuses reuse."""
    if root is None: raise RuntimeError(f'stage {name}: the stage root is required for receipt paths')
    out = {}; root = Path(root).resolve()
    for k, v in outputs.items():
        v = Path(v)
        if not v.exists(): raise RuntimeError(f'stage {name}: output {k} ({v}) was not written')
        try: rel = v.resolve().relative_to(root)
        except ValueError: raise RuntimeError(f'stage {name}: output {k} ({v}) lies outside the stage root {root}')
        out[k] = dict(path=str(rel), **file_identity(v))
    return dict(stage=name, written=now(), recipe_sha256=recipe_sha, code=code_hashes(code_files), inputs=inputs, outputs=out, **(extra or {}))


def required_code(name, r):
    """The receipt must attest EVERY registered code key of its stage (CODE[name]) with a sha256 digest before any identity comparison (Codex d2 review
    R3: an empty or partial code map was accepted because the keys to check were taken from the receipt itself). Returns the attested map."""
    if name not in CODE: raise RuntimeError(f'{name}: no registered stage code list: refused')
    code = r.get('code')
    if not isinstance(code, dict) or not code: raise RuntimeError(f'{name}: receipt attests no code identity: refused')
    missing = [k for k in CODE[name] if k not in code]
    if missing: raise RuntimeError(f'{name}: receipt omits required stage code {missing}: refused')
    bad = sorted(k for k, v in code.items() if not (isinstance(v, str) and re.fullmatch(r'[0-9a-f]{64}', v)))
    if bad: raise RuntimeError(f'{name}: receipt code digests malformed for {bad}: refused')
    return code


def stage_complete(folder, name, recipe_sha, inputs, log=print):
    """Authenticate a completed stage before reusing it (recipe amendment d1a, correction 4): the receipt must carry this recipe identity, the same consumed
    input identities, the current code identity, and every listed output must exist with its recorded digest. Returns the stage record, or None when the
    stage never completed; any other disagreement raises (fail closed: new output root or an explicit repair)."""
    folder = Path(folder); p = folder / f'{name}.json'
    if not p.exists(): return None
    rec = load_json(p); r = rec.get('receipt') or {}
    if rec.get('recipe_sha256') != recipe_sha or r.get('recipe_sha256') != recipe_sha: raise RuntimeError(f'{name}: completed under another recipe ({str(rec.get("recipe_sha256"))[:12]}): use a new output root')
    if r.get('inputs') != inputs: raise RuntimeError(f'{name}: completed from other input identities: refused')
    code = required_code(name, r)
    if code != code_hashes(list(code)): raise RuntimeError(f'{name}: completed under another code identity: refused (new output root or explicit repair)')
    for k, ent in (r.get('outputs') or {}).items():
        q = folder / ent['path']
        if not q.exists(): raise RuntimeError(f'{name}: output {k} is missing although the stage is marked complete: refused')
        cur = file_identity(q)
        if cur['sha256'] != ent['sha256'] or cur.get('arrays') != ent.get('arrays'): raise RuntimeError(f'{name}: output {k} differs from its recorded identity: refused')
    if not r.get('outputs'): raise RuntimeError(f'{name}: receipt lists no outputs: refused')
    log(f'{name}: complete (authenticated: recipe, inputs, {len(r["code"])} code files, {len(r["outputs"])} outputs)'); return rec


def verify_outputs(folder, name, r):
    """Every output a receipt lists exists under the stage root with its recorded digest (and npz array layout); none listed refuses."""
    outs = r.get('outputs') or {}
    if not outs: raise RuntimeError(f'{name}: receipt lists no outputs: refused')
    for k, ent in outs.items():
        q = Path(folder) / ent['path']
        if not q.exists(): raise RuntimeError(f'{name}: output {k} ({ent["path"]}) is missing: refused')
        cur = file_identity(q)
        if cur['sha256'] != ent['sha256'] or cur.get('arrays') != ent.get('arrays'): raise RuntimeError(f'{name}: output {k} differs from its recorded identity: refused')
    return {k: ent['sha256'] for k, ent in outs.items()}


def authenticate_upstream(out, name, recipe, rsha, log=print):
    """Authenticate an upstream stage BEFORE consuming any of its data (Codex d1 final review F3): its record lies in the recipe lineage, its record file
    is the one its receipt describes, every receipt output exists with its recorded digest, the receipt attests every registered code key of the stage
    (required_code, Codex d2 review R3), and the code it ran equals the current code of those files.
    A completed upstream produced under earlier code is consumed only through an explicit compatibility declaration in the recipe
    (recipe['compatibility'][name]): the pinned digest of its stage record, its pinned output digests, and every changed code file with its exact old
    and new digest and the stated effect; anything else refuses. Returns (record, authentication record)."""
    folder = Path(out) / name; p = folder / f'{name}.json'
    if not p.exists(): raise RuntimeError(f'{name}: upstream stage record {p} is missing: refused')
    rec = load_json(p); r = rec.get('receipt') or {}; pos = upstream(rec, name, recipe, rsha)
    if r.get('recipe_sha256') != rec.get('recipe_sha256'): raise RuntimeError(f'{name}: receipt and record name different recipes: refused')
    code = required_code(name, r); outs = verify_outputs(folder, name, r); code_now = code_hashes(list(code)); changed = sorted(k for k in code_now if code_now[k] != code[k])
    auth = dict(stage=name, record_sha256=sha_file(p), recipe_sha256=rec.get('recipe_sha256'), lineage_position=pos, outputs=outs, code_identical=not changed)
    comp = (recipe.get('compatibility') or {}).get(name)
    if changed and not comp: raise RuntimeError(f'{name}: upstream ran under another code identity ({changed}): refused (rerun it, or declare an authenticated compatibility receipt in the recipe)')
    if comp:   # a declared compatibility receipt is verified whole every time the stage is consumed (pins of the record, outputs, extra files and code)
        if auth['record_sha256'] != comp.get('stage_record_sha256'): raise RuntimeError(f'{name}: stage record differs from the compatibility pin: refused')
        if outs != comp.get('outputs'): raise RuntimeError(f'{name}: outputs differ from the compatibility pins: refused')
        bad = [rel for rel, h in (comp.get('files') or {}).items() if not (folder / rel).exists() or sha_file(folder / rel) != h]
        if bad: raise RuntimeError(f'{name}: pinned files {bad} differ from the compatibility receipt: refused')
        decl = comp.get('code_changes') or {}
        if sorted(decl) != changed: raise RuntimeError(f'{name}: changed code {changed} differs from the declared compatibility changes {sorted(decl)}: refused')
        for k in changed:
            if decl[k].get('from') != r['code'][k] or decl[k].get('to') != code_now[k] or not decl[k].get('effect'): raise RuntimeError(f'{name}: code change of {k} is not the declared one (old / new digest / effect): refused')
        auth.update(compatibility=dict(declared=True, code_changes={k: decl[k] for k in changed}, files=comp.get('files') or {}, store_root=str(folder.resolve()), statement=comp.get('statement')))
    log(f'{name}: upstream authenticated (lineage {pos}, {len(outs)} outputs, code {"identical" if not changed else "changed under the declared compatibility receipt: " + ", ".join(changed)})'); return rec, auth


def block_of(e, n, block_m=500):
    e = np.asarray(e, float); n = np.asarray(n, float); ok = np.isfinite(e) & np.isfinite(n)
    return np.where(ok, [f'{int(np.floor(x / block_m))}:{int(np.floor(y / block_m))}' if o else 'missing' for x, y, o in zip(e, n, ok)], 'missing')
