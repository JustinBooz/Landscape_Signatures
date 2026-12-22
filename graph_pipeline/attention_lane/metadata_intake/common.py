"""Shared identities, atomic I/O and the stage receipt of the metadata intake (separate from encounter_data, whose accepted d3 code is never touched).

Every output is written atomically; a completed stage is reused only when its receipt carries the same recipe, input identities, the complete registered
code identity and every output with its recorded digest (paths relative to the stage root). Nothing here reads images, features, teacher payloads or
outer-test rows, and nothing downloads, fits or deploys."""
import hashlib, json, os, re, time
from pathlib import Path
import numpy as np

REPO = Path('/home/jubooz/landscape_signatures'); HERE = Path(__file__).resolve().parent
WORK = REPO / 'v2_data/predictive_landscape_metadata_recovery_20261027'; BULK = Path('/media/jubooz/EXTERNAL_2/predictive_landscape_metadata_recovery_20261027')
CODE = dict(intake=['metadata_intake/__init__.py', 'metadata_intake/common.py', 'metadata_intake/authenticate.py', 'metadata_intake/closure.py', 'metadata_intake/intake.py', 'scripts/metadata_intake/run_metadata_intake.py'],
            provider_apple=['metadata_intake/__init__.py', 'metadata_intake/common.py', 'metadata_intake/budget.py', 'metadata_intake/fetch.py', 'metadata_intake/apple_tiles.py', 'metadata_intake/dispatch.py', 'metadata_intake/provider.py', 'scripts/metadata_intake/run_metadata_intake.py'],
            provider_mapillary=['metadata_intake/__init__.py', 'metadata_intake/common.py', 'metadata_intake/budget.py', 'metadata_intake/fetch.py', 'metadata_intake/mapillary_meta.py', 'metadata_intake/dispatch.py', 'metadata_intake/provider.py', 'scripts/metadata_intake/run_metadata_intake.py'],
            provider_join=['metadata_intake/__init__.py', 'metadata_intake/common.py', 'metadata_intake/authenticate.py', 'metadata_intake/closure.py', 'metadata_intake/intake.py', 'metadata_intake/budget.py', 'metadata_intake/mapillary_meta.py', 'metadata_intake/dispatch.py', 'metadata_intake/provider.py', 'metadata_intake/join.py', 'scripts/metadata_intake/run_metadata_intake.py'])
# Registered outputs per stage: exact keys and canonical paths relative to the stage root (Codex m1 review M1-I1). A receipt must attest EXACTLY these on
# creation and on reuse; an omitted, unknown or re-pathed entry refuses before any completion claim.
OUTPUTS = dict(intake=dict(mapillary_sequence_intake='mapillary_sequence_intake.parquet', mapillary_lens_provenance='mapillary_lens_provenance.parquet', apple_calibration_metadata='apple_calibration_metadata.parquet', closure_captures='protection_closure_captures.parquet',
                           closure_components='protection_closure_components.parquet', quarantined_observations='quarantined_observations.parquet', missing_inputs='missing_inputs.json', preflight='preflight.json'),
               provider_apple=dict(outcomes='apple_outcome_ledger.parquet', selected_panos='apple_selected_panos.parquet', selected_cameras='apple_selected_cameras.parquet', selected_builds='apple_selected_builds.parquet', tiles='apple_tile_receipts.json'),
               provider_mapillary=dict(probes='mapillary_capability_probes.json', outcomes='mapillary_outcome_ledger.parquet', returned='mapillary_returned_metadata.parquet', batches='mapillary_batch_receipts.json'),
               provider_join=dict(apple_provider_join='apple_provider_join.parquet', mapillary_provider_join='mapillary_provider_join.parquet', mapillary_observations='mapillary_source_observations.parquet', closure_captures='protection_closure_captures.parquet', closure_components='protection_closure_components.parquet', quarantined_observations='quarantined_observations.parquet',
                                  missing_inputs='missing_inputs.json', preflight='preflight.json'))


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(16 << 20), b''): h.update(b)
    return h.hexdigest()


def sha_bytes(b): return hashlib.sha256(b).hexdigest()
def digest(obj): return sha_bytes(json.dumps(obj, sort_keys=True, default=_default).encode())
def now(): return time.strftime('%Y-%m-%dT%H:%M:%S%z')


def _default(o):
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating): return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.bool_): return bool(o)
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, (set, frozenset)): return sorted(o)
    if isinstance(o, float) and o != o: return None
    return str(o)


def code_paths():
    own = {f'metadata_intake/{p.name}': p for p in sorted(HERE.glob('*.py'))}
    return dict(own, **{'scripts/metadata_intake/run_metadata_intake.py': REPO / 'scripts/metadata_intake/run_metadata_intake.py'})


def code_hashes(names):
    paths = code_paths(); gone = [k for k in names if k not in paths or not paths[k].exists()]
    if gone: raise RuntimeError(f'code identity refused: missing {gone}')
    return {k: sha_file(paths[k]) for k in names}


def load_json(p): return json.loads(Path(p).read_text())


def save_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name(path.name + f'.tmp{os.getpid()}')
    with tmp.open('w') as f: json.dump(obj, f, indent=1, default=_default, sort_keys=False); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path); return sha_file(path)


def save_parquet(df, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name(path.name + f'.tmp{os.getpid()}'); df.to_parquet(tmp, index=False); os.replace(tmp, path); return sha_file(path)


def iso_ms(values):
    """Integer UTC milliseconds of ISO-8601 strings, independent of the datetime unit pandas chooses (pandas 3 parses to microseconds, so an
    int64 view divided by 10**6 would give seconds); an instant with a sub-millisecond remainder refuses (exact millisecond matching never truncates)."""
    import pandas as pd
    t = pd.to_datetime(pd.Series(values), format='ISO8601', utc=True); us = (t - pd.Timestamp(0, tz='UTC')) // pd.Timedelta(1, 'us')
    if (us % 1000 != 0).any(): raise RuntimeError(f'{int((us % 1000 != 0).sum())} timestamps carry a sub-millisecond remainder: refused (no truncation to milliseconds)')
    return (us // 1000).astype('int64').values


def load_recipe(path): path = Path(path); return load_json(path), sha_file(path)


def required_code(name, r):
    """Every registered code key of the stage must be attested with a sha256 digest before any identity comparison."""
    code = r.get('code')
    if not isinstance(code, dict) or not code: raise RuntimeError(f'{name}: receipt attests no code identity: refused')
    missing = [k for k in CODE[name] if k not in code]
    if missing: raise RuntimeError(f'{name}: receipt omits required stage code {missing}: refused')
    if any(not (isinstance(v, str) and re.fullmatch(r'[0-9a-f]{64}', v)) for v in code.values()): raise RuntimeError(f'{name}: receipt code digests malformed: refused')
    return code


def required_outputs(name, keys, paths=None):
    """The output attestation must name exactly the registered keys (and, when given, their canonical relative paths)."""
    reg = OUTPUTS[name]; missing = sorted(set(reg) - set(keys)); unknown = sorted(set(keys) - set(reg))
    if missing or unknown: raise RuntimeError(f'{name}: output attestation differs from the registered outputs (missing {missing}, unknown {unknown}): refused')
    if paths is not None:
        bad = sorted(k for k in reg if paths[k] != reg[k])
        if bad: raise RuntimeError(f'{name}: output paths differ from the registered canonical paths for {bad}: refused')


def stage_receipt(name, recipe_sha, inputs, outputs, root):
    root = Path(root).resolve(); out = {}
    outside = sorted(k for k, v in outputs.items() if not Path(v).resolve().is_relative_to(root))
    if outside: raise RuntimeError(f'{name}: outputs {outside} lie outside the stage root: refused')
    required_outputs(name, list(outputs), {k: str(Path(v).resolve().relative_to(root)) for k, v in outputs.items()})
    for k, v in outputs.items():
        v = Path(v)
        if not v.exists(): raise RuntimeError(f'{name}: output {k} was not written')
        out[k] = dict(path=str(v.resolve().relative_to(root)), sha256=sha_file(v), bytes=v.stat().st_size)
    return dict(stage=name, written=now(), recipe_sha256=recipe_sha, code=code_hashes(CODE[name]), inputs=inputs, outputs=out)


def stage_complete(folder, name, recipe_sha, inputs, log=print):
    """Authenticated reuse of a completed stage (recipe, inputs, complete code identity, every output digest and, for a provider stage, its bound
    request ledger: present, undamaged, and extending the recorded prefix; m2 review M2-A2); None when never completed; any disagreement raises."""
    p = Path(folder) / f'{name}.json'
    if not p.exists(): return None
    rec = load_json(p); r = rec.get('receipt') or {}
    if r.get('recipe_sha256') != recipe_sha: raise RuntimeError(f'{name}: completed under another recipe: use a new output root')
    if r.get('inputs') != inputs: raise RuntimeError(f'{name}: completed from other input identities: refused')
    code = required_code(name, r)
    if code != code_hashes(list(code)): raise RuntimeError(f'{name}: completed under another code identity: refused')
    if not r.get('outputs'): raise RuntimeError(f'{name}: receipt lists no outputs: refused')
    required_outputs(name, list(r['outputs']), {k: e.get('path') for k, e in r['outputs'].items()})   # exact registered keys and canonical paths BEFORE any digest check (m1 review M1-I1)
    for k, ent in r['outputs'].items():
        q = Path(folder) / ent['path']
        if not q.exists() or sha_file(q) != ent['sha256']: raise RuntimeError(f'{name}: output {k} is missing or differs from its recorded identity: refused')
    from . import dispatch as DS
    if name in DS.LEDGER_STAGES: DS.verify_receipt_ledger(name, r)
    log(f'{name}: complete (authenticated reuse: recipe, {len(inputs)} input groups, {len(code)} code files, {len(r["outputs"])} outputs)'); return rec
