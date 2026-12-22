"""Freeze a corrected-evaluation run (directive 2026-10-01 10:49, item 1): one receipt per run directory binding the image
identities, the capture-aware partitions with their audits, the fixed withholding masks, every checkpoint and result, the token
dataset identity and the code version. Certification FAILS (exit 2, `frozen: false`) when required evidence is missing or when
an audit shows leakage; the leakage counts are read from the audit's nested comparisons (`test_vs_fit`, `train_vs_val`) and
not from the top level (the 2026-10-01 05:39 receipt read the top level and could not fail).
Required per run directory: partition.parquet, partition_audit.json with the nested comparisons, summary.json, every
condition's result json AND checkpoint (`untrained` has no checkpoint by design), full_refit.json when refits ran, and the
fixed masks: `masks.npz` is written here from the registered seed and the token cache when absent (regeneration is
deterministic: seed + the test rows' exterior cells), then hashed.
Usage: python -m eval2.baseline_freeze --run <run dir> --tokens <token dir> [--rows-file <rows>]
"""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parents[1]))
REQUIRED_CONDITIONS = ('full', 'content_nuisance', 'content_only', 'geometry_only', 'nuisance_only', 'untrained', 'scrambled_train', 'relations_reassigned', 'attention_reassigned')
HOLDOUT_CONDITIONS = ('full', 'content_nuisance')


def sha_bytes(b): return hashlib.sha256(b).hexdigest()
def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for blk in iter(lambda: f.read(8 << 20), b''): h.update(blk)
    return h.hexdigest()


def leakage(audit):
    """Every nested comparison's leakage counts (shared identities, shared pixel hashes, panoramas split across sides)."""
    found = {}; missing = []
    for comp in ('test_vs_fit', 'train_vs_val'):
        a = audit.get(comp)
        if not isinstance(a, dict): missing.append(comp); continue
        for key in ('shared_global_index', 'shared_pixel_sha256', 'panoramas_split_across_sides'):
            if key not in a: missing.append(f'{comp}.{key}')
            else: found[f'{comp}.{key}'] = int(a[key])
    return found, missing


def regenerate_masks(rdir, tokens, seed, rows_file=None):
    import dataset as D, train as TR, model as M
    from eval2 import train2 as T2
    part = pd.read_parquet(rdir / 'partition.parquet'); gi = part.global_index.to_numpy()
    c = D.load_memmap_cache(tokens, set(int(g) for g in gi)) if (Path(tokens) / 'memmap_manifest.json').exists() else D.load_cache(tokens, set(int(g) for g in gi))
    order = {int(g): i for i, g in enumerate(c['global_index'])}; rows = np.array([order[int(g)] for g in gi])   # the partition's population order
    e = np.asarray(c['e_cell'])[rows]; M.set_grid(int(np.asarray(c['grid']).ravel()[0]) if 'grid' in c else 8)
    test = np.flatnonzero((part.split == 'test').to_numpy() & ~part.test_buffered.to_numpy()); masks = T2.fixed_masks(dict(e_cell=e), test, seed=seed); M.set_grid(8)
    np.savez_compressed(rdir / 'masks.npz', masks=masks, test_rows_global_index=gi[test], seed=seed, grid=int(np.sqrt(masks.shape[1]))); return masks


def freeze(run, tokens, rows_file=None):
    run = Path(run); rec = dict(run=str(run), runs={}, problems=[])
    if not (run / 'binding.json').exists(): rec['problems'].append('binding.json missing'); rec['frozen'] = False; (run / 'BASELINE_FROZEN.json').write_text(json.dumps(rec, indent=1)); return rec
    binding = json.loads((run / 'binding.json').read_text()); rec['binding'] = dict(version=binding.get('version'), grid=binding.get('grid'), verification_sha256=binding.get('verification_sha256'), code=binding.get('code'), seed=binding.get('seed'), tokens=binding.get('tokens'))
    rec['tokens_identity'] = dict(dir=str(tokens), manifest_sha256=sha_file(Path(tokens) / 'memmap_manifest.json') if (Path(tokens) / 'memmap_manifest.json').exists() else None, n_token_files=len(list(Path(tokens).glob('*.npz'))) + len(list(Path(tokens).glob('*.npy'))))
    for rdir in [run / 'main'] + sorted(run.glob('holdout_*')):
        name = rdir.name; r = dict(); probs = []
        for req in ('partition.parquet', 'partition_audit.json', 'summary.json'):
            if not (rdir / req).exists(): probs.append(f'{name}: {req} missing')
        if probs: rec['problems'] += probs; rec['runs'][name] = r; continue
        summary = json.loads((rdir / 'summary.json').read_text())
        if summary.get('skipped'): r['skipped'] = summary.get('reason'); rec['runs'][name] = r; continue
        part = pd.read_parquet(rdir / 'partition.parquet'); audit = json.loads((rdir / 'partition_audit.json').read_text())
        cols = [c for c in ('global_index', 'image_uid', 'split', 'block', 'test_buffered', 'dup_excluded', 'pixel_sha256') if c in part.columns]
        r['rows'] = int(len(part)); r['splits'] = part.split.value_counts().to_dict(); r['partition_sha256'] = sha_bytes(pd.util.hash_pandas_object(part[cols].sort_values('global_index'), index=False).values.tobytes())
        found, missing = leakage(audit); r['leakage_counts'] = found
        for m in missing: probs.append(f'{name}: audit field {m} missing')
        for k, v in found.items():
            if v != 0: probs.append(f'{name}: leakage {k} = {v}')
        try:
            if not (rdir / 'masks.npz').exists(): regenerate_masks(rdir, tokens, int(binding.get('seed', 0)), rows_file)
            mz = np.load(rdir / 'masks.npz'); r['masks'] = dict(sha256=sha_bytes(np.ascontiguousarray(mz['masks']).tobytes()), shape=list(mz['masks'].shape), seed=int(mz['seed']))
        except Exception as ex: probs.append(f'{name}: fixed masks could not be regenerated or hashed: {str(ex)[:120]}')
        models = {mp.name: sha_file(mp) for mp in sorted(rdir.glob('*_model.pt'))}; r['checkpoints'] = models
        conds = REQUIRED_CONDITIONS if name == 'main' else HOLDOUT_CONDITIONS
        for cond in conds:
            if not (rdir / f'{cond}.json').exists(): probs.append(f'{name}: result {cond}.json missing')
            if cond != 'untrained' and f'{cond}_model.pt' not in models: probs.append(f'{name}: checkpoint {cond}_model.pt missing')
        if (rdir / 'full_refit.json').exists() and not (rdir / 'paired_differences_refit.json').exists(): probs.append(f'{name}: refits without paired differences')
        for fn in ('baselines.json', 'dictionaries.json', 'paired_differences.json', 'paired_differences_refit.json', 'patterns.json'):
            if (rdir / fn).exists(): r[fn] = sha_file(rdir / fn)
        for fn in ('baselines.json', 'paired_differences.json'):
            if not (rdir / fn).exists(): probs.append(f'{name}: {fn} missing')
        rec['problems'] += probs; rec['runs'][name] = r
    rec['frozen'] = not rec['problems']; (run / 'BASELINE_FROZEN.json').write_text(json.dumps(rec, indent=1, default=str)); return rec


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--run', required=True); ap.add_argument('--tokens', required=True); ap.add_argument('--rows-file', default=None); a = ap.parse_args(); rec = freeze(a.run, a.tokens, a.rows_file)
    print(json.dumps(dict(frozen=rec['frozen'], problems=rec['problems'], runs={k: dict(rows=v.get('rows'), leakage=v.get('leakage_counts'), masks=(v.get('masks') or {}).get('shape'), checkpoints=len(v.get('checkpoints', {}))) for k, v in rec['runs'].items()}), indent=1)); sys.exit(0 if rec['frozen'] else 2)
