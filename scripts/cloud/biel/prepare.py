"""Build the matched Biel cloud rehearsal bundle without duplicating large arrays.

Run through scripts/one_off/_gated_run.sh. Symlinks in payload are intentionally
dereferenced by transfer.sh. Upstream data and code remain untouched. The complete
manifest is written only after all payload bytes have SHA-256 identities.
"""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys
import time
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from common import save_json, sha, digest

REPO = Path(__file__).resolve().parents[3]
NATIVE = Path('/media/jubooz/DISK_3/biel_native33')
LANE = REPO / 'graph_pipeline/attention_lane'
OUTPUT = REPO / 'graph_pipeline/outputs_v2_vitl/attention_lane'
SCENES = OUTPUT / 'scene_graph_campaign/scene_graph_cities_U8E8_20260929'
REFERENCE = OUTPUT / 'place_model/s1b_biel_D_20261002'


def log(s):
    print(time.strftime('%H:%M:%S'), s, flush=True)


def copy(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists() or sha(src) != sha(dest):
        shutil.copy2(src, dest)


def link(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_symlink():
        if dest.resolve() != src.resolve():
            raise ValueError(f'conflicting staging link {dest}')
    elif dest.exists():
        raise ValueError(f'expected staging link, found file {dest}')
    else:
        dest.symlink_to(src.resolve())


def tensor_identity(part, gi):
    if part.global_index.duplicated().any() or len(np.unique(gi)) != len(gi):
        raise ValueError('duplicate observation identities')
    if set(gi) != set(part.global_index):
        raise ValueError('partition does not cover precisely the tensor population')
    return part.set_index('global_index', drop=False).loc[gi].reset_index(drop=True)


def prepare(out):
    out.mkdir(parents=True, exist_ok=True)
    payload = out / 'payload'; payload.mkdir(exist_ok=True)
    original = json.loads((REFERENCE / 'binding.json').read_text())
    tokens = NATIVE / 'tokens_native_biel33'
    tm = json.loads((tokens / 'memmap_manifest.json').read_text())
    for p, expected in [(tokens / 'memmap_manifest.json', original['tokens_identity']['manifest_sha256']),
                        (SCENES / 'verify_complete.json', tm['verification_sha256']),
                        (NATIVE / 'dictionary/biel_native33_m32768_k64_s0_conv/params.pt', tm['dictionary_sha256'])]:
        if sha(p) != expected:
            raise ValueError(f'upstream reference identity changed: {p}')
    if not json.loads((SCENES / 'verify_complete.json').read_text())['complete']:
        raise ValueError('unverified scene generation')
    if tm['grid'] != 33 or tm['rows'] != 30000:
        raise ValueError('this rehearsal exporter requires the matched 30,000 native rows')
    for p in sorted((LANE / 'place_model').rglob('*.py')):
        copy(p, payload / 'source/place_model' / p.relative_to(LANE / 'place_model'))
    for p in Path(__file__).parent.iterdir():
        if p.is_file(): copy(p, payload / 'tools' / p.name)
    for p in tokens.iterdir():
        if p.suffix in ('.json', '.npy'): link(p, payload / 'tokens' / p.name)
    for src, target in [(REFERENCE / 'binding.json', 'reference_binding.json'),
                        (REFERENCE / 'main/partition_binding.json', 'partition_binding.json'),
                        (REFERENCE / 'main/partition.parquet', 'original_partition.parquet'),
                        (SCENES / 'verify_complete.json', 'scene_verify_complete.json'),
                        (NATIVE / 'run_manifest.json', 'native_extraction_manifest.json'),
                        (NATIVE / 'matched_rows_30000.txt', 'matched_rows_30000.txt')]:
        copy(src, payload / 'metadata' / target)
    link(REFERENCE / 'main/full_model.pt', payload / 'reference/full_model.pt')
    copy(REFERENCE / 'main/full.json', payload / 'reference/full.json')
    for name in ['biel_fullres_contract_20260930.md', 'place_representation_experiment2_registration_20260930.md',
                 'attention_training_data_contract_20260928.md', 'biel_retrieval_evaluation_contract_20260930.md']:
        copy(REPO / 'v2' / name, payload / 'registrations' / name)
    dp = NATIVE / 'dictionary/biel_native33_m32768_k64_s0_conv'
    link(dp / 'params.pt', payload / 'dictionary/params.pt')
    for p in dp.glob('*.json'): copy(p, payload / 'dictionary' / p.name)
    copy(NATIVE / 'dictionary/fit_sample_receipt.json', payload / 'dictionary/fit_sample_receipt.json')
    cfg = original['cfg']
    save_json(payload / 'configs/baseline64.json', cfg)
    for name, dirname in [('candidate128.json', 'w128_biel_B_20261002'),
                           ('candidate128skip.json', 'w128skip_biel_B_20261002')]:
        c = json.loads((OUTPUT / 'place_model' / dirname / 'binding.json').read_text())['cfg']
        save_json(payload / 'configs' / name, c)
    sys.path.insert(0, str(payload / 'source/place_model'))
    import dataset as D
    import train as TR
    import model as M
    c = D.load_memmap_cache(tokens)
    M.set_grid(33)
    part = tensor_identity(pd.read_parquet(REFERENCE / 'main/partition.parquet'), c['global_index'])
    if not np.array_equal(np.sort(c['global_index']), np.sort(np.loadtxt(NATIVE / 'matched_rows_30000.txt', dtype=np.int64))):
        raise ValueError('matched-row identity mismatch')
    from eval2 import splits as SP
    audit = SP.audit_partition(part, part.pixel_sha256.to_numpy())
    part.to_parquet(payload / 'metadata/partition.parquet', index=False)
    save_json(payload / 'metadata/partition_audit.json', audit)
    # Source-native original IDs and immutable frozen partition travel with the
    # bundle. No census availability fallback can silently regenerate captures.
    rpath = payload / 'metadata/relations_layer12.parquet'
    cols = ['global_index', 'layer', 'node_a', 'node_b', 'both_exist', 'relative_depth',
            'occludes', 'touches', 'attention_a_to_b', 'attention_b_to_a']
    rbinding = dict(scene=sha(SCENES / 'verify_complete.json'), rows=sha(tokens / 'global_index.npy'))
    if not rpath.exists() or not (out / 'relation_binding.json').exists() or json.loads((out / 'relation_binding.json').read_text()) != rbinding:
        log('Reading only matched-image layer-12 relation columns')
        files = [str(p) for p in sorted((SCENES / 'graphs').glob('*.edges.parquet'))]
        rel = ds.dataset(files, format='parquet').to_table(columns=cols,
                  filter=(ds.field('layer') == 12) & ds.field('global_index').isin(c['global_index'].tolist())).to_pandas()
        rel.to_parquet(rpath, index=False); save_json(out / 'relation_binding.json', rbinding)
    rel = pd.read_parquet(rpath)
    expected = len(part) * 28
    if len(rel) != expected or rel.duplicated(['global_index', 'node_a', 'node_b']).any():
        raise ValueError('broken pair joins or missing pair rows')
    log('Building training tensors with the existing normalization')
    T = TR.build_tensors(c, rel)
    aliases = dict(global_index='global_index', e_cell='e_cell', atom_ids_raw='atoms_id',
                   atom_act='atoms_act', al_q='al_q', al_s='al_s')
    spec = {}
    (payload / 'derived').mkdir(exist_ok=True)
    for k, v in T.items():
        if k in aliases:
            spec[k] = f'tokens/{aliases[k]}.npy'
        else:
            spec[k] = f'derived/{k}.npy'
            target = payload / spec[k]
            tmp = target.with_name(target.name + '.tmp')
            with tmp.open('wb') as f: np.save(f, v, allow_pickle=False)
            os.replace(tmp, target)
    save_json(payload / 'tensors.json', spec)
    # Snapshot the broader acquisition ledger, but do not present raw photographs
    # as mask/geometry-verified model tokens or transfer excluded crops.
    acq = REPO / 'v2_data/biel_acquisition_20260930'
    for name in ['collection_manifest.parquet', 'collection_manifest_receipt.json',
                 'eligibility_exclusions.parquet', 'apple_non2021_panoramas_excluded.txt', 'footprint.json']:
        copy(acq / name, payload / 'expansion' / name)
    df = pd.read_parquet(acq / 'collection_manifest.parquet')
    eligible = df[df.eligible]
    inventory = []
    rawroot = Path('/media/jubooz/Data_1/biel_acquisition_20260930')
    for name, rows in eligible.groupby('tar'):
        p = rawroot / name
        inventory.append(dict(path=str(p), exists=p.exists(), bytes=p.stat().st_size if p.exists() else None,
                              eligible_crops=len(rows), eligible_jpeg_bytes=int(rows['size'].sum()), checksum='not_computed'))
    save_json(out / 'expansion_archives.json', inventory)
    save_json(payload / 'environment_versions.json', dict(python=sys.version, packages={
              k: importlib.metadata.version(k) for k in ['torch', 'numpy', 'pandas', 'pyarrow', 'scipy', 'scikit-learn', 'pytest']}))
    cachepath = out / 'hash_progress.json'
    cache = json.loads(cachepath.read_text()) if cachepath.exists() else {}
    entries = {}
    for p in sorted(payload.rglob('*')):
        if not p.is_file() or p.name in ('manifest.json', 'verified_local.json') or '__pycache__' in p.parts:
            continue
        name = p.relative_to(payload).as_posix(); st = p.stat()
        stamp = [st.st_size, st.st_mtime_ns, st.st_ctime_ns]
        old = cache.get(name, {})
        h = old.get('sha256') if old.get('stat') == stamp else sha(p)
        after = p.stat()
        if stamp != [after.st_size, after.st_mtime_ns, after.st_ctime_ns]:
            raise ValueError(f'input changed while hashing: {name}')
        cache[name] = dict(stat=stamp, sha256=h); save_json(cachepath, cache)
        entries[name] = dict(bytes=st.st_size, sha256=h)
        if st.st_size > 100_000_000: log(f'hashed {name}: {st.st_size / 1e9:.3f} GB')
    changed = {}
    for key, folder in [('parent_code', LANE / 'place_model'), ('code', LANE / 'place_model/eval2')]:
        changed[key] = [name for name, h in original[key].items() if sha(folder / name) != h]
    man = dict(version='biel_cloud_v1_20261005', status='complete', profile='matched30000_native33',
               rows=len(part), grid=33, dictionary_sha256=tm['dictionary_sha256'],
               source_changes_since_reference=changed,
               files=entries, split_counts=part.split.value_counts().to_dict(),
               expansion=dict(candidate_crops=len(df), acquired_eligible_crops=len(eligible),
                              eligible_jpeg_bytes=int(eligible['size'].sum()), teacher_preprocessing='not_complete'),
               migration_gpu_validation='not_run', empirical_validation='not_run', human_validation='not_run')
    save_json(payload / 'manifest.json', man)
    # Hashes were just computed in this process. Record the same stat binding used
    # by destination verification, avoiding a second full scan of immutable data.
    stamp = dict(root=str(payload.resolve()), manifest_sha256=sha(payload / 'manifest.json'), files={})
    for name in entries:
        st = (payload / name).stat(); stamp['files'][name] = [st.st_size, st.st_mtime_ns, st.st_ctime_ns]
    save_json(payload / 'verified_local.json', stamp)
    save_json(out / 'preparation_receipt.json', dict(status='complete', manifest_sha256=sha(payload / 'manifest.json'),
              transfer_bytes=sum(x['bytes'] for x in entries.values()), files=len(entries), rows=len(part),
              expanded_training_ready=False, local_gpu_jobs_started=0))
    log(f"Complete: {len(entries)} files, {sum(x['bytes'] for x in entries.values()) / 1e9:.3f} GB logical transfer")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=REPO / 'v2_data/cloud_biel_20261005')
    prepare(ap.parse_args().out)
