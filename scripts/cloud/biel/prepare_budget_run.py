"""Seal one original-design Biel fit; do not upload, provision or read outcomes.

Data are referenced through the recovered checksum manifest. Only new source,
configuration and deployment files are copied. The destination must hash every
data file before fitting; this is not a fresh local 531 GB checksum assertion.
Run preparation through the repository memory gate.
"""
import argparse
import json
from pathlib import Path
import shutil
import tarfile
import time
import numpy as np

from common import save_json, sha

REPO = Path(__file__).resolve().parents[3]
SOURCE = REPO / 'graph_pipeline/attention_lane/place_model'
DEFAULT_BUNDLE = Path('/media/jubooz/EXTERNAL_1/cloud_biel_full_20261005/recovered_volume_20261011/first_fit_20261005/bundle')
RUNTIME_SHA = 'c2ee488adc6ba6bff236a33c056e29ff3ded21cf772032a21200bd4df5fb582e'
PARENT_SHA = '0ec91e55bb26acf7d7abe948b0b815f372ee59e9e5471591da75bb58756b864c'
TARGETS = Path('/media/jubooz/EXTERNAL_1/cloud_biel_full_20261005/v3_part_targets_full')


def recipe(original):
    # Fixed adopted Addendum 12 recipe. Do not inherit stale baseline loss terms.
    return dict(recipe='place_v3_20261012', d=64, d_content=64, layers=2,
                heads=4, n_slots=4, d_dec=256, lr=1e-3, weight_decay=.01,
                batch=32, epochs=200, patience=8, min_delta=.001,
                mask_rate=.3, scheme_probs=[1/3, 1/3, 1/3, 0.0],
                use_ranges=True, range_centres=[2.0, 30.0], use_attention=True,
                loss_weights={}, seed=20260930, preserve_cells=2048,
                local_content_cells=4096, scene_queries=64, stop_rule='v2')


def safe_path(name):
    p = Path(name)
    if p.is_absolute() or '..' in p.parts or '\n' in name or '\r' in name:
        raise ValueError('unsafe manifest path')
    return p


def copy_file(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def prepare(bundle, out, source=SOURCE, expected_parent=PARENT_SHA, targets=TARGETS):
    bundle, out = Path(bundle).resolve(), Path(out).resolve()
    if out == bundle or out.is_relative_to(bundle):
        raise ValueError('preserve the recovered bundle; output must be separate')
    man = json.loads((bundle / 'manifest.json').read_text())
    if sha(bundle / 'manifest.json') != expected_parent:
        raise ValueError('different recovered generation')
    if man.get('status') != 'complete' or man.get('diagnostic') or man.get('atoms_per_patch') != 64:
        raise ValueError('requires complete full-k production generation')
    spec = json.loads((bundle / 'tensors.json').read_text())
    e = np.load(bundle / safe_path(spec['e_cell']), mmap_mode='r', allow_pickle=False)
    if e.shape != (man['rows'], 1089):
        raise ValueError('requires all native33 observations')
    if (out / 'DEPLOYED.json').exists():
        raise ValueError('already deployed: create a new preparation directory')
    out.mkdir(parents=True, exist_ok=True)
    payload = out / 'payload'
    # Refresh only this script-owned staging tree, never data or a cloud run.
    owner = out / '.biel_preparation_owner'
    if payload.exists():
        if not owner.exists() or owner.read_text() != expected_parent:
            raise ValueError('preserving foreign preparation directory')
        shutil.rmtree(payload)
    owner.write_text(expected_parent)
    payload.mkdir()
    overlay = payload / 'bundle'
    inherited = {}
    for name, entry in man['files'].items():
        safe_path(name)
        if name.startswith(('source/', 'configs/')):
            continue
        if (bundle / name).stat().st_size != entry['bytes']:
            raise ValueError('missing/changed input size: ' + name)
        inherited[name] = entry
    for p in sorted(Path(source).rglob('*.py')):
        copy_file(p, overlay / 'source/place_model' / p.relative_to(source))
    target_receipt = json.loads((targets / 'targets.json').read_text())
    if target_receipt['source']['teacher_index_sha256'] != man['files']['teacher_index.json']['sha256']:
        raise ValueError('part targets derive from another teacher generation')
    additional = []
    for name, target_sha in {**target_receipt['files'], 'targets.json': sha(targets / 'targets.json')}.items():
        safe_path(name)
        src = targets / name
        if sha(src) != target_sha:
            raise ValueError('part target checksum mismatch: ' + name)
        dst = 'extras/v3_part_targets_full/' + name
        inherited[dst] = dict(bytes=src.stat().st_size, sha256=target_sha)
        additional.append(dict(source=str(src), destination=dst))
    cfg = recipe(None)
    save_json(overlay / 'configs/place_v3.json', cfg)
    for p in sorted(Path(__file__).parent.glob('*')):
        if p.is_file() and p.suffix in ('.py', '.sh'):
            copy_file(p, payload / 'tools' / p.name)
    for name in ('biel_runpod_100usd_20261013.md', 'place_representation_contract_20260930.md',
                 'place_representation_experiment2_registration_20260930.md', 'biel_fullres_contract_20260930.md'):
        p = REPO / 'v2' / name
        if p.exists():
            copy_file(p, payload / 'registrations' / name)
    new_files = {str(p.relative_to(overlay)): {'bytes': p.stat().st_size, 'sha256': sha(p)}
                 for p in sorted(overlay.rglob('*')) if p.is_file()}
    save_json(overlay / 'manifest.json', dict(man, files={**inherited, **new_files},
              parent_manifest_sha256=expected_parent, recipe='place_v3_20261012', grid=33,
              source_policy='adopted Addendum 12; protected content; scene-only reconstruction; detached attention',
              mode='place_v3', empirical_validation='not_run'))
    (payload / 'data_files.txt').write_text(''.join(name + '\n' for name in sorted(inherited) if not name.startswith('extras/')))
    save_json(payload / 'additional_files.json', additional)
    launch = dict(schema=1, status='prepared_not_launched', mode='place_v3',
                  config='place_v3.json', budget_usd=100, stop_at_estimated_usd=90,
                  reserve_usd=10, parent_manifest_sha256=expected_parent,
                  bundle_manifest_sha256=sha(overlay / 'manifest.json'),
                  data_bytes=sum(x['bytes'] for x in inherited.values()),
                  data_files=len(inherited), rows=man['rows'], atoms_per_patch=64,
                  runtime_sha256=RUNTIME_SHA, runtime_bytes=8828577691,
                  target_gpu='NVIDIA H100 80GB HBM3', gpu_count=1,
                  template_id='runpod-torch-v280',
                  image='runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404',
                  min_cuda_version='12.8', cloud='SECURE',
                  preferred_data_center='US-MO-1', network_volume_gb=650,
                  network_volume_type='STANDARD', gpu_container_disk_gb=650,
                  training_storage='archive bundle copied to local disk; no 447 GB materialization',
                  gpu_quote_usd_h=3.99, cpu_stage_quote_usd_h=.16,
                  pricing_checked_utc='2026-10-13', staging_cap_usd=5,
                  gpu_wall_cap_hours=20, deadline_from='pod.createdAt; includes setup and verification',
                  transfer_verification='full SHA256 required at destination before fit',
                  outer_test='sealed; not evaluated by this runner', human_validation='not_run',
                  independent_capture_validation='unsupported_for_unknown_sequences',
                  reader_workers=6, prefetch_batches=8,
                  content_correction='separate protected content pathway with visible-content supervision; four full-width scene slots and scene-only decoder',
                  empirical_limit='correction engineering-tested; learned retention and convergence not yet established')
    save_json(payload / 'launch_plan.json', launch)
    files = {str(p.relative_to(payload)): {'bytes': p.stat().st_size, 'sha256': sha(p)}
             for p in sorted(payload.rglob('*')) if p.is_file()}
    save_json(payload / 'package_manifest.json', dict(status='complete', files=files))
    archive = out / 'biel_original_native33.tar.gz'
    with tarfile.open(archive.with_suffix('.tmp'), 'w:gz') as tf:
        tf.add(payload, arcname='package')
    archive.with_suffix('.tmp').replace(archive)
    rec = dict(status='prepared_not_launched', prepared_unix=time.time(), source_bundle=str(bundle),
               data_verification='historical SHA256 identities plus current sizes; full destination verification required',
               archive=str(archive), archive_bytes=archive.stat().st_size, archive_sha256=sha(archive),
               launch_plan=launch, resources_created=[], cloud_spend_usd=0,
               tests='see separate focused_check_receipt.json')
    save_json(out / 'preparation.json', rec)
    return rec


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--bundle', type=Path, default=DEFAULT_BUNDLE)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    r = prepare(args.bundle, args.out)
    print(json.dumps({k: r[k] for k in ('status', 'archive', 'archive_bytes', 'archive_sha256', 'cloud_spend_usd')}))
