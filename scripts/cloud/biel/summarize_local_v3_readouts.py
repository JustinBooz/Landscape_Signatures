"""Reduce the registered local readouts; never turn fit completion into a pass.

No teacher tensors or outer-test outcomes are read. Row numbers are resolved
only against the hash-bound full-bundle partition. Bootstrap units are existing
geographic blocks; the image-weighted effect is primary, with equal-block means
reported separately. Reassignment and sampled validation images stay fixed.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20260930


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def grouped_effect(values, blocks, *, seed=SEED, draws=4000):
    values = np.asarray(values, dtype=np.float64)
    blocks = np.asarray(blocks)
    if values.ndim != 1 or values.shape != blocks.shape or not np.isfinite(values).all():
        raise ValueError('invalid paired effects')
    labels, inv = np.unique(blocks, return_inverse=True)
    if len(labels) < 2:
        return dict(status='unsupported', reason='fewer than two geographic blocks',
                    images=len(values), blocks=len(labels))
    sums = np.bincount(inv, weights=values)
    counts = np.bincount(inv)
    rng = np.random.default_rng(seed)
    sampled = rng.integers(len(labels), size=(draws, len(labels)))
    boot = sums[sampled].sum(1) / counts[sampled].sum(1)
    return dict(status='estimated', images=len(values), blocks=len(labels),
                image_weighted_mean=float(values.mean()),
                equal_block_mean=float((sums / counts).mean()),
                block_bootstrap_95=np.quantile(boot, [.025, .975]).tolist(),
                seed=seed, draws=draws,
                uncertainty='resample original blocks; fixed validation panel and reassignment')


def paired_rows(rec, part, allowed):
    records = []
    for batch in rec['scene_correspondence']:
        rows = np.asarray(batch['rows'])
        if rows.ndim != 1 or rows.dtype.kind not in 'iu':
            raise ValueError('invalid full-bundle row identities')
        for name in ('matched', 'reassigned'):
            for key in ('aligned_cosine', 'depth_mse', 'valid_depth_cells'):
                if len(batch[name][key]) != len(rows):
                    raise ValueError('paired measurement length mismatch')
        for j, row in enumerate(rows):
            if row < 0 or row >= len(part) or row not in allowed:
                raise ValueError('row outside registered validation cohort')
            meta = part.iloc[int(row)]
            if meta['split'] != 'val' or pd.isna(meta['block']) or str(meta['block']) == '':
                raise ValueError('validation split or geographic block missing')
            a, b = batch['matched'], batch['reassigned']
            n, nn = a['valid_depth_cells'][j], b['valid_depth_cells'][j]
            if n != nn or not np.isfinite(n) or n < 0 or int(n) != n:
                raise ValueError('reassignment changed depth support')
            ca, cb = float(a['aligned_cosine'][j]), float(b['aligned_cosine'][j])
            if not np.isfinite([ca, cb]).all():
                raise ValueError('nonfinite content correspondence')
            da, db = float(a['depth_mse'][j]), float(b['depth_mse'][j])
            if n and (not np.isfinite([da, db]).all() or min(da, db) < 0):
                raise ValueError('invalid supported depth error')
            records.append(dict(row=int(row), global_index=int(meta['global_index']),
                                block=str(meta['block']), valid_depth_cells=int(n),
                                content_advantage=ca-cb,
                                depth_advantage=db-da if n else None))
    if not records or len({x['row'] for x in records}) != len(records):
        raise ValueError('absent or repeated image evidence')
    return sorted(records, key=lambda x: x['row'])


def summarize_pairs(records):
    depth = [r for r in records if r['valid_depth_cells'] > 0]
    return dict(images=len(records),
                content_matched_minus_reassigned=grouped_effect(
                    [r['content_advantage'] for r in records], [r['block'] for r in records]),
                depth_reassigned_minus_matched=grouped_effect(
                    [r['depth_advantage'] for r in depth], [r['block'] for r in depth]),
                depth_supported_images=len(depth), depth_unknown_images=len(records)-len(depth),
                valid_depth_cells=sum(r['valid_depth_cells'] for r in records))


def compare_probes(trained, untrained):
    if set(trained) != set(untrained):
        raise ValueError('different atom probe families')
    result = {}
    for name, a in trained.items():
        b = untrained[name]
        if a['dim'] != b['dim']:
            raise ValueError('different probe input dimensions')
        finite = np.isfinite([a['balanced_accuracy'], b['balanced_accuracy']]).all()
        valid = finite and a.get('converged') is True and b.get('converged') is True
        result[name] = dict(trained=a, untrained=b,
            status='converged_point_estimates' if valid else 'unsupported_unconverged_or_nonfinite',
            trained_minus_untrained=float(a['balanced_accuracy']-b['balanced_accuracy']) if valid else None,
            uncertainty='unavailable: original readout did not persist per-image probe predictions')
    return result


def summarize(root):
    root = Path(root)
    names = ('fit/status.json', 'readouts.json', 'readouts_untrained.json', 'local_scope.json', 'cohort.json')
    rec = {name: json.loads((root/name).read_text()) for name in names}
    status, trained, untrained = (rec[n] for n in names[:3])
    if status['status'] != 'fit_complete' or status['stopped_by'] != 'patience':
        raise ValueError('fit not stopped by registered convergence rule')
    if trained.get('untrained_control') is not False or untrained.get('untrained_control') is not True:
        raise ValueError('wrong readout/control identities')
    if trained['binding'] != status['binding'] or untrained['binding'] != status['binding']:
        raise ValueError('readouts and fit have different bindings')
    identity = rec['local_scope.json']['identity']
    if trained['identity'] != identity or untrained['identity'] != identity:
        raise ValueError('readouts have stale input/code identities')
    if identity['local_cohort'] != rec['cohort.json']:
        raise ValueError('different registered cohort')
    bundle = Path(identity['bundle'])
    partition = bundle/'metadata/partition.parquet'
    if sha(partition) != identity['partition_sha256'] or sha(bundle/'manifest.json') != identity['manifest_sha256']:
        raise ValueError('changed input generation')
    part = pd.read_parquet(partition)
    gi = part['global_index'].to_numpy()
    if part['global_index'].duplicated().any() or hashlib.sha256(np.ascontiguousarray(gi).tobytes()).hexdigest() != identity['local_cohort']['global_index_sha256']:
        raise ValueError('full-bundle index namespace/order mismatch')
    allowed = np.load(root/'val_rows.npy', allow_pickle=False)
    # Cohort digest uses the same canonical JSON as common.digest.
    from common import digest
    if digest(allowed.tolist()) != identity['local_cohort']['val_rows_sha256']:
        raise ValueError('changed validation cohort')
    a, b = (paired_rows(x, part, set(allowed.tolist())) for x in (trained, untrained))
    for aa, bb in zip(a, b):
        if any(aa[k] != bb[k] for k in ('row', 'global_index', 'block', 'valid_depth_cells')):
            raise ValueError('trained/untrained panels or support differ')
    if len(a) != 800 or len(b) != 800:
        raise ValueError('different registered readout panel size')
    depth = [(aa, bb) for aa, bb in zip(a, b) if aa['valid_depth_cells'] > 0]
    return dict(status='readouts_reduced_not_automatic_launch_approval', fit=status,
        bindings={n: sha(root/n) for n in names}, reducer_sha256=sha(__file__),
        atom_identity=compare_probes(trained['atom_identity'], untrained['atom_identity']),
        scene_retention={'trained': trained['scene_retention'], 'untrained': untrained['scene_retention']},
        content_reassignment={'trained': trained['content_reassignment'], 'untrained': untrained['content_reassignment']},
        scene_correspondence={'trained': summarize_pairs(a), 'untrained': summarize_pairs(b),
            'trained_minus_untrained_content_advantage': grouped_effect(
                [aa['content_advantage']-bb['content_advantage'] for aa, bb in zip(a,b)], [r['block'] for r in a]),
            'trained_minus_untrained_depth_advantage': grouped_effect(
                [aa['depth_advantage']-bb['depth_advantage'] for aa,bb in depth], [aa['block'] for aa,bb in depth])},
        paired_image_evidence={'trained': a, 'untrained': b},
        limits=['Inner-validation engineering evidence; not an untouched outer-test result.',
                'Blocks are uncertainty units, not proof of independent trips.',
                'Bootstrap conditions on one fixed scene-code rotation; it does not estimate reassignment-seed variability.',
                'Teacher retention does not establish human experience, retrieval quality, or cross-place transfer.'],
        human_validation='not_run', full_fit_decision='requires_scientific_review')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    result = summarize(args.root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix('.json.tmp')
    temp.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    temp.replace(args.out)


if __name__ == '__main__':
    main()
