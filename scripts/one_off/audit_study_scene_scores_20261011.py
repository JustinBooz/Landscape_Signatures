#!/usr/bin/env python3
"""CPU-only identity and score-recipe sensitivity audit of a saved study proposal.

Preserves the proposal and all scoring outputs. Replaces only the six temporal
endpoint vectors, keeping national single-capture vectors and every geographic,
environmental and study-design column fixed. This is a sensitivity check, not a
new optimized panel or validation of a human-attention model.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
BASE = Path('/media/jubooz/DISK_4/human_study_panel_design_20261009')
STUDY = Path('/media/jubooz/DISK_4/study_panel_20261010')
LIB = Path('/media/jubooz/EXTERNAL_3/human_study_options_20261009')
RELEASE = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def check_inventory(directory, id_key):
    binding = read(directory / 'INPUTS.json')
    binding_sha = sha(directory / 'INPUTS.json')
    records = {}
    counts = collections.Counter()
    face_support = collections.Counter()
    max_mean_error = 0.0
    for path in sorted(directory.glob('*.npz')):
        receipt = read(path.with_suffix('.json'))
        assert receipt['binding_sha256'] == binding_sha, path
        assert receipt['scores_sha256'] == sha(path), path
        identity = receipt[id_key]
        assert identity not in records, identity
        with np.load(path) as archive:
            scores = archive['scores'].copy()
            supported = archive['supported'].copy()
            assert np.isfinite(scores[supported]).all(), path
            assert np.isnan(np.delete(scores, supported, axis=0)).all(), path
            counts[len(supported)] += 1
            face_support.update(supported.tolist())
            records[identity] = dict(scores=scores, supported=supported,
                exterior_cells_per_face=[int(bits).bit_count() for bits in archive['support_bits']])
            if 'scene_mean' in archive:
                measured = scores[supported].mean(0)
                max_mean_error = max(max_mean_error, float(np.max(np.abs(measured - archive['scene_mean']))))
                assert np.array_equal(measured, archive['scene_mean']), path
                records[identity]['scene_mean'] = archive['scene_mean'].copy()
                records[identity]['horizontal_mean'] = archive['horizontal_mean'].copy()
    return records, dict(files=len(records), kinds=dict(collections.Counter(
        'non_temporal' if identity.startswith('scene:') else 'temporal' for identity in records)),
        supported_face_counts=dict(counts), support_per_face=dict(face_support),
        max_scene_mean_error=max_mean_error, binding=binding, binding_sha256=binding_sha,
        all_receipt_hashes_verified=True, all_supported_scores_finite=True)


def exact_single_vectors(capture_ids, key):
    directory = RELEASE / 'trials/_release_scores' / key / 'captures'
    wanted = set(capture_ids)
    found = {}
    provenance = []
    for path in sorted(directory.glob('captures_[0-9][0-9][0-9].npz')):
        with np.load(path) as archive:
            ids = archive['capture_id']
            positions = np.flatnonzero(np.isin(ids, list(wanted)))
            if not len(positions):
                continue
            mean_path = Path(str(archive['mean_path']))
            means = np.load(mean_path, mmap_mode='r')
            for row in positions:
                identity = int(ids[row])
                assert identity not in found
                found[identity] = np.asarray(means[row], np.float64)
                provenance.append(dict(capture_id=identity, shard=str(path), row=int(row), mean_path=str(mean_path)))
    assert set(found) == wanted, (wanted - set(found))
    return np.stack([found[identity] for identity in capture_ids]), provenance


def info(matrix):
    gram = matrix.T @ matrix
    sign, logdet = np.linalg.slogdet(gram)
    assert sign > 0
    return float(logdet)


def design_for_scores(scores, configuration_projection, original):
    """Use full native geometry; keep geographic, metadata and design columns."""
    i, j = np.triu_indices(len(scores), 1)
    full_squared = np.sum((scores[i] - scores[j]) ** 2, axis=1)
    config = scores @ configuration_projection
    config_squared = np.sum((config[i] - config[j]) ** 2, axis=1)
    assert np.min(full_squared - config_squared) >= -1e-9
    result = original.astype(np.float64).copy()
    result[:, 1] = np.sqrt(np.maximum(0, full_squared - config_squared))
    result[:, 2] = np.sqrt(config_squared)
    return result


def audit(proposal_directory, output):
    proposal = read(proposal_directory / 'proposal.json')
    original = np.load(proposal_directory / 'pair_design_X.npy')
    assert original.shape == (153, 7)
    spheres, sphere_report = check_inventory(BASE / 'sphere_scores', 'scene_id')
    crops, crop_report = check_inventory(LIB / 'temporal/scores', 'endpoint_id')
    binding = sphere_report['binding']
    frozen = read(RELEASE / 'release/freeze.json')
    final = read(RELEASE / 'production/final.json')
    key = frozen['primary']
    item = final['models'][key]
    identity_checks = dict(
        frozen_model=key == binding['model'] == crop_report['binding']['model'],
        axes=sha(item['axes']['axes']) == binding['axes_sha256'],
        visual_state=sha(item['axes']['visual_state']) == binding['visual_state_sha256'],
        sae=sha(ROOT / 'graph_pipeline/outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv/params.pt') == binding['sae_sha256'],
        mask=sha(ROOT / 'scripts/one_off/build_exterior_mask_v1.py') == binding['primary_mask_sha256'],
        cube_recipe=sha(ROOT / 'scripts/one_off/prepare_study_panorama_faces_20261009.py') == binding['sphere_recipe_sha256'])
    for field in ('axes_sha256', 'visual_state_sha256', 'sae_sha256', 'primary_mask_sha256'):
        identity_checks['crop_' + field] = crop_report['binding'][field] == binding[field]
    roles = ROOT / 'graph_pipeline/outputs_v2_vitl_tunnel_filtered_20260924/atom_roles.parquet'
    ledger = read(ROOT / 'graph_pipeline/outputs_v2_vitl_exterior_part_evidence_20260925/contract.json')
    identity_checks['roles_match_frozen_evidence_ledger'] = sha(roles) == ledger['inputs'][str(roles)]
    assert all(identity_checks.values()), identity_checks

    manifests = [BASE / 'sphere_faces' / f'{kind}_manifest.json' for kind in ('temporal', 'non_temporal')]
    manifest_rows = {r['scene_id']: r for path in manifests for r in read(path)['records']}
    assert set(manifest_rows) == set(spheres)
    for identity, row in manifest_rows.items():
        assert sha(row['image']) == row['binding']['panorama_sha256'], identity
        assert all(sha(face['path']) == face['sha256'] for face in row['faces']), identity

    recipes = {}
    for identity, record in spheres.items():
        cube = record['scores']
        supported = record['supported']
        horizontal = [i for i in supported if i < 4]
        c = crops.get(identity)
        recipes[identity] = dict(
            full_sphere=record['scene_mean'],
            horizontal_cube=cube[horizontal].mean(0) if horizontal else None,
            corpus_crop=c['scores'][c['supported']].mean(0) if c is not None and len(c['supported']) else None)

    selected_ids = {p['pair_id'] for p in proposal['pairs']}
    pair_rows = []
    for place in read(LIB / 'review/data.json')['temporal']:
        for pair in place['pairs']:
            before, after = place['before']['id'], pair['after']['id']
            distances = {}
            for recipe in ('corpus_crop', 'horizontal_cube', 'full_sphere'):
                a, b = recipes[before][recipe], recipes[after][recipe]
                distances[recipe] = float(np.linalg.norm(a - b)) if a is not None and b is not None else None
            pair_rows.append(dict(pair_id=pair['id'], municipality=place.get('municipality'),
                selected=pair['id'] in selected_ids, before=before, after=after, distances=distances,
                before_sphere_faces=spheres[before]['supported'].tolist(), after_sphere_faces=spheres[after]['supported'].tolist(),
                before_exterior_cells_per_sphere_face=spheres[before]['exterior_cells_per_face'],
                after_exterior_cells_per_sphere_face=spheres[after]['exterior_cells_per_face']))
    complete = [r for r in pair_rows if all(v is not None for v in r['distances'].values())]
    correlations = {}
    for a, b in [('corpus_crop', 'horizontal_cube'), ('corpus_crop', 'full_sphere'), ('horizontal_cube', 'full_sphere')]:
        x, y = np.array([[r['distances'][a], r['distances'][b]] for r in complete]).T
        correlations[a + '_vs_' + b] = dict(spearman=float(spearmanr(x, y).statistic),
            median_distance_ratio=float(np.median(y / x)), min_distance_ratio=float(np.min(y / x)), max_distance_ratio=float(np.max(y / x)))
    for row in pair_rows:
        row['distance_percentiles_among_complete_pairs'] = {k: float(np.mean([r['distances'][k] <= v for r in complete]))
            for k, v in row['distances'].items() if v is not None}

    singles, provenance = exact_single_vectors([p['capture_id'] for p in proposal['singles']], key)
    with np.load(item['axes']['axes']) as archive:
        Vq = archive['scene_V'][2048:, :].T
    designs = {}
    for recipe in ('corpus_crop', 'horizontal_cube', 'full_sphere'):
        endpoints = [recipes[p[k]][recipe] for p in proposal['pairs'] for k in ('before', 'after')]
        assert all(v is not None for v in endpoints), recipe
        scores = np.concatenate([singles, np.array(endpoints, np.float64)])
        matrix = design_for_scores(scores, Vq, original)
        correlation = np.corrcoef(matrix[:, 1:5].T)
        designs[recipe] = dict(log_det=info(matrix),
            max_abs_difference_from_saved_design=float(np.max(np.abs(matrix - original))),
            content_config_correlation=float(correlation[0, 1]),
            content_geography_correlation=float(correlation[0, 2]), content_environment_correlation=float(correlation[0, 3]),
            ranges={name: [float(matrix[:, i].min()), float(matrix[:, i].max())]
                    for i, name in enumerate(('intercept', 'content', 'configuration', 'geography', 'environment')) if i},
            full_design_rank=int(np.linalg.matrix_rank(matrix)))
    assert designs['corpus_crop']['max_abs_difference_from_saved_design'] < 1e-5, designs['corpus_crop']
    for value in designs.values():
        value['delta_log_det_from_crop'] = value['log_det'] - designs['corpus_crop']['log_det']
    report = dict(audit='frozen scoring identity and temporal recipe sensitivity; CPU only',
        code_sha256=sha(__file__), proposal_sha256=sha(proposal_directory / 'proposal.json'),
        saved_design_sha256=sha(proposal_directory / 'pair_design_X.npy'), frozen_identity_checks=identity_checks,
        sphere_inventory=sphere_report, crop_inventory=crop_report,
        source_hashes_verified=dict(panoramas=len(manifest_rows), cube_faces=6 * len(manifest_rows)),
        pair_inventory_count=len(pair_rows), pairs_with_all_three_recipes=len(complete),
        endpoints_missing_corpus_crop_score=[dict(scene_id=identity,
            affected_pairs=sum(identity in (row['before'], row['after']) for row in pair_rows),
            exterior_cells_per_sphere_face=spheres[identity]['exterior_cells_per_face'])
            for identity in crops if recipes[identity]['corpus_crop'] is None],
        distance_recipe_comparisons=correlations, fixed_panel_design_sensitivity=designs,
        saved_log_det=info(original.astype(np.float64)), selected_pairs=[r for r in pair_rows if r['selected']],
        pair_recipe_distances=pair_rows, single_score_provenance=provenance,
        limitations=[
            'Only temporal endpoint recipe changes; national singles retain their existing corpus-capture means.',
            'Comparing all-six cube faces with national corpus means is a sensitivity, not harmonized full-sphere selection.',
            'Scene means give equal weight to supported faces, including faces with very few exterior cells.',
            'Pairwise design treats 153 judgments as independent and is not a human-study power calculation.',
            'A changed log determinant describes this fixed panel; no recipe-specific optimization was run.'])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(output=str(output), identity_pass=all(identity_checks.values()),
        sphere_files=len(spheres), crop_files=len(crops), recipe_comparisons=correlations,
        design_sensitivity=designs), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--proposal', type=Path, default=STUDY / 'selection')
    parser.add_argument('--output', type=Path, default=STUDY / 'audit_20261011/score_recipe_audit.json')
    args = parser.parse_args()
    audit(args.proposal, args.output)
