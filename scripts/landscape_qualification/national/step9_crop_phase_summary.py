"""Finite summaries of saved Step 9 crop-phase distances, without model fitting.

References average both same-month place pairs over every prescribed phase pair.
Missing outcomes are not zero, and every required quartet row must be present.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics


ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_crop_phase_20261230')
PHASES = (0, 22.5, 45)
PAIRS = ((0, 22.5), (0, 45), (22.5, 45))


def unit_distance(d, norm_a, norm_b):
    if norm_a <= 0 or norm_b <= 0:
        return None
    value = 2 - (norm_a * norm_a + norm_b * norm_b - d) / (norm_a * norm_b)
    if value < -1e-8 or value > 4 + 1e-8:
        raise ValueError('Invalid unit-feature squared distance')
    return max(0.0, min(4.0, value))


def unit_kernel_distance(cross, aa, bb):
    if aa <= 0 or bb <= 0:
        return None
    value = 2 - 2 * cross / (math.sqrt(aa) * math.sqrt(bb))
    if value < -1e-8 or value > 4 + 1e-8:
        raise ValueError('Invalid unit-feature kernel squared distance')
    return max(0.0, min(4.0, value))


def block_metrics(block):
    if block is None:
        return {}
    result = {}
    for name, distance_key, norm_key in (
        ('content', 'content_l0_m0_squared', 'content'),
        ('vertical1', 'vertical_l1_m0_squared', 'vertical_l1'),
        ('vertical2', 'vertical_l2_m0_squared', 'vertical_l2'),
    ):
        d = block[distance_key]
        result[name + '/raw'] = d
        result[name + '/unit'] = block['unit_features'][norm_key]
    for name in ('K2', 'K3'):
        k = block['configuration'][name]
        result[name + '/raw'] = k['distance_squared']
        aa, bb = k['self_a'], k['self_b']
        result[name + '/unit'] = unit_kernel_distance(k['cross'], aa, bb)
    return result


def metrics(row):
    result = {}
    for band in ('primary', 'inner25'):
        for support in ('unmasked_geometry', 'exterior'):
            b = row['blocks'][band][support]
            families = {name: b[name] for name in ('regional_dense', 'national_sparse_all_channels')}
            families.update({form + '_CLS_L' + layer: block
                             for layer, forms in b['cls_attention_by_layer'].items()
                             for form, block in forms.items()})
            for family, block in families.items():
                for key, value in block_metrics(block).items():
                    result['/'.join((band, support, family, key))] = value
        for key, value in block_metrics(row['blocks'][band]['support_indicator']).items():
            result['/'.join((band, 'full_band', 'support_indicator', key))] = value
    result['secondary/global_ViTL/raw'] = row['blocks']['four_face_global_vitl_secondary_squared']
    return result


def summarize(data, roles):
    rows = data['rows']
    if len(rows) != 864 or data['row_count'] != len(rows):
        raise ValueError('Expected 432 reference, 288 phase and 144 resolution rows')
    grouped = defaultdict(list)
    seen = set()
    metric_names = set()
    for row in rows:
        kind = row['kind']
        width = row.get('width')
        key = (kind, row['quartet'], width, row['phase_a'], row['phase_b'], row['capture_a'], row['capture_b'])
        if key in seen:
            raise ValueError('Duplicate comparison identity')
        seen.add(key)
        measured = metrics(row)
        metric_names.update(measured)
        grouped[kind, row['quartet'], width].append((row, measured))
    counts = {kind: sum(1 for r in rows if r['kind'] == kind) for kind in (
        'between_place_cross_phase_reference', 'same_image_physical_phase', 'same_image_resolution')}
    if sorted(counts.values()) != [144, 288, 432]:
        raise ValueError('Unexpected comparison inventory')
    output, missing = [], []
    for qi, role in enumerate(roles['quartets']):
        for kind, widths, pairs in (
            ('same_image_physical_phase', (1024, 512), PAIRS),
            ('same_image_resolution', (1024, 512), tuple((p, p) for p in PHASES)),
        ):
            for reference_width in widths:
                ref = grouped['between_place_cross_phase_reference', qi, reference_width]
                if len(ref) != 18:
                    raise ValueError('Incomplete prescribed reference inventory')
                width = reference_width if kind == 'same_image_physical_phase' else None
                candidates = grouped[kind, qi, width]
                for pa, pb in pairs:
                    selected = [(r, m) for r, m in candidates if r['phase_a'] == pa and r['phase_b'] == pb]
                    if len(selected) != 4 or sorted(r['capture_a'] for r, _ in selected) != [0, 1, 2, 3]:
                        raise ValueError('Incomplete prescribed within-image inventory')
                    for metric in sorted(metric_names):
                        base = dict(kind=kind, quartet=qi, quartet_id=role['quartet_id'],
                                    component=role['local_dependency_component'], reference_width=reference_width,
                                    phase_a=pa, phase_b=pb, metric=metric)
                        a = [m.get(metric) for _, m in selected]
                        b = [m.get(metric) for _, m in ref]
                        if any(v is None or not math.isfinite(v) for v in a + b):
                            missing.append({**base, 'reason': 'undefined required within-image or reference block'})
                            continue
                        n, d = statistics.fmean(a), statistics.fmean(b)
                        phase_refs = [statistics.fmean([m[metric] for r, m in ref
                                                       if r['phase_a'] == p and r['phase_b'] == q])
                                      for p in PHASES for q in PHASES]
                        output.append({**base, 'within_image_mean_squared': n,
                                       'reference_all_phase_pairs_mean_squared': d,
                                       'reference_phase_pair_min': min(phase_refs),
                                       'reference_phase_pair_max': max(phase_refs),
                                       'reference_phase_pairs': phase_refs,
                                       'ratio': n / d if d > 0 else None})
    aggregation = defaultdict(list)
    for row in output:
        key = tuple(row[k] for k in ('kind', 'reference_width', 'phase_a', 'phase_b', 'metric'))
        aggregation[key].append(row)
    aggregates = []
    for key, selected in sorted(aggregation.items()):
        base = dict(zip(('kind', 'reference_width', 'phase_a', 'phase_b', 'metric'), key))
        n = sum(x['within_image_mean_squared'] for x in selected)
        d = sum(x['reference_all_phase_pairs_mean_squared'] for x in selected)
        phase_d = [sum(x['reference_phase_pairs'][j] for x in selected) for j in range(9)]
        ratios = [x['ratio'] for x in selected if x['ratio'] is not None]
        aggregates.append({**base, 'quartets': len(selected),
                           'local_components': len({x['component'] for x in selected}),
                           'numerator_sum': n, 'denominator_sum': d,
                           'ratio_of_sums': n / d if d > 0 else None,
                           'reference_phase_pair_denominator_sums': phase_d,
                           'ratio_across_reference_phase_pairs': [n / x if x > 0 else None for x in phase_d],
                           'quartet_ratio_range': [min(ratios), max(ratios)] if ratios else None})
    return {'schema': 'step9_crop_phase_summary/1', 'comparison_inventory': counts,
            'reference_rule': 'Mean of both same-month place pairs across all nine prescribed phase combinations; no optimized phase.',
            'resolution_reference_rule': 'Report high and low resolution references separately for the same within-image change.',
            'weighting': 'Equal weight per complete quartet; unavailable blocks excluded explicitly, never imputed.',
            'limits': ['Development sensitivity, not a place effect or national validation.',
                       'Exterior descriptors use their own admitted support; this is not an angular-intersection correction.',
                       'Ratios are scale diagnostics, not error fractions or universal pass thresholds.',
                       'Local components are not certified independent campaigns.',
                       'Unit-feature results change the metric and are a separate sensitivity.',
                       'One-channel CLS/support unit content is constant for positive values; unit vertical terms are sign-only. These are algebraic diagnostics, not stability evidence.'],
            'aggregates': aggregates, 'quartet_results': output, 'undefined_quartet_blocks': missing}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    path = args.root / 'run/analysis.json'
    raw = path.read_bytes()
    result = summarize(json.loads(raw), json.loads((args.root / 'role_binding.json').read_text()))
    result['analysis_sha256'] = hashlib.sha256(raw).hexdigest()
    output = args.root / 'summary.json'
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'output': str(output), 'aggregates': len(result['aggregates']),
                      'quartet_results': len(result['quartet_results']),
                      'undefined_quartet_blocks': len(result['undefined_quartet_blocks'])}))


if __name__ == '__main__':
    main()
