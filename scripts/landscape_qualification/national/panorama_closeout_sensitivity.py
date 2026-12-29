"""Post-hoc whole-frame QC sensitivity from already reviewed quartet statistics.

No image/feature inference, reselection, new control matching, or confidence
intervals. The original cohort stays intact. A clean quartet requires all four
frozen frames to pass the outcome-blind whole-image audit.
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
from pathlib import Path
import resource
import time

BASE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/panorama_repeat_expansion_20261229/whole_panorama_fallback')
OUT = BASE / 'closeout'
QC = OUT / 'visual_qc'
ALLOWED = {'clear_exterior', 'exclude_tunnel_interior', 'exclude_corrupt_unusable', 'ambiguous'}


def bound_read(path):
    raw = path.read_bytes()
    return json.loads(raw), {'path': str(path), 'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}


def summarize(rows):
    if not rows:
        return {'n_quartets': 0, 'alignment': None}
    groups = collections.defaultdict(list)
    for row in rows:
        groups[row['component']].append(row)
    sum_c = math.fsum(r['C'] for r in rows)
    sum_d = math.fsum(r['D'] for r in rows)
    means = [(math.fsum(r['C'] for r in v)/len(v), math.fsum(r['D'] for r in v)/len(v)) for v in groups.values()]
    largest = min(groups, key=lambda k: (-len(groups[k]), k))
    rest = [r for r in rows if r['component'] != largest]
    rest_d = math.fsum(r['D'] for r in rest)
    group_d = math.fsum(d for c, d in means)
    same = math.fsum(r['same_place_across_visit_sqdist_mean'] for r in rows)/len(rows)
    different = sum_d/len(rows)
    return {'n_quartets': len(rows), 'n_local_components': len(groups),
            'positive_C': sum(r['C'] > 0 for r in rows), 'sum_C': sum_c, 'sum_D': sum_d,
            'alignment': sum_c/sum_d if sum_d else None,
            'equal_component_alignment': math.fsum(c for c, d in means)/group_d if group_d else None,
            'largest_component': largest, 'largest_component_n': len(groups[largest]),
            'omit_largest_alignment': math.fsum(r['C'] for r in rest)/rest_d if rest_d else None,
            'mean_same_place_across_visit_sqdist': same,
            'mean_different_place_within_visit_sqdist': different,
            'same_place_over_different_place_sqdist': same/different if different else None}


def main():
    start = time.monotonic()
    resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
    resource.setrlimit(resource.RLIMIT_AS, (512 * 2**20, 512 * 2**20))
    source, sb = bound_read(BASE/'analysis/whole_panorama_results.json')
    prep, pb = bound_read(BASE/'prepare/manifest.json')
    mapping, mb = bound_read(QC/'root_mapping.json')
    labels_doc, lb = bound_read(QC/'review_labels.json')
    receipt, rb = bound_read(QC/'review_receipt.json')
    labels = labels_doc if isinstance(labels_doc, list) else labels_doc['labels']
    by_id = {r['audit_id']: r for r in labels}
    assert len(labels) == len(by_id) == 320
    assert receipt['labeled_count'] == 320 and set(receipt['sheets_seen']) == {f'sheet_{i:02d}.png' for i in range(1, 41)}
    assert set(by_id) == {r['audit_id'] for r in mapping['rows']}
    assert mapping['source_sha256'] == pb['sha256']
    assert all(r['disposition'] in ALLOWED and r.get('observation') and r.get('sheet_seen') for r in labels)
    by_key = {r['capture_key']: by_id[r['audit_id']] for r in mapping['rows']}
    assert set(by_key) == {r['capture_key'] for r in prep['frames']}
    quartet_flags = []
    for q in prep['quartets']:
        flagged = [{'capture_key': k, **by_key[k]} for k in q['keys'] if by_key[k]['disposition'] != 'clear_exterior']
        quartet_flags.append({'quartet_id': q['quartet_id'], 'clean': not flagged, 'flags': flagged})
    clean = {r['quartet_id'] for r in quartet_flags if r['clean']}
    all_ids = {q['quartet_id'] for q in prep['quartets']}
    assert len(all_ids) == 80
    rows = source['per_quartet']
    assert len(rows) == 960 and len({(r['quartet_id'],r['model'],r['mode']) for r in rows}) == 960
    summaries = []
    for model in ('dino', 'aim', 'vjepa2'):
        for mode in ('all8', 'even4', 'odd4', 'seam0'):
            cell = [r for r in rows if r['model'] == model and r['mode'] == mode]
            assert {r['quartet_id'] for r in cell} == all_ids
            for name, selected in [('original_frozen_cohort', cell),
                                   ('whole_frame_clear_exterior', [r for r in cell if r['quartet_id'] in clean]),
                                   ('flagged_or_ambiguous', [r for r in cell if r['quartet_id'] not in clean]),
                                   ('clear_exterior_same_calendar_month', [r for r in cell if r['quartet_id'] in clean and r['same_calendar_month']]),
                                   ('clear_exterior_both_offsets_le_3m', [r for r in cell if r['quartet_id'] in clean and r['both_offsets_le_3m']])]:
                summaries.append({'model': model, 'mode': mode, 'subset': name, **summarize(selected)})
    checks = []
    for s in summaries:
        if s['subset'] != 'original_frozen_cohort': continue
        matches = [r for r in source['summaries'] if r.get('filters', {}).get('model') == s['model'] and r.get('filters', {}).get('mode') == s['mode'] and r.get('n_quartets', r.get('n')) == 80]
        assert matches, (s['model'], s['mode'])
        for old in matches:
            assert abs(old['alignment'] - s['alignment']) < 1e-12
        checks.append({'model':s['model'],'mode':s['mode'],'alignment_reconciled':True})
    kept_controls = [r for r in source['finite_between_quartet'] if r['quartet_id'] in clean and r['successor_quartet_id'] in clean]
    result = {'schema':'whole_panorama_closeout_qc_sensitivity_v1', 'status':'complete',
              'design':'post_hoc_clean_subset_of_frozen_cohort; no inferential null or population uncertainty',
              'inputs':[sb,pb,mb,lb,rb], 'frame_dispositions':dict(collections.Counter(r['disposition'] for r in labels)),
              'quartet_counts':{'original':80,'clear_exterior':len(clean),'flagged_or_ambiguous':80-len(clean)},
              'quartet_flags':quartet_flags, 'summaries':summaries,
              'checks':checks, 'unchanged_control_rows_with_both_quartets_clear':len(kept_controls),
              'control_policy':'Only already-defined control pairs eligible at both ends survive; no rematching or p-values.',
              'limits':['Audit labels do not certify absence of acquisition/nadir/vehicle effects.',
                        'Local components are not established independent acquisition campaigns.',
                        'Original full-cohort results remain authoritative for the frozen design; clean subset is post-hoc.'],
              'wall_seconds':time.monotonic()-start, 'maxrss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    path = OUT/'qc_sensitivity.json'
    path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'path':str(path),'counts':result['quartet_counts'],'dispositions':result['frame_dispositions']}))


if __name__ == '__main__':
    main()
