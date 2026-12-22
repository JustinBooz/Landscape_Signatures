#!/usr/bin/env python3
"""Append reviewed urban candidates, preserving the accepted study asset rows."""
import copy
from datetime import datetime, timezone
from pathlib import Path
import json
import numpy as np
import human_study_set_assets_20261014 as a

ROOT = a.ROOT
BASE = ROOT / 'outputs/human_study_20261001'
OLD = BASE / 'reselection_20261013/sets_10images/ASSETS.json'
OUT = BASE / 'urban_revision_20261014'


def main():
    inputs = {}
    old = a.load(OLD, inputs)
    ctx = a.load(OUT / 'context/CONTEXT.json', inputs)
    audit = a.load(OUT / 'URBAN_PHOTO_AUDIT.json', inputs)
    nominees = a.load(OUT / 'URBAN_NOMINEES.json', inputs)
    assert old['complete'] and ctx['complete'] and audit['complete']
    assert ctx['model'] == old['model']
    ids = ctx['capture_ids']
    records = {r['capture_id']: r for r in audit['records']}
    meta = {r['capture_id']: r for r in nominees['nominees']}
    assert set(ids) == set(records) == set(meta)
    refs, cached_geo, xy, reference = a.reference_environment(inputs, ids)
    assert reference == old['environment_reference']
    raw = np.asarray([a.env_single(s) for s in ctx['sites']], dtype=np.float64)
    rank = np.full_like(raw, np.nan)
    for j, ref in enumerate(refs):
        v = raw[:, j]
        ok = np.isfinite(v)
        rank[ok, j] = (np.searchsorted(ref, v[ok], 'left') + np.searchsorted(ref, v[ok], 'right')) / (2 * len(ref))
    for name, b in ctx['arrays'].items():
        assert a.sha(OUT / 'context' / name) == b['sha256']
    extras = {
        'profiles.npy': np.load(OUT/'context/exact_profile.npy').astype(np.float64),
        'configuration64.npy': np.load(OUT/'context/configuration64.npy'),
        'environment_raw10.npy': raw, 'environment_rank10.npy': rank,
        'capture_xy.npy': xy, 'site_xy.npy': xy, 'geographic8.npy': cached_geo,
    }
    target = OUT / 'assets'; target.mkdir(exist_ok=True)
    result = copy.deepcopy(old)
    result['inputs'].update(inputs)
    result['arrays'] = {}
    for name, extra in extras.items():
        binding = old['arrays'][name]
        assert a.sha(binding['path']) == binding['sha256']
        before = np.load(binding['path'])
        combined = np.concatenate([before, extra], axis=0)
        assert np.array_equal(combined[:len(before)], before, equal_nan=True)
        result['arrays'][name] = a.save_array(target/name, combined)
    for i, cid in enumerate(ids):
        r, m, site = records[cid], meta[cid], ctx['sites'][i]
        assert site['capture_id'] == cid
        point = [site['canonical']['capture_e'], site['canonical']['capture_n']]
        assert np.max(np.abs(xy[i] - point)) < 1e-7
        assert site['boundary']['whole_1024m_window_inside']
        pics = []
        for p in r['photographs']:
            assert a.sha(p['path']) == p['image_sha256']
            pics.append(dict(p, exists=True, bytes=Path(p['path']).stat().st_size,
                verification='Exact supported image identity and displayed JPEG SHA-256 verified',
                capture_date=r['capture_dates'][0]))
        result['singles'].append(dict(
            id=f'capture:{cid}', capture_id=cid, profile_row=old['row_count']+i,
            place_id=f'capture:{cid}', e=point[0], n=point[1],
            label=m['municipality'], municipality=[m['municipality']], canton=m['canton'],
            source=r['source'], capture_dates=r['capture_dates'], description=r['visible_content_reviewed_now'],
            nomination=dict(pattern_id='URBAN_COVERAGE', role='coverage_addition', meaning='User-requested coverage expansion; measured building/population context followed by exact photo review, not a national conjunction stratum'),
            photos=pics, cautions=r['cautions'], visual_review=r,
            flags=dict(rail_vehicle_visible=r['rail_vehicle_viewpoint'], enclosed_interior=r['enclosed_interior'],
                night_or_black=r['night_or_black'], entire_capture_unusable=r['whole_capture_unusable'],
                no_individual_view_matches_nominated_role=False, constituent_mean_contains_joint_view=False,
                missing_photograph=False),
            exact_border=site['boundary'], retained_support_fraction=m['support_fraction'],
            access_summary='Exact road/access lookup is recorded separately in STREET_ACCESS.json; safe stationary field position remains to be checked.',
            access_evidence=[], map_url=f'https://map.geo.admin.ch/?E={point[0]:.2f}&N={point[1]:.2f}&zoom=11',
            geographic_status='Exact frozen geographic prediction in the separately bound complete sidecar; cached quantized values retained in original-format geographic8.npy',
            current_environment_source=inputs[str(OUT/'context/CONTEXT.json')], source_dates=site['source_dates']))
    old_geo = BASE/'set_design_10_20261013/geography/geographic8.npy'
    new_geo = OUT/'geography/geographic8.npy'
    done = a.load(OUT/'geography/DONE.json', inputs)
    assert done['complete']
    og, ng = np.load(old_geo), np.load(new_geo)
    assert og.shape == (440,8) and ng.shape == (12,8)
    full = np.vstack([og, ng]); assert np.isfinite(full).all()
    result['complete_geographic_sidecar'] = a.save_array(target/'geographic_complete8.npy', full)
    result['inputs'].update(inputs)
    result['inputs']['original_exact_geography'] = a.bind(old_geo)
    result['inputs']['new_exact_geography'] = a.bind(new_geo)
    result.update(schema='human-study-urban-expanded-assets-v1', row_count=452, single_count=75,
        no_model_inference=False, no_model_fit=True, no_gpu=True, no_network=True,
        created_at=datetime.now(timezone.utc).isoformat(), code_sha256=a.sha(__file__))
    result['expansion'] = dict(original_asset_binding=a.bind(OLD), original_rows_unchanged=440,
        new_ids=ids, fixed_environment_reference=True, exact_geography_cpu_only=12,
        exact_geography_receipt=a.bind(OUT/'geography/DONE.json'),
        scope='12 measured urban nominees appended to the original reviewed pool; not exhaustive national optimization',
        photo_audit=a.bind(OUT/'URBAN_PHOTO_AUDIT.json'), nomination=a.bind(OUT/'URBAN_NOMINEES.json'))
    a.save_json(target/'ASSETS.json', result)
    print(json.dumps(dict(complete=True, rows=452, single_count=75, assets=str(target/'ASSETS.json'))))


if __name__ == '__main__':
    main()
