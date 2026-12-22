"""Build a private website preview from one preserved engineering example.

Reads six exact photo records and tiny saved score matrices. No site search,
model inference, eligibility change or publication is performed. This fixture
must never serve as the final release manifest.
"""
from pathlib import Path
import json
import shutil
import numpy as np
from study_sets_package import ROOT, package, sha

OUT = ROOT / 'outputs/human_study_20261001/full_database_sets_20261014'
DATA = Path('/media/jubooz/EXTERNAL_2/human_study_full_database_sets_20261014')
NAT = Path('/media/jubooz/DISK_4/study_panel_20261010/national')
RUN = OUT / 'run_T3_quality_vehicle_pano_summer'
PREVIEW = OUT / 'website_preview'


def build():
    PREVIEW.mkdir(parents=True, exist_ok=True)
    snapshot = PREVIEW / 'evidence'
    snapshot.mkdir(exist_ok=True)
    facts_source = RUN / 'SELECTION_FACTS.json'
    facts_path = snapshot / 'SELECTION_FACTS.json'
    # Freeze the engineering example for presentation checks. Live engineering
    # facts may advance later; do not silently replace this review fixture.
    if not facts_path.exists():
        shutil.copy2(facts_source, facts_path)
    facts = json.loads(facts_path.read_text())
    photos_path = RUN / 'pass_22/PHOTOS.json'
    photos = json.loads(photos_path.read_text())
    by_id = {r['capture_id']: r for r in photos['records']}
    example = facts['worked_example']
    ids = [x['capture_id'] for x in example['images'][:6]]
    assert ids == [99345, 119570, 7586, 416675, 425120, 350834]
    lookup = np.load(DATA / 'capture_to_national_row.npy', mmap_mode='r')
    bfs = np.load(DATA / 'municipality_bfs.npy', mmap_mode='r')
    usable = np.load(NAT / 'usable.npy', mmap_mode='r')
    typology = json.loads((OUT / 'BFS_TYPOLOGY_SOURCE.json').read_text())['municipalities']
    coverage = {r['capture_id']: r for r in json.loads((OUT / 'PHOTO_COVERAGE_REVIEW.json').read_text())['records']}
    assets = {}

    def asset(path):
        p = Path(path)
        name = 'media/' + sha(p)[:20] + p.suffix.lower()
        assets[name] = {'source': str(p), 'sha256': sha(p)}
        return name

    singles = []
    for cid in ids:
        r = by_id[cid]
        assert r['validation']['status'] == 'matched'
        photo = r['photo']
        row = int(lookup[cid])
        visible = coverage[cid]
        files = []
        for v in photo['views']:
            if v['status'] != 'available':
                continue
            assert v['identity_status'] == 'identical'
            source = Path(photos['photo_root']).parent / v['file']
            files.append({'file': asset(source), 'caption': f"Original camera view {v['global_index']}; {v['n_usable']} retained cells. Display copy: {v['image_transform']}"})
        singles.append({
            'capture_id': cid, 'name': typology[str(int(bfs[row]))]['name'],
            'e': photo['e'], 'n': photo['n'], 'source': photo['source'].title(),
            'date': photo['views'][0].get('capture_date', '')[:10],
            'pano_id': photo['views'][0].get('pano_id'),
            'supported_views': photo['supported_views'], 'usable_cells': float(usable[row]),
            'morphology': 'Photographed urban' if visible['visible_urban'] else ('Photographed periurban' if visible['visible_periurban'] else 'Exterior scene'),
            'media': {'kind': 'original_views', 'files': files},
            'study_role': 'Preserved engineering example for checking the website layout. A final site-specific comparison rationale is still required.',
            'access_note': 'Historical imagery has been reviewed. Current pedestrian access and an exact safe recording position still need confirmation.',
            'limits': ['Not a final recommendation. The preview does not establish completed source, season or recipe sensitivity.'],
        })
    old_assets_path = ROOT / 'outputs/human_study_20261001/urban_revision_20261014/assets/ASSETS.json'
    old = json.loads(old_assets_path.read_text())
    endpoints = {e['profile_row']: e for e in old['temporal_endpoints']}
    pairs = []
    for before_row, after_row in ((119, 120), (406, 407)):
        rec = next(p for p in old['temporal_pairs'] if p['before_row'] == before_row and p['after_row'] == after_row)
        eps = []
        for role, row in (('before', before_row), ('after', after_row)):
            e = endpoints[row]
            eps.append({
                'scene_id': e['scene_id'], 'name': e['municipality'] + ' · ' + role,
                'e': e['e'], 'n': e['n'], 'source': e['source'].title(), 'date': e['date'][:10],
                'media': {'kind': 'panorama', 'files': [{'file': asset(e['panorama']['path']), 'caption': 'Source-derived, level-corrected panorama with north at the centre. Exact approved temporal endpoint.'}]},
                'supported_views': e['score']['view_count'], 'usable_cells': None,
                'study_role': 'One endpoint of the user-approved construction-change comparison.',
                'access_note': 'The panorama is historical. Field recapture requires a current safe standing position and access check.',
                'limits': ['Environmental and geographic-model context is held at the common pair location; it is not a measured before-year environment.'],
            })
        pairs.append({
            'pair_id': rec['pair_id'], 'name': rec['municipality'], 'before': eps[0], 'after': eps[1],
            'rationale': f"The geospatial construction screen records {rec['building_count']} nearby buildings dated {', '.join(map(str, rec['years']))}, totalling {rec['building_area']:,.0f} m² of registered building area. The approved camera positions are {rec['separation']:.2f} m apart.",
            'limits': 'The building register guides the comparison; visibility is checked in the photographs. Lighting, season, viewpoint and other changes remain possible influences. Worben’s before image was captured on 3 September, outside the June–August rule used for single scenes.' if before_row == 406 else 'The building register guides the comparison; visibility is checked in the photographs. Lighting, season, viewpoint and other changes remain possible influences.',
        })
    measurement_names = ['content', 'configuration', 'environment', 'geography']
    scenarios = []
    for s in example['scenarios']:
        value = max(0., float(np.linalg.eigvalsh(np.asarray(s['information_matrix']))[0]))
        assert abs(value - s['minimum_eigenvalue']) < 1e-10
        scenarios.append({'design': s['design'], 'ratio': s['covariance_ratio'], 'value': value})
    assert abs(min(s['value'] for s in scenarios) - example['set_score']) < 1e-10
    labels = [s['name'] for s in singles] + ['Hombrechtikon before', 'Hombrechtikon after', 'Worben before', 'Worben after']
    sample_pairs = [p for p in example['pairs'] if (p['i'], p['j']) in ((0, 1), (1, 4), (6, 7), (8, 9))]
    public = {
        'schema': 'landscape-human-study-sets-v1', 'release_id': 'private-layout-preview-pass22',
        'status_text': 'Unfinished local layout preview', 'readiness': {'ready_for_publication': False},
        'sets': [{
            'id': 'option-a', 'label': 'Option A · layout example', 'score': example['set_score'],
            'review_status': 'Historical proposal; final checks pending', 'singles': singles, 'temporal_pairs': pairs,
            'rationale': 'A preserved six-scene proposal, shown with both approved temporal pairs to check the complete-set presentation.',
            'comparison_note': 'This preview tests the page and the explanation. It is not the corrected final menu.',
        }],
        'population': [
            {'label': 'Canonical capture records', 'count': facts['population']['canonical_capture_records']},
            {'label': 'With frozen model scores; all accounted in the search', 'count': 9570939},
            {'label': 'Without frozen model scores; not numerically searchable here', 'count': 374452},
            {'label': 'Whole 1,024 m environmental window inside Switzerland', 'count': 8853769},
            {'label': 'Complete environmental measurements', 'count': 8815705},
            {'label': 'Inside the window but missing environmental measurements; excluded from complete-case ranking', 'count': 38064},
        ],
        'eligibility': [
            {'rule': 'At least 39 retained cells out of 64, averaged over supported views', 'reason': 'Require enough usable exterior image material. This legacy threshold does not by itself certify landscape content.', 'remaining': 8050070},
            {'rule': 'Outside 20 m of mapped motorway, motorway-link, trunk and trunk-link roads', 'reason': 'Screen likely problems for pedestrian field recording. Other unsafe roads can remain.', 'remaining': 5480786},
            {'rule': 'Google or Apple panorama source', 'reason': 'Use comparable panorama sources. It excludes other usable sources and does not guarantee four supported views.', 'remaining': 997694},
            {'rule': 'June, July or August', 'reason': 'Reduce season differences among the six singles. This is not a quality test; the approved temporal pairs are retained separately.', 'remaining': 566900},
            {'rule': 'Leading-512 profile norm no higher than 0.628128084', 'reason': 'Remove the most extreme 0.5% in this tier under a legacy outlier rule. Some unusual real landscapes may be lost.', 'remaining': 564065},
            {'rule': 'Exact-image review exclusions', 'reason': 'Applied separately and updated with evidence. Current counts will be bound to the final release.', 'remaining': None},
        ],
        'scales': [
            {'label': 'Content', 'definition': 'Square root of full profile squared distance minus configuration squared distance', 'value': facts['measurements']['scale']['values']['content']},
            {'label': 'Configuration', 'definition': 'Euclidean distance in the 64 configuration coordinates', 'value': facts['measurements']['scale']['values']['configuration']},
            {'label': 'Environment', 'definition': 'Root-mean-square difference in ten national percentile measurements', 'value': facts['measurements']['scale']['values']['environment']},
            {'label': 'Geographic prediction', 'definition': 'Euclidean distance in eight coordinates representing the frozen geographic prediction', 'value': facts['measurements']['scale']['values']['geography']},
        ],
        'worked_example': {
            'label': 'the preserved Option A engineering example',
            'explanation': 'These four rows show how individual comparisons enter the calculation. The construction pairs have changing visual profiles but unchanged mapped context in this design.',
            'pair_rows': [{'label': labels[p['i']] + ' / ' + labels[p['j']], 'values': [p['scaled_distances'][k] for k in measurement_names]} for p in sample_pairs],
            'scenarios': scenarios, 'score': example['set_score'],
            'limit': 'The six saved 4 × 4 matrices were independently recalculated for this website example. That arithmetic check does not complete the review of the candidate set.',
        },
        'checks': [
            {'status': 'Completed engineering evidence', 'title': 'Population and arithmetic', 'detail': 'Full scored-population accounting and comparisons against direct score calculations are recorded. Each rule revision needs its own bound completion evidence.'},
            {'status': 'In progress', 'title': 'Photographs and coverage', 'detail': 'Exact images are being checked. Municipal urban labels have repeatedly described rural-looking capture points; those labels are corrected after photographic review.'},
            {'status': 'Pending final release', 'title': 'Geography and field recording', 'detail': 'Final coordinates, frozen geographic predictions, access evidence and recording limitations must be checked for the delivered options.'},
            {'status': 'Not yet tested with participants', 'title': 'Human relevance', 'detail': 'The score does not establish perceptual meaning, attention, EEG or affective effects. Familiarity is participant-specific.'},
        ],
        'sensitivities': [
            {'label': 'Remove the summer-only restriction', 'result': 'Search and photographic review in progress; 992,705 captures before exact-image exclusions', 'interpretation': 'Tests dependence on restricting the six singles to June–August.'},
            {'label': 'Admit Mapillary panoramas as well', 'result': 'Search in progress; 709,490 summer captures before exact-image exclusions', 'interpretation': 'Tests dependence on the Google/Apple source restriction.'},
            {'label': 'Temporal image-scoring recipe', 'result': 'Final-set comparison pending', 'interpretation': 'Tests whether original camera crops, horizontal views or full-sphere scoring change the complete-set result.'},
            {'label': 'Geographic spacing', 'result': 'No 1 km minimum separation imposed', 'interpretation': 'Actual finalist distances and recording implications must be reported.'},
        ],
    }
    manifest = {'public': public, 'assets': assets, 'evidence_bindings': [
        {'path': str(p), 'sha256': sha(p)} for p in (facts_path, photos_path, old_assets_path)
    ]}
    path = PREVIEW / 'SOURCE_MANIFEST.json'
    path.write_text(json.dumps(manifest, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    receipt = package(path, PREVIEW / 'stage', preview=True, backup_root=PREVIEW / 'restore')
    (PREVIEW / 'PACKAGE_CHECKS.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({'preview': str(PREVIEW / 'stage/tool/index.html'), 'sets': receipt['sets'], 'assets': len(assets), 'publication_ready': False}))


if __name__ == '__main__':
    build()
