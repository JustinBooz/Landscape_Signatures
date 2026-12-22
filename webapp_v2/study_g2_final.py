"""Publish the adopted G2 sites from the immutable October selection evidence."""
from datetime import datetime, timezone
from pathlib import Path
import copy
import hashlib
import json
import shutil

from study_geographic_restore import media_fields, public_path, sha, source_path, update_headers

TEMPLATE = Path(__file__).with_name('study_g2_final') / 'index.html'
DISPLAY_ORDER = [416675, 350834, 7586, 404345, 476698, 312384]
DISPLAY_NAMES = {
    '416675': 'Zürich', '350834': 'Weinfelden', '7586': 'Hoffeld',
    '404345': 'Erstfeld', '476698': 'Geneva · Confignon',
    '312384': 'Basel · Frenkendorf',
}


def package(stage, *, release_pointer, receipt_path=None):
    stage = Path(stage).resolve()
    release_pointer = Path(release_pointer).resolve()
    release = json.loads(release_pointer.read_text())
    source = Path(release['source_directory'])
    for filename, expected in release['source_sha256'].items():
        if sha(source / filename) != expected:
            raise ValueError('Changed preserved source: ' + filename)
    original = json.loads((source / 'evidence.json').read_text())
    if {ref for _, _, ref in media_fields(original)} != set(release['asset_sha256']):
        raise ValueError('Preserved asset allowlist mismatch')
    selected = next(o for o in original['options'] if o['id'] == 'g2')
    if set(selected['state']) != set(DISPLAY_ORDER):
        raise ValueError('Final G2 capture identities changed')
    if {p['id'] for p in original['pairs']} != {'T03', 'T04'}:
        raise ValueError('Final temporal identities changed')
    if stage.is_relative_to(source) or any(stage.is_relative_to(Path(p))
            for p in release['asset_source_roots'].values()):
        raise ValueError('Cannot overwrite preserved sources')
    data = {
        'schema': 'human-study-sites',
        'selection_status': 'Selected human-study sites',
        'selection': {k: copy.deepcopy(selected[k]) for k in ('state', 'score', 'geography')},
        'display_order': DISPLAY_ORDER,
        'display_names': DISPLAY_NAMES,
        'scenes': {str(i): copy.deepcopy(original['scenes'][str(i)]) for i in DISPLAY_ORDER},
        'pairs': copy.deepcopy(original['pairs']),
        'sensitivity': copy.deepcopy(next(x for x in original['sensitivity'] if x['id'] == 'g2')),
        'provenance': {
            'source_sha256': release['source_sha256'],
            'record': 'Selected capture identities, measurements and original image bytes.',
        },
    }
    data['sensitivity'].pop('id', None)
    for key in ('boundary', 'distance_scales', 'eligibility'):
        data[key] = copy.deepcopy(original[key])
    data['population'] = {k: original['population'][k] for k in
                          ('all_scored_captures', 'eligible_captures', 'source_shards')}
    data['method'] = {
        'score_scope': 'Six singles, 15 pairs; four temporal endpoints excluded.',
        'geographic_objective': 'Mean nearest-other-single distance in EPSG:2056.',
        'minimum_score': original['options'][0]['score'],
        'fixed_single': 404345,
        'coverage': 'At least one urban and one settlement-edge scene.',
        'search': 'Two sequential rounds of complete eligible-population one-site exchanges.',
        'covariance_ratios': [0, 0.3, 1],
    }
    for scene in data['scenes'].values():
        # These inherited sentences describe earlier sets containing Russikon
        # or Münchwilen, so they cannot describe the adopted G2 set.
        scene.pop('study_role', None)
    images = {}
    for record, field, reference in media_fields(data):
        origin = source_path(reference, release)
        expected = release['asset_sha256'][reference]
        if sha(origin) != expected or origin.stat().st_size >= 25 * 1024**2:
            raise ValueError('Invalid selected image: ' + reference)
        destination = public_path(reference)
        images[destination.lstrip('/')] = (origin, expected)
        record[field] = destination
    data['provenance']['published_image_sha256'] = {p: h for p, (_, h) in images.items()}
    html = TEMPLATE.read_text()
    if html.count('/*DATA*/') != 1:
        raise ValueError('Expected one data insertion point')
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False).replace('<', '\\u003c')
    html = html.replace('/*DATA*/', 'window.STUDY_SITES=' + encoded + ';')
    if '\u2014' in TEMPLATE.read_text():
        raise ValueError('Public copy must not use em dashes')
    if receipt_path is None:
        key = hashlib.sha256(str(stage).encode()).hexdigest()[:16]
        receipt_path = Path(release['receipt_directory']) / (key + '_PACKAGE.json')
    receipt_path = Path(receipt_path).resolve()
    if receipt_path.is_relative_to(stage):
        raise ValueError('Receipt must stay outside public stage')
    stage.mkdir(parents=True, exist_ok=True)
    for relative, (origin, expected) in images.items():
        target = stage / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists() or sha(target) != expected:
            shutil.copy2(origin, target)
        if sha(target) != expected:
            raise ValueError('Published image mismatch: ' + relative)
    evidence = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    published = set(images)
    for relative in ('tool', 'tool/geographic'):
        destination = stage / relative
        destination.mkdir(parents=True, exist_ok=True)
        (destination / 'index.html').write_text(html)
        (destination / 'evidence.json').write_text(evidence)
        published.update((relative + '/index.html', relative + '/evidence.json'))
    update_headers(stage)
    receipt = {
        'complete': True, 'created_at': datetime.now(timezone.utc).isoformat(),
        'stage': str(stage), 'selection': 'g2', 'selection_status': 'final',
        'release_pointer_sha256': sha(release_pointer), 'template_sha256': sha(TEMPLATE),
        'source_sha256': release['source_sha256'], 'image_count': len(images),
        'scientific_data_changes': 'None; final G2 subset, presentation labels and URL rebasing only.',
        'files': {p: sha(stage / p) for p in sorted(published)},
        'headers_sha256': sha(stage / '_headers'),
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')
    return receipt
