"""Package reviewed study sets. This module never selects sites or launches work.

The manifest separates public, curated information from private source paths.
An independent review receipt bound to the exact public payload is required for
production. Preview builds are permitted only outside the live staging tree.
"""
from pathlib import Path, PurePosixPath
from datetime import datetime, timezone
import argparse
import hashlib
import json
import shutil
import tempfile
import uuid

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = Path(__file__).with_name('study_sets')
PUBLIC_STAGE = ROOT / 'v2_data/cloudflare_main_v2_20261008'
REQUIRED_CHECKS = (
    'population_accounting', 'selection_scores', 'exact_photo_identities',
    'photographic_review', 'urban_periurban_coverage', 'geography',
    'access_limits', 'source_support_sensitivity', 'temporal_recipe_sensitivity',
    'controlled_pattern_roles', 'presentation_review',
)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def payload_sha(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False, separators=(',', ':')).encode()).hexdigest()


def safe_relative(name):
    p = PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts or '\\' in name or str(p) != name:
        raise ValueError('Unsafe asset destination: ' + name)
    if len(p.parts) != 2 or p.parts[0] != 'media' or p.suffix.lower() not in ('.jpg', '.jpeg', '.png', '.webp'):
        raise ValueError('Only explicitly listed image assets may be published: ' + name)
    return p


def scenes(data):
    for option in data['sets']:
        yield from option['singles']
        for pair in option['temporal_pairs']:
            yield pair['before']
            yield pair['after']


def update_tool_headers(stage):
    """Replace only /tool rules; preserve every unrelated header block."""
    path = stage / '_headers'
    old = path.read_text() if path.exists() else ''
    kept = []
    skipping = False
    for line in old.splitlines():
        if line.startswith('/'):
            route = line.strip()
            skipping = route == '/tool' or route.startswith('/tool/')
        elif line and not line[0].isspace():
            skipping = False
        if line in ('# Unlisted human-study tool', '# Reviewed human-study sets'):
            continue
        if not skipping:
            kept.append(line)
    block = '''# Reviewed human-study sets
/tool
  X-Robots-Tag: noindex, nofollow, noarchive
  Cache-Control: no-cache
/tool/*
  X-Robots-Tag: noindex, nofollow, noarchive
/tool/index.html
  Cache-Control: no-cache
/tool/proposal.html
  Cache-Control: no-cache
/tool/*.js
  Cache-Control: no-cache
/tool/*.css
  Cache-Control: no-cache
/tool/selection.json
  Cache-Control: no-cache
/tool/BUILD.json
  Cache-Control: no-cache
'''
    path.write_text('\n'.join(kept).rstrip() + '\n' + block)


def validate(manifest, preview=False):
    data = manifest['public']
    if data.get('schema') != 'landscape-human-study-sets-v1':
        raise ValueError('Unknown study-set schema')
    if not data.get('sets') or (not preview and len(data['sets']) < 2):
        raise ValueError('Several complete options are required for publication')
    set_ids = set()
    fixed_pairs = None
    for option in data['sets']:
        if option['id'] in set_ids or not option['id'].replace('-', '').isalnum():
            raise ValueError('Duplicate or unsafe set identifier')
        set_ids.add(option['id'])
        singles = option['singles']
        pairs = option['temporal_pairs']
        if len(singles) != 6 or len({s['capture_id'] for s in singles}) != 6 or len(pairs) != 2:
            raise ValueError('Every set must contain six distinct singles and two temporal pairs')
        if {p['name'] for p in pairs} != {'Hombrechtikon', 'Worben'}:
            raise ValueError('Approved temporal places are not preserved')
        signature = [(p['pair_id'], p['before']['scene_id'], p['after']['scene_id']) for p in pairs]
        if fixed_pairs is not None and fixed_pairs != signature:
            raise ValueError('Temporal endpoints differ between the options')
        fixed_pairs = signature
    used = set()
    for scene in scenes(data):
        if scene['media']['kind'] not in ('panorama', 'original_views') or not scene['media']['files']:
            raise ValueError('Every scene needs actual, labelled photographs')
        if not all(isinstance(scene[k], (int, float)) for k in ('e', 'n')):
            raise ValueError('Missing exact EPSG:2056 coordinates')
        for f in scene['media']['files'] + scene.get('original_views', []):
            safe_relative(f['file'])
            used.add(f['file'])
    if used != set(manifest['assets']):
        raise ValueError('Asset allowlist must match exactly the photographs used by the sets')
    # Public data is explicitly assembled; fail if a private path slipped in.
    serialized = json.dumps(data, ensure_ascii=False, allow_nan=False)
    if any(prefix in serialized for prefix in ('/home/', '/media/jubooz/', 'file://')):
        raise ValueError('Private filesystem path in public selection record')
    for name, asset in manifest['assets'].items():
        safe_relative(name)
        source = Path(asset['source'])
        if not source.is_file() or sha(source) != asset['sha256']:
            raise ValueError('Source image missing or changed: ' + name)
        if source.stat().st_size >= 25 * 1024**2:
            raise ValueError('Asset exceeds hosting limit: ' + name)
    for binding in manifest.get('evidence_bindings', []):
        if sha(binding['path']) != binding['sha256']:
            raise ValueError('Changed selection evidence: ' + binding['path'])
    if not preview:
        if data['readiness'].get('ready_for_publication') is not True:
            raise ValueError('Selection is not ready for publication')
        review = manifest.get('publication_review') or {}
        if review.get('public_payload_sha256') != payload_sha(data):
            raise ValueError('Independent review is not bound to this exact selection payload')
        if not all(review.get('checks', {}).get(k) is True for k in REQUIRED_CHECKS):
            raise ValueError('Required independent publication checks are incomplete')
    return data


def package(manifest_path, stage, *, preview=False, backup_root=None):
    stage = Path(stage).resolve()
    if preview and (stage == PUBLIC_STAGE.resolve() or stage.is_relative_to(PUBLIC_STAGE.resolve())):
        raise ValueError('Unfinished previews cannot overwrite production staging')
    manifest = json.loads(Path(manifest_path).read_text())
    data = validate(manifest, preview=preview)
    stage.mkdir(parents=True, exist_ok=True)
    dest = stage / 'tool'
    temp = Path(tempfile.mkdtemp(prefix='.study-sets-', dir=stage))
    backup = None
    try:
        for name in ('index.html', 'sets.css', 'sets.js'):
            shutil.copy2(TEMPLATE / name, temp / name)
        for name, source in manifest['assets'].items():
            target = temp / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source['source'], target)
            if sha(target) != source['sha256']:
                raise ValueError('Packaged image verification failed: ' + name)
        text = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)
        (temp / 'selection.json').write_text(text + '\n')
        (temp / 'selection.js').write_text('window.STUDY_SET_RELEASE=' + text.replace('<', '\\u003c') + ';\n')
        # Relative files support local inspection. The production base also
        # handles the existing /tool address without a trailing slash.
        page = (temp / 'index.html').read_text()
        if not preview:
            page = page.replace('<head>', '<head><base href="/tool/">', 1)
        for name in ('sets.css', 'selection.js', 'sets.js'):
            page = page.replace('"' + name + '"', '"' + name + '?v=' + sha(temp / name)[:12] + '"')
        (temp / 'index.html').write_text(page)
        # Old direct bookmarks resolve to the current complete-set page.
        (temp / 'proposal.html').write_text('<!doctype html><meta name="robots" content="noindex,nofollow,noarchive"><meta http-equiv="refresh" content="0;url=./"><title>Human-study sets</title><a href="./">Open the current complete sets</a>')
        receipt = {
            'schema': 'landscape-human-study-website-v1',
            'at': datetime.now(timezone.utc).isoformat(),
            'release_id': data['release_id'], 'preview': preview,
            'public_payload_sha256': payload_sha(data),
            'sets': len(data['sets']), 'images_per_set': 10,
            'selection_recomputed': False, 'private_tables_published': False,
            'files': {str(p.relative_to(temp)): sha(p) for p in sorted(temp.rglob('*')) if p.is_file()},
        }
        (temp / 'BUILD.json').write_text(json.dumps(receipt, indent=2) + '\n')
        if dest.exists():
            if backup_root is None:
                raise ValueError('Replacing an existing tool requires a restore-copy directory')
            backup = Path(backup_root).resolve() / ('tool-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '-' + uuid.uuid4().hex[:8])
            if backup.is_relative_to(stage):
                raise ValueError('Restore copies must remain outside the public stage')
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(dest, backup)
            before = {str(p.relative_to(dest)): sha(p) for p in dest.rglob('*') if p.is_file()}
            after = {str(p.relative_to(backup)): sha(p) for p in backup.rglob('*') if p.is_file()}
            if before != after:
                raise ValueError('Restore-copy verification failed')
            if (stage / '_headers').exists():
                shutil.copy2(stage / '_headers', backup.parent / (backup.name + '.headers.before'))
            displaced = stage / ('.previous-tool-' + uuid.uuid4().hex)
            dest.rename(displaced)
            try:
                temp.rename(dest)
            except BaseException:
                displaced.rename(dest)
                raise
            shutil.rmtree(displaced)
        else:
            temp.rename(dest)
        update_tool_headers(stage)
        receipt['private_backup'] = str(backup) if backup else None
        return receipt
    finally:
        if temp.exists():
            shutil.rmtree(temp)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('stage', type=Path)
    parser.add_argument('--preview', action='store_true')
    parser.add_argument('--backup-root', type=Path)
    args = parser.parse_args()
    print(json.dumps(package(args.manifest, args.stage, preview=args.preview,
                             backup_root=args.backup_root), indent=2))
