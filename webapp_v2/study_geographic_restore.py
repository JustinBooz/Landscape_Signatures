"""Restore the hash-bound October geographic study viewer at /tool.

This only repackages an accepted public release. It never selects sites, changes
scientific measurements, or reruns the original mutable-source packager.
"""
from pathlib import Path, PurePosixPath
from datetime import datetime, timezone
import argparse
import copy
import hashlib
import json
import shutil

RELEASE_POINTER = Path(__file__).with_name('STUDY_GEOGRAPHIC_RELEASE.json')
MEDIA_FIELDS = ('file', 'full_file', 'native_file')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def media_fields(data):
    """Yield mutable URL fields and their original release-relative asset IDs."""
    for scene in data['scenes'].values():
        for group in ('media', 'original_views'):
            rows = scene.get(group, [])
            if isinstance(rows, dict):
                rows = rows['files']
            for row in rows:
                for field in MEDIA_FIELDS:
                    if field in row:
                        yield row, field, row[field]
    for pair in data['pairs']:
        for phase in ('before', 'after'):
            endpoint = pair[phase]
            for field in MEDIA_FIELDS:
                if field in endpoint:
                    yield endpoint, field, endpoint[field]
            # The preserved before endpoints also retain the temporal viewer's
            # nested media record, whose URLs use that viewer's original base.
            for row in endpoint.get('media', {}).get('files', []):
                for field in MEDIA_FIELDS:
                    if field in row:
                        yield row, field, '../temporal/' + row[field]


def public_path(reference):
    relative = reference[3:] if reference.startswith('../') else reference
    path = PurePosixPath(relative)
    if (path.is_absolute() or '..' in path.parts or '\\' in relative
            or str(path) != relative or path.suffix.lower() != '.jpg'):
        raise ValueError('Unsafe study image path: ' + reference)
    if path.parts[0] not in ('media', 'scenes', 'temporal'):
        raise ValueError('Unrecognized study image location: ' + reference)
    return '/tool/' + relative


def source_path(reference, release):
    for prefix, directory in release['asset_source_roots'].items():
        if reference.startswith(prefix):
            leaf = reference[len(prefix):]
            if not leaf or PurePosixPath(leaf).name != leaf or '\\' in leaf:
                raise ValueError('Unexpected nested source image: ' + reference)
            return Path(directory) / leaf
    raise ValueError('Unregistered image source: ' + reference)


def update_headers(stage):
    """Replace only tool-route header rules, retaining other routes verbatim."""
    path = stage / '_headers'
    existing = path.read_text() if path.exists() else ''
    kept, skipping = [], False
    markers = {
        '# Unlisted human-study tool', '# Reviewed human-study sets',
        '# Preserved geographic human-study viewer',
    }
    for line in existing.splitlines():
        if line.startswith('/'):
            route = line.strip()
            skipping = route == '/tool' or route.startswith('/tool/')
        elif line and not line[0].isspace():
            skipping = False
        if line not in markers and not skipping:
            kept.append(line)
    block = '''# Preserved geographic human-study viewer
/tool
  X-Robots-Tag: noindex, nofollow, noarchive
  Cache-Control: no-cache
/tool/*
  X-Robots-Tag: noindex, nofollow, noarchive
/tool/
  Cache-Control: no-cache
/tool/index.html
  Cache-Control: no-cache
/tool/evidence.json
  Cache-Control: no-cache
/tool/geographic/
  Cache-Control: no-cache
/tool/geographic/index.html
  Cache-Control: no-cache
/tool/geographic/evidence.json
  Cache-Control: no-cache
'''
    path.write_text('\n'.join(kept).rstrip() + '\n' + block)


def package(stage, *, release_pointer=RELEASE_POINTER, receipt_path=None):
    stage = Path(stage).resolve()
    release_pointer = Path(release_pointer)
    release = json.loads(release_pointer.read_text())
    if release.get('presentation') == 'final-g2':
        from study_g2_final import package as package_final
        return package_final(stage, release_pointer=release_pointer, receipt_path=receipt_path)
    if release['schema'] != 'preserved-geographic-study-release-v1':
        raise ValueError('Unknown geographic release pointer')
    source = Path(release['source_directory'])
    for filename, expected in release['source_sha256'].items():
        if sha(source / filename) != expected:
            raise ValueError('Changed preserved study source: ' + filename)
    source_data = json.loads((source / 'evidence.json').read_text())
    html = (source / 'index.html').read_text()
    begin = html.index('<script>window.GEO_OPTIONS=') + len('<script>')
    end = html.index('</script><script>', begin)
    embedded = json.loads(html[begin:end][len('window.GEO_OPTIONS='):-1])
    if embedded != source_data:
        raise ValueError('Preserved HTML and evidence disagree')
    references = {ref for _, _, ref in media_fields(source_data)}
    if references != set(release['asset_sha256']):
        raise ValueError('Image references differ from the activated allowlist')
    if len(references) != 65:
        raise ValueError('Unexpected geographic release image count')
    images = {}
    for reference in sorted(references):
        origin = source_path(reference, release)
        expected = release['asset_sha256'][reference]
        if sha(origin) != expected:
            raise ValueError('Changed preserved study image: ' + reference)
        if origin.stat().st_size >= 25 * 1024**2:
            raise ValueError('Study image exceeds hosting limit: ' + reference)
        relative = public_path(reference).lstrip('/')
        if relative in images:
            raise ValueError('Colliding image destinations: ' + relative)
        images[relative] = (origin, expected)
    if stage.is_relative_to(source) or any(
            stage.is_relative_to(Path(root))
            for root in release['asset_source_roots'].values()):
        raise ValueError('A publication stage cannot overwrite preserved sources')
    if receipt_path is None:
        stage_key = hashlib.sha256(str(stage).encode()).hexdigest()[:16]
        receipt_path = Path(release['receipt_directory']) / (stage_key + '_PACKAGE.json')
    receipt_path = Path(receipt_path).resolve()
    if receipt_path.is_relative_to(stage):
        raise ValueError('Package receipt must remain outside the public stage')

    data = copy.deepcopy(source_data)
    changed_urls = 0
    for record, field, reference in media_fields(data):
        record[field] = public_path(reference)
        changed_urls += 1
    archived_tool = release['archived_deployment'].rstrip('/') + '/tool/'
    if data['original_environment_details'] != '/tool/#environment-measurements':
        raise ValueError('Unexpected environmental-reference URL')
    data['original_environment_details'] = archived_tool + '#environment-measurements'
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False).replace('<', '\\u003c')
    html = html[:begin] + 'window.GEO_OPTIONS=' + encoded + ';' + html[end:]
    for old, new in (
        ('href="/tool/"', 'href="' + archived_tool + '"'),
        ('href="/tool/#environment-measurements"',
         'href="' + archived_tool + '#environment-measurements"'),
        ('href="evidence.json"', 'href="/tool/evidence.json"'),
        ('show(D.options[0].id);', "show('" + release['default_option'] + "');"),
    ):
        if html.count(old) != 1:
            raise ValueError('Unexpected preserved HTML token: ' + old)
        html = html.replace(old, new, 1)
    if release['default_option'] != 'g2' or not any(o['id'] == 'g2' for o in data['options']):
        raise ValueError('The activated default must be the selected G2 set')
    html = html.replace('<style>', '<meta name="robots" content="noindex,nofollow,noarchive">\n<style>', 1)

    # All source and identity checks above finish before the stage is changed.
    stage.mkdir(parents=True, exist_ok=True)
    for relative, (origin, expected) in images.items():
        target = stage / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists() or sha(target) != expected:
            shutil.copy2(origin, target)
        if sha(target) != expected:
            raise ValueError('Packaged study image failed verification: ' + relative)
    evidence = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    published = set(images)
    for relative in ('tool', 'tool/geographic'):
        destination = stage / relative
        destination.mkdir(parents=True, exist_ok=True)
        (destination / 'index.html').write_text(html)
        (destination / 'evidence.json').write_text(evidence)
        published.update((relative + '/index.html', relative + '/evidence.json'))
    update_headers(stage)
    receipt = {
        'complete': True,
        'created_at': datetime.now(timezone.utc).isoformat(),
        'stage': str(stage),
        'release_pointer': str(release_pointer.resolve()),
        'release_pointer_sha256': sha(release_pointer),
        'source_sha256': release['source_sha256'],
        'route': '/tool/',
        'alias': '/tool/geographic/',
        'default_option': 'g2',
        'image_count': len(images),
        'rebased_media_fields': changed_urls,
        'scientific_data_changes': 'None; only media and archived-reference URLs changed.',
        'files': {relative: sha(stage / relative) for relative in sorted(published)},
        'headers_sha256': sha(stage / '_headers'),
        'receipt_path': str(receipt_path),
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + '\n')
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', type=Path)
    args = parser.parse_args()
    print(json.dumps(package(args.stage), indent=2))
