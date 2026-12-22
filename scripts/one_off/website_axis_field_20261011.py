#!/usr/bin/env python3
"""Incrementally publish verified axis fields while preserving Claude's region release."""
from pathlib import Path
import concurrent.futures
import hashlib
import json
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'webapp_v2'))
STAGE = ROOT/'v2_data/cloudflare_main_v2_20261008'
RECEIPT = ROOT/'v2_data/site_archive_v1_20261008/axis_field_deployment_20261011.json'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(8 << 20):
            digest.update(block)
    return digest.hexdigest()


def save(value):
    RECEIPT.write_text(json.dumps(value, indent=2)+'\n')


def stage():
    from bs4 import BeautifulSoup
    from axis_field import package_axis_field
    from atlas_pages import apply_atlas_pages
    preserved = ['atlas/region_explorer/index.json', 'atlas/region_explorer/BUNDLE_MANIFEST.json',
                 'atlas/region-evidence/evidence.json', 'atlas/region-evidence/index.html',
                 'discoveries/index.html', 'cities.json', 'archive/v1/index.html']
    if (STAGE/'tool/proposal.html').exists():
        preserved.append('tool/proposal.html')
    before = {name: sha(STAGE/name) for name in preserved}
    # No region or archive packager is called by this incremental update.
    untouched = {str(p.relative_to(STAGE)): (p.stat().st_size, p.stat().st_mtime_ns)
                 for folder in ('atlas/region_explorer', 'archive/v1', 'tool')
                 for p in (STAGE/folder).rglob('*') if p.is_file()}
    index = json.loads((STAGE/'atlas/region_explorer/index.json').read_text())
    assert index['verified_diagnostic_count'] == 393
    assert index['pending_diagnostic_primary_count'] == 0
    receipt = {'axis_field': package_axis_field(STAGE)}
    base = Path('graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925')
    receipt['atlas_review'] = apply_atlas_pages(STAGE, base, base/'campaign_findings_20260927')
    headers = STAGE/'_headers'
    rule = '/atlas/axis_field/scores/*\n  Content-Type: application/octet-stream\n  Cache-Control: public, max-age=14400, no-transform\n'
    current_headers = headers.read_text()
    if '/atlas/axis_field/scores/*' not in current_headers:
        headers.write_text(current_headers.rstrip()+'\n'+rule)
    page = STAGE/'atlas/index.html'
    soup = BeautifulSoup(page.read_text(), 'html.parser')
    if not soup.select_one('link[href^="/explorer-theme.css"]'):
        soup.head.append(soup.new_tag('link', rel='stylesheet', href='/explorer-theme.css'))
    page.write_text(str(soup))
    assert soup.select_one('#current-axis-number')['max'] == '2112'
    assert soup.select_one('script[src^="/atlas/axis-field.js"]')
    assert 'axes/axis_' not in (STAGE/'atlas/atlas-layers.js').read_text()
    assert before == {name: sha(STAGE/name) for name in preserved}
    assert untouched == {str(p.relative_to(STAGE)): (p.stat().st_size, p.stat().st_mtime_ns)
                         for folder in ('atlas/region_explorer', 'archive/v1', 'tool')
                         for p in (STAGE/folder).rglob('*') if p.is_file()}
    files = [p for p in STAGE.rglob('*') if p.is_file()]
    assert len(files) < 20000
    assert all(p.stat().st_size <= 25*1024*1024 for p in files)
    release = json.loads((STAGE/'release.json').read_text())
    release.update(receipt)
    release['current_maps']['styled_sha256'] = receipt['axis_field']['published_style_sha256']
    release['current_maps']['axis_render_archive'] = receipt['axis_field']['old_render_archive']
    release['files'] = len(files)
    release['bytes'] = sum(p.stat().st_size for p in files)
    (STAGE/'release.json').write_text(json.dumps(release, indent=2)+'\n')
    receipt.update(files=len(files), bytes=release['bytes'], preserved=before,
                   unchanged_region_and_archive_files=len(untouched), verified_diagnostics=393,
                   staged_at=time.strftime('%Y-%m-%d %H:%M:%S'))
    save(receipt)
    print(json.dumps({'files': len(files), 'axis_field': receipt['axis_field'], 'preserved_files': len(untouched)}))


def verify(deployment):
    stamp = str(time.time_ns())
    paths = ['atlas/index.html', 'atlas/atlas-layers.js', 'atlas/axis-field.js', 'atlas/axis-field-worker.js',
             'atlas/axis_field/AXIS_FIELD.json', 'atlas/axis_field/VERIFIED.json',
             'atlas/region_explorer/index.json', 'atlas/region-evidence/evidence.json', 'release.json']
    if (STAGE/'tool/proposal.html').exists():
        paths.extend(['tool/proposal.html', 'tool/proposal.js', 'tool/proposal-data.js'])

    def one(path):
        route = '/'+path
        if route.endswith('index.html'):
            route = route[:-10]
        value = subprocess.check_output(['curl', '-fsSL', '--max-time', '90',
            'https://landscape-signatures.com'+route+'?release='+deployment+'-'+stamp])
        digest = hashlib.sha256(value).hexdigest()
        assert digest == sha(STAGE/path), path
        return {'path': path, 'sha256': digest}

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        checks = list(pool.map(one, paths))
    manifest = json.loads((STAGE/'atlas/axis_field/AXIS_FIELD.json').read_text())
    # Test a nonzero byte offset in both modes, including the last direction.
    ranges = []
    import tempfile
    with tempfile.TemporaryDirectory(prefix='axis-field-range-') as temporary:
        for mode, container_index, frame_index in [('observed', 0, 1), ('predicted', -1, -1)]:
            container = manifest[mode][container_index]; frame = container['frames'][frame_index]
            start, size = frame['offset'], frame['bytes']
            headers = Path(temporary)/'headers'; body = Path(temporary)/'body'
            subprocess.run(['curl', '-fsSL', '--max-time', '90', '-r', f'{start}-{start+size-1}',
                '-D', str(headers), '-o', str(body),
                'https://landscape-signatures.com/atlas/axis_field/'+container['file']+'?release='+deployment], check=True)
            text = headers.read_text().lower()
            if ' 206' in text:
                assert f'content-range: bytes {start}-{start+size-1}/{container["bytes"]}' in text
                assert body.stat().st_size == size and sha(body) == frame['sha256']
                status = 206
            else:
                # Pages may ignore Range. The client validates and slices the
                # full container, retaining it for the other stored directions.
                assert ' 200' in text and body.stat().st_size == container['bytes']
                assert sha(body) == container['sha256']
                assert hashlib.sha256(body.read_bytes()[start:start+size]).hexdigest() == frame['sha256']
                status = 200
            ranges.append({'mode': mode, 'axis': frame['axis'], 'http_status': status,
                           'transferred_bytes': body.stat().st_size, 'frame_bytes': size,
                           'sha256': frame['sha256']})
    receipt = json.loads(RECEIPT.read_text())
    receipt.update(deployment=deployment, public_checks=checks, range_checks=ranges,
                   verified_at=time.strftime('%Y-%m-%d %H:%M:%S'))
    save(receipt)
    print(json.dumps({'deployment': deployment, 'public_checks': len(checks), 'range_checks': len(ranges)}))


if __name__ == '__main__':
    stage() if sys.argv[1] == 'stage' else verify(sys.argv[2])
