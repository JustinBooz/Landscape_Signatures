#!/usr/bin/env python3
"""Website update: all region diagnostics verified (Claude, 2026-10-10; lane taken over from Codex after its session crashed).

Same sequence and checks as Codex's evidence updates of 2026-10-09 (/tmp/overlay-city-reference-diagnostics.py and
/tmp/package-city-reference-evidence.py, folded into one script in the repo): apply the cumulative diagnostic handoff
DIAGNOSTIC_HANDOFF_20261010T084745Z.json (393 verified, 0 pending) to the live build's region index, consolidate the publication
bundle and navigation, then repackage the evidence page and atlas pages. Primary map metadata, map payloads and palettes must be
unchanged; the primary handoff hash must be unchanged. `stage` writes the receipt to v2_data/site_archive_v1_20261008/.
Usage: python website_region_diagnostics_complete_20261010.py stage | verify <deployment-id>
"""
import concurrent.futures, hashlib, json, subprocess, sys, time
from pathlib import Path

ROOT = Path('/home/jubooz/landscape_signatures'); sys.path.insert(0, str(ROOT / 'webapp_v2'))
STAGE = ROOT / 'v2_data/cloudflare_main_v2_20261008'
RECEIPT = ROOT / 'v2_data/site_archive_v1_20261008/all_region_diagnostics_complete_deployment_20261010.json'
VERIFIED, PENDING = 393, 0


def stage():
    from bs4 import BeautifulSoup
    from prepare_region_explorer import apply_diagnostic_handoff, consolidate_region_publication
    from current_region_navigation import package_current_region_navigation
    from atlas_pages import apply_atlas_pages
    from region_evidence import package_region_evidence
    p = STAGE / 'atlas/region_explorer/index.json'
    before = json.loads(p.read_text())
    payloads = {str(f): (f.stat().st_size, f.stat().st_mtime_ns) for f in (STAGE / 'atlas/region_explorer').rglob('*.bin.gz')}
    receipt = {'diagnostic_handoff': apply_diagnostic_handoff(STAGE)}
    after = json.loads(p.read_text())
    primary = lambda record: {k: v for k, v in record.items() if not k.startswith('diagnostics')}
    assert [primary(r) for r in before['maps']] == [primary(r) for r in after['maps']]
    assert set(before['diagnostic_handoff']['verified_map_ids']) <= set(after['diagnostic_handoff']['verified_map_ids'])
    assert before['handoff_sha256'] == after['handoff_sha256']
    assert after['verified_diagnostic_count'] == VERIFIED and after['pending_diagnostic_primary_count'] == PENDING
    assert sum(i.startswith('national/') for i in after['diagnostic_handoff']['verified_map_ids']) == 16
    receipt['region_publication_bundle'] = consolidate_region_publication(STAGE)
    receipt['current_region_navigation'] = package_current_region_navigation(STAGE)
    assert payloads == {str(f): (f.stat().st_size, f.stat().st_mtime_ns) for f in (STAGE / 'atlas/region_explorer').rglob('*.bin.gz')}
    receipt['checks'] = {'all_primary_metadata_unchanged': len(after['maps']), 'map_payload_and_palette_files_untouched': len(payloads),
                         'primary_handoff_sha256': after['handoff_sha256'], 'diagnostic_index_sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
    base = Path('graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925')        # relative: apply_atlas_pages resolves it under the stage
    receipt['region_evidence'] = package_region_evidence(STAGE)
    receipt['atlas_review'] = apply_atlas_pages(STAGE, base, base / 'campaign_findings_20260927')
    page = STAGE / 'atlas/index.html'
    soup = BeautifulSoup(page.read_text(), 'html.parser')
    if not soup.select_one('link[href="/explorer-theme.css"]'):
        soup.head.append(soup.new_tag('link', rel='stylesheet', href='/explorer-theme.css'))
    page.write_text(str(soup))
    assert soup.select_one('#current-region-rule')
    assert set(x['value'] for x in soup.select('#current-region-rule option')) == {'gaussian', 'adaptive'}
    evidence = json.loads((STAGE / 'atlas/region-evidence/evidence.json').read_text())
    assert len(evidence['verified_diagnostic_ids']) == VERIFIED
    html = (STAGE / 'atlas/region-evidence/index.html').read_text()
    assert 'still await' not in html
    files = [q for q in STAGE.rglob('*') if q.is_file()]
    assert len(files) < 20000, f'{len(files)} files: Cloudflare Pages limit'
    release = json.loads((STAGE / 'release.json').read_text())
    for key in ('region_evidence', 'atlas_review', 'region_publication_bundle', 'current_region_navigation'):
        release[key] = receipt[key]
    release['region_diagnostic_handoff'] = receipt['diagnostic_handoff']
    release['files'] = len(files); release['bytes'] = sum(q.stat().st_size for q in files)
    (STAGE / 'release.json').write_text(json.dumps(release, indent=2) + '\n')
    receipt['files'] = len(files); receipt['verified_diagnostic_ids'] = evidence['verified_diagnostic_ids']
    receipt['em_dashes_in_evidence_page'] = html.count('—')
    RECEIPT.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({'files': len(files), 'diagnostic_levels': len(evidence['verified_diagnostic_ids']),
                      'em_dashes_in_evidence_page': receipt['em_dashes_in_evidence_page']}))


def verify(deployment):
    stamp = str(time.time_ns())
    paths = ['cities.json', 'atlas/index.html', 'atlas/atlas-layers.js', 'atlas/region-explorer.js', 'atlas/region_explorer/index.json',
             'atlas/region_explorer/BUNDLE_MANIFEST.json', 'atlas/region-evidence/index.html', 'atlas/region-evidence/evidence.json',
             'discoveries/index.html', 'release.json', 'atlas/region_explorer/city-brig-glis/adaptive_00030/map.bin.gz']

    def one(path):
        route = '/' + path
        if route.endswith('index.html'): route = route[:-10]
        data = subprocess.check_output(['curl', '-fsSL', '--max-time', '60', 'https://landscape-signatures.com' + route + '?release=' + deployment + '-' + stamp])
        actual = hashlib.sha256(data).hexdigest()
        assert actual == hashlib.sha256((STAGE / path).read_bytes()).hexdigest(), path
        return {'path': path, 'sha256': actual}

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        checks = list(pool.map(one, paths))
    r = json.loads(RECEIPT.read_text()); r.update(deployment=deployment, public_checks=checks, verified=time.strftime('%Y-%m-%d %H:%M:%S'))
    RECEIPT.write_text(json.dumps(r, indent=2) + '\n')
    print(json.dumps({'deployment': deployment, 'public_checks': len(checks), 'receipt': str(RECEIPT)}))


if __name__ == '__main__':
    stage() if sys.argv[1] == 'stage' else verify(sys.argv[2])
