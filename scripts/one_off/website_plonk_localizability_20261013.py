#!/usr/bin/env python3
"""Stage the complete national conditional-geography metric without refitting maps."""
from pathlib import Path
import hashlib
import json
import shutil
import sys
import time

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'webapp_v2'))
STAGE = ROOT / 'v2_data/cloudflare_main_v2_20261008'
ARCHIVE = ROOT / 'v2_data/site_archive_v1_20261008'
BASE = Path('graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925')
REPORT = BASE / 'campaign_findings_20260927'
FIT = Path('/media/jubooz/DISK_4/plonk_localizability_20261012')
RECEIPT = ARCHIVE / 'plonk_localizability_deployment_20261013.json'
PROTECTED = ('atlas/axis_field', 'atlas/region_explorer', 'atlas/region-evidence',
             'atlas/homogeneity_field', 'tool', 'archive/v1')


def inventory():
    return {str(p.relative_to(STAGE)): (p.stat().st_size, p.stat().st_mtime_ns)
            for folder in PROTECTED for p in (STAGE / folder).rglob('*') if p.is_file()}


def note(message):
    print(time.strftime('%H:%M:%S'), message, flush=True)


def main():
    from current_manifold_data import require_complete_national, NATIONAL_SOURCE
    from current_manifold_localizability import attach_current_localizability
    from plonk_homogeneity import package_plonk_field
    from plonk_evidence import package_plonk_evidence
    from field_pages import apply_field_pages
    from atlas_pages import apply_atlas_pages
    from findings_pages import apply_findings_pages
    from findings_localizability import update_homogeneity_figure
    from multilevel_methods import apply_multilevel_methods

    receipt = {'national_localizability': require_complete_national(NATIONAL_SOURCE)}
    before = inventory()
    other_figures = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in (STAGE / 'discoveries/assets').glob('*.webp')
                     if p.name != 'homogeneity.webp'}
    snapshot = ARCHIVE / 'pre_plonk_localizability_20261013'
    snapshot.mkdir(exist_ok=True)
    # Retain the previous presentation and metric binding. Large, unchanged
    # scientific layers and v1 remain in their existing protected locations.
    previous = list((STAGE / 'atlas').glob('*')) + [
        STAGE / REPORT / 'manifold', STAGE / REPORT / 'methods.html',
        STAGE / 'discoveries/index.html', STAGE / 'discoveries/assets/homogeneity.webp',
        STAGE / 'discoveries/assets/FIGURES.json', STAGE / '_headers', STAGE / 'release.json']
    for path in previous:
        if path.is_dir() and path not in (STAGE / REPORT / 'manifold', STAGE / 'atlas/current_manifold'):
            continue
        target = snapshot / path.relative_to(STAGE)
        if path.exists() and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            if path.is_dir(): shutil.copytree(path, target)
            else: shutil.copy2(path, target)
    note('Packaging every national capture score')
    manifest = package_plonk_field(STAGE, NATIONAL_SOURCE)
    field_path = STAGE / 'atlas/plonk_field/PLONK_FIELD.json'
    receipt['homogeneity_field'] = {
        key: manifest[key] for key in ('schema', 'metric_id', 'model', 'captures',
                                      'supported', 'status_counts', 'low_precision_captures')}
    receipt['homogeneity_field'].update(url='/atlas/plonk_field/PLONK_FIELD.json',
        sha256=hashlib.sha256(field_path.read_bytes()).hexdigest())
    receipt['plonk_evidence'] = package_plonk_evidence(STAGE, FIT)
    note('Attaching the same metric to existing 3D geometry')
    current = STAGE / 'atlas/current_manifold/MANIFOLD.json'
    comparison = current.with_name('MANIFOLD_distribution_comparison.json')
    if not comparison.exists():
        prior = json.loads(current.read_text())
        if prior['metric_id'] != 'distribution-kernel-separated-destinations-v1':
            raise ValueError('Expected original distribution manifest before first migration')
        shutil.copy2(current, comparison)
    receipt['current_manifold'] = attach_current_localizability(STAGE)
    templates = ROOT / 'v2_data/cloudflare_research_pages_20260928' / REPORT / 'manifold'
    for name in ('index.html', 'map.html'):
        shutil.copy2(templates / name, STAGE / REPORT / 'manifold' / name)
    receipt['field_review'] = apply_field_pages(STAGE, REPORT)
    receipt['atlas_review'] = apply_atlas_pages(STAGE, BASE, REPORT)
    figures = update_homogeneity_figure(STAGE)
    receipt['findings_review'] = apply_findings_pages(STAGE, BASE, REPORT, figures=figures)
    methods = STAGE / REPORT / 'methods.html'
    soup = BeautifulSoup(methods.read_text(), 'html.parser')
    apply_multilevel_methods(soup, methods)
    methods.write_text(str(soup))
    for page in (STAGE / 'atlas/index.html', STAGE / REPORT / 'manifold/index.html',
                 STAGE / REPORT / 'manifold/map.html', methods):
        soup = BeautifulSoup(page.read_text(), 'html.parser')
        if not soup.select_one('link[href^="/explorer-theme.css"]'):
            soup.head.append(soup.new_tag('link', rel='stylesheet', href='/explorer-theme.css'))
        page.write_text(str(soup))
    headers = STAGE / '_headers'
    header_text = headers.read_text()
    for url in ('/atlas/plonk_field/PLONK_FIELD.json', '/atlas/current_manifold/MANIFOLD.json', '/atlas/index.html'):
        if url + '\n' not in header_text:
            header_text += url + '\n  Cache-Control: no-cache\n'
    headers.write_text(header_text)
    if before != inventory():
        raise ValueError('An unrelated scientific layer, prior metric, study tool or v1 archive changed')
    if other_figures != {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in (STAGE / 'discoveries/assets').glob('*.webp')
                        if p.name != 'homogeneity.webp'}:
        raise ValueError('An unrelated findings figure changed')
    files = [p for p in STAGE.rglob('*') if p.is_file()]
    if len(files) >= 20000 or any(p.stat().st_size > 25 * 1024**2 for p in files):
        raise ValueError('Cloudflare Pages file-count or size limit exceeded')
    receipt.update(staged_at=time.strftime('%Y-%m-%d %H:%M:%S'), files=len(files),
                   preserved_files=len(before), previous_files=str(snapshot))
    release = json.loads((STAGE / 'release.json').read_text())
    release.update(receipt, bytes=sum(p.stat().st_size for p in files))
    (STAGE / 'release.json').write_text(json.dumps(release, indent=2) + '\n')
    RECEIPT.write_text(json.dumps(receipt, indent=2) + '\n')
    note(json.dumps({'files': len(files), 'protected': len(before), 'receipt': str(RECEIPT)}))


if __name__ == '__main__':
    main()
