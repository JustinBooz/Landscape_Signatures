#!/usr/bin/env python3
"""Publish-ready additive recurrence packaging; preserves prior scientific layers."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import sys
import time
from bs4 import BeautifulSoup
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'webapp_v2'))
STAGE=ROOT/'v2_data/cloudflare_main_v2_20261008';ARCHIVE=ROOT/'v2_data/site_archive_v1_20261008'
BASE=Path('graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925');REPORT=BASE/'campaign_findings_20260927'
PROTECTED=('atlas/axis_field','atlas/region_explorer','atlas/region-evidence','atlas/homogeneity_field','atlas/plonk_field','atlas/current_manifold','tool','archive/v1')
def inventory():
    return {str(p.relative_to(STAGE)):(p.stat().st_size,p.stat().st_mtime_ns)
            for folder in PROTECTED for p in (STAGE/folder).rglob('*') if p.is_file()}
def note(s):print(time.strftime('%H:%M:%S'),s,flush=True)
def main():
    raise SystemExit('This experiment publisher is retired. Use website_public_metric_cleanup_20261013.py for presentation cleanup or the approved geographic-separation publisher.')
    p=argparse.ArgumentParser();p.add_argument('--reuse-package',action='store_true');args=p.parse_args()
    from visual_recurrence import package
    from visual_recurrence_evidence import package_photos,evidence,figure
    from field_pages import apply_field_pages
    from atlas_pages import apply_atlas_pages
    from findings_pages import apply_findings_pages
    from multilevel_methods import apply_multilevel_methods
    from appearance_match_review import package as package_appearance
    before=inventory();snapshot=ARCHIVE/'pre_homogeneity_withdrawal_20261013';snapshot.mkdir(exist_ok=True)
    other_figures={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (STAGE/'discoveries/assets').glob('*.webp') if p.name!='homogeneity.webp'}
    previous=[p for p in (STAGE/'atlas').iterdir() if p.is_file()]+[STAGE/REPORT/'manifold',STAGE/REPORT/'methods.html',STAGE/'discoveries/index.html',STAGE/'discoveries/assets/homogeneity.webp',STAGE/'discoveries/assets/FIGURES.json',STAGE/'release.json',STAGE/'_headers']
    for path in previous:
        dest=snapshot/path.relative_to(STAGE)
        if path.exists() and not dest.exists():
            dest.parent.mkdir(parents=True,exist_ok=True)
            if path.is_dir():shutil.copytree(path,dest)
            else:shutil.copy2(path,dest)
    note('Packaging all complete national capture scores')
    if not args.reuse_package:m=package(STAGE)
    else:m=json.loads((STAGE/'atlas/visual_recurrence/RECURRENCE.json').read_text())
    receipt={'visual_recurrence':{k:m[k] for k in ('metric_id','captures','supported','reference_captures','curves')},'prior_metrics_preserved':True,'homogeneity_interpretation':'withdrawn; diagnostic only; 3D uses geographic localizability'}
    receipt['photos']=package_photos(STAGE);receipt['evidence']=evidence(STAGE)
    receipt['appearance_comparison']=package_appearance(STAGE)
    templates=ROOT/'v2_data/cloudflare_research_pages_20260928'/REPORT/'manifold'
    for name in ('index.html','map.html'):shutil.copy2(templates/name,STAGE/REPORT/'manifold'/name)
    note('Attaching sliders, capture popups and photographic evidence')
    receipt['field']=apply_field_pages(STAGE,REPORT);receipt['atlas']=apply_atlas_pages(STAGE,BASE,REPORT)
    figs=json.loads((STAGE/'discoveries/assets/FIGURES.json').read_text());receipt['findings']=apply_findings_pages(STAGE,BASE,REPORT,figures=figs)
    methods=STAGE/REPORT/'methods.html';soup=BeautifulSoup(methods.read_text(),'html.parser');apply_multilevel_methods(soup,methods);methods.write_text(str(soup))
    for page in (STAGE/'atlas/index.html',STAGE/REPORT/'manifold/index.html',STAGE/REPORT/'manifold/map.html',methods):
        soup=BeautifulSoup(page.read_text(),'html.parser')
        if not soup.select_one('link[href^="/explorer-theme.css"]'):soup.head.append(soup.new_tag('link',rel='stylesheet',href='/explorer-theme.css'))
        ids=[n['id'] for n in soup.select('[id]')]
        if len(ids)!=len(set(ids)):raise ValueError('Duplicate control IDs in '+str(page))
        page.write_text(str(soup))
    headers=STAGE/'_headers';text=headers.read_text()
    for url in ('/atlas/visual_recurrence/RECURRENCE.json','/atlas/visual_recurrence/evidence/index.html','/atlas/visual_recurrence/examples/index.html'):
        if url+'\n' not in text:text+=url+'\n  Cache-Control: no-cache\n'
    headers.write_text(text)
    if inventory()!=before:raise ValueError('A protected metric, region, axis or v1 artifact changed')
    if other_figures!={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (STAGE/'discoveries/assets').glob('*.webp') if p.name!='homogeneity.webp'}:raise ValueError('Unrelated figure changed')
    files=[p for p in STAGE.rglob('*') if p.is_file()]
    if len(files)>=20000 or any(p.stat().st_size>25*1024**2 for p in files):raise ValueError('Hosting size/count limit exceeded')
    receipt.update(files=len(files),protected_files=len(before),snapshot=str(snapshot),staged_at=time.strftime('%Y-%m-%d %H:%M:%S'),complete=True)
    release=json.loads((STAGE/'release.json').read_text());release['homogeneity_withdrawal_release']=receipt;(STAGE/'release.json').write_text(json.dumps(release,indent=2)+'\n')
    dest=ARCHIVE/'homogeneity_withdrawal_deployment_20261013.json';dest.write_text(json.dumps(receipt,indent=2)+'\n');note('Stage complete: '+str(dest))
if __name__=='__main__':main()
