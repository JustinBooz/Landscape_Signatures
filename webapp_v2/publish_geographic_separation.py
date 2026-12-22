#!/usr/bin/env python3
"""Stage completed geographic-separation presentation; never deploy or fit models."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import time
from bs4 import BeautifulSoup
from field_pages import apply_field_pages
from atlas_pages import apply_atlas_pages
from findings_pages import apply_findings_pages
from multilevel_methods import apply_multilevel_methods
from retire_similarity_experiments import retire_similarity_experiments

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_STAGE=ROOT/'v2_data/cloudflare_main_v2_20261008'
ARCHIVE=ROOT/'v2_data/site_archive_v1_20261008'
BASE=Path('graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925')
REPORT=BASE/'campaign_findings_20260927'
PROTECTED=('atlas/axis_field','atlas/region_explorer','atlas/region-evidence','atlas/homogeneity_field','atlas/plonk_field','atlas/current_manifold','tool','archive/v1')
MODEL='9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'
METRIC='swiss-conditional-geographic-separation-v1'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def inventory(stage):
    return {str(p.relative_to(stage)):(p.stat().st_size,p.stat().st_mtime_ns)
            for folder in PROTECTED for p in (stage/folder).rglob('*') if p.is_file()}

def require_package(stage):
    folder=stage/'atlas/geographic_separation';path=folder/'SEPARATION.json'
    if not path.is_file():raise ValueError('Complete geographic-separation package is required before staging its UI')
    m=json.loads(path.read_text())
    if not (m.get('complete') and m.get('schema')=='geographic-separation-field-v1'
            and m.get('metric_id')==METRIC and m.get('model')==MODEL and m.get('axes')==2112
            and m.get('crs')=='EPSG:2056' and m.get('radii_km')==[1,5,20,50,100]
            and m.get('default_radius_km')==50 and m.get('captures')==9570939 and m.get('supported',0)>0):
        raise ValueError('Unexpected or incomplete geographic-separation release')
    current=json.loads((stage/'atlas/current_manifold/MANIFOLD.json').read_text())
    summary=m.get('manifold_summary',{})
    if summary.get('rows')!=current['rows'] or summary.get('areas_sha256')!=current['areas']['sha256'] or summary.get('cell_source_sha256')!=current['metrics']['cell_source_sha256']:
        raise ValueError('Geographic-separation and existing 3D geometry bindings differ')
    # The packager verifies binary round trips and hashes. Here verify delivery
    # completeness and its checks without rerunning the scientific calculation.
    checks=m.get('checks',{})
    if not all(checks.get(k) for k in ('all_captures_preserved','unique_capture_ids','bounded_monotone_curves','binary_roundtrip','missing_remains_missing')):
        raise ValueError('Required release checks are incomplete')
    for record in [*m['parts'],*m['overview']['parts'],summary]:
        file=(folder/record['file']).resolve()
        if not file.is_relative_to(folder.resolve()) or not file.is_file() or file.stat().st_size!=record['bytes']:
            raise ValueError('Incomplete delivery: '+record['file'])
    if not (folder/'evidence/index.html').is_file():raise ValueError('Completed public calculation evidence page is required')
    return m,sha(path)

def stage_release(stage=DEFAULT_STAGE):
    stage=Path(stage);m,manifest_sha=require_package(stage)
    before=inventory(stage);ARCHIVE.mkdir(exist_ok=True)
    snapshot=ARCHIVE/'pre_geographic_separation_20261013';snapshot.mkdir(exist_ok=True)
    # Previous public presentation is retained outside the public directory.
    paths=[p for p in (stage/'atlas').iterdir() if p.is_file()]+[
        stage/REPORT/'manifold',stage/REPORT/'methods.html',stage/'discoveries',stage/'release.json',stage/'_headers']
    for path in paths:
        dest=snapshot/path.relative_to(stage)
        if path.exists() and not dest.exists():
            dest.parent.mkdir(parents=True,exist_ok=True)
            if path.is_dir():shutil.copytree(path,dest)
            else:shutil.copy2(path,dest)
    cleanup=retire_similarity_experiments(stage)
    templates=ROOT/'v2_data/cloudflare_research_pages_20260928'/REPORT/'manifold'
    for name in ('index.html','map.html'):shutil.copy2(templates/name,stage/REPORT/'manifold'/name)
    field=apply_field_pages(stage,REPORT);atlas=apply_atlas_pages(stage,BASE,REPORT)
    figures=json.loads((stage/'discoveries/assets/FIGURES.json').read_text())
    findings=apply_findings_pages(stage,BASE,REPORT,figures=figures)
    methods=stage/REPORT/'methods.html';soup=BeautifulSoup(methods.read_text(),'html.parser')
    apply_multilevel_methods(soup,methods);methods.write_text(str(soup))
    pages=[stage/'atlas/index.html',stage/REPORT/'manifold/index.html',stage/REPORT/'manifold/map.html',methods,stage/'discoveries/index.html']
    for page in pages:
        soup=BeautifulSoup(page.read_text(),'html.parser')
        if not soup.select_one('link[href^="/explorer-theme.css"]'):soup.head.append(soup.new_tag('link',rel='stylesheet',href='/explorer-theme.css'))
        ids=[n['id'] for n in soup.select('[id]')]
        if len(ids)!=len(set(ids)):raise ValueError('Duplicate control IDs: '+str(page))
        text=str(soup)
        if any(x in text for x in ('/atlas/visual_recurrence/','/atlas/appearance_comparison/','Withdrawn similarity experiment','failed experiment')):
            raise ValueError('Retired public material remains: '+str(page))
        page.write_text(text)
    atlas_soup=BeautifulSoup((stage/'atlas/index.html').read_text(),'html.parser')
    if atlas_soup.select_one('#layer-current-recurrence') or not atlas_soup.select_one('#current-separation-radius'):
        raise ValueError('Atlas has the wrong measurement controls')
    manifold_soup=BeautifulSoup((stage/REPORT/'manifold/index.html').read_text(),'html.parser')
    if [b['data-height'] for b in manifold_soup.select('#heightChoices button')]!=['homogeneity','uniqueness']:
        raise ValueError('3D has the wrong height controls')
    headers=stage/'_headers';text=headers.read_text()
    for path in ('/atlas/geographic_separation/SEPARATION.json','/atlas/geographic_separation/evidence/index.html','/atlas/separation-field-worker.js'):
        if path+'\n' not in text:text+=path+'\n  Cache-Control: no-cache\n'
    headers.write_text(text)
    if inventory(stage)!=before:raise ValueError('A protected scientific, study or v1 file changed')
    if sha(stage/'atlas/geographic_separation/SEPARATION.json')!=manifest_sha:raise ValueError('Scientific manifest changed during presentation staging')
    files=[p for p in stage.rglob('*') if p.is_file()]
    if len(files)>=20000 or any(p.stat().st_size>25*1024**2 for p in files):raise ValueError('Cloudflare Pages size or file-count limit exceeded')
    public=dict(metric_id=METRIC,model=MODEL,captures=m['captures'],supported=m['supported'],radii_km=m['radii_km'],default_radius_km=50,
        manifest_sha256=manifest_sha,field=field,atlas=atlas,findings=findings,protected_files_unchanged=len(before),
        scientific_payloads_changed=False,public_experiments_removed=True)
    release_path=stage/'release.json';release=json.loads(release_path.read_text());release['geographic_separation_release']=public
    release_path.write_text(json.dumps(release,indent=2)+'\n')
    receipt=dict(**public,complete=True,files=len(files),staged_at=time.strftime('%Y-%m-%d %H:%M:%S'),snapshot=str(snapshot),cleanup=cleanup,
        public_files={str(p.relative_to(stage)):sha(p) for p in pages+[stage/'atlas/atlas-layers.js',stage/'atlas/atlas-inspector.js',stage/'atlas/homogeneity-field.js',stage/'atlas/separation-field-worker.js',stage/REPORT/'manifold/app.js']},deployment_performed=False)
    out=ARCHIVE/'geographic_separation_deployment_20261013.json';out.write_text(json.dumps(receipt,indent=2)+'\n');return out

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',type=Path,default=DEFAULT_STAGE);args=parser.parse_args()
    print(stage_release(args.stage),flush=True)
