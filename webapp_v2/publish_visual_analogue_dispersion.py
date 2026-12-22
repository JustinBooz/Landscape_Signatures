#!/usr/bin/env python3
"""Stage the completed visual-analogue map locally. This never deploys a site."""
from pathlib import Path
import argparse, hashlib, json, shutil, time
from bs4 import BeautifulSoup
from visual_analogue_dispersion import package, require_complete, SOURCE, MODEL, METRIC, sha
from field_pages import apply_field_pages
from atlas_pages import apply_atlas_pages
from multilevel_methods import apply_multilevel_methods
ROOT=Path(__file__).resolve().parents[1]
DEFAULT_STAGE=ROOT/'v2_data/cloudflare_main_v2_20261008'
ARCHIVE=ROOT/'v2_data/site_archive_v1_20261008'
BASE=Path('graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925')
REPORT=BASE/'campaign_findings_20260927'
PROTECTED=('atlas/axis_field','atlas/region_explorer','atlas/region-evidence','atlas/homogeneity_field','atlas/plonk_field','atlas/geographic_separation','atlas/current_manifold','tool','archive/v1')

def inventory(stage):
    return {str(p.relative_to(stage)):(p.stat().st_size,p.stat().st_mtime_ns) for f in PROTECTED for p in (stage/f).rglob('*') if p.is_file()}

def check_package(stage):
    folder=stage/'atlas/visual_analogue_dispersion';m=json.loads((folder/'DISPERSION.json').read_text())
    if not(m['complete'] and m['metric_id']==METRIC and m['model']==MODEL and m['axes']==2112 and m['default_radius_km']==20 and m['radii_km']==[1,5,20,50,100]):raise ValueError('Incomplete analogue map package')
    if not all(m['checks'].values()):raise ValueError('Package checks did not pass')
    for r in [*m['parts'],*m['overview']['parts'],m['manifold_summary']]:
        p=(folder/r['file']).resolve()
        if not p.is_relative_to(folder.resolve()) or not p.is_file() or p.stat().st_size!=r['bytes']:raise ValueError('Missing analogue payload')
    return m

def stage_release(stage=DEFAULT_STAGE,source=SOURCE,skip_package=False):
    stage,source=Path(stage),Path(source);require_complete(source)
    before=inventory(stage);ARCHIVE.mkdir(exist_ok=True)
    snapshot=ARCHIVE/'pre_visual_analogue_dispersion_20261013';snapshot.mkdir(exist_ok=True)
    paths=[p for p in (stage/'atlas').iterdir() if p.is_file()]+[stage/REPORT/'manifold',stage/REPORT/'methods.html',stage/'release.json',stage/'_headers']
    for path in paths:
        dest=snapshot/path.relative_to(stage)
        if path.exists() and not dest.exists():
            dest.parent.mkdir(parents=True,exist_ok=True)
            if path.is_dir():shutil.copytree(path,dest)
            else:shutil.copy2(path,dest)
    if not skip_package:package(stage,source)
    m=check_package(stage)
    templates=ROOT/'v2_data/cloudflare_research_pages_20260928'/REPORT/'manifold'
    for name in ('index.html','map.html'):shutil.copy2(templates/name,stage/REPORT/'manifold'/name)
    field=apply_field_pages(stage,REPORT);atlas=apply_atlas_pages(stage,BASE,REPORT)
    method=stage/REPORT/'methods.html';soup=BeautifulSoup(method.read_text(),'html.parser');apply_multilevel_methods(soup,method);method.write_text(str(soup))
    pages=[stage/'atlas/index.html',stage/REPORT/'manifold/index.html',stage/REPORT/'manifold/map.html',method]
    for page in pages:
        soup=BeautifulSoup(page.read_text(),'html.parser')
        if not soup.select_one('link[href^="/explorer-theme.css"]'):soup.head.append(soup.new_tag('link',rel='stylesheet',href='/explorer-theme.css'))
        ids=[n['id'] for n in soup.select('[id]')]
        if len(ids)!=len(set(ids)):raise ValueError('Duplicate control IDs: '+str(page))
        for stale in ('probability that two model-predicted','probability that two independently predicted','/atlas/geographic_separation/'):
            if stale in str(soup):raise ValueError('Old metric language remains in current page: '+str(page))
        page.write_text(str(soup))
    controls=BeautifulSoup((stage/'atlas/index.html').read_text(),'html.parser')
    if controls.select_one('#current-separation-radius')['value']!='2':raise ValueError('Wrong default comparison distance')
    headers=stage/'_headers';text=headers.read_text()
    for path in ('/atlas/visual_analogue_dispersion/DISPERSION.json','/atlas/visual_analogue_dispersion/evidence/index.html','/atlas/visual_analogue_dispersion/examples/index.html','/atlas/analogue-dispersion-worker.js'):
        if path+'\n' not in text:text+=path+'\n  Cache-Control: no-cache\n'
    headers.write_text(text)
    if inventory(stage)!=before:raise ValueError('A protected science, study, or v1 file changed')
    files=[p for p in stage.rglob('*') if p.is_file()]
    if len(files)>=20000 or any(p.stat().st_size>25*1024**2 for p in files):raise ValueError('Cloudflare Pages delivery limit exceeded')
    public=dict(metric_id=METRIC,model=MODEL,captures=m['captures'],supported=m['supported'],reference_count=m['reference_count'],radii_km=m['radii_km'],default_radius_km=20,
      manifest_sha256=sha(stage/'atlas/visual_analogue_dispersion/DISPERSION.json'),field=field,atlas=atlas,protected_files_unchanged=len(before))
    release_path=stage/'release.json';release=json.loads(release_path.read_text());release['visual_analogue_dispersion_release']=public;release['files']=len(files);release['bytes']=sum(p.stat().st_size for p in files);release_path.write_text(json.dumps(release,indent=2)+'\n')
    receipt=dict(**public,complete=True,files=len(files),staged_at=time.strftime('%Y-%m-%d %H:%M:%S'),snapshot=str(snapshot),
      public_files={str(p.relative_to(stage)):sha(p) for p in pages+[stage/'atlas/analogue-dispersion-worker.js',stage/'atlas/atlas-inspector.js',stage/'atlas/homogeneity-field.js',stage/REPORT/'manifold/app.js']},deployment_performed=False)
    from check_analogue_delivery import check as check_delivery
    delivery=check_delivery(stage,source)
    check_path=ARCHIVE/'visual_analogue_delivery_checks_20261013.json';check_path.write_text(json.dumps(delivery,indent=2)+'\n')
    receipt['delivery_checks']=str(check_path)
    receipt['delivery_checks_sha256']=sha(check_path)
    out=ARCHIVE/'visual_analogue_dispersion_staging_20261013.json';out.write_text(json.dumps(receipt,indent=2)+'\n');return out

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',type=Path,default=DEFAULT_STAGE);p.add_argument('--source',type=Path,default=SOURCE);p.add_argument('--skip-package',action='store_true');a=p.parse_args()
    print(stage_release(a.stage,a.source,a.skip_package),flush=True)
