#!/usr/bin/env python3
"""Stage public presentation after privately preserving the removed experiments."""
from pathlib import Path
import hashlib,json,shutil,sys,time
from bs4 import BeautifulSoup
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'webapp_v2'))
from retire_similarity_experiments import retire_similarity_experiments,ARCHIVE
from field_pages import apply_field_pages
from atlas_pages import apply_atlas_pages
from findings_pages import apply_findings_pages
from multilevel_methods import apply_multilevel_methods
STAGE=ROOT/'v2_data/cloudflare_main_v2_20261008';BASE=Path('graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925');REPORT=BASE/'campaign_findings_20260927'
PROTECTED=('atlas/axis_field','atlas/region_explorer','atlas/region-evidence','atlas/homogeneity_field','atlas/plonk_field','atlas/current_manifold','tool','archive/v1')
def inventory():return {str(p.relative_to(STAGE)):(p.stat().st_size,p.stat().st_mtime_ns) for folder in PROTECTED for p in (STAGE/folder).rglob('*') if p.is_file()}
def main():
    before=inventory();snapshot=ARCHIVE/'pre_cleanup_public';snapshot.mkdir(exist_ok=True)
    paths=[p for p in (STAGE/'atlas').iterdir() if p.is_file()]+[STAGE/REPORT/'manifold',STAGE/REPORT/'methods.html',STAGE/'discoveries',STAGE/'release.json',STAGE/'_headers']
    for p in paths:
        dest=snapshot/p.relative_to(STAGE)
        if p.exists() and not dest.exists():
            dest.parent.mkdir(parents=True,exist_ok=True)
            if p.is_dir():shutil.copytree(p,dest)
            else:shutil.copy2(p,dest)
    archived=retire_similarity_experiments(STAGE)
    templates=ROOT/'v2_data/cloudflare_research_pages_20260928'/REPORT/'manifold'
    for name in ('index.html','map.html'):shutil.copy2(templates/name,STAGE/REPORT/'manifold'/name)
    field=apply_field_pages(STAGE,REPORT);atlas=apply_atlas_pages(STAGE,BASE,REPORT)
    figs=json.loads((STAGE/'discoveries/assets/FIGURES.json').read_text());findings=apply_findings_pages(STAGE,BASE,REPORT,figures=figs)
    methods=STAGE/REPORT/'methods.html';soup=BeautifulSoup(methods.read_text(),'html.parser');apply_multilevel_methods(soup,methods);methods.write_text(str(soup))
    for path in (STAGE/'atlas/index.html',STAGE/REPORT/'manifold/index.html',STAGE/REPORT/'manifold/map.html',methods):
        soup=BeautifulSoup(path.read_text(),'html.parser')
        if not soup.select_one('link[href^="/explorer-theme.css"]'):soup.head.append(soup.new_tag('link',rel='stylesheet',href='/explorer-theme.css'))
        ids=[n['id'] for n in soup.select('[id]')];assert len(ids)==len(set(ids)),path
        path.write_text(str(soup))
    assert inventory()==before,'Protected scientific or v1 files changed'
    scans=[STAGE/'atlas/index.html',STAGE/'atlas/app.js',STAGE/'atlas/atlas-layers.js',STAGE/'atlas/atlas-inspector.js',STAGE/'discoveries/index.html',methods,STAGE/REPORT/'manifold/index.html']
    for path in scans:
        text=path.read_text();assert '/atlas/visual_recurrence/' not in text and '/atlas/appearance_comparison/' not in text,path
    receipt={'complete':True,'staged_at':time.strftime('%Y-%m-%d %H:%M:%S'),'protected_files_unchanged':len(before),'archive':archived,'field':field,'atlas':atlas,'findings':findings,'deployment_performed':False}
    target=ARCHIVE/'PUBLIC_CLEANUP.json';target.write_text(json.dumps(receipt,indent=2)+'\n');print(target,flush=True)
if __name__=='__main__':main()
