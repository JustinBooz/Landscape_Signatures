#!/usr/bin/env python3
"""Incremental, reversible Atlas display and clicked-area evidence update."""
from pathlib import Path
import hashlib,json,shutil,sys,time
from bs4 import BeautifulSoup
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'webapp_v2'))
STAGE=ROOT/'v2_data/cloudflare_main_v2_20261008'
RECEIPT=ROOT/'v2_data/site_archive_v1_20261008/homogeneity_inspector_deployment_20261012.json'

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def stage(frontend_only=False):
    from homogeneity_field import package_homogeneity_field
    from area_photos import package_area_photos
    from atlas_pages import apply_atlas_pages
    protected=['atlas/axis_field','atlas/region_explorer','atlas/region-evidence','tool','archive/v1']
    before={str(p.relative_to(STAGE)):(p.stat().st_size,p.stat().st_mtime_ns) for folder in protected for p in (STAGE/folder).rglob('*') if p.is_file()}
    snapshot=ROOT/'v2_data/site_archive_v1_20261008/pre_homogeneity_inspector_20261012'
    snapshot.mkdir(exist_ok=True)
    for p in list((STAGE/'atlas').glob('*'))+[STAGE/'release.json']:
        if p.is_file():
            target=snapshot/p.relative_to(STAGE);target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():shutil.copy2(p,target)
    if frontend_only:
        saved=json.loads(RECEIPT.read_text());receipt={key:saved[key] for key in ('homogeneity_field','area_photos')}
    else:
        receipt={'homogeneity_field':package_homogeneity_field(STAGE),'area_photos':package_area_photos(STAGE)}
    base=Path('graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925')
    receipt['atlas_review']=apply_atlas_pages(STAGE,base,base/'campaign_findings_20260927')
    page=STAGE/'atlas/index.html';soup=BeautifulSoup(page.read_text(),'html.parser')
    if not soup.select_one('link[href^="/explorer-theme.css"]'):soup.head.append(soup.new_tag('link',rel='stylesheet',href='/explorer-theme.css'))
    page.write_text(str(soup))
    after={str(p.relative_to(STAGE)):(p.stat().st_size,p.stat().st_mtime_ns) for folder in protected for p in (STAGE/folder).rglob('*') if p.is_file()}
    assert before==after,'Unrelated published results changed'
    files=[p for p in STAGE.rglob('*') if p.is_file()]
    assert len(files)<20000 and max(p.stat().st_size for p in files)<=25*1024*1024
    release=json.loads((STAGE/'release.json').read_text());release.update(receipt)
    release.update(files=len(files),bytes=sum(p.stat().st_size for p in files));(STAGE/'release.json').write_text(json.dumps(release,indent=2)+'\n')
    receipt.update(staged_at=time.strftime('%Y-%m-%d %H:%M:%S'),files=len(files),preserved_files=len(before),previous_files=str(snapshot))
    RECEIPT.write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps({'files':len(files),'protected':len(before),'receipt':str(RECEIPT)}))

if __name__=='__main__':stage('--frontend-only' in sys.argv)
