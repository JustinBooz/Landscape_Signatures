#!/usr/bin/env python3
"""Incrementally publish one coherent current distribution-resemblance release."""
from pathlib import Path
import hashlib,json,re,shutil,sys,time
from bs4 import BeautifulSoup
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'webapp_v2'))
STAGE=ROOT/'v2_data/cloudflare_main_v2_20261008'
ARCHIVE=ROOT/'v2_data/site_archive_v1_20261008'
RECEIPT=ARCHIVE/'distribution_recurrence_deployment_20261012.json'
BASE=Path('graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925')
REPORT=BASE/'campaign_findings_20260927'

def main():
    from distribution_homogeneity import package_homogeneity_field,SOURCE
    from current_manifold_data import package_current_manifold
    from field_pages import apply_field_pages
    from atlas_pages import apply_atlas_pages
    from findings_pages import apply_findings_pages
    from multilevel_methods import apply_multilevel_methods
    from homogeneity_display import package_homogeneity
    protected=['atlas/axis_field','atlas/region_explorer','atlas/region-evidence','tool','archive/v1']
    before={str(p.relative_to(STAGE)):(p.stat().st_size,p.stat().st_mtime_ns) for folder in protected for p in (STAGE/folder).rglob('*') if p.is_file()}
    snapshot=ARCHIVE/'pre_distribution_recurrence_20261012';snapshot.mkdir(exist_ok=True)
    for folder in ('atlas/homogeneity_field',str(REPORT/'manifold'),'discoveries','atlas/current/styled/homogeneity'):
        dst=snapshot/folder
        if not dst.exists() and (STAGE/folder).exists():shutil.copytree(STAGE/folder,dst)
    receipt={'homogeneity_field':package_homogeneity_field(STAGE),'current_manifold':package_current_manifold(STAGE)}
    # Restore only presentation templates; all delivered numeric assets remain.
    templates=ROOT/'v2_data/cloudflare_research_pages_20260928'/REPORT/'manifold'
    for name in ('index.html','map.html'):shutil.copy2(templates/name,STAGE/REPORT/'manifold'/name)
    receipt['field_review']=apply_field_pages(STAGE,REPORT)
    shutil.copy2(ROOT/'webapp_v2/site.js',STAGE/'site.js')
    index=STAGE/'index.html';text=index.read_text();version=hashlib.sha256((STAGE/'site.js').read_bytes()).hexdigest()[:12]
    index.write_text(re.sub(r'/site\.js(?:\?v=[a-f0-9]+)?', '/site.js?v='+version,text))
    receipt['atlas_review']=apply_atlas_pages(STAGE,BASE,REPORT)
    receipt['findings_review']=apply_findings_pages(STAGE,BASE,REPORT)
    methods=STAGE/REPORT/'methods.html';soup=BeautifulSoup(methods.read_text(),'html.parser')
    apply_multilevel_methods(soup,methods);methods.write_text(str(soup))
    receipt['homogeneity_static']=package_homogeneity(SOURCE,STAGE/'atlas/current/styled/homogeneity')
    for page in [STAGE/'atlas/index.html',STAGE/REPORT/'manifold/index.html',STAGE/REPORT/'manifold/map.html',methods]:
        soup=BeautifulSoup(page.read_text(),'html.parser')
        if not soup.select_one('link[href^="/explorer-theme.css"]'):soup.head.append(soup.new_tag('link',rel='stylesheet',href='/explorer-theme.css'))
        page.write_text(str(soup))
    after={str(p.relative_to(STAGE)):(p.stat().st_size,p.stat().st_mtime_ns) for folder in protected for p in (STAGE/folder).rglob('*') if p.is_file()}
    assert before==after,'Unrelated scientific or archived products changed'
    files=[p for p in STAGE.rglob('*') if p.is_file()]
    assert len(files)<20000 and max(p.stat().st_size for p in files)<=25*1024*1024
    release=json.loads((STAGE/'release.json').read_text());release.update(receipt)
    release.update(files=len(files),bytes=sum(p.stat().st_size for p in files));(STAGE/'release.json').write_text(json.dumps(release,indent=2)+'\n')
    receipt.update(staged_at=time.strftime('%Y-%m-%d %H:%M:%S'),files=len(files),preserved_files=len(before),previous_files=str(snapshot))
    RECEIPT.write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps({'files':len(files),'protected':len(before),'receipt':str(RECEIPT)}))

if __name__=='__main__':main()
