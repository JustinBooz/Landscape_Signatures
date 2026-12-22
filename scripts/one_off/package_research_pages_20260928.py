"""Build a public, linked snapshot of the research report for Cloudflare Pages.

The preliminary non-public WSL Zug layer and raw local data are never staged.
Publish under a separate Pages project; do not touch the frozen atlas site.
"""
from pathlib import Path
from urllib.parse import urlsplit,unquote
from collections import Counter
import os,json,re,shutil
from bs4 import BeautifulSoup
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925'
REPORT=BASE/'campaign_findings_20260927'
GALLERY=ROOT/'graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/mapped_directional_galleries_U4E8_20260928'
STAGE=ROOT/'v2_data/cloudflare_research_pages_20260928'
MAX_FILE=25*1024*1024
RESTRICTED=('zug_poly','zug_map','/geodata/','wsl_zug','wsl-zug')
# Rebuild from a clean staging tree so a prior deployment cannot retain removed files.
if STAGE.exists():shutil.rmtree(STAGE)
STAGE.mkdir(parents=True)
def allowed(p):
 s=str(p).lower();return not any(k in s for k in RESTRICTED)
def add(src):
 src=Path(src)
 if not src.is_file() or not allowed(src):return False
 try:relative=src.relative_to(ROOT)
 except ValueError:return False
 if src.stat().st_size>MAX_FILE:return False
 dst=STAGE/relative;dst.parent.mkdir(parents=True,exist_ok=True)
 if not dst.exists():shutil.copy2(src,dst)
 return True
# The complete mapped example atlas (photos, masks, map figures and pages).
for p in REPORT.rglob('*'):
 if p.is_file() and not p.is_symlink() and p.name not in ('editorial_report_archive.html','concept_evidence.json','report_manifest.json','visual_catalog.json'):
  add(p)
# The verified gallery: place content at the report's stable relative URL.
def add_gallery(p):
 if not p.is_file() or p.stat().st_size>MAX_FILE:return False
 dst=STAGE/REPORT.relative_to(ROOT)/'scene_graph_gallery'/p.relative_to(GALLERY)
 dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst);return True
for p in [GALLERY/'index.html',GALLERY/'verify_complete.json',GALLERY/'selection_receipt.json',GALLERY/'candidates.parquet']:
 add_gallery(p)
for p in (GALLERY/'example/outlines').rglob('*'):
 if p.is_file():add_gallery(p)
# Every unrestricted image in the report's indexed map/figure library.
figures=[]
for item in json.loads((REPORT/'visual_catalog.json').read_text()):
 if item.get('restricted'):continue
 p=(REPORT/item['url']).resolve()
 if add(p):figures.append(item)
# The report links to the national atlas, whose index and per-map detail pages
# were previously omitted. The generic link sanitizer then silently removed
# that route from the public report.
NATIONAL=BASE/'spatial_regions_r1024'
for p in NATIONAL.rglob('*.html'):add(p)
for p in (NATIONAL/'profile_colours').rglob('*.png'):add(p)
for p in (NATIONAL/'profile_colours').glob('*'):
 if p.suffix in ('.gz','.json','.js'):add(p)
# Transparent V2 axis overlays and their public method receipts. The large
# intermediate compact-cell sums and row mappings remain local.
OVERLAY=BASE/'axis_overlay_v1style_20260928'
for p in [OVERLAY/'index.html',OVERLAY/'method.json',OVERLAY/'validation.json',OVERLAY/'grid_complete.json',OVERLAY/'aggregate_complete.json']:
 add(p)
for p in (OVERLAY/'maps').glob('*'):
 if p.suffix in ('.png','.webp','.json','.pgw','.prj'):add(p)
# The revised city hierarchy is packed losslessly into eight diagnostic sprites
# per city. The 20,000 individual source PNGs would exceed the Pages file cap.
CITY=BASE/'spatial_regions_city_core_v2_20260928/atlas_public_50m'
for p in CITY.rglob('*'):
 if p.is_file():add(p)
# Preserve earlier bookmarked city URLs as redirects to the replacement atlas.
OLD_CITY=BASE/'spatial_regions_adaptive'
old_root=STAGE/OLD_CITY.relative_to(ROOT)
old_root.mkdir(parents=True,exist_ok=True)
new_url='/'+CITY.relative_to(ROOT).as_posix()+'/'
def redirect(dest,target):
 dest.parent.mkdir(parents=True,exist_ok=True)
 dest.write_text('<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0;url='+target+'"><title>City maps moved</title><a href="'+target+'">Open the revised city maps</a><script>location.replace('+json.dumps(target)+'+location.search+location.hash)</script>')
redirect(old_root/'index.html',new_url)
for p in (OLD_CITY/'cities').glob('*/index.html'):
 new=STAGE/CITY.relative_to(ROOT)/'cities'/p.parent.name/'index.html'
 target=new_url+'cities/'+p.parent.name+'/' if new.is_file() else new_url
 redirect(old_root/'cities'/p.parent.name/'index.html',target)
# Main report includes some scientific images outside the paginated visual index.
main=STAGE/REPORT.relative_to(ROOT)/'index.html';soup=BeautifulSoup(main.read_text(),'html.parser')
for details in list(soup.select('details')):
 if any(key in details.get_text(' ',strip=True).lower() for key in ('restricted zug','wsl zug','non-public wsl')):details.decompose()
for node in soup.select('[href]'):
 if any(k in node.get('href','').lower() for k in RESTRICTED):node.unwrap()
script=next((x for x in soup.find_all('script') if 'const catalog=' in x.get_text()),None)
if script:
 script.string=re.sub(r'const catalog=.*?;let page=',lambda _: 'const catalog='+json.dumps(figures,ensure_ascii=False).replace('</','<\\/')+';let page=',script.string or '',count=1,flags=re.S)
 script.string=(script.string or '').replace('im.alt=x.name',"im.alt=x.kind").replace('s.textContent=x.name',"s.textContent=x.name.split('/').pop().replace(/(?:19|20)\\d{6}[_-]?/g,'')")
for para in soup.find_all('p'):
 if 'Some linked external pages contain the preliminary, non-public WSL Zug material' in para.get_text():
  para.clear();para.append('Public research snapshot. Restricted collaborator material stays in the local research record; the results and visual examples here remain linked.')
mast=soup.select_one('.mast .badge')
if mast:
 mast.clear();mast.append('Research findings')
hero=soup.select_one('header.hero')
if hero and not hero.select_one('.feature-explorers'):
 entry=BeautifulSoup('''<div class="feature-explorers" aria-label="Explore the interactive results">
 <a href="manifold/"><strong>3D visual field</strong><span>Move through the continuous visual landscape and inspect profile similarity, recurrence and local differences.</span><em>Explore in 3D ↗</em></a>
 <a href="../spatial_regions_r1024/profile_colours/"><strong>National map</strong><span>Explore the region hierarchy over aerial imagery, with adjustable opacity and scale.</span><em>Open national map ↗</em></a>
 <a href="../spatial_regions_city_core_v2_20260928/atlas_public_50m/"><strong>City maps</strong><span>Choose an urban area and inspect nested views at finer local detail.</span><em>Choose a city ↗</em></a>
 </div>''','html.parser').div
 sub=hero.select_one('.sub')
 if sub:sub.insert_after(entry)
main.write_text(str(soup))
(STAGE/REPORT.relative_to(ROOT)/'visual_catalog.json').write_text(json.dumps(figures,ensure_ascii=False,indent=2))
# A short, visual home page puts the three principal explorers ahead of the
# long research report. Original deep links remain stable.
(STAGE/'index.html').write_text((ROOT/'scripts/one_off/research_site_home.html').read_text())
(STAGE/'robots.txt').write_text('User-agent: *\nDisallow: /\n')
# Pull in explicitly embedded images that sit outside the report tree.
for img in BeautifulSoup(main.read_text(),'html.parser').find_all('img'):
 u=urlsplit(img.get('src',''))
 if u.scheme or not u.path:continue
 p=(REPORT/unquote(u.path)).resolve()
 add(p)
# The synthesis and its light-background galleries share one public dark theme;
# the national region atlas and most scientific atlases already use dark chrome.
shutil.copy2(ROOT/'scripts/one_off/research_dark_theme.css',STAGE/'research-dark.css')
shutil.copy2(ROOT/'scripts/one_off/research_site_nav.css',STAGE/'research-site-nav.css')
for page in STAGE.rglob('*.html'):
 relative=page.relative_to(STAGE).as_posix()
 if relative in (REPORT.relative_to(ROOT).as_posix()+'/index.html',REPORT.relative_to(ROOT).as_posix()+'/methods.html'):
  theme='theme-methods' if relative.endswith('/methods.html') else 'theme-report'
 elif relative.startswith((REPORT.relative_to(ROOT)/'global_axis_pairs').as_posix()+'/') or relative.startswith((REPORT.relative_to(ROOT)/'biogeographic_pairs').as_posix()+'/'):
  theme='theme-pairs'
 elif relative.startswith(CITY.relative_to(ROOT).as_posix()+'/'):
  theme='theme-city'
 else:continue
 soup=BeautifulSoup(page.read_text(),'html.parser')
 if not soup.head:
  assert soup.html,page
  head=soup.new_tag('head')
  for child in list(soup.html.contents):
   if getattr(child,'name',None) in ('meta','title','style','link'):head.append(child.extract())
  soup.html.insert(0,head)
 if not soup.body:
  body=soup.new_tag('body')
  for child in list(soup.html.contents):
   if child is not soup.head:body.append(child.extract())
  soup.html.append(body)
 assert soup.head and soup.body,page
 soup.body['class']=list(dict.fromkeys(soup.body.get('class',[])+[theme]))
 style=soup.new_tag('link',rel='stylesheet',href='/research-dark.css')
 soup.head.append(style)
 page.write_text(str(soup))
# Date and timestamp fields are still retained in research data and asset
# paths; they are presentation metadata, not needed in public-facing copy.
month=r'(?:January|February|March|April|May|June|July|August|September|October|November|December)'
date_iso=re.compile(r'(?<!\d)(?:19|20)\d{2}[-/](?:0[1-9]|1[0-2])(?:[-/](?:0[1-9]|[12]\d|3[01]))?(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:\d{2})?)?')
date_day_month=re.compile(r'\b\d{1,2}(?:[–-]\d{1,2})?\s+'+month+r'\s+(?:19|20)\d{2}\b',re.I)
date_month_year=re.compile(r'\b'+month+r'(?:[–-]'+month+r')?\s+(?:19|20)\d{2}\b',re.I)
def remove_display_dates(value):
 s=str(value)
 s=s.replace('outputs_v2_vitl_sparse_atom_gram_20260925','the completed research runs')
 s=s.replace('Both Apple photographs are from August–September 2021.','Both Apple photographs were made in a similar season.')
 s=s.replace('Both photographs are Apple, September 2021.','Both photographs use Apple imagery from a similar season.')
 s=s.replace('Both are Apple, August–September 2021,','Both use Apple imagery from a similar season,')
 s=s.replace('Both are Apple, August–September 2021.','Both use Apple imagery from a similar season.')
 s=s.replace('Both are Apple, September 2021.','Both use Apple imagery from a similar season.')
 s=s.replace('Providers and seasons differ: the northern image is August 2021, the southern image April 2018.','Providers and seasons differ between the photographs.')
 s=s.replace('Municipality names follow the available 2018 polygons.','Municipality names follow the available municipality polygons.')
 if s.startswith('Campaign scope:'):s=re.sub(r'Campaign scope:.*?The report reads completed artifacts from','The report reads completed artifacts from',s,count=1)
 if s.startswith('Prepared from local artifacts on '):s=re.sub(r'Prepared from local artifacts on .*?\.','Prepared from the accepted local research artifacts.',s,count=1)
 s=date_day_month.sub('',s)
 s=date_month_year.sub('',s)
 s=date_iso.sub('',s)
 s=re.sub(r'\s*·\s*(?=[,.]|$)','',s)
 s=re.sub(r'\s+([,.])',r'\1',s)
 s=re.sub(r'\s{2,}',' ',s)
 return s
site_base='/'+BASE.relative_to(ROOT).as_posix()
destinations=[('Home','/'),('3D field',site_base+'/campaign_findings_20260927/manifold/'),('2D map',site_base+'/campaign_findings_20260927/manifold/map.html'),('National',site_base+'/spatial_regions_r1024/profile_colours/'),('Cities',site_base+'/spatial_regions_city_core_v2_20260928/atlas_public_50m/'),('Findings',site_base+'/campaign_findings_20260927/'),('Methods',site_base+'/campaign_findings_20260927/methods.html')]
for page in STAGE.rglob('*.html'):
 if page==STAGE/'index.html':continue
 relative=page.relative_to(STAGE).as_posix()
 if relative.startswith(OLD_CITY.relative_to(ROOT).as_posix()+'/'):continue
 soup=BeautifulSoup(page.read_text(errors='replace'),'html.parser')
 if soup.body and '/scene_graph_gallery/example/outlines/' not in relative:
  bar=soup.new_tag('div',attrs={'class':'research-topnav','role':'navigation','aria-label':'Explore the research site'})
  brand=soup.new_tag('a',href='/',attrs={'class':'research-brand'});brand.string='Swiss Landscape Signatures';bar.append(brand)
  links=soup.new_tag('div',attrs={'class':'research-links'})
  for label,url in destinations:
   a=soup.new_tag('a',href=url);a.string=label
   if (label=='3D field' and relative.endswith('/manifold/index.html')) or (label=='2D map' and relative.endswith('/manifold/map.html')) or (label=='National' and '/spatial_regions_r1024/' in relative) or (label=='Cities' and '/atlas_public_50m/' in relative) or (label=='Findings' and relative==REPORT.relative_to(ROOT).as_posix()+'/index.html') or (label=='Methods' and relative==REPORT.relative_to(ROOT).as_posix()+'/methods.html'):a['aria-current']='page'
   links.append(a)
  bar.append(links);soup.body.insert(0,bar)
  if soup.head:soup.head.append(soup.new_tag('link',rel='stylesheet',href='/research-site-nav.css'))
 for node in list(soup.find_all(string=True)):
  if node.parent and node.parent.name in ('script','style','noscript'):continue
  revised=remove_display_dates(node)
  if revised!=str(node):node.replace_with(revised)
 for node in soup.select('[alt],[title],[aria-label]'):
  for key in ('alt','title','aria-label'):
   if node.has_attr(key):node[key]=remove_display_dates(node[key])
 page.write_text(str(soup))
# Keep viewable public links intact. A local-only source link is displayed as text.
# No image may be missing; that is a deployment failure.
link_counts=Counter();missing_images=[]
for page in STAGE.rglob('*.html'):
 text=page.read_text(errors='replace')
 soup=BeautifulSoup(text,'html.parser')
 source=ROOT/page.relative_to(STAGE)
 for img in soup.find_all('img'):
  u=urlsplit(img.get('src',''))
  if u.scheme or not u.path:continue
  target=((STAGE/unquote(u.path).lstrip('/')) if u.path.startswith('/') else (page.parent/unquote(u.path))).resolve()
  if not target.exists():
   original=((ROOT/unquote(u.path).lstrip('/')) if u.path.startswith('/') else (source.parent/unquote(u.path))).resolve()
   if not add(original):missing_images.append((str(page.relative_to(STAGE)),u.path))
 for node in soup.find_all('a',href=True):
  u=urlsplit(node['href'])
  if u.scheme or u.netloc or not u.path:continue
  target=((STAGE/unquote(u.path).lstrip('/')) if u.path.startswith('/') else (page.parent/unquote(u.path))).resolve()
  if not target.exists():node.unwrap();link_counts['local_only_links_unwrapped']+=1
 if str(soup)!=text:page.write_text(str(soup))
if missing_images:raise RuntimeError(f'Missing embedded images: {missing_images[:12]} ({len(missing_images)} total)')
for rel in (
 REPORT.relative_to(ROOT)/'index.html',
 REPORT.relative_to(ROOT)/'methods.html',
 REPORT.relative_to(ROOT)/'clusters/index.html',
 NATIONAL.relative_to(ROOT)/'index.html',
 OVERLAY.relative_to(ROOT)/'index.html',
 CITY.relative_to(ROOT)/'index.html',
 CITY.relative_to(ROOT)/'cities/city-zurich/index.html',
 CITY.relative_to(ROOT)/'cities/city-bern/index.html',
 CITY.relative_to(ROOT)/'cities/city-geneve/index.html',
):
 assert (STAGE/rel).is_file(),f'Public exploration route missing: {rel}'
report_links={a.get('href','') for a in BeautifulSoup(main.read_text(),'html.parser').select('a[href]')}
assert '../spatial_regions_r1024/index.html' in report_links,'National atlas link lost from report'
assert '../spatial_regions_city_core_v2_20260928/atlas_public_50m/index.html' in report_links,'City atlas link lost from report'
assert '../axis_overlay_v1style_20260928/index.html' in report_links,'Axis overlay explorer link lost from report'
assert 'clusters/index.html' in report_links,'Visual clustering explorer link lost from report'
assert 'manifold/' in report_links,'Scale-adaptive manifold link lost from report'
for name in ('index.html','map.html','app.js','places.bin','cities.json','validation.json','viewpoints.bin','viewpoints.json',
             'localizability.bin','localizability-pilot.json','localizability-overview.png',
             'visual_recurrence.bin','visual_recurrence-pilot.json','viewpoints_all.json',
             'viewpoints_all_00.bin','viewpoints_all_01.bin','viewpoints_all_02.bin','viewpoints_all_03.bin'):
 assert (STAGE/REPORT.relative_to(ROOT)/'manifold'/name).is_file(),f'Manifold asset missing: {name}'
# No restricted material, no oversized file, Cloudflare Pages 20k-file free-tier cap.
files=[p for p in STAGE.rglob('*') if p.is_file()]
assert len(files)<=20000,len(files)
assert all(p.stat().st_size<=MAX_FILE for p in files)
assert not any(any(k in str(p).lower() for k in RESTRICTED) for p in files)
for p in STAGE.rglob('*.html'):
 if p.name=='index.html' and p.parent==STAGE:continue
 text=p.read_text(errors='replace')
 if any(k in text.lower() for k in ('external_evidence/zug_poly','external_evidence/zug_map')):raise RuntimeError(f'Restricted link in {p}')
status=dict(files=len(files),bytes=sum(p.stat().st_size for p in files),figures=len(figures),scene_graphs=106,local_only_links_unwrapped=link_counts['local_only_links_unwrapped'],restricted_wsl_files=0,stage=str(STAGE))
(STAGE/'deployment_manifest.json').write_text(json.dumps(status,indent=2))
print(json.dumps(status,indent=2))
