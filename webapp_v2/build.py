"""Package the v2 public atlas with the complete, unchanged v1 archive.

Uses the already public research package. No model is refit and private source
data are never scanned into the website. Run with the baukultur_vpr Python.
"""
from pathlib import Path
import hashlib
import json
import re
import shutil
import subprocess
from bs4 import BeautifulSoup
from copy_review import apply_copy_review
from field_pages import apply_field_pages
from axis_pages import apply_axis_pages
from national_pages import apply_national_pages
from findings_pages import apply_findings_pages
from atlas_pages import apply_atlas_pages
from prepare_atlas_rasters import prepare_atlas_rasters
from current_maps import package_current_maps
from axis_field import package_axis_field
from distribution_homogeneity import package_homogeneity_field
from current_manifold_data import package_current_manifold, require_complete_national, NATIONAL_SOURCE
from plonk_homogeneity import package_plonk_field
from plonk_evidence import package_plonk_evidence
from geographic_separation import package as package_geographic_separation, MODEL as SEPARATION_MODEL
from geographic_separation_evidence import package_geographic_separation_evidence
from visual_analogue_dispersion import package as package_visual_analogue_dispersion, require_complete as require_complete_analogue, SOURCE as ANALOGUE_SOURCE
from area_photos import package_area_photos
from prepare_axis_explorer import package_axis_explorer
from prepare_region_explorer import package_region_explorer, consolidate_region_publication
from direction_profiles import package_direction_profiles
from home_hero import package_home_hero
from retire_public_results import retire_public_results
from retire_similarity_experiments import retire_similarity_experiments
from local_region_comparison import package_local_region_comparison
from current_region_navigation import package_current_region_navigation
from region_evidence import package_region_evidence
from wsl_experiment_page import package_wsl_experiment
from site_footer import apply_site_footer

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'webapp_v2'
RESEARCH = ROOT / 'v2_data/cloudflare_research_pages_20260928'
ARCHIVE = ROOT / 'v2_data/site_archive_v1_20261008'
STAGE = ROOT / 'v2_data/cloudflare_main_v2_20261008'
BASE = Path('graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925')
REPORT = BASE / 'campaign_findings_20260927'
CITY = BASE / 'spatial_regions_city_core_v2_20260928/atlas_public_50m'
OLD_DEPLOYMENT = 'https://4489553f.swiss-landscape-signatures.pages.dev'
PLONK_FIT = Path('/media/jubooz/DISK_4/plonk_localizability_20261012')
SEPARATION_SOURCE = Path('/media/jubooz/DISK_4/geographic_separation_20261013')

# Frontends require the new metric. Refuse incomplete scoring before any staging
# copies or presentation rewrites; never publish an earlier metric as fallback.
analogue_national_receipt = require_complete_analogue(ANALOGUE_SOURCE)
national_localizability_receipt = require_complete_national(NATIONAL_SOURCE)
separation_national = json.loads((SEPARATION_SOURCE/'NATIONAL.json').read_text())
separation_audit = json.loads((SEPARATION_SOURCE/'review/NATIONAL_AUDIT.json').read_text())
if not (separation_national.get('complete') and separation_national.get('model') == SEPARATION_MODEL
        and separation_audit.get('complete') and separation_audit.get('national_sha256') ==
        hashlib.sha256((SEPARATION_SOURCE/'NATIONAL.json').read_bytes()).hexdigest()):
    raise ValueError('The current public geographic-separation result must be complete and independently checked')
assert (ARCHIVE / 'dist/index.html').is_file(), 'Archive the live v1 build first'
assert (RESEARCH / 'deployment_manifest.json').is_file(), 'Public research package missing'
STAGE.mkdir(parents=True, exist_ok=True)
subprocess.run(['rsync', '-a', '--exclude=/index.html', '--exclude=/robots.txt',
                '--exclude=/deployment_manifest.json', str(RESEARCH)+'/', str(STAGE)+'/'], check=True)
# A regular static rebuild must not retain a previously staged API gateway.
# Add it explicitly with landscape_index_hosting/package_worker.py only after
# the release's backend and Pages bindings have been reviewed.
(STAGE / '_worker.js').unlink(missing_ok=True)
archive_stage = STAGE / 'archive/v1'
archive_stage.mkdir(parents=True, exist_ok=True)
subprocess.run(['rsync', '-a', str(ARCHIVE / 'dist')+'/', str(archive_stage)+'/'], check=True)
for name in ('index.html', 'site.css', 'landscape-index-theme.css', 'site.js', 'landscape-index-report.js', 'biel-local.js', 'biel-local.css', 'biel-report.js', 'favicon.svg', 'explorer-theme.css', 'research.html'):
    shutil.copy2(SOURCE / name, STAGE / name)
(STAGE / 'atlas').mkdir(exist_ok=True)
shutil.copy2(SOURCE / 'swiss_boundary_2056.json', STAGE / 'atlas/swiss-boundary-2056.json')
shutil.copy2(RESEARCH / CITY / 'publication_status.json', STAGE / 'cities.json')
(STAGE / 'assets').mkdir(exist_ok=True)
shutil.copytree(SOURCE / 'assets/fonts', STAGE / 'assets/fonts', dirs_exist_ok=True)

# Rebuild presentation overrides from preserved public sources each time.
# No fitting or new scientific data is performed by this packaging step.
copy_receipt = apply_copy_review(STAGE, BASE, REPORT, CITY)
field_receipt = apply_field_pages(STAGE, REPORT)
axis_receipt = apply_axis_pages(STAGE, BASE, REPORT)
national_receipt = apply_national_pages(STAGE, BASE)
atlas_raster_receipt = prepare_atlas_rasters(STAGE, BASE)
current_maps_receipt = package_current_maps(STAGE)
home_hero_receipt = package_home_hero(STAGE)
direction_receipt = package_axis_explorer(STAGE)
region_explorer_receipt = package_region_explorer(STAGE)
local_region_comparison_receipt = package_local_region_comparison(STAGE)
axis_field_receipt = package_axis_field(STAGE)
comparison_homogeneity_receipt = package_homogeneity_field(STAGE)
homogeneity_field_receipt = package_plonk_field(STAGE, NATIONAL_SOURCE)
current_manifold_receipt = package_current_manifold(STAGE)
separation_manifest = package_geographic_separation(STAGE, SEPARATION_SOURCE)
geographic_separation_receipt = {k: separation_manifest[k] for k in
    ('schema','complete','metric_id','model','captures','supported','radii_km','default_radius_km')}
geographic_separation_receipt['manifest_sha256'] = hashlib.sha256(
    (STAGE/'atlas/geographic_separation/SEPARATION.json').read_bytes()).hexdigest()
current_maps_receipt['styled_sha256'] = axis_field_receipt['published_style_sha256']
current_maps_receipt['axis_render_archive'] = axis_field_receipt['old_render_archive']
region_bundle_receipt = consolidate_region_publication(STAGE)
current_region_navigation_receipt = package_current_region_navigation(STAGE)
region_evidence_receipt = package_region_evidence(STAGE)
direction_profiles_receipt = package_direction_profiles(STAGE)
area_photos_receipt = package_area_photos(STAGE)
plonk_evidence_receipt = package_plonk_evidence(STAGE, PLONK_FIT)
geographic_separation_evidence_receipt = package_geographic_separation_evidence(STAGE, SEPARATION_SOURCE, PLONK_FIT)
analogue_manifest = package_visual_analogue_dispersion(STAGE, ANALOGUE_SOURCE)
analogue_receipt = {k: analogue_manifest[k] for k in ('schema','complete','metric_id','model','captures','supported','reference_count','radii_km','default_radius_km')}
analogue_receipt['manifest_sha256'] = hashlib.sha256((STAGE/'atlas/visual_analogue_dispersion/DISPERSION.json').read_bytes()).hexdigest()
findings_receipt = apply_findings_pages(STAGE, BASE, REPORT)
atlas_receipt = apply_atlas_pages(STAGE, BASE, REPORT)
retirement_receipt = retire_public_results(STAGE, REPORT)
retire_similarity_experiments(STAGE)
theme_hash = hashlib.sha256((STAGE/'explorer-theme.css').read_bytes()).hexdigest()[:12]
theme_link = f'<link rel="stylesheet" href="/explorer-theme.css?v={theme_hash}">'
for page in list((STAGE/BASE).rglob('*.html')) + list((STAGE/'discoveries').glob('*.html')) + [STAGE/'research.html', STAGE/'atlas/index.html']:
    content = page.read_text()
    content = content.replace('</head>', theme_link+'</head>', 1)
    page.write_text(content)

# Content versions invalidate cached frontend files while leaving scientific
# payloads and archived source bytes unchanged.
biel_css_version = hashlib.sha256((STAGE / "biel-local.css").read_bytes()).hexdigest()[:12]
biel_js = STAGE / "biel-local.js"
biel_source, biel_replacements = re.subn(r"href:'/biel-local\.css(?:\?v=[0-9a-f]{12})?'", "href:'/biel-local.css?v=" + biel_css_version + "'", biel_js.read_text())
if biel_replacements != 1:
    raise ValueError('Expected exactly one Biel stylesheet URL for content-version binding')
biel_js.write_text(biel_source)
html = (STAGE / 'index.html').read_text()
for name in ('site.css', 'landscape-index-theme.css', 'site.js', 'landscape-index-report.js', 'biel-local.js', 'biel-local.css', 'biel-report.js'):
    sha = hashlib.sha256((STAGE / name).read_bytes()).hexdigest()[:12]
    html = html.replace('/'+name+'"', '/'+name+'?v='+sha+'"')
(STAGE / 'index.html').write_text(html)
(STAGE / '_headers').write_text('''/
  Cache-Control: no-cache
/index.html
  Cache-Control: no-cache
/site.js
  Cache-Control: no-cache
/landscape-index-report.js
  Cache-Control: no-cache
/site.css
  Cache-Control: no-cache
/cities.json
  Cache-Control: no-cache
/atlas/plonk_field/PLONK_FIELD.json
  Cache-Control: no-cache
/atlas/geographic_separation/SEPARATION.json
  Cache-Control: no-cache
/atlas/geographic_separation/evidence/index.html
  Cache-Control: no-cache
/atlas/separation-field-worker.js
  Cache-Control: no-cache
/atlas/visual_analogue_dispersion/DISPERSION.json
  Cache-Control: no-cache
/atlas/visual_analogue_dispersion/evidence/index.html
  Cache-Control: no-cache
/atlas/visual_analogue_dispersion/examples/index.html
  Cache-Control: no-cache
/atlas/analogue-dispersion-worker.js
  Cache-Control: no-cache
/atlas/current_manifold/MANIFOLD.json
  Cache-Control: no-cache
/atlas/index.html
  Cache-Control: no-cache
/explorer-theme.css
  Cache-Control: no-cache
/research.html
  Cache-Control: no-cache
/archive/v1/*
  Cache-Control: public, max-age=86400
/atlas/axis_field/scores/*
  Content-Type: application/octet-stream
  Cache-Control: public, max-age=14400, no-transform
''')
with (STAGE / '_headers').open('a') as headers:
    headers.write('''/WSL_Experiment/*
  X-Robots-Tag: noindex, nofollow, noarchive
  Cache-Control: no-cache
''')
(STAGE / 'robots.txt').write_text('User-agent: *\nDisallow: /archive/\n')
(STAGE / 'archive/index.html').write_text('''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Site archive · Swiss Landscape Signatures</title><style>body{background:#0a0a0b;color:white;font:18px/1.6 Helvetica,Arial;padding:6vw;max-width:760px}a{color:white}h1{font-weight:500}</style><a href="/">← Current site</a><h1>The v1 site archive</h1><p>The complete earlier atlas is preserved here, including its manifold, communities, archetypes, ICA components and supporting data. Its results and methods belong to v1.</p><p><a href="v1/">Open the preserved v1 site →</a></p></html>''')

manifest_path = ARCHIVE / 'archive_manifest.json'
if not manifest_path.exists():
    archived_files = {str(p.relative_to(ARCHIVE / 'dist')): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in sorted((ARCHIVE / 'dist').rglob('*')) if p.is_file()}
    manifest_path.write_text(json.dumps({'original_deployment': OLD_DEPLOYMENT,
        'original_domain': 'https://landscape-signatures.com',
        'live_frontend_matched_before_archive': ['index.html', 'app.js', 'field3d.html', 'style.css'],
        'files': archived_files}, indent=2))
archive_manifest = json.loads(manifest_path.read_text())
for relative, sha in archive_manifest['files'].items():
    assert hashlib.sha256((archive_stage / relative).read_bytes()).hexdigest() == sha, relative
shutil.copy2(manifest_path, STAGE / 'archive/manifest.json')

# The user-authorized unlisted tool is retained on every subsequent site build.
from study_tool import package_study_tool
study_tool_receipt = package_study_tool(STAGE)
# Package the unlisted, preliminary Zug comparison from the audited direct test.
# Raw WSL vectors and void cell-level recovery maps are excluded.
wsl_experiment_receipt = package_wsl_experiment(STAGE)
site_footer_receipt = apply_site_footer(STAGE)

# Focused deployment checks: primary routes, archived bytes, public-only assets,
# and Pages limits. The existing data instruments are not rerun here.
for path in [REPORT/'manifold/index.html', REPORT/'manifold/map.html',
             BASE/'axis_overlay_v1style_20260928/index.html',
             BASE/'spatial_regions_r1024/profile_colours/index.html',
             CITY/'cities/city-zurich/index.html', REPORT/'methods.html', REPORT/'index.html']:
    assert (STAGE/path).is_file(), path
root = BeautifulSoup((STAGE/'index.html').read_text(), 'html.parser')
assert not any(a.get('data-view') == 'communities' for a in root.select('nav a'))
assert {'manifold','atlas','cities'} <= {a.get('data-view') for a in root.select('nav a')}
city_roster = json.loads((STAGE/'cities.json').read_text())
for city in city_roster['cities']:
    if city['ready']: assert (STAGE/'atlas/region_explorer'/city['region_id']/'map.bin.gz').is_file(), city['name']
files = [p for p in STAGE.rglob('*') if p.is_file()]
assert len(files) < 20000, len(files)
assert all(p.stat().st_size <= 25*1024*1024 for p in files)
assert not any(k in str(p).lower() for p in files for k in ('/geodata/', 'wsl_zug', 'zug_poly', 'zug_map'))
receipt = {'project': 'swiss-landscape-signatures', 'domain': 'landscape-signatures.com',
           'source': 'webapp_v2', 'display_generation': 'multilevel_500m_20261009 with preserved sparse-atom explorers',
           'newer_multilevel_model_maps_included': True,
           'archive_url': '/archive/v1/', 'original_deployment': OLD_DEPLOYMENT,
           'archive_files_verified': len(archive_manifest['files']),
           'copy_review': copy_receipt, 'field_review': field_receipt,
           'axis_review': axis_receipt,
           'national_review': national_receipt, 'findings_review': findings_receipt,
           'current_maps': current_maps_receipt,
           'axis_field': axis_field_receipt,
           'homogeneity_field': homogeneity_field_receipt,
           'comparison_homogeneity_field': comparison_homogeneity_receipt,
           'national_localizability': national_localizability_receipt,
           'plonk_evidence': plonk_evidence_receipt,
           'visual_analogue_dispersion': analogue_receipt,
           'geographic_separation': geographic_separation_receipt,
           'geographic_separation_evidence': geographic_separation_evidence_receipt,
           'current_manifold': current_manifold_receipt,
           'area_photos': area_photos_receipt,
           'wsl_experiment': wsl_experiment_receipt,
           'site_footer': site_footer_receipt,
           'home_hero': home_hero_receipt,
           'retired_presentations': retirement_receipt,
           'direction_explorer': direction_receipt,
           'region_explorer': region_explorer_receipt,
           'local_region_comparison': local_region_comparison_receipt,
           'region_publication_bundle': region_bundle_receipt,
           'current_region_navigation': current_region_navigation_receipt,
           'region_evidence': region_evidence_receipt,
           'direction_profiles': direction_profiles_receipt,
           'atlas_review': atlas_receipt, 'atlas_rasters': {
               'count': atlas_raster_receipt['count'],
               'projection': 'EPSG:2056', 'receipt': '/atlas/maps/receipt.json',
               'scientific_reinterpretation': False},
           'city_explorers': sum(c['ready'] for c in city_roster['cities']),
           'files': len(files), 'bytes': sum(p.stat().st_size for p in files)}
(STAGE/'release.json').write_text(json.dumps(receipt, indent=2))
print(json.dumps(receipt, indent=2))
