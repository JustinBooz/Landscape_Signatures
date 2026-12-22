#!/usr/bin/env python3
"""Browse and download exact-canvas official STL map layers."""
from pathlib import Path
import hashlib
import html
import json
import shutil
import zipfile

ROOT=Path('/home/jubooz/landscape_signatures')
BASE=Path('/media/jubooz/Data_2/map_exports_20261130')
OUT=BASE/'stl'


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    manifest=OUT/'STL_EXPORTS.json'
    data=json.loads(manifest.read_text())
    verify=json.loads((OUT/'INDEPENDENT_VERIFICATION.json').read_text())
    assert data['complete'] and verify['complete']
    assert verify['exports_manifest_sha256']==sha(manifest)
    cards=[]
    for f in data['frames']:
        for asset in f['files']: assert sha(OUT/asset['file'])==asset['sha256']
        stem=f['id']+'_stl_'
        title=f['name']
        if f['location']=='switzerland':
            title+=' · '+('region-map canvas' if f['id'].endswith('regions') else 'visual-character canvas')
        images=''
        for variant,preview,label in [('types','types','Official STL colours'),('boundaries_overlay','overlay','Boundaries over your map')]:
            p=OUT/f'{f["id"]}_{preview}_preview.jpg'
            images+=f'<a href="{stem}{variant}.png"><img src="{p.name}?v={sha(p)[:12]}" alt="{html.escape(label)}"><span>{label}</span></a>'
        cards.append(f'''<section><h2>{html.escape(title)}</h2><p>{f['width']:,} × {f['height']:,} px · matches your clean map canvas exactly</p>
<div class="pair">{images}</div><p class="downloads">
<a href="{stem}types.png" download>Colour map PNG</a> · <a href="{stem}types.svg" download>Colour map SVG</a> ·
<a href="{stem}boundaries_overlay.png" download>Transparent boundaries PNG</a> · <a href="{stem}boundaries_overlay.svg" download>Boundaries SVG</a> ·
<a href="{stem}boundaries_overlay_presentation.png" download>Boundaries for labelled presentation maps</a></p></section>''')
    source='https://data.geo.admin.ch/browser/index.html#/collections/ch.are.landschaftstypen'
    doc='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>STL maps and overlays</title>
<style>body{margin:0;background:#111417;color:#f0f3f5;font:16px/1.5 system-ui,sans-serif}main{max-width:1400px;margin:auto;padding:44px 32px}h1{font-size:38px;margin-bottom:14px}h2{font-size:23px;margin-bottom:4px}p{color:#bdc5cd}a{color:#a9d9f4}nav{display:flex;gap:24px;flex-wrap:wrap;margin:28px 0}section{margin:54px 0}.pair{display:grid;grid-template-columns:1fr 1fr;gap:18px}.pair a{display:block;background:#080b0e;text-decoration:none;padding:10px}.pair img{display:block;width:100%;height:360px;object-fit:contain}.pair span{display:block;padding:8px}.downloads{font-size:14px;line-height:2.1}.help{border-left:3px solid #a9d9f4;padding:12px 18px;background:#1a2026;max-width:1050px}footer{border-top:1px solid #38404a;padding-top:20px;font-size:13px;color:#aab2bb}@media(max-width:700px){.pair{grid-template-columns:1fr}.pair img{height:280px}main{padding:24px 18px}}</style>
<main><h1>STL maps and overlays</h1><p>Official Swiss landscape typology, aligned to your Switzerland, Zürich, Biel/Bienne and Zug exports.</p>
<nav><a href="../stl_overlays_20261130.zip" download>Download STL bundle</a><a href="../index.html">All map exports</a><a href="stl_legend_dark.png">High-resolution legend</a><a href="README.txt">Alignment guide</a></nav>
<p class="help">Place the transparent boundary PNG above the matching map at its original size, with both layers aligned at the top-left corner. Use the presentation overlay when your base map includes its title and scale bar. Colour maps can also be overlaid with reduced opacity.</p>
'''+''.join(cards)+f'''<section><h2>Official legend</h2><a href="stl_legend_dark.png"><img src="stl_legend_dark.png" style="width:100%;max-width:1200px" alt="Official STL colours and German type names"></a></section>
<footer>Source: <a href="{source}">Federal Office for Spatial Development ARE / geo.admin.ch</a>. Data: 31 August 2010. Official colours and names retained. Original mapping scale: 1:100,000; high-resolution exports preserve the source geometry rather than increasing its accuracy. Transparent PNGs are 300 dpi; SVGs retain vector boundaries. All files use Swiss LV95 (EPSG:2056). <a href="STL_EXPORTS.json">Export metadata</a> · <a href="INDEPENDENT_VERIFICATION.json">Alignment checks</a>.</footer></main></html>'''
    (OUT/'index.html').write_text(doc)
    guide='''STL MAPS AND OVERLAYS — 30 NOVEMBER 2026

Use index.html to choose the matching canvas. The PNG layers are transparent.

1. Clean map: put *_stl_boundaries_overlay.png over the matching clean visual-character or region map. Use original pixel dimensions and align both top-left corners. No cropping, translation, rotation or rescaling is required.
2. Labelled presentation map: use *_stl_boundaries_overlay_presentation.png. It includes144 transparent pixels above the geographic panel and96 below, exactly matching the existing title/scale layout.
3. Colour map: *_stl_types.png has official colours inside STL polygons and transparent surroundings. Set layer opacity in your graphics application if placing it over another map.
4. Vector files: the two SVGs per frame preserve unsimplified polygon geometry and default to the same pixel canvas. They can also be scaled without pixelation.

CANVASES
Switzerland regions:8000×5197px (presentation8000×5437).
Switzerland visual character:7020×4560px (presentation7020×4800).
Zürich, Biel/Bienne and Zug:6000×6000px each (presentation6000×6240). Each city layer matches BOTH its region and character exports.

The two Swiss canvases have identical geographic bounds but different native image dimensions. Choose the corresponding file; do not place the8000px version onto the7020px map without intentional rescaling. City canvases share exactly the same extents and dimensions across both map types.

GEOGRAPHIC INFORMATION
All layers are north-up EPSG:2056 (Swiss LV95). Each PNG has a PGW worldfile and PRJ projection sidecar. Copy these alongside the PNG when using GIS software. The worldfiles use pixel-centre coordinates; presentation worldfiles account for their blank top band. GeoPackage source and exact official SLD palette are included. Exact extents, base-map matches, dimensions, source identities and hashes are in STL_EXPORTS.json. Frame-specific *_RENDER.json files repeat the per-frame binding.

SOURCE
Federal Office for Spatial Development ARE / geo.admin.ch, ch.are.landschaftstypen. Official native EPSG:2056 GeoPackage LTS_20101025; data31August2010, assetupdated18January2025. It contains421 features and39 category values:38 landscape types plus Seefläche. Exact official colours and German names come from the WMS style. Some types intentionally share colours in the official style; no new palette was invented. The original scale is1:100000. Export pixel density is not additional source accuracy.

PROCESSING
One invalid source ring (OBJECT26.01) is repaired with make_valid, preserving area within floating-point precision. Features are dissolved by type, so only boundaries between category areas are shown. The same Swiss outline as your maps clips the layer; existing interior holes remain. No lake fill is added and no geometry simplification is performed. Lines are white with a narrow dark halo to remain visible over coloured map data. Preview JPGs show boundaries composited over unchanged original base-map pixels; the standalone PNG overlay contains no basemap.

ATTRIBUTION
Federal Office for Spatial Development ARE / geo.admin.ch. Data31August2010.
Collection:https://data.geo.admin.ch/browser/index.html#/collections/ch.are.landschaftstypen
Terms:https://opendata.swiss/en/terms-of-use/#terms_by
'''
    # Keep ordinary word/number spacing in the user-facing guide.
    for a,b in [('includes144','includes 144'),('and96','and 96'),(':8000',': 8000'),(':7020',': 7020'),(':6000',': 6000'),
                ('presentation8000','presentation 8000'),('presentation7020','presentation 7020'),('presentation6000','presentation 6000'),
                ('the8000','the 8000'),('the7020','the 7020'),('data31August2010','data 31 August 2010'),
                ('Data31August2010','Data 31 August 2010'),('assetupdated18January2025','asset updated 18 January 2025'),
                ('contains421','contains 421'),('and39','and 39'),('values:38','values: 38'),('is1:100000','is 1:100,000'),
                ('OBJECT26.01','OBJECT 26.01')]: guide=guide.replace(a,b)
    (OUT/'README.txt').write_text(guide)
    repro=OUT/'reproduction';repro.mkdir(exist_ok=True)
    for name in ['export_stl_overlays_20261130.py','package_stl_overlays_20261130.py']:
        shutil.copy2(ROOT/'scripts/one_off'/name,repro/name)
    files=sorted(p for p in OUT.rglob('*') if p.is_file() and not p.name.endswith(('.log','.partial')))
    filelist={str(p.relative_to(OUT)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in files if p.name!='FILE_INVENTORY.json'}
    (OUT/'FILE_INVENTORY.json').write_text(json.dumps(dict(complete=True,files=filelist),indent=2)+'\n')
    archive=BASE/'stl_overlays_20261130.zip'
    with zipfile.ZipFile(archive.with_suffix('.partial'),'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for p in sorted(OUT.rglob('*')):
            if p.is_file() and not p.name.endswith(('.log','.partial')): z.write(p,Path('stl')/p.relative_to(OUT))
    with zipfile.ZipFile(archive.with_suffix('.partial')) as z: assert z.testzip() is None
    archive.with_suffix('.partial').replace(archive)
    print(json.dumps({'gallery':str(OUT/'index.html'),'zip':str(archive),'zip_bytes':archive.stat().st_size}))


if __name__=='__main__':main()
