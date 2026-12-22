"""Package verified STL-coloured capture maps alongside the existing exports."""
from pathlib import Path
import hashlib
import html
import json
import shutil
import zipfile

ROOT = Path('/home/jubooz/landscape_signatures')
BASE = Path('/media/jubooz/Data_2/map_exports_20261130')
OUT = BASE / 'stl_points'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        while b := f.read(8 << 20):
            h.update(b)
    return h.hexdigest()


def main():
    manifest = OUT / 'POINT_EXPORTS.json'
    data = json.loads(manifest.read_text())
    verification = json.loads((OUT / 'INDEPENDENT_VERIFICATION.json').read_text())
    assert data['complete'] and verification['complete']
    assert verification['exports_manifest_sha256'] == sha(manifest)
    cards = []
    included = {manifest, OUT / 'INDEPENDENT_VERIFICATION.json'}
    assignments = OUT / 'CAPTURE_ASSIGNMENTS.json'
    assert assignments.is_file()
    included.add(assignments)
    for frame in data['frames']:
        files = frame['files']
        if isinstance(files, dict):
            files = list(files.values())
        for record in files:
            p = OUT / record['file']
            assert p.is_file() and sha(p) == record['sha256'], p
            included.add(p)
        included.add(OUT / (frame['id'] + '_FRAME.json'))
        stem = frame['id'] + '_stl_points_'
        preview = OUT / (frame['id'] + '_preview.jpg')
        assert preview.is_file()
        included.add(preview)
        title = frame['name']
        if frame['id'].startswith('switzerland'):
            title += ' · ' + ('visual-character rendering' if 'visual' in frame['id'] else 'region-map rendering')
        links = ' · '.join(f'<a href="{stem}{kind}.png" download>{label}</a>'
                           for kind, label in [('black', 'Black PNG'), ('transparent', 'Transparent PNG'),
                                               ('presentation', 'With title and scale')])
        cards.append(f'<section><h2>{html.escape(title)}</h2><p>{frame["width"]:,} × {frame["height"]:,} px</p>'
                     f'<a href="{stem}black.png"><img src="{preview.name}?v={sha(preview)[:12]}" alt="STL colours at capture locations"></a>'
                     f'<p>{links}</p></section>')
    for name in ['stl_legend_dark.png', 'source_audit/official_palette.json']:
        source = BASE / 'stl' / name
        target = OUT / source.name
        shutil.copy2(source, target)
        included.add(target)
    (OUT / 'index.html').write_text('''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>STL at sample locations</title>
<style>body{margin:0;background:#111417;color:#f3f4f5;font:16px/1.55 system-ui,sans-serif}main{max-width:1350px;margin:auto;padding:36px}h1{font-size:36px}h2{font-size:22px;margin-bottom:0}p{color:#bdc5cd}a{color:#a9d9f4}nav{display:flex;gap:24px;flex-wrap:wrap;margin:24px 0}section{margin:42px 0}section img{width:100%;max-height:690px;object-fit:contain;background:#000}footer{font-size:13px;margin-top:48px;border-top:1px solid #38404a;padding-top:20px}</style>
<main><h1>STL at sample locations</h1><p>The existing capture locations, coloured by their official Swiss landscape type. Map gaps remain visible.</p>
<nav><a href="../stl_sample_maps_20261130.zip" download>Download point maps</a><a href="../index.html">All exports</a><a href="stl_legend_dark.png">STL legend</a></nav>
''' + ''.join(cards) + '''<footer>Source: <a href="https://data.geo.admin.ch/browser/index.html#/collections/ch.are.landschaftstypen">ARE / geo.admin.ch</a>, data 31 August 2010. Official colours; original mapping scale 1:100,000. PNGs at 300 dpi, Swiss LV95 (EPSG:2056). Colours are assigned at capture coordinates; overlapping symbols are rendered using each base map's display rules. <a href="README.txt">File guide</a> · <a href="POINT_EXPORTS.json">Sampling and rendering details</a> · <a href="INDEPENDENT_VERIFICATION.json">Checks</a>.</footer></main></html>''')
    (OUT / 'README.txt').write_text(
        'STL AT SAMPLE LOCATIONS — 30 NOVEMBER 2026\n\n'
        'These images colour the existing mapped capture coordinates with the official STL type at each coordinate. '
        'They do not fill the STL polygons. Unphotographed areas remain empty.\n\n'
        'Choose the matching national canvas: 8,000 × 5,197 pixels for region maps, '
        '7,020 × 4,560 for the native national visual-character map. City frames are 6,000 × 6,000. '
        'The PNGs preserve geographic extents and have 300 dpi metadata. Transparent and black files are clean map panels; '
        'presentation files add the same 144-pixel top and 96-pixel bottom margins as the original exports. '
        'Worldfiles and projection sidecars place the PNGs in EPSG:2056.\n\n'
        'Official polygon membership is assigned at capture coordinates. Missing or outside memberships and exact sampling '
        'are recorded in POINT_EXPORTS.json. Point symbols and overlap handling follow the matching original rendering; '
        'national visual-character style uses its inherited 50 m Gaussian display. Display blends may mix colours at overlaps. '
        'Rendering resolution does not increase the precision of source mapping.\n\n'
        'Federal Office for Spatial Development ARE / geo.admin.ch, ch.are.landschaftstypen. '
        'Data 31 August 2010, original scale 1:100,000. Exact official colours and names are included in the palette and legend. '
        'The source GeoPackage is preserved in the separate STL polygon/overlay bundle.\n'
    )
    included.update([OUT / 'index.html', OUT / 'README.txt'])
    repro = OUT / 'reproduction'
    repro.mkdir(exist_ok=True)
    for name in ['export_stl_sample_maps_20261130.py', 'package_stl_sample_maps_20261130.py']:
        target = repro / name
        shutil.copy2(ROOT / 'scripts/one_off' / name, target)
        included.add(target)
    file_inventory = OUT / 'FILE_INVENTORY.json'
    file_inventory.write_text(json.dumps({'complete': True, 'files': {
        str(p.relative_to(OUT)): {'bytes': p.stat().st_size, 'sha256': sha(p)}
        for p in sorted(included)}}, indent=2) + '\n')
    included.add(file_inventory)
    archive = BASE / 'stl_sample_maps_20261130.zip'
    temp = archive.with_suffix('.partial')
    with zipfile.ZipFile(temp, 'w', compression=zipfile.ZIP_STORED) as z:
        for p in sorted(included):
            z.write(p, Path('stl_points') / p.relative_to(OUT))
    with zipfile.ZipFile(temp) as z:
        assert z.testzip() is None
    temp.replace(archive)
    print(json.dumps({'gallery': str(OUT / 'index.html'), 'zip': str(archive), 'files': len(included)}))


if __name__ == '__main__':
    main()
