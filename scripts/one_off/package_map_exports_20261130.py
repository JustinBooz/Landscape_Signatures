"""Package verified maps and the requested dark concordance graph.

An exact file allowlist prevents superseded analyses, thumbnails or source
scripts that remain locally from entering the delivered ZIP.
"""
from pathlib import Path
import hashlib
import html
import json
import math
import shutil
import zipfile
from datetime import datetime, timezone
from html.parser import HTMLParser
from urllib.parse import urlsplit, unquote
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = Path('/media/jubooz/Data_2/map_exports_20261130')
CONCORDANCE = OUT / 'stl_concordance'
GRAPH_STEM = 'stl_spatial_concordance_distribution_dark'
GRAPH_FILES = (
    GRAPH_STEM + '.png', GRAPH_STEM + '.svg', 'CAPTION.txt',
    'results.json', 'protocol.json', 'battery.json', 'arrays.npz',
    'independent_verification.json', 'DISTRIBUTION_FIGURE.json', 'DISTRIBUTION_CAPTION.txt',
)
REPRODUCTION_SOURCES = (
    'scripts/one_off/export_region_maps_20261130.py',
    'scripts/one_off/export_visual_character_20261130.py',
    'scripts/one_off/evaluate_map_stl_concordance_20261130.py',
    'scripts/one_off/export_map_stl_concordance_distribution_20261130.py',
    'scripts/one_off/package_map_exports_20261130.py',
    'graph_pipeline/s20_stl_concordance.py',
    'config/ws1_preregistration.yaml',
)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        while b := f.read(8 << 20):
            h.update(b)
    return h.hexdigest()


def verified_inputs():
    result_path = CONCORDANCE / 'results.json'
    current = json.loads(result_path.read_text())
    verification = json.loads((CONCORDANCE / 'independent_verification.json').read_text())
    assert current['complete'] is True and verification['complete'] is True
    assert verification['results_sha256'] == digest(result_path), 'Stale concordance verification'
    rows = {row['map']: row for row in current['results']}
    assert len(current['results']) == 2 and set(rows) == {'visual_character', 'regionalization'}
    expected = {'visual_character': 'eta_squared', 'regionalization': 'adjusted_mutual_information'}
    for name, row in rows.items():
        assert row['statistic'] == expected[name]
        for field in ('exact_stl_observed', 'mosaic_observed', 'null_mean', 'null_q95', 'ratio_to_null_q95'):
            assert math.isfinite(row[field])
        assert row['null_q95'] > 0
        assert math.isclose(row['ratio_to_null_q95'], row['mosaic_observed'] / row['null_q95'], rel_tol=1e-10)
    for key in ('common_cells', 'blocks_10km', 'exact_categories', 'mosaic_categories'):
        assert current['counts'][key] > 0
    for filename in GRAPH_FILES:
        assert (CONCORDANCE / filename).is_file(), f'Missing concordance artifact: {filename}'
    figure = json.loads((CONCORDANCE / 'DISTRIBUTION_FIGURE.json').read_text())
    assert figure['results_sha256'] == digest(result_path), 'Stale figure source'
    assert figure['arrays_sha256'] == digest(CONCORDANCE / 'arrays.npz')
    assert figure['complete'] and not figure['new_analysis']
    for filename, record in figure['files'].items():
        assert digest(CONCORDANCE / filename) == record['sha256']
    for key in ('protocol', 'battery', 'arrays'):
        assert digest(Path(current[key]['path'])) == current[key]['sha256'], key
    visual_path = OUT / 'visual_character/VISUAL_CHARACTER_EXPORTS.json'
    visual = json.loads(visual_path.read_text())
    mask = json.loads((OUT / 'visual_character/SWISS_MASK_VERIFIED.json').read_text())
    regions = json.loads((OUT / 'regions/EXPORT_MANIFEST.json').read_text())
    assert visual['complete'] is True and regions['complete'] is True and mask['complete'] is True
    assert mask['export_receipt_sha256'] == digest(visual_path), 'Stale Swiss-mask verification'
    assert current['model'] == visual['model'] == regions['binding']['model']
    return current, rows, visual, regions


def main():
    current, scores, visual, regions = verified_inputs()
    summary = ('Both observed maps have higher STL concordance than all 200 spatially shuffled comparisons. '
               'The lines show the full shuffled distributions; coloured vertical marks show the observed scores.')
    counts = current['counts']
    thumbs = OUT / 'previews'
    thumbs.mkdir(exist_ok=True)
    allowed_files = set()
    expected_hashes = {}
    group_images = {'stl_concordance': [CONCORDANCE / (GRAPH_STEM + '.png')],
                    'visual_character': [], 'regions': []}

    def include(path, expected_sha=None):
        path = Path(path)
        assert path.is_file(), f'Missing artifact: {path}'
        path.resolve().relative_to(OUT.resolve())
        allowed_files.add(path)
        if expected_sha:
            expected_hashes[path] = expected_sha
        return path

    for name in GRAPH_FILES:
        include(CONCORDANCE / name)
    include(OUT / 'visual_character/VISUAL_CHARACTER_EXPORTS.json')
    include(OUT / 'visual_character/SWISS_MASK_VERIFIED.json')
    for record in [visual['national'], *visual['cities'].values()]:
        for artifact in record['outputs']:
            p = include(artifact['file'], artifact['sha256'])
            group_images['visual_character'].append(p)
        if 'colour_frame' in record:
            include(record['colour_frame']['file'], record['colour_frame']['sha256'])
    include(OUT / 'regions/EXPORT_MANIFEST.json')
    for record in regions['maps']:
        for artifact in record['files'].values():
            p = include(OUT / 'regions' / artifact['file'], artifact['sha256'])
            group_images['regions'].append(p)
        stem = record['files']['presentation']['file'].removesuffix('_presentation.png')
        include(OUT / 'regions' / (stem + '.json'))
    assert len(group_images['visual_character']) == 12 and len(group_images['regions']) == 35
    for p, expected in expected_hashes.items():
        assert digest(p) == expected, f'Artifact differs from verified manifest: {p}'

    stl_available = (OUT / 'stl/FILE_INVENTORY.json').is_file()
    if stl_available:
        stl_check = json.loads((OUT / 'stl/INDEPENDENT_VERIFICATION.json').read_text())
        assert stl_check['complete'] is True
        assert stl_check['exports_manifest_sha256'] == digest(OUT / 'stl/STL_EXPORTS.json')
        stl_files = json.loads((OUT / 'stl/FILE_INVENTORY.json').read_text())['files']
        for relative, file_record in stl_files.items():
            path = include(OUT / 'stl' / relative)
            assert digest(path) == file_record['sha256'], relative
        include(OUT / 'stl/FILE_INVENTORY.json')
        include(OUT / 'stl_overlays_20261130.zip')

    points_available = (OUT / 'stl_points/FILE_INVENTORY.json').is_file()
    if points_available:
        point_check = json.loads((OUT / 'stl_points/INDEPENDENT_VERIFICATION.json').read_text())
        assert point_check['complete']
        assert point_check['exports_manifest_sha256'] == digest(OUT / 'stl_points/POINT_EXPORTS.json')
        point_files = json.loads((OUT / 'stl_points/FILE_INVENTORY.json').read_text())['files']
        for relative, file_record in point_files.items():
            path = include(OUT / 'stl_points' / relative)
            assert digest(path) == file_record['sha256'], relative
        include(OUT / 'stl_points/FILE_INVENTORY.json')
        include(OUT / 'stl_sample_maps_20261130.zip')

    inventory = []
    cards = {key: [] for key in group_images}
    all_links = []
    location_order = {'switzerland': 0, 'zurich': 1, 'biel': 2, 'zug': 3}
    for group, paths in group_images.items():
        for p in sorted(paths, key=lambda p: (location_order.get(p.stem.split('_')[0], 4), p.name)):
            with Image.open(p) as im:
                record = {'file': str(p.relative_to(OUT)), 'width': im.width, 'height': im.height,
                          'mode': im.mode, 'dpi': im.info.get('dpi'), 'bytes': p.stat().st_size,
                          'sha256': digest(p)}
                inventory.append(record)
                all_links.append(f'<li><a href="{record["file"]}" download>{html.escape(p.name)}</a> · {im.width:,} × {im.height:,}</li>')
                selected = (group == 'stl_concordance' or
                            (p.stem.endswith('_presentation') and
                             (group == 'visual_character' or p.stem.removesuffix('_presentation') in
                              ['switzerland_adaptive30_k200', 'zurich_15km_k500',
                               'biel_bienne_15km_k500', 'zug_15km_k500'])))
                if not selected:
                    continue
                im.thumbnail((1000, 720), Image.Resampling.LANCZOS)
                bg = Image.new('RGB', im.size, (12, 15, 20))
                if im.mode == 'RGBA':
                    bg.paste(im, mask=im.getchannel('A'))
                else:
                    bg.paste(im)
                thumb = thumbs / (group + '__' + p.stem + '.jpg')
                bg.save(thumb, quality=92)
                include(thumb)
                thumb_url = f'{thumb.relative_to(OUT)}?v={digest(thumb)[:16]}'
            location = {'switzerland': 'Switzerland', 'zurich': 'Zürich',
                        'biel': 'Biel/Bienne', 'zug': 'Zug'}.get(p.stem.split('_')[0])
            if group == 'stl_concordance':
                title = 'STL spatial concordance'
            elif group == 'visual_character':
                title = location + ' · visual character'
            else:
                title = location + ' · ' + ('30 captures / 200 regions' if location == 'Switzerland' else '500 regions')
            extra = ''
            if group != 'stl_concordance':
                stem = p.stem.removesuffix('_presentation')
                for variant in sorted(paths):
                    if variant == p or not variant.stem.startswith(stem + '_'):
                        continue
                    label = variant.stem.removeprefix(stem + '_').replace('_', ' ')
                    extra += f' · <a href="{variant.relative_to(OUT)}" download>{label}</a>'
            else:
                extra = f' · <a href="stl_concordance/{GRAPH_STEM}.svg" download>Editable SVG</a>'
            cards[group].append(f'<article><a href="{record["file"]}"><img loading="lazy" src="{thumb_url}" alt="{html.escape(title)}"></a><h3>{html.escape(title)}</h3><p>{record["width"]:,} × {record["height"]:,} pixels · <a href="{record["file"]}" download>PNG</a>{extra}</p></article>')
    assert all(cards.values())
    headers = {'regions': 'Geographic regions', 'visual_character': 'Visual character',
               'stl_concordance': 'STL spatial concordance'}
    sections = ''.join(f'<section id="{group}"><h2>{headers[group]}</h2><div class="grid">' + ''.join(entries) + '</div></section>'
                       for group, entries in cards.items())
    if stl_available:
        for path in sorted((OUT / 'stl').glob('*.png')):
            with Image.open(path) as im:
                inventory.append({'file': str(path.relative_to(OUT)), 'width': im.width, 'height': im.height,
                                  'mode': im.mode, 'dpi': im.info.get('dpi'), 'bytes': path.stat().st_size,
                                  'sha256': digest(path)})
        sections += '''<section id="stl"><h2>Official STL maps and overlays</h2><p>Transparent boundaries and official-colour maps aligned to the same Swiss and city canvases.</p><p><a href="stl/index.html">Choose an aligned STL layer</a> · <a href="stl_overlays_20261130.zip" download>Download STL bundle</a></p></section>'''
    if points_available:
        for path in sorted((OUT / 'stl_points').glob('*_stl_points_*.png')):
            with Image.open(path) as im:
                inventory.append({'file': str(path.relative_to(OUT)), 'width': im.width, 'height': im.height,
                                  'mode': im.mode, 'dpi': im.info.get('dpi'), 'bytes': path.stat().st_size,
                                  'sha256': digest(path)})
        sections = '''<section id="stl-points"><h2>STL at sample locations</h2><p>The existing capture locations, coloured by their official STL type, at the same map sizes.</p><p><a href="stl_points/index.html">Browse the STL point maps</a> · <a href="stl_sample_maps_20261130.zip" download>Download point maps</a></p></section>''' + sections
    doc = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Swiss Landscape Signatures · image exports</title>
<style>body{margin:0;background:#101319;color:#f0f3f7;font:16px/1.55 system-ui,sans-serif}main{max-width:1500px;margin:auto;padding:48px 36px}h1{font-size:38px;line-height:1.15;max-width:850px}h2{font-size:28px;margin-top:60px}h3{font-size:16px;font-weight:600;margin:14px 0 4px}p{color:#b7c3d2;max-width:1000px}a{color:#9cd2ff}nav{display:flex;gap:24px;flex-wrap:wrap;margin:30px 0}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:25px}article{border:1px solid #354150;padding:16px;background:#171d26}article img{width:100%;height:285px;object-fit:contain;background:#080b10}article p{font-size:13px;margin:0}.note{border-left:3px solid #f2bb78;padding:12px 20px;background:#1b2028}footer{margin-top:45px;color:#a7b4c7;font-size:13px}</style>
<main><p>SWISS LANDSCAPE SIGNATURES · 30 NOVEMBER 2026</p><h1>High-resolution maps and spatial concordance</h1>
<p>Switzerland, Zürich, Biel/Bienne and Zug. Original map memberships and colours, with the national visual-character image clipped to Switzerland. Transparent, black-background and labelled images are included.</p>
<nav><a href="#stl_concordance">STL graph</a><a href="#visual_character">Visual character</a><a href="#regions">Region maps</a><a href="map_exports_20261130.zip" download>Download complete ZIP</a><a href="README.txt">File guide</a></nav>
<p class="note">''' + summary + ''' Each map has its own concordance measure and horizontal scale. <a href="stl_concordance/DISTRIBUTION_CAPTION.txt">Figure explanation</a> · <a href="stl_concordance/CAPTION.txt">Full methods</a>.</p>
''' + sections + '''<details style="margin-top:40px"><summary>All image variants and additional region cuts</summary><ul>''' + ''.join(all_links) + '''</ul></details><footer>Image dimensions, source identities, settings and qualifications accompany the files. Scale bars use Swiss LV95. Export resolution does not change the underlying analytical resolution.</footer></main></html>'''
    (OUT / 'index.html').write_text(doc)
    if stl_available:
        doc = doc.replace('<a href="#regions">Region maps</a>', '<a href="#regions">Region maps</a><a href="stl/index.html">STL overlays</a>')
        (OUT / 'index.html').write_text(doc)
    if points_available:
        doc = doc.replace('<a href="#visual_character">Visual character</a>', '<a href="#visual_character">Visual character</a><a href="stl_points/index.html">STL point maps</a>')
        (OUT / 'index.html').write_text(doc)
    (OUT / 'README.txt').write_text(
        'SWISS LANDSCAPE SIGNATURES — IMAGE EXPORTS, 30 NOVEMBER 2026\n\n'
        'Open index.html to browse. Download the original PNG for its full resolution; the gallery uses smaller previews. '
        'The ZIP contains map variants, the single requested dark concordance graph with editable SVG, source receipts, '
        'verification, captions and selected reproduction/reference files. Only explicitly allowlisted files enter the ZIP. '
        'Superseded analyses, their figures, old thumbnails and old reproduction scripts are excluded.\n\n'
        'REGIONS: saved October 2026 model memberships and accepted palettes for Switzerland and the 15 km frames around '
        'Zürich, Biel/Bienne and Zug. Broad and fine cuts are descriptive resolutions, not selected numbers of natural types. '
        'Capture-point maps show membership at photographed positions. Analytical field companions are named separately. '
        'Transparent and black images omit labels; presentation images add a title and scale.\n\n'
        'RESOLUTION: national region PNGs are 8,000 pixels wide and city PNGs are 6,000 pixels wide; maps carry 300 dpi metadata. '
        'Regional analysis remains 500 m nationally and 50 m in cities. National K200 has no original stability diagnostics '
        'at that exact cut. STL concordance is a separate measurement, not a replacement for those diagnostics.\n\n'
        'VISUAL CHARACTER: the national display is a native 7,020 × 4,560 pixel crop at 50 m per display pixel. '
        'It is clipped to the shared Swiss boundary, including polygon holes: exterior RGBA is zero and every interior colour '
        'and opacity byte remains unchanged. All three city frames lie wholly inside this boundary; their exports are unchanged. '
        'SWISS_MASK_VERIFIED.json records independent checks. The existing national Gaussian display and city rendering recipes '
        'remain inherited. City colour palettes are fitted separately to each extent, so hues are not named types or directly '
        'comparable across extents. Display colours do not preserve every distance in the full model.\n\n'
        'STL CONCORDANCE: ' + summary + '\n'
        f'The two maps share {counts["common_cells"]:,} supported 1 km locations across {counts["blocks_10km"]:,} 10 km blocks. '
        f'Exact STL memberships represent {counts["exact_categories"]} categories; the 10 km modal reference retains '
        f'{counts["mosaic_categories"]}. Both the observed numerator and spatial-null denominator use that same modal reference. '
        'The line figure displays the empirical cumulative distribution of all 200 shuffled scores, with the observed score marked vertically. '
        'The separately recorded ratio divides observed concordance by the 95th percentile of the 10 km spatial-randomization null. '
        'Visual character uses eta-squared; regionalization uses adjusted mutual information. These are different statistics: '
        'their normalized ratios are not a ranking of map quality and are not percentages of categories recovered. '
        'The panels have different horizontal statistics and scales. The result is a descriptive spatial comparison of fixed maps, not independent photographic prediction or complete '
        'polygon recovery. The table also retains exact-STL values separately; those are separate from the matched-mosaic values plotted in the line figure. '
        'Read stl_concordance/CAPTION.txt, protocol.json, results.json and independent_verification.json for the full method, '
        'support, null construction and limits. Only a dark PNG and editable SVG are supplied.\n\n'
        'PROVENANCE: all geometry is Swiss LV95 (EPSG:2056). Maps use model '
        + current['model'] + '. Rendering does not refit the model. Printed point symbols do not establish geographic coverage '
        'or boundary precision. EXPORT_INVENTORY.json records image dimensions and SHA256 hashes plus the ZIP file allowlist. '
        'Reproduction scripts and the historical concordance source/configuration are included as source records. They depend '
        'on the project environment, other repository modules and source data; the ZIP is not a standalone training dataset.\n')
    if stl_available:
        with (OUT / 'README.txt').open('a') as f:
            f.write('\nOFFICIAL STL OVERLAYS: stl/index.html provides official-colour PNG/SVG maps and transparent boundary layers. '
                    'Choose the exact matching canvas; presentation overlays include the original title/scale padding. '
                    'The source GeoPackage, official palette, projection/worldfile sidecars and independent alignment verification '
                    'are included. See stl/README.txt for use and source attribution.\n')
    if points_available:
        with (OUT / 'README.txt').open('a') as f:
            f.write('\nSTL SAMPLE MAPS: stl_points/index.html provides official STL colours at the existing capture locations, '
                    'with the matching geographic frames, pixel dimensions and point-rendering styles. Source membership, missing coverage, '
                    'rendering details and independent checks accompany the images. Polygon-filled maps remain available separately.\n')

    reproduction = OUT / 'reproduction'
    for source_name in REPRODUCTION_SOURCES:
        source = ROOT / source_name
        assert source.is_file(), f'Missing reproduction source: {source}'
        destination = reproduction / source_name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        include(destination)
    for name in ('index.html', 'README.txt'):
        include(OUT / name)
    inventory_path = OUT / 'EXPORT_INVENTORY.json'
    allowed_files.add(inventory_path)
    relative_files = sorted(str(p.relative_to(OUT)) for p in allowed_files)
    assert all(name.split('/')[0] not in {'spatial_analysis', 'quantitative_analysis'} for name in relative_files)
    inventory_path.write_text(json.dumps({'complete': True, 'images': inventory,
        'concordance_results_sha256': digest(CONCORDANCE / 'results.json'),
        'concordance_verification_sha256': digest(CONCORDANCE / 'independent_verification.json'),
        'zip_file_allowlist': relative_files}, indent=2) + '\n')
    archive_path = OUT / 'map_exports_20261130.zip'
    temporary = OUT / 'map_exports_20261130.zip.partial'
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        for p in sorted(allowed_files):
            archive.write(p, p.relative_to(OUT))
    with zipfile.ZipFile(temporary) as archive:
        assert sorted(archive.namelist()) == relative_files
        assert archive.testzip() is None
        for item in inventory:
            assert hashlib.sha256(archive.read(item['file'])).hexdigest() == item['sha256']
    temporary.replace(archive_path)
    class Links(HTMLParser):
        def __init__(self):
            super().__init__()
            self.links = []
        def handle_starttag(self, tag, attrs):
            self.links.extend(v for k, v in attrs if k in ('href', 'src') and v)
    gallery_links = {}
    for name in ['index.html'] + (['stl/index.html'] if stl_available else []) + (['stl_points/index.html'] if points_available else []):
        parser = Links()
        parser.feed((OUT / name).read_text())
        checked = 0
        for link in parser.links:
            u = urlsplit(link)
            if u.scheme or u.netloc or not u.path:
                continue
            assert ((OUT / name).parent / unquote(u.path)).exists(), (name, link)
            checked += 1
        gallery_links[name] = checked
    delivery = {'complete': True, 'verified_at_utc': datetime.now(timezone.utc).isoformat(),
                'png_images': len(inventory), 'gallery_file_links_checked': gallery_links,
                'zip_files': len(relative_files), 'zip_bytes': archive_path.stat().st_size,
                'zip_sha256': digest(archive_path), 'index_sha256': digest(OUT / 'index.html'),
                'inventory_sha256': digest(inventory_path), 'old_analysis_excluded': True,
                'all_png_hashes_match_inside_and_outside_zip': True,
                'primary_graph': GRAPH_STEM, 'graph_figure_sha256': digest(CONCORDANCE / 'DISTRIBUTION_FIGURE.json')}
    for group, present in [('stl', stl_available), ('stl_points', points_available)]:
        if present:
            delivery[group] = {'complete': True, 'independent_verification_sha256': digest(OUT / group / 'INDEPENDENT_VERIFICATION.json')}
    (OUT / 'DELIVERY_VERIFIED.json').write_text(json.dumps(delivery, indent=2) + '\n')
    print(json.dumps({'images': len(inventory), 'zip_files': len(relative_files),
                      'zip_bytes': archive_path.stat().st_size, 'index': str(OUT / 'index.html')}))


if __name__ == '__main__':
    main()
