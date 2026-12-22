"""Route the named-city catalogue to verified current-model regionalizations.

The original 55-city publication catalogue and older scientific products remain
intact. Readiness here means an independently verified current primary map is
packaged; it does not claim completed robustness or human validation.
"""
from pathlib import Path
import hashlib
import html
import json
import math
import re
import unicodedata
from urllib.parse import urlencode

BASE = Path('graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925')
OLDER_CITY = BASE / 'spatial_regions_city_core_v2_20260928/atlas_public_50m'
OLDER_NATIONAL = BASE / 'spatial_regions_r1024/profile_colours'
NATIONAL_ROUTE = '/#/atlas?' + urlencode({
    'layers': 'imagery,current-regions', 'm_region': 'national/gaussian_00001'})


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _label_earlier_pages(stage, cities):
    pages = [(stage/OLDER_CITY/'index.html', '/#/cities'),
             (stage/OLDER_NATIONAL/'index.html', NATIONAL_ROUTE),
             (stage/BASE/'spatial_regions_r1024/index.html', NATIONAL_ROUTE)]
    pages += [(stage/OLDER_CITY/city['url'], city['current_url'] or '/#/cities')
              for city in cities if city.get('url')]
    changed = []
    for path, current_url in pages:
        if not path.is_file():
            continue
        text = path.read_text()
        banner = (
            '<aside id="current-region-navigation-notice" role="note" '
            'style="background:#171717;color:#fff;border-bottom:1px solid #555;'
            'padding:16px 24px;font:15px/1.5 Areal,Arial,sans-serif">'
            '<strong>Earlier regionalization results.</strong> These maps and their '
            'robustness checks belong to the earlier sparse-atom model. '
            '<a style="color:inherit;text-decoration:underline" href="'
            + html.escape(current_url, quote=True)
            + '">Open the current regionalizations →</a></aside>')
        if 'id="current-region-navigation-notice"' in text:
            text = re.sub(r'<aside id="current-region-navigation-notice".*?</aside>',
                          lambda _: banner, text, count=1, flags=re.S)
        else:
            text, count = re.subn(r'(<body\b[^>]*>)', lambda match: match[0]+banner,
                                 text, count=1, flags=re.I)
            assert count == 1, path
        # Shared current-navigation links must not reopen an earlier analysis.
        for previous, current in [(OLDER_CITY, '/#/cities'),
                                  (OLDER_NATIONAL, NATIONAL_ROUTE)]:
            for ending in ('/', '/index.html'):
                text = text.replace('href="/'+str(previous)+ending+'"',
                                    'href="'+html.escape(current, quote=True)+'"')
        path.write_text(text)
        changed.append(str(path.relative_to(stage)))
    return changed


def package_current_region_navigation(stage):
    stage = Path(stage)
    catalogue_path = stage/OLDER_CITY/'publication_status.json'
    index_path = stage/'atlas/region_explorer/index.json'
    catalogue = json.loads(catalogue_path.read_text())
    index = json.loads(index_path.read_text())
    assert len(catalogue['cities']) == 55
    scopes = {}
    for record in index['maps']:
        if record['scope'] == 'national' or record.get('delivery_verified') is not True:
            continue
        # Bounded local comparisons never stand in for a city's verified primary.
        if record.get('local_extent_refit'):
            continue
        assert record['model'] == index['model']
        scopes.setdefault(record['scope'], []).append(record)
    cities = []
    seen = set()
    for original in catalogue['cities']:
        if original.get('url'):
            city_slug = original['url'].split('/')[1]
        else:
            name = unicodedata.normalize('NFKD', original['name']).encode('ascii', 'ignore').decode().lower()
            city_slug = 'city-'+re.sub(r'[^a-z0-9]+', '-', name).strip('-')
        assert city_slug not in seen
        seen.add(city_slug)
        available = scopes.get(city_slug, [])
        city = dict(original, slug=city_slug, scope=city_slug,
                    earlier_ready=original['ready'], earlier_url=original['url'],
                    ready=bool(available), centre=None, region_id=None,
                    current_url=None, region_maps=[],
                    status='Current regionalization awaiting verification')
        if available:
            # Keep the existing support30 display convention when verified.
            # The closest completed support is only an initial UI choice.
            preferred = min(available, key=lambda row: (
                row.get('level') != 30, abs(row.get('level', 30)-30), row['id']))
            core = preferred['core_bounds']
            assert len(core) == 4 and all(math.isfinite(v) for v in core)
            assert core[2] > core[0] and core[3] > core[1]
            city.update(
                centre=[(core[0]+core[2])/2, (core[1]+core[3])/2],
                core_bounds=core, core_width_km=(core[2]-core[0])/1000,
                region_id=preferred['id'],
                region_maps=sorted(row['id'] for row in available),
                current_url='/#/cities?'+urlencode({'city': city_slug, 'width': 15}),
                status='Current primary regionalization independently verified',
                diagnostics=preferred.get('diagnostics', 'Not supplied'),
                verification_sha256=preferred['verification_sha256'])
        cities.append(city)
    ready = sum(city['ready'] for city in cities)
    result = {
        'generation': 'current-model-verified-region-navigation',
        'model': index['model'], 'ready': ready, 'total': len(cities),
        'view_widths_km': [15, 10, 5], 'coordinate_system': 'EPSG:2056',
        'cities': cities,
        'availability': 'Only delivery-verified current primary city maps are ready; '
                        'robustness completion is separate and not implied.',
        'source_catalogue': str(catalogue_path.relative_to(stage)),
        'source_catalogue_sha256': _sha(catalogue_path),
        'source_region_index_sha256': _sha(index_path),
        'earlier_catalogue_generation': catalogue.get('generation'),
        'national_route': NATIONAL_ROUTE}
    (stage/'cities.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    labelled = _label_earlier_pages(stage, cities)
    return {'cities': len(cities), 'ready': ready, 'model': index['model'],
            'cities_sha256': _sha(stage/'cities.json'),
            'catalogue_source_preserved': _sha(catalogue_path) == result['source_catalogue_sha256'],
            'earlier_pages_labelled': labelled, 'national_route': NATIONAL_ROUTE}
