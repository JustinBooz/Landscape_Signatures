"""Package verified 500 m display maps from the frozen multilevel release.

Scientific GeoTIFFs remain in the local source directory. The public website
keeps the original exact lossless RGBA renderings and their receipts, alongside
a separately receipted perceptual display treatment of the same supported
cells for the main profile and region colours.
"""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
from perceptual_current_maps import package_perceptual_maps
from homogeneity_display import package_homogeneity

HERE = Path('/media/jubooz/DISK_4/multilevel_maps_500m_20261009')
POINTS = Path('/media/jubooz/DISK_4/multilevel_point_gradient_20261009')
POINT32 = Path('/media/jubooz/DISK_4/multilevel_point_field32_20261009')
MODEL = '9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'
BOUNDS = [2483500.0, 1072000.0, 2833500.0, 1299000.0]


def package_current_maps(stage):
    stage = Path(stage)
    styled = json.loads((HERE / 'STYLED_MAPS.json').read_text())
    verified = json.loads((HERE / 'VERIFIED.json').read_text())
    assert styled['model'] == MODEL
    assert styled['bounds_west_south_east_north'] == BOUNDS
    assert styled['width'] == 700 and styled['height'] == 454 and styled['pixel_m'] == 500
    assert len(styled['axes']) == 2112
    assert styled['north_up'] and styled['one_pixel_per_cell']
    assert verified.get('complete', True) is not False
    # Coarse axis renders remain in the scientific source and prior deployment.
    # The verified numeric-field packager retires active copies separately.
    for path in ('regions/regions_neighbors8_cut16.webp',
                 'resemblance/resemblance_50000m_neighbor20.webp',
                 'similarity_display.webp', 'support_captures.webp'):
        assert (HERE / 'styled' / path).is_file(), path
    dest = stage / 'atlas/current'
    (dest / 'styled').mkdir(parents=True, exist_ok=True)
    subprocess.run(['rsync', '-a', '--delete', '--exclude=/axes/',
                    str(HERE/'styled')+'/', str(dest/'styled')+'/'], check=True)
    # A direction-specific numeric range is exposed by the browser next to a
    # single identical diverging gradient. Thousands of duplicate PNG legends
    # would crowd out the spatial payload under Pages' file-count limit.
    for duplicate in (dest/'styled/legends').glob('axis_*.png'):
        duplicate.unlink()
    for name in ('STYLED_MAPS.json', 'VERIFIED.json', 'RECURRENCE_EXACT.json'):
        shutil.copy2(HERE / name, dest / name)
    checks = {
        'regions/regions_neighbors8_cut16.webp': styled['regions']['8_16']['sha256'],
        'resemblance/resemblance_50000m_neighbor20.webp': styled['resemblance']['50000_20']['sha256'],
    }
    for path, expected in checks.items():
        actual = hashlib.sha256((dest / 'styled' / path).read_bytes()).hexdigest()
        assert actual == expected, path
    perceptual = package_perceptual_maps(HERE, dest)
    assert perceptual['model'] == MODEL
    package_homogeneity(Path('/media/jubooz/DISK_4/distribution_recurrence_20261012'), dest/'styled/homogeneity')
    point_receipt = json.loads((POINTS / 'POINT_GRADIENT.json').read_text())
    assert point_receipt['model'] == MODEL and point_receipt['captures'] == 9570939
    assert sum(item['points'] for item in point_receipt['strips']) == point_receipt['captures']
    point_dest = stage / 'atlas/point_field'
    if point_dest.exists(): shutil.rmtree(point_dest)
    point_dest.mkdir(parents=True, exist_ok=True)
    for item in [point_receipt['national']]:
        path = POINTS / item['file']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item['sha256'], path
        shutil.copy2(path, point_dest / path.name)
    point32 = json.loads((POINT32/'POINT_FIELD32.json').read_text())
    assert point32['model']==MODEL and point32['captures']==9570939
    assert sum(item['points'] for item in point32['strips'])==point32['captures']
    point32_dest=stage/'atlas/point_field32'
    if point32_dest.exists():shutil.rmtree(point32_dest)
    point32_dest.mkdir(parents=True,exist_ok=True)
    for item in point32['strips']:
        assert sum(part['points'] for part in item['parts'])==item['points']
        for part in item['parts']:
            path=POINT32/part['file']
            assert hashlib.sha256(path.read_bytes()).hexdigest()==part['sha256'],path
            shutil.copy2(path,point32_dest/path.name)
    shutil.copy2(POINT32/'POINT_FIELD32.json',point32_dest/'POINT_FIELD32.json')
    (dest/'axis_limits.json').write_text(json.dumps([item['limit_abs'] for item in styled['axes']],separators=(',',':')))
    return {'model': MODEL, 'bounds': BOUNDS, 'width': 700, 'height': 454,
            'axis_count': 2112, 'styled_sha256': hashlib.sha256((dest/'STYLED_MAPS.json').read_bytes()).hexdigest(),
            'representative_copy_hashes_verified': sorted(checks),
            'source': str(HERE), 'public_base': '/atlas/current/styled/',
            'website_perceptual_display_receipt': '/atlas/current/PERCEPTUAL_DISPLAY.json',
            'website_perceptual_profile_sha256': perceptual['profile_sha256'],
            'point_field_receipt': '/atlas/point_field32/POINT_FIELD32.json',
            'point_field_captures': point_receipt['captures'],
            'online_axis_legends':'one common coolwarm gradient plus /atlas/current/axis_limits.json',
            'scientific_rasters_remain_local': True}
