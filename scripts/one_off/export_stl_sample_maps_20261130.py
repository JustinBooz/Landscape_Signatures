#!/usr/bin/env python3
"""Official STL colours at the existing observed capture positions.

Resumable capture-to-polygon assignment; no polygon painting or model fitting.
Run through the shared memory gate with 6 GiB. Output uses the original region
point renderer and, separately, the native national character support recipe.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('OMP_NUM_THREADS', '2')

import geopandas as gpd
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pyproj import CRS
from scipy.ndimage import gaussian_filter
import shapely

import export_region_maps_20261130 as regions

ROOT = Path('/home/jubooz/landscape_signatures')
OUT = Path('/media/jubooz/Data_2/map_exports_20261130/stl_points')
EXPORTS = OUT.parent
SOURCE = EXPORTS/'stl/source/landschaftstypen_2056.gpkg'
STYLE = EXPORTS/'stl/source_audit/official_palette.json'
ATLAS = ROOT/'v2_data/cloudflare_main_v2_20261008/atlas'
REGION_SOURCE = ATLAS/'region_explorer'
FONT = regions.FONT
BOUNDARY = regions.BOUNDARY
FRAMES = [
    ('switzerland_regions', 'Switzerland', 'national/adaptive_00030', 8000,
     'switzerland_adaptive30_k200', 'regions'),
    ('switzerland_visual_character', 'Switzerland', None, 7020,
     'switzerland_visual_character', 'visual_character'),
    ('zurich', 'Zürich', 'city-zurich/adaptive_00030', 6000,
     'zurich_15km_k500', 'regions'),
    ('biel', 'Biel/Bienne', 'city-biel-bienne/adaptive_00030', 6000,
     'biel_bienne_15km_k500', 'regions'),
    ('zug', 'Zug', 'city-zug/adaptive_00030', 6000,
     'zug_15km_k500', 'regions'),
]


def sha(path):
    return regions.sha(path)


def save_json(path, data):
    regions.atomic_json(path, data)


def file_record(path):
    return dict(file=path.name, sha256=sha(path), bytes=path.stat().st_size)


def official_types():
    data = gpd.read_file(SOURCE, layer='LTS_20101025')
    assert data.crs.to_epsg() == 2056 and len(data) == 421
    invalid = ~data.geometry.is_valid
    repairs = []
    for i in np.flatnonzero(invalid):
        old = data.geometry.iloc[i]
        fixed = shapely.make_valid(old)
        repairs.append(dict(row=int(i), typ_nr=int(data.TYP_NR.iloc[i]),
                            reason=shapely.is_valid_reason(old),
                            area_difference_m2=float(fixed.area-old.area)))
        data.at[data.index[i], 'geometry'] = fixed
    assert data.geometry.is_valid.all()
    dissolved = data.dissolve(by='TYP_NR').sort_index()
    types = dissolved.index.to_numpy(dtype=np.int16)
    assert np.array_equal(types, np.arange(1, 40))
    geometries = dissolved.geometry.to_numpy()
    style = json.loads(STYLE.read_text())
    palette = np.zeros((40, 3), np.uint8)
    for item in style['palette']:
        code = item['typ_nr']
        palette[code] = [int(item['color_hex'][i:i+2], 16) for i in (1, 3, 5)]
        names = set(data.loc[data.TYP_NR == code, 'TYP_NAME'].str.strip()) if 'TYP_NAME' in data else None
        if names is not None:
            assert names == {item['name_de']}
    return types, geometries, palette, repairs


def assign_stl(xy, types, geometries, binding):
    """Zero means unmatched; -1 means multiple distinct covering STL types."""
    label_path = OUT/'capture_stl_types.npy'
    state_path = OUT/'CAPTURE_ASSIGNMENTS.json'
    step = 50_000
    if state_path.exists():
        state = json.loads(state_path.read_text())
        assert state['binding'] == binding, 'Refuse to overwrite an incompatible capture checkpoint'
        labels = np.lib.format.open_memmap(label_path, mode='r+')
        assert labels.shape == (len(xy),) and labels.dtype == np.int8
    else:
        labels = np.lib.format.open_memmap(label_path, mode='w+', dtype=np.int8, shape=(len(xy),))
        labels[:] = 0
        state = dict(binding=binding, processed=0, total_captures=len(xy), complete=False)
    # Prepare the polygons, not each query point. STRtree's covered_by predicate
    # otherwise repeatedly traverses the very detailed national type boundaries.
    # Bbox candidate filtering + prepared covers is the identical exact test.
    shapely.prepare(geometries)
    tree = shapely.STRtree(geometries)
    started = time.monotonic()
    for start in range(state['processed'], len(xy), step):
        stop = min(len(xy), start+step)
        coordinates = shapely.points(xy[start:stop].astype(np.float64))
        hits = tree.query(coordinates)
        covered = shapely.covers(geometries[hits[1]], coordinates[hits[0]])
        hits = hits[:, covered]
        block = np.zeros(stop-start, np.int8)
        block[hits[0]] = types[hits[1]]
        multiplicities = np.bincount(hits[0], minlength=len(block))
        # One dissolved geometry per type, so multiple hits are true ambiguity.
        block[multiplicities > 1] = -1
        labels[start:stop] = block
        labels.flush()
        state['processed'] = stop
        save_json(state_path, state)
        if start == 0 or stop == len(xy) or (stop//step) % 20 == 0:
            print(json.dumps(dict(stage='assign_stl', processed=stop, total=len(xy),
                                  seconds=round(time.monotonic()-started, 1))), flush=True)
    state.update(complete=True, matched_captures=int((labels > 0).sum()),
                 unmatched_captures=int((labels == 0).sum()),
                 ambiguous_captures=int((labels < 0).sum()),
                 counts_by_type={str(t): int((labels == t).sum()) for t in types},
                 assignments=file_record(label_path),
                 rule='Exact point covered_by official dissolved type polygons in EPSG:2056; no nearest polygon fallback. Ambiguous multiple-type boundaries and unmatched points are omitted from coloured maps.',
                 no_coordinate_approximation=True)
    # Known answer: independent direct predicate for a reproducible random panel.
    chosen = np.random.default_rng(20261130).choice(len(xy), min(10000, len(xy)), replace=False)
    sample = shapely.points(xy[chosen].astype(np.float64))
    direct = np.stack([shapely.covers(geometry, sample) for geometry in geometries])
    expected = np.zeros(len(chosen), np.int8)
    row, col = np.where(direct)
    expected[col] = types[row]
    expected[direct.sum(axis=0) > 1] = -1
    assert np.array_equal(expected, labels[chosen])
    state['direct_predicate_check'] = dict(captures=len(chosen), mismatches=0, seed=20261130)
    save_json(state_path, state)
    return labels, state


def region_selection(xy, meta):
    bbox = meta['bounds'] if meta['scope'] == 'national' else meta['core_bounds']
    west, south, east, north = bbox
    selected = np.flatnonzero((xy[:, 0] >= west)&(xy[:, 0] < east)&
                              (xy[:, 1] >= south)&(xy[:, 1] < north))
    lookup, _ = regions.cut_arrays(meta, regions.hierarchy(meta, REGION_SOURCE), meta['cuts'][1])
    points = xy[selected].astype(np.float64)
    mw, ms, _, _ = meta['bounds']
    spacing = meta['analysis_spacing_m']
    columns = np.floor((points[:, 0]-mw)/spacing).astype(np.int32)
    rows = np.floor((points[:, 1]-ms)/spacing).astype(np.int32)
    inside = (columns >= 0)&(columns < meta['width'])&(rows >= 0)&(rows < meta['height'])
    supported = np.zeros(len(selected), bool)
    supported[inside] = lookup[rows[inside]*meta['width']+columns[inside]] >= 0
    return selected[supported], bbox, dict(captures_in_extent=len(selected),
        base_map_supported_captures=int(supported.sum()), excluded_no_region_support=int((~supported).sum()))


def native_character_raster(xy, labels, palette):
    """Same native 50 m support, sigma and opacity as build_point_gradient.py."""
    west, south, east, north = 2480000, 1070000, 2840000, 1310000
    width, height = 7200, 4800
    eligible = labels > 0
    points = xy[eligible]
    codes = labels[eligible]
    col = np.floor((points[:, 0]-west)/50).astype(np.int32)
    row = np.floor((north-points[:, 1])/50).astype(np.int32)
    good = (col >= 0)&(col < width)&(row >= 0)&(row < height)
    flat = row[good].astype(np.int64)*width+col[good]
    codes = codes[good]
    shape = (height, width)
    mass = np.bincount(flat, minlength=width*height).astype(np.float32).reshape(shape)
    smooth_mass = gaussian_filter(mass, 1., output=np.float32)
    del mass
    supported = smooth_mass > .0008
    rgba = np.zeros((height, width, 4), np.uint8)
    for channel in range(3):
        sums = np.bincount(flat, weights=palette[codes, channel], minlength=width*height).astype(np.float32).reshape(shape)
        smoothed = gaussian_filter(sums, 1., output=np.float32)
        rgba[:, :, channel][supported] = np.rint(smoothed[supported]/smooth_mass[supported]).clip(0, 255).astype(np.uint8)
        del sums, smoothed
    rgba[:, :, 3][supported] = np.rint(255*(1-np.exp(-smooth_mass[supported]/.015))).astype(np.uint8)
    del smooth_mass, supported
    cropped = rgba[200:4760, 60:7080].copy()
    del rgba
    mask = regions.swiss_mask([2483000,1072000,2834000,1300000], 7020, 4560)
    cropped[mask == 0] = 0
    return Image.fromarray(cropped, 'RGBA'), dict(
        captures_rasterized=len(flat), visible_pixels=int(np.count_nonzero(cropped[:, :, 3])),
        native_pixel_m=50, gaussian_sigma_m=50, gaussian_truncate_sigma=4,
        support_threshold=.0008, alpha_rule='round(255*(1-exp(-smooth_capture_mass/.015)))',
        overlap='Official capture RGB is mass-weighted through the original display Gaussian; only rendered colours mix at overlapping point symbols, without changing the categorical capture assignment.',
        source_recipe=str(ROOT/'webapp_v2/build_point_gradient.py'),
        source_recipe_sha256=sha(ROOT/'webapp_v2/build_point_gradient.py'))


def annotate(black, title, bbox, native):
    width, height = black.size
    canvas = Image.new('RGB', (width, height+240), 'black')
    canvas.paste(black, (0, 144))
    draw = ImageDraw.Draw(canvas)
    title_font = ImageFont.truetype(str(FONT), 60)
    detail_font = ImageFont.truetype(str(FONT), 32)
    draw.text((72, 15), f'{title} · Swiss landscape types', font=title_font, fill='white')
    draw.text((72, 88), 'Observed capture positions · official STL colours', font=detail_font, fill='white')
    label = 'Swiss LV95 · ARE landscape typology · source scale 1:100,000'
    draw.text((72, height+168), label, font=detail_font, fill='white')
    distance = 20000 if title == 'Switzerland' else 2000
    length = round(distance/(bbox[2]-bbox[0])*width)
    x = width-72-length-160
    y = height+194
    draw.line([(x,y),(x+length,y)], fill='white', width=3)
    draw.line([(x,y-8),(x,y+8)], fill='white', width=3)
    draw.line([(x+length,y-8),(x+length,y+8)], fill='white', width=3)
    draw.text((x+length+24,height+168), f'{distance//1000} km', font=detail_font, fill='white')
    return canvas


def save_image(path, image, bbox, top=0):
    info = regions.save_png(image, path)
    width, height = image.size
    map_height = height-(240 if top else 0)
    west, south, east, north = bbox
    dx, dy = (east-west)/width, (north-south)/map_height
    world = path.with_suffix('.pgw')
    world.write_text('\n'.join(f'{v:.15g}' for v in (dx,0,0,-dy,west+dx/2,north+(top-.5)*dy))+'\n')
    projection = path.with_suffix('.prj')
    projection.write_text(CRS.from_epsg(2056).to_wkt()+'\n')
    return [dict(info, role='presentation' if top else ('transparent' if image.mode=='RGBA' else 'black')),
            dict(file_record(world), role='worldfile'), dict(file_record(projection), role='projection')]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    index_path = REGION_SOURCE/'index.json'
    index = json.loads(index_path.read_text())
    points_path = REGION_SOURCE/index['point_index']
    point_index = json.loads(points_path.read_text())
    point32_path = ATLAS/'point_field32/POINT_FIELD32.json'
    assert point_index['source_sha256'] == sha(point32_path)
    point32 = json.loads(point32_path.read_text())
    assert point_index['model'] == point32['model'] == regions.MODEL
    point_binding = dict(points_manifest_sha256=sha(points_path), stl_sha256=sha(SOURCE),
        assignment='covered_by_official_types_v1', coordinates='original float32 EPSG:2056, promoted exactly to float64 for geometric predicates')
    binding = dict(**point_binding, palette_sha256=sha(STYLE), boundary_sha256=sha(BOUNDARY),
        renderer_sha256=sha(__file__), reused_renderer_sha256=sha(regions.__file__),
        region_index_sha256=sha(index_path), model=regions.MODEL)
    types, geometries, palette, repairs = official_types()
    xy = regions.load_points(REGION_SOURCE, point_index)
    labels, assignments = assign_stl(xy, types, geometries, point_binding)
    maps = {item['id']: item for item in index['maps']}
    records = []
    for frame_id, title, map_id, width, base_slug, base_dir in FRAMES:
        path = OUT/f'{frame_id}_FRAME.json'
        if path.exists():
            old = json.loads(path.read_text())
            if old['binding'] == binding and all(sha(OUT/f['file']) == f['sha256'] for f in old['files']):
                records.append(old)
                print('Reused '+frame_id, flush=True)
                continue
        t0 = time.monotonic()
        native = map_id is None
        if native:
            bbox = [2483000,1072000,2834000,1300000]
            west, south, east, north = bbox
            indices = np.flatnonzero((xy[:,0] >= west)&(xy[:,0] < east)&
                                     (xy[:,1] >= south)&(xy[:,1] < north))
            counts = dict(captures_in_extent=len(indices), source_captures=len(xy),
                          source_captures_outside_crop=len(xy)-len(indices),
                          base_map_supported_captures=len(indices), excluded_no_region_support=0,
                          source_coloured_captures=int((labels > 0).sum()))
        else:
            indices, bbox, counts = region_selection(xy, maps[map_id])
        counts.update(stl_coloured_captures=int((labels[indices] > 0).sum()),
                      unmatched_stl_captures=int((labels[indices] == 0).sum()),
                      ambiguous_stl_captures=int((labels[indices] < 0).sum()),
                      captures_by_type={str(t):int((labels[indices] == t).sum()) for t in types})
        selected = indices[labels[indices] > 0]
        if native:
            image, drawing = native_character_raster(xy, labels, palette)
        else:
            image, drawing = regions.point_raster(xy[selected].astype(np.float64), labels[selected], palette,
                                                  bbox, width, 2., True)
        height = image.height
        files = save_image(OUT/f'{frame_id}_stl_points_transparent.png', image, bbox)
        black = Image.new('RGB', image.size, 'black')
        black.paste(image, mask=image.getchannel('A'))
        files += save_image(OUT/f'{frame_id}_stl_points_black.png', black, bbox)
        presentation = annotate(black, title, bbox, native)
        files += save_image(OUT/f'{frame_id}_stl_points_presentation.png', presentation, bbox, top=144)
        preview = presentation.copy()
        preview.thumbnail((1400,1400), Image.Resampling.LANCZOS)
        preview_path = OUT/f'{frame_id}_preview.jpg'
        preview.save(preview_path, quality=94)
        files.append(dict(file_record(preview_path), role='preview'))
        base_suffix = '_transparent.png' if native else '_points_transparent.png'
        base_path = EXPORTS/base_dir/(base_slug+base_suffix)
        with Image.open(base_path) as base:
            assert base.size == image.size
            base_alpha = np.asarray(base.getchannel('A'))
        new_alpha = np.asarray(image.getchannel('A'))
        support_check = dict(base_file=str(base_path), base_sha256=sha(base_path),
            same_dimensions=True, base_visible_pixels=int(np.count_nonzero(base_alpha)),
            stl_visible_pixels=int(np.count_nonzero(new_alpha)),
            alpha_identical_pixels=int(np.count_nonzero(base_alpha==new_alpha)),
            alpha_difference_pixels=int(np.count_nonzero(base_alpha!=new_alpha)),
            stl_visible_where_base_invisible=int(np.count_nonzero((new_alpha>0)&(base_alpha==0))),
            base_visible_where_stl_invisible=int(np.count_nonzero((base_alpha>0)&(new_alpha==0))))
        record = dict(id=frame_id, name=title, binding=binding, bounds=bbox, width=width,
            height=height, dpi=300, counts=counts, drawing=drawing, matching_base=support_check,
            presentation_padding_px=dict(top=144,bottom=96),
            source_region_id=map_id, files=files, seconds=time.monotonic()-t0)
        save_json(path, record)
        records.append(record)
        print(json.dumps(dict(stage='frame_complete', frame=frame_id, seconds=round(record['seconds'],1),
                              counts=counts, support_check=support_check)), flush=True)
        del image, black, presentation, base_alpha, new_alpha, indices, selected
    result = dict(schema='stl-observed-capture-print-exports-v1', complete=True,
        binding=binding, frames=records, crs='EPSG:2056', north_up=True,
        source=dict(file=str(SOURCE), sha256=sha(SOURCE), layer='LTS_20101025', features=421, types=39,
                    url='https://data.geo.admin.ch/ch.are.landschaftstypen/landschaftstypen/landschaftstypen_2056.gpkg',
                    attribution='Federal Office for Spatial Development ARE / geo.admin.ch',
                    nominal_scale='1:100,000', data_date='2010-08-31', geometries_repaired=repairs),
        palette=dict(file=str(STYLE), sha256=sha(STYLE), official_palette_unchanged=True),
        sample_source=dict(file=str(points_path), sha256=sha(points_path), captures=len(xy),
                           parent_point_field32_manifest_sha256=sha(point32_path)),
        assignments=dict(file=str(OUT/'CAPTURE_ASSIGNMENTS.json'), sha256=sha(OUT/'CAPTURE_ASSIGNMENTS.json'),
                         matched=assignments['matched_captures'], unmatched=assignments['unmatched_captures'], ambiguous=assignments['ambiguous_captures']),
        qualifications=[
            'Each coloured symbol originates at an actual published capture coordinate; its category is exact containment in the official STL polygons. No geographic gap is filled with polygons or inferred categories.',
            'Unmatched and multiple-type boundary captures are omitted rather than snapped to a nearby category. Their counts are recorded explicitly.',
            'National 8000 px and city 6000 px variants reproduce the region point support and two-pixel-radius coverage kernel. Native national 7020 px uses the existing character map 50 m Gaussian display recipe. These are different pre-existing display recipes, not different STL assignments.',
            'City frame extents and dimensions also align with the visual-character exports, but their coverage-kernel symbol styling matches the region maps; city visual-character maps use a different nearest-centre symbol overlap and opacity rule.',
            'Official STL RGB values are applied before symbol overlap and antialiasing; overlap mixes display RGB only. Polygon/type assignments are never averaged.',
            'The Swiss pixel-centre boundary mask is applied to every frame. The underlying STL data has nominal scale 1:100,000; print pixels and point symbols do not imply finer source accuracy.',
            'Clean images share the existing map dimensions/extents. Presentation map pixels start at y=144 with a further 96 px footer; worldfiles account for this padding.',
            'Existing region and visual-character maps, models, colour frames and analyses are unchanged.'
        ], seconds=time.monotonic()-started)
    save_json(OUT/'POINT_EXPORTS.json', result)
    print('COMPLETE '+str(OUT/'POINT_EXPORTS.json'), flush=True)


if __name__ == '__main__':
    main()
