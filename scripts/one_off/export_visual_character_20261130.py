#!/usr/bin/env python3
"""Print exports from the current national image and actual city point records.

No screenshots, raster enlargement, model fitting or geographic interpolation.
City colour coordinates reproduce the existing browser display's balanced PCA.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path('/home/jubooz/landscape_signatures')
ATLAS = ROOT / 'v2_data/cloudflare_main_v2_20261008/atlas'
WORKER = ROOT / 'webapp_v2/point-field32-worker.js'
OUT = Path('/media/jubooz/Data_2/map_exports_20261130/visual_character')
FONT = Path('/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf')
BOUNDARY = ROOT / 'webapp_v2/swiss_boundary_2056.json'
NATIONAL_BOUNDS = [2483000, 1072000, 2834000, 1300000]
CITIES = {
    'zurich': ('Zürich', [2674920.5, 1241197.125, 2689920.5, 1256197.125]),
    'biel': ('Biel/Bienne', [2579152.75, 1213866.125, 2594152.75, 1228866.125]),
    'zug': ('Zug', [2673952.5, 1217706.5, 2688952.5, 1232706.5]),
}
DTYPE = np.dtype([('e', '<f4'), ('n', '<f4'), ('scores', '<f2', (32,))])


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save_json(path, data):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)


def swiss_clip(image, bbox):
    """Apply the same Swiss outline and pixel-centre rule as the region exports."""
    from rasterio.features import rasterize
    from rasterio.transform import from_bounds
    boundary = json.loads(BOUNDARY.read_text())
    mask = rasterize([(boundary['geometry'], 1)], out_shape=(image.height, image.width),
                     transform=from_bounds(*bbox, image.width, image.height),
                     fill=0, dtype='uint8', all_touched=False)
    rgba = np.array(image)
    removed = int(np.count_nonzero((mask == 0) & (rgba[:, :, 3] > 0)))
    rgba[mask == 0] = 0
    return Image.fromarray(rgba, 'RGBA'), dict(
        boundary=dict(file=str(BOUNDARY), sha256=sha(BOUNDARY), properties=boundary['properties']),
        rule='Pixel-centre Swiss polygon mask, including holes, identical to the region-export outline. Exterior RGBA is zero; interior colour and alpha bytes are unchanged.',
        removed_visible_pixels=removed,
        retained_visible_pixels=int(np.count_nonzero(rgba[:, :, 3])))


def eigenvectors(cov):
    matrix = np.asarray(cov, np.float64).copy()
    result = []
    for k in range(3):
        v = np.zeros(32, np.float64)
        v[k] = 1
        for _ in range(60):
            following = matrix @ v
            length = np.linalg.norm(following)
            if length < 1e-12:
                break
            v = following / length
        value = float(v @ matrix @ v)
        if v[np.argmax(np.abs(v))] < 0:
            v *= -1
        result.append(v)
        matrix -= value * np.outer(v, v)
    return np.stack(result)


def colours(projected, scale):
    projected = np.asarray(projected, np.float64)
    light = .68 + projected[:, 2] * scale
    a, b = projected[:, 0] * scale, projected[:, 1] * scale
    l = (light + .3963377774 * a + .2158037573 * b) ** 3
    m = (light - .1055613458 * a - .0638541728 * b) ** 3
    s = (light - .0894841775 * a - 1.2914855480 * b) ** 3
    linear = np.column_stack((4.0767416621*l-3.3077115913*m+.2309699292*s,
                              -1.2684380046*l+2.6097574011*m-.3413193965*s,
                              -.0041960863*l-.7034186147*m+1.7076147010*s))
    srgb = np.where(linear <= .0031308, 12.92*linear,
                    1.055*np.maximum(linear, 0)**(1/2.4)-.055)
    # Math.round for the positive sRGB interval; clipping also matches JS.
    return np.clip(np.floor(255*srgb+.5), 0, 255).astype(np.uint8)


def local_fit(points):
    keys = np.floor(points['e'].astype(np.float64)/100).astype(np.int64)*100000 + np.floor(points['n'].astype(np.float64)/100).astype(np.int64)
    _, first, inverse, count = np.unique(keys, return_index=True, return_inverse=True, return_counts=True)
    means = np.column_stack([np.bincount(inverse, weights=points['scores'][:, a].astype(np.float64), minlength=len(count))/count for a in range(32)])
    # The browser Map traverses neighbourhoods in first-appearance order.
    means = means[np.argsort(first)]
    mean = (means/len(means)).sum(axis=0)
    centered = means-mean
    cov = centered.T @ centered/len(centered)
    basis = eigenvectors(cov)
    magnitude = np.sort(np.abs(centered @ basis.T).max(axis=1))
    q = float(magnitude[int(np.floor(.98*(len(magnitude)-1)))]) or 1.
    return mean, cov, basis, min(2., .16/q), q, len(means)


def js_parity(cov, basis, projected, scale, fixture=None):
    """Execute the actual unmodified worker functions in Node, no browser/network."""
    driver = r"""
const fs=require('fs'),vm=require('vm'),input=JSON.parse(fs.readFileSync(0,'utf8'));
const context={};vm.createContext(context);
vm.runInContext(fs.readFileSync(input.worker,'utf8')+'\nglobalThis.api={eigenvectors,color,render};',context);
const vectors=context.api.eigenvectors(input.cov.flat());
const result={basis:vectors.map(v=>Array.from(v)),colours:input.projected.map(p=>context.api.color(p,input.scale))};
if(input.fixture){
  context.input=input.fixture;
  vm.runInContext(`receipt={strip_west:0,strip_width_m:2500,record_bytes:72,strips:[{parts:[]}]};
    cache.set(0,[new DataView(Uint8Array.from(input.bytes).buffer)]);
    const original=eigenvectors; eigenvectors=c=>{globalThis.fitCov=Array.from(c);const b=original(c);globalThis.fitBasis=b.map(v=>Array.from(v));return b;};
    globalThis.postMessage=m=>{globalThis.rendered=m;};
    globalThis.promise=api.render({id:1,bbox:[0,0,400,400],width:40,height:40});`,context);
  context.promise.then(()=>{result.fixture={cov:context.fitCov,basis:context.fitBasis,points:context.rendered.points,support:context.rendered.support};process.stdout.write(JSON.stringify(result));});
}else{process.stdout.write(JSON.stringify(result));}
"""
    payload = dict(worker=str(WORKER), cov=cov.tolist(), projected=np.asarray(projected).tolist(), scale=scale)
    if fixture is not None:
        payload['fixture'] = {'bytes': list(fixture.tobytes())}
    answer = json.loads(subprocess.run(['node', '-e', driver], input=json.dumps(payload), text=True,
                                      check=True, capture_output=True).stdout)
    difference = float(np.max(np.abs(np.asarray(answer['basis'])-basis)))
    assert difference < 1e-8, difference
    rgb = colours(projected, scale)
    assert np.array_equal(rgb, np.asarray(answer['colours'], np.uint8))
    record = dict(actual_worker_sha256=sha(WORKER), basis_max_absolute_difference=difference,
                  compared_colours=len(rgb), rgb_identical=True)
    if fixture is not None:
        mean2, cov2, basis2, _, _, support = local_fit(fixture)
        dc = float(np.max(np.abs(cov2.ravel()-np.asarray(answer['fixture']['cov']))))
        db = float(np.max(np.abs(basis2-np.asarray(answer['fixture']['basis']))))
        assert dc < 1e-10 and db < 1e-8 and support == answer['fixture']['support']
        record['whole_worker_fitting_fixture'] = dict(points=len(fixture), support=support,
            covariance_max_absolute_difference=dc, basis_max_absolute_difference=db)
    return record


def self_test():
    rng = np.random.default_rng(20261130)
    points = np.zeros(64, DTYPE)
    points['e'] = np.tile([25, 125, 225, 325], 16)
    points['n'] = np.repeat([25, 125, 225, 325], 16)
    points['scores'] = (rng.normal(size=(64, 32))*np.linspace(4, .1, 32)).astype(np.float16)
    mean, cov, basis, scale, _, _ = local_fit(points)
    projected = (points['scores'].astype(np.float64)-mean) @ basis.T
    return js_parity(cov, basis, projected, scale, fixture=points)


def city_points(receipt, bbox):
    west, south, east, north = bbox
    chunks, sources = [], []
    for strip in receipt['strips']:
        if strip['west']+receipt['strip_width_m'] < west or strip['west'] > east:
            continue
        for part in strip['parts']:
            if part['north'] < south or part['south'] >= north:
                continue
            path = ATLAS/'point_field32'/part['file']
            digest = sha(path)
            assert digest == part['sha256'] and path.stat().st_size == part['bytes']
            raw = gzip.decompress(path.read_bytes())
            points = np.frombuffer(raw, DTYPE)
            assert len(points) == part['points']
            keep = (points['e'] >= west)&(points['e'] < east)&(points['n'] >= south)&(points['n'] < north)
            chunks.append(points[keep].copy())
            sources.append(dict(file=str(path), sha256=digest, selected_captures=int(keep.sum())))
    points = np.concatenate(chunks)
    assert len(points) >= 12 and np.isfinite(points['scores']).all()
    return points, sources


def raster_points(points, mean, basis, scale, bbox, pixels, radius=2):
    west, south, east, north = bbox
    col = np.floor((points['e'].astype(np.float64)-west)/(east-west)*pixels).astype(np.int32)
    row = np.floor((north-points['n'].astype(np.float64))/(north-south)*pixels).astype(np.int32)
    ok = (col >= 0)&(col < pixels)&(row >= 0)&(row < pixels)
    ids = row[ok].astype(np.int64)*pixels+col[ok]
    occupied, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
    projected = (points['scores'][ok].astype(np.float64)-mean) @ basis.T
    sums = np.column_stack([np.bincount(inverse, weights=projected[:, k], minlength=len(occupied)) for k in range(3)])
    rgb = colours(sums/counts[:, None], scale)
    alpha = np.floor(255*(1-np.exp(-1.4*counts))+.5).astype(np.uint8)
    rgba = np.zeros((pixels*pixels, 4), np.uint8)
    x, y = occupied % pixels, occupied // pixels
    # Stamp constant-size point symbols. Nearest centre wins overlap; exact
    # centre always wins. Colours are never interpolated between point centres.
    offsets = [(dy, dx) for dy in range(-radius, radius+1) for dx in range(-radius, radius+1) if dx*dx+dy*dy <= radius*radius]
    offsets.sort(key=lambda p: (-(p[0]**2+p[1]**2), p[0], p[1]))
    for dy, dx in offsets:
        visible = (x+dx >= 0)&(x+dx < pixels)&(y+dy >= 0)&(y+dy < pixels)
        target = (y[visible]+dy)*pixels+x[visible]+dx
        rgba[target, :3] = rgb[visible]
        rgba[target, 3] = alpha[visible]
    return Image.fromarray(rgba.reshape(pixels, pixels, 4), 'RGBA'), dict(
        rendered_captures=int(ok.sum()), excluded_exact_south_edge_captures=int((~ok).sum()),
        occupied_screen_pixels=len(occupied), point_radius_px=radius, point_diameter_px=2*radius,
        collision_rule='Same-screen-pixel measured projections averaged before colour; overlapping circular symbols use nearest centre, deterministic offset tie order.',
        alpha_rule='round(255*(1-exp(-1.4*captures_in_screen_pixel)))',
        accumulation='float64 screen-pixel projection sums; browser uses float32 incremental sums; palette and fitting rules unchanged')


def save_png(path, image):
    temp = path.with_suffix('.tmp.png')
    image.save(temp, format='PNG', dpi=(300, 300), compress_level=6)
    temp.replace(path)
    with Image.open(path) as check:
        assert check.size == image.size and check.mode == image.mode
        assert check.tobytes() == image.tobytes()
        assert abs(check.info['dpi'][0]-300) < .02
    return dict(file=str(path), bytes=path.stat().st_size, sha256=sha(path),
                dimensions=list(image.size), mode=image.mode, dpi=300)


def deliver(slug, title, image, bbox, local):
    width, height = image.size
    black = Image.new('RGB', image.size, (0, 0, 0))
    black.paste(image, (0, 0), image.getchannel('A'))
    outputs = [save_png(OUT/f'{slug}_visual_character_transparent.png', image),
               save_png(OUT/f'{slug}_visual_character_black.png', black)]
    presentation = Image.new('RGB', (width, height+240), (0, 0, 0))
    presentation.paste(black, (0, 144))
    draw = ImageDraw.Draw(presentation)
    title_font, detail_font = ImageFont.truetype(str(FONT), 60), ImageFont.truetype(str(FONT), 32)
    draw.text((72, 15), f'{title} · Visual character', font=title_font, fill='white')
    draw.text((72, 88), 'Observed photograph profiles · local colour frame' if local else 'Observed photograph profiles · national colour frame', font=detail_font, fill='white')
    footer = height+144
    label = 'Swiss LV95 · 15 km × 15 km · local colours depend on the displayed extent' if local else 'Swiss LV95 · native 50 m display pixels · national colour frame'
    draw.text((72, footer+24), label, font=detail_font, fill='white')
    distance = 2000 if local else 20000
    length = int(round(distance/(bbox[2]-bbox[0])*width))
    start = width-72-length-160
    y = footer+50
    draw.line([(start, y), (start+length, y)], fill='white', width=3)
    draw.line([(start, y-8), (start, y+8)], fill='white', width=3)
    draw.line([(start+length, y-8), (start+length, y+8)], fill='white', width=3)
    draw.text((start+length+24, footer+24), f'{distance//1000} km', font=detail_font, fill='white')
    outputs.append(save_png(OUT/f'{slug}_visual_character_presentation.png', presentation))
    preview = presentation.copy()
    preview.thumbnail((1400, 1400), Image.Resampling.LANCZOS)
    preview.save(OUT/f'{slug}_visual_character_preview.jpg', quality=94)
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test-only', action='store_true')
    parser.add_argument('--city-pixels', type=int, default=6000)
    parser.add_argument('--national-only', action='store_true', help='Refresh national exports and their receipt; preserve city exports.')
    args = parser.parse_args()
    previous = json.loads((OUT/'VISUAL_CHARACTER_EXPORTS.json').read_text()) if args.national_only else None
    parity = previous['known_answer_parity'] if previous else self_test()
    if not args.national_only:
        print(json.dumps(dict(stage='known_answer_parity', **parity)), flush=True)
    if args.test_only:
        return
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    receipt_path = ATLAS/'point_field32/POINT_FIELD32.json'
    point_receipt = json.loads(receipt_path.read_text())
    assert point_receipt['record_bytes'] == DTYPE.itemsize == 72
    source = ATLAS/'point_field/point_gradient_national.webp'
    with Image.open(source) as original:
        assert original.size == (7200, 4800) and original.mode == 'RGBA'
        box = (60, 200, 7080, 4760)
        national = original.crop(box)
        assert national.size == (7020, 4560)
        assert np.array_equal(np.asarray(national), np.asarray(original)[200:4760, 60:7080])
    national, clipping = swiss_clip(national, NATIONAL_BOUNDS)
    national_record = dict(bounds=NATIONAL_BOUNDS, pixel_m=50, source_bounds=[2480000,1070000,2840000,1310000],
        source_dimensions=[7200,4800], native_crop_box=list(box), no_resampling=True,
        source=dict(file=str(source), sha256=sha(source)),
        qualification='Native crop of the existing national observed-point gradient, masked to Switzerland. Interior colour and opacity pixels are unchanged; inherited raster display has 50 m antialiasing. No new geographic interpolation.',
        swiss_clipping=clipping,
        outputs=deliver('switzerland', 'Switzerland', national, NATIONAL_BOUNDS, False))
    del national
    if args.national_only:
        previous['national'] = national_record
        previous['exporter'] = dict(file=str(Path(__file__)), sha256=sha(__file__))
        previous['national_refresh_seconds'] = time.time()-started
        save_json(OUT/'VISUAL_CHARACTER_EXPORTS.json', previous)
        print(json.dumps(dict(complete=True, national_only=True, **clipping)), flush=True)
        return
    cities = {}
    for slug, (title, bbox) in CITIES.items():
        points, sources = city_points(point_receipt, bbox)
        mean, cov, basis, scale, q, support = local_fit(points)
        choose = np.linspace(0, len(points)-1, min(256, len(points)), dtype=int)
        projected = (points['scores'][choose].astype(np.float64)-mean) @ basis.T
        checked = js_parity(cov, basis, projected, scale)
        image, drawing = raster_points(points, mean, basis, scale, bbox, args.city_pixels)
        image, clipping = swiss_clip(image, bbox)
        outputs = deliver(slug, title, image, bbox, True)
        basis_path = OUT/f'{slug}_local_colour_frame.npz'
        np.savez(basis_path, mean=mean, covariance=cov, basis=basis, scale=scale, q98=q)
        cities[slug] = dict(name=title, bounds=bbox, captures=len(points), occupied_100m_fit_neighbourhoods=support,
            fit='Equal weight per occupied globally anchored 100 m neighbourhood; means of all 32 stored display coordinates; population covariance; three 60-iteration deflation components; largest-loading sign positive.',
            scale_rule='min(2,0.16/q), q=sorted(max(abs(projected_neighbourhood_mean)))[floor(.98*(N-1))]',
            scale=scale, q98=q, source_parts=sources, numeric_parity=checked, drawing=drawing,
            colour_frame=dict(file=str(basis_path), sha256=sha(basis_path)), swiss_clipping=clipping, outputs=outputs)
        print(json.dumps(dict(stage='city_complete', city=slug, captures=len(points), support=support, seconds=time.time()-started)), flush=True)
        del points, image
    result = dict(complete=True, model=point_receipt['model'], source_point_receipt=dict(file=str(receipt_path), sha256=sha(receipt_path)),
        source_worker=dict(file=str(WORKER), sha256=sha(WORKER)), exporter=dict(file=str(Path(__file__)), sha256=sha(__file__)),
        font=dict(file=str(FONT), sha256=sha(FONT)), known_answer_parity=parity, national=national_record, cities=cities,
        display_dimensions=32, display_basis_variance_fraction_500m_cells=point_receipt['basis_variance_fraction_500m_cells'],
        qualifications=['Three-channel colour is a display summary, not the full 2,112-coordinate geometry.',
            'City colour bases and contrast are fitted separately to their stated extents; colours are not directly comparable between extents or with the national frame.',
            'Point symbols enlarge the visibility of actual capture positions without filling geographic gaps or estimating unobserved values.',
            '50 m national pixels and 2.5 m city drawing pixels do not establish corresponding analytical resolution or model accuracy.'],
        seconds=time.time()-started)
    save_json(OUT/'VISUAL_CHARACTER_EXPORTS.json', result)
    print(json.dumps(dict(complete=True, receipt=str(OUT/'VISUAL_CHARACTER_EXPORTS.json'), seconds=result['seconds'])), flush=True)


if __name__ == '__main__':
    main()
