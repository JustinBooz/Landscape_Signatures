#!/usr/bin/env python3
"""Exploratory classical geometry audit of a frozen creator-disjoint metadata panel.

No semantic labels, training, GPU or corpus filter. Images use corpus_tars and square518.
Extraction must run under scripts/one_off/_gated_run.sh; at most two tar readers.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import html
import io
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

REPO = Path('/home/jubooz/landscape_signatures')
BASE = REPO / 'graph_pipeline/outputs_v2_7b'
AUDIT = BASE / 'global_atom_landscape_20260923/anchors/design_audit'
INPUT = BASE / 'landscape_content_separation_20260923/full_capture_crossings_20260924'
OUT = INPUT / 'photographic_overlap'
sys.path.insert(0, str(REPO / 'graph_pipeline'))
import corpus_tars
from s37c_region_crop_select import square518

CONFIG = dict(selection='SHA256 of pc:pd:qc:qd, greedy creator-disjoint, maximum 64 rectangles',
              maximum_images=256, crop='existing square518; RGB, BICUBIC short-side then exact center',
              orb_features=3000, orb_scale=1.2, orb_levels=8, ratio=.75,
              homography_ransac_px=3., fundamental_ransac_px=2., confidence=.999,
              ransac_iterations=10000, opencv_threads=1, random_seed=20260923,
              role='Exploratory geometry evidence; no verified-view or semantic admission rule.')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def identity(path, content=False):
    path = Path(path)
    st = path.stat()
    row = dict(path=str(path.resolve()), bytes=st.st_size, mtime_ns=st.st_mtime_ns)
    if content: row['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    return row


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + '\n')
    os.replace(temp, path)


def code_key():
    return digest([CONFIG, identity(__file__, True), identity(corpus_tars.__file__, True),
                   identity(REPO / 'graph_pipeline/s37c_region_crop_select.py', True), cv2.__version__])


def features(rgb):
    detector = cv2.ORB_create(nfeatures=CONFIG['orb_features'], scaleFactor=CONFIG['orb_scale'],
                              nlevels=CONFIG['orb_levels'])
    keypoints, descriptors = detector.detectAndCompute(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), None)
    points = np.asarray([kp.pt for kp in keypoints], np.float32).reshape(-1, 2)
    return points, descriptors


def reciprocal(a, b):
    if a is None or b is None or min(len(a), len(b)) < 2: return []
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    left = {m.queryIdx: m for pair in matcher.knnMatch(a, b, k=2) if len(pair) == 2
            for m, n in [pair] if m.distance < CONFIG['ratio'] * n.distance}
    right = {m.queryIdx: m for pair in matcher.knnMatch(b, a, k=2) if len(pair) == 2
             for m, n in [pair] if m.distance < CONFIG['ratio'] * n.distance}
    return [(i, m.trainIdx, float(m.distance)) for i, m in sorted(left.items())
            if m.trainIdx in right and right[m.trainIdx].trainIdx == i]


def support(points):
    if not len(points): return dict(occupied_grid8=0, hull_area_fraction=0., quadrants=0,
                                     horizontal_span_fraction=0., vertical_span_fraction=0.)
    cells = np.clip(np.floor(points / (518 / 8)), 0, 7).astype(int)
    quadrant = (points[:, 0] >= 259).astype(int) + 2 * (points[:, 1] >= 259).astype(int)
    hull = cv2.contourArea(cv2.convexHull(points.astype(np.float32))) if len(points) >= 3 else 0.
    return dict(occupied_grid8=int(len(np.unique(cells[:, 1] * 8 + cells[:, 0]))),
                hull_area_fraction=float(hull / (518 * 518)), quadrants=int(len(np.unique(quadrant))),
                horizontal_span_fraction=float(np.ptp(points[:, 0]) / 518),
                vertical_span_fraction=float(np.ptp(points[:, 1]) / 518))


def geometry(fa, fb, seed):
    pa, da = fa; pb, db = fb
    matches = reciprocal(da, db)
    x = np.asarray([pa[i] for i, j, d in matches], np.float32).reshape(-1, 2)
    y = np.asarray([pb[j] for i, j, d in matches], np.float32).reshape(-1, 2)
    result = dict(keypoints_a=len(pa), keypoints_b=len(pb), reciprocal_ratio_matches=len(matches),
                  median_descriptor_distance=float(np.median([d for i, j, d in matches])) if matches else None,
                  raw_support_a=support(x), raw_support_b=support(y))
    masks = {}
    for name in ['homography', 'fundamental']:
        matrix = mask = None
        cv2.setRNGSeed(int(seed % (2**31 - 1)))
        try:
            if name == 'homography' and len(x) >= 4:
                matrix, mask = cv2.findHomography(x, y, cv2.RANSAC, CONFIG['homography_ransac_px'],
                    maxIters=CONFIG['ransac_iterations'], confidence=CONFIG['confidence'])
            if name == 'fundamental' and len(x) >= 8:
                matrix, mask = cv2.findFundamentalMat(x, y, cv2.FM_RANSAC,
                    CONFIG['fundamental_ransac_px'], CONFIG['confidence'], CONFIG['ransac_iterations'])
        except cv2.error as error:
            result[name + '_error'] = str(error)
        good = np.zeros(len(x), bool) if mask is None else mask.ravel().astype(bool)
        if matrix is None or not np.isfinite(matrix).all() or len(good) != len(x):
            matrix = None; good = np.zeros(len(x), bool)
        masks[name] = good
        delta = y[good] - x[good]
        result[name] = dict(fit_available=matrix is not None, inliers=int(good.sum()),
            inlier_fraction=float(good.mean()) if len(good) else None,
            support_a=support(x[good]), support_b=support(y[good]),
            median_displacement_px=float(np.median(np.linalg.norm(delta, axis=1))) if len(delta) else None,
            matrix=matrix.tolist() if matrix is not None else None)
    result['correspondences'] = [dict(a=x[i].tolist(), b=y[i].tolist(), descriptor_distance=matches[i][2],
        homography_inlier=bool(masks['homography'][i]), fundamental_inlier=bool(masks['fundamental'][i]))
        for i in range(len(x))]
    return result


def battery():
    cv2.setNumThreads(1)
    rng = np.random.default_rng(43)
    base = rng.integers(0, 256, (518, 518, 3), dtype=np.uint8)
    f = features(base)
    self_g = geometry(f, f, CONFIG['random_seed'])
    assert self_g['reciprocal_ratio_matches'] > 100
    assert self_g['homography']['inlier_fraction'] == 1.
    assert self_g['homography']['median_displacement_px'] == 0.
    shifted = cv2.warpAffine(base, np.float32([[1, 0, 11], [0, 1, 7]]), (518, 518))
    shifted_g = geometry(f, features(shifted), CONFIG['random_seed'])
    assert shifted_g['homography']['inliers'] > 100
    h = np.asarray(shifted_g['homography']['matrix'])
    assert abs(h[0, 2] - 11) < 1 and abs(h[1, 2] - 7) < 1
    blank = features(np.zeros_like(base))
    assert geometry(blank, blank, CONFIG['random_seed'])['reciprocal_ratio_matches'] == 0
    assert support(np.array([[0, 0], [517, 0], [0, 517], [517, 517]], np.float32))['quadrants'] == 4
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / 'certificate.json', dict(code_key=code_key(), checks=5, status='PASS',
        purpose='Implementation checks only; not certification of any scientific threshold.'))


def prepare():
    source = INPUT / 'sequence_overlap/candidate_rectangles.parquet'
    receipts = json.loads((INPUT / 'sequence_overlap/complete.json').read_text())
    assert receipts['complete'] and identity(source,True)['sha256'] == receipts['products']['candidate_rectangles.parquet']
    rectangles = pd.read_parquet(source)
    observations = pd.read_parquet(INPUT / 'observations.parquet')
    assert observations.global_index.is_unique
    ref = observations.set_index('global_index')
    rectangles['selection_hash'] = [hashlib.sha256(':'.join(map(str, row)).encode()).hexdigest() for row in rectangles[['pc','pd','qc','qd']].to_numpy()]
    used = set(); chosen = []
    for r in rectangles.sort_values('selection_hash').itertuples():
        creators = {int(ref.loc[g].creator_id) for g in [r.pc,r.pd,r.qc,r.qd]}
        if len(creators) != 2 or creators & used: continue
        chosen.append(r.Index); used.update(creators)
        if len(chosen) == 64: break
    rectangles = rectangles.loc[chosen].reset_index(drop=True)
    rectangles = rectangles.rename(columns={'pc':'global_index_c_p','pd':'global_index_d_p','qc':'global_index_c_q','qd':'global_index_d_q'})
    rectangles['rectangle_id'] = np.arange(len(rectangles))
    cornercols = ['global_index_c_p','global_index_d_p','global_index_c_q','global_index_d_q']
    wanted = sorted(set(rectangles[cornercols].to_numpy().ravel().tolist()))
    assert len(wanted) == 4*len(rectangles) <= CONFIG['maximum_images']
    selected = observations[observations.global_index.isin(wanted)].copy()
    assert len(selected) == len(wanted) and len(used) == 2*len(rectangles)
    selected['physical_image_id'] = selected.physical_id_u64.astype(str)
    selected['captured_at'] = selected.captured_at_ms
    selected['capture_date'] = pd.to_datetime(selected.captured_at_ms,unit='ms',utc=True).astype(str)
    selected['compass_angle'] = selected.heading_normalized_deg
    metadata = []
    root = BASE / 'landscape_signal_index_20260923/metadata'
    for batch in sorted({g // 131072 for g in wanted}):
        frame = pd.read_parquet(root / f'{batch:04d}.parquet', columns=['global_index','image_uid','embedding_file','row_index_in_file','sample_key','image_type'])
        metadata.append(frame[frame.global_index.isin(wanted)])
    route = pd.concat(metadata,ignore_index=True)
    selected = selected.merge(route,on=['global_index','image_uid'],validate='one_to_one')
    assert len(selected) == len(wanted)
    selected = selected.sort_values('global_index').reset_index(drop=True)
    key = digest([code_key(), identity(source,True), identity(INPUT/'observations.parquet',True), identity(corpus_tars.INDEX,True), identity(REPO/'v2/full_capture_photographic_overlap_20260924.md',True)])
    prior = OUT/'selection.done.json'
    if prior.exists(): assert json.loads(prior.read_text())['key'] == key, 'Generation drift'
    rectangles.to_parquet(OUT/'rectangles.parquet',index=False)
    selected.to_parquet(OUT/'selected.parquet',index=False)
    write_json(prior,dict(key=key,code_key=code_key(),config=CONFIG,rectangles=len(rectangles),unique_images=len(selected),unique_creators=len(used),creator_disjoint=True,standing='metadata-selected; physical independence and scene overlap not verified'))
    return key,rectangles,selected


def extract(task):
    stem, records, key = task
    done = OUT / 'extract' / (stem + '.json')
    if done.exists():
        receipt = json.loads(done.read_text())
        assert receipt['key'] == key
        for r in receipt['images']:
            if r['status'] == 'decoded': assert identity(r['png'], True)['sha256'] == r['png_sha256']
        return receipt['images']
    wants = {corpus_tars.member_name(SimpleNamespace(**r)):r for r in records}
    images = []
    tar, path, status = corpus_tars.open_tar(embedding_file=stem + '.pt')
    tarid = identity(path)
    with tar:
        for member in tar:
            if member.name not in wants: continue
            row = wants.pop(member.name)
            output = dict(global_index=int(row['global_index']), image_uid=row['image_uid'],
                          tar=tarid, member=member.name, canonical_status=status)
            try:
                raw = tar.extractfile(member).read()
                with Image.open(io.BytesIO(raw)) as im:
                    output['source_image_size'] = list(im.size)
                    crop = square518(im.convert('RGB'))
                array = np.asarray(crop)
                target = OUT / 'images' / f"{row['global_index']}.png"
                crop.save(target)
                output.update(status='decoded', png=str(target), png_sha256=identity(target, True)['sha256'],
                    source_jpeg_sha256=hashlib.sha256(raw).hexdigest(),
                    crop_rgb_sha256=hashlib.sha256(array.tobytes()).hexdigest(), crop_shape=list(array.shape))
            except (OSError, ValueError) as error:
                output.update(status='decode_failed', error=str(error))
            images.append(output)
            if not wants: break
    for member, row in wants.items():
        images.append(dict(global_index=int(row['global_index']), image_uid=row['image_uid'],
            status='canonical_member_missing', tar=tarid, member=member, canonical_status=status))
    write_json(done, dict(key=key, images=images))
    return images


def draw_matches(a, b, result, path):
    canvas = Image.new('RGB', (1036, 552), 'white')
    canvas.paste(Image.fromarray(a), (0, 34)); canvas.paste(Image.fromarray(b), (518, 34))
    draw = ImageDraw.Draw(canvas)
    draw.text((7, 8), f"reciprocal matches {result['reciprocal_ratio_matches']}; H {result['homography']['inliers']}; F {result['fundamental']['inliers']} (evidence, not verified view)", fill='black')
    for row in result['correspondences']:
        if not (row['homography_inlier'] or row['fundamental_inlier']): continue
        color = '#00e7ff' if row['homography_inlier'] else '#ff9e00'
        x, y = row['a']; u, v = row['b']
        draw.line((x, y + 34, u + 518, v + 34), fill=color, width=1)
        draw.ellipse((x-2, y+32, x+2, y+36), fill=color)
    canvas.save(path, quality=90)


def analyse(rectangles, selected, image_records, key):
    cv2.setNumThreads(1)
    images = {r['global_index']:np.asarray(Image.open(r['png']).convert('RGB'))
              for r in image_records if r['status'] == 'decoded'}
    feats = {g:features(rgb) for g,rgb in images.items()}
    records = {r['global_index']:r for r in image_records}
    meta = selected.set_index('global_index')
    pairs = {}
    for r in rectangles.itertuples():
        cp, dp, cq, dq = r.global_index_c_p, r.global_index_d_p, r.global_index_c_q, r.global_index_d_q
        for a,b,role in [(cp,dp,'same_place_cross_capture'),(cq,dq,'same_place_cross_capture'),
                         (cp,cq,'same_capture_different_place'),(dp,dq,'same_capture_different_place'),
                         (cp,dq,'cross_capture_different_place'),(dp,cq,'cross_capture_different_place')]:
            a,b = sorted([int(a),int(b)])
            pairs.setdefault((a,b),[]).append(dict(rectangle_id=int(r.rectangle_id), role=role))
    results = []
    for (a,b), roles in sorted(pairs.items()):
        if a not in images or b not in images:
            results.append(dict(a=a,b=b,roles=roles,status='image_missing')); continue
        result = geometry(feats[a], feats[b], CONFIG['random_seed'] + a + b)
        ta=pd.to_datetime(meta.loc[a].captured_at,unit='ms',utc=True,errors='coerce')
        tb=pd.to_datetime(meta.loc[b].captured_at,unit='ms',utc=True,errors='coerce')
        result.update(a=a,b=b,roles=roles,status='analysed',
            creator_id_a=str(meta.loc[a].creator_id),creator_id_b=str(meta.loc[b].creator_id),
            physical_image_id_a=str(meta.loc[a].physical_image_id),physical_image_id_b=str(meta.loc[b].physical_image_id),
            canonical_status_a=records[a]['canonical_status'],canonical_status_b=records[b]['canonical_status'],
            captured_at_utc_a=None if pd.isna(ta) else ta.isoformat(),
            captured_at_utc_b=None if pd.isna(tb) else tb.isoformat(),
            capture_month_a=None if pd.isna(ta) else int(ta.month),
            capture_month_b=None if pd.isna(tb) else int(tb.month),
            elapsed_days=None if pd.isna(ta) or pd.isna(tb) else float(abs((tb-ta).total_seconds())/86400),
            heading_a=float(meta.loc[a].compass_angle),heading_b=float(meta.loc[b].compass_angle),
            same_source_bytes=records[a]['source_jpeg_sha256']==records[b]['source_jpeg_sha256'],
            same_crop_pixels=records[a]['crop_rgb_sha256']==records[b]['crop_rgb_sha256'],
            raw_mean_absolute_rgb_difference=float(np.abs(images[a].astype(np.float32)-images[b]).mean()),
            pair_plot=f'pairs/{a}_{b}.jpg')
        draw_matches(images[a],images[b],result,OUT/result['pair_plot'])
        write_json(OUT/'pairs'/f'{a}_{b}.json',result)
        results.append(result)
    duplicate_groups = {}
    for r in image_records:
        if r['status']=='decoded': duplicate_groups.setdefault(r['crop_rgb_sha256'],[]).append(r['global_index'])
    self_tests = {str(g):{k:v for k,v in geometry(feats[g],feats[g],CONFIG['random_seed']).items() if k!='correspondences'}
                  for g in sorted(feats)}
    summary = dict(key=key,config=CONFIG,images_selected=len(selected),images_decoded=len(images),rectangles=len(rectangles),
        unique_pairs=len(results),exact_crop_duplicate_groups=[v for v in duplicate_groups.values() if len(v)>1],
        same_physical_image_id_groups=selected.groupby('physical_image_id').global_index.agg(list).loc[lambda x:x.map(len)>1].tolist(),
        standing='Exploratory geometry; matches are evidence, no match is inconclusive. Neither RANSAC model verifies landscape meaning.',
        caveats=['Scene planar/repeated textures or foreground equipment can produce matches. Inspect distribution and same-capture/different-place controls.',
                 'Different image IDs, creator IDs and byte hashes do not prove independence or exclude near-duplicate photos.',
                 'Equivalent-not-identical canonical expansion images remain explicitly marked.',
                 'Creator IDs are disjoint across rectangles; this does not verify independence of equipment or original imagery.',
                 'Capture dates, seasons, scene changes and viewpoint differences can explain failed matching; a failure is never a negative landscape label.',
                 'Geographic metadata describes surrounding context, not what the photograph depicts. View matching is competing-explanation evidence, not a mandatory landscape eligibility gate.',
                 'No post-hoc acceptance threshold is applied.'])
    write_json(OUT/'pairs.json',results);write_json(OUT/'self_match_controls.json',self_tests)
    write_json(OUT/'summary.json',summary)
    rows=[]
    for row in results:
        if row['status']!='analysed': continue
        rows.append(dict(a=row['a'],b=row['b'],roles=';'.join(sorted(set(r['role'] for r in row['roles']))),
            rectangle_ids=','.join(str(x) for x in sorted(set(r['rectangle_id'] for r in row['roles']))),
            matches=row['reciprocal_ratio_matches'],homography_inliers=row['homography']['inliers'],
            fundamental_inliers=row['fundamental']['inliers'],
            homography_hull_a=row['homography']['support_a']['hull_area_fraction'],
            homography_hull_b=row['homography']['support_b']['hull_area_fraction'],
            fundamental_grid_a=row['fundamental']['support_a']['occupied_grid8'],
            fundamental_grid_b=row['fundamental']['support_b']['occupied_grid8'],
            captured_at_utc_a=row['captured_at_utc_a'],captured_at_utc_b=row['captured_at_utc_b'],
            capture_month_a=row['capture_month_a'],capture_month_b=row['capture_month_b'],elapsed_days=row['elapsed_days'],
            same_crop_pixels=row['same_crop_pixels']))
    pd.DataFrame(rows).to_parquet(OUT/'pair_metrics.parquet',index=False)
    lookup={(r['a'],r['b']):r for r in results}
    cards=[]
    for r in rectangles.itertuples():
        gs=[r.global_index_c_p,r.global_index_d_p,r.global_index_c_q,r.global_index_d_q]
        figs=[]
        for label,g in zip(['Place P, capture C','Place P, capture D','Place Q, capture C','Place Q, capture D'],gs):
            m=meta.loc[g]
            figs.append(f'<figure><img src="images/{g}.png"><figcaption>{label}; row {g}; creator {html.escape(str(m.creator_id))}; capture {html.escape(str(m.capture_date))}</figcaption></figure>')
        links=[]
        for a,b in [(gs[0],gs[1]),(gs[2],gs[3]),(gs[0],gs[2]),(gs[1],gs[3]),(gs[0],gs[3]),(gs[1],gs[2])]:
            row=lookup[tuple(sorted([int(a),int(b)]))]
            if row['status']=='analysed':links.append(f'<li><a href="{row["pair_plot"]}">{a} vs {b}</a>: reciprocal {row["reciprocal_ratio_matches"]}; H {row["homography"]["inliers"]}; F {row["fundamental"]["inliers"]}; H hull fractions {row["homography"]["support_a"]["hull_area_fraction"]:.3f}/{row["homography"]["support_b"]["hull_area_fraction"]:.3f}</li>')
        cards.append(f'<article><h2>Metadata rectangle {r.rectangle_id}</h2><p>Minimum between-place separation {r.minimum_separation_m:.1f} m. Accounts differ; this does not prove independent equipment.</p><div class="grid">{"".join(figs)}</div><ul>{"".join(links)}</ul></article>')
    (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Candidate repeat-view geometry</title><style>body{font:16px/1.4 system-ui;max-width:1100px;margin:30px auto;background:#f5f3ee;color:#20332b}article{background:white;padding:18px;margin:25px 0}.grid{display:grid;grid-template-columns:1fr 1fr}figure{margin:5px}img{width:100%}figcaption{font-size:12px;overflow-wrap:anywhere}</style><h1>Candidate repeat-view geometry</h1><p>Frozen metadata selection: creator-disjoint rectangles at 25 m / 20 degrees. Canonical 518 crops; exploratory ORB reciprocal ratio + RANSAC evidence, without semantic labels or view-admission thresholds. Cyan: homography inliers; orange: fundamental-only inliers. Failed matching is inconclusive. Inspect same-capture/different-place controls for fixed foreground matches.</p><p><a href="summary.json">Summary and caveats</a> · <a href="pairs.json">All numerical evidence</a></p>'+''.join(cards))
    write_json(OUT/'complete.json',dict(key=key,products=[identity(OUT/name,True) for name in ['summary.json','pairs.json','pair_metrics.parquet','index.html']],**{k:summary[k] for k in ['images_selected','images_decoded','rectangles','unique_pairs']}))
    print(json.dumps(summary),flush=True)


def run(workers):
    assert 1<=workers<=2
    cert=json.loads((OUT/'certificate.json').read_text());assert cert['code_key']==code_key() and cert['status']=='PASS'
    key,rectangles,selected=prepare()
    for name in ['images','extract','pairs']:(OUT/name).mkdir(exist_ok=True)
    tasks=[(str(stem).removesuffix('.pt'),d.to_dict('records'),key) for stem,d in selected.groupby('embedding_file',sort=True)]
    records=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(extract,task) for task in tasks]):
            records+=future.result()
            write_json(OUT/'progress.json',dict(images=len(records),total=len(selected),phase='canonical extraction'))
            print(f'Canonical image records {len(records)}/{len(selected)}',flush=True)
    write_json(OUT/'images.json',records)
    analyse(rectangles,selected,records,key)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['battery','prepare','run']);parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if args.stage=='battery':battery()
    elif args.stage=='prepare':prepare()
    else:run(args.workers)
