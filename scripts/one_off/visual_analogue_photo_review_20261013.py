#!/usr/bin/env python3
"""Exact-photograph review selected numerically from the fixed analogue panel.

No images influence query or counterpart selection. Every selected identity is
retained, including unavailable photos and sparse retained support. The existing
identity-checked renderer supplies all supported views and separate model-crop
mask diagrams; these masks are not falsely overlaid on full context photographs.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd
import pyarrow as pa
from PIL import Image, ImageDraw, ImageFont, ImageOps
from threadpoolctl import threadpool_limits

from direct_recurrence_review_20261013 import build, sha, normalise
from visual_analogue_prepare_20261013 import hashed_ids

OUT = Path('/media/jubooz/DISK_4/visual_analogue_dispersion_20261013')
OLD = Path('/media/jubooz/DISK_4/direct_recurrence_20261013/photo_review')


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def write(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def select(out, seed):
    prep = json.loads((out / 'prepared/PREPARED.json').read_text())
    if not prep.get('complete') or not (out / 'PANEL.json').exists():
        raise ValueError('Completed preparation and panel required')
    panel = pd.read_parquet(out / 'PANEL.parquet')
    reference = pd.read_parquet(out / 'prepared/reference.parquet')
    with np.load(out / 'PANEL_MATCHES.npz') as z:
        qids = z['query_id'].copy()
        rows = z['reference_row'].copy()
        d2 = z['distance_squared'].copy()
    if len(panel) != 279 or not np.array_equal(qids, panel.capture_id.to_numpy()):
        raise ValueError('Expected fixed279-query panel with exact NPZ row identities')
    if rows.shape != d2.shape or rows.shape[0] != len(panel) or rows.shape[1] < 32:
        raise ValueError('At least32 ranked matches per query required')
    finite = panel.loc[np.isfinite(panel.dispersion_gt_20_km)]
    low = finite.sort_values(['dispersion_gt_20_km', 'capture_id']).head(3)
    high = finite.loc[~finite.capture_id.isin(low.capture_id)].sort_values(
        ['dispersion_gt_20_km', 'capture_id'], ascending=[False, True]).head(3)
    rest = panel.loc[~panel.capture_id.isin(set(low.capture_id) | set(high.capture_id))].copy()
    rest['query_selection_hash'] = hashed_ids(rest.capture_id.to_numpy(), seed)
    random = rest.sort_values(['query_selection_hash', 'capture_id']).head(6)
    chosen = [(i, 'Three lowest20km dispersion values') for i in low.index]
    chosen += [(i, 'Three highest20km dispersion values') for i in high.index]
    chosen += [(i, 'Six lowest seeded hashes among the remaining panel queries') for i in random.index]
    if len(chosen) != 12:
        raise ValueError('Insufficient distinct panel queries')
    queries = []
    roles = ['Nearest counterpart, rank1', 'Middle displayed rank, rank16',
             'Last counterpart in the adopted32, rank32',
             'First top32 counterpart at least20km from the query']
    for i, rule in chosen:
        query = clean(panel.loc[i].to_dict())
        query['selection_role'] = rule
        query['selection_hash'] = int(hashed_ids([query['capture_id']], seed)[0])
        candidates = []
        valid = (rows[i, :32] >= 0) & np.isfinite(d2[i, :32])
        geo = np.full(32, np.nan)
        if valid.any():
            mm = reference.iloc[rows[i, :32][valid]]
            geo[valid] = np.hypot(mm.capture_e.to_numpy() - query['capture_e'],
                                  mm.capture_n.to_numpy() - query['capture_n']) / 1000
        distant = np.flatnonzero(valid & (geo >= 20.))
        ranks = [0, 15, 31, int(distant[0]) if len(distant) else None]
        for rank, role in zip(ranks, roles):
            if rank is None or not valid[rank]:
                candidates.append(dict(capture_id=None, label=role,
                    status='No counterpart at least20km away among the top32' if rank is None else 'No eligible counterpart at this rank'))
                continue
            rr = int(rows[i, rank])
            candidate = clean(reference.iloc[rr].to_dict())
            candidate.update(label=role, reference_row=rr, rank=rank + 1,
                             profile_distance=float(np.sqrt(d2[i, rank])),
                             profile_distance_squared=float(d2[i, rank]),
                             geographic_distance_km=float(geo[rank]))
            if candidate['capture_id'] == query['capture_id']:
                raise ValueError('A selected counterpart is the query itself')
            if candidate['group_id'] >= 0 and candidate['group_id'] == query['group_id']:
                raise ValueError('A selected counterpart shares the known query group')
            if candidate['n_supported_views'] != query['n_supported_views']:
                raise ValueError('Counterpart has a different supported-view count')
            candidates.append(candidate)
        query['comparisons'] = [dict(label='Four predetermined counterpart roles; the same capture may fill more than one role', candidates=candidates)]
        queries.append(query)
    inputs = ['PANEL.json', 'PANEL.parquet', 'PANEL_MATCHES.npz', 'prepared/PREPARED.json', 'prepared/reference.parquet']
    return dict(schema='direct-recurrence-review-input-v1', model=prep['model'],
        metric='Geographic dispersion of the32 nearest observed full2112 profiles, with equal total weight per known reference group; supported-view counts matched. H20 is the probability that two weighted counterparts are more than20km apart, not their distance from the query.',
        selection='Before viewing photographs: three lowest and three highest finite H20 values among all279 panel queries, ties by capture ID; then six lowest splitmix64(capture ID XOR20261013) hashes among remaining queries. Retained support does not filter selection. Four counterpart roles: ranks1,16,32 and first top32 match at least20km from the query. Unavailable images and absent matches remain explicit.',
        seed=seed, queries=queries,
        provenance={name: dict(path=str(out / name), sha256=sha(out / name)) for name in inputs},
        support_note='Support is shown as a fraction and the original8×8 model-crop mask. The renderer shows full context photographs separately; it has no pixel-verified crop-overlay transformation.',
        producer=dict(path=str(Path(__file__).resolve()), sha256=sha(__file__)))


def reuse_exact_images(ids, dest):
    """Reuse previous identity-checked images; the generic reader rechecks them."""
    if not (OLD / 'REVIEW.json').exists():
        return 0
    old = json.loads((OLD / 'REVIEW.json').read_text())
    copied = 0
    directory = dest / 'images'
    directory.mkdir(exist_ok=True)
    for capture in old['photos']:
        if capture['capture_id'] not in ids:
            continue
        for view in capture['views']:
            source = OLD / view['file']
            receipt = source.with_suffix('.json')
            target = directory / source.name
            if source.exists() and receipt.exists() and not target.exists():
                if sha(source) != view['image_sha256']:
                    raise ValueError('Existing photographic review image changed')
                shutil.copyfile(source, target)
                shutil.copyfile(receipt, target.with_suffix('.json'))
                copied += 1
    return copied


def contact_sheets(report, out):
    font_path = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    font = ImageFont.truetype(font_path, 15)
    small = ImageFont.truetype(font_path, 12)
    photos = {p['capture_id']: p for p in report['photos']}
    contacts = out / 'contacts'
    contacts.mkdir(exist_ok=True)
    overview_rows = []
    files = []
    for qi, query in enumerate(report['queries']):
        items = [query] + query['comparisons'][0]['candidates']
        width, col, height = 2100, 420, 710
        sheet = Image.new('RGB', (width, height), '#090909')
        d = ImageDraw.Draw(sheet)
        h20 = query.get('dispersion_gt_20_km')
        h20text = 'unavailable' if h20 is None else f'{h20:.4f}'
        d.text((12, 8), f"Query{qi+1}: capture{query['capture_id']}  H20={h20text}  {query['selection_role']}", font=font, fill='white')
        d.text((12, 31), 'Full context views; small grids show retained model-crop cells separately. Selection used numerical scores only.', font=small, fill='#bbbbbb')
        for j, item in enumerate(items):
            x = j * col
            cid = item.get('capture_id')
            label = 'Query' if j == 0 else ['Rank1', 'Rank16', 'Rank32', 'First≥20km'][j - 1]
            d.text((x + 10, 57), f'{label} · capture{cid}' if cid is not None else label, font=font, fill='#bde4d7')
            if cid is None:
                d.text((x + 10, 85), 'No match in this condition.', font=small, fill='#ffccaa')
                continue
            p = photos[cid]
            fraction = item.get('support_fraction')
            d.text((x + 10, 82), f"{p.get('source', '?')} · {item.get('n_supported_views', '?')} views · support{fraction:.3f}", font=small, fill='#dddddd')
            if j:
                d.text((x + 10, 103), f"Profile distance{item['profile_distance']:.4f} · {item['geographic_distance_km']:.2f}km", font=small, fill='#dddddd')
            for vi, view in enumerate(p['views']):
                row, subcol = divmod(vi, 2)
                left, top = x + 8 + subcol * 204, 140 + row * 264
                with Image.open(out / view['file']) as im:
                    thumb = ImageOps.contain(im.convert('RGB'), (198, 176))
                sheet.paste(thumb, (left + (198-thumb.width)//2, top + (176-thumb.height)//2))
                d.text((left, top + 180), f"Frame{view['global_index']} · {view['retained_patches']}/64", font=small, fill='#dddddd')
                bits = int(view.get('usable_bits_hex', '0'), 16)
                for cell in range(64):
                    bx, by = left + cell % 8 * 6, top + 199 + cell // 8 * 6
                    d.rectangle((bx, by, bx + 4, by + 4), fill='#b9dec6' if (bits >> cell) & 1 else '#3c3c3c')
                d.text((left + 55, top + 203), 'Retained cells', font=small, fill='#bbbbbb')
                d.text((left + 55, top + 220), '(crop grid)', font=small, fill='#bbbbbb')
            if not p['views'] or p.get('missing_views'):
                d.text((x + 10, 673), f"{len(p.get('missing_views', []))} exact views unavailable; no substitute", font=small, fill='#ffccaa')
        path = contacts / f'{qi+1:02d}_{query["capture_id"]}.jpg'
        sheet.save(path, quality=90)
        files.append(str(path.relative_to(out)))
        overview_rows.append(ImageOps.contain(sheet, (1050, 355)))
    overview = Image.new('RGB', (2100, 355 * math.ceil(len(overview_rows) / 2)), '#090909')
    for i, row in enumerate(overview_rows):
        overview.paste(row, ((i % 2) * 1050, (i // 2) * 355))
    overview.save(out / 'contact_overview.jpg', quality=90)
    links = ''.join(f'<li><a href="{f}">Query{i+1}: {report["queries"][i]["capture_id"]}</a></li>' for i, f in enumerate(files))
    p = out / 'index.html'
    html = p.read_text().replace('<nav>', '<details open><summary>Contact sheets with all supported views and retained-cell grids</summary><p><a href="contact_overview.jpg">Overview of all12 selected queries</a></p><ol>'+links+'</ol></details><nav>', 1)
    p.write_text(html)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=20261013)
    args = parser.parse_args()
    if not 1 <= args.workers <= 4:
        parser.error('Use1–4 CPU workers')
    pa.set_cpu_count(args.workers)
    pa.set_io_thread_count(2)
    start = time.monotonic()
    with threadpool_limits(args.workers):
        data = select(args.output, args.seed)
        dest = args.output / 'photo_review'
        dest.mkdir(exist_ok=True)
        inp = dest / 'REVIEW_INPUT.json'
        if inp.exists() and json.loads(inp.read_text()) != clean(data):
            raise ValueError('Preserve the existing review: source or selection changed')
        write(inp, data)
        write(dest / 'INPUT.json', data)
        ids = normalise(data)
        copied = reuse_exact_images(set(ids), dest)
        print(json.dumps(dict(event='selected_before_photograph_recovery', queries=[q['capture_id'] for q in data['queries']], unique_captures=len(ids), reused_views=copied)), flush=True)
        report = build(inp, dest, workers=args.workers)
        contacts = contact_sheets(report, dest)
    result = dict(complete=True, local_only=True, queries=12, unique_captures=len(ids),
                  captures_with_photos=report['captures_with_photos'], resolved_views=report['resolved_views'],
                  unavailable_views=report['unavailable_views'], contacts=contacts,
                  gallery=str(dest / 'index.html'), overview=str(dest / 'contact_overview.jpg'),
                  input_sha256=sha(inp), producer_sha256=sha(__file__), seconds=time.monotonic()-start)
    write(dest / 'PHOTO_REVIEW.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
