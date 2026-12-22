#!/usr/bin/env python3
"""Photographic review of frozen primary/control axes; no new fit or semantic admission.

Uses the first two already-selected held-out exemplars at each pole, reads canonical
archive members, and reports cached-byte agreement. Axis matching is descriptive.
"""
import argparse
from collections import defaultdict
import hashlib
import html
import io
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'graph_pipeline'))
import corpus_tars
from explanatory_axes import cli as A
from s37c_region_crop_select import square518


def sha(b):
    return hashlib.sha256(b).hexdigest()


def match_axes(a, b):
    dot = a.T @ b
    ii, jj = linear_sum_assignment(-abs(dot))
    return {int(i): (int(j), 1 if dot[i, j] >= 0 else -1, float(abs(dot[i, j]))) for i, j in zip(ii, jj)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rank', type=int, default=16)
    args = ap.parse_args()
    k = args.rank
    src = {arm: ROOT / f'graph_pipeline/outputs_v2_vitl_{arm}/explanatory_axes_20260924' for arm in ('iso', 'rec')}
    dest = src['iso'] / f'photographic_control_review_k{k}'
    dest.mkdir(exist_ok=True); (dest / 'images').mkdir(exist_ok=True)
    reports = {}; bases = {}; identities = {}
    A.certificate()
    for arm, p in src.items():
        A.require_stage(p, f'semantic_k{k}')
        reports[arm] = json.loads((p / f'axes_k{k}.json').read_text())
        with np.load(p / f'axes_k{k}.npz') as z:
            bases[arm] = z['basis']
        for f in (p / f'axes_k{k}.json', p / f'axes_k{k}.npz'):
            identities[str(f)] = A.identity(f)
    # Known-answer signed permutation for this display-only matching operation.
    q = np.eye(3); m = match_axes(q, q[:, [2, 0, 1]] * [-1, 1, -1])
    assert m == {0: (1, 1, 1.0), 1: (2, -1, 1.0), 2: (0, -1, 1.0)}
    matches = match_axes(bases['iso'], bases['rec'])
    panels = []; uids = set()
    for i in range(k):
        j, sign, cosine = matches[i]
        row = {'primary_axis_index': i, 'control_axis_index': j, 'control_sign': sign,
               'absolute_direction_cosine': cosine, 'poles': {}}
        for side in ('positive', 'negative'):
            sides = {}
            for arm, index in (('iso', i), ('rec', j)):
                mapped_side = side if arm == 'iso' or sign == 1 else ('negative' if side == 'positive' else 'positive')
                pole = reports[arm]['frames']['semantic']['poles']['test'][index]['poles'].get(mapped_side, {})
                sides[arm] = {'terms': pole.get('terms', []), 'uids': pole.get('exemplar_uids', [])[:2]}
                uids.update(sides[arm]['uids'])
            row['poles'][side] = sides
        panels.append(row)
    meta = pd.read_parquet(ROOT / 'v2_data/caption_campaign/images_manifest.parquet', filters=[('image_uid', 'in', sorted(uids))])
    assert not meta.image_uid.duplicated().any()
    assert set(meta.image_uid) == uids, 'Selected photograph missing from image manifest'
    groups = defaultdict(list)
    for row in meta.itertuples():
        groups[row.embedding_file].append(row)
    photo_records = {}
    for n, (embedding_file, rows) in enumerate(sorted(groups.items()), 1):
        wanted = {corpus_tars.member_name(r): r for r in rows}
        tar, path, status = corpus_tars.open_tar(embedding_file=embedding_file)
        with tar:
            for member in tar:
                if member.name not in wanted:
                    continue
                row = wanted.pop(member.name)
                raw = tar.extractfile(member).read()
                with Image.open(io.BytesIO(raw)) as im:
                    crop = square518(im.convert('RGB'))
                    crop.thumbnail((300, 300)); crop.save(dest / 'images' / f'{row.image_uid}.jpg', quality=88)
                cache = Path(row.image_path)
                photo_records[row.image_uid] = {'image_uid': row.image_uid, 'source': row.source,
                    'embedding_file': embedding_file, 'row': int(row.row), 'member': member.name,
                    'tar': str(path), 'resolver_status': status, 'canonical_member_sha256': sha(raw),
                    'cache_bytes_equal': raw == cache.read_bytes() if cache.exists() else None}
                if not wanted:
                    break
        assert not wanted, f'Missing canonical members: {wanted.keys()}'
        print(f'archives {n}/{len(groups)}; photographs {len(photo_records)}/{len(uids)}', flush=True)
    esc = lambda x: html.escape(str(x))
    cards = []
    for row in panels:
        i = row['primary_axis_index']; sections = []
        for side, arms in row['poles'].items():
            for arm, p in arms.items():
                words = ' · '.join(t['term'] for t in p['terms'])
                photos = ''.join(f'<figure><img src="images/{u}.jpg" loading="lazy"><figcaption>{esc(photo_records[u]["source"])} · {u[:12]}</figcaption></figure>' for u in p['uids'])
                sections.append(f'<section><h3>{esc(side)} · {"capture-removed" if arm == "iso" else "full reconstruction"}</h3><p>{esc(words)}</p><div class="photos">{photos}</div></section>')
        cards.append(f'<article id="axis-{i}"><h2>ViT-L K{k} axis {i+1:02d} (array {i})</h2><p>Control array {row["control_axis_index"]}; sign {row["control_sign"]:+}; matched direction cosine {row["absolute_direction_cosine"]:.3f}. This is correspondence, not semantic validation.</p><div class="grid">{"".join(sections)}</div></article>')
    page = '<!doctype html><meta charset="utf-8"><title>ViT-L primary/control photographic review</title><style>body{font:16px system-ui;background:#f6f4ef;color:#252b29;max-width:1350px;margin:32px auto;padding:20px}article{background:white;padding:24px;margin:24px 0}h2{margin-top:0}.grid{display:grid;grid-template-columns:1fr 1fr;gap:20px}.photos{display:flex;gap:8px}figure{margin:0;flex:1;min-width:0}img{width:100%}figcaption{font-size:12px}section{border-top:1px solid #ccc}@media(max-width:750px){.grid{grid-template-columns:1fr}}</style>'
    page += f'<h1>ViT-L K{k}: capture-removed versus full reconstruction</h1><p>Frozen held-out extreme photographs, two per pole and view. These are illustrative, not representative prevalence estimates. Terms are copied verbatim and remain unvalidated. Matching uses a one-to-one maximum absolute basis-dot assignment, with control signs aligned to the primary.</p><p>Images are newly read from the canonical archive and rendered with the producer-compatible square518 crop. Equivalent-not-identical archive status is retained in the JSON audit; historical token reproduction is not established by this display.</p>'
    page += ''.join(cards)
    (dest / 'index.html').write_text(page)
    manifest = {'rank': k, 'inputs': identities, 'selection': 'First two existing held-out extreme exemplars per pole; no outcome-dependent photo substitution.', 'axes': panels, 'photographs': photo_records}
    (dest / 'review.json').write_text(json.dumps(manifest, indent=2)+'\n')
    # Four axes per contact sheet for inspectable visual review.
    for start in range(0, k, 4):
        sheet = Image.new('RGB', (1200, 4*650), '#f6f4ef'); draw = ImageDraw.Draw(sheet)
        for r, row in enumerate(panels[start:start+4]):
            draw.text((8, r*650+5), f'Axis {row["primary_axis_index"]+1}: + primary | + control | - primary | - control', fill='black')
            for col, (side, arm) in enumerate([(s,a) for s in ('positive','negative') for a in ('iso','rec')]):
                for n,u in enumerate(row['poles'][side][arm]['uids']):
                    with Image.open(dest/'images'/f'{u}.jpg') as im: sheet.paste(im,(col*300,r*650+30+n*300))
        sheet.save(dest/f'contact_{start+1:02d}_{min(start+4,k):02d}.jpg',quality=88)
    (dest / 'complete.json').write_text(json.dumps({'complete':True,'axes':k,'photographs':len(photo_records), 'cache_mismatches':sum(v['cache_bytes_equal'] is False for v in photo_records.values()), 'script_sha256':sha(Path(__file__).read_bytes()),'review_sha256':sha((dest/'review.json').read_bytes())},indent=2)+'\n')
    print(dest, flush=True)


if __name__ == '__main__':
    main()
