#!/usr/bin/env python3
"""Canonical-photo sheet for selected Google tunnel residual atoms."""
import hashlib
import html
import io
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / 'graph_pipeline'
sys.path.insert(0, str(GP))
import corpus_tars
from s37c_region_crop_select import square518

BASE = GP / 'outputs_v2_vitl_tunnel_filtered_20260924/residual_tunnel_atom_audit'
EXT = GP / 'outputs_v2_vitl_iso/f3_landscape_anchor_20260924/semantic_counterexamples/external_motif_transfer'
CAP = GP / 'outputs_v2_vitl_iso/caption_payload_correction_20260924'
INDEX = GP / 'outputs_v2_7b/landscape_signal_index_20260923'
POOL = GP / 'outputs_v2_7b/landscape_content_separation_20260923/pooled_region_responses/parts'
SPEC = ROOT / 'v2/tunnel_residual_photo_review_20260924.md'
OUT = BASE / 'photographs'
ATOMS = [2086, 135, 3826]
PAT = re.compile(r'(?<![a-z])tunnels?(?![a-z])', re.I)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def choose(candidates, score, used, n=4):
    cell_seen = set()
    choice = []
    for row in candidates.sort_values(score, ascending=False).itertuples():
        cell = (int(row.lv95_easting // 1000), int(row.lv95_northing // 1000))
        if row.image_uid in used or cell in cell_seen:
            continue
        used.add(row.image_uid)
        cell_seen.add(cell)
        choice.append(row)
        if len(choice) == n:
            break
    assert len(choice) == n
    return choice


def main():
    rec = json.loads((BASE / 'complete.json').read_text())
    assert rec['complete'] and sha(BASE / 'top50.parquet') == rec['products']['top50.parquet']
    ext = json.loads((EXT / 'complete.json').read_text())
    panel = pd.read_parquet(EXT / 'panel_scores.parquet')
    assert ext['complete'] and sha(EXT / 'panel_scores.parquet') == ext['products']['panel_scores.parquet']
    cap = pd.read_parquet(CAP / 'caption_terms_cache.parquet')
    cap = cap[(cap.model == 'qwen35') & cap.image_uid.isin(panel.image_uid)].set_index('image_uid')
    panel = panel[panel.source == 'google'].copy()
    panel['terms'] = cap.loc[panel.image_uid, 'terms'].to_numpy()
    panel = panel[panel.terms.map(lambda t: len(t) > 0 and any(PAT.search(str(x)) for x in t))].copy()
    assert len(panel) >= 600 and panel.image_uid.is_unique
    g = panel.global_index.to_numpy(np.int64)
    shard = np.load(INDEX / 'native_shard.npy', mmap_mode='r')[g]
    local = np.load(INDEX / 'native_local.npy', mmap_mode='r')[g]
    inv = json.loads((INDEX / 'inventory.json').read_text())
    by_shard = {int(row['shard']): row['stem'] for row in inv}
    ext_parts = {int(row['shard']): row for row in ext['source_parts']}
    mass = np.zeros((len(panel), len(ATOMS)), np.float32)
    parts = []
    for sid in np.unique(shard):
        sel = np.flatnonzero(shard == sid)
        stem = by_shard[int(sid)]
        p = POOL / f'{stem}.means.npz'
        h = sha(p)
        assert h == ext_parts[int(sid)]['source_sha256']
        with np.load(p, allow_pickle=False) as z:
            assert np.array_equal(z['global_index'][local[sel]], g[sel])
            ip, ix, data = z['indptr'], z['indices'], z['data']
            for i, k in zip(sel, local[sel]):
                inds = ix[ip[k]:ip[k+1]]
                coef = data[ip[k]:ip[k+1]]
                total = float(coef.sum())
                assert total > 0 and np.isfinite(total)
                for j, a in enumerate(ATOMS):
                    mass[i, j] = float(coef[inds == a].sum()) / total
        parts.append(dict(shard=int(sid), stem=stem, source_sha256=h, rows=len(sel)))
    for j, a in enumerate(ATOMS):
        panel[f'atom_{a}_mass'] = mass[:, j]
    panel['combined_mass'] = mass.sum(1)
    panel['hash'] = panel.image_uid.map(lambda s: hashlib.sha256(str(s).encode()).hexdigest())
    panel['low_hash_rank'] = panel.hash.rank(method='first', ascending=False)
    used = set()
    selected = []
    for a in ATOMS:
        for row in choose(panel, f'atom_{a}_mass', used):
            selected.append(dict(bucket=f'atom_{a}_top', image_uid=row.image_uid,
                                 global_index=int(row.global_index), source=row.source,
                                 lv95_easting=float(row.lv95_easting), lv95_northing=float(row.lv95_northing),
                                 qwen_terms=' | '.join(map(str, row.terms)),
                                 **{f'atom_{b}_mass':float(getattr(row,f'atom_{b}_mass')) for b in ATOMS}))
    floor = panel.combined_mass.quantile(.25)
    low = panel[panel.combined_mass <= floor].sort_values('low_hash_rank', ascending=False)
    for row in choose(low, 'low_hash_rank', used):
        selected.append(dict(bucket='low_combined_mass', image_uid=row.image_uid,
                             global_index=int(row.global_index), source=row.source,
                             lv95_easting=float(row.lv95_easting), lv95_northing=float(row.lv95_northing),
                             qwen_terms=' | '.join(map(str, row.terms)),
                             **{f'atom_{b}_mass':float(getattr(row,f'atom_{b}_mass')) for b in ATOMS}))
    frame = pd.DataFrame(selected)
    assert len(frame) == frame.image_uid.nunique() == 16
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'images').mkdir(exist_ok=True)
    frame.to_parquet(OUT / 'selection.parquet', index=False)
    meta = pd.read_parquet(ROOT / 'v2_data/caption_campaign/images_manifest.parquet',
                           filters=[('image_uid', 'in', frame.image_uid.tolist())])
    assert meta.image_uid.is_unique and set(meta.image_uid) == set(frame.image_uid)
    groups = defaultdict(list)
    for r in meta.itertuples():
        groups[r.embedding_file].append(r)
    archive_records = []
    for file, rows in sorted(groups.items()):
        wanted = {corpus_tars.member_name(r): r for r in rows}
        assert len(wanted) == len(rows)
        tar, path, status = corpus_tars.open_tar(embedding_file=file)
        with tar:
            for member in tar:
                if member.name not in wanted:
                    continue
                r = wanted.pop(member.name)
                raw = tar.extractfile(member).read()
                target = OUT / 'images' / f'{r.image_uid}.jpg'
                with Image.open(io.BytesIO(raw)) as im:
                    crop = square518(im.convert('RGB'))
                    crop.thumbnail((320, 320))
                    crop.save(target, quality=90)
                archive_records.append(dict(image_uid=r.image_uid, embedding_file=file,
                                            row=int(r.row), member=member.name,
                                            archive=str(path), resolver_status=status,
                                            raw_sha256=hashlib.sha256(raw).hexdigest(),
                                            rendered_sha256=sha(target)))
                if not wanted:
                    break
        assert not wanted
    assert len(archive_records) == 16
    (OUT / 'image_provenance.json').write_text(json.dumps(archive_records, indent=2) + '\n')
    sheet = Image.new('RGB', (1280, 4 * 380), 'white')
    draw = ImageDraw.Draw(sheet)
    cards = []
    for i, row in frame.iterrows():
        x, y = (i % 4) * 320, (i // 4) * 380
        with Image.open(OUT / 'images' / f'{row.image_uid}.jpg') as im:
            sheet.paste(im, (x, y))
        label = f"{row.bucket} | {row.image_uid[:24]}"
        draw.text((x + 4, y + 322), label, fill='black')
        draw.text((x + 4, y + 342), ' / '.join(f'{a}:{row[f"atom_{a}_mass"]:.3f}' for a in ATOMS), fill='black')
        cards.append(f'<figure><img src="images/{html.escape(str(row.image_uid))}.jpg"><figcaption>'
                     f'{html.escape(row.bucket)} · {html.escape(str(row.image_uid))}<br>'
                     + ' / '.join(f'{a}: {row[f"atom_{a}_mass"]:.4f}' for a in ATOMS)
                     + '<br>' + html.escape(row.qwen_terms) + '</figcaption></figure>')
    sheet.save(OUT / 'contact_sheet.jpg', quality=91)
    (OUT / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Residual tunnel candidate photographs</title>'
        '<style>body{font:16px system-ui;background:#f6f4ef;margin:30px}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}figure{margin:0;background:white;padding:8px}img{width:100%}figcaption{font-size:12px;overflow-wrap:anywhere}</style>'
        '<h1>Outcome-selected Google tunnel-caption photographs</h1><p>Four high-mass examples each for atoms 2086, 135 and 3826; four low-combined-mass tunnel-caption examples. Canonical crops. Captions are evidence, not ground truth; this is not a prevalence sample.</p><div class="grid">'
        + ''.join(cards) + '</div>')
    products = {n:sha(OUT / n) for n in ['selection.parquet','image_provenance.json','contact_sheet.jpg','index.html']}
    receipt = dict(complete=True, selected=len(frame), unique_images=frame.image_uid.nunique(),
                   panel_tunnel_captions=len(panel), scanned_parts=len(parts), low_quartile_max=float(floor),
                   products=products, source_parts=parts,
                   inputs={str(p):sha(p) for p in [BASE / 'complete.json', EXT / 'complete.json',
                           EXT / 'panel_scores.parquet', CAP / 'caption_terms_cache.parquet',
                           INDEX / 'inventory.json', SPEC, Path(__file__)]},
                   scope='Outcome-selected visual examples, not a representative sample or atom role change.')
    (OUT / 'complete.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print('Rendered',len(frame),'canonical photographs from',len(parts),'parts')


if __name__ == '__main__':
    main()
