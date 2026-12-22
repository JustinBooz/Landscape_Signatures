#!/usr/bin/env python3
"""In-sample photo diagnosis of the intact-region F3 axes."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / 'graph_pipeline'
sys.path.insert(0, str(ROOT / 'scripts/one_off'))
import audit_full_corpus_tunnel_candidates as T
from summarize_full_corpus_region_evidence import source

BASE = GP / 'outputs_v2_vitl_regionfirst_f3_intact_20260925'
OUT = BASE / 'photo_review'
INDEX = GP / 'outputs_v2_7b/landscape_signal_index_20260923'
SPEC = ROOT / 'v2/f3_regionfirst_intact_photo_review_20260925.md'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def battery():
    scores = np.array([1., 4., -2., 3.])
    assert np.argsort(-scores)[:2].tolist() == [1, 3]
    assert np.argsort(scores)[:2].tolist() == [2, 0]
    assert len({('a', 1), ('a', 2), ('b', 1)}) == 3
    # A concentrated pole has a deterministic, explicitly marked fallback.
    candidate_rows = [(9.-j, j, 9.-j) for j in range(12)]
    src = np.array(['a']*8 + ['b']*4)
    blocks = np.arange(12)
    picks = choose_picks(candidate_rows, src, blocks, wide_limit=12)
    assert len(picks) == 8 and picks[0][1] == 'raw_extreme'
    assert any(name == 'place_only_top20000' for _, name, _ in picks)
    OUT.mkdir(exist_ok=True)
    (OUT / 'battery.json').write_text(json.dumps(dict(complete=True, checks=4,
        inputs={str(p): sha(p) for p in (SPEC, Path(__file__))}), indent=2) + '\n')
    print('F3 pole photograph selector battery PASS 4')


def choose_picks(rows, sources, blocks, wide_limit=20000):
    """Preserve extremes and expose any necessary diversity relaxation."""
    raw = [(rank, 'raw_extreme', row) for rank, row in enumerate(rows[:4], 1)]
    picked = {row[1] for _, _, row in raw}
    used_sources = set()
    used_blocks = set()
    picks = list(raw)

    def extend(limit, label, require_source):
        for rank, row in enumerate(rows[:limit], 1):
            i = row[1]
            if i in picked or blocks[i] in used_blocks:
                continue
            if require_source and sources[i] in used_sources:
                continue
            picks.append((rank, label, row))
            picked.add(i)
            used_sources.add(sources[i])
            used_blocks.add(blocks[i])
            if len(picks) == 8:
                return

    extend(min(2000, len(rows)), 'balanced_top2000', True)
    if len(picks) < 8:
        extend(min(wide_limit, len(rows)), 'balanced_top20000', True)
    if len(picks) < 8:
        extend(min(wide_limit, len(rows)), 'place_only_top20000', False)
    if len(picks) < 8:
        for rank, row in enumerate(rows[:wide_limit], 1):
            if row[1] in picked:
                continue
            picks.append((rank, 'rank_only_top20000', row))
            picked.add(row[1])
            if len(picks) == 8:
                break
    assert len(picks) == 8
    return picks


def select():
    receipt = json.loads((OUT / 'battery.json').read_text())
    assert receipt['complete'] and receipt['inputs'] == {
        str(p): sha(p) for p in (SPEC, Path(__file__))}
    done = json.loads((BASE / 'iso/complete.json').read_text())
    assert done['complete'] and done['prepared_sha256'] == sha(BASE / 'prepared.json')
    with np.load(BASE / 'iso/iso_axes.npz') as z:
        basis = z['basis']
        mean = z['mean']
    report = json.loads((BASE / 'iso/discovery_report.json').read_text())
    assert 0 <= report['K'] <= basis.shape[1]
    k = min(16, basis.shape[1])
    assert k > 0
    mask = np.load(BASE / 'eligible.npy')
    aligned_pos = np.flatnonzero(mask)
    align = pd.read_parquet(BASE / 'alignment.parquet',
                            columns=['global_index_7b_v2', 'image_uid'])
    assert len(mask) == len(align)
    global_rows = align.global_index_7b_v2.to_numpy(np.int64)[aligned_pos]
    blocks = np.load(BASE / 'blocks.npy', mmap_mode='r')[aligned_pos]
    native_shard = np.load(INDEX / 'native_shard.npy', mmap_mode='r')
    shards = np.asarray(native_shard[global_rows], np.int32)
    inv = json.loads((INDEX / 'inventory.json').read_text())
    by_shard = {int(item['shard']): source(item['stem']) for item in inv}
    sources = np.array([by_shard[int(s)] for s in shards])
    del native_shard
    x = np.load(BASE / 'iso.npy', mmap_mode='r')
    assert len(x) == len(mask) and basis.shape[0] == x.shape[1]
    # Keep only the best 2,000 candidates per pole, per chunk; a later
    # global sort restores exact top ranks. Scores stay on the same rows.
    pools = {(a, p): [] for a in range(k) for p in (-1, 1)}
    step = 8192
    for start in range(0, len(aligned_pos), step):
        end = min(start + step, len(aligned_pos))
        s = (np.asarray(x[aligned_pos[start:end]], np.float32) - mean) @ basis[:, :k]
        assert np.isfinite(s).all()
        top = min(2000, len(s))
        for a in range(k):
            for p in (-1, 1):
                value = p * s[:, a]
                ix = np.argpartition(value, -top)[-top:]
                pools[(a, p)].extend((float(value[j]), int(start + j), float(s[j, a])) for j in ix)
        if (start // step) % 20 == 0:
            print('scored', end, '/', len(aligned_pos), flush=True)
    chosen = []
    mixes = []
    for (a, p), rows in pools.items():
        rows.sort(reverse=True)
        for rank, (_, i, score) in enumerate(rows[:100], 1):
            mixes.append(dict(axis=a+1, pole=p, rank=rank, source=sources[i], score=score))
        picks = choose_picks(rows, sources, blocks)
        for rank, selection, (effective, i, score) in picks:
            chosen.append(dict(axis=a+1, pole=p, rank=rank, selection=selection,
                score=score, effective_score=effective, global_index=int(global_rows[i]),
                image_uid=align.image_uid.iloc[int(aligned_pos[i])], source=sources[i],
                block_5km=int(blocks[i])))
    selected = pd.DataFrame(chosen)
    assert len(selected) == k*16
    selected.to_parquet(OUT / 'selected.parquet', index=False)
    pd.DataFrame(mixes).to_parquet(OUT / 'top100.parquet', index=False)
    return selected, k


def attach(selected):
    wanted = set(map(int, selected.global_index))
    parts = []
    for block in sorted({g//131072 for g in wanted}):
        m = pd.read_parquet(INDEX / 'metadata' / f'{block:04d}.parquet',
            columns=['global_index','image_uid','embedding_file','sample_key','image_type'])
        parts.append(m[m.global_index.isin(wanted)])
    meta = pd.concat(parts, ignore_index=True)
    assert len(meta) == len(wanted) and meta.global_index.is_unique
    joined = selected.merge(meta, on=['global_index','image_uid'], validate='many_to_one')
    assert len(joined) == len(selected)
    return joined


def render(selected, photos, k):
    sheets = {}
    for a in range(1, k+1):
        group = selected[selected.axis == a]
        canvas = Image.new('RGB', (8*226, 2*254), 'white')
        draw = ImageDraw.Draw(canvas)
        for pole, y in ((-1, 0), (1, 254)):
            rows = group[group.pole == pole].sort_values(['selection','rank'])
            assert len(rows) == 8
            for j, row in enumerate(rows.itertuples()):
                im = photos[row.image_uid].convert('RGB')
                im.thumbnail((224,224))
                xx = j*226
                canvas.paste(im, (xx, y))
                draw.text((xx+2,y+226), f'{row.source[:15]} {row.score:+.2f}', fill='black')
                draw.text((xx+2,y+240), f'g{row.global_index} #{row.rank}', fill='black')
        name = f'axis_{a:02d}.jpg'
        canvas.save(OUT/name, quality=92)
        sheets[name] = sha(OUT/name)
    return sheets


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT / 'complete.json').exists():
        d = json.loads((OUT / 'complete.json').read_text())
        assert d['complete'] and all(sha(OUT / p) == h for p,h in d['products'].items())
        print('F3 photographic review checkpoint verified'); return
    if (OUT / 'selected.parquet').exists():
        selected = pd.read_parquet(OUT / 'selected.parquet')
        k = selected.axis.max()
    else: selected, k = select()
    joined = attach(selected)
    joined.to_parquet(OUT / 'selected_with_provenance.parquet', index=False)
    photos, provenance = T.images(joined.drop_duplicates('image_uid'))
    (OUT / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    sheets = render(joined, photos, k)
    names = ['selected.parquet','selected_with_provenance.parquet','top100.parquet','provenance.json']
    products = {p: sha(OUT / p) for p in names}
    products.update(sheets)
    result = dict(complete=True,axes=k,photos=len(joined),unique_photos=len(photos),
        inputs={str(p):sha(p) for p in (SPEC,Path(__file__),BASE/'iso/complete.json',
            BASE/'prepared.json')},products=products,
        scope='In-sample pole photographs, unbalanced source mix retained; no accepted names')
    (OUT / 'complete.json').write_text(json.dumps(result,indent=2)+'\n')
    print('rendered',k,'F3 axis sheets,',len(photos),'unique originals',flush=True)


if __name__ == '__main__':
    assert len(sys.argv) == 2 and sys.argv[1] in ('battery','run')
    {'battery':battery,'run':main}[sys.argv[1]]()
