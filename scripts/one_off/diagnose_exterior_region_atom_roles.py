#!/usr/bin/env python3
"""Frozen-panel, exact-row 8x8 atom-role mass diagnostic; no classifier or mask."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / 'graph_pipeline'
REF = GP / 'outputs_v2_7b/landscape_filter_20260923'
TUN = GP / 'outputs_v2_vitl_tunnel_filtered_20260924'
CODES = GP / 'outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv/codes'
INDEX = GP / 'outputs_v2_7b/landscape_signal_index_20260923'
ANCHORS = GP / 'outputs_v2_7b/global_atom_landscape_20260923/anchors/atoms.parquet'
OUT = TUN / 'exterior_region_atom_diagnostic'
SPEC = ROOT / 'v2/exterior_region_atom_diagnostic_20260924.md'
NAMES = ('landscape-consistent', 'capture-consistent', 'mixed',
         'tunnel-associated', 'weak or uncertain')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def rows(csr, valid, role, atom_fields, info):
    assert csr.shape == (64, 32768) and len(valid) == 64
    assert np.isfinite(csr.data).all() and (csr.data >= 0).all()
    records = []
    for r in range(64):
        a, b = csr.indptr[r:r + 2]
        ix, x = csr.indices[a:b], csr.data[a:b].astype(np.float64)
        mass = float(x.sum())
        good = bool(valid[r] and mass > 0)
        row = dict(**info, region=r, region_y=r // 8, region_x=r % 8,
                   valid=good, positive_code_mass=mass)
        for k, name in enumerate(NAMES):
            row[name.replace(' ', '_').replace('-', '_')] = (
                float(x[role[ix] == k].sum() / mass) if good else np.nan)
        for name, field in atom_fields.items():
            supported = np.isfinite(field[ix]) if good else np.zeros(len(ix), bool)
            denom = float(x[supported].sum())
            row[name] = float(np.dot(x[supported], field[ix[supported]]) / denom) if denom else np.nan
            row[name + '_support_share'] = denom / mass if good else np.nan
        if good:
            assert abs(sum(row[n.replace(' ', '_').replace('-', '_')]
                           for n in NAMES) - 1) < 1e-5
        records.append(row)
    return records


def render_cards(d):
    src = TUN / 'tunnel_structural_challenge/full_photo_review/images'
    cards = OUT / 'tunnel_cards'
    cards.mkdir(exist_ok=True)
    for uid, frame in d[d.panel == 'tunnel_challenge'].groupby('image_uid', sort=True):
        frame = frame.sort_values('region')
        assert np.array_equal(frame.region.to_numpy(), np.arange(64))
        with Image.open(src / f'{uid}.jpg') as original:
            photo = original.convert('RGB').resize((320, 320))
        card = Image.new('RGB', (660, 374), 'white')
        card.paste(photo, (0, 0))
        draw = ImageDraw.Draw(card)
        for r in frame.itertuples():
            x, y = 340 + 40 * r.region_x, 40 * r.region_y
            if not r.valid:
                color = (120, 120, 120)
            else:
                red = min(1., float(r.tunnel_associated) / .5)
                color = (int(245 * red), int(225 * (1 - red)), 75)
            draw.rectangle((x, y, x + 39, y + 39), fill=color)
        draw.text((3, 330), f'{frame.source.iloc[0]}  {frame.category.iloc[0]}', fill='black')
        draw.text((3, 351), uid[:35], fill='black')
        draw.text((341, 330), 'tunnel-atom share: green 0, red >= .5', fill='black')
        draw.text((341, 351), 'Low share does not certify exterior.', fill='black')
        card.save(cards / f'{uid}.jpg', quality=90)
    assert len(list(cards.glob('*.jpg'))) == 75


def challenge_contrasts(d):
    sub = d[(d.panel == 'tunnel_challenge') & d.valid &
            d.source.isin(['apple', 'google'])].copy()
    sub['interior'] = sub.category.eq('inside_engineered_tunnel_or_gallery')
    metrics = ['tunnel_associated', 'landscape_consistent',
               'stl_gain_given_source', 'source_gain_given_stl',
               'stl_transfer_mean', 'place_repeatability_gap']
    # First aggregate cells to photographs. Never treat adjacent cells as
    # independent challenge examples.
    photos = sub.groupby(['source', 'interior', 'image_uid'])[metrics].mean().reset_index()
    rng = np.random.default_rng(20260924)
    result = {}
    for metric in metrics:
        groups = {(source, interior): frame[metric].to_numpy(np.float64)
                  for (source, interior), frame in photos.groupby(['source', 'interior'])}
        assert all(len(groups[(s, y)]) for s in ['apple', 'google'] for y in [False, True])
        actual = np.mean([groups[(s, True)].mean() - groups[(s, False)].mean()
                          for s in ['apple', 'google']])
        draws = np.zeros(5000, np.float64)
        for s in ['apple', 'google']:
            a, b = groups[(s, True)], groups[(s, False)]
            ia = rng.integers(len(a), size=(5000, len(a)))
            ib = rng.integers(len(b), size=(5000, len(b)))
            draws += (a[ia].mean(axis=1) - b[ib].mean(axis=1)) / 2
        result[metric] = dict(interior_minus_exterior=float(actual),
                              bootstrap_95=[float(v) for v in np.quantile(draws, [.025, .975])],
                              source_counts={s: dict(interior=len(groups[(s, True)]),
                                                     exterior=len(groups[(s, False)]))
                                             for s in ['apple', 'google']})
    return result


def main():
    assert json.loads((REF / 'reference.complete.json').read_text())['images'] == 128
    assert json.loads((TUN / 'tunnel_structural_challenge/full_photo_review/visual_review.complete.json').read_text())['images'] == 75
    roles = pd.read_parquet(TUN / 'atom_roles.parquet').sort_values('atom')
    assert np.array_equal(roles.atom.to_numpy(), np.arange(32768))
    assert set(roles.corrected_role) == set(NAMES)
    role = np.array([NAMES.index(x) for x in roles.corrected_role], np.uint8)
    assert np.count_nonzero(role == 3) == 293
    anchors = pd.read_parquet(ANCHORS).sort_values('atom')
    assert np.array_equal(anchors.atom.to_numpy(), np.arange(32768))
    repeat = anchors[[f'place_repeatability_gap_fold{k}' for k in range(3)]].to_numpy(np.float64)
    repeat_count = np.isfinite(repeat).sum(axis=1)
    repeat_mean = np.full(32768, np.nan, np.float64)
    np.divide(np.nansum(repeat, axis=1), repeat_count, out=repeat_mean,
              where=repeat_count > 0)
    atom_fields = {
        'stl_gain_given_source': anchors.stl_gain_given_source.to_numpy(np.float64),
        'source_gain_given_stl': anchors.source_gain_given_stl.to_numpy(np.float64),
        'stl_transfer_mean': anchors.stl_transfer_mean.to_numpy(np.float64),
        'place_repeatability_gap': repeat_mean,
    }
    for field in atom_fields.values():
        assert field.shape == (32768,)
    original_shard = np.load(INDEX / 'native_shard.npy', mmap_mode='r')
    original_local = np.load(INDEX / 'native_local.npy', mmap_mode='r')
    inventory = {r['stem']: r['shard'] for r in json.loads((INDEX / 'inventory.json').read_text())}
    ref = pd.read_parquet(REF / 'reference.parquet')
    assert len(ref) == 128 and ref.global_index.is_unique
    records = []
    for item in ref.itertuples():
        z = sparse.load_npz(REF / 'features' / f'{item.review_id:03d}.npz').tocsr()
        meta = json.loads((REF / 'features' / f'{item.review_id:03d}.json').read_text())
        assert meta['global_index'] == item.global_index
        records += rows(z, meta['valid'], role, atom_fields,
                        dict(panel='multi_source', image_uid=item.image_uid,
                             source=item.source, category='unreviewed',
                             global_index=int(item.global_index)))
    base = TUN / 'tunnel_structural_challenge/full_photo_review'
    tun = pd.read_parquet(base / 'selection.parquet')
    review = pd.read_parquet(base / 'visual_review.parquet')
    tun = tun.merge(review[['image_uid', 'category']], on='image_uid', validate='one_to_one')
    assert len(tun) == 75 and tun.global_index.is_unique
    # The original native_shard values are registered in the index rather than
    # inferred from filesystem order; check the local coordinate and UID below.
    for file, frame in tun.groupby('embedding_file', sort=True):
        stem = file.removesuffix('.pt')
        shard = inventory[stem]
        gi = np.load(CODES / f'{stem}.global_index.npy')
        norm = np.load(CODES / f'{stem}.norms.npy')
        with np.load(CODES / f'{stem}.codes.npz', allow_pickle=False) as p:
            z = sparse.csr_matrix((p['data'].astype(np.float32), p['indices'],
                                   p['indptr']), shape=tuple(p['shape']))
        assert z.shape == (len(gi) * 64, 32768) and len(norm) == len(gi) * 64
        for item in frame.itertuples():
            g = int(item.global_index)
            local = int(original_local[g])
            assert 0 <= local < len(gi) and int(gi[local]) == g
            assert int(original_shard[g]) == shard
            sl = slice(local * 64, (local + 1) * 64)
            valid = np.isfinite(norm[sl]) & (norm[sl] > 0)
            records += rows(z[sl], valid, role, atom_fields,
                            dict(panel='tunnel_challenge', image_uid=item.image_uid,
                                 source=item.source, category=item.category,
                                 global_index=g))
    d = pd.DataFrame(records)
    assert len(d) == (128 + 75) * 64 and d.groupby('image_uid').size().eq(64).all()
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_parquet(OUT / 'cells.parquet', index=False)
    t = d[d.valid].groupby(['panel', 'source', 'category'], dropna=False).agg(
        images=('image_uid', 'nunique'), cells=('region', 'size'),
        tunnel_median=('tunnel_associated', 'median'),
        tunnel_q90=('tunnel_associated', lambda x: x.quantile(.9)),
        capture_median=('capture_consistent', 'median'),
        landscape_median=('landscape_consistent', 'median'),
        stl_gain_median=('stl_gain_given_source', 'median'),
        source_gain_median=('source_gain_given_stl', 'median'),
        transfer_median=('stl_transfer_mean', 'median'),
        place_repeat_median=('place_repeatability_gap', 'median')).reset_index()
    t.to_csv(OUT / 'groups.csv', index=False)
    q = d[d.valid].groupby(['panel', 'source', 'category', 'image_uid']).agg(
        valid_cells=('region', 'size'),
        tunnel_min=('tunnel_associated', 'min'),
        tunnel_median=('tunnel_associated', 'median'),
        tunnel_max=('tunnel_associated', 'max'),
        capture_max=('capture_consistent', 'max')).reset_index()
    q.to_parquet(OUT / 'images.parquet', index=False)
    render_cards(d)
    (OUT / 'challenge_contrasts.json').write_text(
        json.dumps(challenge_contrasts(d), indent=2) + '\n')
    report = dict(complete=True, images=d.image_uid.nunique(), cells=len(d),
                  valid_cells=int(d.valid.sum()),
                  inputs={str(p): sha(p) for p in [SPEC, Path(__file__),
                          TUN / 'atom_roles.parquet', ANCHORS, REF / 'reference.parquet',
                          base / 'selection.parquet', base / 'visual_review.parquet',
                          INDEX / 'inventory.json']},
                  products={p: sha(OUT / p) for p in ['cells.parquet', 'groups.csv',
                                                     'images.parquet', 'challenge_contrasts.json']},
                  cards=75,
                  scope='Descriptive fixed-panel role shares only; no exterior mask or population estimate.')
    (OUT / 'complete.json').write_text(json.dumps(report, indent=2) + '\n')
    print(t.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
