#!/usr/bin/env python3
"""Select a prospective source-balanced atom part challenge from frozen photos."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / 'graph_pipeline'
BASE = GP / 'outputs_v2_vitl_tunnel_filtered_20260924/source_balanced_region_context'
PANEL = GP / 'outputs_v2_vitl_regionfirst_f3_intact_20260925/landscape_role_extremes'
POOL = GP / 'outputs_v2_7b/landscape_content_separation_20260923/pooled_region_responses/parts'
INDEX = GP / 'outputs_v2_7b/landscape_signal_index_20260923'
OUT = PANEL / 'mixed_atom_independent_challenge'
SPEC = ROOT / 'v2/mixed_atom_independent_part_challenge_20260925.md'
ATOMS = (1109, 1404)
SEED = 'mixed-part-20260925-v1'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def rank(source, atom, row):
    key = f'{SEED}:{source}:{atom}:{row}'.encode()
    return hashlib.sha256(key).hexdigest()


def values_for_shard(stem, group):
    path = POOL / f'{stem}.means.npz'
    with np.load(path, allow_pickle=False) as z:
        gi, ip, ix, value = z['global_index'], z['indptr'], z['indices'], z['data']
        assert np.array_equal(gi, np.arange(gi[0], gi[0] + len(gi)))
        assert len(ip) == len(gi) + 1
        result = []
        for row in group.itertuples():
            k = int(row.local)
            assert int(gi[k]) == int(row.global_index)
            sl = slice(ip[k], ip[k + 1])
            ids, val = ix[sl], value[sl]
            assert np.isfinite(val).all() and (val >= 0).all()
            for atom in ATOMS:
                mass = float(np.asarray(val, np.float64)[ids == atom].sum())
                result.append(dict(source=row.source, stem=stem,
                    global_index=int(row.global_index), atom=atom,
                    pooled_response=mass))
    return result, path


def battery():
    assert rank('apple', 1109, 1) == rank('apple', 1109, 1)
    assert rank('apple', 1109, 1) != rank('google', 1109, 1)
    assert rank('apple', 1109, 1) != rank('apple', 1404, 1)
    OUT.mkdir(exist_ok=True)
    (OUT / 'battery.json').write_text(json.dumps(dict(complete=True, checks=3,
        inputs={str(p): sha(p) for p in (SPEC, Path(__file__))}), indent=2) + '\n')
    print('independent part challenge selector battery PASS 3')


def run():
    cert = json.loads((OUT / 'battery.json').read_text())
    assert cert['complete'] and cert['inputs'] == {
        str(p): sha(p) for p in (SPEC, Path(__file__))}
    chosen = pd.read_parquet(BASE / 'selected_images.parquet')
    assert len(chosen) == 4096 and chosen.global_index.is_unique
    prior = pd.read_parquet(PANEL / 'selected.parquet', columns=['global_index', 'image_uid'])
    assert prior.global_index.is_unique
    excluded = set(prior.global_index)
    overlap = sum(chosen.global_index.isin(excluded))
    chosen = chosen[~chosen.global_index.isin(excluded)]
    assert chosen.groupby('source').size().between(500, 512).all()
    allrows, inputs = [], []
    for stem, group in chosen.groupby('stem', sort=True):
        out, path = values_for_shard(stem, group)
        allrows.extend(out)
        inputs.append(dict(stem=stem, pooled_sha256=sha(path), photos=len(group)))
    d = pd.DataFrame(allrows)
    assert len(d) == 2 * len(chosen)
    selection, counts = [], []
    for (source, atom), frame in d.groupby(['source', 'atom']):
        pos = frame[frame.pooled_response > 0].copy()
        assert len(pos) >= 3, (source, atom, len(pos))
        q75 = float(pos.pooled_response.quantile(.75))
        median = float(pos.pooled_response.median())
        pos['hash_rank'] = [rank(source, atom, int(g)) for g in pos.global_index]
        high = pos[pos.pooled_response >= q75].sort_values('hash_rank').head(2).copy()
        high['selection_band'] = 'top_quartile'
        mid = pos[~pos.global_index.isin(high.global_index)].copy()
        mid['distance_to_median'] = abs(mid.pooled_response - median)
        mid = mid.sort_values(['distance_to_median', 'hash_rank']).head(1).copy()
        mid['selection_band'] = 'median_positive'
        group = pd.concat((high, mid), ignore_index=True)
        assert len(group) == 3 and group.global_index.is_unique
        selection.append(group.drop(columns=['distance_to_median'], errors='ignore'))
        counts.append(dict(source=source, atom=int(atom), eligible_positive=len(pos),
            high_quartile_count=int((pos.pooled_response >= q75).sum()),
            q75=q75, median=median))
    s = pd.concat(selection, ignore_index=True)
    assert len(s) == 48 and s.groupby(['source', 'atom']).size().eq(3).all()
    # Resolve original UID and archive member metadata from the accepted index.
    wanted = set(s.global_index)
    blocks = sorted({int(g) // 131072 for g in wanted})
    pieces = []
    cols = ['global_index', 'image_uid', 'source', 'embedding_file',
            'sample_key', 'image_type']
    for block in blocks:
        frame = pd.read_parquet(INDEX / 'metadata' / f'{block:04d}.parquet', columns=cols)
        pieces.append(frame[frame.global_index.isin(wanted)])
    meta = pd.concat(pieces, ignore_index=True)
    assert len(meta) == len(wanted) and meta.global_index.is_unique
    s = s.merge(meta, on=['global_index', 'source'], validate='many_to_one')
    assert s.groupby('global_index').image_uid.nunique().eq(1).all()
    s = s.sort_values(['atom', 'source', 'selection_band', 'hash_rank',
                       'global_index']).reset_index(drop=True)
    OUT.mkdir(exist_ok=True)
    s.to_parquet(OUT / 'selected.parquet', index=False)
    pd.DataFrame(counts).to_csv(OUT / 'support.csv', index=False)
    report = dict(complete=True, selected_atom_photo_pairs=len(s),
        unique_photos=s.global_index.nunique(), overlap_with_prior_192=int(overlap),
        sources=sorted(s.source.unique()), atoms=list(ATOMS),
        inputs={str(p): sha(p) for p in (SPEC, Path(__file__),
            BASE / 'selected_images.parquet', PANEL / 'selected.parquet',
            INDEX / 'inventory.json')}, pooled_shards=inputs,
        products={p: sha(OUT / p) for p in ('selected.parquet', 'support.csv')},
        scope='Prospective exact-photo part challenge selection; no photo review or mask')
    (OUT / 'complete.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('inputs', 'pooled_shards', 'products')}, indent=2))


if __name__ == '__main__':
    assert len(sys.argv) == 2 and sys.argv[1] in ('battery', 'run')
    {'battery': battery, 'run': run}[sys.argv[1]]()
