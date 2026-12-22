#!/usr/bin/env python3
"""Batch neighborhood evidence for proposed field locations in a verified release.

No fitting, selection quotas, significance claims, or scientific receipts are
created. All queries share one spatial index and one pass through score shards.
Input JSON: [{"id": "...", "east": ..., "north": ..., "radius": ...,
              "anchor_capture": ...}, ...], coordinates EPSG:2056.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'graph_pipeline'))
from explanatory_axes.multilevel import occasions as O, score as S
from explanatory_axes.multilevel import config as C
from explanatory_axes.multilevel.store import Store, atomic_json, sha


def batch_evidence(frame, shards, queries, read_arrays=S.capture_arrays, max_score_bytes=2**30):
    """Preserve place.neighborhood's estimand and dependence exclusions."""
    if frame.capture_id.duplicated().any():
        raise ValueError('Capture metadata must have unique IDs')
    xy = frame[['capture_e', 'capture_n']].to_numpy()
    valid = np.flatnonzero(np.isfinite(xy).all(axis=1))
    tree = cKDTree(xy[valid])
    indexed = frame.set_index('capture_id', drop=False)
    selections = []
    ids_seen = set()
    for q in queries:
        if q['id'] in ids_seen:
            raise ValueError('Query IDs must be unique')
        ids_seen.add(q['id'])
        if not np.isfinite([q['east'], q['north'], q['radius']]).all() or q['radius'] <= 0:
            raise ValueError('Each query needs finite coordinates and a positive radius')
        rows = valid[tree.query_ball_point([q['east'], q['north']], q['radius'])]
        selected = frame.iloc[rows].copy()
        anchor_id = q.get('anchor_capture')
        if anchor_id is not None:
            if anchor_id not in indexed.index:
                raise ValueError(f'Unknown anchor capture: {anchor_id}')
            anchor = indexed.loc[[anchor_id]]
            if 'group_id' in frame and pd.notna(anchor.group_id.iloc[0]):
                selected = selected[selected.group_id.isna() | selected.group_id.ne(anchor.group_id.iloc[0])]
            occasion = O.evidence(anchor).occasion_key.iloc[0]
            if pd.notna(occasion):
                keys = O.evidence(selected).occasion_key
                selected = selected[keys.isna() | keys.ne(occasion)]
            selected = selected[selected.capture_id.ne(anchor_id)]
        selections.append(selected)
    wanted = set().union(*(set(x.capture_id) for x in selections))
    values = {}
    used_bytes = 0
    for shard in shards:
        cap, mean, _ = read_arrays(shard)
        keep = np.flatnonzero(np.isin(cap, list(wanted)))
        for i in keep:
            key = int(cap[i])
            if key in values:
                raise ValueError(f'Duplicate scored capture: {key}')
            used_bytes += mean[i].nbytes
            if used_bytes > max_score_bytes:
                raise MemoryError('Query union exceeds memory allowance; split the query file')
            values[key] = np.array(mean[i], copy=True)
    results = []
    for q, selected in zip(queries, selections):
        selected = selected[selected.capture_id.isin(values)]
        base = dict(query=q, radius_m=q['radius'])
        if selected.empty:
            results.append(dict(base, status='no observed support'))
            continue
        z = np.stack([values[int(c)] for c in selected.capture_id])
        ev = O.evidence(selected)
        groups = ev.corroboration_key.dropna().unique()
        means = [z[ev.corroboration_key.eq(g).fillna(False).to_numpy(dtype=bool)].mean(0).tolist()
                 for g in groups]
        results.append(dict(base, captures=len(z),
            verified_other_occasions=int(ev.occasion_key.nunique()),
            verified_other_groups=len(groups),
            unresolved_acquisition_captures=int(ev.corroboration_key.isna().sum()),
            quantiles=np.quantile(z, [.1, .25, .5, .75, .9], axis=0).tolist(),
            mean=z.mean(0).tolist(), standard_deviation=z.std(0).tolist(),
            group_means=means, source_counts=selected.source_code.value_counts().to_dict(),
            season_counts=selected.season.value_counts().to_dict(),
            status='observed distribution; corroboration restricted to verified distinct dependence groups',
            independence='Neither different coordinates nor panorama IDs certify distinct acquisition conditions'))
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gen', required=True)
    p.add_argument('--queries', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    store = Store(C.generation(args.gen))
    # Refuse previews, stale axes, and unfinished training as released evidence.
    store.verify('place_estimates')
    scores_path = store.out / 'release/scores.json'
    scores = json.loads(scores_path.read_text())
    frame = pd.read_parquet(store.out / 'release/places/capture_locations.parquet')
    queries = json.loads(args.queries.read_text())
    result = batch_evidence(frame, scores['capture_shards'], queries)
    atomic_json(args.output, dict(generation=args.gen, model=scores['model'],
        scores_sha256=sha(scores_path), queries_sha256=sha(args.queries),
        code_sha256=sha(Path(__file__)), coordinate_system='EPSG:2056',
        purpose='candidate review, not final site certification', results=result))


if __name__ == '__main__':
    main()
