#!/usr/bin/env python3
"""Scene-graph substrate for two city representations (user ruling 2026-09-29 ~19:10: Zürich 5 km + Biel/Bienne 15 km,
rule U8E8, corpus rows only; Mapillary harvest = phase 2). One scoped root holds both cities (one streaming pass over the
1,619 archives they touch); `candidates.city` splits them downstream into two unified representations.
Modes: prepare | status
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.dataset as ds
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / 'graph_pipeline/attention_lane')]
import scene_graph_pass as SP
from scene_graph_contract import sha_file
CAT = ROOT / 'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/spatial_regions_adaptive/major_city_catalog.json'
META = ROOT / 'graph_pipeline/outputs_v2_7b/landscape_signal_index_20260923/metadata'
RULE = 'U8E8'
CITIES = {'zurich': dict(name='Zürich', width_km=5.0), 'biel': dict(name='Biel/Bienne', width_km=15.0)}


def prepare(out):
    cat = {c['name']: c for c in json.load(open(CAT))['cities']}
    led = ds.dataset(SP.CAMP / f'ledger_{RULE}.parquet', format='parquet').to_table().to_pandas()
    m = ds.dataset(META, format='parquet').to_table(columns=['global_index', 'lv95_easting', 'lv95_northing', 'capture_date', 'camera_make', 'camera_model', 'stl_type']).to_pandas()
    assert (led.global_index.to_numpy() == m.global_index.to_numpy()).all()
    x = m.lv95_easting.to_numpy(float) / 1000; y = m.lv95_northing.to_numpy(float) / 1000; city = np.array([''] * len(m), dtype=object)
    for key, spec in CITIES.items():
        c = cat[spec['name']]; w = spec['width_km'] / 2
        inside = (np.abs(x - c['center_e_km']) <= w) & (np.abs(y - c['center_n_km']) <= w) & led.eligible.to_numpy(bool)
        city[inside] = key; spec.update(center_e_km=c['center_e_km'], center_n_km=c['center_n_km'], center_feature_id=c['center_feature_id'], n_eligible=int(inside.sum()))
    sel = city != ''
    cand = led[sel].copy(); cand['city'] = city[sel]
    for col in ('lv95_easting', 'lv95_northing', 'capture_date', 'camera_make', 'camera_model', 'stl_type'): cand[col] = m.loc[sel, col].to_numpy()
    cand['eligibility_reason'] = 'eligible under U8E8 inside the city square'; cand['direction'] = -1; cand['target_percentile'] = -1; cand['label'] = cand.city
    selected = sorted(cand.global_index.astype(int))
    scope = dict(kind='gallery', input_views=False, rule=RULE, global_indices=selected, source=str(CAT), source_sha256=sha_file(CAT),
                 cities={k: v for k, v in CITIES.items()}, selection='every U8E8-eligible corpus row inside the catalogue-centred squares: Zürich 5 km, Biel/Bienne 15 km',
                 candidate_count=len(cand), excluded_count=0, scientific_scope='city-scale substrate for two unified representations; corpus rows only (Mapillary harvest is phase 2); not a national launch')
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'scope.json').exists() and json.loads((out / 'scope.json').read_text()) != scope: raise ValueError('scope changed; use a new root')
    SP.save_json(out / 'scope.json', scope); cand.to_parquet(out / 'candidates.parquet', index=False)
    SP.save_json(out / 'selection_receipt.json', dict(complete=True, source_sha256=scope['source_sha256'], candidates_sha256=sha_file(out / 'candidates.parquet'), selected=len(selected), excluded=0,
                                                     cities={k: dict(n=int((cand.city == k).sum()), shards=int(cand.embedding_file[cand.city == k].nunique()), places=int(cand.place[cand.city == k].nunique()), sources=cand.source[cand.city == k].value_counts().to_dict()) for k in CITIES},
                                                     shards_touched=int(cand.embedding_file.nunique())))
    print(json.dumps(json.loads((out / 'selection_receipt.json').read_text()))[:1500], flush=True)


def status(out):
    stems = SP.stems_for(RULE); recs = [json.loads(p.read_text()) for p in (out / 'store').glob('*.receipt.json')]
    print(dict(shards_total=len(stems), shards_done=len(recs), rows_ok=sum(r.get('ok', 0) for r in recs), rows_failed=sum(r.get('failed', 0) + r.get('undecodable', 0) + r.get('missing', 0) for r in recs), seconds=round(sum(r.get('seconds', 0) for r in recs))))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['prepare', 'status']); p.add_argument('--root', type=Path, required=True); a = p.parse_args()
    {'prepare': prepare, 'status': status}[a.mode](a.root)
