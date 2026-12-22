#!/usr/bin/env python
"""iso_region_agreement — agreement of an isolated-signal arm's native region map with the existing native ViT-L map
(v2/isolated_signal_recomputation_prereg.md §Downstream 2: "agreement against the existing native ViT-L map by the existing comparison").
Uses the discovery's own `agreement` (common-support Jaccard) and s44's ARI/AMI on the cell tables; descriptive, no threshold.
Writes <arm ROOT>/agreement_native_vitl.{parquet,json}. ISO_ARM selects the arm (default iso)."""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
os.environ.setdefault('PLACE_UNITS', 'partition')
REPO = Path('/home/jubooz/landscape_signatures'); sys.path[:0] = [str(REPO / 'scripts/one_off'), str(REPO / 'graph_pipeline'), str(REPO / 'v2/partition')]
import s44_content_regions as S
from vitl_region_discovery import agreement
ARM = os.environ.get('ISO_ARM', 'iso')
ROOT = REPO / f'graph_pipeline/outputs_v2_vitl_{ARM}/content_regions_native_P_20260924'; D = ROOT / f'VITL_{ARM.upper()}1024'
NAT = REPO / 'graph_pipeline/outputs_v2_vitl/content_regions_native_P_20260922/VITL_NATIVE1024'
a_df = pd.read_parquet(D / 'cells.parquet'); b_df = pd.read_parquet(NAT / 'cells.parquet')
ks = [int(c.split('region_k')[1]) for c in a_df.columns if c.startswith('region_k')]
joined = b_df.set_index('cell').reindex(a_df.cell)
records, metrics = [], []
for K in ks:
    a = a_df[f'region_k{K}'].to_numpy(np.int64); best = {}
    for kp in ks:
        if f'region_k{kp}' not in joined: continue
        b = joined[f'region_k{kp}'].fillna(-1).to_numpy(np.int64)
        for row in agreement(a, b):
            r = row['region']
            if r not in best or (np.isfinite(row['jaccard']) and (not np.isfinite(best[r]['jaccard']) or row['jaccard'] > best[r]['jaccard'])):
                best[r] = dict(row, peer_K=kp)
        if kp == K:
            m = (b >= 0) & (a >= 0); ari, ami = S.ari_ami(a[m], b[m])
            metrics.append(dict(K=K, common_cells=int(m.sum()), coverage=float(m.mean()), ARI=float(ari), AMI=float(ami)))
    records.extend(dict(v, K=K) for v in best.values())
rec = pd.DataFrame(records); met = pd.DataFrame(metrics)
rec.to_parquet(ROOT / 'agreement_native_vitl.parquet', index=False)
summ = {'arm': ARM, 'target_cells': int(len(a_df)), 'native_cells': int(len(b_df)),
        'ladder': met.to_dict('records'),
        'median_best_jaccard_by_K': {int(K): float(rec[rec.K == K].jaccard.median()) for K in ks},
        'regions_with_jaccard_ge_0_5_by_K': {int(K): int((rec[rec.K == K].jaccard >= 0.5).sum()) for K in ks}}
(ROOT / 'agreement_native_vitl.json').write_text(json.dumps(summ, indent=1))
print(json.dumps({k: summ[k] for k in ('ladder', 'median_best_jaccard_by_K', 'regions_with_jaccard_ge_0_5_by_K')}))
