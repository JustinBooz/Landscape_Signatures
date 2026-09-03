#!/usr/bin/env python
"""aim_gap_and_bridge_diagnostic.py — two cheap graph diagnostics (user, 2026-08-07).

A) AIM SOURCE ENRICHMENT: cut AIM's k=50 single-linkage MST just below its largest
   death-time gap (the gap_ratio=6.94 archipelago signal); take the resulting
   super-components; cross-tab each substantial one against manifest `source` vs the
   corpus marginal. If the split aligns with capture sources, the archipelago signal
   is capture structure, not landscape.
B) FLICKR/COMMONS BRIDGE CHECK (7B): drop all flickr+commons nodes from the k=50 kNN
   graph (edges among street nodes only — SPARSER than a true street-only re-kNN, so
   a connected result is a-fortiori) and count components among street frames. Tests
   whether the continuum verdict rides on gap-filler bridges.
Writes v2_data/logs/aim_gap_bridge_report.json + prints a summary.
"""
import json

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

R = "/home/jubooz/landscape_signatures"
OUT = f"{R}/v2_data/logs/aim_gap_bridge_report.json"
rep = {}

# ---- A) AIM gap composition -------------------------------------------------
mst = np.load(f"{R}/graph_pipeline/outputs_v2_aim/hdbscan_mst_native4096_k50_ms0.npy")
w = mst[:, 2].astype(np.float64)
order = np.argsort(w)
ws = w[order]
n = mst.shape[0] + 1
# the MST file contains s09_gpu_mst's ARTIFICIAL bridge edges (10x max real distance,
# added to connect raw components) — the raw max-gap lands on those, which only
# rediscovers the component structure. Strip the bridge tail first (weights beyond
# 5x the 99.9th percentile are bridges), then cut at the largest REAL merge gap —
# the s07i gap_ratio=6.94 signal we are actually probing.
p999 = np.quantile(ws, 0.999)
real = ws[ws <= 5 * p999]
gaps = np.diff(real)
gi = int(np.argmax(gaps))
thr = float(real[gi])        # keep edges with weight <= real[gi]
rep["aim"] = {"n": n, "max_gap": float(gaps[gi]), "median_death": float(np.median(ws)),
              "gap_ratio": float(gaps[gi] / np.median(ws)), "cut_threshold": thr,
              "edges_above_cut": int((w > thr).sum())}
keep = w <= thr
u = mst[keep, 0].astype(np.int64)
v = mst[keep, 1].astype(np.int64)
g = coo_matrix((np.ones(len(u), np.int8), (u, v)), shape=(n, n))
ncc, lbl = connected_components(g, directed=False)
sizes = np.bincount(lbl)
big = np.argsort(sizes)[::-1]
rep["aim"]["components_after_cut"] = int(ncc)
src = pd.read_parquet(f"{R}/graph_pipeline/outputs_v2_aim/manifest.parquet",
                      columns=["source"])["source"].to_numpy()
marg = pd.Series(src).value_counts(normalize=True)
comp_rows = []
for c in big[:8]:
    if sizes[c] < 1000:
        break
    m = lbl == c
    cs = pd.Series(src[m]).value_counts(normalize=True)
    comp_rows.append({
        "size": int(sizes[c]), "pct_of_corpus": round(100 * sizes[c] / n, 3),
        "top_sources": {k: round(float(x), 4) for k, x in cs.head(4).items()},
        "enrichment_vs_marginal": {k: round(float(cs.get(k, 0) / marg[k]), 2)
                                   for k in cs.head(4).index},
    })
rep["aim"]["super_components"] = comp_rows
rep["aim"]["corpus_marginal"] = {k: round(float(x), 4) for k, x in marg.items()}

# ---- B) 7B street-only bridge check ----------------------------------------
nbr = np.load(f"{R}/graph_pipeline/outputs_v2_7b/neighbors_k50_native4096.npy", mmap_mode="r")
src7 = pd.read_parquet(f"{R}/graph_pipeline/outputs_v2_7b/manifest.parquet",
                       columns=["source"])["source"].to_numpy()
is_fc = np.isin(src7, ["flickr", "commons"])
rep["bridge"] = {"n_total": int(len(src7)), "n_flickr_commons": int(is_fc.sum())}
street = ~is_fc
# street->street edges, chunk-collected, components via scipy's C path
CH = 2_000_000
eu, ev = [], []
for s in range(0, len(src7), CH):
    e = min(s + CH, len(src7))
    block = np.asarray(nbr[s:e]).astype(np.int32)
    rows = np.repeat(np.arange(s, e, dtype=np.int32), block.shape[1])
    cols = block.ravel()
    ok = (cols >= 0) & street[rows] & street[np.clip(cols, 0, len(src7) - 1)]
    eu.append(rows[ok])
    ev.append(cols[ok])
eu = np.concatenate(eu)
ev = np.concatenate(ev)
g7 = coo_matrix((np.ones(len(eu), np.int8), (eu, ev)),
                shape=(len(src7), len(src7)))
del eu, ev
ncc7, lbl7 = connected_components(g7, directed=False)
del g7
street_lbl = lbl7[street]
uniq, counts = np.unique(street_lbl, return_counts=True)
counts.sort()
rep["bridge"]["street_components"] = int(len(uniq))
rep["bridge"]["street_giant_pct"] = round(100 * counts[-1] / street.sum(), 4)
rep["bridge"]["second_largest"] = int(counts[-2]) if len(counts) > 1 else 0

with open(OUT, "w") as f:
    json.dump(rep, f, indent=1)
print(json.dumps(rep, indent=1))
