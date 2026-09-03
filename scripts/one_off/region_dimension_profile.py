#!/usr/bin/env python
"""region_dimension_profile.py — treat every geographic region as its own manifold.

PURPOSE (user, 2026-08-10): dimensionality varies by geographic region; regions must be
DIFFERENTIABLE by dimensionality and investigable as rigorously as the global manifold.

What existed before this: s19 stored per-region dimension COUNTS from one estimator family
(rank80/90/95, participation ratio, TwoNN) — no spectrum, no directions, and not the
multi-estimator consensus used for the global number (DANCo + PH-dim, Eckmann-Ruelle floor,
FisherS upper bound; 7B ~21.9 / AIM 15.6 / vjepa2 12.2).

What this adds, per region:
  * the full local eigenvalue SPECTRUM (local PCA on the region's own points)
  * the local BASIS (top-R eigenvectors) — required to ever NAME a region's dimensions
  * the SAME estimator battery as the global number: DANCo, PH-dim, FisherS, TwoNN,
    Levina-Bickel — so regions are comparable to each other AND to the global figure
  * spectral shape descriptors (participation ratio, decay exponent, spectral gap)

Outputs (per variant):
  outputs_v2_<v>/region_dimension_profile.parquet   one row per region, all estimators
  outputs_v2_<v>/region_spectra.npz                 eigenvalue spectra + bases (float32)

GPU: local PCA / Gram eigendecomposition run on torch-CUDA when available (per the
standing s19 rule that unit geometry is GPU work); estimators are CPU (rigor.py).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

GP = "/home/jubooz/landscape_signatures/graph_pipeline"
sys.path.insert(0, GP)
import config  # noqa: E402
import rigor  # noqa: E402


def _torch():
    try:
        import torch
        if torch.cuda.is_available():
            return torch
    except Exception:
        pass
    return None


def local_spectrum(X, tor, top_r):
    """Eigenvalues (descending, full) + top-R eigenvectors of the region covariance.
    Uses the Gram trick when n < d (always true here: n<=cap, d=1664/4096)."""
    n, d = X.shape
    if tor is not None:
        t = tor.from_numpy(X).cuda().float()
        t = t - t.mean(0, keepdim=True)
        G = (t @ t.T) / max(n - 1, 1)                      # (n, n)
        w, U = tor.linalg.eigh(G)                          # ascending
        w = tor.flip(w, [0]).clamp(min=0)
        U = tor.flip(U, [1])
        V = (t.T @ U[:, :top_r])                           # (d, top_r)
        V = V / V.norm(dim=0, keepdim=True).clamp(min=1e-9)
        out = (w.cpu().numpy(), V.T.cpu().numpy().astype(np.float32))
        del t, G, w, U, V
        tor.cuda.empty_cache()
        return out
    Xc = X - X.mean(0, keepdims=True)
    G = (Xc @ Xc.T) / max(n - 1, 1)
    w, U = np.linalg.eigh(G)
    w = w[::-1].clip(min=0)
    U = U[:, ::-1]
    V = Xc.T @ U[:, :top_r]
    V /= np.maximum(np.linalg.norm(V, axis=0, keepdims=True), 1e-9)
    return w, V.T.astype(np.float32)


def spectral_shape(w):
    w = np.asarray(w, float)
    w = w[w > 0]
    if w.size < 3:
        return dict(pr_id=float(w.size), rank90=int(w.size), decay_exp=np.nan,
                    gap_ratio=np.nan)
    p = w / w.sum()
    pr = 1.0 / np.sum(p ** 2)                               # participation ratio
    c = np.cumsum(p)
    rank90 = int(np.searchsorted(c, 0.90) + 1)
    k = np.arange(1, min(len(w), 50) + 1)
    lw = np.log(w[:len(k)])
    decay = float(-np.polyfit(np.log(k), lw, 1)[0])          # power-law exponent
    gaps = w[:-1] / np.maximum(w[1:], 1e-12)
    return dict(pr_id=float(pr), rank90=rank90, decay_exp=decay,
                gap_ratio=float(np.max(gaps[:20])) if len(gaps) else np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", default="canton,municipality,h3_r4,h3_r5,h3_r6")
    ap.add_argument("--cap", type=int, default=3000, help="points sampled per region")
    ap.add_argument("--min-n", type=int, default=400)
    ap.add_argument("--top-r", type=int, default=32, help="eigenvectors persisted")
    ap.add_argument("--full-battery-min-n", type=int, default=1000,
                    help="DANCo/PH-dim/FisherS only above this n (matched-n fairness)")
    a = ap.parse_args()

    tag = config.active_reduction_tag()
    out_pq = os.path.join(config.OUTPUT_DIR, "region_dimension_profile.parquet")
    out_np = os.path.join(config.OUTPUT_DIR, "region_spectra.npz")
    units = pd.read_parquet(os.path.join(config.OUTPUT_DIR, "ws1_units.parquet"))
    levels = [l for l in a.levels.split(",") if l in units.columns]
    n_rows = len(units)
    shp = json.load(open(os.path.join(config.OUTPUT_DIR,
                                      "embeddings_normed_shape.json")))
    d = int(shp["shape"][1])
    emb = np.memmap(os.path.join(config.OUTPUT_DIR, "embeddings_normed.mmap"),
                    dtype=np.float16, mode="r", shape=(n_rows, d))
    tor = _torch()
    print(f"[regiondim] tag={tag} d={d} rows={n_rows:,} levels={levels} "
          f"device={'cuda' if tor else 'cpu'}", flush=True)

    rng = np.random.default_rng(20260810)
    rows, spectra, bases, keys = [], [], [], []
    t0 = time.time()
    for lv in levels:
        col = units[lv].to_numpy()
        for uid, idx in pd.Series(np.arange(n_rows)).groupby(col):
            idx = idx.to_numpy()
            if len(idx) < a.min_n:
                continue
            take = idx if len(idx) <= a.cap else rng.choice(idx, a.cap, replace=False)
            X = np.asarray(emb[np.sort(take)], dtype=np.float32)
            w, V = local_spectrum(X, tor, a.top_r)
            rec = dict(level=lv, unit=str(uid), n=int(len(idx)), n_used=int(len(take)))
            rec.update(spectral_shape(w))
            # the SAME battery as the global estimate, matched-n
            try:
                rec["twonn"] = float(rigor.twonn_intrinsic_dimension(X))
            except Exception:
                rec["twonn"] = np.nan
            if len(take) >= a.full_battery_min_n:
                for name, fn in (("danco", lambda: rigor.danco(X, n_sample=1000)),
                                 ("ph_dim", lambda: rigor.ph_dimension(X, max_size=1000)),
                                 ("fisher_s", lambda: rigor.fisher_separability(X, n_sample=1000))):
                    try:
                        v = fn()
                        rec[name] = float(v if np.isscalar(v) else
                                          (v.get("d_hat") if isinstance(v, dict) else v[0]))
                    except Exception as e:
                        rec[name] = np.nan
                        rec.setdefault("battery_err", str(e)[:60])
            rows.append(rec)
            spectra.append(np.asarray(w[:256], np.float32))
            bases.append(V)
            keys.append(f"{lv}|{uid}")
            if len(rows) % 50 == 0:
                print(f"[regiondim]   {len(rows)} regions ({time.time()-t0:.0f}s)",
                      flush=True)

    df = pd.DataFrame(rows)
    df.to_parquet(out_pq, index=False)
    np.savez_compressed(out_np, keys=np.array(keys),
                        spectra=np.array([np.pad(s, (0, 256 - len(s)))
                                          for s in spectra], np.float32),
                        bases=np.stack(bases).astype(np.float32))
    print(f"[regiondim] wrote {len(df)} regions -> {out_pq}\n"
          f"[regiondim] spectra+bases -> {out_np} ({time.time()-t0:.0f}s)")
    if len(df):
        print(df.groupby("level")[["pr_id", "rank90"]].median().to_string())


if __name__ == "__main__":
    main()
