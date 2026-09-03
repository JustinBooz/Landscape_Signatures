"""s_axes_extra.py — finer, model-specific axes for 7B (native4096), beyond the
16 cross-model shared axes.

The 16 axis-atlas axes are the CONSERVATIVE shared scaffold (cross-model CCA,
ordered by agreement, truncated at 16 — fewer than the ~25 intrinsic dim). To see
finer / less-generic structure, this extracts independent components of the RAW
7B embedding directly: FastICA on a whitened spatially-uniform sample gives N
maximally-independent directions (more interpretable "axes" than PCA variance
directions). These are explicitly **model-specific** (7B only) and lower-confidence
than the shared 16 — a finer lens, not a replacement.

Checkpoint-driven, NOT in run_pipeline.STEPS, 7B only. `--smoke` = tiny FastICA +
shape checks. Per-image scoring + rasters are DEFERRED behind `--score-full` (heavy,
mirrors the axis-raster path). Output -> outputs/axes_extra/
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
import sys as _sys
_sys.path.insert(0, str(ROOT))
import interp_common  # noqa: E402

# Generation-scoped anchor routing (WSF B21): a hardcoded N_ROWS=7_215_142
# would PREFIX-READ a 13.8M v2 mmap silently (~48% corpus drop) and overwrite
# the registered v1 axes_extra. N/DIM come from the shape sidecar, lazily —
# --smoke/selftest must run on a box without the data.
interp_common.require_anchor_variant("s_axes_extra")
OUT = Path(interp_common.anchor_dir())
EMB = OUT / "embeddings_normed.mmap"
MANIFEST = OUT / "manifest.parquet"
XDIR = OUT / "axes_extra"
N_ROWS = DIM = None            # set by _resolve_shape() before any data access


def _resolve_shape():
    global N_ROWS, DIM
    if N_ROWS is None:
        N_ROWS, DIM, _dt = interp_common.n_rows_dim(str(OUT))
    return N_ROWS, DIM


def log(m):
    print(f"[axes_extra] {m}", flush=True)


def spatial_uniform_sample(n_fit, seed=0):
    import pyarrow.parquet as pq
    t = pq.read_table(MANIFEST, columns=["lv95_easting", "lv95_northing"])
    E = np.asarray(t.column(0), float); Nn = np.asarray(t.column(1), float)
    fin = np.isfinite(E) & np.isfinite(Nn)
    rng = np.random.default_rng(seed)
    cell = np.floor(E / 5000).astype(np.int64) * 100000 + np.floor(Nn / 5000).astype(np.int64)
    cell[~fin] = -1
    cap = max(1, n_fit // 6000 + 1)
    seen, keep = {}, []
    for i in rng.permutation(len(cell)):
        c = cell[i]
        if c < 0:
            continue
        if seen.get(c, 0) < cap:
            seen[c] = seen.get(c, 0) + 1
            keep.append(i)
            if len(keep) >= n_fit:
                break
    return np.sort(np.array(keep))


def _selftest():
    """Known-answer: 3 independent non-Gaussian sources mixed into D dims; FastICA
    must recover them (|corr| ~ 1 after matching)."""
    from sklearn.decomposition import FastICA
    log("selftest: 3 independent sources, recover via FastICA ...")
    rng = np.random.default_rng(0)
    T = 4000
    S = np.c_[np.sign(np.sin(np.linspace(0, 30, T))),
              rng.laplace(size=T),
              (np.linspace(-1, 1, T) ** 3)]
    S = (S - S.mean(0)) / S.std(0)
    M = rng.normal(size=(3, 24))
    X = S @ M + rng.normal(scale=0.01, size=(T, 24))
    rec = FastICA(n_components=3, random_state=0, max_iter=500).fit_transform(X)
    rec = (rec - rec.mean(0)) / (rec.std(0) + 1e-9)
    C = np.abs(np.corrcoef(S.T, rec.T)[:3, 3:])
    matched = C.max(1)
    log(f"selftest: per-source best |corr| = {np.round(matched,3).tolist()}")
    assert matched.min() > 0.9, f"ICA selftest FAILED ({matched})"
    log("selftest PASS — independent components recovered")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-components", type=int, default=32)
    ap.add_argument("--n-fit", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--score-batch", type=int, default=200000)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--score-full", action="store_true", help="HEAVY: project all 7.2M (GPU)")
    a = ap.parse_args()
    XDIR.mkdir(parents=True, exist_ok=True)
    if os.environ.get("AXES_EXTRA_CPU") == "1" or a.device == "cpu":
        device = torch.device("cpu")
    elif a.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda but CUDA unavailable")
        device = torch.device("cuda")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if a.smoke:
        _selftest()
        a.n_components, a.n_fit = 8, 3000

    if not EMB.exists():
        log("embeddings mmap missing — selftest only."); return

    _resolve_shape()                        # N/DIM from the shape sidecar
    if interp_common.is_v2():
        interp_common.assert_v2_write_dir(str(XDIR), "axes_extra")
    from sklearn.decomposition import PCA, FastICA
    idx = spatial_uniform_sample(a.n_fit, a.seed)
    mm = interp_common.open_normed_mmap(str(OUT))
    X = np.asarray(mm[np.sort(idx)], np.float32)
    log(f"fitting FastICA n_components={a.n_components} on {X.shape} (CPU sample) ...")
    rank = min(a.n_components * 4, X.shape[0] - 1, 256)
    pca = PCA(n_components=rank, random_state=a.seed)
    Xp = pca.fit_transform(X)
    ica = FastICA(n_components=a.n_components, random_state=a.seed, max_iter=600, whiten="unit-variance")
    S = ica.fit_transform(Xp)
    log(f"ICA done: {ica.components_.shape} in PCA-{rank} space")

    # Compose native4096 -> IC scores as ONE affine map (S = X @ W - b) for fast
    # GPU batch scoring: Xp=(X-pca.mean_)@pca.components_.T ; S=(Xp-ica.mean_)@ica.components_.T
    Wp = pca.components_.T.astype(np.float32)              # (D, rank)
    Wi = ica.components_.T.astype(np.float32)              # (rank, n_comp)
    W = (Wp @ Wi).astype(np.float32)                       # (D, n_comp)
    b = (pca.mean_.astype(np.float32) @ W + ica.mean_.astype(np.float32) @ Wi).astype(np.float32)

    np.savez(XDIR / "axes_extra.npz",
             W=W, b=b, ica_components=ica.components_.astype(np.float32),
             fit_index=idx.astype(np.int64), sample_scores=S.astype(np.float32),
             pca_rank=np.int64(rank))
    json.dump({"backbone": interp_common.anchor_variant(),
               "generation": interp_common.generation(),
               "tag": f"native{DIM}", "n_components": a.n_components,
               "n_fit": int(X.shape[0]), "pca_rank": int(rank), "seed": a.seed,
               "device": str(device), "smoke": bool(a.smoke),
               "note": "model-specific anchor-backbone independent components — finer than the 16 "
                       "cross-model shared axes, lower-confidence. Full per-image scoring "
                       "via the composed projector W (--score-full, GPU)."},
              (XDIR / "axes_extra_meta.json").open("w"), indent=1)
    log(f"wrote -> {XDIR}/axes_extra.npz (W {W.shape}), axes_extra_meta.json")

    if a.score_full:
        log(f"SCORE-FULL on {device}: projecting all 7.2M in batches of {a.score_batch} ...")
        Wt = torch.tensor(W, device=device); bt = torch.tensor(b, device=device)
        out = np.lib.format.open_memmap(XDIR / "axes_extra_scores_full.npy", mode="w+",
                                        dtype=np.float16, shape=(N_ROWS, a.n_components))
        for s in range(0, N_ROWS, a.score_batch):
            e = min(s + a.score_batch, N_ROWS)
            xb = torch.tensor(np.asarray(mm[s:e], np.float32), device=device)
            out[s:e] = (xb @ Wt - bt).detach().cpu().numpy().astype(np.float16)
            if s % (a.score_batch * 10) == 0:
                log(f"  scored {e:,}/{N_ROWS:,}")
        out.flush()
        log("wrote axes_extra_scores_full.npy")


if __name__ == "__main__":
    main()
