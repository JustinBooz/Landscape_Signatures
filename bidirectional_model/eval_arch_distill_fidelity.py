#!/usr/bin/env python3
"""F-0.3 (ARCH_TEXTURE_FUSION_PLAN.md): can a head g: z_img -> v_arch reproduce
the building-crop descriptor from the whole-scene embedding? A high held-out
cosine means we can distil v_arch to full-N coverage without a GPU-day
extraction (decides the F-1 coverage path).

Spatial-block 5-fold CV (20 km blocks, 5 km buffer) so fidelity is measured on
geographically held-out frames, not neighbours. Two heads: ridge + a small MLP.
Metric: mean cosine(ghat(z), v_arch) on held-out rows.

Read-only inputs; writes outputs/arch_varch/distill_fidelity.{md,json}. CPU-only.
"""
import json
import os
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")

import numpy as np

from . import data as _data
from .eval_field import _gather_embeddings
from .eval_texture_arch_gate import block_id, make_folds, train_mask
from .eval_texture_residual_headroom import fit_mlp

GP = _data.gp_config.OUTPUT_DIR
VA = f"{GP}/arch_varch/v_arch.npy"
GI = f"{GP}/arch_varch/v_arch_gi.npy"
OUT_MD = f"{GP}/arch_varch/distill_fidelity.md"
OUT_JSON = f"{GP}/arch_varch/distill_fidelity.json"


def _l2(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-8, None)


def _row_cosine(pred: np.ndarray, tgt: np.ndarray) -> np.ndarray:
    return (_l2(pred) * _l2(tgt)).sum(axis=1)


def _coords_for(gi: np.ndarray) -> np.ndarray:
    import pyarrow.parquet as pq

    tbl = pq.read_table(
        _data.gp_config.manifest_path(),
        columns=["global_index", "lv95_easting", "lv95_northing"],
    )
    g = tbl.column("global_index").to_numpy(zero_copy_only=False)
    assert np.array_equal(g, np.arange(len(g))), "manifest not global_index-ordered"
    e = tbl.column("lv95_easting").to_numpy(zero_copy_only=False)
    n = tbl.column("lv95_northing").to_numpy(zero_copy_only=False)
    return np.stack([e[gi], n[gi]], axis=1).astype(np.float64)


def main() -> None:
    from sklearn.linear_model import Ridge

    t0 = time.time()
    gi = np.load(GI).astype(np.int64)
    Y = _l2(np.load(VA).astype(np.float32))                # target: crop descriptor
    X = _l2(_gather_embeddings(_data.open_embedding_memmap(), gi))  # input: z_img
    coords = _coords_for(gi)
    folds = make_folds(block_id(coords[:, 0], coords[:, 1], 20_000), 5, 0)
    print(f"[distill] n={len(gi):,}  loaded in {time.time()-t0:.0f}s", flush=True)

    per_fold = {"ridge": [], "mlp": []}
    for f in range(5):
        test = folds == f
        tr = train_mask(coords, test, folds != f, 5_000)
        if test.sum() < 50 or tr.sum() < 200:
            continue
        rg = Ridge(alpha=10.0).fit(X[tr], Y[tr])
        per_fold["ridge"].append(float(np.mean(_row_cosine(rg.predict(X[test]), Y[test]))))
        mlp_pred = fit_mlp(X[tr], Y[tr], X[test])
        per_fold["mlp"].append(float(np.mean(_row_cosine(mlp_pred, Y[test]))))
        print(f"  fold {f}: ridge {per_fold['ridge'][-1]:.3f}  mlp {per_fold['mlp'][-1]:.3f} "
              f"({time.time()-t0:.0f}s)", flush=True)

    result = {
        "n": int(len(gi)),
        "ridge_cosine_mean": float(np.mean(per_fold["ridge"])) if per_fold["ridge"] else float("nan"),
        "mlp_cosine_mean": float(np.mean(per_fold["mlp"])) if per_fold["mlp"] else float("nan"),
        "ridge_per_fold": per_fold["ridge"],
        "mlp_per_fold": per_fold["mlp"],
    }
    best = max(result["ridge_cosine_mean"], result["mlp_cosine_mean"])
    path = ("distill (path A)" if best >= 0.85
            else "scale-up preferred, distill acceptable (path A/B)" if best >= 0.75
            else "scale-up required (path B)")
    result["decision"] = path

    with open(OUT_JSON, "w") as fh:
        json.dump(result, fh, indent=2)
    lines = [
        "# F-0.3 distillation fidelity: z_img -> v_arch (held-out spatial blocks)\n",
        f"_n={result['n']:,} · 20 km blocks · 5 km buffer · 5-fold · CPU · "
        f"{time.strftime('%Y-%m-%d %H:%M')}_\n",
        f"- ridge held-out cosine: **{result['ridge_cosine_mean']:.3f}**",
        f"- MLP held-out cosine:   **{result['mlp_cosine_mean']:.3f}**",
        f"- decision rule (best vs 0.85 / 0.75): **{path}**",
        "",
        "> cosine >= 0.85 => distil g over all 7.2M for full-coverage v_hat_arch (F-1 path A); "
        "0.75-0.85 => scale-up extraction preferred; < 0.75 => scale-up required (path B).",
    ]
    with open(OUT_MD, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"[distill] {path} | ridge {result['ridge_cosine_mean']:.3f} "
          f"mlp {result['mlp_cosine_mean']:.3f} -> {OUT_MD}", flush=True)


if __name__ == "__main__":
    main()
