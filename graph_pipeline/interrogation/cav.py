#!/usr/bin/env python
"""interrogation.cav — supervised concept-direction (CAV) probing suite (Tier-1 #1).

Supervised concept directions over the frozen embeddings, WITH the controls the axis
atlas lacks (INTERROGATION_METHODS.md #1):

* **Spatial torus-shift null (not i.i.d.):** concepts and embeddings are BOTH spatially
  autocorrelated, so an i.i.d. permutation null wildly overstates significance. The
  torus null re-assigns each row the concept value of a donor row in a toroidally
  shifted grid cell — preserving the concept's spatial field structure while breaking
  the pointwise pairing. A concept whose probe skill does not exceed this null is
  "predictable through geography alone", not a visual concept.
* **Random-probe (TCAV-style) permutation null** — i.i.d. reference, reported alongside.
* **Spatial-block generalization:** probes are fit on train blocks and scored on held
  spatial blocks (the bidir buffered-split rationale) — never a random row split.
* **Control-task selectivity** (Hewitt-Liang): skill minus the same probe's skill on a
  structure-destroyed control task.
* **Prequential MDL** (categorical): online codelength ratio vs the uniform code.
* **Principal angles to the ICA axes** — is the concept already spanned by the
  registered unsupervised axes?

Concepts (run mode): provider · month · dominant archetype (categorical); elevation /
dist-to-{road,rail,water,forest} / LABES indicators (continuous, from the positional
sidecars — F8/attestation-gated via io.py). Output:
<outputs>/interrogation/concept_cavs.parquet + concept_cav_vectors.npz.
CPU-only; the run mode fits on a seeded row sample (default 200k).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "6")

import argparse
import json

import numpy as np

try:
    from . import io as iio
except ImportError:  # pragma: no cover
    import io_ as iio  # type: ignore

N_TORUS_SHIFTS = 10
N_PERM = 10
TORUS_CELL_M = 5000.0


# ---------------------------------------------------------------------------
# Probes
# ---------------------------------------------------------------------------
def _block_split(blocks: np.ndarray, test_frac: float = 0.3, seed: int = 0):
    """Boolean (train, test) masks splitting by UNIQUE spatial block (never rows)."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(blocks)
    test_blocks = set(rng.choice(uniq, size=max(1, int(round(test_frac * len(uniq)))),
                                 replace=False).tolist())
    test = np.isin(blocks, list(test_blocks))
    return ~test, test


def fit_probe(X: np.ndarray, y: np.ndarray, kind: str, alpha: float = 1.0):
    """Fit a linear probe; returns (weight matrix (C,D) or (1,D), model)."""
    if kind == "continuous":
        from sklearn.linear_model import Ridge
        m = Ridge(alpha=alpha).fit(X, y)
        return np.atleast_2d(m.coef_), m
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(max_iter=1000, C=1.0 / alpha).fit(X, y)
    return np.atleast_2d(m.coef_), m


def probe_skill(X: np.ndarray, y: np.ndarray, kind: str, blocks: np.ndarray,
                seed: int = 0) -> tuple:
    """(skill, cav) with SPATIAL-BLOCK generalization: fit on train blocks, score on
    held blocks. skill = R^2 (continuous) / balanced accuracy (categorical)."""
    tr, te = _block_split(blocks, seed=seed)
    if kind == "categorical":
        # both folds must see every class
        ok_classes = np.intersect1d(np.unique(y[tr]), np.unique(y[te]))
        keep = np.isin(y, ok_classes)
        tr, te = tr & keep, te & keep
        if len(ok_classes) < 2:
            return float("nan"), None
    w, m = fit_probe(X[tr], y[tr], kind)
    if kind == "continuous":
        skill = float(m.score(X[te], y[te]))          # R^2 on held blocks
    else:
        from sklearn.metrics import balanced_accuracy_score
        skill = float(balanced_accuracy_score(y[te], m.predict(X[te])))
    return skill, w


# ---------------------------------------------------------------------------
# Nulls / controls
# ---------------------------------------------------------------------------
def torus_shift_targets(y: np.ndarray, xy: np.ndarray, rng,
                        cell_m: float = TORUS_CELL_M) -> np.ndarray:
    """One torus-shifted null target: each row takes the concept value of a random row
    in its toroidally-shifted donor cell (spatial field structure preserved)."""
    ix = np.floor(xy[:, 0] / cell_m).astype(np.int64)
    iy = np.floor(xy[:, 1] / cell_m).astype(np.int64)
    ix -= ix.min()
    iy -= iy.min()
    nx, ny = ix.max() + 1, iy.max() + 1
    sx = rng.integers(1, max(2, nx))
    sy = rng.integers(1, max(2, ny))
    donor_key = ((ix + sx) % nx) * ny + ((iy + sy) % ny)
    key = ix * ny + iy
    # rows per cell
    order = np.argsort(key, kind="stable")
    k_sorted = key[order]
    starts = np.searchsorted(k_sorted, np.arange(nx * ny))
    ends = np.searchsorted(k_sorted, np.arange(nx * ny) + 1)
    out = np.empty_like(y)
    counts = ends - starts
    for i in range(len(y)):
        dk = donor_key[i]
        c = counts[dk]
        if c > 0:
            out[i] = y[order[starts[dk] + rng.integers(c)]]
        else:
            out[i] = y[rng.integers(len(y))]
    return out


def control_task_targets(y: np.ndarray, kind: str, rng) -> np.ndarray:
    """Hewitt-Liang control task: structure-destroyed targets of the same type."""
    if kind == "categorical":
        classes = np.unique(y)
        remap = rng.permutation(classes)
        # random per-row reassignment drawn from the marginal (destroys the mapping)
        return rng.choice(remap, size=len(y))
    return rng.permutation(y)


def empirical_p(null_scores: np.ndarray, observed: float) -> float:
    null_scores = np.asarray(null_scores, dtype=np.float64)
    return float((1 + (null_scores >= observed).sum()) / (1 + len(null_scores)))


def mdl_prequential(X: np.ndarray, y: np.ndarray, n_chunks: int = 8,
                    seed: int = 0) -> dict:
    """Prequential codelength for a categorical concept vs the uniform code."""
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    Xs, ys = X[idx], y[idx]
    classes = np.unique(ys)
    G = len(classes)
    bounds = np.linspace(0, len(ys), n_chunks + 1).astype(int)
    code = bounds[1] * np.log2(G)                     # first chunk at the uniform code
    for c in range(1, n_chunks):
        tr = slice(0, bounds[c])
        te = slice(bounds[c], bounds[c + 1])
        m = LogisticRegression(max_iter=1000).fit(Xs[tr], ys[tr])
        proba = m.predict_proba(Xs[te])
        col = np.searchsorted(m.classes_, ys[te])
        p = np.clip(proba[np.arange(len(col)), col], 1e-12, 1.0)
        code += float(-np.log2(p).sum())
    uniform = len(ys) * np.log2(G)
    return {"codelength_bits": float(code), "uniform_bits": float(uniform),
            "compression": float(uniform / code) if code > 0 else None}


def principal_angles_to_basis(cav: np.ndarray, basis: np.ndarray) -> dict:
    """Angles (deg) between the CAV row-space and a (D, m) axis basis."""
    from scipy.linalg import subspace_angles
    a = np.rad2deg(subspace_angles(np.atleast_2d(cav).T, basis))
    return {"min_angle_deg": float(a.min()), "max_angle_deg": float(a.max())}


# ---------------------------------------------------------------------------
# Per-concept evaluation
# ---------------------------------------------------------------------------
def evaluate_concept(name: str, X: np.ndarray, y: np.ndarray, kind: str,
                     xy: np.ndarray, blocks: np.ndarray, rng=None,
                     ica_basis: np.ndarray | None = None,
                     n_torus: int = N_TORUS_SHIFTS, n_perm: int = N_PERM,
                     torus_cell_m: float = TORUS_CELL_M, with_mdl: bool = True) -> dict:
    rng = rng or np.random.default_rng(0)
    ok = np.isfinite(y) if kind == "continuous" else (y >= 0)
    Xo, yo, xyo, bo = X[ok], y[ok], xy[ok], blocks[ok]
    skill, cav = probe_skill(Xo, yo, kind, bo)
    torus_null = [probe_skill(Xo, torus_shift_targets(yo, xyo, rng,
                                                      cell_m=torus_cell_m),
                              kind, bo)[0] for _ in range(n_torus)]
    perm_null = [probe_skill(Xo, control_task_targets(yo, "continuous"
                                                      if kind == "continuous"
                                                      else "categorical", rng),
                             kind, bo)[0] for _ in range(n_perm)]
    control = probe_skill(Xo, control_task_targets(yo, kind, rng), kind, bo)[0]
    p_torus = empirical_p(np.asarray(torus_null), skill)
    p_perm = empirical_p(np.asarray(perm_null), skill)
    p_floor_perm = 1.0 / (1 + n_perm)      # the smallest achievable empirical p
    p_floor_torus = 1.0 / (1 + n_torus)
    res = {
        "concept": name, "kind": kind, "n": int(ok.sum()),
        "skill_blockcv": skill,
        "torus_null_mean": float(np.nanmean(torus_null)),
        "torus_null_q95": float(np.nanquantile(torus_null, 0.95)),
        "p_torus": p_torus,
        "perm_null_mean": float(np.nanmean(perm_null)),
        "p_perm": p_perm,
        "selectivity": float(skill - control),
        # "spatial_only": real skill exists (perm p at its achievable floor) but does
        # NOT beat the spatial torus null (torus p ABOVE its achievable floor) —
        # predictable through geography alone. Floors, not fixed alphas: with n nulls
        # the smallest achievable empirical p is 1/(1+n).
        "spatial_only": bool(p_torus > p_floor_torus * 1.5
                             and p_perm <= p_floor_perm * 1.5),
    }
    if kind == "categorical" and with_mdl:
        res["mdl"] = mdl_prequential(Xo, yo)
    if cav is not None and ica_basis is not None:
        res["ica_angles"] = principal_angles_to_basis(cav, ica_basis)
    res["_cav"] = cav
    return res


# ---------------------------------------------------------------------------
# Run mode (real concepts; CPU, sampled)
# ---------------------------------------------------------------------------
def _real_concepts(variant: str, idx: np.ndarray, args) -> list:
    """[(name, y, kind), ...] assembled from manifest/geodata/LABES (gated loaders)."""
    import pandas as pd
    out = []
    man = iio.manifest_cols(["source", "capture_date"], variant)
    src = pd.Categorical(man["source"].iloc[idx])
    out.append(("provider", np.asarray(src.codes, dtype=np.int64), "categorical"))
    month = pd.to_datetime(man["capture_date"].iloc[idx], errors="coerce").dt.month
    out.append(("month", month.fillna(-1).to_numpy(dtype=np.int64), "categorical"))
    if args.geodata_cols:
        gcols = args.geodata_cols.split(",")
        geo = iio.geodata(cols=gcols, variant=variant)
        for c in gcols:
            out.append((f"geo:{c}", geo[c].to_numpy(dtype=np.float64)[idx], "continuous"))
    if args.labes_cols:
        lcols = args.labes_cols.split(",")
        lab = iio.labes(cols=lcols, variant=variant)
        for c in lcols:
            out.append((f"labes:{c}", lab[c].to_numpy(dtype=np.float64)[idx], "continuous"))
    arch_p = os.path.join(iio.out_dir(variant), "archetypes", "archetype_mixture_full.npy")
    if os.path.exists(arch_p):
        mix = np.load(arch_p, mmap_mode="r")
        out.append(("dominant_archetype",
                    np.asarray(mix[idx], dtype=np.float32).argmax(1).astype(np.int64),
                    "categorical"))
    return out


def run(args) -> int:
    import pandas as pd
    variant = args.variant
    emb = iio.embeddings_mmap(variant)
    n = emb.shape[0]
    rng = np.random.default_rng(args.seed)
    idx = np.sort(rng.choice(n, size=min(args.sample, n), replace=False))
    print(f"[cav] {variant}: probing on {len(idx):,} rows", flush=True)
    X = np.asarray(emb[idx], dtype=np.float32)
    xy = iio.lv95(variant)[idx]
    blocks = ((xy[:, 0] // args.block_m).astype(np.int64) << 20) + \
        (xy[:, 1] // args.block_m).astype(np.int64)
    ica_basis = None
    ica_p = os.path.join(iio.out_dir(variant), "axes_extra", "axes_extra.npz")
    if os.path.exists(ica_p):
        ica_basis = np.load(ica_p)["W"].astype(np.float64)
    rows, vecs = [], {}
    for name, y, kind in _real_concepts(variant, idx, args):
        print(f"[cav]   {name} ({kind})", flush=True)
        r = evaluate_concept(name, X, y, kind, xy, blocks, rng=rng,
                             ica_basis=ica_basis, torus_cell_m=args.torus_cell_m)
        cav = r.pop("_cav")
        if cav is not None:
            vecs[name.replace(":", "_")] = cav
        if "ica_angles" in r:
            r["ica_min_angle_deg"] = r.pop("ica_angles")["min_angle_deg"]
        if "mdl" in r:
            r["mdl_compression"] = r.pop("mdl")["compression"]
        rows.append(r)
    d = os.path.join(iio.out_dir(variant), "interrogation")
    os.makedirs(d, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_parquet(os.path.join(d, "concept_cavs.parquet"), index=False)
    np.savez(os.path.join(d, "concept_cav_vectors.npz"), **vecs,
             sample_idx=idx, seed=args.seed, variant=variant)
    with open(os.path.join(d, "concept_cavs_meta.json"), "w") as f:
        json.dump({"variant": variant, "sample": int(len(idx)), "seed": args.seed,
                   "block_m": args.block_m, "torus_cell_m": args.torus_cell_m,
                   "n_torus": N_TORUS_SHIFTS, "n_perm": N_PERM}, f, indent=1)
    print(f"[cav] wrote {os.path.join(d, 'concept_cavs.parquet')} ({len(df)} concepts)",
          flush=True)
    return 0


# ---------------------------------------------------------------------------
# Selftest
# ---------------------------------------------------------------------------
def _selftest() -> int:
    print("[selftest] cav.py")
    rng = np.random.default_rng(0)
    n, D = 6000, 24
    xy = np.column_stack([rng.uniform(2_500_000, 2_600_000, n),
                          rng.uniform(1_100_000, 1_200_000, n)])
    X = 0.3 * rng.standard_normal((n, D)).astype(np.float64)
    # the embedding carries RICH PLACE CODES (RBF place cells over the coords) — the
    # real-embedding situation the torus null exists for: any cell-level spatial field
    # is linearly readable from X, so a pure-geography concept stays predictable under
    # the torus shift (the null preserves the geography pathway).
    n_place = 16
    centers = np.column_stack([rng.uniform(2_500_000, 2_600_000, n_place),
                               rng.uniform(1_100_000, 1_200_000, n_place)])
    bw = 20_000.0
    d2 = ((xy[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
    place = np.exp(-d2 / (2 * bw ** 2))
    X[:, :n_place] += place
    blocks = ((xy[:, 0] // 5000).astype(np.int64) << 20) + (xy[:, 1] // 5000).astype(np.int64)

    # planted VISUAL concept: rides a non-geographic dim
    y_vis = 2.0 * X[:, n_place + 1] + 0.3 * rng.standard_normal(n)
    # purely SPATIAL concept: a smooth field spanned by the same place-cell family
    w_field = rng.standard_normal(n_place)
    y_geo = place @ w_field + 0.05 * rng.standard_normal(n)

    r_vis = evaluate_concept("planted_visual", X, y_vis, "continuous", xy, blocks,
                             rng=np.random.default_rng(1))
    r_geo = evaluate_concept("pure_spatial", X, y_geo, "continuous", xy, blocks,
                             rng=np.random.default_rng(2))
    assert r_vis["skill_blockcv"] > 0.7, r_vis
    assert r_vis["p_torus"] <= 1 / (1 + N_TORUS_SHIFTS) + 1e-9, r_vis
    assert r_vis["p_perm"] <= 1 / (1 + N_PERM) + 1e-9
    assert r_vis["selectivity"] > 0.5
    assert not r_vis["spatial_only"]
    # the geography concept is predictable AND its torus-null skill stays SUBSTANTIAL
    # (the geography pathway survives the shift, up to the wrap-seam discontinuity)
    # while the visual concept's torus null collapses to ~0 — the mechanism the null
    # exists to expose. (The wrap seam keeps a noise-free spanned field slightly above
    # its null, so we assert the null-skill ordering, not a p ordering.)
    assert r_geo["skill_blockcv"] > 0.5, r_geo
    assert r_geo["torus_null_mean"] > 0.35, r_geo
    assert r_geo["torus_null_mean"] > 0.4 * r_geo["skill_blockcv"], r_geo
    assert r_vis["torus_null_mean"] < 0.2 * r_vis["skill_blockcv"], r_vis

    # categorical concept + MDL + permutation null (rides a non-place dim)
    y_cat = (X[:, n_place + 2] + 0.15 * rng.standard_normal(n) > 0).astype(np.int64)
    r_cat = evaluate_concept("planted_binary", X, y_cat, "categorical", xy, blocks,
                             rng=np.random.default_rng(3))
    assert r_cat["skill_blockcv"] > 0.8, r_cat
    assert r_cat["mdl"]["compression"] > 1.2, r_cat["mdl"]
    assert r_cat["p_perm"] <= 1 / (1 + N_PERM) + 1e-9

    # principal angles: the planted CAV is near its carrier dim; basis WITH it -> small
    cav = r_vis["_cav"]
    c = n_place + 1
    basis_with = np.zeros((D, 2)); basis_with[c, 0] = 1.0; basis_with[c + 3, 1] = 1.0
    basis_without = np.zeros((D, 2)); basis_without[c + 4, 0] = 1.0; basis_without[c + 5, 1] = 1.0
    a1 = principal_angles_to_basis(cav, basis_with)["min_angle_deg"]
    a2 = principal_angles_to_basis(cav, basis_without)["min_angle_deg"]
    assert a1 < 20 < a2, (a1, a2)

    # torus machinery invariants: marginal preserved
    y_shift = torus_shift_targets(y_vis, xy, np.random.default_rng(4), cell_m=5000)
    assert y_shift.shape == y_vis.shape
    assert abs(y_shift.mean() - y_vis.mean()) < 0.15
    # block split never splits within a block
    tr, te = _block_split(blocks, seed=0)
    assert not np.intersect1d(np.unique(blocks[tr]), np.unique(blocks[te])).size
    print(f"[selftest] cav.py OK (visual: skill {r_vis['skill_blockcv']:.2f} "
          f"torus-null {r_vis['torus_null_mean']:.2f}; spatial: skill "
          f"{r_geo['skill_blockcv']:.2f} torus-null {r_geo['torus_null_mean']:.2f})")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--variant", default="7b")
    ap.add_argument("--sample", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--block-m", type=float, default=5000.0)
    ap.add_argument("--torus-cell-m", type=float, default=TORUS_CELL_M)
    ap.add_argument("--geodata-cols", default="",
                    help="comma list of geodata_enriched numeric columns to probe")
    ap.add_argument("--labes-cols", default="",
                    help="comma list of LABES indicator columns to probe")
    args = ap.parse_args(argv)
    if args.selftest:
        return _selftest()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
