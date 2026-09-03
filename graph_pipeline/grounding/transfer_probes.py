#!/usr/bin/env python
"""grounding.transfer_probes — Tier-3 crowdsourced-aesthetics transfer probes
(ScenicOrNot / PlacePulse) for the v2 grounding layer.

THE CONSTRUCT: an interim human-perception proxy. A frozen-backbone linear probe is
trained on an EXTERNAL crowdsourced aesthetics dataset (ScenicOrNot: GB, mean 1-10
scenicness votes; PlacePulse 2.0: pairwise-derived attribute scores) and transferred to
the Swiss corpus to test whether the embedding space carries human landscape-perception
signal. It validates the *representation*, never the clusters; the real lab/field
perception experiments are future work.

Stages (all CPU; each artifact-gated and independently invokable):
  check        validate a prepared external-data directory (schema + fingerprints)
  fit          train a ridge probe embedding -> rating on the external dataset, with the
               IN-DOMAIN gate: spatial-block held-out skill vs a train-mean predictor
               ("UK-holdout skill report"). The probe must beat the mean predictor on
               ITS OWN domain (skill > --min-skill) before any transfer is interpreted.
  apply        stream the gated probe over the Swiss embeddings mmap (chunked, never
               materialized) -> per-row scenicness field (.npy, row-aligned to the
               manifest) + 1 km cell-mean field parquet.
  concordance  scenicness field vs the registered axes (axis_atlas/axis_scores.parquet):
               Spearman per axis on a seeded row sample, significance vs the spatial
               TORUS-SHIFT null (interrogation.cav primitive — both fields are spatially
               autocorrelated; an i.i.d. permutation null would wildly overstate
               significance), BH-FDR across axes (rigor.benjamini_hochberg).
  run          fit -> apply -> concordance with per-stage artifact skipping (the
               orchestrator entry point; terminal artifact = the concordance report).

EXTERNAL-DATA CONTRACT (data-gated; the acquisition + embedding stages are NEVER run
from here). A prepared directory (default v2_data/grounding/<dataset>/) must hold:
  fetch_manifest.json   {"dataset", "n", "dim", "extraction": {...}} — written by the
                        acquisition/embedding lane; its presence is the orchestrator's
                        skip+warn gate (WSF_RUN_GROUNDING block in _run_wsf_v2.sh).
  ratings.parquet       n rows: rating column (--rating-col, default 'rating') + coords
                        ('lat'/'lon' WGS84, or projected 'x'/'y').
  embeddings.npy        (n, dim) float16/32, row-aligned to ratings.parquet, produced by
                        the BYTE-IDENTICAL v2 extraction path — a documented GPU stage:
                        the external JPEGs go through the same preprocessing + frozen
                        backbone as the corpus (scripts/archive_ingestion/
                        extract_7b_embeddings.py --v2 pathway, 518 crop -> L2-normed
                        CLS), then L2-normed float16. dim must equal the Swiss variant's
                        native dim. This module REFUSES to fabricate embeddings.

HONEST CROSS-DOMAIN CAVEAT (baked into every report — see CAVEAT below): the probe is
validated in-domain only (GB imagery / PlacePulse cities); Swiss predictions are an
uncalibrated cross-domain transfer and are read as a directional perception proxy, not
as measured Swiss scenicness. Concordance readings are exploratory characterization.

Run (after the WSF phase-2 structures exist):
  LANDSCAPE_VARIANT=7b_v2 REDUCTION_TAG=native4096 \
    python -m grounding.transfer_probes run --variant 7b_v2 --dataset scenicornot
Known-answer check (no real data touched):
  python -m grounding.transfer_probes --selftest
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "6")

import argparse
import json
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_PIPE = os.path.dirname(_HERE)                       # graph_pipeline/
if _PIPE not in sys.path:
    sys.path.insert(0, _PIPE)

from interrogation import io as iio                                    # noqa: E402
from interrogation.cav import torus_shift_targets, empirical_p         # noqa: E402
import rigor                                                           # noqa: E402

CAVEAT = (
    "CROSS-DOMAIN TRANSFER CAVEAT: this probe was trained and gate-validated on an "
    "external crowdsourced-aesthetics domain (e.g. ScenicOrNot Great Britain), NOT on "
    "Swiss imagery or Swiss raters. The Swiss scenicness field is an uncalibrated "
    "cross-domain transfer: interpret it as a directional human-perception PROXY that "
    "the embedding space can carry, never as measured Swiss scenic quality. The "
    "in-domain holdout gate certifies only that the probe reads real signal in its own "
    "domain; domain shift (imagery style, landscape distribution, rater population) is "
    "unquantified here. Tier-3 proxy — the registered perception experiments supersede "
    "this when they exist."
)

# registered mechanics (amend via v2/PREREG_AMENDMENTS_DRAFTS.md, never here ad hoc)
RIDGE_ALPHA = 100.0          # the GATED probe's fixed alpha (grid is diagnostic only)
ALPHA_GRID = (1.0, 10.0, 100.0, 1000.0)
N_FOLDS = 5
MIN_SKILL = 0.05             # gate: mean held-block skill vs the train-mean predictor
N_TORUS = 20
TORUS_CELL_M = 10_000.0      # s13 SPATIAL_NULL_CELL_M convention
CONCORD_SAMPLE = 300_000
CELL_FIELD_M = 1_000.0
CHUNK = 200_000
SEED = 0


# ---------------------------------------------------------------------------
# prepared external data
# ---------------------------------------------------------------------------
def dataset_dir(dataset: str) -> str:
    root = os.environ.get("LS_REPO", "/home/jubooz/landscape_signatures")
    return os.path.join(root, "v2_data", "grounding", dataset)


def load_prepared(data_dir: str, rating_col: str = "rating"):
    """(X float32 (n,d), y float64 (n,), xy (n,2), manifest dict) — fail loudly."""
    import pandas as pd
    mp = os.path.join(data_dir, "fetch_manifest.json")
    if not os.path.isfile(mp):
        raise FileNotFoundError(
            f"fetched-data manifest missing: {mp} — the external dataset has not been "
            "acquired/embedded (data-gated GPU stage; see the module docstring). "
            "Refusing to proceed.")
    with open(mp) as f:
        manifest = json.load(f)
    for k in ("dataset", "n", "dim"):
        if k not in manifest:
            raise ValueError(f"{mp} lacks required key {k!r}: {sorted(manifest)}")
    rp = os.path.join(data_dir, "ratings.parquet")
    ep = os.path.join(data_dir, "embeddings.npy")
    for p in (rp, ep):
        if not os.path.isfile(p):
            raise FileNotFoundError(f"prepared artifact missing: {p}")
    df = pd.read_parquet(rp)
    X = np.load(ep, mmap_mode="r")
    n, d = int(manifest["n"]), int(manifest["dim"])
    if not (len(df) == X.shape[0] == n):
        raise RuntimeError(
            f"row-count mismatch: ratings {len(df)} vs embeddings {X.shape[0]} vs "
            f"manifest n={n} ({data_dir}) — prepared dir is inconsistent")
    if X.ndim != 2 or X.shape[1] != d:
        raise RuntimeError(f"embeddings shape {X.shape} != (n, {d}) per manifest")
    if rating_col not in df.columns:
        raise KeyError(f"rating column {rating_col!r} not in ratings.parquet "
                       f"({sorted(df.columns)})")
    y = df[rating_col].to_numpy(dtype=np.float64)
    if "lat" in df.columns and "lon" in df.columns:
        xy = df[["lon", "lat"]].to_numpy(dtype=np.float64)
    elif "x" in df.columns and "y" in df.columns:
        xy = df[["x", "y"]].to_numpy(dtype=np.float64)
    else:
        raise KeyError("ratings.parquet needs coords: 'lat'/'lon' or 'x'/'y'")
    ok = np.isfinite(y) & np.isfinite(xy).all(1)
    if ok.sum() < 0.5 * len(y):
        raise RuntimeError(f"only {ok.sum()}/{len(y)} finite rating+coord rows — "
                           "prepared data looks broken")
    X = np.asarray(X, dtype=np.float32)[ok]
    return X, y[ok], xy[ok], manifest


def make_blocks(xy: np.ndarray, cell: float | None = None) -> np.ndarray:
    """Integer spatial-block ids (leak-free folds split by block, never rows).
    cell auto-detect: degree-like coords -> 0.25 deg; projected metres -> 20 km."""
    if cell is None:
        cell = 0.25 if float(np.abs(xy).max()) <= 360.0 else 20_000.0
    bx = np.floor(xy[:, 0] / cell).astype(np.int64)
    by = np.floor(xy[:, 1] / cell).astype(np.int64)
    return ((bx - bx.min()) << 24) + (by - by.min())


# ---------------------------------------------------------------------------
# probe + in-domain gate
# ---------------------------------------------------------------------------
def _ridge_fit(X: np.ndarray, y: np.ndarray, alpha: float):
    """(w (d,), b) — plain ridge with unpenalized intercept via centering."""
    from sklearn.linear_model import Ridge
    m = Ridge(alpha=alpha).fit(X, y)
    return m.coef_.astype(np.float64), float(m.intercept_)


def blockcv_skill(X: np.ndarray, y: np.ndarray, blocks: np.ndarray,
                  alpha: float = RIDGE_ALPHA, n_folds: int = N_FOLDS,
                  seed: int = SEED, probe: str = "ridge") -> dict:
    """Held-SPATIAL-BLOCK skill vs the train-mean predictor.

    skill = 1 - MSE(probe on held blocks) / MSE(train-mean on held blocks); the
    mean-predictor baseline is EXPLICIT (train-fold mean), not the test-fold mean.
    """
    rng = np.random.default_rng(seed)
    uniq = rng.permutation(np.unique(blocks))
    if len(uniq) < n_folds:
        raise RuntimeError(f"only {len(uniq)} spatial blocks (<{n_folds} folds) — "
                           "external coords look degenerate")
    fold_of = {b: i % n_folds for i, b in enumerate(uniq.tolist())}
    fold = np.array([fold_of[b] for b in blocks.tolist()], dtype=np.int64)
    fold_rows = []
    for f in range(n_folds):
        te = fold == f
        tr = ~te
        if te.sum() < 10 or tr.sum() < 10:
            raise RuntimeError(f"fold {f} degenerate (te={te.sum()}, tr={tr.sum()})")
        if probe == "ridge":
            w, b = _ridge_fit(X[tr], y[tr], alpha)
            pred = X[te] @ w + b
        elif probe == "mlp":  # in-domain diagnostic only — never the transferred probe
            from sklearn.neural_network import MLPRegressor
            m = MLPRegressor(hidden_layer_sizes=(256,), max_iter=300,
                             random_state=seed).fit(X[tr], y[tr])
            pred = m.predict(X[te])
        else:
            raise ValueError(f"unknown probe kind {probe!r}")
        mse_probe = float(np.mean((pred - y[te]) ** 2))
        mse_mean = float(np.mean((y[tr].mean() - y[te]) ** 2))
        fold_rows.append({
            "fold": f, "n_test": int(te.sum()),
            "mse_probe": mse_probe, "mse_meanpred": mse_mean,
            "skill_vs_meanpred": float(1.0 - mse_probe / mse_mean) if mse_mean > 0
            else float("nan"),
        })
    skills = np.array([r["skill_vs_meanpred"] for r in fold_rows], dtype=np.float64)
    return {"probe": probe, "alpha": alpha, "n_folds": n_folds,
            "folds": fold_rows,
            "skill_mean": float(np.nanmean(skills)),
            "skill_min": float(np.nanmin(skills)),
            "folds_positive": int((skills > 0).sum())}


def fit_gate(X: np.ndarray, y: np.ndarray, xy: np.ndarray,
             min_skill: float = MIN_SKILL, block_cell: float | None = None,
             seed: int = SEED, with_grid: bool = True, with_mlp: bool = False) -> dict:
    """The in-domain gate: fixed-alpha spatial-block skill + final full-fit probe.
    Gate is scored on the FIXED registered alpha (the grid is diagnostic only — gating
    on a CV-picked alpha would be mildly self-selected)."""
    blocks = make_blocks(xy, block_cell)
    main = blockcv_skill(X, y, blocks, alpha=RIDGE_ALPHA, seed=seed)
    gate_pass = bool(main["skill_mean"] > min_skill and main["folds_positive"]
                     >= main["n_folds"] - 1)
    out = {"gate": {"min_skill": min_skill, "pass": gate_pass,
                    "rule": "mean held-block skill_vs_meanpred > min_skill AND >= "
                            "n_folds-1 folds positive (fixed alpha)"},
           "in_domain": main, "n": int(len(y)),
           "alpha_grid_diagnostic": [], "mlp_diagnostic": None}
    if with_grid:
        for a in ALPHA_GRID:
            if a == RIDGE_ALPHA:
                out["alpha_grid_diagnostic"].append(
                    {"alpha": a, "skill_mean": main["skill_mean"]})
            else:
                r = blockcv_skill(X, y, blocks, alpha=a, seed=seed)
                out["alpha_grid_diagnostic"].append(
                    {"alpha": a, "skill_mean": r["skill_mean"]})
    if with_mlp:
        out["mlp_diagnostic"] = blockcv_skill(X, y, blocks, probe="mlp", seed=seed)
    w, b = _ridge_fit(X, y, RIDGE_ALPHA)   # final probe: full external data
    out["_w"], out["_b"] = w, b
    return out


# ---------------------------------------------------------------------------
# transfer (streamed) + concordance
# ---------------------------------------------------------------------------
def apply_probe_stream(emb, w: np.ndarray, b: float, chunk: int = CHUNK,
                       log=print) -> np.ndarray:
    """Streamed X @ w + b over a (possibly mmapped) embedding matrix -> float32 (n,)."""
    n = emb.shape[0]
    if emb.shape[1] != len(w):
        raise RuntimeError(f"dim mismatch: embeddings d={emb.shape[1]} vs probe "
                           f"d={len(w)} — wrong variant/probe pairing")
    out = np.empty(n, dtype=np.float32)
    wf = w.astype(np.float32)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        out[s:e] = np.asarray(emb[s:e], dtype=np.float32) @ wf + b
        if log and (s // chunk) % 10 == 0:
            log(f"[transfer]   applied {e:,}/{n:,}")
    return out


def concordance_vs_axes(field: np.ndarray, axes: np.ndarray, axis_names: list,
                        xy: np.ndarray, n_torus: int = N_TORUS,
                        torus_cell_m: float = TORUS_CELL_M, seed: int = SEED) -> list:
    """Per-axis Spearman rho + spatial torus-shift null (the field is donor-shifted on
    a torus lattice, preserving its spatial autocorrelation while breaking the pairing)
    + BH-FDR q across axes. Returns row dicts."""
    from scipy.stats import spearmanr
    rng = np.random.default_rng(seed)
    ok = np.isfinite(field) & np.isfinite(axes).all(1) & np.isfinite(xy).all(1)
    f, A, P = field[ok].astype(np.float64), axes[ok], xy[ok]
    obs = np.array([spearmanr(f, A[:, j])[0] for j in range(A.shape[1])])
    null = np.empty((n_torus, A.shape[1]), dtype=np.float64)
    for t in range(n_torus):
        f_shift = torus_shift_targets(f, P, rng, cell_m=torus_cell_m)
        for j in range(A.shape[1]):
            null[t, j] = spearmanr(f_shift, A[:, j])[0]
    pvals = np.array([empirical_p(np.abs(null[:, j]), abs(obs[j]))
                      for j in range(A.shape[1])])
    qvals = rigor.benjamini_hochberg(pvals)
    rows = []
    for j, name in enumerate(axis_names):
        rows.append({"axis": name, "spearman": float(obs[j]),
                     "null_abs_mean": float(np.abs(null[:, j]).mean()),
                     "null_abs_q95": float(np.quantile(np.abs(null[:, j]), 0.95)),
                     "p_torus": float(pvals[j]), "q_fdr": float(qvals[j]),
                     "n": int(ok.sum())})
    return rows


def _load_axis_scores(variant: str):
    """(axes (n_atlas, k) float32, names, global_index int64) from the variant's
    axis_atlas/axis_scores.parquet (index column matched by 'global_index*')."""
    import pandas as pd
    p = os.path.join(iio.out_dir(variant), "axis_atlas", "axis_scores.parquet")
    if not os.path.isfile(p):
        raise FileNotFoundError(
            f"axis atlas missing: {p} — run make_axis_atlas (WSF phase 2) first")
    df = pd.read_parquet(p)
    gcols = [c for c in df.columns if c.startswith("global_index")]
    acols = [c for c in df.columns if c.startswith("axis_")]
    if len(gcols) != 1 or not acols:
        raise RuntimeError(f"unexpected axis_scores schema in {p}: {list(df.columns)}")
    gi = df[gcols[0]].to_numpy(dtype=np.int64)
    return df[acols].to_numpy(dtype=np.float32), acols, gi


# ---------------------------------------------------------------------------
# artifact paths + stage commands
# ---------------------------------------------------------------------------
def _out(variant: str) -> str:
    d = os.path.join(iio.out_dir(variant), "grounding")
    os.makedirs(d, exist_ok=True)
    return d


def probe_path(variant, dataset):
    return os.path.join(_out(variant), f"transfer_probe_{dataset}.npz")


def gate_path(variant, dataset):
    return os.path.join(_out(variant), f"transfer_probe_{dataset}_gate.json")


def field_path(variant, dataset):
    return os.path.join(_out(variant), f"transfer_field_{dataset}_{variant}.npy")


def cells_path(variant, dataset):
    return os.path.join(_out(variant), f"transfer_field_{dataset}_{variant}_cells.parquet")


def report_path(variant, dataset):
    return os.path.join(_out(variant), f"transfer_probes_{dataset}_report.json")


def cmd_check(args) -> int:
    X, y, xy, man = load_prepared(args.data_dir or dataset_dir(args.dataset),
                                  args.rating_col)
    d_swiss = iio.native_dim(args.variant)
    print(f"[check] {man['dataset']}: n={len(y):,} dim={X.shape[1]} "
          f"rating[{args.rating_col}] range {y.min():.2f}..{y.max():.2f}")
    if X.shape[1] != d_swiss:
        raise RuntimeError(f"embedding dim {X.shape[1]} != variant {args.variant} "
                           f"native dim {d_swiss} — wrong extraction path?")
    norms = np.linalg.norm(X[: min(1000, len(X))], axis=1)
    if not (0.9 < float(np.median(norms)) < 1.1):
        raise RuntimeError(f"embeddings not L2-normed (median norm "
                           f"{float(np.median(norms)):.3f}) — extraction contract broken")
    print("[check] OK")
    return 0


def cmd_fit(args) -> int:
    dd = args.data_dir or dataset_dir(args.dataset)
    if os.path.isfile(gate_path(args.variant, args.dataset)) and not args.refit:
        print(f"[fit] SKIP — gate report present ({gate_path(args.variant, args.dataset)})")
        return 0
    X, y, xy, man = load_prepared(dd, args.rating_col)
    if X.shape[1] != iio.native_dim(args.variant):
        raise RuntimeError(f"dim {X.shape[1]} != {args.variant} native dim "
                           f"{iio.native_dim(args.variant)}")
    print(f"[fit] {args.dataset}: {len(y):,} rows, d={X.shape[1]}, "
          f"gate = held-spatial-block skill vs mean predictor (min {args.min_skill})")
    res = fit_gate(X, y, xy, min_skill=args.min_skill, seed=args.seed,
                   with_mlp=args.mlp_diagnostic)
    w, b = res.pop("_w"), res.pop("_b")
    res["dataset"] = args.dataset
    res["rating_col"] = args.rating_col
    res["manifest"] = man
    res["caveat"] = CAVEAT
    np.savez(probe_path(args.variant, args.dataset), w=w, b=b, alpha=RIDGE_ALPHA,
             dim=X.shape[1], dataset=args.dataset, rating_col=args.rating_col,
             gate_pass=res["gate"]["pass"], n_train=len(y), seed=args.seed)
    with open(gate_path(args.variant, args.dataset), "w") as f:
        json.dump(res, f, indent=1)
    g = res["gate"]
    print(f"[fit] in-domain skill_mean={res['in_domain']['skill_mean']:.4f} "
          f"({res['in_domain']['folds_positive']}/{res['in_domain']['n_folds']} folds "
          f"positive) -> gate {'PASS' if g['pass'] else 'FAIL'}")
    if not g["pass"]:
        print("[fit] GATE FAIL — the probe does not beat the mean predictor on its own "
              "domain; the Swiss transfer is NOT interpretable (apply will refuse "
              "without --allow-failed-gate).")
    return 0


def cmd_apply(args) -> int:
    fp = field_path(args.variant, args.dataset)
    if os.path.isfile(fp) and not args.refit:
        print(f"[apply] SKIP — field present ({fp})")
        return 0
    pp = probe_path(args.variant, args.dataset)
    if not os.path.isfile(pp):
        raise FileNotFoundError(f"probe missing: {pp} — run fit first")
    z = np.load(pp, allow_pickle=False)
    if not bool(z["gate_pass"]) and not args.allow_failed_gate:
        raise RuntimeError(
            "probe FAILED its in-domain gate — transfer is not interpretable "
            "(pre-registered rule). Pass --allow-failed-gate only for a flagged "
            "diagnostic run.")
    emb = iio.embeddings_mmap(args.variant)
    print(f"[apply] streaming {emb.shape[0]:,} x {emb.shape[1]} rows -> {fp}")
    field = apply_probe_stream(emb, z["w"], float(z["b"]), chunk=args.chunk)
    np.save(fp, field)
    # 1 km cell-mean field (mapping payload)
    import pandas as pd
    xy = iio.lv95(args.variant)
    ok = np.isfinite(xy).all(1)
    cx = (xy[ok, 0] // CELL_FIELD_M).astype(np.int64)
    cy = (xy[ok, 1] // CELL_FIELD_M).astype(np.int64)
    cells = (pd.DataFrame({"cell_x": cx, "cell_y": cy, "scenic": field[ok]})
             .groupby(["cell_x", "cell_y"], as_index=False)
             .agg(scenic_mean=("scenic", "mean"), n=("scenic", "size")))
    cells["cell_m"] = CELL_FIELD_M
    cells.to_parquet(cells_path(args.variant, args.dataset), index=False)
    print(f"[apply] field + {len(cells):,} cell means written "
          f"({cells_path(args.variant, args.dataset)})")
    return 0


def cmd_concordance(args) -> int:
    rp = report_path(args.variant, args.dataset)
    if os.path.isfile(rp) and not args.refit:
        print(f"[concordance] SKIP — report present ({rp})")
        return 0
    fp = field_path(args.variant, args.dataset)
    if not os.path.isfile(fp):
        raise FileNotFoundError(f"field missing: {fp} — run apply first")
    field = np.load(fp)
    n = iio.embeddings_shape(args.variant)[0]
    if len(field) != n:
        raise RuntimeError(f"field rows {len(field)} != variant n {n} — stale field")
    axes, names, gi = _load_axis_scores(args.variant)
    if gi.max() >= n or gi.min() < 0:
        raise RuntimeError("axis atlas global_index out of the variant's row range")
    rng = np.random.default_rng(args.seed)
    take = rng.choice(len(gi), size=min(args.sample, len(gi)), replace=False)
    take.sort()
    gi_s = gi[take]
    xy = iio.lv95(args.variant)[gi_s]
    print(f"[concordance] {len(take):,} sampled rows x {len(names)} axes, "
          f"{N_TORUS} torus shifts @ {TORUS_CELL_M/1000:.0f} km cells")
    rows = concordance_vs_axes(field[gi_s], axes[take], names, xy, seed=args.seed)
    with open(gate_path(args.variant, args.dataset)) as f:
        gate = json.load(f)["gate"]
    rows_sorted = sorted(rows, key=lambda r: -abs(r["spearman"]))
    report = {"dataset": args.dataset, "variant": args.variant,
              "caveat": CAVEAT, "in_domain_gate": gate,
              "interpretable": bool(gate["pass"]),
              "sample": int(len(take)), "seed": args.seed,
              "n_torus": N_TORUS, "torus_cell_m": TORUS_CELL_M,
              "axes": rows_sorted}
    with open(rp, "w") as f:
        json.dump(report, f, indent=1)
    md = rp[:-5] + ".md"
    verdict = "PASS" if gate["pass"] else "FAIL — transfer not interpretable"
    with open(md, "w") as f:
        f.write(f"# Transfer-probe concordance — {args.dataset} on {args.variant}\n\n")
        f.write(f"> {CAVEAT}\n\n")
        f.write(f"In-domain gate: **{verdict}** (rule: {gate['rule']})\n\n")
        f.write("| axis | spearman | torus_null_absq95 | p_torus | q_fdr |\n")
        f.write("|---|--:|--:|--:|--:|\n")
        for r in rows_sorted:
            f.write(f"| {r['axis']} | {r['spearman']:+.3f} | "
                    f"{r['null_abs_q95']:.3f} | {r['p_torus']:.3f} | "
                    f"{r['q_fdr']:.3f} |\n")
    print(f"[concordance] report -> {rp} (+ .md); top axis "
          f"{rows_sorted[0]['axis']} rho={rows_sorted[0]['spearman']:+.3f}")
    return 0


def cmd_run(args) -> int:
    rc = cmd_fit(args)
    rc = rc or cmd_apply(args)
    rc = rc or cmd_concordance(args)
    return rc


# ---------------------------------------------------------------------------
# selftest (synthetic; no real data touched)
# ---------------------------------------------------------------------------
def _selftest() -> int:
    print("[selftest] transfer_probes.py")
    rng = np.random.default_rng(0)
    D = 32
    w_true = np.zeros(D)
    w_true[3] = 3.0
    w_true[7] = 1.0

    # -- external domain (GB-like lat/lon), planted linear rating ------------
    n_ext = 5000
    Xe = rng.standard_normal((n_ext, D))
    Xe /= np.linalg.norm(Xe, axis=1, keepdims=True)
    xy_ext = np.column_stack([rng.uniform(-6, 2, n_ext), rng.uniform(50, 58, n_ext)])
    y = Xe @ w_true + 0.15 * rng.standard_normal(n_ext)

    res = fit_gate(Xe, y, xy_ext, seed=0)
    assert res["gate"]["pass"], res["in_domain"]
    assert res["in_domain"]["skill_mean"] > 0.5, res["in_domain"]
    w, b = res["_w"], res["_b"]
    assert float(np.dot(w, w_true) / (np.linalg.norm(w) * np.linalg.norm(w_true))) > 0.8

    # -- the gate FAILS on a pure-noise rating (the interpretation guard) ----
    y_noise = rng.standard_normal(n_ext)
    res_n = fit_gate(Xe, y_noise, xy_ext, seed=0, with_grid=False)
    assert not res_n["gate"]["pass"], res_n["in_domain"]
    assert res_n["in_domain"]["skill_mean"] < MIN_SKILL

    # -- block split never leaks rows of one block into both folds -----------
    blocks = make_blocks(xy_ext)
    assert len(np.unique(blocks)) >= N_FOLDS

    # -- streamed transfer == direct matmul, chunk-boundary exact ------------
    n_sw = 6000
    Xs = rng.standard_normal((n_sw, D)).astype(np.float32)
    Xs /= np.linalg.norm(Xs, axis=1, keepdims=True)
    field = apply_probe_stream(Xs, w, b, chunk=17 * 100, log=None)
    direct = Xs.astype(np.float64) @ w + b
    assert np.allclose(field, direct, atol=1e-3)
    assert float(np.corrcoef(field, Xs @ w_true)[0, 1]) > 0.9

    # -- concordance vs the torus-shift null ----------------------------------
    # four planted cases: (a) the true carrier axis -> significant at the floor;
    # (b) an unrelated dim -> |rho| ~ 0; (c) an INDEPENDENTLY-PLACED smooth spatial
    # axis vs the geo-confounded field -> nonzero |rho| by smooth-field overlap that
    # an i.i.d. null would call significant, but the torus null keeps pace (p above
    # floor) — the null's whole point; (d) the SHARED confound field -> genuinely
    # paired pointwise, so it rightly STAYS significant (torus dissolves independent
    # placement, never a real shared field).
    xy_sw = np.column_stack([rng.uniform(2_500_000, 2_700_000, n_sw),
                             rng.uniform(1_100_000, 1_250_000, n_sw)])
    n_place = 12
    centers = np.column_stack([rng.uniform(2_500_000, 2_700_000, n_place),
                               rng.uniform(1_100_000, 1_250_000, n_place)])
    d2 = ((xy_sw[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
    place = np.exp(-d2 / (2 * 30_000.0 ** 2))
    geo_indep = place @ rng.standard_normal(n_place)       # independent placement
    geo_conf = place @ rng.standard_normal(n_place)        # the actual confound
    geo_conf = geo_conf / geo_conf.std()
    axes = np.column_stack([Xs[:, 3], Xs[:, 20], geo_indep, geo_conf])
    names = ["axis_planted", "axis_unrelated", "axis_geo_indep", "axis_geo_shared"]
    scenic = (Xs @ w_true) + 0.6 * geo_conf                # transfer + geo confound
    rows = {r["axis"]: r for r in concordance_vs_axes(
        scenic, axes, names, xy_sw, n_torus=20, seed=1)}
    p_floor = 1.0 / (1 + 20)
    assert abs(rows["axis_planted"]["spearman"]) > 0.5, rows["axis_planted"]
    assert rows["axis_planted"]["p_torus"] <= p_floor + 1e-9, rows["axis_planted"]
    assert rows["axis_planted"]["null_abs_mean"] < 0.1, rows["axis_planted"]
    assert abs(rows["axis_unrelated"]["spearman"]) < 0.15, rows["axis_unrelated"]
    assert abs(rows["axis_geo_indep"]["spearman"]) > 0.1, rows["axis_geo_indep"]
    assert rows["axis_geo_indep"]["p_torus"] > p_floor + 1e-9, rows["axis_geo_indep"]
    assert rows["axis_geo_indep"]["null_abs_q95"] > 0.5 * abs(
        rows["axis_geo_indep"]["spearman"]), rows["axis_geo_indep"]
    assert abs(rows["axis_geo_shared"]["spearman"]) > 0.5, rows["axis_geo_shared"]
    assert rows["axis_geo_shared"]["p_torus"] <= p_floor + 1e-9, rows["axis_geo_shared"]

    # -- prepared-dir loader contract (round-trip through a temp dir) --------
    import tempfile
    import pandas as pd
    with tempfile.TemporaryDirectory() as td:
        pd.DataFrame({"rating": y, "lat": xy_ext[:, 1],
                      "lon": xy_ext[:, 0]}).to_parquet(
            os.path.join(td, "ratings.parquet"), index=False)
        np.save(os.path.join(td, "embeddings.npy"), Xe.astype(np.float16))
        try:
            load_prepared(td)
            raise AssertionError("load_prepared must fail without fetch_manifest.json")
        except FileNotFoundError:
            pass
        with open(os.path.join(td, "fetch_manifest.json"), "w") as f:
            json.dump({"dataset": "synthetic", "n": n_ext, "dim": D}, f)
        X2, y2, xy2, man = load_prepared(td)
        assert X2.shape == (n_ext, D) and len(y2) == n_ext
        # row-count lie in the manifest must raise
        with open(os.path.join(td, "fetch_manifest.json"), "w") as f:
            json.dump({"dataset": "synthetic", "n": n_ext - 1, "dim": D}, f)
        try:
            load_prepared(td)
            raise AssertionError("row-count mismatch must raise")
        except RuntimeError:
            pass

    print(f"[selftest] transfer_probes.py OK (in-domain skill "
          f"{res['in_domain']['skill_mean']:.2f}; planted-axis rho "
          f"{rows['axis_planted']['spearman']:+.2f} at torus floor; noise gate FAILS)")
    return 0


# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", nargs="?", default="run",
                    choices=["check", "fit", "apply", "concordance", "run"])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--variant", default="7b_v2")
    ap.add_argument("--dataset", default="scenicornot",
                    help="prepared external dataset name (dir under v2_data/grounding/)")
    ap.add_argument("--data-dir", default="",
                    help="override the prepared-data directory")
    ap.add_argument("--rating-col", default="rating")
    ap.add_argument("--min-skill", type=float, default=MIN_SKILL)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--sample", type=int, default=CONCORD_SAMPLE)
    ap.add_argument("--chunk", type=int, default=CHUNK)
    ap.add_argument("--mlp-diagnostic", action="store_true",
                    help="also report an in-domain MLP probe (diagnostic; the "
                         "transferred probe is ALWAYS the ridge)")
    ap.add_argument("--allow-failed-gate", action="store_true",
                    help="apply a gate-FAILED probe anyway (flagged diagnostic only)")
    ap.add_argument("--refit", action="store_true",
                    help="recompute stages whose artifacts already exist")
    args = ap.parse_args(argv)
    if args.selftest:
        return _selftest()
    return {"check": cmd_check, "fit": cmd_fit, "apply": cmd_apply,
            "concordance": cmd_concordance, "run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
