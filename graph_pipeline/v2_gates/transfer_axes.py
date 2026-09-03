#!/usr/bin/env python
"""v2_gates.transfer_axes — the registered G2 transfer route (PREREGISTRATION.md G2).

G2 scores the NAMED v1 artifact structures on the v2 corpus, which requires scoring the
*v1-defined* axes on v2 embeddings. The registered protocol:

    per-axis linear scorers REFIT on v1 (ridge regression of the registered
    `axis_scores` / `axes_extra_scores` on the v1 embeddings); validation: per-axis
    corr >= 0.999 reproducing the registered scores on v1 — HARD GATE (raise). The raw
    projectors npz is DISQUALIFIED (it reproduces registered scores only at corr
    0.94–0.99 with 16/32 sign flips — the T1 axes32 lesson).

Then the persisted scorers are applied to the v2 mmap by a streamed matmul.

Subcommands
-----------
  fit       — refit both families on the v1 artifacts (streamed normal equations over
              the v1 mmap; one pass accumulates MCCA + ICA). Deterministic fit/val row
              split: global_index % 10 == 0 rows are VALIDATION-ONLY (never fit), so the
              corr >= 0.999 gate is out-of-sample. Persists
              <gates>/transfer_axis_scorers.npz (+ .json meta, input fingerprints).
              HEAVY (one full read of the 7.2M x 4096 fp16 mmap) — run deliberately.
  apply     — stream the v2 mmap through the persisted scorers -> per-family fp16 score
              matrices <v2 gates>/transfer_axis_scores_{mcca,ica}.npy (+ meta json).
              AIM NOTE: scorers are fit on the 7b v1 space (D=4096); they may ONLY be
              applied to a v2 variant with the SAME native dim AND family (7b_v2).
              Applying 7b-fit scorers to aim_v2 (also 4096-D but an unrelated space)
              would be numerically silent nonsense — the variant is recorded at fit
              time and enforced at apply time.
  selftest  — synthetic end-to-end battery (CPU, seconds): fit reproduces a planted
              linear map (gate passes), a noisy target FAILS the corr gate (negative
              test), apply matches direct computation.

Nothing here touches the canonical clustering or writes into v1 outputs dirs.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

from . import (GRAPH_DIR, REPO, gates_out_dir, load_config, native_dim, out_dir)

CORR_GATE = 0.999          # registered hard gate (PREREGISTRATION.md G2)
VAL_MOD = 10               # global_index % 10 == 0 rows are validation-only
DEFAULT_ALPHA = 1.0        # ridge strength on the raw XtX scale (~OLS at 7.2M rows)
CHUNK_ROWS = 100_000

V1_AXIS_SCORES = os.path.join(GRAPH_DIR, "outputs", "axis_atlas", "axis_scores.parquet")
V1_ICA_SCORES = os.path.join(GRAPH_DIR, "outputs", "axes_extra", "axes_extra_scores_full.npy")


def _log(msg):
    print(f"[transfer_axes] {msg}", flush=True)


def _mmap_for(variant: str, mmap_path: str | None = None, dim: int | None = None):
    """(mmap, n, d) for a variant's normed embeddings, sidecar-validated (V2-24 rules)."""
    od = out_dir(variant)
    p = mmap_path or os.path.join(od, "embeddings_normed.mmap")
    sp = os.path.splitext(p)[0] + "_shape.json"
    if not os.path.exists(sp):
        sp = os.path.join(os.path.dirname(p), "embeddings_normed_shape.json")
    with open(sp) as f:
        meta = json.load(f)
    n, d = (int(x) for x in meta["shape"])
    if not meta.get("complete", True):
        raise RuntimeError(f"{sp} reports complete=false — partial mmap; refusing")
    want = dim or native_dim(variant)
    if d != want:
        raise ValueError(f"{sp} says d={d} but variant {variant!r} native dim is {want}")
    expected = n * d * 2
    if os.path.getsize(p) != expected:
        raise RuntimeError(
            f"mmap size mismatch: {p} is {os.path.getsize(p)} B, sidecar implies {expected} B")
    return np.memmap(p, dtype=np.float16, mode="r", shape=(n, d)), n, d


def _fingerprint(paths):
    import hashlib
    h = hashlib.sha1()
    for p in paths:
        st = os.stat(p)
        h.update(f"{os.path.basename(p)}\t{st.st_size}\t{st.st_mtime_ns}\n".encode())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# fit
# ---------------------------------------------------------------------------
def _accumulate_family(emb, target_rows, target_scores, n_rows_total, tag,
                       chunk=CHUNK_ROWS):
    """Streamed normal-equation accumulation restricted to `target_rows`.

    target_rows: sorted int64 global row indices with a target score.
    target_scores: (len(target_rows), K) float target matrix (row-aligned).
    Returns (XtX (D+1,D+1) float64, XtY (D+1,K) float64, fit/val bookkeeping) where the
    design is [x, 1] (intercept as the last column). Validation rows (idx % VAL_MOD == 0)
    are EXCLUDED from the accumulation and returned for the out-of-sample corr gate.
    """
    D = emb.shape[1]
    K = target_scores.shape[1]
    XtX = np.zeros((D + 1, D + 1), dtype=np.float64)
    XtY = np.zeros((D + 1, K), dtype=np.float64)
    is_val = (target_rows % VAL_MOD) == 0
    fit_rows = target_rows[~is_val]
    fit_scores = target_scores[~is_val]
    n_fit = len(fit_rows)
    _log(f"{tag}: accumulating XtX/XtY over {n_fit:,} fit rows "
         f"({int(is_val.sum()):,} held for validation)")
    pos = 0
    while pos < n_fit:
        sel = fit_rows[pos:pos + chunk]
        X = np.asarray(emb[sel], dtype=np.float32).astype(np.float64)
        Y = np.asarray(fit_scores[pos:pos + chunk], dtype=np.float64)
        XtX[:D, :D] += X.T @ X
        XtX[:D, D] += X.sum(0)
        XtX[D, D] += len(sel)
        XtY[:D] += X.T @ Y
        XtY[D] += Y.sum(0)
        pos += chunk
        if (pos // chunk) % 10 == 0:
            _log(f"{tag}: {min(pos, n_fit):,}/{n_fit:,} rows")
    XtX[D, :D] = XtX[:D, D]
    return XtX, XtY, fit_rows, target_rows[is_val], target_scores[is_val]


def _solve_ridge(XtX, XtY, alpha):
    D1 = XtX.shape[0]
    A = XtX + alpha * np.eye(D1)
    A[-1, -1] = XtX[-1, -1]  # do not penalize the intercept
    W = np.linalg.solve(A, XtY)
    return W[:-1], W[-1]  # (D,K) weights, (K,) intercepts


def _validate_family(emb, W, b, val_rows, val_scores, tag, chunk=CHUNK_ROWS):
    """Out-of-sample per-axis Pearson corr of predicted vs registered scores."""
    K = W.shape[1]
    preds = np.empty((len(val_rows), K), dtype=np.float64)
    pos = 0
    while pos < len(val_rows):
        sel = val_rows[pos:pos + chunk]
        X = np.asarray(emb[sel], dtype=np.float32)
        preds[pos:pos + chunk] = X @ W.astype(np.float32) + b.astype(np.float32)
        pos += chunk
    corrs = np.empty(K)
    for k in range(K):
        y = np.asarray(val_scores[:, k], dtype=np.float64)
        p = preds[:, k]
        corrs[k] = np.corrcoef(p, y)[0, 1]
    _log(f"{tag}: per-axis validation corr min={corrs.min():.6f} "
         f"median={np.median(corrs):.6f}")
    return corrs


def fit(args) -> int:
    variant = args.variant
    if variant.endswith("_v2"):
        raise SystemExit("fit runs on the v1 artifacts (variant '7b'); apply targets v2")
    emb, n, d = _mmap_for(variant, args.mmap)
    fams = {}
    inputs = [os.path.join(out_dir(variant), "embeddings_normed.mmap") if args.mmap is None
              else args.mmap]

    # --- MCCA: registered axis_scores.parquet keyed by global_index_7b -------------
    import pandas as pd
    axis_scores = args.axis_scores or V1_AXIS_SCORES
    _log(f"loading registered MCCA scores: {axis_scores}")
    ax = pd.read_parquet(axis_scores)
    key = "global_index_7b" if "global_index_7b" in ax.columns else "global_index"
    axis_cols = [c for c in ax.columns if c.startswith("axis_")]
    if len(axis_cols) != 32:
        raise RuntimeError(f"expected 32 axis_* columns, got {len(axis_cols)}")
    rows = ax[key].to_numpy(dtype=np.int64)
    order = np.argsort(rows, kind="stable")
    rows = rows[order]
    scores = ax[axis_cols].to_numpy(dtype=np.float32)[order]
    if rows.max() >= n or rows.min() < 0:
        raise RuntimeError(f"axis_scores {key} outside mmap row space [0,{n})")
    fams["mcca"] = (rows, scores, axis_cols)
    inputs.append(axis_scores)

    # --- ICA: full-N registered scores npy ------------------------------------------
    ica_scores_path = args.ica_scores or V1_ICA_SCORES
    _log(f"loading registered ICA scores: {ica_scores_path}")
    ica = np.load(ica_scores_path, mmap_mode="r")
    if ica.shape[0] != n:
        raise RuntimeError(f"{ica_scores_path} has {ica.shape[0]} rows, mmap has {n}")
    ica_rows = np.arange(n, dtype=np.int64)
    if args.ica_fit_sample and args.ica_fit_sample < n:
        rng = np.random.default_rng(0)
        ica_rows = np.sort(rng.choice(n, size=args.ica_fit_sample, replace=False))
    fams["ica"] = (ica_rows, None, [f"ica_{i+1:02d}" for i in range(ica.shape[1])])
    inputs.append(ica_scores_path)

    result = {"variant": variant, "dim": d, "n_rows": n, "alpha": args.alpha,
              "corr_gate": CORR_GATE, "val_mod": VAL_MOD,
              "inputs_fingerprint": _fingerprint(inputs), "families": {}}
    payload = {}
    for fam, (rows, scores, names) in fams.items():
        if scores is None:  # ICA scores stay memmapped; materialize per-chunk
            scores = np.asarray(ica[rows], dtype=np.float32)
        XtX, XtY, fit_rows, val_rows, val_scores = _accumulate_family(
            emb, rows, scores, n, fam, chunk=args.chunk)
        W, b = _solve_ridge(XtX, XtY, args.alpha)
        corrs = _validate_family(emb, W, b, val_rows, val_scores, fam, chunk=args.chunk)
        bad = np.flatnonzero(corrs < CORR_GATE)
        if len(bad):
            raise RuntimeError(
                f"G2 TRANSFER GATE FAILED ({fam}): {len(bad)} axes below corr {CORR_GATE}: "
                + ", ".join(f"{names[i]}={corrs[i]:.6f}" for i in bad)
                + " — the refit scorers do NOT reproduce the registered v1 scores; the "
                  "transfer route is invalid. Do not proceed to apply; investigate "
                  "(wrong mmap/scores pairing? changed inputs?).")
        payload[f"W_{fam}"] = W.astype(np.float64)
        payload[f"b_{fam}"] = b.astype(np.float64)
        payload[f"val_corr_{fam}"] = corrs
        result["families"][fam] = {
            "n_axes": len(names), "names": names,
            "n_fit_rows": int(len(fit_rows)), "n_val_rows": int(len(val_rows)),
            "val_corr_min": float(corrs.min()), "val_corr_median": float(np.median(corrs)),
        }

    gd = gates_out_dir(args.out_variant, args.out_dir)
    npz_path = os.path.join(gd, "transfer_axis_scorers.npz")
    np.savez(npz_path, fit_variant=variant, dim=d, alpha=args.alpha, **payload)
    with open(os.path.join(gd, "transfer_axis_scorers.json"), "w") as f:
        json.dump(result, f, indent=1)
    _log(f"wrote {npz_path} (+ .json) — all axes passed the corr>={CORR_GATE} gate")
    return 0


# ---------------------------------------------------------------------------
# apply
# ---------------------------------------------------------------------------
def apply_(args) -> int:
    variant = args.variant
    gd = gates_out_dir(variant, args.out_dir)
    scorers_path = args.scorers or os.path.join(gd, "transfer_axis_scorers.npz")
    meta_path = os.path.splitext(scorers_path)[0] + ".json"
    z = np.load(scorers_path, allow_pickle=False)
    with open(meta_path) as f:
        meta = json.load(f)
    fit_variant = str(z["fit_variant"])
    fit_dim = int(z["dim"])
    # Family/dim guard: 7b-fit scorers only apply to the corrected 7b space. AIM shares
    # the 4096 width but is an UNRELATED space (D17 tag-collision note) — refuse.
    allowed = {"7b": ("7b_v2", "7b"), "vith16plus": ("vith16plus",), "vjepa2": ("vjepa2_v2", "vjepa2")}
    if variant not in allowed.get(fit_variant, ()):
        raise RuntimeError(
            f"scorers were fit on variant {fit_variant!r}; refusing to apply to "
            f"{variant!r} (same-dim-different-space, e.g. aim_v2, would be silent "
            f"nonsense — the G2 transfer route is within-family only)")
    emb, n, d = _mmap_for(variant, args.mmap)
    if d != fit_dim:
        raise RuntimeError(f"v2 mmap dim {d} != scorer dim {fit_dim}")
    for fam in ("mcca", "ica"):
        W = z[f"W_{fam}"].astype(np.float32)
        b = z[f"b_{fam}"].astype(np.float32)
        out = np.lib.format.open_memmap(
            os.path.join(gd, f"transfer_axis_scores_{fam}.npy"), mode="w+",
            dtype=np.float16, shape=(n, W.shape[1]))
        pos = 0
        while pos < n:
            X = np.asarray(emb[pos:pos + args.chunk], dtype=np.float32)
            out[pos:pos + args.chunk] = (X @ W + b).astype(np.float16)
            pos += args.chunk
            if (pos // args.chunk) % 20 == 0:
                _log(f"apply {fam}: {min(pos, n):,}/{n:,}")
        out.flush()
        _log(f"wrote {out.filename if hasattr(out, 'filename') else fam} ({n:,} x {W.shape[1]})")
    with open(os.path.join(gd, "transfer_axis_scores_meta.json"), "w") as f:
        json.dump({"applied_variant": variant, "n_rows": n, "dim": d,
                   "scorers": scorers_path,
                   "scorers_fingerprint": meta.get("inputs_fingerprint"),
                   "families": meta.get("families")}, f, indent=1)
    return 0


# ---------------------------------------------------------------------------
# selftest (synthetic, CPU, seconds)
# ---------------------------------------------------------------------------
def _selftest() -> int:
    import tempfile
    print("[selftest] transfer_axes.py")
    rng = np.random.default_rng(0)
    n, d, k = 6000, 48, 5
    X = rng.standard_normal((n, d)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    W_true = rng.standard_normal((d, k))
    b_true = rng.standard_normal(k)
    Y = (X @ W_true + b_true).astype(np.float32)
    rows = np.arange(n, dtype=np.int64)

    emb = X.astype(np.float16)
    XtX, XtY, fit_rows, val_rows, val_scores = _accumulate_family(
        emb, rows, Y, n, "selftest", chunk=1000)
    assert len(val_rows) == n // VAL_MOD, (len(val_rows), n)
    assert not np.isin(val_rows, fit_rows).any(), "val rows leaked into fit"
    W, b = _solve_ridge(XtX, XtY, alpha=1e-6)
    corrs = _validate_family(emb, W, b, val_rows, val_scores, "selftest", chunk=1000)
    assert (corrs >= CORR_GATE).all(), f"planted linear map should pass: {corrs}"

    # negative test: heavy-noise target must FAIL the gate
    Y_noisy = Y + 5.0 * rng.standard_normal(Y.shape).astype(np.float32)
    XtX2, XtY2, _, vr2, vs2 = _accumulate_family(emb, rows, Y_noisy, n, "selftest-noise",
                                                 chunk=1000)
    W2, b2 = _solve_ridge(XtX2, XtY2, alpha=1e-6)
    c2 = _validate_family(emb, W2, b2, vr2, vs2, "selftest-noise", chunk=1000)
    assert (c2 < CORR_GATE).any(), f"noisy target should fail the corr gate: {c2}"

    # streamed apply == direct matmul
    with tempfile.TemporaryDirectory() as td:
        out = np.lib.format.open_memmap(os.path.join(td, "s.npy"), mode="w+",
                                        dtype=np.float16, shape=(n, k))
        pos = 0
        while pos < n:
            xb = np.asarray(emb[pos:pos + 700], dtype=np.float32)
            out[pos:pos + 700] = (xb @ W.astype(np.float32) + b.astype(np.float32)
                                  ).astype(np.float16)
            pos += 700
        Xq = np.asarray(emb, dtype=np.float32)  # same fp16-quantized input the stream saw
        direct = Xq @ W.astype(np.float32) + b.astype(np.float32)
        diff = np.abs(np.asarray(out, dtype=np.float32) - direct).max()
        assert diff < 2e-3, f"streamed apply deviates from direct: max abs diff {diff}"

    # gates_out_dir must refuse the registered v1 dirs
    try:
        gates_out_dir("7b_v2", os.path.join(GRAPH_DIR, "outputs", "gates"))
        raise AssertionError("gates_out_dir accepted a v1 outputs dir")
    except RuntimeError:
        pass
    print("[selftest] transfer_axes.py OK")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fit", help="refit scorers on v1 (HEAVY: full mmap pass)")
    f.add_argument("--variant", default="7b", help="v1 variant the scorers are fit on")
    f.add_argument("--mmap", default=None)
    f.add_argument("--axis-scores", default=None, help=f"default {V1_AXIS_SCORES}")
    f.add_argument("--ica-scores", default=None, help=f"default {V1_ICA_SCORES}")
    f.add_argument("--ica-fit-sample", type=int, default=0,
                   help="fit ICA on a seeded row sample instead of full N (0 = full)")
    f.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    f.add_argument("--chunk", type=int, default=CHUNK_ROWS)
    f.add_argument("--out-variant", default="7b_v2",
                   help="v2 variant whose gates dir receives the persisted scorers")
    f.add_argument("--out-dir", default=None)
    f.set_defaults(func=fit)

    a = sub.add_parser("apply", help="apply persisted scorers to a v2 mmap (streamed)")
    a.add_argument("--variant", default="7b_v2")
    a.add_argument("--mmap", default=None)
    a.add_argument("--scorers", default=None)
    a.add_argument("--chunk", type=int, default=CHUNK_ROWS)
    a.add_argument("--out-dir", default=None)
    a.set_defaults(func=apply_)

    s = sub.add_parser("selftest")
    s.set_defaults(func=lambda args: _selftest())

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(_v, "6")
    raise SystemExit(main())
