"""Build the `axes32` reduction-tag representation for the T1 drowning test:
the 32-axis SIGNAL-subspace coordinates for all 7,215,142 rows.

SOURCE OF TRUTH = the registered `axis_atlas/axis_scores.parquet` (7,121,998
rows) — the exact coordinates every consumer (rasters, atlas, signature plate)
uses. The npz projectors alone do NOT reproduce it: 16/32 axes carry the
atlas orientation flips and the projector vintage differs (per-axis corr
0.94-0.99 — measured 2026-07-08), so raw (e-mu)@P was REJECTED by the
identity gate. The ~93k unscored rows (1.3%) are filled with a per-axis
sign/scale/offset-aligned projection — never with means, which would
manufacture a fake cluster at the origin.

Writes outputs/reduced_axes32.mmap + reduced_axes32_shape.json (+ _meta.json
with the fill provenance). Identity-gated: scored rows must equal the parquet.
CPU-only. Artifact-gated."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import interp_common  # noqa: E402

OUT = config.OUTPUT_DIR
MMP = os.path.join(OUT, "reduced_axes32.mmap")
SHP = os.path.join(OUT, "reduced_axes32_shape.json")
META = os.path.join(OUT, "reduced_axes32_meta.json")
# N/D from the shape sidecar — never hardcoded (WSF B21: a fixed 7_215_142
# would silently mis-place scores on a 13.8M v2 corpus)
N, D, _DT = interp_common.n_rows_dim(OUT)
A = 32


def main():
    if os.path.exists(MMP) and os.path.exists(SHP):
        print("[axes32] representation present — skip")
        return
    import pyarrow.parquet as pq
    t = pq.read_table(os.path.join(OUT, "axis_atlas", "axis_scores.parquet"))
    gi = np.asarray(t.column("global_index_7b"), np.int64)
    ok = (gi >= 0) & (gi < N)
    om = np.memmap(MMP + ".tmp", dtype=np.float32, mode="w+", shape=(N, A))
    scored = np.zeros(N, bool)
    scored[gi[ok]] = True
    for j in range(A):
        col = np.asarray(t.column(f"axis_{j+1:02d}"), np.float32)[ok]
        om[:, j][gi[ok]] = col
    n_missing = int(N - scored.sum())
    print(f"[axes32] registered scores placed: {int(scored.sum()):,} rows "
          f"({n_missing:,} to fill by aligned projection)")

    # per-axis alignment reg ~ a*proj + b, fitted on a scored sample
    z = np.load(os.path.join(OUT, "axis_atlas", "axis_projectors.npz"))
    mu, P = z["7b_mu"].astype(np.float32), z["7b_projector"].astype(np.float32)
    emb = np.memmap(os.path.join(OUT, "embeddings_normed.mmap"),
                    dtype=np.float16, mode="r", shape=(N, D))
    rng = np.random.default_rng(0)
    samp = np.sort(rng.choice(np.flatnonzero(scored), 60_000, replace=False))
    Xs = np.asarray(emb[samp], np.float32)
    proj_s = (Xs - mu) @ P
    reg_s = np.stack([om[:, j][samp] for j in range(A)], 1)
    ab = np.empty((A, 2), np.float32)
    corr = np.empty(A, np.float32)
    for j in range(A):
        a, b = np.polyfit(proj_s[:, j].astype(np.float64),
                          reg_s[:, j].astype(np.float64), 1)
        ab[j] = (a, b)
        corr[j] = np.corrcoef(proj_s[:, j], reg_s[:, j])[0, 1]
    print(f"[axes32] fill alignment: |corr| min {np.abs(corr).min():.3f} "
          f"median {np.median(np.abs(corr)):.3f} · flips {(ab[:, 0] < 0).sum()}/32")

    miss = np.flatnonzero(~scored)
    CH = 100_000
    for s in range(0, len(miss), CH):
        rows = miss[s:s + CH]
        Xm = np.asarray(emb[rows], np.float32)
        om[rows] = ((Xm - mu) @ P) * ab[:, 0] + ab[:, 1]
    om.flush()

    # identity gate: scored rows must equal the parquet verbatim
    chk = np.sort(rng.choice(np.flatnonzero(scored), 5_000, replace=False))
    pos = pd_index = {int(g): i for i, g in enumerate(gi[ok])}
    regchk = np.stack([np.asarray(t.column(f"axis_{j+1:02d}"), np.float32)[ok]
                       for j in range(A)], 1)
    idx = np.array([pd_index[int(r)] for r in chk])
    dmax = float(np.abs(np.stack([om[r] for r in chk]) - regchk[idx]).max())
    print(f"[axes32] identity gate (scored rows vs parquet): max|d| = {dmax:.8f}")
    if dmax > 1e-5:
        os.remove(MMP + ".tmp")
        raise RuntimeError(f"axes32 IDENTITY GATE FAILED (max|d|={dmax})")
    del om
    os.replace(MMP + ".tmp", MMP)
    json.dump({"shape": [N, A], "dtype": "float32"}, open(SHP, "w"))
    json.dump({"source": "axis_atlas/axis_scores.parquet (registered scores, verbatim)",
               "n_scored": int(scored.sum()), "n_filled": n_missing,
               "fill": "per-axis sign/scale/offset-aligned (e-mu)@projector "
                       "(npz vintage differs from the parquet: per-axis |corr| "
                       f"{np.abs(corr).min():.3f}-{np.abs(corr).max():.3f}, "
                       "16/32 orientation flips)",
               "identity_gate_max_abs_diff": dmax},
              open(META, "w"), indent=1)
    print(f"[axes32] wrote {MMP} + shape/meta json")


if __name__ == "__main__":
    main()
