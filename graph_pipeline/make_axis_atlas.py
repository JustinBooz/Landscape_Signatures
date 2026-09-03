"""
Axis atlas — naming the shared low-D landscape axes (axis_naming_spec.md,
registered 2026-06-07).
=========================================================================
Unsupervised cross-model basis: per-backbone top-128 whitened PCA (covariance
estimated on a seeded 2M-row subsample of the 7.1M confident aligned rows —
500x oversampled for D<=4096; implementation detail noted in the spec), then
MAXVAR multi-set CCA over the three whitened representations (eigenvectors of
the 384x384 cross-correlation block matrix). Top A=16 axes, ordered by
cross-model agreement. Covariates enter ONLY in the interpretation pass.

Outputs (current-state): outputs/axis_atlas/
  axes.md, axes.json, axis_scores.parquet (7.1M x 16 consensus scores),
  maps/axis_<a>.png, maps/agreement_spectrum.png
CPU-only, niced by the caller; ~30-50 min (IO-dominated by the 58 GB 7b mmap).
"""
from __future__ import annotations

import os
import sys
import json
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import config          # noqa: E402
import interp_common   # noqa: E402

# Generation-scoped routing (WSF B21): anchor dir + trio from interp_common —
# NEVER the hardcoded v1 dirs (a v2 run would otherwise silently reuse v1 rows
# AND destructively overwrite the registered outputs/axis_atlas). NB the v2
# trio includes aim_v2, the one-directional control (D17): its presence in the
# MCCA basis is fine (basis, not verdict), but per-axis agreement vs AIM must
# be read as falsifier-only in any report. v2 axes are NEW axes — never run
# check_axis_identity / port v1 names onto them (WSF B25).
interp_common.require_anchor_variant("make_axis_atlas")
OUT7 = interp_common.anchor_dir()            # anchor backbone dir (7b / 7b_v2)
ATLAS = interp_common.assert_v2_write_dir(
    os.path.join(OUT7, "axis_atlas"), "axis_atlas") \
    if interp_common.is_v2() else os.path.join(OUT7, "axis_atlas")
MAPS = os.path.join(ATLAS, "maps")
# (name, out_dir, tag, dim) — v1: 7b/vith16plus/vjepa2; v2: 7b_v2/aim_v2/vjepa2_v2.
# v2 tag collision (7b_v2 and aim_v2 are both native4096) is disambiguated by
# the variant NAME everywhere below, never by tag.
BACKBONES = tuple((v, d, tag, dim)
                  for v, d, tag, dim, _one in interp_common.variant_trio())
ANCHOR = BACKBONES[0][0]
DPRIME = 128          # per-backbone whitened rank (registered)
N_AXES = 32           # retained shared axes (expanded 16->32, 2026-07-02; axes 1-16
                      # reproduce the registered v1 axes exactly — gated by
                      # check_axis_identity.py before anything consumes the new atlas)
COV_SAMPLE = 2_000_000
CORR_SAMPLE = 1_000_000
N_EXTREME = 24
CHUNK = 100_000
SEED = 0


def log(m):
    print(f"[axes] {m}", flush=True)


def mmap_of(odir, tag, d):
    # s02 contract: embeddings_normed.mmap float16 (N, d); N/dim/dtype from the
    # shape sidecar (a hardcoded N would prefix-read a bigger mmap SILENTLY)
    n, d_side, dt = interp_common.n_rows_dim(odir)
    assert d_side == d, f"{odir}: sidecar dim {d_side} != trio dim {d}"
    return np.memmap(os.path.join(odir, "embeddings_normed.mmap"),
                     dtype=dt, mode="r", shape=(n, d))


def aligned_rows():
    """{variant: row-index array} via the GENERATION rowmap (interp_common:
    v2 = exact image_uid join through CROSS_VARIANT_ALIGNMENT, v1 = the
    registered image_id-merge behavior, byte-identical)."""
    rows = interp_common.aligned_rows()
    log(f"aligned confident rows: {len(rows[ANCHOR]):,} "
        f"(rowmap {interp_common.alignment_path()})")
    return rows


def whitened_basis(mm, rows_sub, d):
    """Streamed mean+covariance on the subsample -> top-DPRIME whitened basis."""
    mu = np.zeros(d, np.float64)
    C = np.zeros((d, d), np.float64)
    n = len(rows_sub)
    for s in range(0, n, CHUNK):
        X = np.asarray(mm[rows_sub[s:s + CHUNK]], np.float32)
        mu += X.sum(0)
        C += np.dot(X.T, X).astype(np.float64)
    mu /= n
    C = C / n - np.outer(mu, mu)
    w, V = np.linalg.eigh(C)
    idx = np.argsort(w)[::-1][:DPRIME]
    w = np.maximum(w[idx], 1e-10)
    W = V[:, idx] / np.sqrt(w)            # (d, DPRIME) whitening projector
    var_frac = float(w.sum() / np.maximum(np.trace(C), 1e-12))
    return W.astype(np.float32), mu.astype(np.float32), var_frac


def mcca(mms, rows, rows_sub_ix, bases):
    """Cross-correlation block matrix on the subsample -> MAXVAR axes."""
    names = [b[0] for b in BACKBONES]
    Z = {}
    for (name, odir, tag, d), (W, mu, _) in zip(BACKBONES, bases):
        rs = rows[name][rows_sub_ix]
        order = np.argsort(rs)
        out = np.empty((len(rs), DPRIME), np.float32)
        for s in range(0, len(rs), CHUNK):
            sel = order[s:s + CHUNK]
            X = np.asarray(mms[name][rs[sel]], np.float32) - mu
            out[sel] = X @ W
        Z[name] = out
    n = len(rows_sub_ix)
    R = np.zeros((3 * DPRIME, 3 * DPRIME), np.float64)
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            blk = (Z[a].T @ Z[b]).astype(np.float64) / n
            R[i * DPRIME:(i + 1) * DPRIME, j * DPRIME:(j + 1) * DPRIME] = blk
    w, U = np.linalg.eigh(R)
    idx = np.argsort(w)[::-1][:N_AXES]
    lam = w[idx]                                  # in [~0, 3]
    U = U[:, idx]
    blocks = [U[i * DPRIME:(i + 1) * DPRIME] for i in range(3)]
    bn = [np.linalg.norm(b, axis=0) for b in blocks]          # (N_AXES,)
    Vs = [b / np.maximum(nb, 1e-12) for b, nb in zip(blocks, bn)]
    # measured pairwise correlations per axis on the subsample
    S = [Z[nm] @ Vs[i] for i, nm in enumerate(names)]
    S = [(s - s.mean(0)) / np.maximum(s.std(0), 1e-12) for s in S]
    pair_corr = {}
    for i in range(3):
        for j in range(i + 1, 3):
            pair_corr[f"{names[i]}~{names[j]}"] = [
                round(float((S[i][:, a] * S[j][:, a]).mean()), 4)
                for a in range(N_AXES)]
    agree = [round(float((lam[a] - 1.0) / 2.0), 4) for a in range(N_AXES)]
    log("axis agreement (mean cross-model corr proxy): "
        + " ".join(f"{a:.2f}" for a in agree))
    return Vs, lam, agree, pair_corr, [b.tolist() for b in bn]


def consensus_scores(mms, rows, bases, Vs):
    """Full-row per-backbone scores -> z-scored mean (consensus)."""
    n = len(rows[ANCHOR])
    cons = np.zeros((n, N_AXES), np.float32)
    for (name, odir, tag, d), (W, mu, _), V in zip(BACKBONES, bases, Vs):
        U = (W @ V).astype(np.float32)            # (d, N_AXES)
        rs = rows[name]
        order = np.argsort(rs)
        s_all = np.empty((n, N_AXES), np.float32)
        for s in range(0, n, CHUNK):
            sel = order[s:s + CHUNK]
            X = np.asarray(mms[name][rs[sel]], np.float32) - mu
            s_all[sel] = X @ U
        s_all -= s_all.mean(0)
        s_all /= np.maximum(s_all.std(0), 1e-12)
        cons += s_all
        log(f"scores done: {name}")
    cons /= float(len(BACKBONES))
    cons -= cons.mean(0)
    cons /= np.maximum(cons.std(0), 1e-12)
    return cons


def interpret(cons, rows, rng):
    """Covariate correlations, STL/cluster profiles, nuisance checks."""
    from scipy.stats import spearmanr
    n = cons.shape[0]
    samp = np.sort(rng.choice(n, min(CORR_SAMPLE, n), replace=False))
    r7 = rows[ANCHOR]      # anchor-frame row indices
    man = pd.read_parquet(os.path.join(OUT7, "manifest.parquet"),
                          columns=["lv95_easting", "lv95_northing",
                                   "embedding_norm", "source_dataset",
                                   "image_type"])
    covs = {"lv95_E": man.lv95_easting.to_numpy(np.float64)[r7],
            "lv95_N": man.lv95_northing.to_numpy(np.float64)[r7],
            "embedding_norm": man.embedding_norm.to_numpy(np.float64)[r7]}
    lp = os.path.join(OUT7, "labes", "labes_enriched.parquet")
    if os.path.exists(lp):
        lab = pd.read_parquet(lp)
        num = lab.select_dtypes(include=[np.number])
        for c in num.columns[:40]:
            covs[f"labes:{c}"] = num[c].to_numpy(np.float64)[r7]
    gp = os.path.join(OUT7, "geodata_enriched.parquet")
    if os.path.exists(gp):
        import pyarrow.parquet as pq
        gcols = [c for c in pq.ParquetFile(gp).schema.names
                 if any(k in c.lower() for k in ("dist", "elev", "height"))][:10]
        if gcols:
            geo = pd.read_parquet(gp, columns=gcols)
            for c in gcols:
                v = geo[c]
                if np.issubdtype(v.dtype, np.number):
                    covs[f"geo:{c}"] = v.to_numpy(np.float64)[r7]
    log(f"interpretation covariates: {len(covs)}")
    axes_interp = []
    for a in range(N_AXES):
        sc = cons[samp, a]
        rho = {}
        for k, v in covs.items():
            vv = v[samp]
            m = np.isfinite(vv) & np.isfinite(sc)
            if m.sum() > 1000:
                rho[k] = float(spearmanr(sc[m], vv[m]).statistic)
        top = sorted(rho.items(), key=lambda kv: -abs(kv[1]))[:12]
        axes_interp.append({"rho_top": top, "rho_all": rho})
    # sign convention: strongest correlate positive
    for a, ai in enumerate(axes_interp):
        if ai["rho_top"] and ai["rho_top"][0][1] < 0:
            cons[:, a] *= -1
            ai["rho_top"] = [(k, -v) for k, v in ai["rho_top"]]
            ai["rho_all"] = {k: -v for k, v in ai["rho_all"].items()}
            ai["flipped"] = True
    # nuisance correlation ratio (eta^2) on the sample
    for f in ("source_dataset", "image_type"):
        vals = man[f].astype("string").fillna("NA").to_numpy(str)[r7][samp]
        codes = pd.factorize(vals)[0]
        for a, ai in enumerate(axes_interp):
            sc = cons[samp, a]
            gm = pd.Series(sc).groupby(codes).agg(["mean", "size"])
            eta2 = float((gm["size"] * (gm["mean"] - sc.mean()) ** 2).sum()
                         / max((sc.var() * len(sc)), 1e-12))
            ai.setdefault("nuisance_eta2", {})[f] = round(eta2, 4)
    # STL per-type means
    sp = os.path.join(OUT7, "stl_point_validation.parquet")
    if os.path.exists(sp):
        import pyarrow.parquet as pq
        names = pq.ParquetFile(sp).schema.names
        tcol = next((c for c in names
                     if "typ" in c.lower() and "name" in c.lower()), None)
        if tcol:
            t = pd.read_parquet(sp, columns=[tcol])[tcol] \
                .astype("string").fillna("NA").to_numpy(str)
            if len(t) >= r7.max() + 1:
                tv = t[r7][samp]
                for a, ai in enumerate(axes_interp):
                    mt = pd.Series(cons[samp, a]).groupby(tv).mean()
                    mt = mt.sort_values()
                    ai["stl_low"] = [(k, round(float(v), 2))
                                     for k, v in mt.head(3).items()]
                    ai["stl_high"] = [(k, round(float(v), 2))
                                      for k, v in mt.tail(3).items()]
    # reference-Leiden community means (links to the persistence atlas)
    labp = interp_common.leiden_ref_path(OUT7, BACKBONES[0][2])
    if os.path.exists(labp):
        cl = np.load(labp)[r7][samp]
        for a, ai in enumerate(axes_interp):
            cm = pd.Series(cons[samp, a]).groupby(cl).mean().sort_values()
            ai["cluster_low"] = [(int(k), round(float(v), 2))
                                 for k, v in cm.head(3).items()]
            ai["cluster_high"] = [(int(k), round(float(v), 2))
                                  for k, v in cm.tail(3).items()]
    # extremes (visual definition)
    E = covs["lv95_E"]; N = covs["lv95_N"]
    for a, ai in enumerate(axes_interp):
        o = np.argsort(cons[:, a])
        ai["extreme_low"] = [{"global_index_7b": int(r7[i]),
                              "E": int(E[i]), "N": int(N[i]),
                              "score": round(float(cons[i, a]), 2)}
                             for i in o[:N_EXTREME]]
        ai["extreme_high"] = [{"global_index_7b": int(r7[i]),
                               "E": int(E[i]), "N": int(N[i]),
                               "score": round(float(cons[i, a]), 2)}
                              for i in o[-N_EXTREME:][::-1]]
    return axes_interp, E, N


def draw(cons, E, N, agree, lam, rng):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(MAPS, exist_ok=True)
    n = cons.shape[0]
    s = rng.choice(n, min(250_000, n), replace=False)
    for a in range(N_AXES):
        fig, ax = plt.subplots(figsize=(7, 4.6))
        sc = ax.scatter(E[s], N[s], c=cons[s, a], s=0.4, alpha=0.5,
                        cmap="RdYlBu_r", vmin=-2.5, vmax=2.5)
        ax.set_aspect("equal")
        ax.set_title(f"axis {a + 1} (agreement {agree[a]:.2f})")
        fig.colorbar(sc, ax=ax, shrink=0.7)
        fig.savefig(os.path.join(MAPS, f"axis_{a + 1:02d}.png"), dpi=150,
                    bbox_inches="tight")
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(range(1, len(lam) + 1), (np.array(lam) - 1) / 2, "o-")
    ax.set_xlabel("axis"); ax.set_ylabel("cross-model agreement")
    ax.set_title("shared-axis agreement spectrum")
    fig.savefig(os.path.join(MAPS, "agreement_spectrum.png"), dpi=150,
                bbox_inches="tight")
    plt.close(fig)
    log("maps written")


def write_outputs(cons, rows, agree, lam, pair_corr, block_norms,
                  axes_interp, var_fracs):
    os.makedirs(ATLAS, exist_ok=True)
    df = pd.DataFrame(cons, columns=[f"axis_{a + 1:02d}"
                                     for a in range(N_AXES)])
    # column name stays "global_index_7b" in BOTH generations (= the anchor
    # gid frame; every downstream consumer keys on it) — generation is
    # disambiguated by the OUTPUT dir, never by the column name.
    df.insert(0, "global_index_7b", rows[ANCHOR])
    df.to_parquet(os.path.join(ATLAS, "axis_scores.parquet"), index=False)
    rec = {"spec": "axis_naming_spec.md", "d_prime": DPRIME,
           "n_axes": N_AXES, "cov_sample": COV_SAMPLE,
           "whitened_var_fraction": var_fracs,
           "eigenvalues": [round(float(x), 4) for x in lam],
           "agreement": agree, "pairwise_corr_per_axis": pair_corr,
           "block_norms": block_norms, "axes": axes_interp}
    json.dump(rec, open(os.path.join(ATLAS, "axes.json"), "w"), indent=2,
              default=str)
    md = ["# Axis atlas — the shared low-D landscape axes", "",
          "Basis: MAXVAR multi-set CCA over the three backbones' whitened "
          f"top-{DPRIME} subspaces on the aligned rows (axis_naming_spec.md). "
          "Axes ordered by cross-model agreement; names are interpretive "
          "labels — the correlate tables are the citable record.", ""]
    for a, ai in enumerate(axes_interp):
        pc = {k: v[a] for k, v in pair_corr.items()}
        md += [f"## Axis {a + 1} — name: _(to assign)_",
               f"- cross-model agreement: **{agree[a]:.2f}** "
               f"(pairwise: " + ", ".join(f"{k}={v:.2f}"
                                          for k, v in pc.items()) + ")",
               "- top correlates (Spearman): "
               + ", ".join(f"{k} {v:+.2f}" for k, v in ai["rho_top"][:8]),
               f"- nuisance eta2: {ai.get('nuisance_eta2')}"]
        if "stl_high" in ai:
            md += [f"- STL high: {ai['stl_high']} | low: {ai['stl_low']}"]
        if "cluster_high" in ai:
            md += [f"- communities high: {ai['cluster_high']} | "
                   f"low: {ai['cluster_low']}"]
        md += [f"- extremes: maps/axis_{a + 1:02d}.png; "
               f"high e.g. {[e['global_index_7b'] for e in ai['extreme_high'][:5]]}; "
               f"low e.g. {[e['global_index_7b'] for e in ai['extreme_low'][:5]]}",
               ""]
    with open(os.path.join(ATLAS, "axes.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    log(f"atlas written: {ATLAS}")


def main():
    rng = np.random.default_rng(SEED)
    rows = aligned_rows()
    n = len(rows[ANCHOR])
    sub_ix = np.sort(rng.choice(n, min(COV_SAMPLE, n), replace=False))
    mms, bases, var_fracs = {}, [], {}
    for name, odir, tag, d in BACKBONES:
        mms[name] = mmap_of(odir, tag, d)
        log(f"covariance pass: {name} ({d}D, {len(sub_ix):,} rows)")
        W, mu, vf = whitened_basis(mms[name], np.sort(rows[name][sub_ix]), d)
        bases.append((W, mu, vf))
        var_fracs[name] = round(vf, 4)
        log(f"  whitened top-{DPRIME} captures {vf:.3f} of variance")
    Vs, lam, agree, pair_corr, block_norms = mcca(mms, rows, sub_ix, bases)
    # Persist the per-backbone axis PROJECTOR (W@V: d->N_AXES) + mean, so the VLM
    # patch-grounding (vlm_characterization_spec.md Mechanism B) can project
    # DINOv3 patch tokens onto each axis direction without recomputing the basis.
    os.makedirs(ATLAS, exist_ok=True)
    proj = {}
    for (name, odir, tag, d), (W, mu, vf), V in zip(BACKBONES, bases, Vs):
        proj[f"{name}_projector"] = (W @ V).astype(np.float32)   # (d, N_AXES) named axes
        proj[f"{name}_W"] = W.astype(np.float32)                 # (d, DPRIME) full whitened
        # cross-model subspace — Stage-B signal B (per-patch shared-structure energy)
        proj[f"{name}_mu"] = mu.astype(np.float32)
    proj["DPRIME"] = np.int32(DPRIME)
    proj["N_AXES"] = np.int32(N_AXES)
    np.savez(os.path.join(ATLAS, "axis_projectors.npz"), **proj)
    log(f"saved axis_projectors.npz (per-backbone W@V[d,{N_AXES}] + W[d,{DPRIME}] + mu)")
    if "--projectors-only" in sys.argv:
        # Fast path: the 16 axes + axis_scores.parquet are already delivered and
        # depend only on the (unchanged) native subspaces — re-running them is
        # wasted 7.1M-row work. The projector (W@V) is the one artifact the VLM
        # patch-grounding needs that the original run predates. Emit it and stop,
        # skipping the full-data scoring + profiles + maps.
        log("--projectors-only: skipping full-data scoring/profiles/maps")
        return
    cons = consensus_scores(mms, rows, bases, Vs)
    axes_interp, E, N = interpret(cons, rows, rng)
    draw(cons, E, N, agree, lam, rng)
    write_outputs(cons, rows, agree, lam, pair_corr, block_norms,
                  axes_interp, var_fracs)


if __name__ == "__main__":
    main()
