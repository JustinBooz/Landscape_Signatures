"""s19x — EXPLORATORY h3-r7 extension of the s19 unit-geometry battery.

Purpose: a finer local-dimension surface for the webapp plate (r7 hexes are
~5.2 km2, 2.66 km pitch — 2.4x the linear resolution of the registered r6).

This is NOT part of the registered WS1 outputs: h3_r7 is not in the
pre-registered level list and the calibrated eligibility floor (n >= 4000)
excludes essentially all r7 hexes. This step therefore (a) uses an explicit
EXPLORATORY floor (default n >= 1000 — a rung of the pre-registered
rarefaction ladder, so matched-n metrics remain pre-registered instruments),
(b) writes to a SEPARATE artifact (ws1_unit_geometry_r7.parquet — the
registered ws1_unit_geometry.parquet is never touched), and (c) gates itself
on an IDENTITY CHECK: a sample of registered h3_r6 units is recomputed with
this code and must reproduce the registered full_pr_id (exact math, streamed
full-data covariance in the same global frame) and rank90_n1000 (tolerance —
subsample rng differs).

The map consumer (webapp/prepare_data.py) uses the MATCHED-n estimator
(rank90_n1000) across r6 and r7 so no finite-n bias seam exists between
dense (r7) and sparse (r6-fallback) regions.

GPU: the projection stream runs on CUDA (the s19 family is GPU-only per
project rule); S19X_CPU=1 permits CPU for smoke tests only.

Run:  conda baukultur_vpr;  python s19x_h3r7.py  [--floor 1000] [--smoke N]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import rigor  # noqa: E402
from s18_global_frame import frame_path  # noqa: E402
from s19_unit_geometry import eig_metrics, cov_of, load_prereg  # noqa: E402

logger = config.setup_logging("s19x_h3r7")

OUT_UNITS = os.path.join(config.OUTPUT_DIR, "ws1_unit_geometry_r7.parquet")
OUT_REPORT = os.path.join(config.OUTPUT_DIR, "ws1_s19x_r7_report.json")
LADDER_DEFAULT = [250, 500, 1000, 2000, 4000]


def torch_device():
    import torch
    if os.environ.get("S19X_CPU") == "1":
        logger.warning("S19X_CPU=1 — CPU path (smoke tests ONLY; production is GPU-only)")
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise RuntimeError("s19x requires CUDA (s19 family is GPU-only by project rule); "
                           "set S19X_CPU=1 only for smoke tests")
    return torch.device("cuda")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--floor", type=int, default=1000,
                    help="EXPLORATORY per-unit frame floor (a rung of the "
                         "pre-registered rarefaction ladder)")
    ap.add_argument("--gate-units", type=int, default=24,
                    help="registered h3_r6 units recomputed as the identity gate")
    ap.add_argument("--chunk", type=int, default=200_000)
    ap.add_argument("--smoke", type=int, default=0,
                    help="limit to N r7 units (smoke test)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if os.path.exists(OUT_UNITS) and os.path.exists(OUT_REPORT) and not args.force:
        logger.info("[CHECKPOINT] s19x outputs present — skip (--force to redo)")
        return

    import torch
    dev = torch_device()
    t0 = time.time()
    pre = load_prereg()
    tag = config.active_reduction_tag()
    if args.floor not in pre["rarefaction_ladder"]:
        raise ValueError(f"--floor {args.floor} is not a pre-registered ladder rung "
                         f"{pre['rarefaction_ladder']} — matched-n comparability requires it")
    ladder = [int(x) for x in pre["rarefaction_ladder"]]
    cap = int(pre["unit_sample_cap"])
    rng = np.random.default_rng(int(pre.get("seed", config.RANDOM_STATE)))

    fz = np.load(frame_path(tag))
    mean = fz["mean"].astype(np.float32)
    comps = fz["components"].astype(np.float32)          # (r, d)
    r = int(fz["r"]); c_G = int(pre.get("c_G", int(fz["c_G"])))
    logger.info(f"s19x | tag={tag} r={r} c_G={c_G} floor={args.floor} (EXPLORATORY; "
                f"registered floor is {pre['n_floor_min']}) device={dev}")

    units = pd.read_parquet(os.path.join(config.OUTPUT_DIR, "ws1_units.parquet"),
                            columns=["h3_r7", "h3_r6"])
    n = len(units)

    # ---- kept r7 units + identity-gate r6 units ------------------------------
    kept = {}                                            # (level, unit_str) -> row idx array
    vc7 = units["h3_r7"].value_counts(dropna=True)
    ok7 = vc7[vc7 >= args.floor]
    if args.smoke:
        ok7 = ok7.iloc[: args.smoke]
    gb7 = units.groupby("h3_r7", observed=True).indices
    for u in ok7.index:
        kept[("h3_r7", str(u))] = np.asarray(gb7[u])
    logger.info(f"  h3_r7: {len(ok7)}/{len(vc7)} units >= {args.floor}")

    reg = pd.read_parquet(os.path.join(config.OUTPUT_DIR, "ws1_unit_geometry.parquet"))
    reg6 = reg[reg.level == "h3_r6"].set_index("unit")
    gate_ids = list(pd.Index(reg6.index)[
        rng.choice(len(reg6), size=min(args.gate_units, len(reg6)), replace=False)])
    gb6 = units.groupby("h3_r6", observed=True).indices
    gb6 = {str(k): v for k, v in gb6.items()}            # uint64 vs str pitfall
    n_gate = 0
    for u in gate_ids:
        if u in gb6:
            kept[("h3_r6_gate", u)] = np.asarray(gb6[u])
            n_gate += 1
    logger.info(f"  identity gate: {n_gate} registered h3_r6 units")

    # ---- per-unit ladder samples (indices) -----------------------------------
    samples = {k: np.sort(rng.choice(idx, size=min(cap, len(idx)), replace=False))
               for k, idx in kept.items()}

    # ---- stream ALL rows once: project on GPU, accumulate exact covariances --
    emb = config.load_reduced(tag)
    comps_t = torch.from_numpy(comps).to(dev)
    mean_t = torch.from_numpy(mean).to(dev)
    acc = {k: [np.zeros(r, np.float64), np.zeros((r, r), np.float64), 0] for k in kept}
    code7, cats7 = pd.factorize(units["h3_r7"], use_na_sentinel=True)
    code6, cats6 = pd.factorize(units["h3_r6"], use_na_sentinel=True)
    look7 = {i: ("h3_r7", str(c)) for i, c in enumerate(cats7) if ("h3_r7", str(c)) in kept}
    look6 = {i: ("h3_r6_gate", str(c)) for i, c in enumerate(cats6)
             if ("h3_r6_gate", str(c)) in kept}
    # sampled-row projections gathered in the same stream (no second pass)
    all_rows = np.unique(np.concatenate(list(samples.values())))
    pos = pd.Series(np.arange(len(all_rows)), index=all_rows)
    Zs = np.empty((len(all_rows), r), np.float32)
    logger.info(f"  streaming {n:,} rows (gathering {len(all_rows):,} sampled projections)")
    for s in range(0, n, args.chunk):
        e = min(s + args.chunk, n)
        X = torch.from_numpy(np.asarray(emb[s:e], dtype=np.float32)).to(dev)
        Z = ((X - mean_t) @ comps_t.T).cpu().numpy()
        del X
        in_chunk = all_rows[(all_rows >= s) & (all_rows < e)]
        if len(in_chunk):
            Zs[pos.reindex(in_chunk).to_numpy()] = Z[in_chunk - s]
        Z64 = Z.astype(np.float64)
        for codes, look in ((code7[s:e], look7), (code6[s:e], look6)):
            for code in np.unique(codes):
                if code < 0 or code not in look:
                    continue
                m = codes == code
                Zg = Z64[m]
                a = acc[look[code]]
                a[0] += Zg.sum(0); a[1] += Zg.T @ Zg; a[2] += len(Zg)
        if (s // args.chunk) % 5 == 0:
            logger.info(f"    {e:,}/{n:,} ({time.time()-t0:.0f}s)")

    # ---- per-unit metrics (identical recipe to s19) ---------------------------
    G_idx = np.arange(c_G); R_idx = np.arange(c_G, r)
    rows_out, gate_rows = [], []
    for key, (s1, S, cnt) in acc.items():
        lv, u = key
        mu = s1 / cnt
        cov = S / cnt - np.outer(mu, mu)
        met, w = eig_metrics(cov, prefix="full_")
        var_tot = float(w.sum())
        dG = float(np.trace(cov[np.ix_(G_idx, G_idx)]))
        met_res, _ = eig_metrics(cov[np.ix_(R_idx, R_idx)], prefix="resid_")
        row = {"level": "h3_r7" if lv == "h3_r7" else "h3_r6",
               "unit": u, "n": int(cnt),
               "var_G_frac": dG / max(var_tot, 1e-12), **met, **met_res}
        Zu = Zs[pos.reindex(samples[key]).to_numpy()]
        for npr in ladder:
            if npr > len(Zu):
                row[f"twonn_n{npr}"] = np.nan
                row[f"rank90_n{npr}"] = np.nan
                continue
            sub = Zu[rng.choice(len(Zu), npr, replace=False)]
            row[f"twonn_n{npr}"] = float(rigor.twonn_intrinsic_dimension(
                sub[: min(npr, 1000)], seed=0))
            m90, _ = eig_metrics(cov_of(sub))
            row[f"rank90_n{npr}"] = m90["rank90"]
        if np.isfinite(row.get("twonn_n1000", np.nan)) and \
           np.isfinite(row.get("rank90_n1000", np.nan)):
            row["curvature_gap_n1000"] = row["rank90_n1000"] - row["twonn_n1000"]
        (gate_rows if lv == "h3_r6_gate" else rows_out).append(row)

    # ---- identity gate ---------------------------------------------------------
    gate = {"n_gate": len(gate_rows)}
    if gate_rows:
        gdf = pd.DataFrame(gate_rows).set_index("unit")
        joined = gdf.join(reg6, rsuffix="_reg").dropna(subset=["full_pr_id_reg"])
        d_pr = (joined["full_pr_id"] - joined["full_pr_id_reg"]).abs()
        r90 = joined[["rank90_n1000", "rank90_n1000_reg"]].dropna()
        d_90 = (r90["rank90_n1000"] - r90["rank90_n1000_reg"]).abs()
        c_90 = float(np.corrcoef(r90.iloc[:, 0], r90.iloc[:, 1])[0, 1]) if len(r90) > 3 else np.nan
        gate.update({"full_pr_id_max_absdiff": float(d_pr.max()),
                     "rank90_n1000_mean_absdiff": float(d_90.mean()),
                     "rank90_n1000_corr": c_90})
        logger.info(f"  identity gate: |dPR|max={d_pr.max():.4f} "
                    f"|d rank90_n1000|mean={d_90.mean():.2f} corr={c_90:.3f}")
        if d_pr.max() > 0.5:
            raise RuntimeError(f"IDENTITY GATE FAILED: full_pr_id deviates from the "
                               f"registered values (max |d|={d_pr.max():.3f}) — the "
                               f"frame/stream does not reproduce s19; artifact NOT written")
        if np.isfinite(c_90) and c_90 < 0.85:
            raise RuntimeError(f"IDENTITY GATE FAILED: rank90_n1000 corr {c_90:.3f} < 0.85")

    udf = pd.DataFrame(rows_out)
    udf.to_parquet(OUT_UNITS + ".tmp", index=False)
    os.replace(OUT_UNITS + ".tmp", OUT_UNITS)
    json.dump({"exploratory": True, "level": "h3_r7", "floor": args.floor,
               "registered_floor": int(pre["n_floor_min"]),
               "note": "NOT a registered WS1 output; matched-n metrics "
                       "(rarefaction ladder) are the comparable instruments",
               "n_units": len(udf), "identity_gate": gate,
               "runtime_s": round(time.time() - t0, 1)},
              open(OUT_REPORT, "w"), indent=1)
    logger.info(f"wrote {OUT_UNITS} ({len(udf)} units) + report — "
                f"{time.time()-t0:.0f}s total")


if __name__ == "__main__":
    main()
