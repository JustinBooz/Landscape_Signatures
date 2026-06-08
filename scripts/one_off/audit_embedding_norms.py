"""
Raw-norm audit (norm_audit_spec.md Component A, implemented 2026-06-07).
=========================================================================
Read-only diagnostics of the radial degree of freedom that s02's L2
normalization discards. Per variant (LANDSCAPE_VARIANT), CPU-only,
checkpointed (outputs*/raw_norm_audit.json exists => skip; --force).

A0 provenance gate: recompute fp32 norms from 50 sampled .pt shards and match
   the manifest `embedding_norm` by (embedding_file, row_index_in_file);
   require >=99.9% agreement at atol 1e-2 (fp16 storage).
A1 distribution: mean/sd/CV/quantiles/log-histogram + zero/low-norm fractions.
A2 norm vs nuisance: per-value median norm + AMI(norm_decile, field), 1M sample.
A3 norm vs clustering: per-cluster median/IQR; decile enrichment + BH-FDR;
   AMI(cluster, norm_decile); top/bottom-10 clusters by median norm.
A4 norm vs landscape signal (if-present): Spearman vs s15 localizability and
   s16 gradient rasters' per-image columns; per-STL-type medians.
A5 radial ID: >=100k rows from whole shards; Levina-Bickel (gated) + TwoNN
   (upper indication) on raw fp32 vs row-normalized; report deltaID.
Decision rules D1-D4 evaluated and recorded (pre-registered in the spec).

Usage:
    LANDSCAPE_VARIANT=vjepa2 conda run -n baukultur_vpr \
        python scripts/one_off/audit_embedding_norms.py [--force]
"""
from __future__ import annotations

import os
import sys
import json
import glob
import argparse
import numpy as np
import pandas as pd

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                    "graph_pipeline")
sys.path.insert(0, os.path.abspath(BASE))
import config            # noqa: E402
import rigor             # noqa: E402

ATOL = 1e-2
A0_SHARDS = 50
A0_MIN_AGREE = 0.999
A5_MIN_ROWS = 100_000
AMI_SAMPLE = 1_000_000


def log(m):
    print(f"[norm-audit] {m}", flush=True)


def load_manifest():
    cols = ["embedding_norm", "is_zero_vector", "is_low_norm",
            "embedding_file", "row_index_in_file"]
    import pyarrow.parquet as pq
    avail = set(pq.ParquetFile(config.manifest_path()).schema.names)
    use = [c for c in cols if c in avail]
    nui = [c for c in config.NUISANCE_FIELDS if c in avail]
    return pd.read_parquet(config.manifest_path(), columns=use + nui), nui


def a0_provenance(man, rng):
    import torch
    files = man["embedding_file"].unique()
    pick = rng.choice(files, min(A0_SHARDS, len(files)), replace=False)
    by_file = man[man.embedding_file.isin(pick)].groupby("embedding_file")
    n_ok = n_tot = 0
    for f, g in by_file:
        path = os.path.join(config.PT_DIR, os.path.basename(str(f)))
        if not os.path.exists(path):
            cand = glob.glob(os.path.join(config.PT_DIR, "**",
                                          os.path.basename(str(f))),
                             recursive=True)
            if not cand:
                log(f"A0: shard not found, skipped: {f}")
                continue
            path = cand[0]
        d = torch.load(path, map_location="cpu", weights_only=False)
        emb = d["embeddings"].float().numpy()
        norms = np.linalg.norm(emb, axis=1)
        ri = g.row_index_in_file.to_numpy(int)
        ok = ri < len(norms)
        n_tot += int(ok.sum())
        n_ok += int((np.abs(norms[ri[ok]]
                            - g.embedding_norm.to_numpy()[ok]) <= ATOL).sum())
        del d, emb
    agree = n_ok / max(n_tot, 1)
    log(f"A0: provenance agreement {agree:.5f} over {n_tot:,} rows "
        f"({len(pick)} shards)")
    return {"n_rows": int(n_tot), "n_shards": int(len(pick)),
            "agreement": agree, "pass": bool(agree >= A0_MIN_AGREE)}


def a1_distribution(man):
    en = man.embedding_norm.to_numpy(np.float64)
    zero = man.is_zero_vector.fillna(False).to_numpy(bool) \
        if "is_zero_vector" in man else (en == 0)
    low = man.is_low_norm.fillna(False).to_numpy(bool) \
        if "is_low_norm" in man else (en < 0.1)
    nz = en[~zero & (en > 0)]
    qs = [0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999]
    hist, edges = np.histogram(np.log10(nz), bins=64)
    cv = float(nz.std() / nz.mean())
    return {"n_nonzero": int(nz.size), "mean": float(nz.mean()),
            "sd": float(nz.std()), "cv": cv,
            "quantiles": {str(q): float(np.quantile(nz, q)) for q in qs},
            "frac_zero": float(zero.mean()), "frac_low_norm": float(low.mean()),
            "frac_low_and_zero": float((zero & low).mean()),
            "log10_hist": {"counts": hist.tolist(),
                           "edges": [round(float(e), 4) for e in edges]}}, cv


def norm_deciles(man):
    en = man.embedding_norm.to_numpy(np.float64)
    nz = (en > 0)
    if "is_zero_vector" in man:
        nz &= ~man.is_zero_vector.fillna(False).to_numpy(bool)
    dec = np.zeros(len(man), np.int16)              # 0 = excluded
    dec[nz] = pd.qcut(en[nz], 10, labels=False, duplicates="drop") + 1
    return dec, nz


def a2_nuisance(man, nui, dec, rng):
    from sklearn.metrics import adjusted_mutual_info_score
    out = {}
    n = len(man)
    s = rng.choice(n, min(AMI_SAMPLE, n), replace=False)
    for f in nui:
        v = man[f].astype("string").fillna("NA").to_numpy(str)
        med = pd.Series(man.embedding_norm.to_numpy()).groupby(v).median()
        ami = float(adjusted_mutual_info_score(
            dec[s], pd.factorize(v)[0][s]))
        out[f] = {"ami_vs_norm_decile": ami,
                  "median_norm_per_value":
                      {k: round(float(x), 4) for k, x in
                       med.sort_values().items() if k != "NA"}}
        log(f"A2: {f}: AMI(norm_decile,{f})={ami:.4f}")
    return out


def a3_clustering(man, dec, rng):
    from sklearn.metrics import adjusted_mutual_info_score
    tag = config.active_reduction_tag()
    lp = config.leiden_labels_path_tag(tag, config.REF_K, config.REF_GRAPH,
                                       config.REF_RES, config.REF_SEED)
    if not os.path.exists(lp):
        return {"skipped": f"no reference labels {lp}"}, None
    lab = np.load(lp)
    en = man.embedding_norm.to_numpy(np.float64)
    g = pd.DataFrame({"c": lab, "norm": en, "dec": dec})
    per = g.groupby("c")["norm"].agg(["median", lambda x: float(
        np.subtract(*np.percentile(x, [75, 25]))), "size"])
    per.columns = ["median_norm", "iqr_norm", "size"]
    s = rng.choice(len(g), min(AMI_SAMPLE, len(g)), replace=False)
    ami = float(adjusted_mutual_info_score(lab[s], dec[s]))
    marg = rigor.marginal_distribution(dec[dec > 0].astype(str))
    recs = []
    for cid, gg in g[g.dec > 0].groupby("c"):
        e = rigor.categorical_enrichment(gg.dec.astype(str).values, marg)
        recs.append({"cluster_id": int(cid), "dominant_decile": e["dominant"],
                     "purity": e["purity"],
                     "log2_enrichment": e["log2_enrichment"],
                     "binom_p": e["binom_p"]})
    enr = pd.DataFrame(recs)
    enr["binom_q"] = rigor.benjamini_hochberg(enr.binom_p.values)
    n_sig = int(((enr.binom_q < 0.05)
                 & (enr.log2_enrichment >= 1.0)).sum())
    top = per.sort_values("median_norm").head(10).round(4).reset_index()
    bot = per.sort_values("median_norm").tail(10).round(4).reset_index()
    log(f"A3: AMI(cluster, norm_decile)={ami:.4f}; "
        f"{n_sig}/{len(enr)} clusters decile-enriched (q<0.05, log2>=1)")
    return {"ami_cluster_vs_norm_decile": ami,
            "n_clusters_decile_enriched_q05": n_sig,
            "n_clusters": int(len(enr)),
            "lowest_norm_clusters": top.to_dict("records"),
            "highest_norm_clusters": bot.to_dict("records"),
            "extreme_decile_enriched": enr[
                enr.dominant_decile.isin(["1", "10"])
                & (enr.binom_q < 0.05)].to_dict("records")}, ami


def a4_signal(man, rng):
    out = {}
    en = man.embedding_norm.to_numpy(np.float64)
    from scipy.stats import spearmanr
    n = len(man)
    s = rng.choice(n, min(AMI_SAMPLE, n), replace=False)
    for label, path, cols in (
            ("s15_localizability", os.path.join(config.OUTPUT_DIR,
             "localizability_pointwise.parquet"), None),
            ("s16_gradient", os.path.join(config.OUTPUT_DIR,
             "gradient_pointwise.parquet"), None)):
        if not os.path.exists(path):
            out[label] = "absent"
            continue
        import pyarrow.parquet as pq
        names = [c for c in pq.ParquetFile(path).schema.names
                 if any(k in c for k in ("localiz", "gradient", "corrected"))][:4]
        d = pd.read_parquet(path, columns=names)
        if len(d) != n:
            out[label] = f"row mismatch ({len(d)} vs {n})"
            continue
        out[label] = {c: round(float(spearmanr(
            en[s], d[c].to_numpy()[s], nan_policy="omit").statistic), 4)
            for c in names}
    stl = os.path.join(config.OUTPUT_DIR, "stl_point_validation.parquet")
    if os.path.exists(stl):
        import pyarrow.parquet as pq
        names = pq.ParquetFile(stl).schema.names
        tcol = next((c for c in names if "typ" in c.lower()
                     and "name" in c.lower()), None)
        if tcol:
            d = pd.read_parquet(stl, columns=[tcol])
            if len(d) == n:
                med = pd.Series(en).groupby(
                    d[tcol].astype("string").fillna("NA").to_numpy(str)).median()
                out["per_stl_type_median_norm"] = {
                    k: round(float(v), 4) for k, v in
                    med.sort_values().items()}
    return out


def a5_radial_id(man, rng):
    import torch
    files = sorted(man["embedding_file"].unique())
    pick = list(rng.permutation(files))
    mats = []
    rows = 0
    for f in pick:
        path = os.path.join(config.PT_DIR, os.path.basename(str(f)))
        if not os.path.exists(path):
            continue
        d = torch.load(path, map_location="cpu", weights_only=False)
        mats.append(d["embeddings"].float().numpy())
        rows += mats[-1].shape[0]
        del d
        if rows >= A5_MIN_ROWS:
            break
    X = np.concatenate(mats)[:max(A5_MIN_ROWS, 1)]
    del mats
    nrm = np.linalg.norm(X, axis=1, keepdims=True)
    keep = nrm[:, 0] > 0
    X = X[keep]; nrm = nrm[keep]
    log(f"A5: {X.shape[0]:,} raw rows loaded")
    import faiss
    K = 21

    def knn_dists(M):
        M = np.ascontiguousarray(M, np.float32)
        idx = faiss.IndexFlatL2(M.shape[1])
        idx.add(M)
        D, _ = idx.search(M, K + 1)
        D = np.sqrt(np.maximum(D[:, 1:], 0.0))      # drop self
        ok = D[:, 0] > 1e-6                          # exact-dup mask (cheap)
        return D[ok]

    res = {}
    for label, M in (("raw", X), ("normalized", X / nrm)):
        D = knn_dists(M)
        lb = float(rigor.levina_bickel_id(D, k=20))
        tn = float(rigor.twonn_from_neighbor_distances(D[:, 0], D[:, 1]))
        res[label] = {"levina_bickel_k20": round(lb, 2),
                      "twonn": round(tn, 2), "n_used": int(D.shape[0])}
        log(f"A5: {label}: LB={lb:.2f} TwoNN={tn:.2f}")
    res["delta_id_lb"] = round(res["raw"]["levina_bickel_k20"]
                               - res["normalized"]["levina_bickel_k20"], 2)
    res["delta_id_twonn"] = round(res["raw"]["twonn"]
                                  - res["normalized"]["twonn"], 2)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--skip-a5", action="store_true",
                    help="skip the .pt radial-ID pass (IO-heavy part)")
    a = ap.parse_args()
    out_path = os.path.join(config.OUTPUT_DIR, "raw_norm_audit.json")
    if os.path.exists(out_path) and not a.force:
        log(f"checkpoint exists: {out_path} (use --force)"); return
    if not os.path.exists(os.path.join(config.OUTPUT_DIR,
                                       "META_ALIGNMENT_REPAIRED.marker")):
        log("FATAL: META_ALIGNMENT_REPAIRED.marker missing — manifest "
            "untrusted (F8 rule)"); sys.exit(1)
    rng = np.random.default_rng(config.RANDOM_STATE)
    man, nui = load_manifest()
    rep = {"variant": os.environ.get("LANDSCAPE_VARIANT", "7b"),
           "tag": config.active_reduction_tag()}
    rep["A0_provenance"] = a0_provenance(man, rng)
    if not rep["A0_provenance"]["pass"]:
        rep["verdict"] = ("A0 FAILED — embedding_norm column untrusted; "
                         "full re-stream fallback required (spec)")
        json.dump(rep, open(out_path, "w"), indent=2)
        log("A0 failed — halting per spec"); sys.exit(2)
    rep["A1_distribution"], cv = a1_distribution(man)
    dec, _ = norm_deciles(man)
    rep["A2_nuisance"] = a2_nuisance(man, nui, dec, rng)
    rep["A3_clustering"], ami_cluster = a3_clustering(man, dec, rng)
    rep["A4_signal"] = a4_signal(man, rng)
    rep["A5_radial_id"] = (a5_radial_id(man, rng) if not a.skip_a5
                           else "skipped")
    # ---- pre-registered decisions ----
    d1 = ("negligible (CV<0.05): methods footnote, no escalation" if cv < 0.05
          else "moderate (0.05<=CV<=0.15): A2-A4 readings decide" if cv <= 0.15
          else "SUBSTANTIVE (CV>0.15): escalate to norm-stratified geometry "
               "check (separate mini-spec)")
    d3 = None
    if isinstance(rep["A5_radial_id"], dict):
        dlb = rep["A5_radial_id"]["delta_id_lb"]
        d3 = (f"deltaID_LB={dlb}: " +
              ("within expectation (<=1.5)" if dlb <= 1.5 else
               "ESCALATE (>1.5): radial dof interacts with directional "
               "structure"))
    nui_amis = [v["ami_vs_norm_decile"] for v in rep["A2_nuisance"].values()]
    d4 = None
    if ami_cluster is not None and nui_amis:
        d4 = (f"AMI(cluster,norm_decile)={ami_cluster:.4f} vs max nuisance "
              f"AMI={max(nui_amis):.4f}: " +
              ("RED FLAG — exceeds every nuisance field (report to s07f)"
               if ami_cluster > max(nui_amis) else "unremarkable"))
    rep["decisions"] = {"D1_radial_spread": d1, "D3_radial_id": d3,
                        "D4_clustering_flag": d4,
                        "D2_signal_vs_junk": "see A2 vs A4 magnitudes (rule: "
                        "signal if |rho| vs STL/LABES/localizability >= 2x "
                        "strongest nuisance association)"}
    json.dump(rep, open(out_path, "w"), indent=2)
    log(f"wrote {out_path}")
    log(f"D1: {d1}")
    if d3: log(f"D3: {d3}")
    if d4: log(f"D4: {d4}")


if __name__ == "__main__":
    main()
