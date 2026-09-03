"""
Step 11b: Nuisance Confound Control  (standalone)
==================================================
A visual cluster is only a *landscape* signature if it reflects landscape content,
not capture-side nuisance: a "cluster" that is really one camera/source, all UGC,
or one image_type/suffix is an artifact of acquisition, not a typology. This step
quantifies, per reference cluster, how strongly it is explained by nuisance
variables, and computes the global chance-corrected coupling between the whole
clustering and each nuisance.

For each nuisance field (config.NUISANCE_FIELDS — source, source_dataset,
image_type, is_ugc, suffix) and an optional capture-month proxy:
  - per cluster: dominant value, purity, enrichment vs the dataset marginal,
    one-sided binomial p (+ BH q across clusters), entropy gap;
  - per cluster: ``nuisance_confound_score`` = max over fields of log2_enrichment
    among fields whose dominant purity is also high (so a cluster dominated by one
    source/UGC is flagged), and a boolean ``nuisance_confounded``;
  - global: AMI(cluster, nuisance) per field — how much the clustering as a whole
    is explained by that nuisance (a config-quality red flag; s07f can penalize it).

Raw concentration is judged against the coverage marginal (rigor.categorical_enrichment)
so a nuisance that is globally common is not mistaken for a confound.

    conda run -n baukultur_vpr python -m s11b_nuisance_control
Output: cluster_nuisance_control.parquet  (+ AMIs in its DataFrame attrs/columns).
"""

from __future__ import annotations

import os
import sys
import argparse
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import rigor
from config import REF_PCA, REF_K, REF_GRAPH, REF_RES, REF_SEED

# A cluster is flagged confounded if, for some nuisance field, it concentrates in
# one value both well beyond the marginal (enrichment) AND in absolute terms.
CONFOUND_LOG2_ENRICH_MIN = 1.0   # >= 2x the marginal
CONFOUND_PURITY_MIN = 0.80       # and >= 80% one value


def run(ami_sample=1_000_000, seed=None):
    seed = config.RANDOM_STATE if seed is None else seed
    lab_path = config.leiden_labels_path_tag(config.active_reduction_tag(), REF_K, REF_GRAPH, REF_RES, REF_SEED)
    if not os.path.exists(lab_path):
        print(f"[s11b] reference labels not found: {lab_path}"); return None
    labels = np.load(lab_path)

    fields = [f for f in config.NUISANCE_FIELDS]
    # `fov_binned` is a DERIVED registered nuisance (config.bin_fov over the
    # continuous manifest `fov` column — the pinned recipe, B17); its manifest
    # prerequisite is `fov`.
    def _man_col(f):
        return "fov" if f == "fov_binned" else f
    # Read ONLY the nuisance columns we use (+ capture_date for the season nuisance),
    # not the whole manifest (F7 tidy: drop the unused `cols` / dead branch).
    import pyarrow.parquet as _pq
    _avail = set(_pq.ParquetFile(config.manifest_path()).schema.names)
    want = [c for c in [_man_col(f) for f in fields]
            + ["capture_date", "embedding_norm", "is_zero_vector"] if c in _avail]
    man = pd.read_parquet(config.manifest_path(), columns=sorted(set(want)))
    have = [c for c in fields if _man_col(c) in man.columns]
    missing = [c for c in fields if _man_col(c) not in man.columns]
    if missing:
        if config.VARIANT.endswith("_v2"):
            # WSF_READINESS B17: under *_v2 every column in config.NUISANCE_FIELDS
            # is a REGISTERED nuisance (source/source_dataset/image_type/is_ugc/
            # suffix + the v2 additions: camera_type, crop_version, license, fov).
            # Silently skipping one means the registered battery silently doesn't
            # run — refuse instead.
            raise ValueError(
                f"[s11b] v2 manifest {config.manifest_path()} is missing REGISTERED "
                f"nuisance columns {missing} (config.NUISANCE_FIELDS={fields}; "
                f"'fov_binned' requires the continuous manifest column 'fov'). The "
                f"registered nuisance battery cannot be silently narrowed under *_v2 "
                f"— rebuild the manifest (build_corrected_manifest.py) with the full "
                f"schema, or fix config.NUISANCE_FIELDS.")
        print(f"[s11b] nuisance fields not in manifest (skipped): {missing}")
    if len(labels) != len(man):
        raise ValueError(f"[s11b] reference labels ({len(labels):,}) != manifest "
                         f"({len(man):,}) rows — stale labels; rebuild before scoring.")
    df = pd.DataFrame({"cluster_id": labels})

    def _clean_str(series):
        # Bulletproof string coercion: pandas StringDtype handles every source
        # dtype (object/float/bool/Int64/category), fillna removes ALL missing
        # (np.nan AND pd.NA), and to_numpy(object) yields pure python str — so
        # neither np.unique nor sklearn ever sees a NaN.
        return series.astype("string").fillna("NA").astype(str).to_numpy()

    for c in have:
        if c == "fov_binned":
            # fov is CONTINUOUS (degrees) — bin BEFORE categorical enrichment via
            # the SINGLE pinned recipe (config.bin_fov / FOV_BIN_EDGES, B17).
            df[c] = config.bin_fov(pd.to_numeric(man["fov"], errors="coerce")
                                   .to_numpy(np.float64))
            print(f"[s11b] fov binned via config.bin_fov (edges "
                  f"{config.FOV_BIN_EDGES})")
        else:
            df[c] = _clean_str(man[c])
    # Optional capture-month nuisance (season) if a parseable date exists.
    if "capture_date" in man.columns:
        try:
            dt = pd.to_datetime(man["capture_date"], errors="coerce")
            df["capture_month"] = _clean_str(dt.dt.month)
            have = have + ["capture_month"]
            # capture YEAR (vintage) nuisance — gap found 2026-07-16: the corpus
            # spans 2013–2026 and provider vintages are geographically correlated
            # (e.g. rural Google 2014 vs urban 2024), so a year-locked structure
            # could masquerade as landscape. Same derived-column pattern as month;
            # v1 outputs unchanged only in that v1 runs never emitted the column
            # before this date (drafted in v2/PREREG_AMENDMENTS_DRAFTS.md).
            df["capture_year"] = _clean_str(dt.dt.year)
            have = have + ["capture_year"]
        except Exception:
            pass
    # norm_decile derived nuisance field (norm_audit_spec.md Component B,
    # 2026-06-07): within-variant deciles of the raw embedding norm over
    # non-zero rows ("1".."10"; zero-vectors -> "NA"). Behavior is
    # byte-identical when the manifest lacks `embedding_norm`. Confound
    # semantics are special-cased below: ONLY the extreme deciles {1, 10}
    # (junk-corner / saturated-corner) may trigger `nuisance_confounded`;
    # mid-range concentration is plausibly content (scene homogeneity).
    if "embedding_norm" in man.columns:
        en = man["embedding_norm"].to_numpy(np.float64)
        nz = en > 0
        if "is_zero_vector" in man.columns:
            nz &= ~man["is_zero_vector"].fillna(False).to_numpy(bool)
        # UNIFORM python-str object array ("NA" excluded, "1".."10" deciles).
        # pandas .astype(str) yields python str (not numpy.str_); a mixed
        # python-str/numpy-str object array made np.unique's sort raise
        # SystemError on backbones WITH zero-vectors — vith passed only because
        # it has none (2026-06-08 fix). Keeping bare "1".."10" preserves the
        # extreme-decile {"1","10"} confound check below.
        lab = np.full(len(man), "NA", dtype=object)
        d = pd.qcut(en[nz], 10, labels=False, duplicates="drop") + 1
        lab[nz] = pd.Series(d).astype(str).to_numpy(dtype=object)
        df["norm_decile"] = lab
        have = have + ["norm_decile"]

    n = len(df)
    print(f"[s11b] {n:,} rows, {df['cluster_id'].nunique()} clusters, nuisances={have}")

    # Per-field global marginals.
    marg = {f: rigor.marginal_distribution(df[f].values) for f in have}
    glob = {f: df[f].values for f in have}

    rng = np.random.default_rng(seed)
    from sklearn.metrics import adjusted_mutual_info_score
    s = (rng.choice(n, ami_sample, replace=False) if n > ami_sample else slice(None))
    cl = df["cluster_id"].to_numpy()
    # AMI on integer-factorized labels (no NaN possible, dtype-safe).
    amis = {f: float(adjusted_mutual_info_score(cl[s], pd.factorize(df[f].to_numpy())[0][s]))
            for f in have}
    print("[s11b] AMI(cluster, nuisance):")
    for f, a in amis.items():
        print(f"    {f:16s} AMI={a:.4f}")

    # Global per-field entropy is CONSTANT across clusters — hoist it out of
    # the loop. It was being recomputed inside the per-(cluster, field) body:
    # at v2 scale that is 194,577 x 12 = 2.3M full-corpus (16.6M-row) entropy
    # computations, i.e. weeks of CPU for a constant. Identical results.
    glob_entropy = {f: rigor.shannon_entropy_bits(glob[f]) for f in have}
    print(f"[s11b] global entropy precomputed for {len(have)} fields",
          flush=True)

    rows = []
    for cid, g in df.groupby("cluster_id", sort=False):
        rec = {"cluster_id": int(cid), "cluster_size": int(len(g))}
        worst_log2 = -np.inf
        worst_field = None
        confounded = False
        for f in have:
            e = rigor.categorical_enrichment(g[f].values, marg[f])
            rec[f"{f}_dominant"] = str(e["dominant"])
            rec[f"{f}_purity"] = e["purity"]
            rec[f"{f}_log2_enrichment"] = e["log2_enrichment"]
            rec[f"{f}_binom_p"] = e["binom_p"]
            rec[f"{f}_entropy_gap"] = (
                glob_entropy[f] - rigor.shannon_entropy_bits(g[f].values))
            rule_fires = (e["log2_enrichment"] >= CONFOUND_LOG2_ENRICH_MIN
                          and e["purity"] >= CONFOUND_PURITY_MIN)
            if f == "norm_decile":
                # Pre-registered (norm_audit_spec.md B): extreme deciles only.
                rule_fires = rule_fires and str(e["dominant"]) in ("1", "10")
            if rule_fires:
                confounded = True
            if e["log2_enrichment"] > worst_log2:
                worst_log2 = e["log2_enrichment"]; worst_field = f
        rec["nuisance_confound_score"] = float(worst_log2)
        rec["nuisance_worst_field"] = worst_field
        rec["nuisance_confounded"] = bool(confounded)
        rows.append(rec)

    res = pd.DataFrame(rows)
    # BH q across clusters for each field's binomial p.
    for f in have:
        col = f"{f}_binom_p"
        if col in res:
            res[f"{f}_binom_q"] = rigor.benjamini_hochberg(res[col].values)
    for f, a in amis.items():
        res[f"ami_cluster_vs_{f}"] = a

    out = config.nuisance_control_path()
    res.sort_values("nuisance_confound_score", ascending=False).to_parquet(out, index=False)
    n_conf = int(res["nuisance_confounded"].sum())
    print(f"[s11b] wrote {out}")
    print(f"[s11b] {n_conf}/{len(res)} clusters flagged nuisance-confounded "
          f"(dominated by one {fields}/UGC/month value beyond the marginal).")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ami-sample", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    run(ami_sample=args.ami_sample, seed=args.seed)
