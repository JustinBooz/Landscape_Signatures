"""
Step 07k: Parameter-sensitivity report — do the headline verdicts survive the knobs?  (standalone)
==================================================================================================
The continuum verdict and the "HDBSCAN noise" number are currently quoted at one
setting each. This step shows — almost entirely from artifacts ALREADY on disk —
how every input to the s07g verdict behaves across its parameter axis, then
recomputes the verdict over the full cross-product of settings:

  A. **Intrinsic dim + dip** across masking-tol x discard x k x convention — read
     from the s07j cross-check JSON (run `s07j_id_crosscheck` first).
  B. **HDBSCAN noise** across min_cluster_size x min_samples x extraction — from
     `hdbscan_noise_summary.csv`. Crucially this SPLITS the two regimes the current
     headline blends: EOM (collapses to mega-clusters; noise swings 0->80%+ with mcs
     — parameter-sensitive *because* the hierarchy is continuum-chained) vs LEAF
     (fine density modes; noise stable ~94-98%). The blended mean (the s07g input)
     is reported alongside both regimes.
  C. **Leiden grid** from `cluster_labels_leiden_metadata.csv`: K-vs-resolution
     elasticity (a plateau = archipelago; sustained growth = tessellated continuum),
     seed spread at the reference config, k- and graph-type fragility, and the
     cluster count across DR representations at the reference config.
  D. **H0 persistence across min_samples** — the cached GPU MSTs
     (`hdbscan_mst_{tag}_k*_ms{0,25,50,99}.npy`) are, for ms=0, raw single-linkage
     (= s07i) and, for ms>0, MUTUAL-REACHABILITY filtrations: density-robustified
     single linkage. If the persistence gap stays << 1 even at ms=99, the continuum
     verdict is robust against the standard "single-linkage chains through bridges"
     objection — at zero new compute (the MSTs are on disk).
  E. **Verdict stability**: the s07g signal rules recomputed over every combination
     of (dip setting) x (H0 ms) x (noise regime) x (gap statistic) — reporting how
     many configurations flip the verdict (ideally: none).

The gap statistic's own sensitivity (null model, K) is NOT recomputed here — it
needs full-N k-means nulls (heavy); the synthetic battery (synthetic_validation.py)
characterizes it instead, incl. the uniform-sphere-null concentration artifact.

NOT in run_pipeline.STEPS; run explicitly (per variant), after s07j:
    REDUCTION_TAG=native4096 conda run -n baukultur_vpr python -m s07k_sensitivity
Output: tooling_sensitivity_{tag}.json (+ .md).
"""

from __future__ import annotations

import os
import sys
import json
import glob
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import rigor
from s07g_clusterability import DIP_EFFECT_MULTIMODAL
from s07j_id_crosscheck import crosscheck_path

COSINE_MAX_DIST = 2.0     # no real edge between unit vectors exceeds this


# ---------------------------------------------------------------------------
# A. intrinsic dimension + dip grids (from s07j)
# ---------------------------------------------------------------------------
def _id_section(tag):
    p = crosscheck_path(tag)
    if not os.path.exists(p):
        return {"available": False,
                "note": "run s07j_id_crosscheck first for the ID/dip grids"}
    cc = json.load(open(p))
    out = {"available": True, "source": os.path.basename(p)}
    for conv in ("prefix_masked", "dedup_collapsed"):
        blk = cc.get(conv, {})
        tw = [v for d in blk.get("twonn", {}).values()
              for v in d.values() if v is not None]
        lb = [v["mackay"] for d in blk.get("levina_bickel", {}).values()
              for v in d.values() if v]
        dips = {t: (d["dip"] if d else None)
                for t, d in blk.get("dip_nn_distance", {}).items()}
        out[conv] = {
            "twonn_range": [float(np.min(tw)), float(np.max(tw))] if tw else None,
            "lb_range": [float(np.min(lb)), float(np.max(lb))] if lb else None,
            "dip_by_tol": dips,
        }
    out["headline"] = cc.get("headline")
    return out


# ---------------------------------------------------------------------------
# B. HDBSCAN noise regimes
# ---------------------------------------------------------------------------
def _hdbscan_section():
    p = config.hdbscan_noise_summary_path()
    if not os.path.exists(p):
        return {"available": False, "note": "run s09 first"}
    import pandas as pd
    nz = pd.read_csv(p)
    leaf = nz[nz["setting"].str.endswith("_leaf")]
    eom = nz[~nz["setting"].str.endswith("_leaf")]

    def _regime(df):
        return {
            "settings": {r["setting"]: {"pct_noise": float(r["pct_noise"]),
                                        "n_clusters": int(r["n_clusters"])}
                         for _, r in df.iterrows()},
            "noise_min": float(df["pct_noise"].min()),
            "noise_max": float(df["pct_noise"].max()),
            "noise_mean": float(df["pct_noise"].mean()),
            "n_settings_gate_continuum": int((df["pct_noise"] > 40.0).sum()),
            "n_settings": int(len(df)),
        }

    out = {"available": True, "eom": _regime(eom), "leaf": _regime(leaf),
           "blended_mean_used_by_s07g": float(nz["pct_noise"].mean())}
    out["note"] = (
        "EOM noise swings {:.0f}->{:.0f}% across mcs because EOM collapses to "
        "mega-clusters on a continuum-chained hierarchy (the collapse itself is the "
        "continuum evidence, the noise % is not a stable statistic of it); leaf noise "
        "is stable {:.0f}-{:.0f}%. The blended mean ({:.0f}%) that s07g consumes mixes "
        "the two regimes and should be read per-regime.".format(
            out["eom"]["noise_min"], out["eom"]["noise_max"],
            out["leaf"]["noise_min"], out["leaf"]["noise_max"],
            out["blended_mean_used_by_s07g"]))
    return out


# ---------------------------------------------------------------------------
# C. Leiden grid harvest
# ---------------------------------------------------------------------------
def _leiden_section(tag):
    p = os.path.join(config.OUTPUT_DIR, "cluster_labels_leiden_metadata.csv")
    if not os.path.exists(p):
        return {"available": False, "note": "run s06 first"}
    import pandas as pd
    df = pd.read_csv(p)
    df["reduction"] = df.get("reduction", pd.Series([""] * len(df))).fillna("")
    mine = df[df["reduction"] == tag]
    if mine.empty:
        return {"available": False, "note": f"no rows for reduction tag '{tag}'"}
    g, k0, r0 = config.REF_GRAPH, config.REF_K, config.REF_RES

    res_rows = mine[(mine.k == k0) & (mine.graph_type == g) & (mine.seed == 0)] \
        .sort_values("resolution")
    elast = rigor.resolution_elasticity(res_rows["resolution"].values,
                                        res_rows["num_clusters"].values)
    seed_rows = mine[(mine.k == k0) & (mine.graph_type == g)
                     & (mine.resolution == r0)]
    k_rows = mine[(mine.graph_type == g) & (mine.resolution == r0)
                  & (mine.seed == 0)].sort_values("k")
    graph_rows = mine[(mine.k == k0) & (mine.resolution == r0) & (mine.seed == 0)]

    ref_all = df[(df.k == k0) & (df.graph_type == g) & (df.resolution == r0)
                 & (df.seed == 0)]
    across_dr = {(row.reduction or f"pca{int(row.pca_dim)}"): int(row.num_clusters)
                 for row in ref_all.itertuples()}

    return {
        "available": True,
        "K_vs_resolution": {f"{r:g}": int(K) for r, K in
                            zip(res_rows["resolution"], res_rows["num_clusters"])},
        "resolution_elasticity": elast,
        "plateau_detected": bool(elast.get("min_interval_elasticity", 1) < 0.15),
        "seed_K_spread": sorted(int(x) for x in seed_rows["num_clusters"]),
        "K_vs_k": {int(r.k): {"K": int(r.num_clusters),
                              "singletons": int(r.singleton_count)}
                   for r in k_rows.itertuples()},
        "K_vs_graph_type": {r.graph_type: {"K": int(r.num_clusters),
                                           "singletons": int(r.singleton_count)}
                            for r in graph_rows.itertuples()},
        "K_at_ref_across_representations": across_dr,
        "note": ("sustained positive elasticity with no plateau = the partition keeps "
                 "subdividing as resolution rises (tessellation of a continuum); an "
                 "archipelago would lock onto its true K across a resolution band. "
                 "k=200 / mutual-graph fragmentation (singletons) is a known graph-"
                 "construction pathology, reported as fragility, not structure."),
    }


# ---------------------------------------------------------------------------
# D. H0 persistence across cached MSTs (ms = density smoothing)
# ---------------------------------------------------------------------------
def _h0_section(tag):
    paths = sorted(glob.glob(os.path.join(config.OUTPUT_DIR,
                                          f"hdbscan_mst_{tag}_k*_ms*.npy")))
    if not paths:
        return {"available": False, "note": "no cached MSTs (run s09/s07i first)"}
    rows = []
    for p in paths:
        base = os.path.basename(p)[:-4]
        try:
            k = int(base.split("_k")[-1].split("_")[0])
            ms = int(base.split("_ms")[-1])
        except ValueError:
            continue
        arr = np.load(p, mmap_mode="r")
        w = np.asarray(arr[:, 2], dtype=np.float64)
        bridges = w > COSINE_MAX_DIST
        deaths = np.sort(w[(w > 0) & ~bridges])
        v = rigor.h0_verdict(deaths)
        meta_p = p + ".meta.json"
        n_components_meta = None
        if os.path.exists(meta_p):
            try:
                n_components_meta = int(json.load(open(meta_p))["n_components_raw"])
            except Exception:
                pass
        rows.append({
            "k": k, "min_samples": ms, "filtration":
                "raw single-linkage (s07i)" if ms == 0 else
                f"mutual-reachability ms={ms} (density-robustified)",
            "n_bridges_stripped": int(bridges.sum()),
            "bridge_count_matches_meta": (None if n_components_meta is None else
                                          bool(bridges.sum() == n_components_meta - 1)),
            "gap_ratio": float(v["gap_ratio"]),
            "n_persistent": int(v["n_persistent"]),
            "median_death": float(np.median(deaths)) if deaths.size else None,
            "max_death": float(deaths.max()) if deaths.size else None,
        })
    rows.sort(key=lambda r: (r["k"], r["min_samples"]))
    gaps = [r["gap_ratio"] for r in rows]
    return {
        "available": True, "rows": rows,
        "gap_ratio_range": [float(np.min(gaps)), float(np.max(gaps))],
        "all_continuum": bool(all(g <= 1.0 for g in gaps)),
        "note": ("ms>0 rows are mutual-reachability filtrations: single-linkage on "
                 "density-corrected distances. A gap_ratio << 1 that persists to "
                 "ms=99 rules out the 'single-linkage merely chains through sparse "
                 "bridges' objection to the continuum verdict."),
    }


# ---------------------------------------------------------------------------
# E. verdict stability across the cross-product
# ---------------------------------------------------------------------------
def _verdict(dip_stat, h0_gap_ratio, h0_largest_frac, density_signal):
    """s07g verdict rule v2 (2026-06-05, battery-validated), for the sweep.

    dip: positive-only; gap: descriptor (NOT counted); H0: gap_ratio>1 or
    multiple substantial components => archipelago; density: per-EOM-setting
    'structured' => archipelago, 'collapse'/'fragmented' => continuum.
    """
    arch, cont = [], []
    if dip_stat is not None and dip_stat >= DIP_EFFECT_MULTIMODAL:
        arch.append("dip")
    if h0_gap_ratio is not None:
        if h0_gap_ratio > 1.0 or (h0_largest_frac is not None
                                  and h0_largest_frac < 0.95):
            arch.append("h0")
        else:
            cont.append("h0")
    if density_signal is not None:
        (arch if density_signal == "structured" else cont).append(
            f"density[{density_signal}]")
    if arch and not cont:
        v = "archipelago"
    elif cont and not arch:
        v = "continuum"
    else:
        v = "mixed/indeterminate"
    return v, arch, cont


def _verdict_matrix(id_sec, h0_sec, eom, h0_largest_frac):
    dips = []
    if id_sec.get("available"):
        for conv in ("prefix_masked", "dedup_collapsed"):
            for t, v in (id_sec.get(conv, {}).get("dip_by_tol") or {}).items():
                if v is not None:
                    dips.append((f"dip[{conv} tol={t}]", float(v)))
    h0s = ([(f"h0[k={r['k']} ms={r['min_samples']}]", r["gap_ratio"])
            for r in h0_sec["rows"]] if h0_sec.get("available") else [])
    dens = ([(f"density[{s['setting'].replace('hdbscan_', '')}]", s["signal"])
             for s in eom["per_setting"]] if eom else [])
    if not (dips and h0s and dens):
        return {"available": False,
                "note": "need s07j + s09 pointwise parquet + cached MSTs"}
    combos = []
    counts = {"archipelago": 0, "continuum": 0, "mixed/indeterminate": 0}
    for dn, dv in dips:
        for hn, hv in h0s:
            for en, ev in dens:
                v, arch, cont = _verdict(dv, hv, h0_largest_frac, ev)
                counts[v] += 1
                combos.append({"dip": dn, "h0": hn, "density": en, "verdict": v,
                               "archipelago_signals": arch,
                               "continuum_signals": cont})
    dominant = max(counts, key=counts.get)
    return {"available": True, "rule": "v2 2026-06-05 (gap = descriptor, excluded)",
            "n_configurations": len(combos), "counts": counts,
            "verdict_stable": counts[dominant] == len(combos),
            "dominant_verdict": dominant,
            "non_dominant_configurations": [
                (c["dip"], c["h0"], c["density"], c["verdict"])
                for c in combos if c["verdict"] != dominant][:50],
            "combos": combos}


def _gap_axis_input_fp(tag, k):
    """Stat fingerprint of the modes-readout gap inputs at density scale k
    (B3/D16): s04 kNN pair + ref Leiden labels + the normed mmap/shape. Guards
    the bare-existence _manifoldnull_k{k} cache against the M-ladder same-name
    embedding swap."""
    paths = [config.knn_neighbors_path_tag(tag, k),
             config.knn_distances_path_tag(tag, k),
             config.leiden_labels_path_tag(tag, config.REF_K, config.REF_GRAPH,
                                           config.REF_RES, config.REF_SEED),
             config.reduced_embeddings_path(tag), config.reduced_shape_path(tag)]
    paths = [p for p in paths if os.path.exists(p)]
    return config.pt_set_fingerprint(paths) if paths else None


def _gap_null_axis(tag, compute_ks=()):
    """Gap-family sensitivity axis (norm of the 2026-06-07 V2 certification):
    nulls (sphere / vmf / certified mode-persistence) × density scale
    k ∈ {50, 100, 200}. sphere/vmf are permanent concentration DESCRIPTORS;
    only the modes readout is evidence. Existing reports are read; missing
    k∈compute_ks modes runs are computed via s07g's paired design (B=12) and
    cached as clusterability_report_manifoldnull_k{k}.json (cache reuse is
    fingerprint-verified, B3)."""
    axis = {"by_null": {}, "modes_by_k": {}}
    for nm, fn in (("sphere", "clusterability_report.json"),
                   ("vmf", "clusterability_report_vmfnull.json"),
                   ("modes_k100", "clusterability_report_manifoldnull.json")):
        p = os.path.join(config.OUTPUT_DIR, fn)
        if not os.path.exists(p):
            continue
        g = (json.load(open(p)) or {}).get("gap_statistic") or {}
        if g.get("gap") is None:
            continue
        rec = {"gap": g["gap"], "s_k": g["s_k"],
               "fires": bool(g["gap"] > g["s_k"] and g["gap"] > 0),
               "readout": g.get("readout"),
               "n_modes": g.get("n_modes_above_flat_max_mean")}
        axis["by_null"][nm] = rec
        if nm == "modes_k100" and g.get("readout") == "modes":
            axis["modes_by_k"]["100"] = rec
    for k in compute_ks:
        k = int(k)
        p = os.path.join(config.OUTPUT_DIR,
                         f"clusterability_report_manifoldnull_k{k}.json")
        cur_fp = _gap_axis_input_fp(tag, k)
        g = None
        if os.path.exists(p):
            cached = json.load(open(p)) or {}
            if cur_fp is not None:
                config.check_input_fingerprint(
                    cached.get("input_fingerprint", ""), cur_fp,
                    f"s07k gap-axis cache {os.path.basename(p)}",
                    rebuild_hint=f"rm {p}")
            g = cached.get("gap_statistic")
        if not g:
            print(f"[s07k] gap axis: computing modes readout at k={k} "
                  f"(B=12, full data)...", flush=True)
            from s07g_clusterability import _gap_statistic_manifold
            g = _gap_statistic_manifold(tag, 12, config.RANDOM_STATE,
                                        readout="modes", k=k)
            if g:
                with open(p, "w") as f:
                    json.dump({"tag": tag, "gap_statistic": g,
                               "input_fingerprint": cur_fp,
                               "note": "s07k gap-axis cache (modes readout, "
                                       f"k={k}; input_fingerprint per B3/D16)"},
                              f, indent=2)
        if g:
            axis["modes_by_k"][str(k)] = {
                "gap": g["gap"], "s_k": g["s_k"],
                "fires": bool(g["gap"] > g["s_k"] and g["gap"] > 0),
                "n_modes": g.get("n_modes_above_flat_max_mean")}
    fires = {k: v["fires"] for k, v in sorted(axis["modes_by_k"].items())}
    axis["modes_fires_by_k"] = fires
    axis["modes_scale_stable"] = (len(set(fires.values())) <= 1
                                  if fires else None)
    axis["available"] = bool(axis["by_null"] or axis["modes_by_k"])
    return axis


def run(tag=None, gap_ks=()):
    tag = tag or config.active_reduction_tag()
    print(f"[s07k] parameter-sensitivity report for '{tag}' (variant={config.VARIANT})")

    id_sec = _id_section(tag)
    hdb_sec = _hdbscan_section()
    leiden_sec = _leiden_section(tag)
    h0_sec = _h0_section(tag)

    gap = None
    crep_p = os.path.join(config.OUTPUT_DIR, "clusterability_report.json")
    if os.path.exists(crep_p):
        gap = json.load(open(crep_p)).get("gap_statistic")
    # rule-v2 matrix inputs: EOM per-setting structure + the H0 giant-component
    # fraction (constant per kNN graph; from the s07i report)
    from s07g_clusterability import _eom_density_structure
    eom = _eom_density_structure()
    h0_largest_frac = None
    ph_p = config.persistent_homology_path(tag)
    if os.path.exists(ph_p):
        h0_largest_frac = json.load(open(ph_p)).get("largest_component_fraction")
    matrix = _verdict_matrix(id_sec, h0_sec, eom, h0_largest_frac)

    report = {"tag": tag, "variant": config.VARIANT,
              "intrinsic_dim_and_dip": id_sec,
              "hdbscan_noise": hdb_sec,
              "leiden_grid": leiden_sec,
              "h0_across_min_samples": h0_sec,
              "gap_statistic_reference": gap,
              "gap_null_axis": _gap_null_axis(tag, compute_ks=gap_ks),
              "gap_statistic_note": (
                  "sphere/vmf nulls measure concentration, not multimodality "
                  "(battery 2026-06-05) — permanent descriptors. The certified "
                  "V2 mode-persistence readout (gap_manifold_null_spec.md, "
                  "certified 2026-06-07) is the gap-family evidence bit; "
                  "gap_null_axis reports it across density scales k."),
              "verdict_stability": matrix}

    concl = []
    if matrix.get("available"):
        c = matrix["counts"]
        concl.append(
            f"verdict (rule v2) across {matrix['n_configurations']} setting "
            f"combinations: {c} -> dominant '{matrix['dominant_verdict']}'"
            + (" (unanimous)" if matrix["verdict_stable"] else
               f"; non-dominant at {matrix['non_dominant_configurations'][:5]}"))
    if h0_sec.get("available"):
        concl.append(f"H0 gap_ratio stays in [{h0_sec['gap_ratio_range'][0]:.3f}, "
                     f"{h0_sec['gap_ratio_range'][1]:.3f}] across ms=0..99 "
                     f"({'all continuum' if h0_sec['all_continuum'] else 'NOT all continuum'})")
    if hdb_sec.get("available"):
        concl.append(f"HDBSCAN noise: EOM {hdb_sec['eom']['noise_min']:.0f}-"
                     f"{hdb_sec['eom']['noise_max']:.0f}% (mcs-sensitive), leaf "
                     f"{hdb_sec['leaf']['noise_min']:.0f}-{hdb_sec['leaf']['noise_max']:.0f}% "
                     f"(stable) — quote per-regime, not the blended "
                     f"{hdb_sec['blended_mean_used_by_s07g']:.0f}%")
    if leiden_sec.get("available"):
        e = leiden_sec["resolution_elasticity"]
        concl.append(f"Leiden K-vs-res elasticity slope {e['slope']:.2f} "
                     f"(min interval {e['min_interval_elasticity']:.2f}) — "
                     f"{'PLATEAU (archipelago-like)' if leiden_sec['plateau_detected'] else 'no plateau (continuum-consistent)'}")
    ga = report["gap_null_axis"]
    if ga.get("available") and ga.get("modes_by_k"):
        concl.append(
            "gap V2 (modes) across density scales k: "
            + ", ".join(f"k={k}: {'FIRES' if v['fires'] else 'quiet'} "
                        f"(gap={v['gap']:.5f}, n_modes={v.get('n_modes')})"
                        for k, v in sorted(ga["modes_by_k"].items()))
            + (" — scale-stable" if ga.get("modes_scale_stable")
               else " — SCALE-DEPENDENT (flag)"))
    report["conclusions"] = concl

    out = os.path.join(config.OUTPUT_DIR, f"tooling_sensitivity_{tag}.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)

    md = [f"# Tooling sensitivity — {tag} (variant {config.VARIANT})", ""]
    md += ["## Conclusions", ""] + [f"- {c}" for c in concl] + [""]
    if id_sec.get("available"):
        md += ["## A. Intrinsic dimension / dip (from s07j)", ""]
        for conv in ("prefix_masked", "dedup_collapsed"):
            c = id_sec[conv]
            md.append(f"- **{conv}**: TwoNN range {c['twonn_range']}, "
                      f"LB range {c['lb_range']}, dip by tol {c['dip_by_tol']}")
        md.append("")
    if hdb_sec.get("available"):
        md += ["## B. HDBSCAN noise regimes", "",
               "| setting | extraction | clusters | noise % |", "|---|---|---|---|"]
        for regime in ("eom", "leaf"):
            for s, v in hdb_sec[regime]["settings"].items():
                md.append(f"| {s} | {regime} | {v['n_clusters']} | "
                          f"{v['pct_noise']:.1f} |")
        md += ["", f"> {hdb_sec['note']}", ""]
    if leiden_sec.get("available"):
        md += ["## C. Leiden grid", "",
               f"- K vs resolution: {leiden_sec['K_vs_resolution']} "
               f"(elasticity slope {leiden_sec['resolution_elasticity']['slope']:.2f})",
               f"- seed K spread at ref: {leiden_sec['seed_K_spread']}",
               f"- K vs k: {leiden_sec['K_vs_k']}",
               f"- K vs graph type: {leiden_sec['K_vs_graph_type']}",
               f"- K at ref across representations: "
               f"{leiden_sec['K_at_ref_across_representations']}",
               f"", f"> {leiden_sec['note']}", ""]
    if h0_sec.get("available"):
        md += ["## D. H0 persistence vs density smoothing (cached MSTs)", "",
               "| k | min_samples | filtration | gap_ratio | n_persistent | bridges |",
               "|---|---|---|---|---|---|"]
        for r in h0_sec["rows"]:
            md.append(f"| {r['k']} | {r['min_samples']} | {r['filtration']} | "
                      f"{r['gap_ratio']:.4f} | {r['n_persistent']} | "
                      f"{r['n_bridges_stripped']} |")
        md += ["", f"> {h0_sec['note']}", ""]
    if matrix.get("available"):
        md += ["## E. Verdict stability (rule v2 — gap excluded as descriptor)", "",
               f"- counts across {matrix['n_configurations']} combinations: "
               f"{matrix['counts']}",
               f"- dominant: **{matrix['dominant_verdict']}** "
               f"(unanimous: **{matrix['verdict_stable']}**)"]
        if matrix["non_dominant_configurations"]:
            md.append(f"- non-dominant: {matrix['non_dominant_configurations']}")
    md += ["", f"> {report['gap_statistic_note']}"]
    with open(out.replace(".json", ".md"), "w") as f:
        f.write("\n".join(md) + "\n")
    for c in concl:
        print(f"[s07k] {c}")
    print(f"[s07k] wrote {out}")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=None)
    ap.add_argument("--gap-ks", default="",
                    help="comma-separated extra density scales for the modes-"
                         "readout gap axis (e.g. '50,200'); each ~1-2h full-"
                         "data, cached as _manifoldnull_k{k} reports")
    a = ap.parse_args()
    run(tag=a.tag,
        gap_ks=tuple(int(x) for x in a.gap_ks.split(",") if x.strip()))
