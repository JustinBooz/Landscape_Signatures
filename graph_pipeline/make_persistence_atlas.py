"""
Cross-backbone persistence atlas (2026-06-07, user-requested deliverable).
===========================================================================
The candidate gates are deliberately strict discriminators; the scientific
object of interest is PERSISTENCE: which communities/places/attributes
re-appear in all three representations (7b native4096, vith16plus native1280,
vjepa2 native1664) — bonus axis: survival across each backbone's own DR
baselines (s07e same-backbone co-association).

For every reference-Leiden community of the anchor backbone (7b) this script
assembles a dossier:
  - 3-way best-match partners + Jaccard (through the exact-coords alignment,
    confident rows only) and the s07e consensus columns (same-backbone DR axis,
    cross-backbone axis, density + softmix paradigms)
  - identity: STL dominant type/purity/enrichment, cluster confidence,
    cross-paradigm gates, nuisance flags (s11b)
  - spatial footprint: centroid, radius quantiles, bbox (sampled <= 50k pts —
    never all-pairs), member map PNG + an overview map of the persistent set
  - LABES profile: top |z| indicators vs the global mean (sampled)
  - medoid image_id + LV95 coords
Outputs (current-state, regenerated per run): outputs/persistence_atlas/
  atlas.md, atlas.parquet, maps/cluster_<id>.png, maps/overview.png
Tiers: STRONG = best-match J >= 0.5 in BOTH other backbones; MODERATE = J >=
0.3 in both. Nuisance-flagged clusters stay listed but are marked (not
silently dropped). CPU-only; run via the parked lane after BACKBONE_PARITY
refreshes s07e, or directly:
    conda run -n baukultur_vpr python make_persistence_atlas.py
"""
from __future__ import annotations

import os
import sys
import json
import glob
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

OUT7 = os.path.join(BASE, "outputs")
OUTV = os.path.join(BASE, "outputs_vith16plus")
OUTJ = os.path.join(BASE, "outputs_vjepa2")
ATLAS = os.path.join(OUT7, "persistence_atlas")
MAPS = os.path.join(ATLAS, "maps")
REF = "leiden_{tag}_k100_snn_jaccard_res100_seed0.npy"
J_STRONG, J_MOD = 0.5, 0.3
SAMPLE_PER_CLUSTER = 50_000

LABES_HEADLINE = 12   # top-|z| indicators reported per cluster


def log(msg):
    print(f"[atlas] {msg}", flush=True)


def aligned_labels():
    """Confident 3-way aligned rows -> (rows_7b, lab7, labv, labj)."""
    al = pd.read_parquet(os.path.join(OUT7, "cross_variant_alignment.parquet"))
    al = al[al.confident & al.image_id_7b.notna() & al.image_id_vjepa2.notna()]

    def rows_for(col, mdir):
        m = pd.read_parquet(os.path.join(mdir, "manifest.parquet"),
                            columns=["image_id"])
        m["row"] = np.arange(len(m), dtype=np.int64)
        j = al[[col]].merge(m, left_on=col, right_on="image_id", how="left")
        return j["row"].to_numpy()

    r7 = rows_for("image_id_7b", OUT7)
    rv = rows_for("image_id_vith16plus", OUTV)
    rj = rows_for("image_id_vjepa2", OUTJ)
    ok = ~(np.isnan(r7.astype(float)) | np.isnan(rv.astype(float))
           | np.isnan(rj.astype(float)))
    r7, rv, rj = (r7[ok].astype(np.int64), rv[ok].astype(np.int64),
                  rj[ok].astype(np.int64))
    l7 = np.load(os.path.join(OUT7, REF.format(tag="native4096")))[r7]
    lv = np.load(os.path.join(OUTV, REF.format(tag="native1280")))[rv]
    lj = np.load(os.path.join(OUTJ, REF.format(tag="native1664")))[rj]
    log(f"aligned confident rows: {len(l7):,}")
    return r7, l7, lv, lj


def best_match(a, b):
    df = (pd.DataFrame({"a": a, "b": b}).groupby(["a", "b"]).size()
          .reset_index(name="inter"))
    sa, sb = pd.Series(a).value_counts(), pd.Series(b).value_counts()
    df["J"] = df.inter / (df.a.map(sa) + df.b.map(sb) - df.inter)
    keep = df.loc[df.groupby("a").J.idxmax()].set_index("a")
    return keep[["b", "J"]]


def build_table(l7, lv, lj):
    mv, mj = best_match(l7, lv), best_match(l7, lj)
    t = pd.DataFrame({"size_7b_aligned": pd.Series(l7).value_counts().sort_index()})
    t["vith_partner"], t["J_vith"] = mv.b, mv.J
    t["vjepa2_partner"], t["J_vjepa2"] = mj.b, mj.J
    t["J_min"] = t[["J_vith", "J_vjepa2"]].min(axis=1)
    t["tier"] = np.where(
        (t.J_vith >= J_STRONG) & (t.J_vjepa2 >= J_STRONG), "STRONG",
        np.where((t.J_vith >= J_MOD) & (t.J_vjepa2 >= J_MOD), "MODERATE", "-"))
    t.index.name = "cluster_id"
    return t


def join_identity(t):
    s = pd.read_parquet(os.path.join(OUT7, "cluster_signatures_summary.parquet"))
    s = s.set_index("cluster_id")
    keep = [c for c in (
        "cluster_size", "dominant_typology_name", "typology_purity", "enrichment",
        "binom_q", "overall_cluster_confidence", "cross_paradigm_pass",
        "modally_separated", "spatial_coherence_score", "medoid_global_index",
        "consensus_co_association") if c in s.columns]
    t = t.join(s[keep], how="left")
    cpath = os.path.join(OUT7, "cross_method_consensus.parquet")
    if os.path.exists(cpath):
        c = pd.read_parquet(cpath).set_index("anchor_cluster_id")
        keep = [k for k in ("consensus_leiden_same_backbone",
                            "consensus_leiden_cross_backbone",
                            "consensus_density", "consensus_softmix") if k in c.columns]
        t = t.join(c[keep], how="left")
    # s11b nuisance flags (any per-cluster flag file)
    for p in glob.glob(os.path.join(OUT7, "*nuisance*cluster*.parquet")) + \
             glob.glob(os.path.join(OUT7, "nuisance_*.parquet")):
        try:
            nz = pd.read_parquet(p)
            idc = [c for c in nz.columns if "cluster" in c.lower()][:1]
            fl = [c for c in nz.columns if "flag" in c.lower() or "exclude" in c.lower()]
            if idc and fl:
                nz = nz.set_index(idc[0])[fl[:1]]
                nz.columns = ["nuisance_flag"]
                t = t.join(nz, how="left")
                log(f"nuisance flags joined from {os.path.basename(p)}")
                break
        except Exception as e:
            log(f"nuisance join skipped ({e})")
    if "nuisance_flag" not in t.columns:
        t["nuisance_flag"] = np.nan
    return t


def spatial_and_profiles(t, rows7, l7):
    """Sampled spatial footprint + LABES z-profile per atlas cluster."""
    man = pd.read_parquet(os.path.join(OUT7, "manifest.parquet"),
                          columns=["lv95_easting", "lv95_northing", "image_id"])
    E = man.lv95_easting.to_numpy(np.float64)
    N = man.lv95_northing.to_numpy(np.float64)
    lab_full = np.load(os.path.join(OUT7, REF.format(tag="native4096")))
    lpath = os.path.join(OUT7, "labes", "labes_enriched.parquet")
    lab_cols, lab_df = [], None
    if os.path.exists(lpath):
        import pyarrow.parquet as pq
        names = pq.ParquetFile(lpath).schema.names
        lab_cols = [c for c in names if c not in ("image_id", "global_index")
                    and not c.startswith("__")][:60]
        lab_df = pd.read_parquet(lpath, columns=lab_cols)
        num = lab_df.select_dtypes(include=[np.number])
        lab_cols = list(num.columns)
        gmean, gstd = num.mean(), num.std(ddof=0).replace(0, np.nan)
        lab_df = num
        log(f"LABES indicators loaded: {len(lab_cols)}")
    rng = np.random.default_rng(0)
    rows = []
    for cid in t.index:
        if t.loc[cid, "tier"] == "-":
            rows.append({}); continue
        idx = np.flatnonzero(lab_full == cid)
        if idx.size > SAMPLE_PER_CLUSTER:
            idx = rng.choice(idx, SAMPLE_PER_CLUSTER, replace=False)
        e, n = E[idx], N[idx]
        ce, cn = float(np.median(e)), float(np.median(n))
        r = np.hypot(e - ce, n - cn)
        rec = {"centroid_E": int(ce), "centroid_N": int(cn),
               "radius_p50_km": round(float(np.percentile(r, 50)) / 1000, 1),
               "radius_p90_km": round(float(np.percentile(r, 90)) / 1000, 1)}
        if lab_df is not None:
            z = ((lab_df.iloc[idx].mean() - gmean) / gstd).dropna()
            topz = z.reindex(z.abs().sort_values(ascending=False).index)[:LABES_HEADLINE]
            rec["labes_top_z"] = "; ".join(f"{k}={v:+.2f}" for k, v in topz.items())
        rec["_coords"] = (e[:5000], n[:5000])
        rows.append(rec)
    prof = pd.DataFrame(rows, index=t.index)
    return t.join(prof.drop(columns=["_coords"], errors="ignore")), \
        {cid: rows[i].get("_coords") for i, cid in enumerate(t.index) if rows[i]}


def draw_maps(t, coords):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(MAPS, exist_ok=True)
    sel = t[t.tier != "-"]
    fig, ax = plt.subplots(figsize=(9, 6))
    cmap = plt.get_cmap("tab20")
    for i, cid in enumerate(sel.index):
        c = coords.get(cid)
        if c is None:
            continue
        ax.scatter(c[0], c[1], s=0.4, alpha=0.4, color=cmap(i % 20),
                   label=f"c{cid} ({sel.loc[cid, 'tier'][0]})")
    ax.set_title("Cross-backbone persistent communities (sampled members, LV95)")
    ax.set_aspect("equal"); ax.legend(markerscale=12, fontsize=5, ncol=3)
    fig.savefig(os.path.join(MAPS, "overview.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)
    for cid in sel.index:
        c = coords.get(cid)
        if c is None:
            continue
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(c[0], c[1], s=0.5, alpha=0.5)
        ax.set_title(f"c{cid} — {str(t.loc[cid, 'dominant_typology_name'])[:48]} "
                     f"(J {t.loc[cid, 'J_vith']:.2f}/{t.loc[cid, 'J_vjepa2']:.2f})")
        ax.set_aspect("equal")
        fig.savefig(os.path.join(MAPS, f"cluster_{cid}.png"), dpi=140,
                    bbox_inches="tight")
        plt.close(fig)
    log(f"maps written: {len(sel)} + overview")


def gap_mode_context():
    out = []
    for var, od, tag in (("7b", OUT7, "native4096"),
                         ("vith16plus", OUTV, "native1280"),
                         ("vjepa2", OUTJ, "native1664")):
        p = os.path.join(od, "clusterability_report_manifoldnull.json")
        if os.path.exists(p):
            g = (json.load(open(p)) or {}).get("gap_statistic") or {}
            if g.get("readout") == "modes":
                out.append(f"{var}: gap={g.get('gap'):.5f} (s_k={g.get('s_k'):.5f}), "
                           f"n_modes={g.get('n_modes_above_flat_max_mean')}")
    return out


def write_atlas(t):
    os.makedirs(ATLAS, exist_ok=True)
    t.to_parquet(os.path.join(ATLAS, "atlas.parquet"))
    sel = t[t.tier != "-"].sort_values(["tier", "size_7b_aligned"],
                                       ascending=[True, False])
    md = ["# Cross-backbone persistence atlas",
          "",
          f"Anchor: 7b reference Leiden (k=100, snn_jaccard, res 1.0, seed 0); "
          f"partners via exact-coords alignment (confident rows). Tiers: STRONG "
          f"= best-match J>={J_STRONG} in BOTH vith16plus and vjepa2; MODERATE "
          f">= {J_MOD}. Same-backbone DR survival = s07e co-association across "
          f"the backbone's own DR baselines. Regenerated per run "
          f"(current-state); maps in maps/.", ""]
    modes = gap_mode_context()
    if modes:
        md += ["**Certified mode-persistence gap (V2) per backbone:** "
               + " | ".join(modes), ""]
    md += [f"**{(t.tier == 'STRONG').sum()} STRONG / "
           f"{(t.tier == 'MODERATE').sum()} MODERATE of {len(t)} communities**", ""]
    cols = ["tier", "size_7b_aligned", "vith_partner", "J_vith",
            "vjepa2_partner", "J_vjepa2", "consensus_leiden_same_backbone",
            "consensus_density", "dominant_typology_name", "typology_purity",
            "enrichment", "cross_paradigm_pass", "modally_separated",
            "nuisance_flag", "centroid_E", "centroid_N", "radius_p90_km"]
    cols = [c for c in cols if c in sel.columns]
    md += ["| " + " | ".join(["cluster"] + cols) + " |",
           "|" + "---|" * (len(cols) + 1)]
    for cid, r in sel.iterrows():
        cells = [f"c{cid}"]
        for c in cols:
            v = r[c]
            cells.append(f"{v:.3f}" if isinstance(v, float) and np.isfinite(v)
                         else str(v))
        md.append("| " + " | ".join(cells) + " |")
    md += ["", "## Dossiers", ""]
    for cid, r in sel.iterrows():
        md += [f"### c{cid} — {r.get('dominant_typology_name')} ({r.tier})",
               f"- members (aligned): {int(r.size_7b_aligned):,}; partners: "
               f"vith c{int(r.vith_partner)} (J={r.J_vith:.3f}), vjepa2 "
               f"c{int(r.vjepa2_partner)} (J={r.J_vjepa2:.3f})",
               f"- DR survival (same-backbone co-assoc): "
               f"{r.get('consensus_leiden_same_backbone', float('nan')):.3f}; "
               f"density paradigm: {r.get('consensus_density', float('nan')):.3f}; "
               f"softmix: {r.get('consensus_softmix', float('nan')):.3f}",
               f"- STL: purity={r.get('typology_purity', float('nan')):.3f}, "
               f"enrichment={r.get('enrichment', float('nan')):.2f}; gates: "
               f"cross_paradigm={r.get('cross_paradigm_pass')}, "
               f"modally_separated={r.get('modally_separated')}, "
               f"nuisance={r.get('nuisance_flag')}",
               f"- footprint: centroid LV95 ({r.get('centroid_E')}, "
               f"{r.get('centroid_N')}), r50={r.get('radius_p50_km')}km, "
               f"r90={r.get('radius_p90_km')}km — maps/cluster_{cid}.png",
               f"- medoid global_index: {r.get('medoid_global_index')}",
               f"- LABES top-z: {r.get('labes_top_z', 'n/a')}", ""]
    with open(os.path.join(ATLAS, "atlas.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    log(f"atlas written: {ATLAS}/atlas.md (+parquet, maps)")


def main():
    rows7, l7, lv, lj = aligned_labels()
    t = build_table(l7, lv, lj)
    t = join_identity(t)
    t, coords = spatial_and_profiles(t, rows7, l7)
    draw_maps(t, coords)
    write_atlas(t)


if __name__ == "__main__":
    main()
