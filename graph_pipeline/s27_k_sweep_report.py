#!/usr/bin/env python
"""s27_k_sweep_report — full K=2..48 zone sweep + per-K validation/attribution.

For each backbone x variant: rebuild the certified zones tree (deterministic),
cut at EVERY K in 2..48, and score each cut against
  landscape references: STL-39 types, STL Naturraum-5, road-density quartiles
  capture metadata:     dominant source, dominant capture month
The comparison the language run needs: at a given K, zones must align with
landscape references well above capture metadata — otherwise the zoning is
partly a camera map and captions would characterize the fleet, not the land.

Outputs per backbone: variety_field/<tag>/zones_fullk.parquet (all cuts),
zones_k_curves.parquet (AMI vs K per reference). Global: figures per
backbone x variant (7x7 K-ladders) + a 3x3 curve chart.
CPU only; ~10 min.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s27_segment as S  # noqa: E402

B = os.path.dirname(os.path.abspath(__file__))
BK = [("7b_v2", "outputs_v2_7b", "native4096", "DINOv3 7B"),
      ("aim_v2", "outputs_v2_aim", "native4096", "AIM 7B"),
      ("vjepa2_v2", "outputs_v2_vjepa2", "native1664", "V-JEPA 2")]
KS = list(range(2, 49))
FIG_DIR = "/home/jubooz/landscape_signatures/v2/figures"


def log(m):
    print(f"[ksweep] {m}", flush=True)


def features_for(od, tag):
    """Reproduce stage_zones' feature construction exactly."""
    out_dir = f"{B}/{od}/variety_field/{tag}"
    F = pd.read_parquet(f"{out_dir}/variety_field_sites.parquet")
    logpr = np.log(F.variety_pr.to_numpy(np.float64))
    AP = pd.read_parquet(f"{out_dir}/variety_field_appearance.parquet")
    means = np.load(f"{out_dir}/variety_field_site_means_fp16.npy").astype(np.float32)
    sid_to_row = pd.Series(np.arange(len(AP)), index=AP.site_id)
    Msite = means[sid_to_row.reindex(F.site_id).to_numpy()]
    Mc = Msite - Msite.mean(0, keepdims=True)
    _, _, Vt = np.linalg.svd(Mc, full_matrices=False)
    P8 = Mc @ Vt[:8].T
    f_dim = (logpr / max(logpr.std(), 1e-12))[:, None]
    f_app = P8 / P8.std(0) / np.sqrt(8.0)
    return F, {"z_dim": f_dim, "z_grad": f_app,
               "z_joint": np.hstack([f_dim, f_app])}


def site_refs(F, od):
    """Per-site references: STL type/Naturraum, road quartile, dominant
    source + month (from scene representatives within the disc)."""
    import geopandas as gpd
    from shapely.geometry import Point
    from scipy.spatial import cKDTree
    import pyarrow.parquet as pq
    stl = gpd.read_file(f"{B}/geodata/STL/landschaftstypologie_extracted/Shape/"
                        "Landschaftstypologie_Schweiz.shp").to_crs("EPSG:2056")
    pts = gpd.GeoDataFrame(F[["site_id"]],
                           geometry=[Point(xy) for xy in zip(F.e, F.n)],
                           crs="EPSG:2056")
    J = gpd.sjoin(pts, stl[["TYP_NR", "NATURRAUM", "geometry"]], how="left",
                  predicate="within")
    J = J[~J.index.duplicated(keep="first")]
    refs = pd.DataFrame({"site_id": F.site_id.to_numpy(),
                         "stl39": J.TYP_NR.to_numpy(),
                         "naturraum5": J.NATURRAUM.to_numpy()})
    rd = F.road_density.to_numpy(np.float64)
    refs["road_q4"] = pd.qcut(pd.Series(rd), 4, labels=False,
                              duplicates="drop").to_numpy()
    man_path = f"{B}/{od}/manifest.parquet"
    avail = set(pq.ParquetFile(man_path).schema_arrow.names)
    cols = ["lv95_easting", "lv95_northing", "source"] + \
        (["capture_date"] if "capture_date" in avail else [])
    man = pd.read_parquet(man_path, columns=cols)
    ok = man.lv95_easting.notna().to_numpy()
    e = man.lv95_easting.to_numpy(np.float64)[ok]
    n = man.lv95_northing.to_numpy(np.float64)[ok]
    src = man.source.astype("category").cat.codes.to_numpy(np.int16)[ok]
    mon = None
    if "capture_date" in man:
        mon = pd.to_datetime(man.capture_date[ok], errors="coerce").dt.month \
            .fillna(0).to_numpy(np.int8)
    del man
    tree = cKDTree(np.column_stack([e, n]))
    dom_src = np.full(len(F), -1, np.int16)
    dom_mon = np.full(len(F), -1, np.int8)
    for i, r in enumerate(F.itertuples()):
        idx = tree.query_ball_point([r.e, r.n], 3500.0)
        if not idx:
            continue
        idx = np.asarray(idx)
        dom_src[i] = np.bincount(src[idx]).argmax()
        if mon is not None:
            mm = mon[idx]
            mm = mm[mm > 0]
            if len(mm):
                dom_mon[i] = np.bincount(mm).argmax()
    refs["dom_source"] = dom_src
    refs["dom_month"] = dom_mon
    return refs


def main():
    from sklearn.metrics import adjusted_mutual_info_score as ami
    curves_all = {}
    for v, od, tag, bname in BK:
        out_dir = f"{B}/{od}/variety_field/{tag}"
        F, feats = features_for(od, tag)
        pos = {(int(a), int(b)): i
               for i, (a, b) in enumerate(zip(F.gx, F.gy))}
        nbr = S._neighbors(pos)
        refs = site_refs(F, od)
        cols = {"site_id": F.site_id, "gx": F.gx, "gy": F.gy,
                "e": F.e, "n": F.n}
        rows = []
        for var, X in feats.items():
            log(f"{v} {var}: tree")
            tree = S.ward_tree(X, nbr)
            for K in KS:
                L = S.zone_labels(len(F), tree, K)
                cols[f"zone_{var}_k{K}"] = L
                rec = {"backbone": v, "variant": var, "K": K}
                m = refs.stl39.notna().to_numpy()
                rec["ami_stl39"] = ami(L[m], refs.stl39[m].astype(int))
                rec["ami_naturraum5"] = ami(L[m], refs.naturraum5[m])
                rec["ami_road_q4"] = ami(L, refs.road_q4)
                rec["ami_source"] = ami(L, refs.dom_source)
                rec["ami_month"] = ami(L[refs.dom_month.to_numpy() > 0],
                                       refs.dom_month[refs.dom_month > 0])
                rows.append(rec)
        pd.DataFrame(cols).to_parquet(f"{out_dir}/zones_fullk.parquet",
                                      index=False)
        C = pd.DataFrame(rows)
        C.to_parquet(f"{out_dir}/zones_k_curves.parquet", index=False)
        curves_all[v] = C
        log(f"{v}: wrote zones_fullk + zones_k_curves")

    # ---- curve chart: 3 backbones x 3 variants ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    REFS = [("ami_stl39", "STL-39", "#2a78d6"),
            ("ami_naturraum5", "Naturraum-5", "#1baf7a"),
            ("ami_road_q4", "urbanity (road q4)", "#4a3aa7"),
            ("ami_source", "capture source", "#e34948"),
            ("ami_month", "capture month", "#eb6834")]
    fig, axes = plt.subplots(3, 3, figsize=(15.5, 10.5), facecolor="white",
                             sharex=True, sharey=True)
    for r, (v, od, tag, bname) in enumerate(BK):
        C = curves_all[v]
        for c, var in enumerate(("z_dim", "z_grad", "z_joint")):
            ax = axes[r][c]
            sub = C[C.variant == var]
            for col, lab, color in REFS:
                ax.plot(sub.K, sub[col], color=color, lw=1.8,
                        label=lab if (r == 0 and c == 0) else None)
            ax.set_title(f"{bname} · {var[2:]}", fontsize=10, color="#1a1a19")
            ax.grid(alpha=0.25, lw=0.5)
            if r == 2:
                ax.set_xlabel("K")
            if c == 0:
                ax.set_ylabel("AMI vs reference")
    fig.legend(loc="upper center", ncol=5, fontsize=9.5, frameon=False,
               bbox_to_anchor=(0.5, 0.985))
    fig.suptitle("Zone validation and attribution across the full K sweep — "
                 "landscape references (blues/greens) vs capture metadata (reds)",
                 fontsize=12.5, color="#1a1a19", y=1.02)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(f"{FIG_DIR}/dimzones_k_curves_2026-08-13.png", dpi=140,
                facecolor="white", bbox_inches="tight")
    plt.close(fig)
    log("wrote curve chart")

    # ---- full K ladders, 9 figures ----
    SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300",
             "#4a3aa7", "#e34948", "#86b6ef", "#f0a180", "#7fd4b2", "#f5c96a",
             "#f2b8cd", "#66b366", "#9085e9", "#f0a3a2", "#1c5cab", "#b34715",
             "#0f7a52", "#a06e00", "#5a6c8f", "#c78f5a", "#4f9b8a", "#b0a04f"]
    for v, od, tag, bname in BK:
        A = pd.read_parquet(f"{B}/{od}/variety_field/{tag}/zones_fullk.parquet")
        rep = json.load(open(f"{B}/{od}/variety_field/{tag}/dimzones_report.json"))
        for var in ("z_dim", "z_grad", "z_joint"):
            kstar = rep[f"Z{var[1:]}"]["K"] if f"Z{var[1:]}" in rep else \
                rep.get(var.replace("z_", "Z_"), {}).get("K", 48)
            fig, axes = plt.subplots(7, 7, figsize=(16, 13), facecolor="white")
            for i, ax in enumerate(axes.ravel()):
                if i >= len(KS):
                    ax.axis("off")
                    continue
                K = KS[i]
                lab = A[f"zone_{var}_k{K}"].to_numpy()
                order = pd.Series(lab).value_counts().index.to_list()
                cmap = {rg: SLOTS[j % len(SLOTS)] for j, rg in enumerate(order)}
                ax.scatter(A.e / 1000, A.n / 1000, s=0.7,
                           c=[cmap[l] for l in lab], marker="s", linewidths=0)
                ax.set_aspect("equal")
                ax.set_xticks([])
                ax.set_yticks([])
                for s_ in ax.spines.values():
                    s_.set_color("#e8e8e8")
                flag = "" if K <= kstar else " †"
                ax.set_title(f"K={K}{flag}", fontsize=7.5, color="#1a1a19",
                             pad=1.5)
            fig.suptitle(f"{bname} — {var[2:]} zones, full sweep K=2..48 "
                         f"(† = beyond certified K*={kstar})",
                         fontsize=12, color="#1a1a19", y=0.995)
            fig.tight_layout(rect=[0, 0, 1, 0.98])
            out = f"{FIG_DIR}/dimzones_fullladder_{v.split('_')[0]}_{var}_2026-08-13.png"
            fig.savefig(out, dpi=110, facecolor="white")
            plt.close(fig)
            log(f"wrote {os.path.basename(out)}")


if __name__ == "__main__":
    main()
