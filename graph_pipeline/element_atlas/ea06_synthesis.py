#!/usr/bin/env python
"""ea06 — synthesis: one row per element (element_atlas.parquet) merging tiers,
support, nuisance/seed badges, geographic membership summary, measured terms,
and descriptive cluster composition; the ranked per-element sheets (markdown +
a field raster PNG with CH occlusion + distance-to-data fade); the plates
(composition per zone rung, layer contrast, unnamed structure); atlas_report.
Nothing here is a test — every verdict was fixed upstream in ONE family each.
Ranking orders reporting, never filters. Skips if element_atlas.parquet exists."""
from __future__ import annotations
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from ea_common import REPO, atlas_dir, load_registration, log, require_battery

STEP = "ea06"


def _summarise_membership(mem, reg):
    """Per element: n members per layer, best (layer,class,lift) and zone-rung
    membership strings. Only `member` rows count."""
    m = mem[mem.member]
    if not len(m):
        cols = ["element", "top_layer", "top_class", "top_log2_lift", "top_q", "n_member_total"]
        cols += [f"member_zone_k{K}" for K in reg["signature_frame"]["zone_rungs"]]
        return pd.DataFrame({c: [] for c in cols})
    g = m.groupby("element")
    top = m.loc[g.log2_lift.idxmax(), ["element", "layer", "class_label", "log2_lift", "q"]]
    top = top.rename(columns={"layer": "top_layer", "class_label": "top_class",
                              "log2_lift": "top_log2_lift", "q": "top_q"})
    n_by_layer = m.pivot_table(index="element", columns="layer", values="member",
                               aggfunc="sum", fill_value=0)
    n_by_layer.columns = [f"n_member_{c}" for c in n_by_layer.columns]
    zones = {}
    for K in reg["signature_frame"]["zone_rungs"]:
        col = f"zone_k{K}"
        z = m[m.layer == col].sort_values("log2_lift", ascending=False)
        zones[f"member_{col}"] = z.groupby("element").class_label.apply(
            lambda s: ",".join(str(int(v)) for v in s[:8]))
    out = top.merge(n_by_layer, left_on="element", right_index=True, how="left")
    out["n_member_total"] = g.size().reindex(out.element).to_numpy()
    for k, v in zones.items():
        out[k] = v.reindex(out.element).fillna("").to_numpy()
    return out


def _raster(adir, reg, cells, F, ai, ch_mask, grid, out_png, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.ndimage import distance_transform_edt, gaussian_filter
    gx, gy, W, H, x0, y0 = grid
    obs = np.zeros((H, W), np.float32); wgt = np.zeros((H, W), np.float32)
    v = F[:, ai].astype(np.float32)
    obs[gy, gx] = v; wgt[gy, gx] = 1
    s = float(reg["sheets"]["raster"]["smooth_sigma_cells"])
    num = gaussian_filter(obs, s); den = gaussian_filter(wgt, s)
    sm = np.where(den > 1e-3, num / np.maximum(den, 1e-6), np.nan)
    dist = distance_transform_edt(wgt == 0) * reg["lattice"]["cell_m"] / 1000.0
    alpha = np.clip(1 - dist / float(reg["sheets"]["raster"]["fade_km"]), 0, 1)
    alpha = alpha * ch_mask
    lo, hi = np.nanquantile(v, [0.02, 0.98])
    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=110)
    ax.set_facecolor("black"); fig.patch.set_facecolor("black")
    im = ax.imshow(sm, origin="lower", cmap="magma", vmin=lo, vmax=hi if hi > lo else lo + 1e-6,
                   alpha=alpha, interpolation="nearest",
                   extent=[x0, x0 + W * reg["lattice"]["cell_m"], y0, y0 + H * reg["lattice"]["cell_m"]])
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, color="white", fontsize=9, loc="left")
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
    cb.ax.yaxis.set_tick_params(color="white", labelcolor="white", labelsize=7)
    fig.savefig(out_png, bbox_inches="tight", facecolor="black"); plt.close(fig)


def _ch_mask(grid, cell_m):
    """1 inside CH, 0 outside — the occlusion contract on every map payload."""
    gx, gy, W, H, x0, y0 = grid
    p = os.path.join(REPO, "geodata", "switzerland.geojson")
    if not os.path.exists(p):
        return np.ones((H, W), np.float32)
    import geopandas as gpd, shapely
    geom = gpd.read_file(p).to_crs(2056).union_all(); shapely.prepare(geom)
    xs = x0 + (np.arange(W) + 0.5) * cell_m; ys = y0 + (np.arange(H) + 0.5) * cell_m
    X, Y = np.meshgrid(xs, ys)
    pts = shapely.points(X.ravel(), Y.ravel())
    return shapely.contains(geom, pts).reshape(H, W).astype(np.float32)


def run(variant, reg, force=False, synthetic_root=None, adir=None, battery_mode=False,
        n_sheets=None, no_rasters=False):
    adir = adir or atlas_dir(variant)
    out_p = os.path.join(adir, "element_atlas.parquet")
    if os.path.exists(out_p) and not force:
        log(STEP, f"SKIP (exists) {out_p}"); return 0
    if not battery_mode:
        require_battery(STEP, synthetic_root)
    t0 = time.time()
    el = pd.read_parquet(os.path.join(adir, "elements.parquet"))
    mem = pd.read_parquet(os.path.join(adir, "membership.parquet"))
    lang = pd.read_parquet(os.path.join(adir, "language.parquet"))
    terms_p = os.path.join(adir, "terms.parquet")
    terms = pd.read_parquet(terms_p) if os.path.exists(terms_p) else pd.DataFrame()
    comp_p = os.path.join(adir, "composition.parquet")
    comp = pd.read_parquet(comp_p) if os.path.exists(comp_p) else pd.DataFrame()
    A = el.copy()
    ms = _summarise_membership(mem, reg)
    A = A.merge(ms, on="element", how="left")
    A["n_member_total"] = A.n_member_total.fillna(0).astype(int)
    A["tested_geographic"] = A.element.isin(mem.element[np.isfinite(mem.p)])
    lcols = ["element", "badge"] + [c for c in ("max_consensus_z", "p", "q", "nameable", "top_term",
                                                "n_positives") if c in lang]
    lg = lang[lcols].rename(columns={c: f"lang_{c}" for c in lcols if c != "element"})
    A = A.merge(lg, on="element", how="left")
    if len(terms):
        tt = terms.sort_values("z_consensus", ascending=False).groupby("element").term.apply(
            lambda s: "; ".join(s[:8]))
        A["terms_top8"] = A.element.map(tt).fillna("")
    else:
        A["terms_top8"] = ""
    if len(comp):
        cc = comp.sort_values("share_over_base", ascending=False).groupby("element").head(3)
        cc = cc.groupby("element").apply(
            lambda d: "; ".join(f"c{int(r.cluster)}:{r.share_over_base:.1f}x" for r in d.itertuples()))
        A["composition_top3"] = A.element.map(cc).fillna("")
    A["badges"] = A.apply(lambda r: ",".join(b for b, on in (
        ("nuisance_suspect", r.nuisance_suspect), ("sparse", r.sparse_element), ("dead", r.dead),
        ("seed_stability_unverified", r.seed_stability_unverified),
        ("geographic_member", r.n_member_total > 0),
        ("term_associated", bool(r.get("lang_nameable", False)) if pd.notna(r.get("lang_nameable", np.nan)) else False)
    ) if on), axis=1)
    order_cols = [c if c != "n_firing_frames" else "n_firing" for c in reg["sheets"]["order"]]
    A = A.sort_values(order_cols, ascending=[True, False, False]).reset_index(drop=True)
    A["rank"] = np.arange(1, len(A) + 1)
    A.to_parquet(out_p, index=False)
    # plates
    pdir = os.path.join(adir, "plates"); os.makedirs(pdir, exist_ok=True)
    for K in reg["signature_frame"]["zone_rungs"]:
        col = f"zone_k{K}"
        z = mem[(mem.layer == col) & mem.member].sort_values(["class_label", "log2_lift"],
                                                              ascending=[True, False])
        z.to_parquet(os.path.join(pdir, f"composition_{col}.parquet"), index=False)
    lc = mem[mem.member].groupby(["layer", "class_label"]).agg(
        n_elements=("element", "size"), mean_lift=("log2_lift", "mean")).reset_index()
    lc.to_parquet(os.path.join(pdir, "layer_contrast.parquet"), index=False)
    un = A[(A.n_member_total > 0) & (A.lang_badge.astype(str) != "term-associated")]
    un.to_parquet(os.path.join(pdir, "unnamed_structure.parquet"), index=False)
    # sheets + rasters
    sdir = os.path.join(adir, "sheets"); rdir = os.path.join(adir, "rasters")
    os.makedirs(sdir, exist_ok=True); os.makedirs(rdir, exist_ok=True)
    n_sheets = int(n_sheets if n_sheets is not None else reg["sheets"]["n_sheets"])
    sel = A.head(n_sheets)
    sel = pd.concat([sel, A[(A.tier == "T1") & ~A.element.isin(sel.element)]])
    cells = pd.read_parquet(os.path.join(adir, "cells.parquet"))
    F = np.load(os.path.join(adir, "fields", "field_mean_resid.npy"), mmap_mode="r")
    gx = cells.gx.to_numpy(); gy = cells.gy.to_numpy()
    x0, y0 = int(gx.min()), int(gy.min())
    grid = (gx - x0, gy - y0, int(gx.max() - x0 + 1), int(gy.max() - y0 + 1),
            x0 * reg["lattice"]["cell_m"], y0 * reg["lattice"]["cell_m"])
    ch = _ch_mask(grid, reg["lattice"]["cell_m"]) if not no_rasters else None
    atom_of = dict(zip(el.element, el.atom))
    for r in sel.itertuples():
        e = r.element; a = int(atom_of[e]); safe = e.replace(":", "_")
        png = os.path.join(rdir, f"{safe}.png")
        if not no_rasters and not os.path.exists(png):
            _raster(adir, reg, cells, F, a, ch, grid, png,
                    f"{e}  tier {r.tier}  rank {r.rank}  capture-residualized cell field")
        mm = mem[(mem.element == e) & mem.member].sort_values("log2_lift", ascending=False)
        tm = terms[terms.element == e].head(15) if len(terms) else pd.DataFrame()
        cp = comp[comp.element == e].sort_values("share_over_base", ascending=False).head(6) if len(comp) else pd.DataFrame()
        lines = [f"# {e}", "",
                 f"rank {r.rank} · tier {r.tier} ({r.tier_basis}) · n_firing {r.n_firing:,} · "
                 f"freq {r.freq:.2e} · badges: {r.badges or 'none'}", "",
                 f"![field](../rasters/{safe}.png)" if not no_rasters else "", "",
                 "## Geographic membership (one BH family, q ≤ %s, |log2 lift| ≥ %s)" % (
                     reg["families"]["geographic"]["q"], reg["families"]["geographic"]["effect_floor_log2_lift"]),
                 "", "| layer | class | log2 lift | z | q | cells |", "|---|---|---|---|---|---|"]
        lines += [f"| {x.layer} | {int(x.class_label)} | {x.log2_lift:+.2f} | {x.z:+.1f} | {x.q:.1e} | {x.n_cells} |"
                  for x in mm.head(25).itertuples()] or ["| — | no member class | | | | |"]
        lines += ["", "## Measured terms (caption terms verbatim; consensus = min z over models)", "",
                  f"badge: {r.lang_badge}", ""]
        if len(tm):
            mcols = [c for c in tm.columns if c.startswith("z_") and c != "z_consensus"]
            lines += ["| term | z consensus | " + " | ".join(c[2:] for c in mcols) + " |",
                      "|---|---|" + "---|" * len(mcols)]
            lines += [f"| {x.term} | {x.z_consensus:.1f} | " + " | ".join(
                f"{getattr(x, c):.1f}" if pd.notna(getattr(x, c)) else "—" for c in mcols) + " |"
                for x in tm.itertuples()]
        else:
            lines += ["(no term at z ≥ %s)" % reg["language"]["report_z_min"]]
        lines += ["", "## Cluster composition (descriptive — shares, no test)", ""]
        lines += [f"- cluster {int(x.cluster)}: share {x.mass_share:.3f} ({x.share_over_base:.1f}× base), "
                  f"{int(x.n_firing_in_cluster):,} firing frames" for x in cp.itertuples()] or ["- (no composition file)"]
        with open(os.path.join(sdir, f"{safe}.md"), "w") as f:
            f.write("\n".join(lines) + "\n")
    rep = {"variant": variant, "n_elements": int(len(A)),
           "tiers": A.tier.value_counts().to_dict(),
           "n_powered": int(A.powered.sum()), "n_tested_geographic": int(A.tested_geographic.sum()),
           "n_geographic_member": int((A.n_member_total > 0).sum()),
           "n_term_associated": int((A.lang_badge.astype(str) == "term-associated").sum()),
           "n_unnamed_structure": int(len(un)),
           "n_sheets": int(len(sel)), "seconds": time.time() - t0}
    with open(os.path.join(adir, "atlas_report.json"), "w") as f:
        json.dump(rep, f, indent=1)
    md = ["# Element Atlas — report", "", f"variant {variant}; {rep['n_elements']:,} elements; tiers {rep['tiers']}",
          f"powered {rep['n_powered']:,}; tested (geographic family) {rep['n_tested_geographic']:,}; "
          f"with ≥1 member class {rep['n_geographic_member']:,}",
          f"term-associated {rep['n_term_associated']:,}; geographic-but-unnamed {rep['n_unnamed_structure']:,}",
          f"sheets rendered {rep['n_sheets']}", "", "Ranking orders reporting, never filters. "
          "Terms are measured caption terms verbatim; no element is named."]
    with open(os.path.join(adir, "atlas_report.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    log(STEP, f"{rep} -> {out_p}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--n-sheets", type=int, default=None)
    ap.add_argument("--no-rasters", action="store_true")
    a = ap.parse_args()
    reg = load_registration()
    return run(a.variant or reg["anchor_variant"], reg, a.force, n_sheets=a.n_sheets,
               no_rasters=a.no_rasters)


if __name__ == "__main__":
    raise SystemExit(main())
