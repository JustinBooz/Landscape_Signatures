#!/usr/bin/env python3
"""Render the accepted s07j graded-clustering synthesis from stored outputs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm


ROOT = Path(__file__).resolve().parents[2]
GRAPH = ROOT / "graph_pipeline"
OUT = ROOT / "v2" / "figures" / "graded_clustering_concordance_2026-09-22"
DIRS = {
    "7b_v2": GRAPH / "outputs_v2_7b",
    "vitl_v2": GRAPH / "outputs_v2_vitl",
    "vjepa2_v2": GRAPH / "outputs_v2_vjepa2",
    "aim_v2": GRAPH / "outputs_v2_aim",
}
LABEL = {
    "7b_v2": "DINOv3-7B",
    "vitl_v2": "DINOv3-ViT-L",
    "vjepa2_v2": "V-JEPA2",
    "aim_v2": "AIM-7B\n(control)",
}
COLOR = {
    "7b_v2": "#3568a8",
    "vitl_v2": "#68a6d8",
    "vjepa2_v2": "#d17a35",
    "aim_v2": "#888888",
}


def load():
    summaries = {}
    sources = {}
    methods = {}
    for variant, directory in DIRS.items():
        summaries[variant] = json.load(open(directory / "graded_concordance_summary.json"))
        sources[variant] = pd.read_parquet(directory / "graded_concordance_source_methods.parquet")
        methods[variant] = pd.read_parquet(directory / "cross_method_consensus_methods.parquet")
    return summaries, sources, methods


def ami_matrix(methods, order):
    values = {(a, a): [1.0] for a in order}
    for anchor, frame in methods.items():
        q = frame.loc[frame["paradigm"].eq("leiden")]
        for r in q.itertuples():
            partner = r.variant
            if partner in order and partner != anchor:
                key = tuple(sorted((anchor, partner)))
                values.setdefault(key, []).append(float(r.ami_vs_anchor))
    mat = np.full((len(order), len(order)), np.nan)
    text = np.full((len(order), len(order)), "", dtype=object)
    for i, a in enumerate(order):
        for j, b in enumerate(order):
            vals = values.get((a, b), values.get(tuple(sorted((a, b))), []))
            if vals:
                mat[i, j] = float(np.mean(vals))
                text[i, j] = f"{np.mean(vals):.3f}"
    return mat, text


def row_weighted(group, column):
    v = group[column].to_numpy(float)
    w = group["n_members"].to_numpy(float)
    ok = np.isfinite(v)
    return float(np.average(v[ok], weights=w[ok]))


def main():
    summaries, sources, methods = load()
    order = ["7b_v2", "vitl_v2", "vjepa2_v2", "aim_v2"]
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12,
        "axes.labelsize": 10, "figure.titlesize": 16, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5), constrained_layout=True)
    fig.suptitle("Graded clustering concordance across four vision backbones", weight="bold")

    # A: whole-partition AMI.
    ax = axes[0, 0]
    mat, txt = ami_matrix(methods, order)
    im = ax.imshow(mat, vmin=0.35, vmax=0.75, cmap="Blues")
    for i in range(len(order)):
        for j in range(len(order)):
            if txt[i, j]:
                ax.text(j, i, txt[i, j], ha="center", va="center",
                        color="white" if mat[i, j] > 0.62 else "#17202a", weight="bold")
    ax.set_xticks(range(len(order)), [LABEL[x] for x in order], rotation=25, ha="right")
    ax.set_yticks(range(len(order)), [LABEL[x] for x in order])
    ax.set_title("A  Whole-partition agreement (AMI)", loc="left", weight="bold")
    ax.set_xlabel("Mean of available anchor directions")
    for pos in (-0.5, 3.5):
        ax.axhline(pos, color="#555555", lw=1.4)
        ax.axvline(pos, color="#555555", lw=1.4)
    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02, label="Adjusted mutual information")

    # B: per-peer within vs cross source recovery, directional by anchor.
    ax = axes[0, 1]
    records = []
    for anchor in order:
        g = sources[anchor]
        g = g.loc[(g["axis"] == "peer_leiden") & (g["nuisance_field"] == "source")]
        for method, h in g.groupby("method_key"):
            partner = method.split(":", 1)[0]
            records.append({"anchor": anchor, "partner": partner,
                            "within": row_weighted(h, "within_coassociation"),
                            "cross": row_weighted(h, "cross_coassociation")})
    records.sort(key=lambda r: (r["anchor"] == "aim_v2", -r["cross"]))
    y = np.arange(len(records))
    for i, r in enumerate(records):
        c = COLOR[r["anchor"]]
        ax.plot([r["cross"], r["within"]], [i, i], color=c, lw=2.5, alpha=0.8)
        ax.scatter(r["cross"], i, s=48, color=c, zorder=3, label="cross source" if i == 0 else None)
        ax.scatter(r["within"], i, s=58, facecolor="white", edgecolor=c, linewidth=2,
                   zorder=3, label="within source" if i == 0 else None)
    ax.set_yticks(y, [f"{LABEL[r['anchor']].replace(chr(10), ' ')} → "
                      f"{LABEL[r['partner']].replace(chr(10), ' ')}" for r in records])
    ax.invert_yaxis()
    ax.set_xlim(0, 0.56)
    ax.set_xlabel("Co-association among members of one anchor community")
    ax.set_title("B  Capture-conditioned local recovery", loc="left", weight="bold")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", alpha=0.2)

    # C: row coverage at the common descriptive 0.5 reference.
    ax = axes[1, 0]
    metric_order = ["seed_stability", "hdbscan_best_jaccard",
                    "consensus_comparable", "mean_top_responsibility"]
    metric_label = ["Leiden seed\nstability", "HDBSCAN best\nJaccard",
                    "Comparable-pool\nco-association", "Modal\nresponsibility"]
    data = np.full((len(order), len(metric_order)), np.nan)
    for i, variant in enumerate(order):
        lookup = {r["metric"]: r for r in summaries[variant]["selected_thresholds"]}
        for j, metric in enumerate(metric_order):
            if metric in lookup:
                data[i, j] = lookup[metric]["row_share"]
    display = np.where(data > 0, data, np.nan)
    hm = ax.imshow(display, cmap="YlGnBu", norm=LogNorm(vmin=1e-4, vmax=1.0), aspect="auto")
    for i in range(len(order)):
        for j in range(len(metric_order)):
            val = data[i, j]
            label = "0" if val == 0 else ("NA" if not np.isfinite(val) else f"{val:.1%}")
            ax.text(j, i, label, ha="center", va="center", weight="bold",
                    color="white" if np.isfinite(val) and val > 0.12 else "#17202a")
    ax.set_xticks(range(len(metric_order)), metric_label)
    ax.set_yticks(range(len(order)), [LABEL[x] for x in order])
    ax.set_title("C  Effective-row coverage at the 0.5 reference", loc="left", weight="bold")
    fig.colorbar(hm, ax=ax, fraction=0.045, pad=0.02, label="Share of effective rows (log colour scale)")

    # D: cross recovery plus the capture gap, aggregated across eligible peer labelings.
    ax = axes[1, 1]
    fields = ["source", "camera_type", "fov_binned"]
    field_label = ["Source", "Camera", "FOV"]
    x = np.arange(len(order))
    width = 0.24
    hatches = [None, "//", "xx"]
    for fi, field in enumerate(fields):
        cross, gap = [], []
        for variant in order:
            rows = [r for r in summaries[variant]["source_stratified"]
                    if r["axis"] == "peer_leiden" and r["field"] == field]
            cross.append(rows[0]["row_weighted_mean_cross"])
            gap.append(rows[0]["row_weighted_mean_gap"])
        xpos = x + (fi - 1) * width
        ax.bar(xpos, cross, width, color="#4f86c6", alpha=0.9,
               label="cross" if fi == 0 else None)
        ax.bar(xpos, gap, width, bottom=cross, color="#f0b56b", edgecolor="#8a5a24",
               hatch=hatches[fi], alpha=0.9,
               label="within − cross" if fi == 0 else None)
        for xx, total in zip(xpos, np.array(cross) + np.array(gap)):
            ax.text(xx, total + 0.008, field_label[fi], rotation=90, ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, [LABEL[v] for v in order])
    ax.set_ylim(0, 0.42)
    ax.set_ylabel("Row-weighted peer co-association")
    ax.set_title("D  Peer recovery decomposed by capture field", loc="left", weight="bold")
    ax.legend(frameon=False, ncol=2, loc="upper center")
    ax.grid(axis="y", alpha=0.2)

    fig.text(0.01, -0.035,
             "Fixed full-corpus partitions; effective communities have ≥100 rows. "
             "AIM is a one-directional control. Cross-source recovery is not leave-one-source-out reclustering. "
             "Panel C uses 0.5 only as a shared descriptive reference; it is not a new gate.",
             fontsize=9, color="#333333")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT.with_suffix(".png"), dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    print(OUT.with_suffix(".png"))
    print(OUT.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
