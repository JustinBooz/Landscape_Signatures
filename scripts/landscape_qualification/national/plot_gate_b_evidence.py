#!/usr/bin/env python3
"""Render three descriptive Gate B figures from accepted small JSON checkpoints.

No feature arrays, fitted models, or inferential statistics are read or computed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
SOURCES = {
    "stl": ROOT / "v2/qualification_stl_variance_checkpoint_20261228.json",
    "mapped": ROOT / "v2/qualification_national_mapped_variance_checkpoint_20261228.json",
    "transfer": ROOT / "v2/qualification_type_direction_transfer_checkpoint_20261228.json",
    "repeat": ROOT / "v2/qualification_cached_repeat_checkpoint_20261228.json",
}
DEFAULT_OUT = Path(
    "/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/"
    "gate_b_figures_20261228"
)
NAVY = "#19364a"
TEAL = "#238b88"
ORANGE = "#e5a24b"
GREY = "#546473"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def setup() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "svg.fonttype": "none",
        }
    )


def save(fig: plt.Figure, out: Path, stem: str) -> list[Path]:
    paths = [out / f"{stem}.svg", out / f"{stem}.png"]
    fig.savefig(paths[0], bbox_inches="tight")
    fig.savefig(paths[1], dpi=180, bbox_inches="tight")
    plt.close(fig)
    return paths


def mapped_figure(stl: dict, mapped: dict, out: Path) -> list[Path]:
    rows = [
        ("STL categories", stl["categories"], stl["eligible_cells"], stl["equal_cell_within_share"], 1 - stl["equal_cell_within_share"]),
    ]
    names = {
        "agroscope_agri": "Agroscope agricultural",
        "opal_sub": "OPAL subtypes",
        "opal_main": "OPAL main types",
        "stl_naturraum": "STL natural regions",
        "biogeo_12": "Biogeographic (12)",
        "biogeo_6": "Biogeographic (6)",
    }
    assert len(mapped["layers"]) == 6
    rows.extend(
        (names[x["layer"]], x["categories"], x["cells"], x["equal_cell_within_share"], x["equal_cell_between_share"])
        for x in mapped["layers"]
    )
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    fig.subplots_adjust(left=0.27, right=0.94, top=0.81, bottom=0.25)
    y = np.arange(len(rows))
    within = np.array([r[3] * 100 for r in rows])
    between = np.array([r[4] * 100 for r in rows])
    assert np.allclose(within + between, 100, atol=1e-10)
    ax.barh(y, within, color=TEAL, height=0.62, label="Within mapped type")
    ax.barh(y, between, left=within, color=ORANGE, height=0.62, label="Between mapped types")
    ax.set_yticks(y, [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xticks(np.arange(0, 101, 20), [f"{v}%" for v in range(0, 101, 20)])
    ax.set_xlabel("Share of variation among eligible cell means, equal cell weight")
    ax.grid(axis="x", alpha=0.16)
    ax.set_axisbelow(True)
    for i, (_, categories, cells, _, _) in enumerate(rows):
        ax.text(within[i] / 2, i, f"{within[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold")
        ax.text(within[i] + between[i] / 2, i, f"{between[i]:.1f}%", ha="center", va="center", color=NAVY)
        ax.text(101.5, i, f"{categories} categories · {cells:,} cells", ha="left", va="center", fontsize=8.3, color=GREY)
    ax.set_xlim(0, 130)
    ax.set_xticks(np.arange(0, 101, 20), [f"{v}%" for v in range(0, 101, 20)])
    fig.suptitle("Mapped-type variance in released national cell summaries", x=0.09, y=0.96, ha="left", fontsize=15, fontweight="bold", color=NAVY)
    fig.text(0.09, 0.89, "All categories in seven mapped layers; variation within types remains the larger share.", ha="left", fontsize=10.5, color=GREY)
    fig.legend(loc="upper left", bbox_to_anchor=(0.09, 0.86), frameon=False, ncol=2)
    fig.text(0.09, 0.075, "Scope: 1-km cell-centre memberships; 256 globally fitted sparse-atom directions. Cell means, not individual-image or native/five-family variance.", fontsize=8.6, color=GREY)
    fig.text(0.09, 0.046, "Layer coverage differs slightly; these bars are descriptive decompositions, not a matched-population ranking.", fontsize=8.6, color=GREY)
    return save(fig, out, "01_mapped_type_variance")


def transfer_figure(checkpoint: dict, out: Path) -> list[Path]:
    rows = checkpoint["summary"]
    assert [x["rank"] for x in rows] == [1, 4, 16, 64]
    rank = np.array([x["rank"] for x in rows])
    local = np.array([x["type_local_energy_fraction"] * 100 for x in rows])
    pooled = np.array([x["national_energy_fraction"] * 100 for x in rows])
    excess = np.array([x["excess_fraction"] * 100 for x in rows])
    equal_type = np.array([x["equal_type_excess_fraction"] * 100 for x in rows])
    fig, (a, b) = plt.subplots(2, 1, figsize=(9.8, 7.1), gridspec_kw={"height_ratios": [2.1, 1.15]})
    fig.subplots_adjust(left=0.1, right=0.97, top=0.8, bottom=0.23, hspace=0.52)
    a.plot(rank, local, "o-", color=TEAL, lw=2.5, ms=7, label="Type-specific directions")
    a.plot(rank, pooled, "s-", color=ORANGE, lw=2.5, ms=7, label="Pooled-national directions")
    a.set_xscale("log", base=2)
    a.set_xticks(rank, [str(x) for x in rank])
    a.set_ylim(0, 104)
    a.set_ylabel("Held-out projection energy captured (%)")
    a.grid(alpha=0.18)
    a.legend(frameon=False, loc="lower right")
    for r, l, p, row in zip(rank, local, pooled, rows):
        a.annotate(f"{row['supported_cells']:,} cells\n{row['supported_types']} types", (r, max(l, p)), xytext=(0, 13), textcoords="offset points", ha="center", fontsize=8, color=GREY)
    b.axhline(0, color=GREY, lw=0.8)
    b.plot(rank, excess, "o-", color=TEAL, lw=2, label="Pooled-cell difference")
    b.plot(rank, equal_type, "s--", color=NAVY, lw=1.8, label="Equal-type sensitivity")
    b.set_xscale("log", base=2)
    b.set_xticks(rank, [str(x) for x in rank])
    b.set_ylabel("Difference (pp)")
    b.set_xlabel("Direction rank")
    b.set_ylim(-2, 23)
    b.grid(alpha=0.18)
    b.legend(frameon=False, loc="upper right")
    b.annotate(f"Equal-type rank 64: {equal_type[-1]:+.4f} pp", (64, equal_type[-1]), xytext=(-6, 14), textcoords="offset points", ha="right", fontsize=8.6, color=NAVY)
    fig.suptitle("Geographic transfer of within-type directions", x=0.1, y=0.96, ha="left", fontsize=15, fontweight="bold", color=NAVY)
    fig.text(0.1, 0.89, "Same held-out rows for both bases at each rank; support changes across ranks.", color=GREY, fontsize=10.5)
    fig.text(0.1, 0.105, "Scope: STL types, 1-km released globally fitted 256-direction summaries; 20-km block folds and 2-km buffer.", fontsize=8.7, color=GREY)
    fig.text(0.1, 0.077, "Descriptive partial E1; no independent visits, acquisition balance, native/five-family inference, CI or p-value.", fontsize=8.7, color=GREY)
    return save(fig, out, "02_type_direction_transfer")


def repeat_figure(checkpoint: dict, out: Path) -> list[Path]:
    labels = ["Full profile", "Content H", "Configuration Q"]
    rows = [checkpoint["results"][key]["pooled"] for key in ["full", "H", "Q"]]
    c = np.array([x["contrast"] for x in rows])
    d = np.array([x["normalizer"] for x in rows])
    ratio = np.array([x["alignment"] for x in rows])
    fig, ax = plt.subplots(figsize=(9.7, 5.5))
    fig.subplots_adjust(left=0.1, right=0.97, top=0.76, bottom=0.28)
    x = np.arange(3)
    w = 0.32
    bars_c = ax.bar(x - w / 2, c, width=w, color=TEAL, label="Cross-visit contrast C")
    bars_d = ax.bar(x + w / 2, d, width=w, color=ORANGE, label="Normalizer D")
    for bars in (bars_c, bars_d):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002, f"{bar.get_height():.4f}", ha="center", va="bottom", fontsize=9, color=NAVY)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 0.128)
    ax.set_ylabel("Pooled descriptive statistic")
    ax.grid(axis="y", alpha=0.17)
    ax.set_axisbelow(True)
    for i, r in enumerate(ratio):
        ax.text(i, 0.119, f"C/D = {r:.3f}", ha="center", color=NAVY, fontsize=9.5, fontweight="bold")
    fig.legend(loc="upper left", bbox_to_anchor=(0.1, 0.865), frameon=False, ncol=2)
    fig.suptitle("Cached repeat-place contrast in a selected development cohort", x=0.1, y=0.97, ha="left", fontsize=14.5, fontweight="bold", color=NAVY)
    fig.text(0.1, 0.9, "54 places · 108 endpoints · 432 original views · 13 strata", fontsize=10.5, color=GREY)
    fig.text(0.1, 0.15, "Selected Apple CAR 2021/2026 observations near recent construction; source photographs are not direction-harmonized.", fontsize=8.7, color=GREY)
    fig.text(0.1, 0.12, "C/D is alignment of between-place differences across visits, not variance explained. H + Q closes to full.", fontsize=8.7, color=GREY)
    fig.text(0.1, 0.09, "Descriptive development result; campaign independence unverified. No primary independent E2 or conditional E4 claim.", fontsize=8.7, color=GREY)
    return save(fig, out, "03_cached_repeat_development")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    setup()
    data = {key: json.loads(path.read_text()) for key, path in SOURCES.items()}
    outputs = []
    outputs += mapped_figure(data["stl"], data["mapped"], args.out)
    outputs += transfer_figure(data["transfer"], args.out)
    outputs += repeat_figure(data["repeat"], args.out)
    receipt = {
        "schema": "gate_b_descriptive_figure_receipt_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "script": str(Path(__file__).resolve()),
        "script_sha256": sha256(Path(__file__).resolve()),
        "sources": {key: {"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size} for key, path in SOURCES.items()},
        "outputs": {path.name: {"sha256": sha256(path), "bytes": path.stat().st_size} for path in outputs},
        "scope": "Descriptive rendering of accepted small checkpoint aggregates only; no array reads or new statistical inference.",
    }
    (args.out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
