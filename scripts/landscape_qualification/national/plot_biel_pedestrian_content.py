"""Publication-readable plot of frozen Biel Q64 matched-context summaries.

Reads only completed summary/blocks metadata; no images, features, graph or
score replay. Positive gain means the network mixture has a lower energy score.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import resource
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

SCALES = (100, 200, 400, 800, 1600, 3200)
GROUPS = ("all_supported", "discordant")
POLICIES = ("normal", "exclude_adjacent_month")
KS = (4, 8)
COLORS = {4: "#246391", 8: "#bd6125"}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(root: Path, output: Path) -> None:
    start = time.monotonic()
    paths = {
        "summary": root / "scored/summary.csv",
        "blocks": root / "scored/blocks.csv",
        "scores_receipt": root / "scored/receipt.json",
        "protocol": root / "protocol.json",
        "metadata_summary": root / "experiment/metadata_summary.json",
    }
    for path in paths.values():
        if not path.is_file() or path.stat().st_size > 300_000:
            raise ValueError(f"missing or unexpectedly large named input: {path}")
    protocol = json.loads(paths["protocol"].read_text())
    receipt = json.loads(paths["scores_receipt"].read_text())
    if protocol.get("status") != "frozen_before_features":
        raise ValueError("protocol not frozen")
    if receipt["protocol_sha256"] != digest(paths["protocol"]):
        raise ValueError("score receipt and protocol differ")
    summary = pd.read_csv(paths["summary"])
    blocks = pd.read_csv(paths["blocks"])
    if len(summary) != receipt["summary_rows"]:
        raise ValueError("summary row count differs from score receipt")
    key = ["subgroup", "policy", "scale_m", "k"]
    if summary.duplicated(key).any():
        raise ValueError("duplicate summary combination")
    table = []
    for subgroup in GROUPS:
        for policy in POLICIES:
            for k in KS:
                for scale in SCALES:
                    q = summary[(summary.subgroup == subgroup) & (summary.policy == policy)
                                & (summary.k == k) & (summary.scale_m == scale)]
                    if len(q) > 1:
                        raise ValueError("duplicate plotted combination")
                    if q.empty:
                        table.append(dict(subgroup=subgroup, policy=policy, k=k, scale_m=scale,
                                          phase="descriptive_extension" if scale >= 1600 else "primary",
                                          status="unsupported", targets=0, blocks_500m=0,
                                          equal_block_gain_percent_500m=np.nan))
                        continue
                    row = q.iloc[0]
                    b = blocks[(blocks.subgroup == subgroup) & (blocks.policy == policy)
                               & (blocks.k == k) & (blocks.scale_m == scale)
                               & (blocks.block_width_m == 500)]
                    if len(b) != int(row.blocks_500m):
                        raise ValueError("500 m block count mismatch")
                    recomputed = 100 * b.delta.mean() / b.control.mean()
                    if not np.isclose(recomputed, row.equal_block_gain_percent_500m, atol=1e-11, rtol=0):
                        raise ValueError("equal-block gain differs from saved blocks")
                    table.append(dict(subgroup=subgroup, policy=policy, k=k, scale_m=scale,
                                      phase="descriptive_extension" if scale >= 1600 else "primary",
                                      status="supported", targets=int(row.targets),
                                      blocks_500m=int(row.blocks_500m),
                                      equal_block_gain_percent_500m=float(row.equal_block_gain_percent_500m),
                                      sparse=bool(row.targets < 50 or row.blocks_500m < 10)))
    support = pd.DataFrame(table)
    output.mkdir(parents=True, exist_ok=True)
    support.to_csv(output / "support_table.csv", index=False)

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10.2,
        "axes.titlesize": 12, "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 6.45), sharex=True)
    for ax, subgroup in zip(axes, GROUPS):
        ax.set_xscale("log", base=2)
        ax.set_xlim(80, 3950)
        ax.set_xticks(SCALES, labels=[str(s) for s in SCALES])
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e3e7eb", linewidth=0.7)
        ax.axhline(0, color="#343d46", linewidth=1.0, zorder=1)
        ax.axvspan(1131.37, 3950, color="#f1f2f3", alpha=0.9, zorder=0)
        ax.set_title("All supported targets" if subgroup == "all_supported"
                     else "Preselected discordant targets", loc="left", weight="semibold", pad=10)
        for k in KS:
            for policy in POLICIES:
                q = support[(support.subgroup == subgroup) & (support.k == k)
                            & (support.policy == policy) & (support.status == "supported")]
                if q.empty:
                    continue
                q = q.sort_values("scale_m")
                normal = policy == "normal"
                ax.plot(q.scale_m, q.equal_block_gain_percent_500m,
                        color=COLORS[k], linestyle="-" if normal else (0, (4, 2.5)),
                        linewidth=1.9 if normal else 1.45, alpha=1.0 if normal else 0.76,
                        marker="o" if k == 4 else "s", markersize=5.2,
                        markerfacecolor=COLORS[k] if normal else "white",
                        markeredgecolor=COLORS[k], markeredgewidth=1.25, zorder=3 if normal else 4)
                sparse = q[q["sparse"].fillna(False)]
                if not sparse.empty:
                    ax.scatter(sparse.scale_m, sparse.equal_block_gain_percent_500m,
                               marker="x", s=83, linewidths=1.3, color="#30363d", zorder=6)
        ax.set_xlabel("Network radius (m)")
    axes[0].set_ylim(-0.85, 0.52)
    axes[1].set_ylim(-3.35, 2.9)
    axes[0].set_ylabel("Improvement over matched control (%)")
    axes[1].set_ylabel("Improvement over matched control (%)")
    fig.suptitle("Pedestrian-network context versus matched straight-line context",
                 x=0.075, y=0.987, ha="left", fontsize=16, weight="semibold")
    fig.text(0.075, 0.93,
             "Biel · Google four-face Q64 content control · equal weight per 500 m block",
             fontsize=10.5, color="#47515b")
    handles = [
        Line2D([0], [0], color=COLORS[4], marker="o", linewidth=2, label="K = 4 (primary)"),
        Line2D([0], [0], color=COLORS[8], marker="s", linewidth=2, label="K = 8"),
        Line2D([0], [0], color="#5b6269", linewidth=1.8, label="Base campaign policy"),
        Line2D([0], [0], color="#5b6269", linestyle=(0, (4, 2.5)),
               marker="o", markerfacecolor="white", linewidth=1.6,
               label="Adjacent-month excluded"),
        Line2D([0], [0], color="#30363d", marker="x", linestyle="None",
               markersize=7, label="Sparse: <50 targets or <10 blocks"),
    ]
    fig.legend(handles=handles, ncol=3, frameon=False, loc="lower left",
               bbox_to_anchor=(0.075, 0.125), fontsize=9.3, columnspacing=1.7,
               handlelength=2.2)
    fig.text(0.075, 0.071,
             "Positive values favor the network mixture (lower energy score). "
             "1600–3200 m are descriptive; support varies by radius. See support_table.csv for n.",
             fontsize=8.9, color="#3b434b")
    fig.text(0.075, 0.041,
             "Observational, fit-exposed single-city diagnostic; no confidence intervals or walking-exposure claim.",
             fontsize=8.9, color="#5c6670")
    fig.subplots_adjust(left=0.075, right=0.985, top=0.85, bottom=0.285, wspace=0.19)
    fig.savefig(output / "figure.png", dpi=240, facecolor="white")
    fig.savefig(output / "figure.pdf", facecolor="white")
    plt.close(fig)

    outputs = {p.name: {"bytes": p.stat().st_size, "sha256": digest(p)}
               for p in output.iterdir() if p.name != "receipt.json"}
    result = {
        "schema": "biel_pedestrian_content_figure/1",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "source": "saved 500 m equal-block summary; no feature, graph, or score replay",
        "plotted_radii_m": SCALES,
        "scored_summary_rows": len(summary),
        "plotted_supported_rows": int(support.status.eq("supported").sum()),
        "unsupported_cells_in_companion_table": int(support.status.eq("unsupported").sum()),
        "inputs": {name: {"path": str(p), "bytes": p.stat().st_size,
                          "sha256": digest(p)} for name, p in paths.items()},
        "outputs": outputs,
        "retry_history": ["Initial render stopped before figure output: pandas interpreted q.sparse as its accessor; corrected to q['sparse'] and reran once."],
        "seconds": time.monotonic() - start,
        "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    (output / "receipt.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("inputs", "outputs")}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    main(a.root, a.output)
