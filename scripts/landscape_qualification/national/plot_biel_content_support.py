"""Map the frozen Biel target support; no features or graph paths are recomputed."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def run(selection_dir: Path, output: Path) -> None:
    paths = [selection_dir / name for name in ("targets.parquet", "support.parquet")]
    for path in paths:
        if path.stat().st_size > 2_000_000:
            raise ValueError(f"Unexpected metadata size: {path}")
    targets, support = [pd.read_parquet(path) for path in paths]
    output.mkdir(parents=True, exist_ok=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 8), sharex=True, sharey=True)
    colors = {
        "No unambiguous attachment": "#a6a6a6",
        "Attached; insufficient matched support": "#c89a61",
        "Matched; overlapping operator pools": "#4678a4",
        "Matched; discordant operator pools": "#127565",
    }
    counts = []
    for ax, scale in zip(axes, (200, 800)):
        panel = support[
            support.policy.eq("normal") & support.k.eq(4) & support.scale_m.eq(scale)
        ]
        panel = targets.merge(panel, left_on="parent_key", right_on="target_parent",
                              validate="one_to_one")
        if len(panel) != len(targets):
            raise ValueError("Incomplete target map")
        panel["display_status"] = "Attached; insufficient matched support"
        panel.loc[~panel.attached, "display_status"] = "No unambiguous attachment"
        matched = panel.status.eq("matched_20")
        panel.loc[matched, "display_status"] = "Matched; overlapping operator pools"
        panel.loc[matched & panel.discordant, "display_status"] = "Matched; discordant operator pools"
        for name, color in colors.items():
            group = panel[panel.display_status.eq(name)]
            ax.scatter(group.x / 1000, group.y / 1000, s=10, c=color, alpha=0.8,
                       linewidths=0, label=f"{name} ({len(group)})")
            counts.append(dict(scale_m=scale, status=name, targets=len(group)))
        ax.set_title(f"{scale} m context • K = 4", loc="left", fontsize=13)
        ax.set_aspect("equal")
        ax.set_xlabel("LV95 easting (km)")
        ax.ticklabel_format(useOffset=False)
        ax.grid(alpha=0.15)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), fontsize=8,
                  frameon=False, markerscale=2)
    axes[0].set_ylabel("LV95 northing (km)")
    fig.suptitle("Biel: support for the saved-content comparison", x=0.07, ha="left", fontsize=16)
    fig.text(0.07, 0.915,
             "All 1,212 complete-four-face Google targets in the 5 km core. Same-month captures excluded.",
             fontsize=10)
    fig.text(0.07, 0.025,
             "Discordant = total variation ≥ 0.5 between eligible network and Euclidean pools, before feature reads.\n"
             "These are target locations, not independent samples; this subset does not describe total Biel image density.",
             fontsize=9)
    fig.subplots_adjust(left=0.075, right=0.98, top=0.87, bottom=0.30, wspace=0.13)
    fig.savefig(output / "support_map.png", dpi=180)
    fig.savefig(output / "support_map.svg")
    pd.DataFrame(counts).to_csv(output / "support_counts.csv", index=False)
    receipt = {
        "inputs": {str(p): {"bytes": p.stat().st_size,
                             "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths},
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "targets": len(targets), "scales_m": [200, 800],
        "outcome_values_read": False,
        "outputs": {p.name: {"bytes": p.stat().st_size,
                              "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                    for p in output.iterdir()},
    }
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(**vars(parser.parse_args()))
