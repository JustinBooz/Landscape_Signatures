#!/usr/bin/env python3
"""Organize the axis pole exemplar images into per-axis folders on the diagrams drive.

For each of the 32 registered axes, creates
    <DEST>/Axis {n}_{+pole name}_{-pole name}/
        {+pole name}/  r{rank:03d}_{gid}.jpg   (300 QC-cleaned caption-set exemplars)
        {-pole name}/  r{rank:03d}_{gid}.jpg   (300)

Names come from webapp/data/axes.json ("+pole vs. -pole" convention); images are the
caption_set rows of outputs/archetype_samples.parquet resolved against the
outputs/archetype_images cache (7b gid frame). Idempotent: existing files are skipped.
"""
import json
import re
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = ROOT / "graph_pipeline" / "outputs" / "archetype_samples.parquet"
CACHE = ROOT / "graph_pipeline" / "outputs" / "archetype_images"
AXES_JSON = ROOT / "webapp" / "data" / "axes.json"
DEST = Path("/media/jubooz/DISK_1/diagrams/axes")

SPLIT = re.compile(r"\s+(?:to|vs\.?|↔|—|–|->|→)\s+")

# Axes whose cross-model consensus name is thematic (not bipolar): pole labels taken
# from the qwen3.5 per-model AXIS NAME instead (same "+pole vs -pole" order; both
# models are prompted GROUP-+-first, so direction is consistent). 21: gemma's
# double-vs name splits wrong; qwen's is the clean bipolar phrasing.
OVERRIDES = {
    7: ("Open Field", "Enclosed Street"),
    9: ("Wilderness", "Managed Roadside"),
    14: ("Built Form", "Wild Vegetation"),
    15: ("Openness", "Infrastructure-Seasonality"),
    16: ("Natural Wilderness", "Low-Density Settlement"),
    17: ("Rural Development", "Wild Nature"),
    21: ("Daylight Naturalism", "Nocturnal Infrastructure"),
    26: ("Openness", "Enclosure"),
    28: ("Modern Urban", "Traditional Rural"),
}


def sanitize(label: str) -> str:
    label = label.replace("/", "-")
    label = re.sub(r'[\\:*?"<>|]', "", label)
    return re.sub(r"\s+", " ", label).strip(" .")


def main() -> None:
    axes = json.load(AXES_JSON.open())["axes"]
    df = pd.read_parquet(SAMPLES)
    ax = df[(df.kind == "axis_pole") & df.caption_set].sort_values("rank")

    copied = skipped = missing = 0
    for a in axes:
        i = int(a["i"])  # 0-based
        if i + 1 in OVERRIDES:
            plus, minus = OVERRIDES[i + 1]
        else:
            parts = SPLIT.split(a["name"], maxsplit=1)
            if len(parts) != 2:
                print(f"!! axis {i+1}: cannot split name {a['name']!r} - skipping")
                continue
            plus, minus = sanitize(parts[0]), sanitize(parts[1])
        folder = DEST / f"Axis {i+1}_{plus}_{minus}"
        for role, label in (("pole+", plus), ("pole-", minus)):
            rows = ax[ax.archetype_id == f"axis{i+1:02d}{role[-1]}"]
            sub = folder / label
            sub.mkdir(parents=True, exist_ok=True)
            for r in rows.itertuples():
                src = CACHE / f"{r.global_index}.jpg"
                dst = sub / f"r{r.rank:03d}_{r.global_index}.jpg"
                if dst.exists():
                    skipped += 1
                elif not src.exists():
                    missing += 1
                else:
                    shutil.copy2(src, dst)
                    copied += 1
            if len(rows) != 300:
                print(f"   note: {folder.name}/{label}: {len(rows)} caption-set rows")
        print(f"Axis {i+1:>2}: {folder.name}")
    print(f"\ncopied {copied:,}  skipped-existing {skipped:,}  missing-src {missing:,}")


if __name__ == "__main__":
    main()
