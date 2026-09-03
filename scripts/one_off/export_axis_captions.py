#!/usr/bin/env python3
"""Export VLM captions for the organized axis pole images (organize_axis_samples.py).

Writes one captions.csv into each axis folder on the diagrams drive, with the image's
relative path as the join key, plus a master all_captions.csv at the axes/ root.
Columns: file, axis, pole (+/-), pole_label, rank, global_index,
caption_gemma4, caption_qwen35. Newlines inside captions are flattened to spaces so
every CSV row is a single line.
"""
import csv
import json
import re
from pathlib import Path

import pandas as pd

from organize_axis_samples import AXES_JSON, DEST, OVERRIDES, SAMPLES, SPLIT, sanitize

VLM_DIR = Path(__file__).resolve().parents[2] / "graph_pipeline" / "outputs" / "vlm_characterization"
FIELDS = ["file", "axis", "pole", "pole_label", "rank", "global_index",
          "caption_gemma4", "caption_qwen35"]


def flat(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def main() -> None:
    axes = json.load(AXES_JSON.open())["axes"]
    cap_g = json.load((VLM_DIR / "image_captions_gemma4-e4b.json").open())
    cap_q = json.load((VLM_DIR / "image_captions_qwen3.5.json").open())
    df = pd.read_parquet(SAMPLES)
    ax = df[(df.kind == "axis_pole") & df.caption_set].sort_values("rank")

    master, missing_file, missing_cap = [], 0, 0
    for a in axes:
        i = int(a["i"])
        if i + 1 in OVERRIDES:
            plus, minus = OVERRIDES[i + 1]
        else:
            parts = SPLIT.split(a["name"], maxsplit=1)
            plus, minus = sanitize(parts[0]), sanitize(parts[1])
        folder = DEST / f"Axis {i+1}_{plus}_{minus}"
        rows = []
        for role, label in (("pole+", plus), ("pole-", minus)):
            for r in ax[ax.archetype_id == f"axis{i+1:02d}{role[-1]}"].itertuples():
                rel = f"{label}/r{r.rank:03d}_{r.global_index}.jpg"
                if not (folder / rel).exists():
                    missing_file += 1
                    continue
                gid = str(r.global_index)
                g, q = cap_g.get(gid, {}).get("caption"), cap_q.get(gid, {}).get("caption")
                if not (g and q):
                    missing_cap += 1
                rows.append({"file": rel, "axis": i + 1, "pole": role[-1], "pole_label": label,
                             "rank": r.rank, "global_index": r.global_index,
                             "caption_gemma4": flat(g), "caption_qwen35": flat(q)})
        with (folder / "captions.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
        master += [{**r, "file": f"{folder.name}/{r['file']}"} for r in rows]
        print(f"Axis {i+1:>2}: {len(rows):>3} captions -> {folder.name}/captions.csv")

    with (DEST / "all_captions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(master)
    print(f"\nmaster all_captions.csv: {len(master):,} rows"
          f"  (missing image files: {missing_file}, rows lacking a caption: {missing_cap})")


if __name__ == "__main__":
    main()
