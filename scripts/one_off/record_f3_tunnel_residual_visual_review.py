#!/usr/bin/env python3
"""Record the direct-photo reading of the fixed matched residual-axis sheets."""
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / "graph_pipeline/outputs_v2_vitl_iso/f3_landscape_anchor_20260924/iso/common_panel/tunnel_residual_photos"


def sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    rendering = json.loads((P / "complete.json").read_text())
    assert rendering["complete"] and rendering["images"] == 48
    assert rendering["selection_sha256"] == sha(P / "selection.parquet")
    for name, expected in rendering["sheets"].items():
        assert sha(P / name) == expected
    selected = pd.read_parquet(P / "selection.parquet")
    assert len(selected) == 48 and selected.image_uid.is_unique
    rows = []
    for r in selected.itertuples():
        if r.group == "high_mass":
            category = "engineered_tunnel_or_gallery"
        elif r.axis_1based == 2 and r.pair in [3, 6]:
            category = "indoor_or_capture_framed_outdoor_view"
        else:
            category = "exterior_without_visible_tunnel"
        rows.append(dict(axis_1based=int(r.axis_1based), pole=r.pole, pair=int(r.pair),
                         group=r.group, image_uid=r.image_uid, source=r.source,
                         category=category,
                         visual_basis="single-reviewer direct inspection of pinned canonical photograph; not a trained label"))
    result = pd.DataFrame(rows)
    assert (result[result.group == "high_mass"].category == "engineered_tunnel_or_gallery").all()
    target = P / "visual_review.parquet"
    if target.exists():
        assert pd.read_parquet(target).equals(result)
    else:
        result.to_parquet(target, index=False)
    receipt = dict(complete=True, images=len(result),
                   categories=result.groupby(["group", "category"]).size().to_dict(),
                   selection_sha256=sha(P / "selection.parquet"),
                   rendering_receipt_sha256=sha(P / "complete.json"),
                   review_sha256=sha(target), script_sha256=sha(__file__),
                   scope="Exploratory outcome-selected matched-panel visual record; single reviewer, no population precision estimate")
    receipt["categories"] = {f"{group}|{category}": int(n)
                             for (group, category), n in receipt["categories"].items()}
    (P / "visual_review.complete.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt["categories"], indent=2))


if __name__ == "__main__":
    main()
