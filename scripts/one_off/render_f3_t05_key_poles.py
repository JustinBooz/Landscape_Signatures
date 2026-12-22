#!/usr/bin/env python3
"""Fast photograph-first t05 review of the three prespecified t08 poles."""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/one_off"))
import render_common_axis_pilot as R  # noqa: E402
from score_f3_landscape_panel import sha  # noqa: E402

GP = ROOT / "graph_pipeline"
PANEL = GP / "outputs_v2_vitl_iso/f3_landscape_content_t05_n05_20260924/iso/common_panel"
OLD = GP / "outputs_v2_vitl_iso/f3_landscape_content_t08_n05_20260924/iso/common_panel/photographs"
OUT = PANEL / "key_pole_photographs"
STAGE = OUT / "inputs"


def main():
    receipt = json.loads((PANEL / "complete.json").read_text())
    assert receipt["complete"]
    for name, digest in receipt["products"].items():
        assert sha(PANEL / name) == digest
    STAGE.mkdir(parents=True, exist_ok=True)
    for source, target in ((PANEL / "pool.parquet", STAGE / "pool.parquet"),
                           (PANEL / "iso.npy", STAGE / "F3L_iso.npy")):
        if target.exists():
            assert sha(target) == sha(source)
        else:
            shutil.copyfile(source, target)
    (STAGE / "complete.json").write_text(json.dumps(dict(products={
        name: sha(STAGE / name) for name in ("pool.parquet", "F3L_iso.npy")},
        source_score_receipt_sha256=sha(PANEL / "complete.json")), indent=2) + "\n")
    R.P = STAGE
    R.OUT = OUT
    R.CONFIG = [("F3L_iso", i) for i in (2, 3, 4)]
    R.SPEC = ROOT / "v2/f3_landscape_photographs_20260924.md"
    R.ELIGIBLE_COLUMN = "landscape_fit_eligible"
    R.INTRO = "Photograph-first t05/n05 sensitivity of prespecified stored columns 2/3/4. No measured terms used. Numerical correspondence to t08 does not establish visual meaning."
    selected = R.prepare()
    (OUT / "images").mkdir(exist_ok=True)
    (OUT / "receipts").mkdir(exist_ok=True)
    reused = 0
    for uid in set(selected.image_uid):
        image = OLD / "images" / f"{uid}.jpg"
        proof = OLD / "receipts" / f"{uid}.json"
        if image.exists() and proof.exists():
            shutil.copyfile(image, OUT / "images" / image.name)
            shutil.copyfile(proof, OUT / "receipts" / proof.name)
            assert json.loads(proof.read_text())["image_sha256"] == sha(OUT / "images" / image.name)
            reused += 1
    print("frozen selection", len(selected), "unique", selected.image_uid.nunique(), "reused", reused, flush=True)
    sys.argv = ["renderer"]
    R.main()


if __name__ == "__main__":
    main()
