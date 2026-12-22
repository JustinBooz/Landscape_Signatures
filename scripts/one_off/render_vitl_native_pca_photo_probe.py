#!/usr/bin/env python3
"""Canonical held-out pole cards for the native ViT-L PCA control."""
import json
import sys

import render_common_axis_pilot as renderer
from fit_vitl_native_pca_photo_probe import OUT, ROOT, sha


def main():
    receipt = json.loads((OUT / "complete.json").read_text())
    assert receipt["complete"] and receipt["training_rows"] == 100_000
    for name, digest in receipt["products"].items():
        assert sha(OUT / name) == digest
    renderer.P = OUT
    renderer.OUT = OUT / "photographs"
    renderer.CONFIG = [("NativePCA", i) for i in range(10)]
    renderer.SPEC = ROOT / "v2/vitl_native_pca_photo_probe_20260924.md"
    renderer.ELIGIBLE_COLUMN = "landscape_fit_eligible"
    renderer.INTRO = ("Native ViT-L top-ten variance directions fitted outside the frozen photo panel. "
                      "The scene-exposure filter is not a landscape label. Caption terms and "
                      "geodata are deliberately absent from this first photographic reading. "
                      "Neither PCA variance nor a selected pole certifies landscape meaning.")
    renderer.AXIS_TERMS = {}
    sys.argv = ["renderer"]
    renderer.main()
    (renderer.OUT / "adapter_provenance.json").write_text(json.dumps(dict(
        fit_sha256=sha(OUT / "complete.json"), adapter_sha256=sha(__file__),
        renderer_sha256=sha(renderer.__file__), spec_sha256=sha(renderer.SPEC)), indent=2) + "\n")


if __name__ == "__main__":
    main()
