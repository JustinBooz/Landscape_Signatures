#!/usr/bin/env python3
"""Separate +45-degree Google panorama phase-control views.

This is a sensitivity to the arbitrary four-view phase. It is not a world
bearing correction, nor a claim that eight views remove camera confounding.
Only fully available frozen Google originals and existing phase-0 receipts
are used. Apple single-face crops are deliberately excluded.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import panorama_matched_views as RV

OUT = RV.BASE / "matched_views_google_phase45_r1"


def render_one(p, variant, renderer_hash, phase_hash, requirements_hash):
    assert p["provider"] == "google"
    baseline = RV.OUT / "panoramas" / ("google_" + p["id"] + "__" + variant + ".json")
    if not baseline.is_file():
        return {"key": p["key"], "variant": variant, "status": "phase0_pending"}
    b, bb = RV.read_json(baseline)
    assert b["status"] == "complete" and b["renderer_sha256"] == renderer_hash
    source = RV.input_manifest(p)
    if source is None:
        return {"key": p["key"], "variant": variant, "status": "input_not_complete"}
    m, binding = source
    assert binding["sha256"] == b["input_manifest"]["sha256"]
    dest = OUT / "panoramas" / ("google_" + p["id"] + "__" + variant + ".json")
    if dest.is_file():
        old = json.loads(dest.read_text())
        if (old.get("status") == "complete" and old["phase_renderer_sha256"] == phase_hash
                and old["input_manifest"]["sha256"] == binding["sha256"]):
            for v in old["views"]:
                assert RV.sha(Path(v["path"]).read_bytes()) == v["sha256"]
            return old
    equi = RV.render_google(m["assets"], p)
    fov = RV.FOV[variant]
    views = []
    for i, base_yaw in enumerate(RV.GOOGLE_YAWS):
        yaw = base_yaw + math.pi / 4
        im = RV.RF.equi_to_pers(equi, yaw, fov)
        assert im.size == (518, 518)
        path = OUT / "images" / ("google_" + p["id"] + "__" + variant + f"__phase45_v{i}.jpg")
        path.parent.mkdir(parents=True, exist_ok=True)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=90, subsampling=0)
        raw = buf.getvalue()
        tmp = path.with_suffix(".jpg.tmp")
        tmp.write_bytes(raw)
        os.replace(tmp, path)
        views.append({"index": i, "path": str(path), "sha256": RV.sha(raw), "bytes": len(raw),
                      "width": 518, "height": 518, "equi_relative_yaw_rad": yaw})
    rec = {"key": p["key"], "variant": variant, "fov_deg": fov, "status": "complete",
           "phase_shift_deg": 45, "views": views, "input_manifest": binding,
           "phase0_manifest": bb, "phase_renderer_sha256": phase_hash,
           "base_renderer_sha256": renderer_hash, "requirements_sha256": requirements_hash,
           "source_angular_canvas": list(RV.EQUI_SIZE),
           "interpretation": "+45-degree Google four-view sensitivity; eight-view average secondary only. No Apple phase extrapolation or world-bearing certification."}
    RV.save(dest, rec)
    return rec


def main():
    plan, pb = RV.read_json(RV.BASE / "plan.json")
    req, rb = RV.read_json(RV.BASE / "rendering_requirements.json")
    assert req["common_equirectangular_pixels"] == list(RV.EQUI_SIZE)
    renderer_hash = RV.sha(Path(RV.__file__).read_bytes())
    phase_hash = RV.sha(Path(__file__).read_bytes())
    started = time.monotonic()
    records = []
    for p in plan["panoramas"]:
        if p["provider"] != "google":
            continue
        for variant in RV.FOV:
            if not (RV.OUT / "panoramas" / ("google_" + p["id"] + "__" + variant + ".json")).is_file():
                continue
            try:
                record = render_one(p, variant, renderer_hash, phase_hash, rb["sha256"])
            except Exception as exc:
                record = {"key": p["key"], "variant": variant, "status": "error",
                          "error_class": type(exc).__name__, "error": str(exc)[:200]}
            records.append(record)
            print(json.dumps({"key": p["key"], "variant": variant, "status": record["status"]}), flush=True)
    summary = {"schema": "google_phase45_views_v1", "plan": pb, "requirements": rb,
               "phase_renderer_sha256": phase_hash, "base_renderer_sha256": renderer_hash,
               "elapsed_seconds": time.monotonic() - started,
               "counts": {s: sum(r["status"] == s for r in records) for s in ("complete", "input_not_complete", "phase0_pending", "error")},
               "records": [{"key": r["key"], "variant": r["variant"], "status": r["status"], "error": r.get("error")} for r in records],
               "interpretation": "Phase shift sensitivity only. Primary uses phase0 four-view means; eight-view mean is secondary."}
    RV.save(OUT / "manifest.json", summary)
    print(json.dumps({"summary": str(OUT / "manifest.json"), "counts": summary["counts"]}), flush=True)
    return 0 if summary["counts"]["error"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
