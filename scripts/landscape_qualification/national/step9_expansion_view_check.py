#!/usr/bin/env python3
"""Independent full-population ray/interpolation check for Step 9 input views.

No producer projection functions are imported. This verifies the bound ERP to
perspective transform, support, masks and identities, not physical camera truth.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def check(manifest_path: Path, output: Path) -> dict:
    start = time.monotonic()
    read_bytes = 0

    def load(path: str | Path, expected: str | None = None) -> bytes:
        nonlocal read_bytes
        raw = Path(path).read_bytes()
        read_bytes += len(raw)
        if expected is not None and digest(raw) != expected:
            raise ValueError(f"Source hash mismatch: {path}")
        return raw

    raw = load(manifest_path)
    manifest_sha = digest(raw)
    m = json.loads(raw)
    if m.get("schema") != "step9_expansion_views/1" or m.get("status") != "complete":
        raise ValueError("Completed view manifest required")
    captures = m["captures"]
    if not captures or len(captures) != m["capture_count"]:
        raise ValueError("Capture population count differs")
    keys = [c["capture_key"] for c in captures]
    if len(keys) != len(set(keys)):
        raise ValueError("Repeated capture identity")
    if [r for c in captures for r in c["views"]] != m["view_rows"]:
        raise ValueError("Nested and flattened view populations differ")
    if len(m["view_rows"]) != 32 * len(captures) or m["view_count"] != len(m["view_rows"]):
        raise ValueError("View population count differs")
    phases = {"A": (0.0, 45.0), "B": (22.5, 67.5)}
    treatments = ("authentic", "horizon_context25")
    expected = {(a, p, s, t) for a, pp in phases.items() for p in pp for s in range(4) for t in treatments}
    size, width, height = 518, 1024, 512
    xx = np.linspace(-1 + 1/size, 1 - 1/size, size)
    latitude = np.arctan((-xx)[:, None] / np.sqrt(1 + xx[None, :]**2))
    mask = np.abs(latitude) > np.deg2rad(25)
    py = (.5 - latitude/np.pi) * height - .5
    iy = np.floor(py).astype(int)
    ty = py - iy
    records = []
    max_error = 0
    for cap in captures:
        erp_raw = load(cap["erp_path"], cap["erp_sha256"])
        support_raw = load(cap["support_path"], cap["support_sha256"])
        with Image.open(io.BytesIO(erp_raw)) as im:
            if im.mode != "RGB" or im.size != (width, height):
                raise ValueError("ERP shape/mode differs")
            erp = np.asarray(im).copy()
        with Image.open(io.BytesIO(support_raw)) as im:
            if im.mode != "L" or im.size != (width, height):
                raise ValueError("Support shape/mode differs")
            support_array = np.asarray(im).copy()
        if not np.isin(support_array, (0, 255)).all():
            raise ValueError("Support is not binary")
        support = support_array == 255
        rows = cap["views"]
        ids = [(r["layout"], r["phase_deg"], r["slot"], r["treatment"]) for r in rows]
        if len(ids) != 32 or set(ids) != expected or len(set(ids)) != 32:
            raise ValueError("Physical view identity coverage differs")
        cap_error, different = 0, 0
        for row in rows:
            yaw = row["phase_deg"] + 90 * row["slot"]
            if (row["capture_key"] != cap["capture_key"] or row["provider"] != cap["provider"]
                    or row["yaw_deg"] != yaw or row["origin_deg"] != phases[row["layout"]][0]
                    or row["source_erp_sha256"] != cap["erp_sha256"]
                    or row["source_support_sha256"] != cap["support_sha256"]):
                raise ValueError("Physical view identity binding differs")
            # Independent angular equations and separable bilinear interpolation.
            longitude = np.mod(np.deg2rad(yaw) + np.arctan(xx) + np.pi, 2*np.pi) - np.pi
            px = (longitude/(2*np.pi) + .5)*width - .5
            ix = np.floor(px).astype(int)
            tx = px - ix
            x0, x1 = ix % width, (ix + 1) % width
            top = erp[iy, x0]*(1-tx)[None, :, None] + erp[iy, x1]*tx[None, :, None]
            bottom = erp[iy+1, x0]*(1-tx)[None, :, None] + erp[iy+1, x1]*tx[None, :, None]
            reference = np.rint(top*(1-ty)[..., None] + bottom*ty[..., None]).astype(np.uint8)
            genuine = support[iy, x0] & support[iy, x1] & support[iy+1, x0] & support[iy+1, x1]
            if (not genuine.all() or row["full_support"] is not True
                    or row["full_supported_pixels"] != size*size or row["full_pixels"] != size*size):
                raise ValueError("Full authentic source support fails")
            synthetic = row["treatment"] != "authentic"
            if synthetic:
                reference[mask] = 128
            if row["synthetic"] != synthetic or row["masked_pixels"] != (int(mask.sum()) if synthetic else 0):
                raise ValueError("Mask labeling differs")
            png = load(row["path"], row["sha256"])
            if row["png_sha256"] != row["sha256"] or len(png) != row["png_bytes"]:
                raise ValueError("PNG identity/size differs")
            with Image.open(io.BytesIO(png)) as im:
                if im.mode != "RGB" or im.size != (size, size):
                    raise ValueError("View shape/mode differs")
                actual = np.asarray(im).copy()
            if digest(actual.tobytes()) != row["rgb_sha256"]:
                raise ValueError("Decoded RGB identity differs")
            error = np.abs(reference.astype(np.int16) - actual.astype(np.int16))
            maximum = int(error.max())
            if maximum > 1 or (synthetic and not np.all(actual[mask] == 128)):
                raise ValueError("Independent perspective or mask pixels disagree")
            cap_error = max(cap_error, maximum)
            different += int(np.count_nonzero(error))
        max_error = max(max_error, cap_error)
        records.append({"capture_key":cap["capture_key"], "provider":cap["provider"],
                        "views_checked":32, "max_abs_uint8_difference":cap_error,
                        "differing_channels":different, "full_source_support":True})
    result = {"schema":"step9_expansion_independent_views/1", "status":"pass", "pass":True,
              "views_path":str(manifest_path), "views_sha256":manifest_sha,
              "checker_sha256":digest(Path(__file__).read_bytes()),
              "capture_count":len(captures), "view_count":32*len(captures),
              "max_abs_uint8_difference":max_error, "allowed_abs_uint8_difference":1,
              "tolerance_reason":"Independent floating-point summation may differ at uint8 rounding ties.",
              "scope":"Every bound ERP and every physical/treatment view; no producer projection functions used.",
              "limits":"Not a physical camera calibration ground truth or semantic exterior judgment.",
              "measured_bytes_read":read_bytes, "elapsed_seconds":time.monotonic()-start,
              "captures":records}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as f:
        json.dump(result, f, indent=2); f.write("\n")
    return {k:v for k,v in result.items() if k != "captures"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(check(args.views, args.out), sort_keys=True))
