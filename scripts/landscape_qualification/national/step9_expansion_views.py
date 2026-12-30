#!/usr/bin/env python3
"""Versioned Step 9 physical crop and synthetic horizon-context views.

Input is a JSON object with schema ``step9_expansion_views/1``, width 1024,
height 512, and ``captures``. Each capture binds capture_key, provider,
erp_path, erp_sha256, support_path, and support_sha256. Source images are never
changed. The horizon-context treatment is synthetic and is admitted only after
every authentic 90-degree view has complete source support.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

if __package__:
    from . import broadening_b_projection as projection
else:
    import broadening_b_projection as projection


SCHEMA = "step9_expansion_views/1"
WIDTH, HEIGHT, SIDE = 1024, 512, 518
LAYOUTS = {"A": (0.0, 45.0), "B": (22.5, 67.5)}
TREATMENTS = ("authentic", "horizon_context25")
REQUIRED = ("capture_key", "provider", "erp_path", "erp_sha256",
            "support_path", "support_sha256")
MAX_SOURCE_BYTES = 64 * 1024 * 1024


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def canonical(obj: object) -> bytes:
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"),
                       ensure_ascii=False, allow_nan=False) + "\n").encode()


def read_bound(path: Path, expected: str) -> bytes:
    size = path.stat().st_size
    if not 0 < size <= MAX_SOURCE_BYTES:
        raise ValueError(f"Source size outside bound: {path}: {size}")
    raw = path.read_bytes()
    if digest(raw) != expected:
        raise ValueError(f"Source hash differs: {path}")
    return raw


def load_capture(rec: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    erp_raw = read_bound(Path(rec["erp_path"]), rec["erp_sha256"])
    support_raw = read_bound(Path(rec["support_path"]), rec["support_sha256"])
    with Image.open(io.BytesIO(erp_raw)) as im:
        if im.size != (WIDTH, HEIGHT) or im.mode != "RGB":
            raise ValueError(f"ERP must be RGB {WIDTH}x{HEIGHT}: {rec['capture_key']}")
        rgb = np.asarray(im, dtype=np.uint8).copy()
    with Image.open(io.BytesIO(support_raw)) as im:
        if im.size != (WIDTH, HEIGHT) or im.mode != "L":
            raise ValueError(f"Support must be L {WIDTH}x{HEIGHT}: {rec['capture_key']}")
        arr = np.asarray(im, dtype=np.uint8)
        if not np.all((arr == 0) | (arr == 255)):
            raise ValueError(f"Support is not binary: {rec['capture_key']}")
        support = (arr == 255).copy()
    info = {"erp_bytes": len(erp_raw), "support_bytes": len(support_raw),
            "decoded_erp_rgb_sha256": digest(rgb.tobytes()),
            "decoded_support_sha256": digest(support.tobytes()),
            "source_supported_pixels": int(support.sum())}
    return rgb, support, info


def png_bytes(rgb: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buffer, format="PNG", optimize=False)
    return buffer.getvalue()


def write_bound(path: Path, raw: bytes) -> str:
    expected = digest(raw)
    if path.exists():
        if digest(path.read_bytes()) != expected:
            raise RuntimeError(f"Existing output differs: {path}")
        return expected
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    if temporary.exists():
        raise RuntimeError(f"Unresolved partial output: {temporary}")
    with temporary.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    return expected


def phase_name(phase: float) -> str:
    # Tenths of a degree preserve 22.5 and 67.5 without rounding collisions.
    return f"p{int(round(phase * 10)):04d}"


def validate_input(manifest: dict) -> list[dict]:
    if manifest.get("schema") != SCHEMA or not isinstance(manifest.get("captures"), list):
        raise ValueError(f"Input requires schema {SCHEMA} and captures array")
    if manifest.get("width") != WIDTH or manifest.get("height") != HEIGHT:
        raise ValueError(f"Input requires width {WIDTH}, height {HEIGHT}")
    captures = manifest["captures"]
    if not captures:
        raise ValueError("Empty capture roster")
    seen = set()
    out = []
    for rec in captures:
        if not isinstance(rec, dict) or any(k not in rec for k in REQUIRED):
            raise ValueError("Capture missing required binding")
        key = rec["capture_key"]
        if not isinstance(key, str) or not key or key in seen:
            raise ValueError("Capture keys must be unique nonempty strings")
        seen.add(key)
        if not isinstance(rec["provider"], str) or not rec["provider"]:
            raise ValueError(f"Provider missing: {key}")
        for k in ("erp_sha256", "support_sha256"):
            if not isinstance(rec[k], str) or len(rec[k]) != 64 or any(c not in "0123456789abcdef" for c in rec[k]):
                raise ValueError(f"Invalid SHA256: {key}/{k}")
        for k in ("erp_path", "support_path"):
            if not isinstance(rec[k], str) or not Path(rec[k]).is_absolute():
                raise ValueError(f"Absolute source path required: {key}/{k}")
        out.append({k: rec[k] for k in REQUIRED})
    return out


def synthetic_fixtures() -> dict:
    """Small source-only geometry controls; never used as empirical views."""
    side = 129
    x, y, lon, lat = projection.projection_map(WIDTH, HEIGHT, side, 90.0)
    middle = side // 2
    if not (abs(lon[middle, middle] - math.pi / 2) < 1e-14
            and abs(lat[middle, middle]) < 1e-14
            and abs(x[middle, middle] - (0.75 * WIDTH - 0.5)) < 1e-10
            and abs(y[middle, middle] - (0.5 * HEIGHT - 0.5)) < 1e-10):
        raise AssertionError("Known center ray differs")
    rgb = np.zeros((8, 16, 3), np.uint8)
    rgb[:, :, 0] = np.arange(16, dtype=np.uint8)[None, :] * 13
    rgb[:, :, 1] = np.arange(8, dtype=np.uint8)[:, None] * 19
    rgb[:, :, 2] = 73
    support = np.ones((8, 16), bool)
    base, base_valid, _ = projection.render(rgb, support, 33, 0.0)
    rolled = np.roll(rgb, 4, axis=1)
    rolled_support = np.roll(support, 4, axis=1)
    compensated, valid, _ = projection.render(rolled, rolled_support, 33, 90.0)
    error = np.abs(base.astype(np.int16) - compensated.astype(np.int16))
    if not np.array_equal(valid, base_valid) or int(error.max()) > 1:
        raise AssertionError("Source-roll/heading compensation differs")
    seam, seam_valid = projection.sample_bilinear(
        rgb, support, np.array([[-0.5, 15.5]]), np.array([[3.0, 3.0]]))
    if not seam_valid.all() or not np.array_equal(seam[0, 0], seam[0, 1]):
        raise AssertionError("Periodic wrap fixture differs")
    return {"known_ray": "pass", "wrap": "pass",
            "source_roll_yaw": "pass", "roll_max_abs_rgb": int(error.max())}


def run(input_path: Path, output_root: Path) -> dict:
    began = time.monotonic()
    input_raw = input_path.read_bytes()
    captures = validate_input(json.loads(input_raw))
    fixture = synthetic_fixtures()
    script_sha = digest(Path(__file__).read_bytes())
    renderer_sha = digest(Path(projection.__file__).read_bytes())
    bindings = {"input_sha256": digest(input_raw), "adapter_sha256": script_sha,
                "renderer_sha256": renderer_sha, "width": WIDTH, "height": HEIGHT,
                "side": SIDE, "fov_degrees": 90, "layouts": LAYOUTS,
                "treatments": TREATMENTS, "synthetic_horizon_cut_deg": 25,
                "synthetic_rgb": [128, 128, 128]}
    output_root.mkdir(parents=True, exist_ok=True)
    # This is written before any view so even an interrupted run is bound.
    write_bound(output_root / "bindings.json", canonical(bindings))
    receipt_path = output_root / "manifest.json"
    if receipt_path.exists():
        old = json.loads(receipt_path.read_bytes())
        if old.get("bindings") != json.loads(canonical(bindings)):
            raise RuntimeError("Existing manifest has different bindings")
        if [r["capture_key"] for r in old.get("captures", [])] != [r["capture_key"] for r in captures]:
            raise RuntimeError("Existing manifest has different capture order")
    rows = []
    for rec in captures:
        rgb, support, source_info = load_capture(rec)
        authentic = []
        # Eligibility precedes masking and any output write for this capture.
        for layout, phases in LAYOUTS.items():
            for phase in phases:
                for slot in range(4):
                    yaw = phase + 90.0 * slot
                    image, valid, (_, _, _, lat) = projection.render(rgb, support, SIDE, yaw)
                    if not valid.all():
                        raise ValueError(f"Incomplete genuine 90-degree source support: {rec['capture_key']}/{layout}/{phase}/{slot}: {int(valid.sum())}/{SIDE*SIDE}")
                    authentic.append((layout, phase, slot, yaw, image, lat))
        capture_dir = output_root / "captures" / digest(rec["capture_key"].encode())
        view_rows = []
        for layout, phase, slot, yaw, image, lat in authentic:
            for treatment in TREATMENTS:
                if treatment == "authentic":
                    rendered = image
                else:
                    rendered = image.copy()
                    rendered[np.abs(np.degrees(lat)) > 25.0] = 128
                rel = Path("captures") / capture_dir.name / treatment / layout / f"{phase_name(phase)}_s{slot}.png"
                raw = png_bytes(rendered)
                png_sha = write_bound(output_root / rel, raw)
                view_rows.append({"capture_key": rec["capture_key"], "provider": rec["provider"],
                                  "treatment": treatment, "synthetic": treatment != "authentic",
                                  "layout": layout, "origin_deg": LAYOUTS[layout][0],
                                  "phase_deg": phase, "slot": slot,
                                  "yaw_deg": yaw, "path": str(output_root / rel),
                                  "sha256": png_sha, "png_sha256": png_sha,
                                  "rgb_sha256": digest(rendered.tobytes()),
                                  "png_bytes": len(raw), "full_supported_pixels": SIDE * SIDE,
                                  "full_pixels": SIDE * SIDE, "full_support": True,
                                  "masked_pixels": 0 if treatment == "authentic" else int(np.count_nonzero(np.abs(np.degrees(lat)) > 25.0)),
                                  "source_erp_sha256": rec["erp_sha256"],
                                  "source_support_sha256": rec["support_sha256"]})
        rows.append({**rec, **source_info, "views": view_rows})
    result = {"schema": SCHEMA, "status": "complete", "bindings": json.loads(canonical(bindings)),
              "source_only_synthetic_fixtures": fixture, "capture_count": len(rows),
              "view_count": sum(len(r["views"]) for r in rows), "captures": rows,
              "source_bindings": [{k: r[k] for k in REQUIRED} for r in rows],
              "view_rows": [v for r in rows for v in r["views"]],
              "interpretation": "Authentic views have genuine full 90-degree ray support. horizon_context25 is a synthetic fixed-RGB input-context sensitivity, not source imagery or proof of seam/blur removal.",
              "elapsed_seconds": time.monotonic() - began}
    if receipt_path.exists():
        comparable = dict(result)
        comparable["elapsed_seconds"] = old["elapsed_seconds"]
        if canonical(comparable) != canonical(old):
            raise RuntimeError("Existing manifest differs from regenerated bound outputs")
    else:
        write_bound(receipt_path, canonical(result))
    return {"manifest_path": str(receipt_path), "capture_count": result["capture_count"],
            "view_count": result["view_count"], "status": result["status"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=False)
    parser.add_argument("--out", type=Path, required=False)
    parser.add_argument("--fixtures-only", action="store_true")
    args = parser.parse_args()
    if args.fixtures_only:
        print(json.dumps(synthetic_fixtures(), sort_keys=True))
        return
    if args.input is None or args.out is None:
        parser.error("--input and --out required unless --fixtures-only")
    print(json.dumps(run(args.input, args.out), sort_keys=True))


if __name__ == "__main__":
    main()
