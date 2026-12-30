#!/usr/bin/env python3
"""Build source-supported 1024x512 ERPs from bound Step 9 originals.

Apple uses the unchanged qualified six-face composer. Google decodes the exact
JPEG tile grid, pastes into metadata dimensions (clipping tile padding), and
LANCZOS-downsamples RGB to the same 1024x512 angular raster. Original assets
remain authoritative. This stage does not make perspective views or features.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

if __package__:
    from . import step9_expansion_acquire as acquisition
    from . import step9_provider_render as apple
    from . import broadening_b_projection as perspective
else:
    import step9_expansion_acquire as acquisition
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    import step9_provider_render as apple
    import broadening_b_projection as perspective


SCHEMA = "step9_expansion_geometry/1"
WIDTH, HEIGHT, SIDE = 1024, 512, 518
PHASES = (0.0, 45.0, 22.5, 67.5)


def sha(path: Path) -> str:
    return acquisition.sha(path)


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def save_bound(path: Path, raw: bytes) -> str:
    value = digest(raw)
    if path.exists():
        if sha(path) != value:
            raise RuntimeError(f"Existing derived output differs: {path}")
        return value
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".part")
    if temp.exists():
        raise RuntimeError(f"Unresolved partial output: {temp}")
    with temp.open("xb") as stream:
        stream.write(raw); stream.flush(); os.fsync(stream.fileno())
    os.replace(temp, path)
    return value


def png(array: np.ndarray, mode: str) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(array, mode=mode).save(buf, format="PNG", optimize=False)
    return buf.getvalue()


def apple_erp(cap: dict, assets: list[dict]):
    import pillow_heif
    pillow_heif.register_heif_opener()
    by_face = {a["face"]: a for a in assets}
    if set(by_face) != set(range(6)):
        raise ValueError("All six Apple original faces required")
    faces = []
    for face in range(6):
        a = by_face[face]
        raw = Path(a["path"]).read_bytes()
        if len(raw) != a["bytes"] or digest(raw) != a["sha256"]:
            raise RuntimeError("Apple original face changed")
        with Image.open(io.BytesIO(raw)) as im:
            if im.format not in ("HEIF", "HEIC") or im.size != (a["width"], a["height"]):
                raise ValueError("Apple original face decode differs")
            faces.append(im.convert("RGB"))
    records = sorted(cap["all_camera_calibration_metadata"], key=lambda r: r["face"])
    cameras = [apple.face_metadata(r) for r in records]
    rgb, support, contributor, mixed, high_support, polar_audit = apple.compose(faces, cameras)
    if rgb.shape != (HEIGHT, WIDTH, 3) or support.shape != (HEIGHT, WIDTH):
        raise RuntimeError("Qualified Apple composite shape differs")
    return rgb, support, contributor, mixed, {"highres_supported_pixels": int(high_support.sum()),
        "polar_alpha_audit": polar_audit, "composition": "unchanged step9_provider_render.compose"}


def google_erp(cap: dict, assets: list[dict]):
    width, height, tw, th = (cap[k] for k in ("width", "height", "tile_width", "tile_height"))
    expected = {(x,y) for x in range(math.ceil(width/tw)) for y in range(math.ceil(height/th))}
    by_grid = {(a["x"],a["y"]):a for a in assets}
    if len(by_grid) != len(assets) or set(by_grid) != expected:
        raise ValueError("Google original tile grid incomplete/duplicated")
    native = Image.new("RGB", (width, height))
    for x,y in sorted(expected):
        a = by_grid[(x,y)]
        raw = Path(a["path"]).read_bytes()
        if len(raw) != a["bytes"] or digest(raw) != a["sha256"]:
            raise RuntimeError("Google original tile changed")
        with Image.open(io.BytesIO(raw)) as im:
            if im.format != "JPEG" or im.size != (tw,th):
                raise ValueError("Google original tile decode differs")
            native.paste(im.convert("RGB"), (x*tw,y*th))
    # The canvas is exactly the full metadata dimensions. Edge tile padding is
    # outside it; every in-bounds pixel is covered by the complete tile grid.
    derived = native.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS) if (width,height)!=(WIDTH,HEIGHT) else native
    rgb = np.asarray(derived, dtype=np.uint8).copy()
    support = np.ones((HEIGHT,WIDTH), bool)
    contributor = np.ones((HEIGHT,WIDTH), np.uint8)
    mixed = np.zeros((HEIGHT,WIDTH), bool)
    return rgb, support, contributor, mixed, {"native_dimensions": [width,height],
        "tile_dimensions": [tw,th], "tile_count": len(assets),
        "edge_padding": "cropped by metadata-sized native canvas before LANCZOS",
        "composition": "qualified step9_repeat_images native pixel stitch; no native duplicate saved"}


def support_check(rgb: np.ndarray, support: np.ndarray) -> list[dict]:
    rows = []
    for phase in PHASES:
        for slot in range(4):
            yaw = phase + 90*slot
            _, valid, (_,_,_,lat) = perspective.render(rgb, support, SIDE, yaw)
            rows.append({"phase_deg": phase, "slot": slot, "yaw_deg": yaw,
                         "full_supported_pixels": int(valid.sum()), "full_pixels": SIDE*SIDE,
                         "full_support": bool(valid.all()),
                         "source_angle_lat_bounds_deg": [float(np.degrees(lat.min())),float(np.degrees(lat.max()))]})
    return rows


def output_row(cap: dict, rec: dict, receipt_path: Path) -> tuple[dict, dict | None]:
    files = rec["files"]
    for item in files.values():
        p = Path(item["path"])
        if not p.is_absolute() or p.stat().st_size != item["bytes"] or sha(p) != item["sha256"]:
            raise RuntimeError(f"Cached geometry output differs: {cap['capture_key']}")
    row = {"capture_key":cap["capture_key"],"provider":cap["provider"],"status":rec["status"],
           "geometry_receipt_path":str(receipt_path),"geometry_receipt_sha256":sha(receipt_path),
           "source_metadata_sha256":cap["metadata_sha256"],
           "erp_sha256":files["erp"]["sha256"],"support_sha256":files["support"]["sha256"]}
    view = None
    if rec["status"] == "qualified_full_support":
        view = {"capture_key":cap["capture_key"],"provider":cap["provider"],
                "erp_path":files["erp"]["path"],"erp_sha256":files["erp"]["sha256"],
                "support_path":files["support"]["path"],"support_sha256":files["support"]["sha256"]}
    return row, view


def build(roster_path: Path, acquisition_root: Path, out: Path) -> dict:
    captures = acquisition.normalized_roster(roster_path)
    plan_path = acquisition_root / "plan.json"
    plan = acquisition.read_json(plan_path)
    if (plan.get("schema") != acquisition.SCHEMA or plan["bindings"]["roster_sha256"] != sha(roster_path)
            or plan["planned_capture_count"] != len(captures)):
        raise ValueError("Frozen acquisition and roster differ")
    fetch_path = acquisition_root / "fetch_receipt.json"
    fetch_receipt = acquisition.read_json(fetch_path)
    if (fetch_receipt.get("schema") != acquisition.SCHEMA + "_fetch"
            or fetch_receipt.get("plan_sha256") != sha(plan_path)
            or fetch_receipt.get("pending_capture_keys")
            or fetch_receipt.get("provider_stops")):
        raise ValueError("Terminal acquisition without pending captures or provider stops required")
    terminal_keys = set(fetch_receipt.get("complete_capture_keys", [])) | set(fetch_receipt.get("failed_capture_keys", []))
    if terminal_keys != {c["capture_key"] for c in captures}:
        raise ValueError("Acquisition terminal population differs from frozen roster")
    out.mkdir(parents=True, exist_ok=True)
    bindings = {"schema": SCHEMA, "roster_path": str(roster_path), "roster_sha256": sha(roster_path),
                "acquisition_plan_path": str(plan_path), "acquisition_plan_sha256": sha(plan_path),
                "acquisition_fetch_receipt_path": str(fetch_path), "acquisition_fetch_receipt_sha256": sha(fetch_path),
                "acquisition_adapter_sha256": sha(Path(acquisition.__file__)),
                "apple_composer_sha256": sha(Path(apple.__file__)),
                "perspective_renderer_sha256": sha(Path(perspective.__file__)),
                "adapter_sha256": sha(Path(__file__)), "target_dimensions": [WIDTH,HEIGHT],
                "view_support_phases": list(PHASES)}
    binding_path = out / "bindings.json"
    save_bound(binding_path, (json.dumps(bindings,sort_keys=True,indent=2)+"\n").encode())
    results, view_inputs = [], []
    for cap in captures:
        key = cap["capture_key"]
        if cap["provider"] == "google" and (cap["width"] < WIDTH or cap["height"] < HEIGHT):
            results.append({"capture_key":key,"provider":cap["provider"],
                "status":"deferred_paired_resolution", "native_dimensions":[cap["width"],cap["height"]],
                "reason":"Below 1024x512 reference; requires registered paired matched-resolution analysis"})
            continue
        acquisition_receipt_path = acquisition_root / "panoramas" / (digest(key.encode())+".json")
        if not acquisition_receipt_path.exists():
            results.append({"capture_key": key, "provider": cap["provider"], "status": "missing_original_receipt"})
            continue
        acquired = acquisition.read_json(acquisition_receipt_path)
        if acquired.get("plan_sha256") != sha(plan_path) or not acquired.get("complete"):
            results.append({"capture_key": key, "provider": cap["provider"], "status": "originals_incomplete",
                            "acquisition_receipt_path": str(acquisition_receipt_path)})
            continue
        directory = out / "captures" / digest(key.encode())
        receipt_path = directory / "geometry_receipt.json"
        if receipt_path.exists():
            rec = acquisition.read_json(receipt_path)
            if (rec.get("schema") != SCHEMA+"_capture" or rec.get("capture_key") != key
                    or rec.get("provider") != cap["provider"] or rec.get("bindings") != bindings
                    or rec.get("acquisition_receipt_sha256") != sha(acquisition_receipt_path)
                    or rec.get("source_metadata_sha256") != cap["metadata_sha256"]):
                raise RuntimeError(f"Cached geometry binding differs: {key}")
            row, view = output_row(cap, rec, receipt_path)
            results.append(row)
            if view is not None:
                view_inputs.append(view)
            continue
        try:
            assets = acquisition.validate_assets(cap, acquired, full=True)
            if cap["provider"] == "apple":
                rgb, support, contributor, mixed, geometry = apple_erp(cap, assets)
            else:
                rgb, support, contributor, mixed, geometry = google_erp(cap, assets)
            views = support_check(rgb, support)
            status = "qualified_full_support" if all(v["full_support"] for v in views) else "unsupported_90_degree_context"
            files = {
                "erp": ("erp_1024x512.png", png(rgb,"RGB")),
                "support": ("erp_support.png", png((support*255).astype(np.uint8),"L")),
                "contributor": ("erp_contributor.png", png(contributor.astype(np.uint8),"L")),
                "mixed_contributor": ("erp_mixed_contributor.png", png((mixed*255).astype(np.uint8),"L"))}
            paths = {}
            for label,(name,raw) in files.items():
                p = directory/name
                paths[label] = {"path":str(p),"sha256":save_bound(p,raw),"bytes":len(raw)}
            rec = {"schema": SCHEMA+"_capture", "capture_key":key,"provider":cap["provider"],
                   "provider_id":cap["provider_id"],"status":status,
                   "acquisition_receipt_path":str(acquisition_receipt_path),
                   "acquisition_receipt_sha256":sha(acquisition_receipt_path),
                   "source_asset_sha256":[a["sha256"] for a in assets],
                   "source_metadata_sha256":cap["metadata_sha256"],"files":paths,
                   "geometry":geometry,"view_support_rows":views,
                   "erp_supported_pixels":int(support.sum()),"erp_pixels":WIDTH*HEIGHT,
                   "mixed_contributor_pixels":int(mixed.sum()),"bindings":bindings}
            save_bound(receipt_path,(json.dumps(rec,sort_keys=True,indent=2,allow_nan=False)+"\n").encode())
            row, view = output_row(cap, rec, receipt_path)
            results.append(row)
            if view is not None:
                view_inputs.append(view)
        except (ValueError, OSError) as exc:
            results.append({"capture_key":key,"provider":cap["provider"],
                "status":"geometry_failed", "failure_class":type(exc).__name__,
                "failure_message":str(exc)[:160]})
    manifest = {"schema":SCHEMA,"status":"complete_with_attrition" if len(view_inputs)!=len(captures) else "complete",
                "bindings":bindings,"planned_capture_count":len(captures),
                "qualified_capture_count":len(view_inputs),"results":results,
                "next":"Independent geometry/photo review before view rendering or inference"}
    manifest_path = out/"manifest.json"
    save_bound(manifest_path,(json.dumps(manifest,sort_keys=True,indent=2,allow_nan=False)+"\n").encode())
    view_input = {"schema":"step9_expansion_views/1","width":WIDTH,"height":HEIGHT,"captures":view_inputs,
                  "geometry_manifest_path":str(manifest_path),"geometry_manifest_sha256":sha(manifest_path)}
    input_path = out/"view_input.json"
    save_bound(input_path,(json.dumps(view_input,sort_keys=True,indent=2,allow_nan=False)+"\n").encode())
    return {"status":manifest["status"],"planned":len(captures),"qualified":len(view_inputs),
            "manifest_path":str(manifest_path),"view_input_path":str(input_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", nargs="?")
    parser.add_argument("--roster",type=Path,required=True)
    parser.add_argument("--acquisition",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.roster,args.acquisition,args.out),sort_keys=True))


if __name__ == "__main__":
    main()
