#!/usr/bin/env python3
"""Render the frozen quantity-first panorama cohort at matched angular bandwidth.

Four views are indexed, not asserted to have identical world bearings across
providers. The intended primary unit is the direction-agnostic four-view mean.
Only complete original-byte manifests are consumed; acquisition is never called.
"""
from __future__ import annotations

import argparse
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

from PIL import Image
import numpy as np
import pillow_heif

pillow_heif.register_heif_opener()

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts/archive_ingestion"))
import reproject_fix as RF  # validated Equi2Pers implementation and Apple face geometry

BASE = Path("/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/panorama_quantity_matched_20261229")
OUT = BASE / "matched_views_r1"
EQUI_SIZE = (3328, 1664)
FOV = {"standard64": 64.0, "narrow38": 38.0}
GOOGLE_YAWS = [0.0, math.pi / 2, math.pi, 3 * math.pi / 2]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def save(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    os.replace(temp, path)


def read_json(path: Path):
    raw = path.read_bytes()
    return json.loads(raw), {"path": str(path.resolve()), "sha256": sha(raw), "bytes": len(raw)}


def input_manifest(p):
    q = BASE / "panoramas" / f"{p['provider']}_{p['id']}.json"
    if not q.is_file():
        return None
    m, binding = read_json(q)
    if not m.get("complete"):
        return None
    assert m["key"] == p["key"]
    return m, binding


def face_params(cal, i):
    f = cal["faces"][i]
    assert f["index"] == i
    return f["lens_projection"]


def apple_limit(cal):
    out = []
    for i in range(4):
        l = face_params(cal, i)
        out.append(min(1.9 * math.degrees(l["fov_h"] / 2 - l["cy"]),
                       .95 * math.degrees(l["fov_s"]), 72.0))
    return min(out)


def verified_image(asset):
    data = Path(asset["path"]).read_bytes()
    assert sha(data) == asset["sha256"], asset["path"]
    with Image.open(io.BytesIO(data)) as im:
        assert im.size == (asset["width"], asset["height"])
        return im.convert("RGB")


def render_apple(face: Image.Image, lens: dict, fov: float):
    """RF._apple_face_to_rect_p geometry on the frozen common 3328x1664 canvas.

    RF's 4096x2048 canvas is replaced only to impose the common source angular
    bandwidth. The same center, lens-derived extents, level pitch and Equi2Pers
    operations are retained. No world-bearing alignment is inferred here.
    """
    ew, eh = EQUI_SIZE
    phi = math.pi - lens["fov_s"] / 2
    theta = math.pi / 2 - lens["fov_h"] / 2 - lens["cy"]
    w = math.ceil(lens["fov_s"] * eh / math.pi)
    h = math.ceil(lens["fov_h"] * eh / math.pi)
    x = math.ceil(phi * eh / math.pi)
    y = math.ceil(theta * eh / math.pi)
    equi = Image.new("RGB", EQUI_SIZE, (0, 0, 0))
    equi.paste(face.resize((w, h), Image.Resampling.LANCZOS), (x, y))
    return RF.equi_to_pers(equi, 0.0, fov)


def render_google(assets, p):
    w, h = p["width"], p["height"]
    tw, th = p["tile_width"], p["tile_height"]
    expected = {(x, y) for x in range(math.ceil(w / tw)) for y in range(math.ceil(h / th))}
    actual = {(a["x"], a["y"]) for a in assets}
    assert actual == expected and len(assets) == len(expected)
    assert w >= EQUI_SIZE[0] and h >= EQUI_SIZE[1] and w == 2 * h
    equi = Image.new("RGB", (w, h))
    for a in sorted(assets, key=lambda a: (a["x"], a["y"])):
        tile = verified_image(a)
        assert tile.size == (tw, th)
        equi.paste(tile, (a["x"] * tw, a["y"] * th))
    if (w, h) != EQUI_SIZE:
        equi = equi.resize(EQUI_SIZE, Image.Resampling.LANCZOS)
    return equi


def render_one(p, variant, cal, source_hash, requirements_hash):
    source = input_manifest(p)
    if source is None:
        return {"key": p["key"], "variant": variant, "status": "input_not_complete"}
    m, binding = source
    dest = OUT / "panoramas" / (p["provider"] + "_" + p["id"] + "__" + variant + ".json")
    if dest.is_file():
        old = json.loads(dest.read_text())
        if (old.get("status") == "complete" and old["input_manifest"]["sha256"] == binding["sha256"]
                and old["renderer_sha256"] == source_hash and old["requirements_sha256"] == requirements_hash):
            for v in old["views"]:
                assert sha(Path(v["path"]).read_bytes()) == v["sha256"]
            return old
    fov = FOV[variant]
    views = []
    if p["provider"] == "apple":
        assert cal is not None and cal["status"] == "own_exact_metadata"
        assert cal["key"] == p["key"] and apple_limit(cal) >= fov
        assets = {a["face"]: a for a in m["assets"]}
        assert set(range(4)).issubset(assets)
        for i in range(4):
            face = verified_image(assets[i])
            assert min(face.size) >= 518
            im = render_apple(face, face_params(cal, i), fov)
            views.append((i, im, {"face_index": i, "face_yaw_rad": cal["faces"][i]["position"]["yaw"]}))
    else:
        equi = render_google(m["assets"], p)
        for i, yaw in enumerate(GOOGLE_YAWS):
            im = RF.equi_to_pers(equi, yaw, fov)
            views.append((i, im, {"equi_relative_yaw_rad": yaw}))
    out_views = []
    for i, im, orientation in views:
        assert im.size == (518, 518)
        path = OUT / "images" / (p["provider"] + "_" + p["id"] + "__" + variant + f"__v{i}.jpg")
        path.parent.mkdir(parents=True, exist_ok=True)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=90, subsampling=0)
        raw = buf.getvalue()
        tmp = path.with_suffix(".jpg.tmp")
        tmp.write_bytes(raw)
        os.replace(tmp, path)
        out_views.append({"index": i, "path": str(path), "sha256": sha(raw), "bytes": len(raw),
                          "width": 518, "height": 518, "orientation": orientation})
    rec = {"key": p["key"], "variant": variant, "fov_deg": fov, "status": "complete",
           "input_manifest": binding, "renderer_sha256": source_hash,
           "requirements_sha256": requirements_hash, "views": out_views,
           "calibration_tile_sha256": cal["raw_tile"]["sha256"] if cal else None,
           "heading_radians_metadata": p["metadata"].get("heading_radians"),
           "heading_convention": "Apple 0 north/90 west; Google 0 north/90 east; indexed views are NOT certified same-world-direction",
           "aggregation": "Four-view mean is invariant to view permutations, not arbitrary camera rotation",
           "source_zoom": m.get("source_zoom", 0 if "reused_manifest" in m else p.get("zoom")),
           "source_angular_canvas": list(EQUI_SIZE)}
    save(dest, rec)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--canary", action="store_true")
    ap.add_argument("--run", action="store_true")
    args = ap.parse_args()
    assert args.canary != args.run
    plan, pb = read_json(BASE / "plan.json")
    cat, cb = read_json(BASE / "selected_metadata.json")
    cal, kb = read_json(BASE / "camera_calibration.json")
    req, rb = read_json(BASE / "rendering_requirements.json")
    assert req["calibration_sha256"] == kb["sha256"], "Calibration changed after rendering requirements were frozen"
    assert req["common_equirectangular_pixels"] == list(EQUI_SIZE)
    assert req["standard_arm_fov_deg"] == FOV["standard64"]
    assert req["narrow_arm_fov_deg"] == FOV["narrow38"]
    assert plan["catalog_binding"]["sha256"] == cb["sha256"]
    by_key = {p["key"]: p for p in plan["panoramas"]}
    cals = {r["key"]: r for r in cal["records"]}
    narrow = set(req["narrow_apple_keys"])
    variants = {k: {"narrow38"} if k in narrow else {"standard64"} for k in by_key}
    for group in cat["pair_groups"].values():
        for pair in group:
            if narrow.intersection(pair["members"]):
                for key in pair["members"]: variants[key].add("narrow38")
    # Canary uses the first fully acquired pair in each provider, frozen metadata order.
    if args.canary:
        selected = []
        for group_name in ("google_primary", "apple_primary"):
            for pair in cat["pair_groups"][group_name]:
                if all(input_manifest(by_key[k]) is not None for k in pair["members"]):
                    selected.extend(pair["members"])
                    break
        assert len(selected) == 4, "No complete Google and Apple canary pair"
    else:
        selected = list(by_key)
    source_hash = sha(Path(__file__).read_bytes())
    started = time.monotonic()
    records = []
    for key in selected:
        p = by_key[key]
        for variant in sorted(variants[key]):
            try:
                record = render_one(p, variant, cals.get(key), source_hash, rb["sha256"])
            except Exception as exc:
                record = {"key": key, "variant": variant, "status": "error", "error_class": type(exc).__name__,
                          "error": str(exc)[:200]}
            records.append(record)
            print(json.dumps({"key": key, "variant": variant, "status": record["status"]}), flush=True)
    summary = {"schema": "matched_panorama_views_v1", "mode": "canary" if args.canary else "run",
               "selection": pb, "catalog": cb, "calibration": kb, "requirements": rb,
               "renderer_sha256": source_hash, "elapsed_seconds": time.monotonic() - started,
               "counts": {s: sum(r["status"] == s for r in records) for s in ("complete", "input_not_complete", "error")},
               "records": [{"key": r["key"], "variant": r["variant"], "status": r["status"],
                            "error": r.get("error")} for r in records],
               "direction_gate": "Indexed views only; primary intended four-view panorama mean; no exact world-bearing equivalence claim"}
    save(OUT / ("canary.json" if args.canary else "manifest.json"), summary)
    print(json.dumps({"summary": str(OUT / ("canary.json" if args.canary else "manifest.json")),
                      "counts": summary["counts"], "elapsed_seconds": summary["elapsed_seconds"]}), flush=True)
    return 0 if summary["counts"]["error"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
