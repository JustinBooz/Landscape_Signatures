"""Prepare lossless full Google equirectangles for the selected repeat cohort.

Reads only frozen selections, analysis rosters, and retained original tile assets.
Does not infer heading or create Apple pixels from incomplete face coverage.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
from pathlib import Path

from PIL import Image


BASE = Path("/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/panorama_repeat_expansion_20261229")
OUT = BASE / "whole_panorama_fallback" / "prepare"


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def binding(path: Path) -> dict:
    raw = path.read_bytes()
    return {"path": str(path), "bytes": len(raw), "sha256": sha(raw)}


def load(path: Path) -> tuple[dict, dict]:
    raw = path.read_bytes()
    return json.loads(raw), {"path": str(path), "bytes": len(raw), "sha256": sha(raw)}


def save(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    os.replace(temp, path)


def selected() -> tuple[list[dict], dict, list[dict]]:
    inputs = []
    quartets = {}
    captures = {}
    batch = {}
    for name, tag in (("google_batch1_selection.json", "batch1"),
                      ("google_batch2_selection.json", "batch2")):
        doc, bound = load(BASE / name)
        inputs.append(bound)
        captures.update(doc["captures"])
        for q in doc["quartets"]:
            quartets[q["quartet_id"]] = q
            batch[q["quartet_id"]] = tag
    selected_ids = set()
    for path in sorted((BASE / "analysis" / "graphs").glob("*.json")):
        if path.name == "receipt.json":
            continue
        doc, bound = load(path)
        inputs.append(bound)
        for row in doc["roster"]:
            if row["eligible"] and row["a"].startswith("google:"):
                selected_ids.add(row["id"].split(":")[0])
    assert len(selected_ids) == 80, len(selected_ids)
    chosen = []
    for qid in sorted(selected_ids):
        q = quartets[qid]
        assert len(q["keys"]) == 4 and all(k in captures for k in q["keys"])
        chosen.append({"quartet_id": qid, "keys": q["keys"], "batch": batch[qid],
                       "label": q["label"], "allocation": q["allocation"]})
    assert len({k for q in chosen for k in q["keys"]}) == 320
    return chosen, captures, inputs


def source_manifest(key: str, batch: str) -> tuple[dict, dict]:
    pid = key.removeprefix("google:")
    doc, bound = load(BASE / "collection" / batch / "panoramas" / f"google_{pid}.json")
    assert doc["complete"] and doc["key"] == key and doc["id"] == pid
    return doc, bound


def render_one(key: str, batch: str, target_w: int) -> dict:
    doc, source = source_manifest(key, batch)
    w, h = map(int, doc["dimensions"])
    assert w == 2 * h and target_w in (1024, 1664) and w >= target_w
    tile = doc["tile_size"]
    if isinstance(tile, dict):
        tw, th = int(tile["x"]), int(tile["y"])
    else:
        tw, th = map(int, tile)
    assets = doc["assets"]
    expected = {(x, y) for x in range(math.ceil(w / tw)) for y in range(math.ceil(h / th))}
    assert {(a["x"], a["y"]) for a in assets} == expected and len(assets) == len(expected)
    original = Image.new("RGB", (w, h))
    asset_bindings = []
    for a in sorted(assets, key=lambda x: (x["y"], x["x"])):
        path = Path(a["path"])
        raw = path.read_bytes()
        assert sha(raw) == a["sha256"] and len(raw) == a["bytes"]
        with Image.open(io.BytesIO(raw)) as tile_image:
            tile_image.load()
            assert tile_image.size == (a["width"], a["height"])
            original.paste(tile_image.convert("RGB"), (a["x"] * tw, a["y"] * th))
        asset_bindings.append({"x": a["x"], "y": a["y"], "path": str(path),
                               "bytes": len(raw), "sha256": a["sha256"]})
    image = original if w == target_w else original.resize(
        (target_w, target_w // 2), Image.Resampling.LANCZOS)
    assert image.size == (target_w, target_w // 2)
    pid = key.removeprefix("google:")
    dest = OUT / "originals" / f"google_{pid}__eq{target_w}.png"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".png.tmp")
    image.save(tmp, format="PNG", compress_level=1)
    os.replace(tmp, dest)
    return {"frame_id": f"{key}|whole_equirect_eq{target_w}", "capture_key": key,
            "provider": "google", "representation": "full_2to1_equirectangular_RGB_PNG",
            "path": str(dest), "width": target_w, "height": target_w // 2,
            "file": binding(dest), "native_dimensions": [w, h],
            "source_manifest": source, "original_tile_assets": asset_bindings,
            "pixel_operation": "stitch_exact_tiles_and_crop_only_declared_tile_edge_padding"
            if w == target_w else "stitch_exact_tiles_crop_only_declared_tile_edge_padding_then_full_frame_LANCZOS_resize",
            "world_alignment": "none"}


def apple_coverage() -> dict:
    # Four retained horizon faces omit the separate zenith and nadir cameras.
    manifest_dir = BASE / "other_sources" / "apple_collection" / "panoramas"
    calibration, cal_binding = load(BASE / "other_sources" / "apple_collection" / "camera_calibration.json")
    records = []
    for row in calibration["records"]:
        key = row["key"]
        path = manifest_dir / f"apple_{key.removeprefix('apple:')}.json"
        doc, bound = load(path)
        saved = sorted(int(a["face"]) for a in doc["assets"])
        specified = sorted(int(f["index"]) for f in row["faces"])
        assert saved == [0, 1, 2, 3] and specified == [0, 1, 2, 3, 4, 5]
        records.append({"capture_key": key, "source_manifest": bound,
                        "retained_face_indices": saved, "calibrated_camera_indices": specified,
                        "missing_zenith_nadir_faces": [4, 5]})
    return {"status": "whole_sphere_unavailable_from_retained_four_faces",
            "reason": "The calibration specifies separate zenith and nadir faces 4 and 5, but saved original assets contain only horizon faces 0-3. No absent sky or ground was synthesized.",
            "calibration": cal_binding, "captures": records}


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    stat = os.statvfs(OUT.parent)
    free = stat.f_bavail * stat.f_frsize
    assert free >= 40 * 2**30, f"less than 40 GiB free at {OUT.parent}: {free}"
    chosen, captures, inputs = selected()
    apple = apple_coverage()
    rows = []
    quartet_rows = []
    for q in chosen:
        source_dims = []
        rendered = []
        for key in q["keys"]:
            manifest, _ = source_manifest(key, q["batch"])
            source_dims.append(manifest["dimensions"])
            rec_path = BASE / "collection" / q["batch"] / "rendered" / f"google_{key.removeprefix('google:')}.json"
            rec, bound = load(rec_path)
            assert rec["status"] == "complete" and rec["key"] == key
            rendered.append((rec["target_equirectangular"], bound))
        widths = {int(x[0][0]) for x in rendered}
        assert len(widths) == 1, (q["quartet_id"], widths)
        target_w = widths.pop()
        assert target_w == min(1664, *(int(d[0]) for d in source_dims))
        for key, (_, render_binding) in zip(q["keys"], rendered):
            row = render_one(key, q["batch"], target_w)
            row["quartet_id"] = q["quartet_id"]
            row["frozen_perspective_render_manifest"] = render_binding
            row["capture_date"] = captures[key]["capture_date"]
            rows.append(row)
        quartet_rows.append({"quartet_id": q["quartet_id"], "keys": q["keys"],
                             "batch": q["batch"], "matched_width": target_w,
                             "label": q["label"], "allocation": q["allocation"]})
    assert len(rows) == 320 and len(quartet_rows) == 80
    manifest = {"schema": "panorama_whole_fallback_prepare_v1",
                "status": "prepared_images_only_no_embeddings_or_effects",
                "geometry": "full 2:1 equirectangular angular domain; full-frame downsampling when needed, saved losslessly after resampling; no perspective crop, center crop, synthetic fill, or heading alignment",
                "source_inputs": inputs, "script": binding(Path(__file__)),
                "quartets": quartet_rows, "frames": rows,
                "apple": apple, "counts": {"google_quartets": 80, "google_frames": 320,
                                    "apple_complete_sphere_frames": 0}}
    save(OUT / "manifest.json", manifest)
    print(json.dumps({"manifest": str(OUT / "manifest.json"), "counts": manifest["counts"]}))


if __name__ == "__main__":
    main()
