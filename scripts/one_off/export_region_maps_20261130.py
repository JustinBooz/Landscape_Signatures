#!/usr/bin/env python3
"""Print exports from delivered region memberships, never a screenshot or refit.

Run through _gated_run.sh 6. Peak arrays stay below 3 GiB at the default widths;
the source contains 9.57 million points, not an all-pairs representation. The
transparent, clean-black and annotated PNGs share the same geographic raster.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import convolve

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "v2_data/cloudflare_main_v2_20261008/atlas/region_explorer"
DEST = Path("/media/jubooz/Data_2/map_exports_20261130/regions")
BOUNDARY = ROOT / "webapp_v2/swiss_boundary_2056.json"
FONT = Path("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf")
MODEL = "9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475"
SPECS = (
    ("national/gaussian_00001", "switzerland_gaussian1km", "Switzerland", "1 km Gaussian neighbourhood"),
    ("national/adaptive_00030", "switzerland_adaptive30", "Switzerland", "Adaptive support of at least 30 captures"),
    ("city-zurich/adaptive_00030", "zurich_15km", "Zürich", "15 km core · adaptive support of at least 30 captures"),
    ("city-biel-bienne/adaptive_00030", "biel_bienne_15km", "Biel/Bienne", "15 km core · adaptive support of at least 30 captures"),
    ("city-zug/adaptive_00030", "zug_15km", "Zug", "15 km core · adaptive support of at least 30 captures"),
)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    tmp = path.with_suffix(".json.partial")
    with tmp.open("w") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def read_checked(path, expected_sha):
    raw = Path(path).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == expected_sha, f"Source hash mismatch: {path}"
    return raw


def hierarchy(meta, root):
    raw = gzip.decompress(read_checked(root / meta["file"], meta["sha256"]))
    magic, count, ncuts, finest = map(int, np.frombuffer(raw, dtype="<u4", count=4))
    assert magic == 0x31584552 and meta["model"] == MODEL and meta["delivery_verified"]
    low, high = meta["cuts"]
    assert count == meta["cells"] and ncuts == high - low + 1 and finest == high
    off = 16
    cells = np.frombuffer(raw, dtype="<u4", count=count, offset=off)
    off += 4 * count
    fine = np.frombuffer(raw, dtype="<u2", count=count, offset=off)
    off += 2 * count
    merges = np.frombuffer(raw, dtype="<u2", count=ncuts * finest, offset=off).reshape(ncuts, finest)
    off += 2 * ncuts * finest
    palettes = np.frombuffer(raw, dtype="u1", offset=off).reshape(-1, 3)
    assert len(palettes) == sum(range(low, high + 1))
    assert len(np.unique(cells)) == count and cells.max() < meta["width"] * meta["height"]
    assert fine.max() < finest
    return cells, fine, merges, palettes


def cut_arrays(meta, pack, cut):
    cells, fine, merges, palettes = pack
    low, high = meta["cuts"]
    assert low <= cut <= high
    labels = merges[cut - low, fine]
    assert labels.min() == 0 and labels.max() == cut - 1 and len(np.unique(labels)) == cut
    start = sum(range(low, cut))
    palette = palettes[start:start + cut]
    lookup = np.full(meta["width"] * meta["height"], -1, np.int16)
    lookup[cells] = labels
    return lookup, palette


def load_points(root, manifest):
    xy = np.empty((manifest["captures"], 2), dtype=np.float32)
    offset = 0
    for part in manifest["parts"]:
        raw = gzip.decompress(read_checked(root / part["file"], part["sha256"]))
        block = np.frombuffer(raw, dtype="<f4").reshape(-1, 2)
        assert len(block) == part["points"] and np.isfinite(block).all()
        xy[offset:offset + len(block)] = block
        offset += len(block)
    assert offset == len(xy)
    return xy


def point_labels(xy, meta, lookup, bbox):
    west, south, east, north = bbox
    selection = ((xy[:, 0] >= west) & (xy[:, 0] < east) &
                 (xy[:, 1] >= south) & (xy[:, 1] < north))
    indices = np.flatnonzero(selection)
    points = xy[indices].astype(np.float64)
    mw, ms, _, _ = meta["bounds"]
    spacing = meta["analysis_spacing_m"]
    cols = np.floor((points[:, 0] - mw) / spacing).astype(np.int32)
    rows = np.floor((points[:, 1] - ms) / spacing).astype(np.int32)
    inside = (cols >= 0) & (rows >= 0) & (cols < meta["width"]) & (rows < meta["height"])
    labels = np.full(len(points), -1, np.int16)
    labels[inside] = lookup[rows[inside] * meta["width"] + cols[inside]]
    valid = labels >= 0
    return points[valid], labels[valid], dict(captures_in_extent=int(selection.sum()),
                                             supported_captures=int(valid.sum()))


def disk_kernel(radius, supersample=64):
    """Area-coverage antialiasing of a fixed printed circular point symbol."""
    reach = int(np.ceil(radius + .5))
    offsets = np.arange(-reach, reach + 1)
    fine = (np.arange(supersample) + .5) / supersample - .5
    result = np.empty((len(offsets), len(offsets)), np.float32)
    for j, y in enumerate(offsets):
        for i, x in enumerate(offsets):
            result[j, i] = np.mean((x + fine[None, :])**2 + (y + fine[:, None])**2 <= radius**2)
    return result


def swiss_mask(bbox, width, height):
    from rasterio.features import rasterize
    from rasterio.transform import from_bounds
    geo = json.loads(BOUNDARY.read_text())["geometry"]
    return rasterize([(geo, 1)], out_shape=(height, width),
                     transform=from_bounds(*bbox, width, height), fill=0, dtype="uint8")


def point_raster(points, labels, palette, bbox, width, radius, national):
    west, south, east, north = bbox
    height = round(width * (north - south) / (east - west))
    px = np.floor((points[:, 0] - west) * width / (east - west)).astype(np.int32)
    py = np.floor((north - points[:, 1]) * height / (north - south)).astype(np.int32)
    good = (px >= 0) & (py >= 0) & (px < width) & (py < height)
    flat = py[good].astype(np.int64) * width + px[good]
    labels = labels[good]
    del px, py, good
    size = width * height
    mass = np.bincount(flat, minlength=size).astype(np.float32).reshape(height, width)
    occupied = int(np.count_nonzero(mass))
    kernel = disk_kernel(radius)
    coverage = convolve(mass, kernel, mode="constant", cval=0)
    del mass
    supported = coverage > 0
    rgba = np.zeros((height, width, 4), np.uint8)
    for channel in range(3):
        weighted = np.bincount(flat, weights=palette[labels, channel], minlength=size)
        weighted = weighted.astype(np.float32).reshape(height, width)
        convolve(weighted, kernel, output=weighted, mode="constant", cval=0)
        np.divide(weighted, coverage, out=weighted, where=supported)
        rgba[:, :, channel][supported] = np.rint(weighted[supported]).clip(0, 255).astype(np.uint8)
        del weighted
    rgba[:, :, 3] = np.rint(255 * np.minimum(coverage, 1)).astype(np.uint8)
    del coverage, supported
    if national:
        mask = swiss_mask(bbox, width, height)
        rgba[mask == 0] = 0
    return Image.fromarray(rgba, "RGBA"), dict(
        captures_rasterized=len(flat), occupied_center_pixels=occupied,
        visible_pixels=int(np.count_nonzero(rgba[:, :, 3])),
        symbol_diameter_pixels=2 * radius, symbol_diameter_print_points=2 * radius * 72 / 300,
        antialiasing="64×64 subpixel area-coverage kernel, point centres quantized to output pixels",
        overlap="Only displayed RGB is averaged when symbols overlap, weighted by capture multiplicity and symbol coverage; memberships are unchanged")


def exact_field_image(meta, lookup, palette, bbox, width, national):
    """Draw each saved assignment as its original square analytical footprint."""
    west, south, east, north = bbox
    height = round(width * (north - south) / (east - west))
    mw, ms, _, _ = meta["bounds"]
    s = meta["analysis_spacing_m"]
    columns = np.floor((west + (np.arange(width) + .5) / width * (east - west) - mw) / s).astype(int)
    rows = np.floor((north - (np.arange(height) + .5) / height * (north - south) - ms) / s).astype(int)
    assert columns.min() >= 0 and columns.max() < meta["width"]
    assert rows.min() >= 0 and rows.max() < meta["height"]
    rgba = np.zeros((height, width, 4), np.uint8)
    grid = lookup.reshape(meta["height"], meta["width"])
    for start in range(0, height, 128):
        labels = grid[rows[start:start + 128, None], columns[None, :]]
        good = labels >= 0
        block = rgba[start:start + len(labels)]
        block[:, :, :3][good] = palette[labels[good]]
        block[:, :, 3][good] = 255
    if national:
        rgba[swiss_mask(bbox, width, height) == 0] = 0
    return Image.fromarray(rgba, "RGBA")


def presentation(image, name, description, cut, spacing, bbox):
    width, height = image.size
    canvas = Image.new("RGB", (width, height + 240), "black")
    canvas.paste(image, (0, 144), image.getchannel("A"))
    draw = ImageDraw.Draw(canvas)
    title_font = ImageFont.truetype(str(FONT), 60)
    label_font = ImageFont.truetype(str(FONT), 32)
    draw.text((72, 18), f"{name} · {cut} geographic regions", font=title_font, fill="white")
    draw.text((72, 92), f"{description} · {int(spacing)} m analytical grid", font=label_font, fill="#c8c8c8")
    distance = 50000 if bbox[2] - bbox[0] > 100000 else 2000
    length = round(distance * width / (bbox[2] - bbox[0]))
    y = height + 184
    draw.line((72, y, 72 + length, y), fill="white", width=5)
    draw.line((72, y - 8, 72, y + 8), fill="white", width=4)
    draw.line((72 + length, y - 8, 72 + length, y + 8), fill="white", width=4)
    draw.text((72, y + 13), "0", font=label_font, fill="white")
    draw.text((72 + length, y + 13), f"{distance // 1000} km", anchor="ra", font=label_font, fill="white")
    draw.text((width - 113, height + 159), "N", font=label_font, fill="white", anchor="ma")
    draw.line((width - 113, height + 218, width - 113, height + 196), fill="white", width=4)
    draw.polygon([(width - 113, height + 189), (width - 122, height + 200),
                  (width - 104, height + 200)], fill="white")
    return canvas


def save_png(image, path, dpi=300):
    tmp = path.with_suffix(".png.partial")
    image.save(tmp, format="PNG", dpi=(dpi, dpi), compress_level=5)
    tmp.replace(path)
    with Image.open(path) as back:
        assert back.size == image.size and back.mode == image.mode
        assert max(abs(d - dpi) for d in back.info["dpi"]) < .01
        # PNG is lossless; verify the full decoded raster rather than a screenshot.
        assert np.array_equal(np.asarray(back), np.asarray(image))
    return dict(file=path.name, sha256=sha(path), bytes=path.stat().st_size,
                width=image.width, height=image.height, dpi=dpi, mode=image.mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, default=DEST)
    parser.add_argument("--national-width", type=int, default=8000)
    parser.add_argument("--city-width", type=int, default=6000)
    parser.add_argument("--radius-px", type=float, default=2.)
    args = parser.parse_args()
    assert 128 <= args.national_width <= 8000 and 128 <= args.city_width <= 6000
    assert 0 < args.radius_px <= 3
    args.out.mkdir(parents=True, exist_ok=True)
    index_path = args.source / "index.json"
    index = json.loads(index_path.read_text())
    point_path = args.source / index["point_index"]
    point_index = json.loads(point_path.read_text())
    assert index["model"] == point_index["model"] == MODEL
    assert index["verified_primary_count"] == index["verified_diagnostic_count"] == 393
    assert index["pending_diagnostic_primary_count"] == 0
    maps = {item["id"]: item for item in index["maps"]}
    binding = dict(model=MODEL, index_sha256=sha(index_path), points_sha256=sha(point_path),
                   boundary_sha256=sha(BOUNDARY), renderer_sha256=sha(Path(__file__)),
                   font_sha256=sha(FONT), national_width=args.national_width,
                   city_width=args.city_width, point_radius_px=args.radius_px)
    final_path = args.out / "EXPORT_MANIFEST.json"
    if final_path.exists():
        old = json.loads(final_path.read_text())
        if old.get("binding") == binding and all(
                sha(args.out / f["file"]) == f["sha256"] for m in old["maps"] for f in m["files"].values()):
            print("Verified existing complete exports", flush=True)
            return
    points = load_points(args.source, point_index)
    records = []
    for key, slug, name, description in SPECS:
        meta = maps[key]
        assert meta["diagnostics_status"] == "independently_verified_with_qualifications"
        national = meta["scope"] == "national"
        bbox = meta["bounds"] if national else meta["core_bounds"]
        width = args.national_width if national else args.city_width
        pack = hierarchy(meta, args.source)
        for cut in (20, meta["cuts"][1]):
            label = f"{slug}_k{cut:03d}"
            receipt_path = args.out / (label + ".json")
            item_binding = dict(binding, source_map=key, map_sha256=meta["sha256"], cut=cut, bbox=bbox)
            if receipt_path.exists():
                old = json.loads(receipt_path.read_text())
                if old.get("binding") == item_binding and all(
                        sha(args.out / f["file"]) == f["sha256"] for f in old["files"].values()):
                    records.append(old)
                    print("Reused", label, flush=True)
                    continue
            started = time.monotonic()
            lookup, palette = cut_arrays(meta, pack, cut)
            selected, labels, point_counts = point_labels(points, meta, lookup, bbox)
            image, symbol = point_raster(selected, labels, palette, bbox, width, args.radius_px, national)
            del selected, labels
            files = {}
            files["points_transparent"] = save_png(image, args.out / (label + "_points_transparent.png"))
            black = Image.new("RGB", image.size, "black")
            black.paste(image, mask=image.getchannel("A"))
            files["points_black"] = save_png(black, args.out / (label + "_points_black.png"))
            del black
            sheet = presentation(image, name, description, cut, meta["analysis_spacing_m"], bbox)
            files["presentation"] = save_png(sheet, args.out / (label + "_presentation.png"))
            del sheet, image
            if cut == meta["cuts"][1]:
                field = exact_field_image(meta, lookup, palette, bbox, width, national)
                files["analytical_field_transparent"] = save_png(
                    field, args.out / (label + "_analytical_field_transparent.png"))
                del field
            record = dict(binding=item_binding, name=name, bounds_lv95=bbox, crs="EPSG:2056", north_up=True,
                          region_id=key, cut=cut, analysis_spacing_m=meta["analysis_spacing_m"],
                          palette="Current delivered embedded palette, copied without changing any RGB value",
                          palette_sha256=hashlib.sha256(palette.tobytes()).hexdigest(),
                          package_sha256=meta["package_sha256"], verification_sha256=meta["verification_sha256"],
                          diagnostics_verification_sha256=meta["diagnostics_verification_sha256"],
                          diagnostic_verified_cuts=meta["diagnostics_metadata"]["verified_cuts"],
                          tested_at_selected_cut=cut in meta["diagnostics_metadata"]["verified_cuts"],
                          symbol=symbol, **point_counts, files=files, seconds=time.monotonic() - started)
            atomic_json(receipt_path, record)
            records.append(record)
            print(json.dumps(dict(export=label, seconds=round(record["seconds"], 2),
                                  captures=record["supported_captures"], files=len(files))), flush=True)
        del pack
    receipt = dict(schema="regionalization-print-exports-v1", complete=True, binding=binding,
                   source_root=str(args.source), original_source_model=MODEL, scientifically_refitted=False,
                   maps=records, font=str(FONT), typography=dict(title_px=60, label_px=32,
                   top_band_px=144, bottom_band_px=96, side_margin_px=72, dpi=300),
                   qualifications=[
                       "High pixel counts are print resolution, not finer analytical information. National regions retain the 500 m lattice and city regions the 50 m lattice.",
                       "Point symbols mark published recorded capture coordinates, which are stored as float32 in the delivered data. Region lookup matches the current published renderer using those coordinates.",
                       "A fixed four-pixel printed symbol is not an inference of spatial support or boundary precision. Overlapping symbols mix RGB only for rendering.",
                       "Analytical-field companions paint the original supported assignment footprints, including neighbourhood estimates without local captures; these are not maps of observed coverage.",
                       "Every output uses the current saved hierarchy and palette. No model, partition, boundary, contrast rule or colour frame was fitted or changed.",
                       "City palettes use fixed city-specific contrast; colours are comparable within the same city, not quantitatively across cities or with the national map.",
                       "National K200 is a saved primary cut without diagnostics at that cut; national diagnostic cuts are 5,10,20,50,100. City diagnostic cuts include500.",
                       "National images are clipped to the same Swiss outline as the current public site; city images retain their full square cores.",
                       "This is a print export from locally published verified payloads. The original DISK_4 path recorded in upstream receipts is currently absent; no source regeneration was attempted."],
                   completed_unix=time.time())
    atomic_json(final_path, receipt)
    print("COMPLETE", final_path, flush=True)


if __name__ == "__main__":
    main()
