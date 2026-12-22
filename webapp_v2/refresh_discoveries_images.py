"""Render Discoveries region figures from saved memberships and capture positions.

The aerial photographs orient the reader; they do not enter the region fit.
Existing region memberships, palettes, point locations, and cut levels are
read without refitting any scientific output.
"""
from __future__ import annotations

import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance

from findings_current_assets import MODEL, read_points, read_region


ROOT = Path(__file__).resolve().parent.parent
STAGE = ROOT / "v2_data/cloudflare_main_v2_20261008"
REGION_ROOT = STAGE / "atlas/region_explorer"
DEST = STAGE / "discoveries/assets"
CACHE = ROOT / "v2_data/discoveries_aerial_sources"
BOUNDARY = ROOT / "webapp_v2/swiss_boundary_2056.json"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def aerial(bbox: list[float], width: int, height: int, name: str) -> tuple[Image.Image, dict]:
    if width > 1200:
        # The national WMS response contains horizontal rendering gaps. Ask for
        # smaller geographic requests and retain each source tile in the receipt.
        west, south, east, north = bbox
        result = Image.new("RGB", (width, height))
        sources = []
        for row in range(3):
            y0, y1 = round(row * height / 3), round((row + 1) * height / 3)
            for col in range(3):
                x0, x1 = round(col * width / 3), round((col + 1) * width / 3)
                tile_bbox = [
                    west + (east - west) * x0 / width,
                    north - (north - south) * y1 / height,
                    west + (east - west) * x1 / width,
                    north - (north - south) * y0 / height,
                ]
                tile, source = aerial(tile_bbox, x1 - x0, y1 - y0, f"{name}-tile-{row}-{col}")
                result.paste(tile, (x0, y0))
                sources.append(source)
        return result, {"tiles": sources, "credit": "SWISSIMAGE · © swisstopo"}
    params = {
        "SERVICE": "WMS", "VERSION": "1.3.0", "REQUEST": "GetMap",
        "LAYERS": "ch.swisstopo.swissimage", "STYLES": "", "CRS": "EPSG:2056",
        "BBOX": ",".join(str(v) for v in bbox), "WIDTH": str(width),
        "HEIGHT": str(height), "FORMAT": "image/jpeg",
    }
    url = "https://wms.geo.admin.ch/?" + urlencode(params)
    with urlopen(Request(url, headers={"User-Agent": "Landscape Signatures research atlas"}), timeout=45) as response:
        content = response.read()
        assert response.status == 200 and response.headers.get_content_type() == "image/jpeg"
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{name}-aerial-source.jpg"
    path.write_bytes(content)
    image = Image.open(io.BytesIO(content)).convert("RGB")
    assert image.size == (width, height)
    return image, {"url": url, "local_source": str(path.relative_to(ROOT)),
                   "sha256": sha(content), "credit": "SWISSIMAGE · © swisstopo"}


def swiss_mask(bbox: list[float], width: int, height: int) -> np.ndarray:
    from rasterio.features import rasterize
    from rasterio.transform import from_bounds

    geometry = json.loads(BOUNDARY.read_text())["geometry"]
    assert geometry["type"] == "Polygon"
    return rasterize([(geometry, 1)], out_shape=(height, width),
                     transform=from_bounds(*bbox, width, height),
                     fill=0, dtype="uint8") > 0


def render(
    points: np.ndarray, meta: dict, bbox: list[float], cut: int, name: str,
    width: int, national: bool,
) -> dict:
    west, south, east, north = bbox
    height = round(width * (north - south) / (east - west))
    image, aerial_receipt = aerial(bbox, width, height, name)
    image = ImageEnhance.Color(image).enhance(0.70)
    image = ImageEnhance.Brightness(image).enhance(0.43 if national else 0.51)
    result = np.array(image, dtype=np.uint8, copy=True)

    lookup, palette = read_region(meta, cut, REGION_ROOT)
    selected = (points[:, 0] >= west) & (points[:, 0] < east) & (points[:, 1] >= south) & (points[:, 1] < north)
    xy = points[selected]
    mw, ms, me, mn = meta["bounds"]
    spacing = meta["analysis_spacing_m"]
    columns = np.floor((xy[:, 0] - mw) / spacing).astype(np.int32)
    rows = np.floor((xy[:, 1] - ms) / spacing).astype(np.int32)
    valid = (columns >= 0) & (columns < meta["width"]) & (rows >= 0) & (rows < meta["height"])
    labels = np.full(len(xy), -1, dtype=np.int32)
    labels[valid] = lookup[rows[valid] * meta["width"] + columns[valid]]
    valid &= labels >= 0
    xy = xy[valid]
    colours = palette[labels[valid]].astype(np.uint8)
    px = np.floor((xy[:, 0] - west) * width / (east - west)).astype(np.int32)
    py = np.floor((north - xy[:, 1]) * height / (north - south)).astype(np.int32)
    valid_pixel = (px >= 0) & (px < width) & (py >= 0) & (py < height)
    px, py, colours = px[valid_pixel], py[valid_pixel], colours[valid_pixel]
    flat = py * width + px
    count = np.bincount(flat, minlength=width * height)
    canvas = result.reshape(-1, 3)
    observed = count > 0
    for channel in range(3):
        totals = np.bincount(flat, weights=colours[:, channel], minlength=width * height)
        canvas[observed, channel] = np.rint(totals[observed] / count[observed]).astype(np.uint8)
    if east - west <= 1000:
        # A 1 km view at screen resolution has isolated single-pixel captures.
        # Mark the actual positions as small crisp disks, not interpolated area.
        marked = Image.fromarray(result)
        draw = ImageDraw.Draw(marked)
        for x, y, colour in zip(px, py, colours):
            draw.ellipse((int(x)-1, int(y)-1, int(x)+1, int(y)+1), fill=tuple(int(v) for v in colour))
        result = np.asarray(marked).copy()
    if national:
        result[~swiss_mask(bbox, width, height)] = 0
    output = DEST / f"{name}.webp"
    Image.fromarray(result).save(output, "WEBP", quality=92, method=6)
    return {
        "file": output.name, "sha256": sha(output.read_bytes()), "width": width, "height": height,
        "bounds_lv95": bbox, "region_id": meta["id"], "region_package_sha256": meta["package_sha256"],
        "region_verification_sha256": meta["verification_sha256"], "cut": cut,
        "analysis_spacing_m": spacing, "capture_positions_coloured": int(len(flat)),
        "display_pixels_with_captures": int(observed.sum()),
        "display_rule": "Averaged saved region RGB at each screen pixel containing one or more exact capture positions; unobserved pixels retain darkened aerial imagery. At 1 km only, each capture position is marked by a crisp three-pixel disk for legibility; this is a symbol, not an interpolated region.",
        "aerial": aerial_receipt,
    }


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    index = json.loads((REGION_ROOT / "index.json").read_text())
    point_index_path = REGION_ROOT / "points/POINTS.json"
    point_index = json.loads(point_index_path.read_text())
    assert index["model"] == point_index["model"] == MODEL
    maps = {item["id"]: item for item in index["maps"]}
    points = read_points(point_index, REGION_ROOT)
    specs = [
        ("national/gaussian_00001", "national-aerial-k200", None, 200, 1500, True),
        ("city-zurich/adaptive_00030", "city-zurich-15km-aerial-k500", 15000, 500, 1100, False),
        ("city-zurich-5km/adaptive_00030", "city-zurich-5km-aerial-k500", 5000, 500, 1100, False),
        ("city-zurich-5km/adaptive_00030", "city-zurich-1km-aerial-k500", 1000, 500, 1100, False),
    ]
    figures = {}
    for key, name, size, cut, width, national in specs:
        meta = maps[key]
        assert meta["model"] == MODEL and meta["cuts"][1] >= cut
        if size is None:
            bbox = meta["bounds"]
        else:
            core = meta["core_bounds"]
            cx, cy = (core[0] + core[2]) / 2, (core[1] + core[3]) / 2
            bbox = [cx - size / 2, cy - size / 2, cx + size / 2, cy + size / 2]
        figures[name] = render(points, meta, bbox, cut, name, width, national)
        print(name, figures[name]["capture_positions_coloured"], figures[name]["sha256"][:12], flush=True)
    receipt = {
        "schema": "discoveries-region-illustrations-v1", "model": MODEL,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "point_index_sha256": sha(point_index_path.read_bytes()),
        "boundary_sha256": sha(BOUNDARY.read_bytes()),
        "scientific_outputs_refitted": False,
        "figures": figures,
    }
    (DEST / "REGION_ILLUSTRATIONS.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
