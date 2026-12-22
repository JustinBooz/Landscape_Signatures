"""Clip published national figure pixels to the Swiss LV95 outline.

This is a display operation. It does not change observations, region fits, or
the coordinate membership used by interactive inspection.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw
from shapely import contains_xy
from shapely.geometry import shape


HERE = Path(__file__).resolve().parent
BOUNDARY = HERE / "swiss_boundary_2056.json"
POINT_BOUNDS = (2480000, 1070000, 2840000, 1310000)


def mask_image(path: Path, bounds: tuple[float, float, float, float], *, transparent: bool = False) -> dict:
    image = Image.open(path).convert("RGBA")
    width, height = image.size
    west, south, east, north = bounds
    geometry = json.loads(BOUNDARY.read_text())["geometry"]
    polygons = [geometry["coordinates"]] if geometry["type"] == "Polygon" else geometry["coordinates"]
    mask = Image.new("L", image.size, 0)
    if transparent:
        # The large, transparent point field needs the inexpensive raster path.
        painter = ImageDraw.Draw(mask)
        for polygon in polygons:
            for index, ring in enumerate(polygon):
                pixels = [((e - west) / (east - west) * width, (north - n) / (north - south) * height) for e, n in ring]
                painter.polygon(pixels, fill=255 if index == 0 else 0)
    else:
        # A complex border can create small PIL polygon-fill artifacts. Sample the
        # actual geometry at every figure pixel so no foreign pixels survive.
        border = shape(geometry)
        xs = west + (np.arange(width) + 0.5) * (east - west) / width
        rows = np.empty((height, width), dtype=np.uint8)
        for y in range(height):
            northing = north - (y + 0.5) * (north - south) / height
            rows[y] = contains_xy(border, xs, northing) * 255
        mask = Image.fromarray(rows, mode="L")
    if transparent:
        image.putalpha(ImageChops.multiply(image.getchannel("A"), mask))
        image.save(path, "WEBP", lossless=True, method=5)
    else:
        # Static figures already have a black ground, including image gaps.
        black = Image.new("RGBA", image.size, (0, 0, 0, 255))
        inside = black.copy()
        inside.alpha_composite(image)
        black.paste(inside, (0, 0), mask)
        black.convert("RGB").save(path, "WEBP", lossless=True, method=5)
    return {"path": str(path), "bounds": bounds, "size": image.size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def mask_stage(stage: Path) -> list[dict]:
    stage = Path(stage)
    receipt_path = stage / "discoveries/assets/FIGURES.json"
    receipt = json.loads(receipt_path.read_text())
    figures = receipt["figures"]
    results = []
    for name, row in figures.items():
        if name == "national" and row.get("bounds"):
            result = mask_image(stage / "discoveries/assets" / row["file"], tuple(row["bounds"]))
            row["sha256"] = result["sha256"]
            row["display_mask"] = "Switzerland; EPSG:2056 boundary simplified 15 m for display"
            results.append(result)
    results.append(mask_image(stage / "atlas/point_field/point_gradient_national.webp", POINT_BOUNDS, transparent=True))
    receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, separators=(",", ":")))
    return results
