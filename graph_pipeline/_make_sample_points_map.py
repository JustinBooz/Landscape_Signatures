#!/usr/bin/env python3
"""High-resolution map of every sample point as a white point feature.

Reads the atlas point payload (webapp/data/points.bin v3 - already CH-filtered
per the border contract), reprojects WGS84 -> LV95 (EPSG:2056) for a true
metric footprint, and renders each frame as a white pixel on black.
Output: graph_pipeline/sample_points_map.png
"""
import numpy as np
from pathlib import Path
from PIL import Image
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "webapp" / "data" / "points.bin"
OUT = Path(__file__).with_name("sample_points_map.png")
WIDTH = 8000          # pixels; height follows the LV95 aspect ratio
MARGIN = 0.01         # fractional margin around the data extent

with SRC.open("rb") as f:
    magic = f.read(4)
    assert magic == b"PTS1", magic
    ver, nrec, use_u16 = np.frombuffer(f.read(12), np.uint32)
    lat = np.frombuffer(f.read(4 * nrec), np.float32)
    lon = np.frombuffer(f.read(4 * nrec), np.float32)
print(f"points.bin v{ver}: {nrec:,} CH-only frames")

tf = Transformer.from_crs(4326, 2056, always_xy=True)
x, y = tf.transform(lon.astype(np.float64), lat.astype(np.float64))
x = np.asarray(x); y = np.asarray(y)

x0, x1 = x.min(), x.max()
y0, y1 = y.min(), y.max()
mx, my = (x1 - x0) * MARGIN, (y1 - y0) * MARGIN
x0, x1, y0, y1 = x0 - mx, x1 + mx, y0 - my, y1 + my
H = int(round(WIDTH * (y1 - y0) / (x1 - x0)))
print(f"extent {x1-x0:,.0f} x {y1-y0:,.0f} m -> {WIDTH} x {H} px "
      f"({(x1-x0)/WIDTH:.1f} m/px)")

POINT = 2             # point footprint in px (1 = single pixel)
xi = ((x - x0) / (x1 - x0) * (WIDTH - 1)).astype(np.int32)
yi = ((y1 - y) / (y1 - y0) * (H - 1)).astype(np.int32)   # north up
img = np.zeros((H, WIDTH), np.uint8)
for dy in range(POINT):
    for dx in range(POINT):
        img[np.clip(yi + dy, 0, H - 1), np.clip(xi + dx, 0, WIDTH - 1)] = 255

Image.fromarray(img, "L").save(OUT, optimize=True)
lit = int((img > 0).sum())
print(f"wrote {OUT.name}: {lit:,} lit pixels ({lit/img.size*100:.2f}% of canvas), "
      f"{OUT.stat().st_size/1e6:.1f} MB")
