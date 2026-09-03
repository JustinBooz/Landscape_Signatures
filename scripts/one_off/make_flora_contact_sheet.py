#!/usr/bin/env python3
"""Render a contact sheet of random L3 flora-teacher photos for visual inspection.

Output is written NEXT TO the teacher data (not /tmp) so it's findable:
  graph_pipeline/outputs/flora/teacher/_sample_contact_sheet.png
CPU-only, read-only on the images. Re-run to resample (change SEED) or N/COLS.
"""
import os
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

TEA = "/home/jubooz/landscape_signatures/graph_pipeline/outputs/flora/teacher"
OUT = f"{TEA}/_sample_contact_sheet.png"
N, COLS, SEED = 48, 6, 7
CW, CH, LH, PAD = 240, 200, 28, 4

man = pd.read_parquet(f"{TEA}/teacher_manifest.parquet").drop_duplicates("path")
man = man[man["path"].map(lambda p: os.path.exists(p) and os.path.getsize(p) > 1024)].reset_index(drop=True)
print("unique images on disk:", len(man), "| species:", man.species.nunique())
print("host breakdown:\n" + man.host.value_counts().to_string())
sps = man.groupby("species").size()
print(f"images/species: median {int(sps.median())} mean {sps.mean():.1f} max {int(sps.max())}")

ROWS = (N + COLS - 1) // COLS
canvas = Image.new("RGB", (COLS * (CW + PAD) + PAD, ROWS * (CH + LH + PAD) + PAD), "white")
draw = ImageDraw.Draw(canvas)
try:
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
    fonth = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 10)
except Exception:
    font = fonth = ImageFont.load_default()

ABBR = {"inaturalist-open-data.s3.amazonaws.com": "iNat", "bs.plantnet.org": "Pl@ntNet",
        "observation.org": "Obs", "live.staticflickr.com": "Flickr"}
for k, r in man.sample(N, random_state=SEED).reset_index(drop=True).iterrows():
    x0 = PAD + (k % COLS) * (CW + PAD)
    y0 = PAD + (k // COLS) * (CH + LH + PAD)
    try:
        im = Image.open(r.path).convert("RGB")
        im.thumbnail((CW, CH))
        canvas.paste(im, (x0 + (CW - im.width) // 2, y0 + (CH - im.height) // 2))
    except Exception:
        draw.text((x0 + 4, y0 + 4), "[load err]", fill="red", font=font)
    draw.text((x0 + 2, y0 + CH + 2), str(r.species)[:34], fill="black", font=font)
    draw.text((x0 + 2, y0 + CH + 15), ABBR.get(str(r.host), str(r.host)), fill="gray", font=fonth)

canvas.save(OUT)
print("saved", OUT, canvas.size)
