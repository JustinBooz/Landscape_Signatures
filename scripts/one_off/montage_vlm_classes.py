#!/usr/bin/env python
"""Per-class montages of the VLM's labels — audits the LABELLER, not the corpus."""
import glob, io, json, os, random, sys, tarfile
from PIL import Image, ImageDraw
R = "/home/jubooz/landscape_signatures"
OUT = f"{R}/v2_data/curation"
LANES = {"flickr": f"{R}/v2_data/corrected_crops/flickr_core/native",
         "commons": f"{R}/v2_data/corrected_crops/commons_core/native"}
CELL, COLS, PER = 300, 6, 30
lab = {}
for l in open(f"{OUT}/vlm_labels.jsonl"):
    d = json.loads(l); lab.setdefault(d["label"], []).append(d["sample_key"])
rng = random.Random(0)
want = {}
for c, ks in lab.items():
    rng.shuffle(ks)
    for k in ks[:PER]: want[k] = c
imgs = {}
for lane, pool in LANES.items():
    for t in sorted(glob.glob(f"{pool}/*.tar")):
        if len(imgs) >= len(want): break
        try:
            with tarfile.open(t) as tf:
                for m in tf.getmembers():
                    if m.name.endswith(".img.jpg"):
                        k = m.name[:-8]
                        if k in want and k not in imgs:
                            imgs[k] = Image.open(io.BytesIO(tf.extractfile(m).read())).convert("RGB")
        except Exception: continue
for c, ks in lab.items():
    mem = [k for k in ks[:PER] if k in imgs]
    if not mem: continue
    rows = (len(mem)+COLS-1)//COLS
    sh = Image.new("RGB",(COLS*CELL, rows*CELL+24),(16,16,16)); d = ImageDraw.Draw(sh)
    for i,k in enumerate(mem):
        im = imgs[k].copy(); im.thumbnail((CELL,CELL))
        x,y = (i%COLS)*CELL, (i//COLS)*CELL
        sh.paste(im,(x+(CELL-im.width)//2, y+(CELL-im.height)//2))
    d.text((4, rows*CELL+6), f"VLM label: {c}   (n={len(ks):,} of {sum(len(v) for v in lab.values()):,})", fill=(235,235,235))
    sh.save(f"{OUT}/vlmclass_{c}.jpg", quality=88)
    print("wrote", f"vlmclass_{c}.jpg", len(mem))
