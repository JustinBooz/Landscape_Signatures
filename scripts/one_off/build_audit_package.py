#!/usr/bin/env python
"""build_audit_package.py — the human hand-audit package for the prompt ablation.

The registered audit needs a verified-READABLE set over the 197 earmarked frames
(feeds m7 hatch calibration; without it m7 runs PROVISIONAL). A list of image_uids
is not auditable on its own, so this also renders numbered contact sheets: the
judge reads a sheet, and marks the few unreadable tile numbers.

Writes:
  prompt_ablation/audit/hand_audit.csv     image_uid,tile,readable   (readable blank)
  prompt_ablation/audit/sheet_NN.jpg       numbered contact sheets (40 tiles each)
"""
import io
import os
import sys
import tarfile

import pandas as pd
from PIL import Image, ImageDraw

sys.path.insert(0, "/home/jubooz/landscape_signatures/scripts/one_off")
from sample_corpus_images import build_tar_index, tar_basename  # noqa: E402

R = "/home/jubooz/landscape_signatures"
AB = f"{R}/graph_pipeline/outputs_v2_7b/prompt_ablation"
OUT = f"{AB}/audit"
TILE, COLS, PER = 300, 8, 40


def main():
    os.makedirs(OUT, exist_ok=True)
    fr = pd.read_parquet(f"{AB}/frames/frames.parquet")
    aud = fr[fr["audit_earmark"]].reset_index(drop=True)
    idx = build_tar_index()
    rows, tiles = [], []
    for i, r in aud.iterrows():
        tp = idx.get(tar_basename(r["embedding_file"]))
        got = None
        if tp:
            stem = str(r["sample_key"])
            want = {f"{stem}.{r['image_type']}.jpg", f"{stem}.jpg", f"{stem}.img.jpg"}
            with tarfile.open(tp) as tf:
                for m in tf:
                    if m.name in want:
                        got = tf.extractfile(m).read()
                        break
        rows.append({"image_uid": r["image_uid"], "tile": i + 1, "readable": ""})
        if got is None:
            tiles.append(None)
            continue
        im = Image.open(io.BytesIO(got)).convert("RGB")
        im.thumbnail((TILE, TILE))
        t = Image.new("RGB", (TILE, TILE + 24), (16, 16, 16))
        t.paste(im, ((TILE - im.width) // 2, 0))
        ImageDraw.Draw(t).text((4, TILE + 5), f"#{i+1}  {r['source']}", fill=(255, 255, 0))
        tiles.append(t)

    pd.DataFrame(rows).to_csv(f"{OUT}/hand_audit.csv", index=False)
    n_sheets = 0
    for s in range(0, len(tiles), PER):
        chunk = [t for t in tiles[s:s + PER] if t is not None]
        if not chunk:
            continue
        rn = (len(chunk) + COLS - 1) // COLS
        sheet = Image.new("RGB", (COLS * (TILE + 6), rn * (TILE + 30)), (16, 16, 16))
        for k, t in enumerate(chunk):
            sheet.paste(t, ((k % COLS) * (TILE + 6), (k // COLS) * (TILE + 30)))
        n_sheets += 1
        sheet.save(f"{OUT}/sheet_{n_sheets:02d}.jpg", quality=88)
    missing = sum(1 for t in tiles if t is None)
    print(f"audit package: {len(rows)} frames, {n_sheets} sheets, {missing} unresolvable -> {OUT}")


if __name__ == "__main__":
    main()
