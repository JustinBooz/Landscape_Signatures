#!/usr/bin/env python3
"""CPU-only validation of the v_flora segmentation + crop half on REAL cached street frames.

Does NOT need the GPU or the shard drives: it segments the already-cached archetype JPEGs
(graph_pipeline/outputs/archetype_images/*.jpg — real Swiss street frames) with the same
Mapillary-Vistas Mask2Former the extractor uses, then runs the ACTUAL `_crops` / `_pad_square`
from extract_vtexture.py so the crop-quality logic (in-bbox density gate, pad-to-square, non-veg
control) is exercised on real data. Produces a contact-sheet montage + a stats table so we can
(a) confirm the seg model loads and vegetation/terrain classes resolve, (b) SEE what v_flora
embeds, (c) calibrate --min-bbox-frac against the real density distribution.

CPU-forced (CUDA_VISIBLE_DEVICES=""), thread-capped. DINOv3 is NOT run here (that's the smoke's
job on GPU) — only the segmentation + crop half, which is the untested part.

Outputs -> graph_pipeline/outputs/flora_vflora/seg_preview/
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""                     # never touch the busy GPU
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(v, "8")
import sys, glob, argparse
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, "/home/jubooz/landscape_signatures")
from bidirectional_model.extract_vtexture import (
    _crops, _pad_square, _texture_class_ids, GRAY, SEG_MODEL, TARGET)

IMG_DIR = "/home/jubooz/landscape_signatures/graph_pipeline/outputs/archetype_images"
OUTDIR = "/home/jubooz/landscape_signatures/graph_pipeline/outputs/flora_vflora/seg_preview"


def log(m): print(f"[seg-val] {m}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--min-veg-frac", type=float, default=0.02)
    ap.add_argument("--min-bbox-frac", type=float, default=0.15)
    ap.add_argument("--no-terrain", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUTDIR, exist_ok=True)

    import torch
    torch.set_num_threads(8)
    from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
    log(f"loading {SEG_MODEL} on CPU (downloads on first use) ...")
    proc = AutoImageProcessor.from_pretrained(SEG_MODEL)
    seg = Mask2FormerForUniversalSegmentation.from_pretrained(SEG_MODEL).eval()
    veg_ids = _texture_class_ids(seg.config, extra_terrain=not args.no_terrain)
    log(f"vegetation class ids {sorted(veg_ids)} -> "
        + ", ".join(seg.config.id2label[i] for i in sorted(veg_ids)))
    log(f"(all classes: {[seg.config.id2label[i] for i in sorted(seg.config.id2label)]})")

    # a spread of real primary frames (exclude the _pair views)
    files = sorted(f for f in glob.glob(f"{IMG_DIR}/*.jpg") if not f.endswith("_pair.jpg"))
    if not files:
        sys.exit(f"no frames in {IMG_DIR}")
    pick = files[:: max(1, len(files) // args.n)][: args.n]
    log(f"segmenting {len(pick)} of {len(files):,} cached frames ...")

    rows, panels = [], []
    for fp in pick:
        gid = os.path.splitext(os.path.basename(fp))[0]
        im = Image.open(fp).convert("RGB")
        with torch.inference_mode():
            si = proc(images=[im], return_tensors="pt")
            so = seg(**si)
            segmap = proc.post_process_semantic_segmentation(
                so, target_sizes=[im.size[::-1]])[0].cpu().numpy()
        vc, nv, frac, dens = _crops(im, segmap, veg_ids, args.min_veg_frac, args.min_bbox_frac)
        kept = vc is not None
        rows.append(dict(gid=gid, veg_frac=round(frac, 3), bbox_density=round(dens, 3), kept=kept))
        log(f"  {gid}: veg_frac={frac:.3f} bbox_density={dens:.3f} kept={kept}")

        # visual panel: original | veg overlay | v_flora crop (padded to the model's square input) | nonveg control
        veg_mask = np.isin(segmap, list(veg_ids))
        overlay = np.asarray(im).copy()
        overlay[veg_mask] = (0.5 * overlay[veg_mask] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
        vflora_input = _pad_square(vc, GRAY).resize((TARGET, TARGET)) if kept else Image.new("RGB", (TARGET, TARGET), GRAY)
        tiles = [im, Image.fromarray(overlay), vflora_input, nv]
        h = 224
        tiles = [t.resize((int(t.width * h / t.height), h)) for t in tiles]
        W = sum(t.width for t in tiles) + 12 * (len(tiles) - 1)
        panel = Image.new("RGB", (W, h + 22), (255, 255, 255))
        x = 0
        for t in tiles:
            panel.paste(t, (x, 22)); x += t.width + 12
        ImageDraw.Draw(panel).text(
            (2, 4), f"{gid}  veg_frac={frac:.3f}  bbox_density={dens:.3f}  "
                    f"{'KEPT (v_flora)' if kept else 'DROPPED'}   [orig | veg-overlay | v_flora input | nonveg control]",
            fill=(0, 0, 0))
        panels.append(panel)

    # stack panels into one contact sheet
    W = max(p.width for p in panels); H = sum(p.height for p in panels) + 8 * (len(panels) - 1)
    sheet = Image.new("RGB", (W, H), (255, 255, 255)); y = 0
    for p in panels:
        sheet.paste(p, (0, y)); y += p.height + 8
    sheet_path = f"{OUTDIR}/seg_preview_contact_sheet.png"
    sheet.save(sheet_path)

    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUTDIR}/seg_preview_stats.csv", index=False)
    kept = df.kept.sum()
    log("=" * 60)
    log(f"kept {kept}/{len(df)} frames (veg_frac>={args.min_veg_frac} & bbox_density>={args.min_bbox_frac})")
    log(f"veg_frac: min={df.veg_frac.min():.3f} med={df.veg_frac.median():.3f} max={df.veg_frac.max():.3f}")
    log(f"bbox_density (frames with any veg): "
        f"{df[df.veg_frac>=args.min_veg_frac].bbox_density.describe().round(3).to_dict()}")
    log(f"contact sheet -> {sheet_path}")
    log(f"stats -> {OUTDIR}/seg_preview_stats.csv")


if __name__ == "__main__":
    main()
