#!/usr/bin/env python
"""MoGe-3 speed bench on one card (user 2026-09-21: whole-dataset wall-clock question; "use it!" 20:05:59 -> GPU 0).

Timing only, no accuracy. Same model load and pinned keywords as depth_reliability.py (imported, unedited), varying only
what the corpus-time question needs: the token budget (3600 = the published level 9, as in the reliability test; 1369 =
37x37, the ViT-L/14 grid that matches our 518 crop without upscaling; 1200 = the model's trained minimum), batch size
(1, 8, 16) and refine_steps (3 as published; 0 and the registered target 1). The 48 quick-look crops are cycled.
fov_x is given as 90 deg for every image (speed does not depend on it). Median images/s over the timed batches after a
warm-up batch per setting. Writes graph_pipeline/outputs_v2_vitl/attention_lane/depth_reliability/speed_bench.json.
Run: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 DR_GPU=0 <depth_metric python> moge3_speed_bench.py
"""
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import depth_reliability as DR                                     # noqa: E402  (gpu_setup, load_moge, MOGE_CFG)

OUT = os.path.join(DR.OUT_ROOT, "speed_bench.json")
SETTINGS = [(3600, 3), (3600, 0), (1369, 3), (1369, 1), (1369, 0), (1200, 3)]
BATCHES = [1, 8, 16]
N_IMAGES = 96


def main():
    import torch
    DR.VRAM_CAP_GB = 16.0          # batches need more than the test's 7 GB; the 5090 keeps > 15 GB free (seq-gpu0b needs >= 20 GB at ~21:25)
    dev, gpu = DR.gpu_setup(torch, "cuda:0")
    model, _ = DR.load_moge(torch, dev)
    maps = sorted(glob.glob(os.path.join(os.path.dirname(os.path.dirname(DR.OUT_ROOT)), "attention_lane", "quicklook",
                                         "maps", "*.npz")))
    if not maps:
        maps = sorted(glob.glob("/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl/attention_lane/"
                                "quicklook/maps/*.npz"))
    crops = [np.load(m)["crop518"].transpose(2, 0, 1) for m in maps]
    imgs = torch.stack([torch.from_numpy(np.ascontiguousarray(crops[i % len(crops)])) for i in range(N_IMAGES)])
    imgs = imgs.to(dev).float().div(255.0)
    base = dict(DR.MOGE_CFG["infer_kwargs"])
    res = []
    for tokens, steps in SETTINGS:
        for bs in BATCHES:
            kw = dict(base, num_tokens=tokens, refine_steps=steps, fov_x=90.0)
            times, peak = [], 0.0
            try:
                torch.cuda.reset_peak_memory_stats(dev)
                for b0 in range(0, N_IMAGES, bs):
                    x = imgs[b0:b0 + bs]
                    torch.cuda.synchronize(dev)
                    t0 = time.perf_counter()
                    model.infer(x if bs > 1 else x[0], **kw)
                    torch.cuda.synchronize(dev)
                    if b0 > 0:                                           # first batch per setting = warm-up
                        times.append((time.perf_counter() - t0) / len(x))
                peak = torch.cuda.max_memory_allocated(dev) / 2**30
                s = float(np.median(times))
                r = {"num_tokens": tokens, "refine_steps": steps, "batch": bs, "s_per_image": round(s, 4),
                     "images_per_s": round(1 / s, 2), "peak_vram_GB": round(peak, 2),
                     "corpus_days_one_card": round(DR.CORPUS_FRAMES * s / 86400, 1)}
            except Exception as e:                                       # e.g. the per-process VRAM cap at batch 16
                r = {"num_tokens": tokens, "refine_steps": steps, "batch": bs, "error": f"{type(e).__name__}: {e}"[:300]}
                torch.cuda.empty_cache()
            res.append(r)
            print(json.dumps(r), flush=True)
    json.dump({"gpu": gpu, "n_images": N_IMAGES, "note": __doc__.strip().splitlines()[0], "results": res},
              open(OUT, "w"), indent=1)
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
