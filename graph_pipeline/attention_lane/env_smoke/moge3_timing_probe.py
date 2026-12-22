#!/usr/bin/env python
"""MoGe-3 timing probe on GPU 1 (after depth_env_smoke.py warmed the Triton cache): per-call wall times, and the effect of
the token budget. resolution_level=9 (the published setting) = 3600 base tokens = 60x60 for a square image, so the 518 crop
is resized to 840x840 inside the encoder (DINOv2 patch 14). num_tokens=1369 = 37x37 = 518x518, the crop's own pixel grid.
Describes speed only; it selects nothing. Usage: see run_depth_env_smoke.sh (mode 'timing')."""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import depth_env_smoke as S                                                     # noqa: E402


def main():
    import torch
    torch.set_num_threads(6)
    dev = torch.device("cuda", 0)
    name = torch.cuda.get_device_name(dev)
    free, total = torch.cuda.mem_get_info(dev)
    if S.EXPECTED_GPU not in name or free / 2**30 < S.MIN_FREE_GB:
        sys.exit(f"refusing: {name}, {free / 2**30:.1f} GB free")
    torch.cuda.set_per_process_memory_fraction(S.VRAM_CAP_GB * 2**30 / total, dev)
    res = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "gpu_at_start": S.nvsmi("1"),
           "triton_cache_entries_at_start": len(os.listdir(os.environ["TRITON_CACHE_DIR"]))}
    model = S.load_model(torch, dev, {})
    imgs = []
    for n in (19, 31):
        crop, _ = S.frame_geometry(n)
        imgs.append(torch.tensor(crop / 255.0, dtype=torch.float32, device=dev).permute(2, 0, 1))
    runs = [("L9_3600tok_fp16_r3", dict(resolution_level=9, refine_steps=3, use_fp16=True), 1),
            ("L9_3600tok_fp16_r0", dict(resolution_level=9, refine_steps=0, use_fp16=True), 1),
            ("1369tok_518px_fp16_r3", dict(num_tokens=1369, refine_steps=3, use_fp16=True), 1),
            ("1369tok_518px_fp16_r0", dict(num_tokens=1369, refine_steps=0, use_fp16=True), 1),
            ("L9_3600tok_fp16_r3_batch4", dict(resolution_level=9, refine_steps=3, use_fp16=True), 4),
            ("1369tok_518px_fp16_r3_batch8", dict(num_tokens=1369, refine_steps=3, use_fp16=True), 8)]
    for label, kw, B in runs:
        ts, mem, err = [], None, None
        for rep in range(8):
            x = imgs[rep % 2] if B == 1 else torch.stack([imgs[i % 2] for i in range(B)])
            try:
                _, dt, mem = S.infer_timed(torch, model, x, kw, dev)
            except Exception as e:                                              # noqa: BLE001
                err = f"{type(e).__name__}: {str(e)[:160]}"
                torch.cuda.empty_cache()
                break
            ts.append(round(dt, 3))
        r = {"kwargs": kw, "batch": B, "per_call_s": ts, "vram": mem, "error": err}
        if ts:
            r["median_s_per_image"] = round(float(np.median(ts)) / B, 4)
        res[label] = r
        print(label, json.dumps(r), flush=True)
    # depth agreement between the two token budgets (est FOV, r3) on both frames
    agree = {}
    for n, x in zip((19, 31), imgs):
        a = model.infer(x, resolution_level=9, refine_steps=3, use_fp16=True)
        b = model.infer(x, num_tokens=1369, refine_steps=3, use_fp16=True)
        da, ma = a["depth"].float().cpu().numpy(), a["mask"].cpu().numpy()
        db, mb = b["depth"].float().cpu().numpy(), b["mask"].cpu().numpy()
        c = S.compare((da, ma), (db, mb))
        c["fov_x_3600"] = round(float(2 * np.degrees(np.arctan(0.5 / a["intrinsics"][0, 0].item()))), 3)
        c["fov_x_1369"] = round(float(2 * np.degrees(np.arctan(0.5 / b["intrinsics"][0, 0].item()))), 3)
        agree[str(n)] = c
    res["agreement_3600_vs_1369_tokens"] = agree
    print("agreement", json.dumps(agree), flush=True)
    res["gpu_at_end"] = S.nvsmi("1")
    res["triton_cache_entries_at_end"] = len(os.listdir(os.environ["TRITON_CACHE_DIR"]))
    res["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    res["note"] = "GPU 1 shared with the running AIM fit (100 % util at start): contended timings."
    json.dump(res, open(os.path.join(S.HERE, "out", "timing_probe_gpu.json"), "w"), indent=1)


if __name__ == "__main__":
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1" or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        sys.exit("GPU 1 only: set CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1")
    main()
