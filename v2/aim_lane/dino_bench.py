"""DINOv3-7B @518 forward-throughput reference on the SAME harness as the AIM bench.

Gives an apples-to-apples GPU ratio (AIM@224 vs DINOv3@518) so the AIM GPU-day projection
can be cross-checked against the project's measured v1 production rate (~12 img/s at 518,
which includes data loading; this bench excludes it).
"""
import json, os, time
import torch

ROOT = "/home/jubooz/landscape_signatures"
LANE = os.path.join(ROOT, "v2/aim_lane")
V2_CORPUS = 13_800_000
W = os.path.join(ROOT, "models/weights/dinov3_vit7b16_pretrain_lvd1689m-a955f4ea.pth")

model = torch.hub.load("facebookresearch/dinov3", "dinov3_vit7b16", pretrained=False)
model.load_state_dict(torch.load(W, map_location="cpu", weights_only=True))
model = model.to(dtype=torch.bfloat16, device="cuda").eval()
print("dinov3 loaded, VRAM", round(torch.cuda.memory_allocated() / 1e9, 2), "GB", flush=True)

out = {}
img = torch.randn(1, 3, 518, 518)
with torch.inference_mode():
    for B in (8, 16, 32):
        try:
            x = img.repeat(B, 1, 1, 1).cuda().to(torch.bfloat16)
            for _ in range(2):
                model(x)
            torch.cuda.synchronize()
            t0 = time.time()
            R = 4
            for _ in range(R):
                model(x)
            torch.cuda.synchronize()
            ips = B * R / (time.time() - t0)
            out[f"B{B}"] = {"img_per_s": round(ips, 1),
                            "gpu_days_13.8M": round(V2_CORPUS / ips / 86400, 2),
                            "peak_vram_GB": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
            print(f"  B={B:3d} {ips:7.1f} img/s -> {out[f'B{B}']['gpu_days_13.8M']} GPU-days",
                  flush=True)
            torch.cuda.reset_peak_memory_stats()
            del x
        except torch.cuda.OutOfMemoryError:
            out[f"B{B}"] = "OOM"
            print(f"  B={B}: OOM", flush=True)
            torch.cuda.empty_cache()

with open(os.path.join(LANE, "dino_bench.json"), "w") as f:
    json.dump(out, f, indent=2)
print("wrote dino_bench.json")
