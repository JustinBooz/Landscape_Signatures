"""Embed a probe set with either backbone AT ITS OWN REGISTERED PROTOCOL.

  aim     : 224 native, patch-14, 256 tokens, mean-pool / attentive readouts, bf16.
  dinov3  : 518 center crop, CLS token, bf16 (the exact path of extract_7b_embeddings.py
            as mirrored by graph_pipeline/outputs/crop_audit/o4_embed.py).

The comparison is each backbone at the protocol the study will actually run, which is the
decision-relevant contrast (not a resolution-matched ablation).

usage: embed_probe.py <aim|dinov3> <probe_stl|probe_cifar>
"""
import os, sys, time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
LANE = "/home/jubooz/landscape_signatures/v2/aim_lane"
ROOT = "/home/jubooz/landscape_signatures"
backend, probe = sys.argv[1], sys.argv[2]
df = pd.read_parquet(os.path.join(LANE, f"{probe}.parquet"))
paths = df["path"].tolist()
print(f"{backend} x {probe}: {len(paths)} images", flush=True)


@torch.inference_mode()
def run_aim():
    from aim_common import aim_transform, load_aim, readouts
    model = load_aim(dtype=torch.bfloat16, device="cuda", load_head=True,
                     mode="bf16_patched")
    keys = ("meanpool_best", "meanpool_last", "attentive")
    out = {k: np.zeros((len(paths), 4096), dtype=np.float32) for k in keys}
    B, t0 = 64, time.time()
    for s in range(0, len(paths), B):
        bp = paths[s:s + B]
        x = torch.stack([aim_transform(Image.open(p)) for p in bp]).cuda().to(torch.bfloat16)
        r = readouts(model, x, want=keys)
        for k in keys:
            out[k][s:s + len(bp)] = F.normalize(r[k].float(), p=2, dim=-1).cpu().numpy()
        if s % (B * 20) == 0:
            print(f"  {s+len(bp)}/{len(paths)} {time.time()-t0:.0f}s", flush=True)
    for k in keys:
        np.save(os.path.join(LANE, f"emb_{probe}_aim_{k}.npy"), out[k])
    print("aim done", time.time() - t0, flush=True)


@torch.inference_mode()
def run_dinov3():
    from torchvision.transforms import v2 as T
    W = os.path.join(ROOT, "models/weights/dinov3_vit7b16_pretrain_lvd1689m-a955f4ea.pth")
    norm = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    def tf(img):
        t = T.ToImage()(img.convert("RGB"))
        t = T.ToDtype(torch.float32, scale=True)(t)
        if not (t.shape[1] == 518 and t.shape[2] == 518):
            t = T.Resize(518, interpolation=T.InterpolationMode.BICUBIC, antialias=True)(t)
            t = T.CenterCrop(518)(t)
        return norm(t)

    model = torch.hub.load("facebookresearch/dinov3", "dinov3_vit7b16", pretrained=False)
    model.load_state_dict(torch.load(W, map_location="cpu", weights_only=True))
    model = model.to(dtype=torch.bfloat16, device="cuda").eval()
    out = np.zeros((len(paths), 4096), dtype=np.float32)
    B, t0 = 32, time.time()
    for s in range(0, len(paths), B):
        bp = paths[s:s + B]
        x = torch.stack([tf(Image.open(p)) for p in bp]).cuda().to(torch.bfloat16)
        e = F.normalize(model(x).float(), p=2, dim=-1)
        out[s:s + len(bp)] = e.cpu().numpy()
        if s % (B * 20) == 0:
            print(f"  {s+len(bp)}/{len(paths)} {time.time()-t0:.0f}s", flush=True)
    np.save(os.path.join(LANE, f"emb_{probe}_dinov3_cls.npy"), out)
    print("dinov3 done", time.time() - t0, flush=True)


run_aim() if backend == "aim" else run_dinov3()
