#!/usr/bin/env python
"""s30_identity_check — re-embed 200 extracted campaign images through the
canonical 7B path (ws3d convention: 518 crop -> ImageNet norm -> bf16 forward
-> L2-normed CLS) and compare cosine against the STORED corpus embeddings.
The wrong-images failure class reads cosine ~0.2-0.6; pipeline-detail noise
stays >=0.97. PASS bar (pre-stated): median >= 0.98 AND min >= 0.90.
Caption lanes refuse to launch without identity_check.json PASS."""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/home/jubooz/landscape_signatures/graph_pipeline")
from ws3d_causal_ablation import _load_dino7b, load_crop01, IMAGENET_MEAN, IMAGENET_STD

R = "/home/jubooz/landscape_signatures"
STORE = os.environ.get("CAPTION_STORE", f"{R}/v2_data/caption_campaign")   # 2026-09-06 store-aware
M = pd.read_parquet(f"{STORE}/images_manifest.parquet")
M = M[M.extracted]
if "in_campaign" in M.columns: M = M[M.in_campaign]
rng = np.random.default_rng(20260813)
pick = M.iloc[np.sort(rng.choice(len(M), 200, replace=False))]
shape = json.load(open(f"{R}/graph_pipeline/outputs_v2_7b/embeddings_normed_shape.json"))["shape"]
emb = np.memmap(f"{R}/graph_pipeline/outputs_v2_7b/embeddings_normed.mmap",
                dtype=np.float16, mode="r", shape=tuple(shape))
import torch
model = _load_dino7b()
mean = torch.tensor(np.array(IMAGENET_MEAN, np.float32).reshape(3,1,1)).cuda()
std = torch.tensor(np.array(IMAGENET_STD, np.float32).reshape(3,1,1)).cuda()
cos = []
with torch.no_grad():
    for i in range(0, len(pick), 16):
        chunk = pick.iloc[i:i+16]
        t = torch.stack([torch.from_numpy(load_crop01(p)) for p in chunk.image_path]).cuda()
        t = ((t - mean) / std).to(torch.bfloat16)
        out = model.forward_features(t)
        e = torch.nn.functional.normalize(out["x_norm_clstoken"].float(), p=2, dim=-1).cpu().numpy()
        stored = np.asarray(emb[chunk.row.to_numpy()], dtype=np.float32)
        cos.extend((e * stored).sum(1).tolist())
        print(f"[idcheck] {min(i+16,len(pick))}/200", flush=True)
cos = np.array(cos)
res = {"n": len(cos), "median": float(np.median(cos)), "min": float(cos.min()),
       "p05": float(np.percentile(cos,5)),
       "pass": bool(np.median(cos) >= 0.98 and cos.min() >= 0.90)}
json.dump(res, open(f"{STORE}/identity_check.json","w"), indent=2)
print(f"[idcheck] RESULT {json.dumps(res)}", flush=True)
