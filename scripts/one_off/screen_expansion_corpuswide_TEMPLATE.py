import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/home/jubooz/landscape_signatures/graph_pipeline")
from ws3d_causal_ablation import _load_dino7b, load_crop01, IMAGENET_MEAN, IMAGENET_STD
R = "/home/jubooz/landscape_signatures"
M = pd.read_parquet(f"{R}/v2_data/caption_campaign/images_manifest.parquet")
E = M[(M.source == "mapillary_expansion") & M.extracted].reset_index(drop=True)
print(f"[screen] {len(E)} expansion frames to screen", flush=True)
shape = json.load(open(f"{R}/graph_pipeline/outputs_v2_7b/embeddings_normed_shape.json"))["shape"]
emb = np.memmap(f"{R}/graph_pipeline/outputs_v2_7b/embeddings_normed.mmap", dtype=np.float16, mode="r", shape=tuple(shape))
import torch
model = _load_dino7b()
mean = torch.tensor(np.array(IMAGENET_MEAN, np.float32).reshape(3,1,1)).cuda()
std = torch.tensor(np.array(IMAGENET_STD, np.float32).reshape(3,1,1)).cuda()
cos_all = np.zeros(len(E))
with torch.no_grad():
    for i in range(0, len(E), 24):
        chunk = E.iloc[i:i+24]
        t = torch.stack([torch.from_numpy(load_crop01(p)) for p in chunk.image_path]).cuda()
        t = ((t - mean) / std).to(torch.bfloat16)
        e = torch.nn.functional.normalize(model.forward_features(t)["x_norm_clstoken"].float(), p=2, dim=-1).cpu().numpy()
        stored = np.asarray(emb[chunk.row.to_numpy()], dtype=np.float32)
        cos_all[i:i+len(chunk)] = (e * stored).sum(1)
        if i % 1200 == 0:
            print(f"[screen] {i}/{len(E)}", flush=True)
E["identity_cos"] = cos_all
E["identity_pass"] = cos_all >= 0.90
E[["image_uid","identity_cos","identity_pass"]].to_parquet(
    f"{R}/v2_data/caption_campaign/expansion_identity_screen.parquet", index=False)
n_fail = int((~E.identity_pass).sum())
print(f"[screen] RESULT: {n_fail}/{len(E)} fail ({n_fail/len(E)*100:.2f}%)  "
      f"min {cos_all.min():.3f}  p05 {np.percentile(cos_all,5):.3f}", flush=True)
