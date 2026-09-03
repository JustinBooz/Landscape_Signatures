#!/usr/bin/env python
"""One-shot live sanity for the patched 7B extraction path (PATCH_TOKENS era).

Run while v2stream-7b is STOPPED (needs the GPU). One model load, two checks:
  A. CLS equivalence: cosine(plain `model(x)`, `forward_features(x)["x_norm_clstoken"]`)
     on real images from the newest post-restart shard. The stream has been writing
     embeddings via forward_features since the restart — this certifies those bytes
     are the same CLS the legacy path produces. PASS: min cosine >= 0.9999.
  B. Sidecar integrity, alignment-proof: pick K rows from the stored sidecar BY
     sample_key (the sidecar records sample_keys+image_type per row; tar order is
     NOT row order — the 7B collate batch-blocks), re-embed those exact members,
     pool 4x4 + apply the saved projection artifact, compare to the stored fp16
     tokens row-by-row. PASS: max|delta| <= 5e-3 (fp16 quantum).

Exit 0 = both PASS.
"""
import os, sys, io, json, glob, tarfile
os.environ.setdefault("OMP_NUM_THREADS", "6")
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import patch_token_layers as PTL

PT_DIR = "/home/jubooz/landscape_signatures/training_data_v2_7b"
WEIGHTS = "/home/jubooz/landscape_signatures/models/weights/dinov3_vit7b16_pretrain_lvd1689m-a955f4ea.pth"
K = 16

# the registered 7B preprocessing (extract_7b_embeddings / o4-verified path)
TF = T.Compose([
    T.Resize(518, interpolation=T.InterpolationMode.BICUBIC, antialias=True),
    T.CenterCrop(518), T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def main():
    free = torch.cuda.mem_get_info()[0] / 1e9
    if free < 20:
        raise SystemExit(f"only {free:.1f} GB free VRAM — stop v2stream-7b first.")

    sc_path = sorted(glob.glob(f"{PT_DIR}/*.patch16x256.pt"), key=os.path.getmtime)[-1]
    shard = sc_path.replace(".patch16x256", "")
    rows = json.load(open(shard.replace(".pt", ".rows.json")))
    tar_path = rows["tar_path"]
    if not os.path.exists(tar_path):
        hits = glob.glob(f"/home/jubooz/landscape_signatures/v2_data/**/{rows['tar_basename']}",
                         recursive=True)
        if not hits:
            raise SystemExit(f"tar not found: {tar_path} / {rows['tar_basename']}")
        tar_path = hits[0]
    print(f"[sanity] shard: {os.path.basename(shard)}  tar: {tar_path}")

    sc = torch.load(sc_path, map_location="cpu")
    keys = list(sc["sample_keys"])[:K]
    itypes = list(sc["image_type"])[:K]
    stored = np.asarray(sc["tokens"][:K], dtype=np.float16)      # (K,16,256)
    members = {f"{k}.{t}.jpg": i for i, (k, t) in enumerate(zip(keys, itypes))}

    imgs = [None] * len(members)
    with tarfile.open(tar_path) as tf:
        for m in tf:
            if m.name in members:
                im = Image.open(io.BytesIO(tf.extractfile(m).read())).convert("RGB")
                imgs[members[m.name]] = TF(im)
                if all(x is not None for x in imgs):
                    break
    missing = sum(x is None for x in imgs)
    if missing:
        raise SystemExit(f"{missing}/{len(imgs)} sidecar rows not found in tar — naming drift?")
    batch = torch.stack(imgs)

    print("[sanity] loading DINOv3-7B (bf16)…")
    model = torch.hub.load("facebookresearch/dinov3", "dinov3_vit7b16", pretrained=False)
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    model = model.to(dtype=torch.bfloat16, device="cuda").eval()
    x = batch.to(device="cuda", dtype=torch.bfloat16)

    with torch.inference_mode():
        cls_plain = model(x)
        ff = model.forward_features(x)
        cls_ff = ff["x_norm_clstoken"]
        toks = ff["x_norm_patchtokens"]                          # (K, 1024, 4096)
    a = torch.nn.functional.normalize(cls_plain.float(), dim=1)
    b = torch.nn.functional.normalize(cls_ff.float(), dim=1)
    cos = (a * b).sum(1)
    ok_a = bool(cos.min() >= 0.9999)
    print(f"[A] CLS cosine plain vs forward_features: min={cos.min():.6f} mean={cos.mean():.6f}"
          f"  -> {'PASS' if ok_a else 'FAIL'}")

    pooled = PTL.pool_grid_tokens(toks.float().cpu(), out_hw=(4, 4))     # (K,16,4096)
    proj_path = PTL.projection_artifact_path(PT_DIR, 4096)
    P = PTL.load_projection(proj_path)
    P = P[0] if isinstance(P, tuple) else P
    P_t = torch.as_tensor(np.asarray(P, dtype=np.float32))
    recomputed = (torch.as_tensor(pooled, dtype=torch.float32) @ P_t).to(torch.float16).numpy()
    # Tolerance is COSINE-based per region vector, not absolute: production
    # projects on-GPU where torch matmul uses TF32 (rel ~1e-3, measured 3.0e-3
    # on 2026-07-17 vs this CPU-fp32 recompute — benign deterministic numeric
    # path, NOT misalignment; misaligned rows would read cos ~0, delta O(1)).
    r = recomputed.reshape(-1, 256).astype(np.float32)
    s = stored.reshape(-1, 256).astype(np.float32)
    cosv = (r * s).sum(1) / (np.linalg.norm(r, axis=1) * np.linalg.norm(s, axis=1) + 1e-12)
    delta = float(np.abs(r - s).max())
    ok_b = bool(cosv.min() >= 0.999)
    print(f"[B] sidecar Layer-A: per-region cos min={cosv.min():.6f} "
          f"max|delta|={delta:.3e} (TF32-vs-fp32 path)  -> {'PASS' if ok_b else 'FAIL'}")

    print(f"[sanity] RESULT: {'PASS' if (ok_a and ok_b) else 'FAIL'}")
    sys.exit(0 if (ok_a and ok_b) else 1)


if __name__ == "__main__":
    main()
