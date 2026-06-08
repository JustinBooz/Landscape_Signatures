"""
Slim the V-JEPA 2.1 ViT-G/384 training checkpoint to an encoder-only file.
===========================================================================
The released ``vjepa2_1_vitG_384.pt`` (30GB) is a full training checkpoint
(encoder + target_encoder + predictor + optimizer + scaler). Embedding
extraction needs only the EMA **target_encoder** (the checkpoint_key the
official ``configs/eval_2_1/vitG-384/*.yaml`` evals use). This script:

  1. mmap-loads the big checkpoint (no 30GB RAM spike),
  2. takes ``target_encoder``, strips the ``module.`` / ``backbone.`` DDP
     prefixes (mirroring evals/image_classification_frozen/modelcustom/
     vit_encoder.py), casts floating tensors to bfloat16 (~3.7GB),
  3. saves it + a provenance sidecar JSON,
  4. VERIFIES by building the architecture-true 2.1 model
     (app/vjepa_2_1/models/vision_transformer.vit_gigantic_xformers from the
     vjepa2_1 branch in tools/vjepa2_repo) and strict-loading all keys, then
     running one CPU forward of a (1,3,1,384,384) image through the NATIVE
     image path (patch_embed_img + img_mod_embed) and checking the output is
     (1, 576, 1664) with finite values.

Only after step 4 passes is it safe to delete the 30GB original (the chain
does that, not this script).

CPU-only. Run:
    conda run -n baukultur_vpr python scripts/one_off/slim_vjepa21_checkpoint.py
"""

import hashlib
import json
import os
import sys
import time

import torch

SRC = os.path.expanduser("~/Downloads/vjepa2_1_vitG_384.pt")
OUT_DIR = "/home/jubooz/landscape_signatures/models/weights"
OUT = os.path.join(OUT_DIR, "vjepa2_1_vitG_384_encoder.pt")
REPO = "/home/jubooz/landscape_signatures/tools/vjepa2_repo"

EXPECTED_DIM = 1664
EXPECTED_DEPTH = 48
EXPECTED_KEYS = 590


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()

    print(f"[slim] loading (mmap) {SRC}")
    ckpt = torch.load(SRC, map_location="cpu", mmap=True, weights_only=False)
    enc = ckpt["target_encoder"]
    assert len(enc) == EXPECTED_KEYS, f"expected {EXPECTED_KEYS} keys, got {len(enc)}"

    # Mirror the official eval loader's prefix stripping exactly.
    clean = {}
    for k, v in enc.items():
        k = k.replace("module.", "").replace("backbone.", "")
        clean[k] = v.to(torch.bfloat16) if torch.is_floating_point(v) else v.clone()

    pe = clean["patch_embed.proj.weight"]
    assert pe.shape[0] == EXPECTED_DIM, f"embed_dim {pe.shape[0]} != {EXPECTED_DIM}"
    assert "patch_embed_img.proj.weight" in clean, "2.1 image patch embed missing!"
    assert "img_mod_embed" in clean, "2.1 image modality embedding missing!"

    meta = {
        "source_path": SRC,
        "source_bytes": os.path.getsize(SRC),
        "source_mtime": os.path.getmtime(SRC),
        "checkpoint_key": "target_encoder",
        "epoch": int(ckpt.get("epoch", -1)),
        "loss": float(ckpt.get("loss", float("nan"))),
        "world_size": int(ckpt.get("world_size", -1)),
        "n_keys": len(clean),
        "dtype": "bfloat16",
        "arch": "vit_gigantic_xformers (V-JEPA 2.1: embed_dim=1664, depth=48, "
                "heads=26, mlp_ratio=64/13, patch=16, tubelet=2, rope, "
                "img_temporal_dim_size=1, modality_embedding=True)",
        "prefixes_stripped": ["module.", "backbone."],
    }

    print(f"[slim] saving {OUT}")
    torch.save(clean, OUT + ".tmp")
    os.rename(OUT + ".tmp", OUT)
    del ckpt, enc

    h = hashlib.sha256()
    with open(OUT, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    meta["slim_sha256"] = h.hexdigest()
    meta["slim_bytes"] = os.path.getsize(OUT)
    with open(OUT + ".meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[slim] wrote {meta['slim_bytes']/1e9:.2f} GB "
          f"(sha256 {meta['slim_sha256'][:16]}…) in {time.time()-t0:.0f}s")

    # ---- strict-load verification against the architecture-true 2.1 model ----
    print("[slim] building app/vjepa_2_1 vit_gigantic_xformers for verification…")
    sys.path.insert(0, REPO)
    from app.vjepa_2_1.models import vision_transformer as vit21

    model = vit21.vit_gigantic_xformers(
        img_size=(384, 384),
        patch_size=16,
        num_frames=2,
        tubelet_size=2,
        use_rope=True,
        uniform_power=True,
        img_temporal_dim_size=1,
        use_sdpa=True,
        use_activation_checkpointing=False,
    )
    assert len(model.blocks) == EXPECTED_DEPTH
    sd = torch.load(OUT, map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=True)   # all 590 keys must match exactly
    model = model.eval()
    print("[slim] strict load OK (all keys matched)")

    with torch.inference_mode():
        x = torch.randn(1, 3, 1, 384, 384)   # native IMAGE path (T == img_temporal_dim_size)
        y = model(x)
    n_tok = (384 // 16) ** 2
    assert y.shape == (1, n_tok, EXPECTED_DIM), f"bad output shape {tuple(y.shape)}"
    assert torch.isfinite(y).all(), "non-finite activations"
    print(f"[slim] CPU image-path forward OK: {tuple(y.shape)}, "
          f"|mean|={y.mean().abs():.4f}, std={y.std():.4f}")
    print(f"[slim] DONE in {time.time()-t0:.0f}s — original may be deleted "
          f"once the GPU smoke test also passes (chain stage P5).")


if __name__ == "__main__":
    main()
