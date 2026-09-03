"""AIM-7B contract verification + throughput bench. Loads the 24GB checkpoint ONCE.

Verifies (does not trust) the PEER_BACKBONE claims:
  - TRUE trunk width, read from the loaded checkpoint tensors (not from config).
  - NO CLS token (per-patch objective) -> readout must pool patch tokens.
  - 224 native works with NO pos-embed interpolation.
  - dtype behaviour (bf16 weights vs autocast) -- the V-JEPA2 RoPE trap analogue.
Then benches img/s at B=32/64/128 and projects GPU-days for 13.8M frames.
"""
import json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aim_common import ARCH, NATIVE, aim_transform, load_aim, readouts  # noqa: E402

LANE = "/home/jubooz/landscape_signatures/v2/aim_lane"
CKPT = "/home/jubooz/.cache/torch/hub/checkpoints/aim_7b_5bimgs_attnprobe_backbone.pth"
HEAD_CKPT = "/home/jubooz/.cache/torch/hub/checkpoints/aim_7b_5bimgs_attnprobe_head_best_layers.pth"
V2_CORPUS = 13_800_000
rep = {}

# ---------- 1. TRUE width straight from the checkpoint file ----------
print("=== reading raw checkpoint tensors ===", flush=True)
sd = torch.load(CKPT, map_location="cpu", weights_only=True)
hd = torch.load(HEAD_CKPT, map_location="cpu", weights_only=True)
patch_w = sd["preprocessor.patchifier.proj.weight"]        # (embed_dim, 3, p, p)
rep["ckpt_trunk_width"] = int(patch_w.shape[0])
rep["ckpt_patch_size"] = int(patch_w.shape[-1])
rep["ckpt_n_blocks"] = len({k.split(".")[2] for k in sd if k.startswith("trunk.blocks.")})
rep["ckpt_has_cls_token"] = any("preprocessor.cls_token" in k for k in sd)
rep["ckpt_has_learned_pos_embed"] = any("pos_embed" in k and sd[k].ndim > 1 for k in sd)
rep["ckpt_param_count_backbone"] = int(sum(v.numel() for v in sd.values()))
rep["ckpt_dtype"] = str(patch_w.dtype)
rep["head_keys"] = sorted(hd.keys())
rep["head_param_count"] = int(sum(v.numel() for v in hd.values()))
qkv0 = sd["trunk.blocks.0.attn.qkv.weight"]
rep["ckpt_qkv_shape"] = list(qkv0.shape)
print(json.dumps({k: v for k, v in rep.items() if k != "head_keys"}, indent=2), flush=True)
print("head keys:", rep["head_keys"], flush=True)
del sd, hd

# ---------- 2. load model, bf16 weights ----------
print("\n=== loading AIM-7B (bf16 weights + sincos dtype patch) ===", flush=True)
t0 = time.time()
model = load_aim(dtype=torch.bfloat16, device="cuda", load_head=True, mode="bf16_patched")
rep["load_report"] = model._load_report
rep["load_seconds"] = round(time.time() - t0, 1)
rep["vram_after_load_GB"] = round(torch.cuda.memory_allocated() / 1e9, 2)
rep["model_cls_token_is_none"] = model.preprocessor.cls_token is None
rep["pos_embed_class"] = type(model.preprocessor.pos_embed).__name__
rep["probe_layers_best"] = list(model.trunk.post_transformer_layer.layers)
rep["attn_is_causal_at_inference"] = bool(model.trunk.blocks[0].attn.is_causal)
print(f"loaded in {rep['load_seconds']}s, VRAM {rep['vram_after_load_GB']} GB", flush=True)
print("cls_token is None:", rep["model_cls_token_is_none"],
      "| pos_embed:", rep["pos_embed_class"],
      "| probe layers:", rep["probe_layers_best"],
      "| is_causal:", rep["attn_is_causal_at_inference"], flush=True)

# ---------- 3. pos-embed: analytic sincos -> no interpolation at any size ----------
pe224 = model.preprocessor.pos_embed(NATIVE // rep["ckpt_patch_size"],
                                     NATIVE // rep["ckpt_patch_size"],
                                     rep["ckpt_trunk_width"])
rep["pos_embed_tokens_at_224"] = list(pe224.shape)
rep["pos_embed_is_parameter"] = isinstance(model.preprocessor.pos_embed, torch.nn.Parameter)
print("pos_embed @224 ->", rep["pos_embed_tokens_at_224"],
      "| is nn.Parameter:", rep["pos_embed_is_parameter"], flush=True)

# ---------- 4. forward sanity + readout widths ----------
from PIL import Image  # noqa: E402
import pandas as pd  # noqa: E402
probe = pd.read_parquet(os.path.join(LANE, "probe_stl.parquet"))
paths = probe["path"].tolist()[:8]
x = torch.stack([aim_transform(Image.open(p)) for p in paths]).cuda().to(torch.bfloat16)
r = readouts(model, x)
for k, v in r.items():
    rep[f"readout_{k}_shape"] = list(v.shape)
    rep[f"readout_{k}_finite"] = bool(torch.isfinite(v).all())
print("readout shapes:", {k: list(v.shape) for k, v in r.items()}, flush=True)
rep["n_tokens_at_224"] = int(model.preprocessor(x).shape[1])
print("tokens @224:", rep["n_tokens_at_224"], flush=True)

# validate the attentive interception: linear(x_cls) must reproduce head(x) exactly,
# and the whole path must reproduce model(x) -- i.e. we intercepted the real head.
from aim_common import _attn_pool_xcls  # noqa: E402
with torch.inference_mode():
    tok = model.preprocessor(x)
    feats = model.trunk(tok, mask=None, max_block_id=-1, return_features=True)
    stacked = torch.stack([feats[i] for i in rep["probe_layers_best"]], dim=-1).mean(dim=-1)
    logits_head = model.head(stacked)
    logits_mine = model.head.linear(_attn_pool_xcls(model.head, stacked))
    logits_fwd = model(x)
rep["attn_interception_max_abs_diff_vs_head"] = float((logits_head - logits_mine).abs().max())
rep["attn_interception_matches_model_forward"] = float((logits_head - logits_fwd).abs().max())
rep["imagenet_top1_class_agreement"] = float((logits_head.argmax(-1) == logits_mine.argmax(-1)).float().mean())
print("attn interception max|diff| vs head:", rep["attn_interception_max_abs_diff_vs_head"],
      "| vs model.forward:", rep["attn_interception_matches_model_forward"], flush=True)

# ---------- 5. dtype trap: measure the two viable fixes against an fp32 reference ----------
# The trap is REAL (see aim_common): analytic fp32 sincos + a device-only .to() promotes
# bf16 tokens to fp32 -> bf16 LayerNorm raises. Unpatched bf16 weights simply CANNOT run.
# Compare on the SAME 8 real images: fp32 ref vs autocast(bf16) vs bf16+sincos-patch.
print("\n=== dtype trap: fp32 ref vs autocast(bf16) vs bf16+patch (AIM-7B itself) ===", flush=True)
cs = lambda a, b: torch.nn.functional.cosine_similarity(a, b, dim=-1).mean().item()
try:
    r_bf16 = {k: v.float().clone() for k, v in readouts(model, x).items()}
    del model
    torch.cuda.empty_cache()

    # (a) prove the unpatched bf16 path is genuinely broken, not merely imprecise
    m_unpatched = load_aim(dtype=torch.bfloat16, device="cuda", load_head=True,
                           mode="bf16_patched")
    m_unpatched.preprocessor.pos_embed.forward = type(
        m_unpatched.preprocessor.pos_embed).forward.__get__(m_unpatched.preprocessor.pos_embed)
    try:
        readouts(m_unpatched, x)
        rep["unpatched_bf16_runs"] = True
    except RuntimeError as e:
        rep["unpatched_bf16_runs"] = False
        rep["unpatched_bf16_error"] = str(e).splitlines()[0]
        print("unpatched bf16 ->", rep["unpatched_bf16_error"], flush=True)
    del m_unpatched
    torch.cuda.empty_cache()

    # (b) fp32 weights: reference + autocast(bf16), the V-JEPA2 precedent
    m32 = load_aim(device="cuda", load_head=True, mode="autocast")
    rep["vram_fp32_weights_GB"] = round(torch.cuda.memory_allocated() / 1e9, 2)
    x32 = x.float()
    with torch.inference_mode():
        r_fp32 = {k: v.float().clone() for k, v in readouts(m32, x32).items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            r_auto = {k: v.float().clone() for k, v in readouts(m32, x32).items()}
    for k in r_fp32:
        rep[f"dtype_cos_fp32_vs_autocast_{k}"] = round(cs(r_fp32[k], r_auto[k]), 6)
        rep[f"dtype_cos_fp32_vs_bf16patched_{k}"] = round(cs(r_fp32[k], r_bf16[k]), 6)
        rep[f"dtype_cos_autocast_vs_bf16patched_{k}"] = round(cs(r_auto[k], r_bf16[k]), 6)
        print(f"  {k:15s} fp32~autocast {rep[f'dtype_cos_fp32_vs_autocast_{k}']:.6f} | "
              f"fp32~bf16patch {rep[f'dtype_cos_fp32_vs_bf16patched_{k}']:.6f}", flush=True)
    del m32, r_fp32, r_auto
    torch.cuda.empty_cache()
except Exception as e:
    rep["dtype_check_error"] = f"{type(e).__name__}: {e}"
    print("dtype check failed:", e, flush=True)

# reload the pinned production model for the bench
model = load_aim(dtype=torch.bfloat16, device="cuda", load_head=True, mode="bf16_patched")
torch.cuda.reset_peak_memory_stats()

# ---------- 6. bench ----------
print("\n=== bench @224 native, bf16 ===", flush=True)
bench = {}
img = torch.randn(1, 3, NATIVE, NATIVE)
for B in (32, 64, 128, 256):
    for mode, mbid in (("full32", -1), ("stop_at_best19", max(rep["probe_layers_best"]))):
        try:
            xb = img.repeat(B, 1, 1, 1).cuda().to(torch.bfloat16)
            for _ in range(2):  # warmup
                readouts(model, xb, want=("meanpool_best",), max_block_id=mbid)
            torch.cuda.synchronize()
            t0 = time.time()
            REPS = 5
            for _ in range(REPS):
                readouts(model, xb, want=("meanpool_best",), max_block_id=mbid)
            torch.cuda.synchronize()
            dt = time.time() - t0
            ips = B * REPS / dt
            bench[f"B{B}_{mode}"] = {
                "img_per_s": round(ips, 1),
                "gpu_days_13.8M": round(V2_CORPUS / ips / 86400, 2),
                "peak_vram_GB": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            }
            print(f"  B={B:3d} {mode:15s} {ips:7.1f} img/s  "
                  f"-> {bench[f'B{B}_{mode}']['gpu_days_13.8M']:5.2f} GPU-days  "
                  f"peak {bench[f'B{B}_{mode}']['peak_vram_GB']} GB", flush=True)
            torch.cuda.reset_peak_memory_stats()
            del xb
        except torch.cuda.OutOfMemoryError:
            bench[f"B{B}_{mode}"] = "OOM"
            print(f"  B={B} {mode}: OOM", flush=True)
            torch.cuda.empty_cache()
rep["bench"] = bench

with open(os.path.join(LANE, "aim_contract_report.json"), "w") as f:
    json.dump(rep, f, indent=2)
print("\nwrote aim_contract_report.json")
