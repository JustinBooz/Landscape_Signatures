"""AIM-7B loader + readout heads for the v2 third-backbone lane.

Registered protocol (user decision 2026-07-15): AIM runs at its NATIVE 224px input
(patch-14 -> 16x16 = 256 tokens), NOT the 518 crop. Framing is identical across
backbones (the same corrected 518 crop image on disk); only the model's input resize
differs. Precedent: V-JEPA2 already runs at its native 384.
"""
import os
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import v2 as T

ARCH = "aim-7B-5B-imgs"          # NB: NOT 'aim-7B-5bimgs' (PEER_BACKBONE typo)
NATIVE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
_normalize = T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)


def aim_transform(img: Image.Image, size: int = NATIVE) -> torch.Tensor:
    """Resize-shortest-side + center crop to AIM's native 224.

    The source frame is the SAME corrected 518 center-crop used by the other backbones;
    this only performs the model-specific input resize.
    """
    t = T.ToImage()(img.convert("RGB"))
    t = T.ToDtype(torch.float32, scale=True)(t)
    t = T.Resize(size, interpolation=T.InterpolationMode.BICUBIC, antialias=True)(t)
    t = T.CenterCrop(size)(t)
    return _normalize(t)


# UPSTREAM BUG (apple/ml-aim @ 2026-07): the shipped aim-7B attn-probe head checkpoint
# contains `head.linear.bias`, but models._aim() builds AttentionPoolingClassifier with
# linear_bias=False (its default) and does NOT forward a linear_bias kwarg to the head.
# So the DOCUMENTED call -- load_pretrained('aim-7B-5B-imgs', backend='torch') -- raises
#   RuntimeError: Unexpected key(s) in state_dict: "head.linear.bias"
# because load_head=True implies strict=True. We load with strict=False but ASSERT the
# discrepancy is exactly and only that one key, so a genuinely wrong/corrupt checkpoint
# still fails loudly. head.linear is unused by our readouts anyway (x_cls precedes it).
KNOWN_UPSTREAM_UNEXPECTED = {"head.linear.bias"}


# DTYPE TRAP (the AIM analogue of the V-JEPA2 RoPE trap -- REAL, and it bites):
#   SinCosPosEmbed._get_1d_sincos_pos_embed_from_grid hardcodes `torch.arange(...).float()`
#   -> the positional embedding is ALWAYS fp32, whatever dtype the model is.
#   ViTPreprocessor.forward then does `pos_embed = pos_embed.to(tokens.device)` -- device
#   ONLY, never dtype -- so `tokens + pos_embed` type-promotes bf16 tokens to fp32, and the
#   next bf16 LayerNorm dies with "expected scalar type Float but found BFloat16".
#   Two fixes, both measured in aim_contract_report.json:
#     "autocast" : fp32 weights + autocast(bf16). The V-JEPA2 precedent. ~25.8 GB of
#                  weights on a 32 GB card -- works but leaves little activation headroom.
#     "bf16_patched": bf16 weights + cast the sincos output to the token dtype (below).
#                  ~13 GB weights, full bf16 speed. sin/cos are still COMPUTED in fp32 and
#                  only stored in bf16, so this is an ordinary activation-precision choice.
def _patch_sincos_dtype(model, dtype):
    """Make the analytic sincos pos-embed match the model dtype (see the trap note)."""
    pe = model.preprocessor.pos_embed
    if getattr(pe, "_dtype_patched", False):
        return
    orig_forward = pe.forward

    def fwd(h, w, embed_dim, _orig=orig_forward, _dt=dtype):
        return _orig(h, w, embed_dim).to(_dt)

    pe.forward = fwd
    pe._dtype_patched = True


def load_aim(dtype=torch.bfloat16, device="cuda", load_head=True, mode="bf16_patched"):
    from aim.v1 import constants
    from aim.v1.torch import models
    model = models.aim_7B(probe_layers=constants.LAYERS_BEST[ARCH])
    sd = torch.hub.load_state_dict_from_url(constants.BACKBONES[ARCH], map_location="cpu")
    if load_head:
        sd = {**sd, **torch.hub.load_state_dict_from_url(
            constants.HEADS_BEST[ARCH], map_location="cpu")}
    res = model.load_state_dict(sd, strict=False)
    unexpected = set(res.unexpected_keys)
    missing = set(res.missing_keys)
    if not load_head:
        missing -= {k for k in missing if k.startswith("head.")}
    if missing or not unexpected <= KNOWN_UPSTREAM_UNEXPECTED:
        raise RuntimeError(
            f"AIM checkpoint load mismatch beyond the known upstream defect: "
            f"missing={sorted(missing)} unexpected={sorted(unexpected)}")
    if mode == "bf16_patched":
        model = model.to(dtype=dtype, device=device).eval()
        _patch_sincos_dtype(model, dtype)
    elif mode == "autocast":
        # weights stay fp32; caller wraps forwards in torch.autocast("cuda", bf16)
        model = model.to(dtype=torch.float32, device=device).eval()
    elif mode == "fp32":
        model = model.to(dtype=torch.float32, device=device).eval()
    else:
        raise ValueError(f"unknown mode {mode!r}")
    model._load_report = {"missing": sorted(res.missing_keys),
                          "unexpected": sorted(res.unexpected_keys)}
    model._mode = mode
    return model


@torch.inference_mode()
def readouts(model, x, want=("meanpool_best", "meanpool_last", "attentive"),
             max_block_id=-1):
    """Compute AIM readouts in ONE forward.

    meanpool_best : mean over tokens of the mean of probe layers (LAYERS_BEST 14..19).
                    This is the trunk output the pretrained attentive head consumes.
    meanpool_last : mean over tokens of the final block (32), post_trunk_norm applied.
    attentive     : x_cls from the PRETRAINED attention-pooling head (before .linear).
                    NOTE: that head was trained with ImageNet-1k LABEL supervision.
    """
    out = {}
    tokens = model.preprocessor(x)
    feats = model.trunk(tokens, mask=None, max_block_id=max_block_id,
                        return_features=True)
    probe_layers = model.trunk.post_transformer_layer.layers
    if "meanpool_best" in want or "attentive" in want:
        stacked = torch.stack([feats[i] for i in probe_layers], dim=-1).mean(dim=-1)
        if "meanpool_best" in want:
            out["meanpool_best"] = stacked.mean(dim=1)
    if "meanpool_last" in want:
        last = feats[-1]
        if model.trunk.post_trunk_norm is not None:
            last = model.trunk.post_trunk_norm(last)
        out["meanpool_last"] = last.mean(dim=1)
    if "attentive" in want:
        out["attentive"] = _attn_pool_xcls(model.head, stacked)
    return out


def _attn_pool_xcls(head, x):
    """Replicate AttentionPoolingClassifier.forward up to x_cls (skip .linear)."""
    B, N, C = x.shape
    x = head.bn(x.transpose(-2, -1)).transpose(-2, -1)
    cls = head.cls_token.expand(B, -1, -1)
    q = cls.reshape(B, head.num_queries, head.num_heads, C // head.num_heads).permute(0, 2, 1, 3)
    k = head.k(x).reshape(B, N, head.num_heads, C // head.num_heads).permute(0, 2, 1, 3)
    v = head.v(x).reshape(B, N, head.num_heads, C // head.num_heads).permute(0, 2, 1, 3)
    x_cls = F.scaled_dot_product_attention(q, k, v)
    x_cls = x_cls.transpose(1, 2).reshape(B, head.num_queries, C)
    return x_cls.mean(dim=1) if head.average_pool else x_cls[:, 0]
