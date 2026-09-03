#!/usr/bin/env python
"""Stage B — cross-backbone patch-level grounding  (vlm_characterization_spec.md Mechanism B).

Finds WHICH REGIONS of each archetype image drive the shared landscape structure, in a way
that is REPRESENTATION-GENERAL (not DINOv3-specific). Two phases:

  (1) extract_patches(variant)  [GPU; one backbone at a time, AFTER the captioner frees the card]
      Runs each backbone over the cached archetype crops and saves, per image:
        tokens (P, d) fp16  — per-patch features
        attn   (P,)   fp16  — last-block attention saliency (SURGERY: both DINOv3's SDPA and
                              V-JEPA2's xformers hide weights, so we monkey-patch the LAST block
                              to compute attention eagerly and capture the softmax matrix).
                              DINOv3 -> CLS->patch row (the canonical DINO map); V-JEPA2 has no
                              CLS -> mean-over-queries per key patch.
      -> outputs/archetype_patch_features/<variant>/<gid>.npz

  (2) compute_regions()  [CPU]
      For each gid, loads all backbones' patches and builds FOUR cross-backbone saliency signals
      (per-backbone map -> resample to a common GRID -> consensus across backbones):
        axis : per-patch scores on the 16 NAMED cross-model axes  ((tok-mu) @ projector)
        B    : shared-subspace energy  ||(tok-mu) @ W||  over the FULL whitened cross-model
               subspace (d->DPRIME=128); representation-general by construction.
        A    : last-block attention, consensus across ALL THREE backbones (incl. V-JEPA2 via the
               surgery). Per-backbone attention agreement is ALSO reported -> a direct measure of
               how backbone-specific attention is.
        C    : blend = A gated by B (normalised A * normalised B) -> the signal trusted for selection.
      Set-algebra finding (patch-level): A∩B robust; A∖B = attention-salient-but-not-shared
      (with |A∖B|/|A| reported); B∖A = shared structure attention misses.
      Salient REGIONS = connected components of each thresholded signal; the UNION of {axis,A,B,C}
      is kept, every region TAGGED with which signals fired + its cross-backbone agreement.
      -> outputs/archetype_regions/<gid>.json   (consumed by caption_archetypes.stage_b)

DOCUMENTED APPROXIMATIONS (flagged for later refinement):
  * common grid GRID=32; V-JEPA2's 24x24 is bilinearly resampled to 32x32.
  * crop FOV: DINOv3 sees a 518 center-crop, V-JEPA2 a 384 crop of a 438-resize (~12% tighter).
    v1 treats both as "the centre crop" and aligns by resampling; precise FOV-aware alignment is
    a refinement. (Regions are coarse boxes, so small misalignment is tolerable.)
  * attention = LAST-block map (the canonical attention), not a full multi-layer rollout
    (prohibitive for a 7B model over ~10k images).
Run AFTER the image-level pilot; GPU phase is gated behind the captioner (one GPU job at a time).
"""
import os
import sys
import json
import glob
import argparse
import numpy as np

PIPE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PIPE)
import interp_common  # noqa: E402

# Generation-scoped anchor routing (WSF B23/B24): patch/region caches are
# gid-keyed with skip-if-done, so they MUST be variant-scoped (v1/v2 gid
# collision); BACKBONES come from the generation trio, matching the projector
# npz key names written by the same generation's make_axis_atlas.
interp_common.require_anchor_variant("stage_b_patch")
OUT = interp_common.anchor_dir()
if interp_common.is_v2():
    interp_common.assert_v2_write_dir(OUT, "stage_b patch/region caches")
ATLAS = os.path.join(OUT, "axis_atlas")
IMG_DIR = os.path.join(OUT, "archetype_images")
PATCH_DIR = os.path.join(OUT, "archetype_patch_features")
REGION_DIR = os.path.join(OUT, "archetype_regions")
PROJ_NPZ = os.path.join(ATLAS, "axis_projectors.npz")
SAMPLES = os.path.join(OUT, "archetype_samples.parquet")

GRID = 32                       # common resampled patch grid
QTHRESH = 0.85                  # per-signal saliency threshold (keep top 1-QTHRESH of patches)
MIN_AREA = 4                    # drop salient components smaller than this many grid cells
TOP_K = 12                      # cap regions captioned per image (ranked by signals x agreement x size)
BACKBONES = tuple(v for v, _d, _t, _dim, _one
                  in interp_common.variant_trio())
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

_DINO7B = dict(repo="facebookresearch/dinov3", model="dinov3_vit7b16", crop=518,
               weights="/home/jubooz/landscape_signatures/models/weights/"
                       "dinov3_vit7b16_pretrain_lvd1689m-a955f4ea.pth")
DINO = {
    "7b": _DINO7B,
    "7b_v2": _DINO7B,            # same frozen model; v2 differs only in the crops
    "vith16plus": dict(repo="facebookresearch/dinov3", model="dinov3_vith16plus", crop=518,
                       weights="/home/jubooz/landscape_signatures/models/weights/"
                               "dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth"),
}
VJEPA_REPO = "/home/jubooz/landscape_signatures/tools/vjepa2_repo"
VJEPA_WEIGHTS = "/home/jubooz/landscape_signatures/models/weights/vjepa2_1_vitG_384_encoder.pt"
VJEPA_CROP, VJEPA_RESIZE = 384, 438
VJEPA_VARIANTS = ("vjepa2", "vjepa2_v2")
# AIM-7B (aim_v2, D17 pinned protocol — M9): NATIVE 224 input (patch-14 ->
# 16x16 = 256 tokens), no CLS; per-patch feature = mean over the registered
# probe blocks 14-19 (LAYERS_BEST — the same trunk readout the registered
# embedding mean-pools); attention = block-19 softmax captured eagerly,
# mean over heads AND queries per key patch (AIM has no CLS row; inference
# attention is non-causal per amendment #4 — whatever mask the module was
# built with is reproduced exactly).
AIM_LANE = "/home/jubooz/landscape_signatures/v2/aim_lane"
AIM_CROP = 224
AIM_ATTN_BLOCK = 19             # deepest registered readout block


def log(m):
    print(f"[stageB] {m}", flush=True)


# ============================== GPU EXTRACTION ==============================
def _load_crop(path, crop, resize_short=None):
    """source jpg -> resize shortest edge -> center-crop `crop` -> CHW float[0,1] (ImageNet-normed)."""
    from PIL import Image
    import torch
    img = Image.open(path).convert("RGB")
    short = resize_short or crop
    w, h = img.size
    sc = short / min(w, h)
    img = img.resize((max(int(round(w * sc)), crop), max(int(round(h * sc)), crop)), Image.BICUBIC)
    # PIL -> CHW float[0,1] WITHOUT torchvision (the nightly torch has no matching torchvision wheel
    # this week; this is exactly torchvision.transforms.functional.to_tensor)
    t = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1).contiguous()
    _, H, W = t.shape
    dy, dx = (H - crop) // 2, (W - crop) // 2
    t = t[:, dy:dy + crop, dx:dx + crop]
    m = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    s = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (t - m) / s


def _patch_dino_attention(model):
    """Monkey-patch the LAST SelfAttention.compute_attention to capture the softmax weights
    (DINOv3 uses F.scaled_dot_product_attention, which hides them). Returns a getter."""
    import torch
    sa = [m for m in model.modules() if type(m).__name__ == "SelfAttention"]
    if not sa:
        raise RuntimeError("no SelfAttention module found in DINOv3 model")
    target = sa[-1]
    store = {}

    def cap_compute(qkv, attn_bias=None, rope=None):
        B, N, _ = qkv.shape
        C = target.qkv.in_features
        H = target.num_heads
        hd = C // H
        q, k, v = torch.unbind(qkv.reshape(B, N, 3, H, hd), 2)
        q, k, v = [x.transpose(1, 2) for x in (q, k, v)]
        if rope is not None:
            q, k = target.apply_rope(q, k, rope)
        attn = (q.float() @ k.float().transpose(-2, -1)) * (hd ** -0.5)
        attn = attn.softmax(-1)
        store["a"] = attn[0].detach().float().cpu().numpy()      # (H, N, N)
        x = (attn.to(v.dtype) @ v).transpose(1, 2)
        return x.reshape(B, N, C)

    target.compute_attention = cap_compute
    return lambda: store.get("a")


def _patch_vjepa_attention(model):
    """Last-block surgery for V-JEPA2: force the eager branch (use_sdpa=False) and capture attn.
    The Attention.forward already returns (x, attn) and computes attn when use_sdpa is False;
    we wrap it to force return_attn and stash the matrix, returning (x, None) to the Block."""
    target = model.blocks[-1].attn
    target.use_sdpa = False
    orig = target.forward
    store = {}

    def cap_forward(x, *a, **kw):
        kw["return_attn"] = True
        out, attn = orig(x, *a, **kw)
        store["a"] = attn[0].detach().float().cpu().numpy() if attn is not None else None
        return out, None

    target.forward = cap_forward
    return lambda: store.get("a")


def _patch_dinov3(variant, gids):
    import torch
    cfg = DINO[variant]
    log(f"loading DINOv3 {cfg['model']} for patch extraction...")
    model = torch.hub.load(cfg["repo"], cfg["model"], pretrained=False, verbose=False)
    model.load_state_dict(torch.load(cfg["weights"], map_location="cpu", weights_only=True))
    model = model.to(dtype=torch.bfloat16, device="cuda").eval()
    getter = _patch_dino_attention(model)
    outdir = os.path.join(PATCH_DIR, variant)
    os.makedirs(outdir, exist_ok=True)
    n = 0
    for gid in gids:
        op = os.path.join(outdir, f"{gid}.npz")
        jp = os.path.join(IMG_DIR, f"{gid}.jpg")
        if os.path.exists(op) or not os.path.exists(jp):
            continue
        t = _load_crop(jp, cfg["crop"]).to(dtype=torch.bfloat16, device="cuda")[None]
        with torch.inference_mode():
            out = model.forward_features(t)
        tok = out["x_norm_patchtokens"][0].float().cpu().numpy()        # (P, d)
        P = tok.shape[0]
        g = int(round(P ** 0.5))
        attn = getter()                                                 # (H, N, N)
        cls2patch = attn[:, 0, -P:].mean(0) if attn is not None else np.zeros(P, np.float32)
        np.savez(op, tokens=tok.astype(np.float16),
                 attn=cls2patch.astype(np.float16), gh=g, gw=g)
        n += 1
        if n % 50 == 0:
            log(f"  {variant}: {n} patches extracted")
    del model
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    log(f"{variant}: extracted {n} new patch-feature files")


def _patch_vjepa2(gids, variant="vjepa2"):
    import torch
    if VJEPA_REPO not in sys.path:
        sys.path.insert(0, VJEPA_REPO)
    from app.vjepa_2_1.models import vision_transformer as vit21
    log("loading V-JEPA 2.1 for patch extraction...")
    model = vit21.vit_gigantic_xformers(
        img_size=(VJEPA_CROP, VJEPA_CROP), patch_size=16, num_frames=2, tubelet_size=2,
        use_rope=True, uniform_power=True, img_temporal_dim_size=1,
        use_sdpa=True, use_activation_checkpointing=False)
    model.load_state_dict(torch.load(VJEPA_WEIGHTS, map_location="cpu", weights_only=True), strict=True)
    model = model.to(device="cuda").eval()
    getter = _patch_vjepa_attention(model)
    outdir = os.path.join(PATCH_DIR, variant)
    os.makedirs(outdir, exist_ok=True)
    n = 0
    for gid in gids:
        op = os.path.join(outdir, f"{gid}.npz")
        jp = os.path.join(IMG_DIR, f"{gid}.jpg")
        if os.path.exists(op) or not os.path.exists(jp):
            continue
        t = _load_crop(jp, VJEPA_CROP, VJEPA_RESIZE).to(device="cuda")[None].unsqueeze(2)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            tok = model(t)                                              # (1, P, d)
        tok = tok[0].float().cpu().numpy()
        P = tok.shape[0]
        g = int(round(P ** 0.5))
        attn = getter()                                                 # (H, N, N)
        if attn is not None:
            per_patch = attn.mean(0)[:, -P:].mean(0)                    # mean heads, mean queries
        else:
            per_patch = np.zeros(P, np.float32)
        np.savez(op, tokens=tok.astype(np.float16),
                 attn=per_patch.astype(np.float16), gh=g, gw=g)
        n += 1
        if n % 50 == 0:
            log(f"  {variant}: {n} patches extracted")
    del model
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    log(f"{variant}: extracted {n} new patch-feature files")


def _patch_aim_attention(model):
    """Capture the block-AIM_ATTN_BLOCK attention softmax (AIM uses torch SDPA,
    which hides weights): recompute q/k eagerly with the module's OWN
    is_causal/mask semantics and stash the softmax matrix; the SDPA output path
    is left untouched (we call the original forward afterwards)."""
    import torch
    import torch.nn.functional as F
    target = model.trunk.blocks[AIM_ATTN_BLOCK].attn
    store = {}
    orig = target.forward

    def cap_forward(x, mask=None, **kw):
        B, N, C = x.shape
        H = target.num_heads
        qkv = (target.qkv(x).reshape(B, N, 3, H, C // H).permute(2, 0, 3, 1, 4))
        q, k, _v = qkv.unbind(0)
        attn = (q.float() @ k.float().transpose(-2, -1)) * ((C // H) ** -0.5)
        if mask is not None:
            attn = attn.masked_fill(~mask.bool(), float("-inf"))                 if mask.dtype == torch.bool else attn + mask.float()
        elif target.is_causal:
            causal = torch.ones(N, N, dtype=torch.bool,
                                device=x.device).tril(diagonal=0)
            attn = attn.masked_fill(~causal, float("-inf"))
        attn = attn.softmax(-1)
        store["a"] = attn[0].detach().float().cpu().numpy()      # (H, N, N)
        return orig(x, mask=mask, **kw)

    target.forward = cap_forward
    return lambda: store.get("a")


def _patch_aim(gids):
    """AIM-7B Stage-B extractor (M9; D17 pinned protocol — see the header
    constants). Per-patch tokens = mean over the registered probe blocks
    (LAYERS_BEST 14-19), fp16; attn = block-19 mean-heads-mean-queries per key.
    The pretrained attentive head is LABEL-trained and is NOT used (barred
    from study fields)."""
    import torch
    if AIM_LANE not in sys.path:
        sys.path.insert(0, AIM_LANE)
    import aim_common
    log("loading AIM-7B for patch extraction (native 224, bf16_patched)...")
    model = aim_common.load_aim(load_head=False, mode="bf16_patched")
    probe_layers = list(model.trunk.post_transformer_layer.layers)
    assert max(probe_layers) == AIM_ATTN_BLOCK,         f"registered probe layers {probe_layers} do not end at "         f"AIM_ATTN_BLOCK={AIM_ATTN_BLOCK} — protocol drift, refusing"
    getter = _patch_aim_attention(model)
    outdir = os.path.join(PATCH_DIR, "aim_v2")
    os.makedirs(outdir, exist_ok=True)
    n = 0
    for gid in gids:
        op = os.path.join(outdir, f"{gid}.npz")
        jp = os.path.join(IMG_DIR, f"{gid}.jpg")
        if os.path.exists(op) or not os.path.exists(jp):
            continue
        t = _load_crop(jp, AIM_CROP).to(dtype=torch.bfloat16, device="cuda")[None]
        with torch.inference_mode():
            tokens = model.preprocessor(t)
            feats = model.trunk(tokens, mask=None, max_block_id=AIM_ATTN_BLOCK,
                                return_features=True)
        tok = torch.stack([feats[i] for i in probe_layers], -1)             .mean(-1)[0].float().cpu().numpy()                   # (P, 4096)
        P = tok.shape[0]
        g = int(round(P ** 0.5))
        assert g * g == P, f"AIM token count {P} is not a square grid"
        attn = getter()                                          # (H, N, N)
        if attn is not None:
            per_patch = attn.mean(0)[:, -P:].mean(0)             # heads, queries
        else:
            per_patch = np.zeros(P, np.float32)
        np.savez(op, tokens=tok.astype(np.float16),
                 attn=per_patch.astype(np.float16), gh=g, gw=g)
        n += 1
        if n % 50 == 0:
            log(f"  aim_v2: {n} patches extracted")
    del model
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    log(f"aim_v2: extracted {n} new patch-feature files")


def extract_patches(variant, gids=None):
    if variant not in BACKBONES:
        raise ValueError(f"variant {variant!r} is not in this generation's "
                         f"trio {BACKBONES} (LANDSCAPE_VARIANT routes the "
                         f"generation)")
    gids = gids if gids is not None else archetype_gids()
    if variant in DINO:
        _patch_dinov3(variant, gids)
    elif variant in VJEPA_VARIANTS:
        _patch_vjepa2(gids, variant)
    elif variant == "aim_v2":
        _patch_aim(gids)
    else:
        raise ValueError(f"unknown variant {variant}")


# ============================== CPU SALIENCY + REGIONS ==============================
def archetype_gids():
    import pandas as pd
    df = pd.read_parquet(SAMPLES)
    if "stage_b_set" in df.columns:
        # 2026-07 refresh: Stage B runs on the budgeted subset only (top-K
        # QC-clean primaries per part, build_archetype_samples --finalize)
        df = df[df.stage_b_set]
    return [str(int(x)) for x in df["global_index"].drop_duplicates()]


def _load_projectors():
    d = np.load(PROJ_NPZ, allow_pickle=True)
    return {b: dict(proj=d[f"{b}_projector"].astype(np.float32),
                    W=d[f"{b}_W"].astype(np.float32),
                    mu=d[f"{b}_mu"].astype(np.float32)) for b in BACKBONES}


def _resample(m2d, GH=GRID, GW=GRID):
    from scipy.ndimage import zoom
    gh, gw = m2d.shape
    if (gh, gw) == (GH, GW):
        return m2d.astype(np.float32)
    return zoom(m2d.astype(np.float32), (GH / gh, GW / gw), order=1)


def _norm01(m):
    m = np.asarray(m, np.float32)
    lo, hi = float(np.nanmin(m)), float(np.nanmax(m))
    return (m - lo) / (hi - lo) if hi > lo else np.zeros_like(m)


def _per_backbone_maps(gid, projs):
    """Per backbone present -> resampled (GRID,GRID) maps: axis (.,.,16), energy (.,.), attn (.,.)."""
    out = {}
    for b in BACKBONES:
        fp = os.path.join(PATCH_DIR, b, f"{gid}.npz")
        if not os.path.exists(fp):
            continue
        z = np.load(fp)
        tok = z["tokens"].astype(np.float32)
        gh, gw = int(z["gh"]), int(z["gw"])
        pr = projs[b]
        X = tok - pr["mu"]
        axis = (X @ pr["proj"]).reshape(gh, gw, -1)                      # (gh,gw,16)
        energy = np.linalg.norm(X @ pr["W"], axis=1).reshape(gh, gw)     # (gh,gw)
        attn = z["attn"].astype(np.float32).reshape(gh, gw)
        axis_g = np.stack([_resample(axis[:, :, a]) for a in range(axis.shape[2])], axis=-1)
        out[b] = dict(axis=axis_g, energy=_resample(energy), attn=_resample(attn))
    return out


def _consensus(maps_list):
    """Geometric mean of per-backbone [0,1]-normalised maps (rewards cross-backbone agreement)."""
    if not maps_list:
        return None
    stk = np.stack([_norm01(m) for m in maps_list], 0)
    return np.exp(np.log(np.clip(stk, 1e-6, 1.0)).mean(0))


def _regions_from(mask):
    """Connected components (4-conn) of a boolean grid -> list of [y0,x0,y1,x1] boxes."""
    from scipy.ndimage import label
    lab, k = label(mask)
    boxes = []
    for i in range(1, k + 1):
        ys, xs = np.where(lab == i)
        boxes.append([int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1])
    return boxes


def _saliency(gid, projs):
    """Return the 4 consensus signal maps + per-backbone attn maps for set-algebra/agreement."""
    pm = _per_backbone_maps(gid, projs)
    if not pm:
        return None
    bks = list(pm)
    n_ax = pm[bks[0]]["axis"].shape[2]
    axis_cons = np.stack([_consensus([np.abs(pm[b]["axis"][:, :, a]) for b in bks])
                          for a in range(n_ax)], axis=-1)               # (GRID,GRID,16)
    axis_sal = axis_cons.max(-1)                                        # drives SOME axis
    B = _consensus([pm[b]["energy"] for b in bks])
    A = _consensus([pm[b]["attn"] for b in bks])
    C = _norm01(A) * _norm01(B)
    return dict(axis_cons=axis_cons, axis_sal=axis_sal, A=A, B=B, C=C,
                per_attn={b: _norm01(pm[b]["attn"]) for b in bks}, backbones=bks)


def _agreement(grid_map, box):
    y0, x0, y1, x1 = box
    return float(np.nanmean(grid_map[y0:y1, x0:x1]))


def compute_regions(gids=None, limit=None):
    projs = _load_projectors()
    gids = gids if gids is not None else archetype_gids()
    if limit:
        gids = gids[:limit]
    os.makedirs(REGION_DIR, exist_ok=True)
    done = 0
    for gid in gids:
        op = os.path.join(REGION_DIR, f"{gid}.json")
        if os.path.exists(op):
            continue
        s = _saliency(gid, projs)
        if s is None:
            continue
        sig_masks = {
            "axis": s["axis_sal"] >= np.quantile(s["axis_sal"], QTHRESH),
            "A": s["A"] >= np.quantile(s["A"], QTHRESH),
            "B": s["B"] >= np.quantile(s["B"], QTHRESH),
            "C": s["C"] >= np.quantile(s["C"], QTHRESH),
        }
        # UNION of the 4 signal masks -> connected components (this MERGES overlapping per-signal
        # regions into one), each tagged with which signals fired in it + cross-backbone agreement.
        # Filter tiny components, rank by (#signals x shared-energy x size), cap to TOP_K.
        combined = sig_masks["axis"] | sig_masks["A"] | sig_masks["B"] | sig_masks["C"]
        regions = []
        for box in _regions_from(combined):
            y0, x0, y1, x1 = box
            area = (y1 - y0) * (x1 - x0)
            if area < MIN_AREA:
                continue
            sigs = [sig for sig, m in sig_masks.items() if m[y0:y1, x0:x1].any()]
            ax = int(np.argmax([_agreement(s["axis_cons"][:, :, a], box)
                                for a in range(s["axis_cons"].shape[2])]))
            agr = round(_agreement(s["B"], box), 4)
            regions.append(dict(box=list(box), signals=sigs, agreement=agr, dominant_axis=ax,
                                area=int(area),
                                score=round(agr * float(np.sqrt(area)) * len(sigs), 4)))
        regions.sort(key=lambda r: r["score"], reverse=True)
        regions = regions[:TOP_K]
        # set-algebra (patch level) — the representation-general vs attention finding
        Am, Bm = sig_masks["A"], sig_masks["B"]
        nA = int(Am.sum())
        inter = int((Am & Bm).sum())
        a_not_b = int((Am & ~Bm).sum())
        b_not_a = int((Bm & ~Am).sum())
        pa = s["per_attn"]
        agree_pairs = {}
        bks = list(pa)
        for i in range(len(bks)):
            for j in range(i + 1, len(bks)):
                a_i, a_j = pa[bks[i]].ravel(), pa[bks[j]].ravel()
                agree_pairs[f"{bks[i]}~{bks[j]}"] = round(float(np.corrcoef(a_i, a_j)[0, 1]), 4)
        stats = dict(n_backbones=len(s["backbones"]), backbones=s["backbones"],
                     A_patches=nA, AB_intersection=inter, A_not_B=a_not_b, B_not_A=b_not_a,
                     A_not_B_frac=round(a_not_b / max(nA, 1), 4),
                     attn_pairwise_agreement=agree_pairs)
        json.dump(dict(gid=gid, grid=GRID, n_regions=len(regions),
                       regions=regions, stats=stats), open(op, "w"), indent=2)
        done += 1
        if done % 100 == 0:
            log(f"regions: {done} gids")
    log(f"compute_regions done ({done} new region files in {REGION_DIR})")
    return done


# ============================== CPU SELF-TEST (no models) ==============================
def _selftest():
    import tempfile
    import shutil
    log("selftest: fabricating synthetic patch features for 3 backbones + planted salient blob")
    projs = _load_projectors()
    gid = "selftest_gid"
    rng = np.random.default_rng(0)
    try:
        _sides = {"7b": 32, "7b_v2": 32, "vith16plus": 32,
                  "vjepa2": 24, "vjepa2_v2": 24, "aim_v2": 16}
        for b, _d_, _t_, dim, _one in interp_common.variant_trio():
            side = _sides[b]
            d = os.path.join(PATCH_DIR, b)
            os.makedirs(d, exist_ok=True)
            tok = rng.standard_normal((side * side, dim)).astype(np.float16) * 0.1 + projs[b]["mu"]
            # plant a high-energy + high-attention blob in the top-left quadrant
            blob = np.zeros((side, side), bool)
            blob[2:8, 2:8] = True
            tokr = tok.reshape(side, side, dim)
            tokr[blob] += (projs[b]["W"][:, 0] * 6.0).astype(np.float16)
            attn = np.full(side * side, 0.1, np.float32)
            attn.reshape(side, side)[blob] = 1.0
            np.savez(os.path.join(d, f"{gid}.npz"),
                     tokens=tokr.reshape(-1, dim).astype(np.float16),
                     attn=attn.astype(np.float16), gh=side, gw=side)
        if os.path.exists(os.path.join(REGION_DIR, f"{gid}.json")):
            os.remove(os.path.join(REGION_DIR, f"{gid}.json"))
        compute_regions(gids=[gid])
        rj = json.load(open(os.path.join(REGION_DIR, f"{gid}.json")))
        assert rj["stats"]["n_backbones"] == 3, rj["stats"]
        assert rj["n_regions"] >= 1, "no regions found"
        assert any("C" in r["signals"] for r in rj["regions"]), "blend C found no region"
        # the planted blob is in the top-left -> at least one region's box should start near 0,0
        assert any(r["box"][0] <= 10 and r["box"][1] <= 10 for r in rj["regions"]), "blob not localised"
        log(f"selftest PASS: {rj['n_regions']} regions, n_backbones=3, "
            f"A_not_B_frac={rj['stats']['A_not_B_frac']}, attn_agree={rj['stats']['attn_pairwise_agreement']}")
    finally:
        for b in BACKBONES:
            f = os.path.join(PATCH_DIR, b, f"{gid}.npz")
            if os.path.exists(f):
                os.remove(f)
        rj = os.path.join(REGION_DIR, f"{gid}.json")
        if os.path.exists(rj):
            os.remove(rj)


def aggregate_regions(model_names=("gemma4-e4b", "qwen3.5")):
    """Group the per-image region captions by archetype -> each group's SHARED PARTS,
    agreement-weighted (CPU). Consumes region_captions_<model>.json (stage_b captioning) +
    archetype_samples + the per-gid region stats -> vlm_characterization/region_parts_summary.json.
    Structured aggregation (region captions + dominant-axis histogram + mean agreement + the
    attention-not-shared fraction per group); the LLM prose synthesis of the parts is a noted
    enhancement (fold into caption_archetypes.stage_synth)."""
    import pandas as pd
    capdir = os.path.join(OUT, "vlm_characterization")
    rc = {m: (json.load(open(os.path.join(capdir, f"region_captions_{m}.json")))
              if os.path.exists(os.path.join(capdir, f"region_captions_{m}.json")) else {})
          for m in model_names}
    if not any(rc.values()):
        log("aggregate: no region_captions_<model>.json yet — run stage_b captioning first")
        return
    df = pd.read_parquet(SAMPLES)
    summ = {}
    for aid, g in df.groupby("archetype_id"):
        gids = [str(int(x)) for x in g.global_index.drop_duplicates()]
        parts, axis_hist, agrs, aotb = [], {}, [], []
        for gid in gids:
            rjp = os.path.join(REGION_DIR, f"{gid}.json")
            if os.path.exists(rjp):
                st = json.load(open(rjp)).get("stats", {})
                if st.get("A_not_B_frac") is not None:
                    aotb.append(st["A_not_B_frac"])
            for m in model_names:
                ent = rc.get(m, {}).get(gid)
                if not ent or "regions" not in ent:
                    continue
                for reg in ent["regions"]:
                    cap = (reg.get("caption") or "").strip()
                    if not cap or cap == "ILLEGIBLE":
                        continue
                    parts.append(dict(model=m, gid=gid, axis=reg["dominant_axis"],
                                      signals=reg["signals"], agreement=reg["agreement"], caption=cap))
                    axis_hist[reg["dominant_axis"]] = axis_hist.get(reg["dominant_axis"], 0) + 1
                    agrs.append(reg["agreement"])
        summ[str(aid)] = dict(
            kind=str(g.kind.iloc[0]), n_member_images=len(gids), n_region_captions=len(parts),
            dominant_axis_hist=dict(sorted(axis_hist.items(), key=lambda kv: -kv[1])),
            mean_region_agreement=round(float(np.mean(agrs)), 4) if agrs else None,
            mean_attn_not_shared_frac=round(float(np.mean(aotb)), 4) if aotb else None,
            region_captions=parts)
    op = os.path.join(capdir, "region_parts_summary.json")
    json.dump(summ, open(op, "w"), indent=2)
    log(f"aggregate: {len(summ)} archetypes -> {op}")


def main():
    ap = argparse.ArgumentParser(description="Stage B cross-backbone patch grounding")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("extract", help="GPU: extract patch tokens + attention for a backbone")
    ex.add_argument("variant", choices=list(BACKBONES))
    ex.add_argument("--limit", type=int, default=None)
    rg = sub.add_parser("regions", help="CPU: build cross-backbone saliency regions")
    rg.add_argument("--limit", type=int, default=None)
    sub.add_parser("aggregate", help="CPU: group region captions -> per-archetype shared parts")
    sub.add_parser("selftest", help="CPU: synthetic end-to-end check (no models)")
    a = ap.parse_args()
    if a.cmd == "extract":
        gids = archetype_gids()
        if a.limit:
            gids = gids[:a.limit]
        extract_patches(a.variant, gids)
    elif a.cmd == "regions":
        compute_regions(limit=a.limit)
    elif a.cmd == "aggregate":
        aggregate_regions()
    elif a.cmd == "selftest":
        _selftest()


if __name__ == "__main__":
    main()
