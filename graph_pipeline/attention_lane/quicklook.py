#!/usr/bin/env python
"""Attention quick look — what the frozen DINOv3 ViT-L/16 backbone looks at, and what SAM 3 outlines there.

User, 2026-09-21: "I want to know how the frozen backbone is structuring the visual information natively … what it is
looking at … and what the objects that correspond with that information are, separate from the atom work"; then
"yes, run the 48 photo cpu look". A LOOK, not a registered instrument: nothing here is a selection rule or a gate; the
user picks the map and the hot-spot rule after seeing these panels. No SAE atom, no dino.txt text head, no text prompt.

Three passes, CPU only, each resumable per photo:
  maps    (dinotxt env)     48 fit-sample photos, 6 per source, seed 20260921, JPEG bytes from the ViT-L sidecars on
                            EXTERNAL_4 / DISK_2 / DISK_1 (never EXTERNAL_3). The stream's own decoder (518 centre crop) and
                            preprocessing (ImageNet norm, bicubic 518->528 -> 33x33 patches). The plain frozen backbone
                            (dinov3_vitl16 LVD1689M, the weights under the bridge; the text head is never loaded).
                            Per photo: CLS->patch attention per head at layers 12/18/24 (fused SDPA hides the weights, so
                            softmax(q k^T) is recomputed from the block's own qkv after RoPE and checked against the SDPA
                            output), the CLS share on the 4 register tokens, the patch graph (cosine clipped at 0, the
                            Deep-Spectral-Methods affinity: 2nd eigenvector + nested bipartitions at the eigenvector mean,
                            TokenCut's split rule, depth 3), hot spots by DINO's published keep-mass rule (smallest set of
                            patches holding 50/60/70 % of the head-mean last-layer attention; 8-connected parts), each
                            head's largest part at 60 %, and one random control spot per 60 % part (same rows = same
                            height, same box size, random horizontal position).
  sam     (vlm_gemma4 env)  SAM 3 tracker (facebook/sam3), point+box prompts, no text, no exemplar; each photo encoded
                            ONCE and all its prompts decoded in one call; SAM's highest predicted-IoU mask of three kept
                            (the rule of prereg §3.10, reported, not filtered). SAM sees the full photo (longest side
                            capped at 1024 px; SAM resizes to 1008 itself), prompts mapped back through the 518 crop.
  render  (vlm_gemma4 env)  one panel per photo + contact sheets + summary.json.
Second look (user "yes", same day): sam_points + render_points — SAM gets only a click per spot (no box), all three
nested outlines kept; outputs sam_points/, panels_points/, sheets_points/, summary_points.json.

Outputs: graph_pipeline/outputs_v2_vitl/attention_lane/quicklook[_smoke]/  (maps/, sam/, panels/, sheets/).
QL_N=<n> runs the first n photos into the _smoke folder (the pre-run check).
"""
import glob
import io
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GP = os.path.dirname(HERE)
REPO = os.path.dirname(GP)
N_SMOKE = int(os.environ.get("QL_N", "0"))
OUT = os.path.join(GP, "outputs_v2_vitl", "attention_lane", "quicklook" + ("_smoke" if N_SMOKE else ""))
FRAMES = os.path.join(GP, "outputs_v2_vitl", "region_axes", "gather", "frames.parquet")
SIDE_ROOTS = ["/media/jubooz/EXTERNAL_4/v2_patch_vitl", "/media/jubooz/DISK_2/v2_patch_vitl",
              "/media/jubooz/DISK_1/v2_patch_vitl"]          # the stream's ROOTS; EXTERNAL_3 is not among them
BACKBONE_GLOB = ("/media/jubooz/DISK_2/hf_cache/hub/models--PIA-SPACE-LAB--dinov3_vitl16_dinotxt_vision_head_and_text_encoder"
                 "/snapshots/*/*pretrain_lvd1689m*.pth")
SAM_ID = "facebook/sam3"
SEED, PER_SOURCE = 20260921, 6
LAYERS = [11, 17, 23]                 # 0-indexed blocks = layers 12 / 18 / 24 of 24
KEEPS = [0.5, 0.6, 0.7]               # DINO's keep-mass values shown side by side (0.6 = DINO's figure value)
CROP, G = 518, 33
CELL = CROP / G                       # 15.697 px of the 518 crop per patch (518 -> 528 stretch, 16-px patches)
DISP_MAX = 1024
NREG = 4
THREADS = int(os.environ.get("OMP_NUM_THREADS", "6"))


def log(*a):
    print(f"[quicklook {time.strftime('%m-%d %H:%M:%S')}]", *a, flush=True)


def sidecar_path(stem):
    for r in SIDE_ROOTS:
        p = os.path.join(r, f"{stem}.vitl.sample8x8_fp16.pt")
        if os.path.exists(p):
            return p
    return None


# ----------------------------------------------------------------------------------------------------------------
# pass 1: maps
def pick_photos(torch):
    import pandas as pd
    fr = pd.read_parquet(FRAMES, columns=["uid", "stem", "source", "lv95_easting", "lv95_northing"])
    rng = np.random.default_rng(SEED)
    picks = []
    for src in sorted(fr.source.unique()):
        sub = fr[fr.source == src]
        order = rng.permutation(len(sub))
        got = 0
        for i in order:
            r = sub.iloc[int(i)]
            p = sidecar_path(r.stem)
            if p is None:
                continue
            sc = torch.load(p, map_location="cpu", weights_only=False)
            pos = sc["uids"].index(r.uid) if r.uid in sc["uids"] else -1
            b = sc["jpeg"][pos] if pos >= 0 else None
            if b is None or len(b) == 0:
                continue
            picks.append({"uid": r.uid, "stem": r.stem, "source": src, "sidecar": p,
                          "e": float(r.lv95_easting), "n": float(r.lv95_northing), "jpeg": bytes(b)})
            got += 1
            if got == PER_SOURCE:
                break
        log(f"{src}: {got} photos")
    return picks


def load_backbone(torch):
    sys.path.insert(0, os.path.join(REPO, "tools", "dinov3"))
    from dinov3.hub.backbones import dinov3_vitl16
    bb = glob.glob(BACKBONE_GLOB)[0]
    model = dinov3_vitl16(pretrained=False)
    sd = torch.load(bb, map_location="cpu", mmap=True, weights_only=True)
    model.load_state_dict(sd, strict=True)
    del sd
    model = model.float().eval()
    assert int(model.n_storage_tokens) == NREG and len(model.blocks) == 24
    return model, os.path.basename(bb)


CAP = {}


def hook(attn, li, torch):
    orig = attn.compute_attention

    def ca(qkv, attn_bias=None, rope=None):
        B, N, _ = qkv.shape
        C, H = attn.qkv.in_features, attn.num_heads
        t = qkv.reshape(B, N, 3, H, C // H)
        q, k, v = [z.transpose(1, 2) for z in torch.unbind(t, 2)]
        if rope is not None:
            q, k = attn.apply_rope(q, k, rope)
        A = torch.softmax((q.float() @ k.float().transpose(-1, -2)) * attn.scale, dim=-1)
        out = orig(qkv, attn_bias=attn_bias, rope=rope)
        o2 = (A @ v.float()).transpose(1, 2).reshape(B, N, C)
        err = (o2 - out.float()).abs().max().item() / (out.float().abs().max().item() + 1e-9)
        CAP[li] = {"cls": A[0, :, 0].clone(), "rel_err": err}      # (H, N): CLS query row only
        return out
    attn.compute_attention = ca


def keep_mass(m, keep):
    """DINO (Caron et al. 2021, visualize_attention): the smallest set of patches whose attention sums to `keep`."""
    f = m.ravel() / m.sum()
    idx = np.argsort(-f)
    n = int(np.searchsorted(np.cumsum(f[idx]), keep)) + 1
    mask = np.zeros(f.size, bool)
    mask[idx[:n]] = True
    return mask.reshape(m.shape)


def parts_of(mask, m):
    from scipy import ndimage
    lab, n = ndimage.label(mask, structure=np.ones((3, 3), int))
    out = []
    for j in range(1, n + 1):
        rr, cc = np.nonzero(lab == j)
        w = m[rr, cc]
        k = int(np.argmax(w))
        out.append({"r0": int(rr.min()), "r1": int(rr.max()), "c0": int(cc.min()), "c1": int(cc.max()),
                    "peak": [int(rr[k]), int(cc[k])], "n_tok": int(rr.size), "mass": float(w.sum() / m.sum()),
                    "edge": bool(rr.min() == 0 or cc.min() == 0 or rr.max() == G - 1 or cc.max() == G - 1)})
    out.sort(key=lambda p: -p["mass"])
    return out, lab


def graph_maps(pt):
    """Patch graph on the last-layer output tokens: W = max(cos, 0) (Deep Spectral Methods affinity, no threshold).
    Returns the 2nd eigenvector of the normalized Laplacian and nested groups: recursive bipartition of each group at
    the mean of its own Fiedler vector (TokenCut's split rule), depth 3 -> up to 8 groups."""
    from scipy import linalg
    Fn = pt / np.linalg.norm(pt, axis=1, keepdims=True)
    W = np.clip(Fn @ Fn.T, 0, None)

    def fiedler(idx):
        Ws = W[np.ix_(idx, idx)]
        d = Ws.sum(1)
        Dh = 1.0 / np.sqrt(d)
        L = np.eye(len(d)) - Dh[:, None] * Ws * Dh[None, :]
        _, vecs = linalg.eigh(L, subset_by_index=[0, 1])
        u = vecs[:, 1] * Dh
        if u[np.argmax(np.abs(u))] < 0:
            u = -u
        return u

    u_all = fiedler(np.arange(len(W)))
    groups = np.zeros(len(W), np.int8)
    stack = [(np.arange(len(W)), 0, 0)]
    while stack:
        idx, depth, gid = stack.pop()
        if depth == 3 or len(idx) < 8:
            groups[idx] = gid
            continue
        u = fiedler(idx)
        side = u > u.mean()
        stack.append((idx[~side], depth + 1, gid * 2))
        stack.append((idx[side], depth + 1, gid * 2 + 1))
    return u_all.reshape(G, G), groups.reshape(G, G)


def cmd_maps():
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(THREADS)
    sys.path.insert(0, os.path.join(REPO, "scripts", "archive_ingestion"))
    import extract_vitl_patch_stream as X
    os.makedirs(os.path.join(OUT, "maps"), exist_ok=True)
    pick_file = os.path.join(OUT, "photos.json")
    if os.path.exists(pick_file):
        picks = json.load(open(pick_file))
        for p in picks:                                   # re-read bytes (not stored in the json)
            sc = torch.load(p["sidecar"], map_location="cpu", weights_only=False)
            p["jpeg"] = bytes(sc["jpeg"][sc["uids"].index(p["uid"])])
    else:
        picks = pick_photos(torch)
        if N_SMOKE:
            picks = picks[:: max(1, len(picks) // N_SMOKE)][:N_SMOKE]
        json.dump([{k: v for k, v in p.items() if k != "jpeg"} for p in picks], open(pick_file, "w"), indent=1)
    model, wname = load_backbone(torch)
    for li in LAYERS:
        hook(model.blocks[li].attn, li, torch)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)   # == ws3d IMAGENET_MEAN / _STD (the stream's)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    for n, p in enumerate(picks):
        dst = os.path.join(OUT, "maps", f"{n:02d}.npz")
        if os.path.exists(dst):
            continue
        t0 = time.time()
        _, chw = X._decode((0, p["jpeg"]))
        assert chw is not None, p["uid"]
        x = torch.from_numpy(np.ascontiguousarray(chw))[None].float().div(255.0)
        x = F.interpolate((x - mean) / std, size=(528, 528), mode="bicubic", align_corners=False)
        CAP.clear()
        with torch.no_grad():
            outs = model._get_intermediate_layers_not_chunked(x, n=LAYERS)
            normed = model.norm(outs[-1])[0]
        pt = normed[1 + NREG:].numpy().astype(np.float64)                     # == the Tower's pt_raw
        cls = {li: CAP[li]["cls"] for li in LAYERS}
        errs = {li: CAP[li]["rel_err"] for li in LAYERS}
        assert max(errs.values()) < 1e-4, errs
        arr = {"crop518": np.ascontiguousarray(chw.transpose(1, 2, 0)), "jpeg": np.frombuffer(p["jpeg"], np.uint8)}
        rec = {"uid": p["uid"], "source": p["source"], "idx": n, "weights": wname,
               "attn_rel_err": {f"L{li+1}": float(e) for li, e in errs.items()}}
        for li in LAYERS:
            row = cls[li]                                                     # (16, 1094)
            arr[f"cls_L{li+1}"] = row[:, 1 + NREG:].reshape(16, G, G).numpy().astype(np.float16)
            rec[f"L{li+1}_cls_to_regs"] = float(row[:, 1:1 + NREG].sum(-1).mean())
            rec[f"L{li+1}_cls_to_regs_per_head"] = [round(float(v), 3) for v in row[:, 1:1 + NREG].sum(-1)]
            m = row[:, 1 + NREG:].mean(0).numpy()
            s = np.sort(m / m.sum())[::-1].cumsum()
            rec[f"L{li+1}_patches_for_half"] = int((s < 0.5).sum()) + 1
        m24 = cls[23][:, 1 + NREG:].mean(0).reshape(G, G).numpy().astype(np.float64)
        rng = np.random.default_rng(SEED + n)
        for keep in KEEPS:
            mask = keep_mass(m24, keep)
            parts, _ = parts_of(mask, m24)
            arr[f"hot{int(keep*100)}"] = mask
            rec[f"parts{int(keep*100)}"] = parts
        ctrl = []
        for q in rec["parts60"]:
            h, w = q["r1"] - q["r0"], q["c1"] - q["c0"]
            c0 = int(rng.integers(0, G - w))
            pr, pc = q["peak"][0], q["peak"][1] - q["c0"] + c0
            box = m24[q["r0"]:q["r1"] + 1, c0:c0 + w + 1]
            ctrl.append({"r0": q["r0"], "r1": q["r1"], "c0": c0, "c1": c0 + w, "peak": [pr, pc],
                         "n_tok": int(box.size), "mass": float(box.sum() / m24.sum())})
        rec["controls60"] = ctrl
        heads = []
        for h in range(16):
            mh = cls[23][h, 1 + NREG:].reshape(G, G).numpy().astype(np.float64)
            ph, _ = parts_of(keep_mass(mh, 0.6), mh)
            heads.append(dict(ph[0], head=h, n_parts=len(ph)))
        rec["head_parts60"] = heads
        u, groups = graph_maps(pt)
        arr["graph_u"], arr["graph_groups"] = u.astype(np.float32), groups
        rec["t_s"] = round(time.time() - t0, 2)
        np.savez_compressed(dst, **arr)
        json.dump(rec, open(dst.replace(".npz", ".json"), "w"), indent=1)
        log(f"maps {n:02d} {p['source']:<20} parts60={len(rec['parts60'])} cls->regs L24={rec['L24_cls_to_regs']:.2f} "
            f"err={max(errs.values()):.1e} {rec['t_s']}s")
    log("maps done")


# ----------------------------------------------------------------------------------------------------------------
# pass 2: SAM 3 outlines
def crop_geometry(w, h):
    """The stream's _decode: shortest edge -> 518 (bicubic), centre crop 518. Returns (scale_x, scale_y, dx, dy) so that
    orig = ((x518 + dx) / sx, (y518 + dy) / sy)."""
    sc = CROP / min(w, h)
    w2, h2 = max(int(round(w * sc)), CROP), max(int(round(h * sc)), CROP)
    return w2 / w, h2 / h, (w2 - CROP) // 2, (h2 - CROP) // 2


def to_disp(part, geo, k):
    sx, sy, dx, dy = geo
    x0, x1 = part["c0"] * CELL, (part["c1"] + 1) * CELL
    y0, y1 = part["r0"] * CELL, (part["r1"] + 1) * CELL
    px, py = (part["peak"][1] + 0.5) * CELL, (part["peak"][0] + 0.5) * CELL
    f = lambda x, s, d: (x + d) / s * k
    return ([f(x0, sx, dx), f(y0, sy, dy), f(x1, sx, dx), f(y1, sy, dy)], [f(px, sx, dx), f(py, sy, dy)])


def cmd_sam():
    import torch
    from PIL import Image
    from transformers import Sam3TrackerModel, Sam3TrackerProcessor
    torch.set_num_threads(THREADS)
    os.makedirs(os.path.join(OUT, "sam"), exist_ok=True)
    proc = Sam3TrackerProcessor.from_pretrained(SAM_ID)
    model = Sam3TrackerModel.from_pretrained(SAM_ID, torch_dtype=torch.float32).eval()
    for mp in sorted(glob.glob(os.path.join(OUT, "maps", "*.npz"))):
        dst = os.path.join(OUT, "sam", os.path.basename(mp))
        if os.path.exists(dst):
            continue
        t0 = time.time()
        z = np.load(mp)
        rec = json.load(open(mp.replace(".npz", ".json")))
        img = Image.open(io.BytesIO(z["jpeg"].tobytes())).convert("RGB")
        w, h = img.size
        k = min(1.0, DISP_MAX / max(w, h))
        disp = img.resize((int(round(w * k)), int(round(h * k))), Image.BICUBIC) if k < 1 else img
        geo = crop_geometry(w, h)
        sets = {"hot": rec["parts60"], "ctrl": rec["controls60"], "head": rec["head_parts60"]}
        prompts = [(s, i, *to_disp(q, geo, k)) for s in sets for i, q in enumerate(sets[s])]
        enc = proc(images=disp, return_tensors="pt")
        with torch.no_grad():
            emb = model.get_image_embeddings(enc["pixel_values"])
        t_enc = time.time() - t0
        best, iou_best = [], []
        for c0 in range(0, len(prompts), 32):                              # decode in chunks: bounded memory
            ch = prompts[c0:c0 + 32]
            pr = proc(original_sizes=enc["original_sizes"], input_boxes=[[p[2] for p in ch]],
                      input_points=[[[p[3]] for p in ch]], input_labels=[[[1]] * len(ch)], return_tensors="pt")
            with torch.no_grad():
                o = model(image_embeddings=emb, input_boxes=pr["input_boxes"], input_points=pr["input_points"],
                          input_labels=pr["input_labels"], multimask_output=True)
            ms = proc.post_process_masks(o.pred_masks.float(), enc["original_sizes"])[0]   # (K, 3, Hd, Wd)
            iou = o.iou_scores.float()[0]                                                   # (K, 3)
            for j in range(len(ch)):
                b = int(iou[j].argmax())
                best.append(ms[j, b].numpy().astype(bool))
                iou_best.append(float(iou[j, b]))
        out = {"disp": np.asarray(disp), "crop_box": np.array(to_disp({"r0": 0, "r1": G - 1, "c0": 0, "c1": G - 1,
                                                                       "peak": [0, 0]}, geo, k)[0], np.float32)}
        meta = []
        for (s, i, box, pt), mk, sc in zip(prompts, best, iou_best):
            bx = np.zeros(mk.shape, bool)
            x0, y0, x1, y1 = [int(round(v)) for v in box]
            bx[max(y0, 0):y1, max(x0, 0):x1] = True
            meta.append({"set": s, "i": i, "box": [round(v, 1) for v in box], "point": [round(v, 1) for v in pt],
                         "pred_iou": round(sc, 3), "area_frac": round(float(mk.mean()), 5),
                         "iou_with_box": round(float((mk & bx).sum() / max((mk | bx).sum(), 1)), 3)})
        out["masks"] = np.packbits(np.stack(best), axis=-1) if best else np.zeros((0,), np.uint8)
        out["mask_shape"] = np.array(best[0].shape if best else (0, 0))
        np.savez_compressed(dst, **out)
        json.dump({"uid": rec["uid"], "orig_size": [w, h], "disp_scale": k, "encode_s": round(t_enc, 2),
                   "total_s": round(time.time() - t0, 2), "prompts": meta}, open(dst.replace(".npz", ".json"), "w"),
                  indent=1)
        log(f"sam {os.path.basename(mp)} prompts={len(prompts)} encode={t_enc:.1f}s total={time.time()-t0:.1f}s")
    log("sam done")


# ----------------------------------------------------------------------------------------------------------------
# pass 3: panels, contact sheets, summary
def cmd_render():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    for d in ("panels", "sheets"):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    cmap_parts = plt.get_cmap("tab20")
    photos = sorted(glob.glob(os.path.join(OUT, "sam", "*.npz")))
    summ = []
    XY528 = (np.arange(528) + 0.5) * CROP / 528          # 528-grid pixel centres in 518-crop coordinates

    def load(n):
        z = np.load(os.path.join(OUT, "maps", f"{n}.npz"))
        rec = json.load(open(os.path.join(OUT, "maps", f"{n}.json")))
        s = np.load(os.path.join(OUT, "sam", f"{n}.npz"))
        sm = json.load(open(os.path.join(OUT, "sam", f"{n}.json")))
        shp = tuple(s["mask_shape"])
        masks = np.unpackbits(s["masks"], axis=-1)[..., :shp[1]].astype(bool) if len(sm["prompts"]) else []
        return z, rec, s["disp"], s["crop_box"], masks, sm

    def outline(ax, masks, meta, which, label=True):
        for mk, m in zip(masks, meta):
            if m["set"] != which:
                continue
            col = cmap_parts(m["i"] % 20)
            ax.contour(mk.astype(np.uint8), levels=[0.5], colors=[col], linewidths=1.2)
            ov = np.zeros(mk.shape + (4,))
            ov[mk] = (*col[:3], 0.28)
            ax.imshow(ov)
            if label:
                x, y = m["point"]
                ax.text(x, y, f"h{m['i']}" if which == "head" else str(m["i"]), color="white", fontsize=6,
                        ha="center", va="center", bbox=dict(boxstyle="round,pad=0.1", fc=col, ec="none", alpha=0.85))

    def crop_rect(ax, cb):
        ax.add_patch(Rectangle((cb[0], cb[1]), cb[2] - cb[0], cb[3] - cb[1], fill=False, ls="--", lw=1, ec="yellow"))

    names = [os.path.basename(sp)[:2] for sp in photos]
    for n in names:
        z, rec, disp, cb, masks, sm = load(n)
        fig = plt.figure(figsize=(18, 13.5))
        gs = fig.add_gridspec(4, 8, height_ratios=[1.15, 0.55, 0.55, 1.6], hspace=0.28, wspace=0.08)
        ax = fig.add_subplot(gs[0, 0:2])
        ax.imshow(z["crop518"])
        ax.contour(XY528, XY528, np.kron(z["hot60"].astype(np.uint8), np.ones((16, 16), np.uint8)), levels=[0.5],
                   colors="cyan", linewidths=0.8)
        ax.set_title("what the model sees (518 crop)\ncyan = patches holding 60% of last-layer attention", fontsize=8)
        for j, li in enumerate(LAYERS):
            ax = fig.add_subplot(gs[0, 2 + j])
            ax.imshow(z[f"cls_L{li+1}"].astype(np.float32).mean(0), cmap="magma")
            ax.set_title(f"attention, layer {li+1}\nhalf on {rec[f'L{li+1}_patches_for_half']} patches",
                         fontsize=8)
        ax = fig.add_subplot(gs[0, 5])
        ax.imshow(z["graph_u"], cmap="coolwarm")
        ax.set_title("patch graph: main split\n(how it groups the photo)", fontsize=8)
        ax = fig.add_subplot(gs[0, 6])
        ax.imshow(z["graph_groups"], cmap="tab10", vmin=0, vmax=9)
        ax.set_title("patch graph: nested groups\n(3 levels of splits)", fontsize=8)
        ax = fig.add_subplot(gs[0, 7])
        ax.axis("off")
        p60 = rec["parts60"]
        txt = (f"{rec['source']}\n{rec['uid'][:28]}\n\nattention on the 4 memory\ntokens (not the image),\nlayer 24: "
               f"{rec['L24_cls_to_regs']:.0%}\n\nhot parts at 50/60/70%: {len(rec['parts50'])}/{len(p60)}/"
               f"{len(rec['parts70'])}\nsingle-patch parts at 60%: {sum(q['n_tok'] == 1 for q in p60)}\n"
               f"parts touching the frame edge: {sum(q['edge'] for q in p60)}")
        ax.text(0, 1, txt, va="top", fontsize=7.5, family="monospace")
        for h in range(16):
            ax = fig.add_subplot(gs[1 + h // 8, h % 8])
            ax.imshow(z["cls_L24"][h].astype(np.float32), cmap="magma")
            q = rec["head_parts60"][h]
            ax.add_patch(Rectangle((q["c0"] - 0.5, q["r0"] - 0.5), q["c1"] - q["c0"] + 1, q["r1"] - q["r0"] + 1,
                                   fill=False, ec="cyan", lw=0.8))
            ax.set_title(f"head {h}  (memory {rec['L24_cls_to_regs_per_head'][h]:.0%})", fontsize=7)
        titles = [("hot", "SAM outlines at the model's hot spots\n(numbered by attention share)"),
                  ("ctrl", "SAM outlines at random spots\n(same heights and sizes: the control)"),
                  ("head", "SAM outline at each head's main spot\n(h0-h15)")]
        bottom = gs[3, :].subgridspec(1, 3, wspace=0.06)
        for j, (which, t) in enumerate(titles):
            ax = fig.add_subplot(bottom[0, j])
            ax.imshow(disp)
            if len(masks):
                outline(ax, masks, sm["prompts"], which)
            crop_rect(ax, cb)
            ax.set_title(t + "\nyellow dashes = the part the model sees", fontsize=8)
        for a in fig.axes:
            a.set_xticks([])
            a.set_yticks([])
        fig.suptitle(f"#{n}  what the frozen DINOv3 ViT-L looks at, and what SAM 3 outlines there (no atoms, no text)",
                     fontsize=11)
        fig.savefig(os.path.join(OUT, "panels", f"{n}_{rec['source']}.png"), dpi=80, bbox_inches="tight")
        plt.close(fig)
        hot = [m for m in sm["prompts"] if m["set"] == "hot"]
        ctl = [m for m in sm["prompts"] if m["set"] == "ctrl"]
        summ.append({"n": n, "uid": rec["uid"], "source": rec["source"], "cls_to_regs_L24": rec["L24_cls_to_regs"],
                     "patches_for_half_L12_L18_L24": [rec[f"L{li+1}_patches_for_half"] for li in LAYERS],
                     "parts_50_60_70": [len(rec["parts50"]), len(p60), len(rec["parts70"])],
                     "single_patch_parts60": sum(q["n_tok"] == 1 for q in p60),
                     "edge_parts60": sum(q["edge"] for q in p60),
                     "sam_pred_iou_hot_median": float(np.median([m["pred_iou"] for m in hot])) if hot else None,
                     "sam_pred_iou_ctrl_median": float(np.median([m["pred_iou"] for m in ctl])) if ctl else None,
                     "sam_area_hot_median": float(np.median([m["area_frac"] for m in hot])) if hot else None,
                     "sam_area_ctrl_median": float(np.median([m["area_frac"] for m in ctl])) if ctl else None,
                     "maps_s": rec["t_s"], "sam_s": sm["total_s"]})
    # contact sheets, 8 photos each: photo+crop | layer-24 attention | hot outlines | control outlines
    for si in range(0, len(names), 8):
        rows = names[si:si + 8]
        fig, axs = plt.subplots(len(rows), 4, figsize=(14, 3.3 * len(rows)), squeeze=False)
        for r, n in enumerate(rows):
            z, rec, disp, cb, masks, sm = load(n)
            axs[r, 0].imshow(disp)
            crop_rect(axs[r, 0], cb)
            axs[r, 0].set_title(f"#{n} {rec['source']}", fontsize=8)
            axs[r, 1].imshow(z["cls_L24"].astype(np.float32).mean(0), cmap="magma")
            axs[r, 1].set_title(f"attention L24 (memory tokens {rec['L24_cls_to_regs']:.0%})", fontsize=8)
            for c, which, t in ((2, "hot", "outlines at hot spots"), (3, "ctrl", "outlines at random spots")):
                axs[r, c].imshow(disp)
                if len(masks):
                    outline(axs[r, c], masks, sm["prompts"], which, label=False)
                axs[r, c].set_title(t, fontsize=8)
        for a in axs.ravel():
            a.set_xticks([])
            a.set_yticks([])
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "sheets", f"sheet_{si // 8 + 1}.png"), dpi=70)
        plt.close(fig)
    agg = {k: float(np.median([s[k] for s in summ if s[k] is not None]))
           for k in ("cls_to_regs_L24", "single_patch_parts60", "edge_parts60", "sam_pred_iou_hot_median",
                     "sam_pred_iou_ctrl_median", "sam_area_hot_median", "sam_area_ctrl_median", "maps_s", "sam_s")}
    agg["parts60_median"] = float(np.median([s["parts_50_60_70"][1] for s in summ]))
    json.dump({"n_photos": len(summ), "median": agg, "photos": summ}, open(os.path.join(OUT, "summary.json"), "w"),
              indent=1)
    log(f"render done: {len(summ)} panels; medians {json.dumps(agg)}")


# ----------------------------------------------------------------------------------------------------------------
# second look (user "yes", 2026-09-21): clicks only. The first look gave SAM a box the size of each hot spot, which
# forced patch-sized outlines. Here SAM gets ONE positive click per spot (the part's attention peak; the random spot's
# shifted peak; each head's main-spot peak), no box and no text, and all three of its nested outlines are kept, sorted
# by area (part / object / whole). SAM's own preferred outline (highest predicted IoU) is recorded, not imposed.
def cmd_sam_points():
    import torch
    from PIL import Image
    from transformers import Sam3TrackerModel, Sam3TrackerProcessor
    torch.set_num_threads(THREADS)
    os.makedirs(os.path.join(OUT, "sam_points"), exist_ok=True)
    proc = Sam3TrackerProcessor.from_pretrained(SAM_ID)
    model = Sam3TrackerModel.from_pretrained(SAM_ID, torch_dtype=torch.float32).eval()
    for mp in sorted(glob.glob(os.path.join(OUT, "maps", "*.npz"))):
        dst = os.path.join(OUT, "sam_points", os.path.basename(mp))
        if os.path.exists(dst):
            continue
        t0 = time.time()
        z = np.load(mp)
        rec = json.load(open(mp.replace(".npz", ".json")))
        img = Image.open(io.BytesIO(z["jpeg"].tobytes())).convert("RGB")
        w, h = img.size
        k = min(1.0, DISP_MAX / max(w, h))
        disp = img.resize((int(round(w * k)), int(round(h * k))), Image.BICUBIC) if k < 1 else img
        geo = crop_geometry(w, h)
        sets = {"hot": rec["parts60"], "ctrl": rec["controls60"], "head": rec["head_parts60"]}
        prompts = [(s, i, to_disp(q, geo, k)[1], q["peak"]) for s in sets for i, q in enumerate(sets[s])]
        enc = proc(images=disp, return_tensors="pt")
        with torch.no_grad():
            emb = model.get_image_embeddings(enc["pixel_values"])
        t_enc = time.time() - t0
        levels, meta = [], []
        for c0 in range(0, len(prompts), 32):
            ch = prompts[c0:c0 + 32]
            pr = proc(original_sizes=enc["original_sizes"], input_points=[[[p[2]] for p in ch]],
                      input_labels=[[[1]] * len(ch)], return_tensors="pt")
            with torch.no_grad():
                o = model(image_embeddings=emb, input_points=pr["input_points"], input_labels=pr["input_labels"],
                          multimask_output=True)
            ms = proc.post_process_masks(o.pred_masks.float(), enc["original_sizes"])[0].numpy().astype(bool)
            iou = o.iou_scores.float()[0].numpy()
            for j, (s, i, pt, peak) in enumerate(ch):
                area = ms[j].reshape(3, -1).mean(1)
                order = np.argsort(area, kind="stable")                  # part / object / whole
                levels.append(ms[j][order])
                meta.append({"set": s, "i": i, "point": [round(v, 1) for v in pt],
                             "edge_click": bool(min(peak) == 0 or max(peak) == G - 1),
                             "area_frac": [round(float(area[o_]), 5) for o_ in order],
                             "pred_iou": [round(float(iou[j, o_]), 3) for o_ in order],
                             "sam_pick": int(np.where(order == int(iou[j].argmax()))[0][0])})
        L = np.stack(levels) if levels else np.zeros((0, 3, 1, 1), bool)            # (K, 3, Hd, Wd)
        # distinct objects per set at SAM's own pick: greedy grouping of outlines overlapping >= 0.9 (a count, no filter)
        distinct, cover = {}, {}
        for s in sets:
            idx = [n for n, m in enumerate(meta) if m["set"] == s]
            reps = []
            for n in idx:
                mk = L[n, meta[n]["sam_pick"]]
                if not any((mk & r).sum() / max((mk | r).sum(), 1) >= 0.9 for r in reps):
                    reps.append(mk)
            distinct[s] = len(reps)
            cover[s] = round(float(np.any(np.stack(reps), 0).mean()), 4) if reps else 0.0
        np.savez_compressed(dst, disp=np.asarray(disp), masks=np.packbits(L, axis=-1), mask_shape=np.array(L.shape),
                            crop_box=np.array(to_disp({"r0": 0, "r1": G - 1, "c0": 0, "c1": G - 1, "peak": [0, 0]},
                                                      geo, k)[0], np.float32))
        json.dump({"uid": rec["uid"], "encode_s": round(t_enc, 2), "total_s": round(time.time() - t0, 2),
                   "distinct_at_sam_pick": distinct, "coverage_at_sam_pick": cover, "prompts": meta},
                  open(dst.replace(".npz", ".json"), "w"), indent=1)
        log(f"sam_points {os.path.basename(mp)} clicks={len(prompts)} distinct={distinct} {time.time()-t0:.1f}s")
    log("sam_points done")


def cmd_render_points():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    for d in ("panels_points", "sheets_points"):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    cm = plt.get_cmap("tab20")
    names = [os.path.basename(p)[:2] for p in sorted(glob.glob(os.path.join(OUT, "sam_points", "*.npz")))]
    SETS = [("hot", "clicks at the model's hot spots"), ("ctrl", "clicks at random spots, same heights (control)"),
            ("head", "clicks at each head's main spot")]
    LEVELS = ["smallest outline (part)", "middle outline", "largest outline (whole)"]

    def load(n):
        z = np.load(os.path.join(OUT, "maps", f"{n}.npz"))
        rec = json.load(open(os.path.join(OUT, "maps", f"{n}.json")))
        s = np.load(os.path.join(OUT, "sam_points", f"{n}.npz"))
        sm = json.load(open(os.path.join(OUT, "sam_points", f"{n}.json")))
        K, _, H, W = s["mask_shape"]
        L = np.unpackbits(s["masks"], axis=-1)[..., :W].astype(bool).reshape(K, 3, H, W)
        return z, rec, s["disp"], s["crop_box"], L, sm

    def draw(ax, disp, L, meta, which, level, cb, marks=True):
        ax.imshow(disp)
        for n, m in enumerate(meta):
            if m["set"] != which:
                continue
            lv = m["sam_pick"] if level == "pick" else level
            mk = L[n, lv]
            col = cm(m["i"] % 20)
            ov = np.zeros(mk.shape + (4,))
            ov[mk] = (*col[:3], 0.25)
            ax.imshow(ov)
            ax.contour(mk.astype(np.uint8), levels=[0.5], colors=[col], linewidths=1.0)
            if marks:
                ax.plot(*m["point"], marker="o", ms=3.5, mfc=col, mec="white", mew=0.6)
        ax.add_patch(Rectangle((cb[0], cb[1]), cb[2] - cb[0], cb[3] - cb[1], fill=False, ls="--", lw=1, ec="yellow"))
        ax.set_xlim(-0.5, disp.shape[1] - 0.5)
        ax.set_ylim(disp.shape[0] - 0.5, -0.5)

    summ = []
    for n in names:
        z, rec, disp, cb, L, sm = load(n)
        meta = sm["prompts"]
        fig = plt.figure(figsize=(18, 21))
        gs = fig.add_gridspec(4, 3, height_ratios=[1, 1, 1, 1], hspace=0.22, wspace=0.05)
        top = gs[0, :].subgridspec(1, 3, wspace=0.05)
        ax = fig.add_subplot(top[0, 0])
        ax.imshow(disp)
        for m in meta:
            mk = {"hot": ("o", "cyan"), "ctrl": ("x", "white"), "head": ("+", "magenta")}[m["set"]]
            ax.plot(*m["point"], marker=mk[0], ms=5, color=mk[1], mew=1.2, ls="none")
        ax.add_patch(Rectangle((cb[0], cb[1]), cb[2] - cb[0], cb[3] - cb[1], fill=False, ls="--", lw=1, ec="yellow"))
        ax.set_xlim(-0.5, disp.shape[1] - 0.5)
        ax.set_ylim(disp.shape[0] - 0.5, -0.5)
        ax.set_title("clicks: cyan o = hot spots, white x = random (control), magenta + = heads\n"
                     "yellow dashes = the part the model sees", fontsize=8)
        ax = fig.add_subplot(top[0, 1])
        ax.imshow(z["cls_L24"].astype(np.float32).mean(0), cmap="magma")
        ax.set_title(f"attention, layer 24 (half on {rec['L24_patches_for_half']} patches;\n"
                     f"{rec['L24_cls_to_regs']:.0%} goes to the 4 memory tokens)", fontsize=8)
        ax = fig.add_subplot(top[0, 2])
        ax.axis("off")
        pick = {s: np.bincount([m["sam_pick"] for m in meta if m["set"] == s], minlength=3).tolist() for s, _ in SETS}
        edge = sum(m["edge_click"] for m in meta if m["set"] == "hot")
        txt = (f"#{n}  {rec['source']}\n{rec['uid'][:30]}\n\n"
               f"clicks  hot / random / heads: {sum(m['set']=='hot' for m in meta)} / "
               f"{sum(m['set']=='ctrl' for m in meta)} / 16\n"
               f"distinct outlines (SAM's pick):\n  hot {sm['distinct_at_sam_pick']['hot']}, random "
               f"{sm['distinct_at_sam_pick']['ctrl']}, heads {sm['distinct_at_sam_pick']['head']}\n"
               f"photo covered (SAM's pick):\n  hot {sm['coverage_at_sam_pick']['hot']:.0%}, random "
               f"{sm['coverage_at_sam_pick']['ctrl']:.0%}, heads {sm['coverage_at_sam_pick']['head']:.0%}\n"
               f"SAM's pick, part/middle/whole:\n  hot {pick['hot']}\n  random {pick['ctrl']}\n  heads {pick['head']}\n"
               f"hot clicks on the frame edge: {edge}")
        ax.text(0, 1, txt, va="top", fontsize=8, family="monospace")
        for r, (which, t) in enumerate(SETS):
            for lv in range(3):
                ax = fig.add_subplot(gs[1 + r, lv])
                draw(ax, disp, L, meta, which, lv, cb, marks=(lv == 0))
                ax.set_title(f"{t}: {LEVELS[lv]}", fontsize=8)
        for a in fig.axes:
            a.set_xticks([])
            a.set_yticks([])
        fig.suptitle(f"#{n}  second look: SAM 3 given only a click at each spot (no box, no text), all three outlines",
                     fontsize=11)
        fig.savefig(os.path.join(OUT, "panels_points", f"{n}_{rec['source']}.png"), dpi=70, bbox_inches="tight")
        plt.close(fig)
        hot = [m for m in meta if m["set"] == "hot"]
        ctl = [m for m in meta if m["set"] == "ctrl"]
        summ.append({"n": n, "uid": rec["uid"], "source": rec["source"],
                     "distinct": sm["distinct_at_sam_pick"], "coverage": sm["coverage_at_sam_pick"],
                     "sam_pick_counts": pick, "hot_edge_clicks": edge,
                     "hot_pick_area_median": float(np.median([m["area_frac"][m["sam_pick"]] for m in hot])),
                     "ctrl_pick_area_median": float(np.median([m["area_frac"][m["sam_pick"]] for m in ctl])),
                     "hot_pick_iou_median": float(np.median([m["pred_iou"][m["sam_pick"]] for m in hot])),
                     "ctrl_pick_iou_median": float(np.median([m["pred_iou"][m["sam_pick"]] for m in ctl]))})
    for si in range(0, len(names), 8):
        rows = names[si:si + 8]
        fig, axs = plt.subplots(len(rows), 5, figsize=(19, 3.3 * len(rows)), squeeze=False)
        for r, n in enumerate(rows):
            z, rec, disp, cb, L, sm = load(n)
            axs[r, 0].imshow(disp)
            axs[r, 0].add_patch(Rectangle((cb[0], cb[1]), cb[2] - cb[0], cb[3] - cb[1], fill=False, ls="--", lw=1,
                                          ec="yellow"))
            axs[r, 0].set_title(f"#{n} {rec['source']}", fontsize=8)
            axs[r, 1].imshow(z["cls_L24"].astype(np.float32).mean(0), cmap="magma")
            axs[r, 1].set_title("attention, layer 24", fontsize=8)
            for c, (which, t) in enumerate(SETS):
                draw(axs[r, 2 + c], disp, L, sm["prompts"], which, "pick", cb)
                axs[r, 2 + c].set_title(f"{t}\n(SAM's preferred outline; {sm['distinct_at_sam_pick'][which]} distinct)",
                                        fontsize=7.5)
        for a in axs.ravel():
            a.set_xticks([])
            a.set_yticks([])
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "sheets_points", f"sheet_{si // 8 + 1}.png"), dpi=65)
        plt.close(fig)
    med = lambda f: float(np.median([f(s) for s in summ]))
    agg = {f"distinct_{s}": med(lambda x, s=s: x["distinct"][s]) for s in ("hot", "ctrl", "head")}
    agg.update({f"coverage_{s}": med(lambda x, s=s: x["coverage"][s]) for s in ("hot", "ctrl", "head")})
    agg.update({k: med(lambda x, k=k: x[k]) for k in ("hot_pick_area_median", "ctrl_pick_area_median",
                                                      "hot_pick_iou_median", "ctrl_pick_iou_median", "hot_edge_clicks")})
    agg["sam_pick_share_hot"] = (np.sum([s["sam_pick_counts"]["hot"] for s in summ], 0) /
                                 max(1, np.sum([s["sam_pick_counts"]["hot"] for s in summ]))).round(3).tolist()
    json.dump({"n_photos": len(summ), "median": agg, "photos": summ},
              open(os.path.join(OUT, "summary_points.json"), "w"), indent=1)
    log(f"render_points done: {len(summ)} panels; medians {json.dumps(agg)}")


if __name__ == "__main__":
    {"maps": cmd_maps, "sam": cmd_sam, "render": cmd_render, "sam_points": cmd_sam_points,
     "render_points": cmd_render_points}[sys.argv[1]]()
