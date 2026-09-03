#!/usr/bin/env python3
"""Build the texture-only descriptor v_texture (+ a non-texture control) for a sample of
texture-covered street frames — STRICT crop-and-re-embed (texture_channel_design.md, Variant S).

Per frame: resolve the source JPEG from the WebDataset .tar shards (the CORRECTED
embedding_file->tar + sample_key + image_type path, NOT image_id), semantic-segment with a
Mapillary-Vistas Mask2Former, then:
  - v_texture     = DINOv3-7B @518 embedding of the texture crop (texture bbox, non-texture pixels grayed) —
                  the model only ever sees texture pixels => cannot cheat on skyline/elevation;
  - non_texture_ctrl = DINOv3-7B @518 embedding of the scene with texture grayed out (the control:
                  if this predicts the composition within band, the "texture" signal is scene leakage);
  - texture_fraction scalar.
Same DINOv3 load/transform as the teacher (texture_encoder), except the crop is padded to square
before the 518 resize so an elongated texture bbox keeps its long axis (on the teacher's tight
close-ups the pad is ~a no-op, so v_texture and the prototypes stay comparable).

Output (outputs/flora_vflora/): v_flora.npy (N,4096 f16) + v_flora_gi.npy + nonveg.npy + veg_fraction.npy.
Feed to the pre-registered acceptance test:
  python -m bidirectional_model.eval_texture_within_band --descriptor outputs/flora_vflora/v_flora.npy \
         --descriptor-gi outputs/flora_vflora/v_flora_gi.npy --tag vtexture

Modes:  --plan  (CPU: sample + resolve + per-band reachability, NO GPU/extraction)
        --smoke (GPU: a few reachable frames end-to-end, to validate before the full run)
        (default) full run — resumable + crash-safe (chunked memmap checkpoint, pid-guarded signal flush).
NON-DESTRUCTIVE: tars opened read-only; only writes under outputs/flora_vflora/.
"""
import os, sys, glob, json, time, signal, argparse
import numpy as np
import pandas as pd
from bidirectional_model import eval_texture_arch_gate as G

OUTDIR = f"{G.GP}/outputs/flora_vflora"
MAN = f"{G.GP}/outputs/manifest.parquet"
SEG_MODEL = "facebook/mask2former-swin-large-mapillary-vistas-semantic"
W7B = ["/home/jubooz/landscape_signatures/models/weights/dinov3_vit7b16_pretrain_lvd1689m-a955f4ea.pth",
       "/home/jubooz/landscape_signatures/baukultur_vpr/models/weights/dinov3_vit7b16_pretrain_lvd1689m-a955f4ea.pth"]
TARGET = 518
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
GRAY = tuple(int(round(m * 255)) for m in MEAN)   # neutral fill for masked-out pixels
DRIVES = [  # same as extract_archetype_images
    "/media/jubooz/External_2/finished_shards", "/media/jubooz/DISK_1/shards",
    "/media/jubooz/DISK_1/landscape_signatures/baukultur_vpr/data/finished_shards",
    "/media/jubooz/External_1/Shards", "/media/jubooz/EXTERNAL_3"]
BAND_EDGES = [200, 400, 600, 800, 1000, 1200, 1500, 2000]
# output artifacts + resumable checkpoint
OUT_VF, OUT_NV = f"{OUTDIR}/v_flora.npy", f"{OUTDIR}/nonveg.npy"
OUT_GI, OUT_FR = f"{OUTDIR}/v_flora_gi.npy", f"{OUTDIR}/veg_fraction.npy"
CK_VF, CK_NV = f"{OUTDIR}/_vf.partial.npy", f"{OUTDIR}/_nv.partial.npy"
CK_FR, CK_DONE, CK_ORDER = f"{OUTDIR}/_fr.npy", f"{OUTDIR}/_done.npy", f"{OUTDIR}/_order.parquet"
CKPT_EVERY = 8   # flush every N chunks


def log(m):
    print(f"[vtexture] {m}", flush=True)


def index_drives():
    idx = {}
    for d in DRIVES:
        if os.path.isdir(d):
            for t in glob.glob(os.path.join(d, "*.tar")):
                idx[os.path.basename(t)] = t
    return idx


def build_candidates(target_per_band, seed):
    """Texture-covered frames -> resolve to (tar, sample_key, image_type) -> keep reachable -> per-band
    stratified subsample to target_per_band. Returns a DataFrame with everything needed to extract."""
    d, targets, _ = G.support_texture(f"{G.GP}/outputs")
    axiscols = [c for c, _ in targets]
    man = pd.read_parquet(MAN, columns=["embedding_file", "sample_key", "image_type"]).iloc[d.global_index.values]
    d = d.reset_index(drop=True)
    d["tar"] = np.where(man.embedding_file.str.endswith(".pt").values,
                        man.embedding_file.str[:-3].values + ".tar", None)
    d["sample_key"] = man.sample_key.values
    d["image_type"] = np.where(man.image_type.isna().values, "img1", man.image_type.values)
    d["band"] = pd.cut(d.elevation_m, BAND_EDGES, right=False).astype(str)  # str: parquet-safe
    idx = index_drives()
    d["reachable"] = d.tar.map(lambda t: isinstance(t, str) and t in idx) & d.sample_key.notna()
    log(f"texture support {len(d):,}; reachable now {int(d.reachable.sum()):,} "
        f"({d.reachable.mean():.1%}); tars mounted {len(idx)}")
    reach = d[d.reachable & (d.band != "nan")]   # "nan" = elevation outside BAND_EDGES
    picks = []
    rng = np.random.default_rng(seed)
    for b, g in reach.groupby("band", observed=True):
        sel = G.stratified_subsample(g, target_per_band, 5, seed)
        picks.append(sel)
        log(f"  band {b}: reachable {len(g):,} -> selected {len(sel):,}")
    cand = pd.concat(picks).reset_index(drop=True) if picks else reach.head(0)
    return cand, axiscols, idx


# ---------- resumable checkpoint (multi-array; mirrors the audited texture_encoder pattern) ----------
def _save_atomic(path, arr):
    tmp = f"{path}.tmp.{os.getpid()}.npy"
    with open(tmp, "wb") as f:
        np.save(f, arr); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def _ckpt_init(cand):
    from numpy.lib.format import open_memmap
    n = len(cand)
    gi = cand.global_index.values.astype(np.int64)
    if all(os.path.exists(p) for p in (CK_VF, CK_NV, CK_FR, CK_DONE, CK_ORDER)):
        try:
            prev = pd.read_parquet(CK_ORDER)["global_index"].to_numpy()
            done = np.load(CK_DONE).astype(np.int8)
            if len(prev) == n and np.array_equal(prev, gi):
                VF = open_memmap(CK_VF, mode="r+"); NV = open_memmap(CK_NV, mode="r+")
                FR = np.load(CK_FR)
                if VF.shape == (n, 4096):
                    log(f"resume: {int((done != 0).sum()):,}/{n:,} already done")
                    return VF, NV, FR, done, True
            log("checkpoint mismatch — starting fresh")
        except Exception as e:
            log(f"checkpoint unreadable ({e}) — fresh")
    VF = open_memmap(CK_VF, mode="w+", dtype=np.float16, shape=(n, 4096))
    NV = open_memmap(CK_NV, mode="w+", dtype=np.float16, shape=(n, 4096))
    FR = np.zeros(n, np.float32); done = np.zeros(n, np.int8)
    pd.DataFrame({"global_index": gi}).to_parquet(CK_ORDER, index=False)
    _save_atomic(CK_DONE, done); _save_atomic(CK_FR, FR)
    return VF, NV, FR, done, False


def _ckpt_flush(VF, NV, FR, done):
    VF.flush(); NV.flush(); _save_atomic(CK_FR, FR); _save_atomic(CK_DONE, done)


def _ckpt_finalize(cand, VF, NV, FR, done):
    keep = done == 1   # 1=ok (texture crop embedded), 2=no-texture/failed -> dropped from the descriptor
    if int(keep.sum()) < max(1, len(done) // 100):
        # A run that embedded almost nothing must NOT finalize: it would write
        # garbage outputs, delete the resume checkpoint, and make the next
        # launch "up-to-date"-skip (bit the 2026-07-06 OOM-cascade lane).
        raise RuntimeError(
            f"[vtexture] only {int(keep.sum())}/{len(done)} frames embedded — refusing to "
            "finalize; checkpoint kept for resume (investigate the failure first)"
        )
    gi = cand.global_index.values.astype(np.int64)
    np.save(OUT_VF, np.array(VF[keep])); np.save(OUT_NV, np.array(NV[keep]))
    np.save(OUT_GI, gi[keep]); np.save(OUT_FR, FR[keep])
    log(f"finalized {int(keep.sum()):,} texture-bearing frames -> {OUT_VF} (+non_texture, gi, texture_fraction); "
        f"dropped {int((done == 2).sum()):,} low/no/sparse-texture")
    del VF, NV
    for p in (CK_VF, CK_NV, CK_FR, CK_DONE, CK_ORDER):
        try: os.remove(p)
        except FileNotFoundError: pass


# ---------- GPU: segmentation + crop + dual embed ----------
def _texture_class_ids(seg_cfg, extra_terrain):
    ids = [i for i, lab in seg_cfg.id2label.items() if "vegetation" in lab.lower()]
    if extra_terrain:
        ids += [i for i, lab in seg_cfg.id2label.items()
                if any(k in lab.lower() for k in ("terrain",))]
    return set(int(i) for i in ids)


def _pad_square(im, fill):
    """Pad a PIL image to square with `fill` so a subsequent Resize keeps the WHOLE crop —
    an elongated texture bbox would otherwise lose its long axis to CenterCrop."""
    from PIL import Image
    w, h = im.size
    if w == h:
        return im
    s = max(w, h)
    canvas = Image.new("RGB", (s, s), fill)
    canvas.paste(im, ((s - w) // 2, (s - h) // 2))
    return canvas


def _crops(pil, segmap, texture_ids, min_frac, min_bbox_frac):
    """Return (texture_crop_or_None, non_texture_crop, texture_fraction, bbox_density). texture_crop: texture bbox with
    non-texture grayed; non_texture_crop: full frame with texture grayed. texture_crop is None when there is too
    little texture in the frame (< min_frac) OR the bbox is too sparse (< min_bbox_frac, i.e. the
    crop would be mostly gray and embed to a degenerate vector)."""
    from PIL import Image
    import numpy as _np
    arr = _np.asarray(pil.convert("RGB"))
    seg = _np.asarray(segmap)
    texture = _np.isin(seg, list(texture_ids))
    frac = float(texture.mean())
    non_texture_im = arr.copy(); non_texture_im[texture] = GRAY            # scene minus texture (control)
    non_texture = Image.fromarray(non_texture_im)
    if frac < min_frac:
        return None, non_texture, frac, 0.0
    ys, xs = _np.where(texture)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    cmask = texture[y0:y1, x0:x1]
    bbox_density = float(cmask.mean())                       # texture share WITHIN the bbox
    if bbox_density < min_bbox_frac:                         # scattered texture -> mostly-gray crop, reject
        return None, non_texture, frac, bbox_density
    crop = arr[y0:y1, x0:x1].copy()
    crop[~cmask] = GRAY                                       # only texture pixels survive
    return Image.fromarray(crop), non_texture, frac, bbox_density


def run(cand, idx, args):
    import torch, torch.nn.functional as Fn
    from PIL import Image
    from torchvision.transforms import v2 as T
    from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
    import tarfile, io
    if not torch.cuda.is_available():
        sys.exit("[vtexture] needs GPU")
    wp = next((p for p in W7B if os.path.exists(p)), None) or sys.exit("[vtexture] DINOv3 weights missing")
    if os.path.exists(OUT_VF) and not os.path.exists(CK_DONE):
        log(f"up-to-date ({OUT_VF}) — skip"); return

    norm = T.Normalize(mean=MEAN, std=STD)
    def tf(img):
        # pad to square FIRST so the whole (possibly elongated) texture crop survives; on a square
        # input the CenterCrop below is a no-op, so this == Resize-to-518^2 while keeping the
        # teacher's Resize+CenterCrop form (texture_encoder). Gray pad -> ~0 after Normalize.
        img = _pad_square(img.convert("RGB"), GRAY)
        t = T.ToImage()(img); t = T.ToDtype(torch.float32, scale=True)(t)
        t = T.Resize(TARGET, interpolation=T.InterpolationMode.BICUBIC, antialias=True)(t)
        return norm(T.CenterCrop(TARGET)(t))

    log(f"loading segmenter {SEG_MODEL} + DINOv3-7B ...")
    proc = AutoImageProcessor.from_pretrained(SEG_MODEL)
    # Bound the segmenter input: pano sources (apple-recovery etc.) are 1000s of
    # px and unbounded swin-large activations OOM'd next to the resident
    # DINOv3-7B (2026-07-06 lane: 5.2-6.6 GiB allocs -> OOM cascade -> dead CUDA
    # context). The semantic map is interpolated back to the ORIGINAL image size
    # via target_sizes, so the masks stay full-resolution.
    proc.size = {"shortest_edge": 512, "longest_edge": 1024}
    seg = Mask2FormerForUniversalSegmentation.from_pretrained(SEG_MODEL).to("cuda").eval()
    texture_ids = _texture_class_ids(seg.config, extra_terrain=not args.no_terrain)
    log(f"texture class ids: {sorted(texture_ids)} -> "
        + ", ".join(seg.config.id2label[i] for i in sorted(texture_ids)))
    dino = torch.hub.load("facebookresearch/dinov3", "dinov3_vit7b16", pretrained=False)
    dino.load_state_dict(torch.load(wp, map_location="cpu", weights_only=True))
    dino = dino.to(dtype=torch.bfloat16, device="cuda").eval()

    VF, NV, FR, done, _ = _ckpt_init(cand)
    n = len(cand)
    main_pid = os.getpid()
    def _on_sig(signum, frame):
        if os.getpid() != main_pid: os._exit(0)
        signal.signal(signal.SIGTERM, signal.SIG_IGN); signal.signal(signal.SIGINT, signal.SIG_IGN)
        try: _ckpt_flush(VF, NV, FR, done)
        finally:
            log(f"signal {signum}: checkpoint saved ({int((done != 0).sum()):,}/{n}); exit"); os._exit(128 + signum)
    signal.signal(signal.SIGTERM, _on_sig); signal.signal(signal.SIGINT, _on_sig)

    def embed_batch(pils):
        x = torch.stack([tf(p) for p in pils]).to("cuda", dtype=torch.bfloat16)
        with torch.inference_mode():
            return Fn.normalize(dino(x), p=2, dim=-1).float().cpu().numpy().astype(np.float16)

    pending = np.where(done == 0)[0]
    cand = cand.reset_index(drop=True)
    by_tar = cand.iloc[pending].groupby("tar")
    t0, seen, chunks, n_sparse = time.time(), 0, 0, 0
    inflight: list[int] = []  # rows being processed when a CUDA fault lands
    for tar, grp in by_tar:
        if tar not in idx:
            continue
        rows = list(grp.itertuples())
        try:
            with tarfile.open(idx[tar], "r") as tfh:
                members = {}
                for m in tfh.getmembers():
                    bn = os.path.basename(m.name)
                    if "." in bn:
                        st, su = bn.split(".", 1); members.setdefault(st, {})[su] = m
                for i in range(0, len(rows), args.batch):
                    chunk = rows[i:i + args.batch]
                    imgs, ridx = [], []
                    for r in chunk:
                        mem = members.get(r.sample_key)
                        key = f"{r.image_type}.jpg"
                        m = (mem or {}).get(key) or (mem or {}).get("img1.jpg")
                        if m is None:
                            done[r.Index] = 2; continue
                        try:
                            imgs.append(Image.open(io.BytesIO(tfh.extractfile(m).read())).convert("RGB"))
                            ridx.append(r.Index)
                        except Exception:
                            done[r.Index] = 2
                    if not imgs:
                        continue
                    inflight = list(ridx)
                    # Segment in SUB-batches: even size-capped, a full DINO-batch
                    # of panos through swin-large is a multi-GiB activation spike.
                    with torch.inference_mode():
                        segmaps = []
                        for s0 in range(0, len(imgs), args.seg_batch):
                            sub = imgs[s0:s0 + args.seg_batch]
                            si = proc(images=sub, return_tensors="pt").to("cuda")
                            so = seg(**si)
                            segmaps += proc.post_process_semantic_segmentation(
                                so, target_sizes=[im.size[::-1] for im in sub])
                    texture_crops, nv_crops, keep_rows = [], [], []
                    for j, ri in enumerate(ridx):
                        vc, nv, frac, _dens = _crops(imgs[j], segmaps[j].cpu().numpy(),
                                                     texture_ids, args.min_texture_frac, args.min_bbox_frac)
                        FR[ri] = frac
                        if vc is None:
                            done[ri] = 2                      # no / too-little / too-sparse texture -> drop
                            n_sparse += int(frac >= args.min_texture_frac)  # had texture but bbox too sparse
                            continue
                        texture_crops.append(vc); nv_crops.append(nv); keep_rows.append(ri)
                    if keep_rows:                             # v_texture + control embed the SAME kept frames
                        ev = embed_batch(texture_crops)           # texture-only crop
                        en = embed_batch(nv_crops)            # same frame, texture grayed (control)
                        for k, ri in enumerate(keep_rows):
                            VF[ri] = ev[k]; NV[ri] = en[k]; done[ri] = 1
                    inflight = []
                    seen += len(chunk); chunks += 1
                    if chunks % CKPT_EVERY == 0:
                        _ckpt_flush(VF, NV, FR, done)
                    log(f"  {seen:,}/{len(pending):,} ({time.time()-t0:.0f}s) tar={tar} "
                        f"bbox-sparse-rej={n_sparse:,}")
        except Exception as e:
            # A CUDA error means the context is (or is about to be) unusable —
            # every later batch would fail too (the 2026-07-06 lane burned the
            # whole tar list this way). Mark the IN-FLIGHT chunk failed (a
            # deterministic culprit image must not livelock the watchdog: it
            # costs <=1 chunk per restart, not the whole lane), flush the
            # checkpoint, and exit 99 so the watchdog restarts a CLEAN process.
            if "CUDA" in repr(e):
                if inflight:
                    for ri in inflight:
                        if done[ri] == 0:
                            done[ri] = 2
                    log(f"marked {len(inflight)} in-flight rows as failed (possible culprit chunk)")
                _ckpt_flush(VF, NV, FR, done)
                log(f"CUDA failure on tar {tar} ({e}) — checkpoint saved; exit 99 (watchdog restarts)")
                sys.exit(99)
            log(f"tar {tar} error: {e}")
    log(f"crop gate: {n_sparse:,} frames had texture but were rejected as too-sparse "
        f"(in-bbox density < {args.min_bbox_frac}); tune --min-bbox-frac if this is too high")
    _ckpt_flush(VF, NV, FR, done)
    _ckpt_finalize(cand, VF, NV, FR, done)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true", help="CPU: sample+resolve+reachability, no extraction")
    ap.add_argument("--smoke", action="store_true", help="GPU: a few reachable frames end-to-end")
    ap.add_argument("--per-band", type=int, default=25000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seg-batch", type=int, default=4,
                    help="images per Mask2Former forward (activation-bounded)")
    ap.add_argument("--min-texture-frac", type=float, default=0.02,
                    help="min texture share of the WHOLE frame to attempt a crop")
    ap.add_argument("--min-bbox-frac", type=float, default=0.15,
                    help="min texture share WITHIN the crop bbox; below this the crop is mostly "
                         "gray (scattered texture) and is dropped as degenerate")
    ap.add_argument("--no-terrain", action="store_true",
                    help="exclude Terrain (grass/low texture/dirt); default INCLUDES it — Swiss texture "
                         "composition is grassland-heavy, so meadow pixels matter")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(OUTDIR, exist_ok=True)
    if args.smoke:
        args.per_band = 40
    cand, axiscols, idx = build_candidates(args.per_band, args.seed)
    cand.to_parquet(f"{OUTDIR}/candidates.parquet", index=False)
    log(f"candidate frames: {len(cand):,} -> {OUTDIR}/candidates.parquet")
    if args.plan:
        log("[plan] no GPU/extraction (drop --plan to run).")
        return
    run(cand, idx, args)


if __name__ == "__main__":
    main()
