#!/usr/bin/env python3
"""Build the architecture-only descriptor v_arch (+ a non-arch control) — the BUILDINGS
mirror of extract_vtexture (STRICT crop-and-re-embed, same Variant-S design).

Per frame (support = frames actually near a building, the recoverability gate's
support_arch): resolve the source JPEG from the tar shards (corrected resolver), segment
with the same Mapillary-Vistas Mask2Former, then:
  - v_arch       = DINOv3-7B @518 embedding of the BUILDING crop (building bbox, other
                   pixels grayed) — the model only sees built fabric => cannot cheat on
                   vegetation/sky/topography;
  - non_arch_ctrl= DINOv3-7B @518 embedding of the scene with buildings grayed out
                   (control: if THIS predicts building attributes, the signal is scene
                   leakage, not architecture);
  - arch_fraction scalar.
Candidates are stratified over BUILDING-ERA bands (nearest_building_year) the way the
texture extraction stratifies over elevation bands.

Output (outputs/arch_varch/): v_arch.npy (N,4096 f16) + v_arch_gi.npy + nonarch.npy +
arch_fraction.npy. Acceptance test:
  python -m bidirectional_model.eval_arch_within_band --descriptor outputs/arch_varch/v_arch.npy \
         --descriptor-gi outputs/arch_varch/v_arch_gi.npy --tag varch

Modes: --plan (CPU) / --smoke (tiny GPU run) / full (resumable, signal-safe).
NON-DESTRUCTIVE: tars read-only; writes only under outputs/arch_varch/.
"""
import os, sys, glob, json, time, signal, argparse
import numpy as np
import pandas as pd
from bidirectional_model import eval_texture_arch_gate as G
from bidirectional_model.extract_vtexture import (
    DRIVES, GRAY, MEAN, STD, SEG_MODEL, TARGET, W7B,
    _pad_square, _crops, _save_atomic, index_drives,
)

OUTDIR = f"{G.GP}/outputs/arch_varch"
MAN = f"{G.GP}/outputs/manifest.parquet"
# GWR-style construction-era bands (mirrors the texture extraction's elevation bands)
ERA_EDGES = [1850, 1919, 1946, 1961, 1976, 1991, 2006, 2026]
OUT_VA, OUT_NA = f"{OUTDIR}/v_arch.npy", f"{OUTDIR}/nonarch.npy"
OUT_GI, OUT_FR = f"{OUTDIR}/v_arch_gi.npy", f"{OUTDIR}/arch_fraction.npy"
CK_VA, CK_NA = f"{OUTDIR}/_va.partial.npy", f"{OUTDIR}/_na.partial.npy"
CK_FR, CK_DONE, CK_ORDER = f"{OUTDIR}/_fr.npy", f"{OUTDIR}/_done.npy", f"{OUTDIR}/_order.parquet"
CKPT_EVERY = 8


def log(m):
    print(f"[varch] {m}", flush=True)


def arch_class_ids(seg_cfg, include_walls: bool = False) -> set[int]:
    """Mapillary-Vistas ids for BUILT fabric: 'building' labels; optionally walls.

    Bridges/tunnels are deliberately excluded (infrastructure, not architecture).
    """
    ids = [i for i, lab in seg_cfg.id2label.items() if "building" in lab.lower()]
    if include_walls:
        ids += [i for i, lab in seg_cfg.id2label.items()
                if "wall" in lab.lower() and "bridge" not in lab.lower()]
    return set(int(i) for i in ids)


def build_candidates(target_per_band, seed):
    """Near-building frames -> tar/key resolution -> reachable -> per-ERA-band subsample."""
    d, _targets, _ = G.support_arch(f"{G.GP}/outputs")
    man = pd.read_parquet(MAN, columns=["embedding_file", "sample_key", "image_type"]).iloc[d.global_index.values]
    d = d.reset_index(drop=True)
    d["tar"] = np.where(man.embedding_file.str.endswith(".pt").values,
                        man.embedding_file.str[:-3].values + ".tar", None)
    d["sample_key"] = man.sample_key.values
    d["image_type"] = np.where(man.image_type.isna().values, "img1", man.image_type.values)
    d["band"] = pd.cut(d.nearest_building_year, ERA_EDGES, right=False).astype(str)
    idx = index_drives()
    d["reachable"] = d.tar.map(lambda t: isinstance(t, str) and t in idx) & d.sample_key.notna()
    log(f"arch support {len(d):,}; reachable now {int(d.reachable.sum()):,} "
        f"({d.reachable.mean():.1%}); tars mounted {len(idx)}")
    reach = d[d.reachable & (d.band != "nan")]
    picks = []
    for b, g in reach.groupby("band", observed=True):
        sel = G.stratified_subsample(g, target_per_band, 5, seed)
        picks.append(sel)
        log(f"  era {b}: reachable {len(g):,} -> selected {len(sel):,}")
    cand = pd.concat(picks).reset_index(drop=True) if picks else reach.head(0)
    return cand, idx


# ---------- resumable checkpoint (identical pattern to extract_vtexture) ----------
def _ckpt_init(cand):
    from numpy.lib.format import open_memmap
    n = len(cand)
    gi = cand.global_index.values.astype(np.int64)
    if all(os.path.exists(p) for p in (CK_VA, CK_NA, CK_FR, CK_DONE, CK_ORDER)):
        try:
            prev = pd.read_parquet(CK_ORDER)["global_index"].to_numpy()
            done = np.load(CK_DONE).astype(np.int8)
            if len(prev) == n and np.array_equal(prev, gi):
                VA = open_memmap(CK_VA, mode="r+"); NA = open_memmap(CK_NA, mode="r+")
                FR = np.load(CK_FR)
                if VA.shape == (n, 4096):
                    log(f"resume: {int((done != 0).sum()):,}/{n:,} already done")
                    return VA, NA, FR, done, True
            log("checkpoint mismatch — starting fresh")
        except Exception as e:
            log(f"checkpoint unreadable ({e}) — fresh")
    VA = open_memmap(CK_VA, mode="w+", dtype=np.float16, shape=(n, 4096))
    NA = open_memmap(CK_NA, mode="w+", dtype=np.float16, shape=(n, 4096))
    FR = np.zeros(n, np.float32); done = np.zeros(n, np.int8)
    pd.DataFrame({"global_index": gi}).to_parquet(CK_ORDER, index=False)
    _save_atomic(CK_DONE, done); _save_atomic(CK_FR, FR)
    return VA, NA, FR, done, False


def _ckpt_flush(VA, NA, FR, done):
    VA.flush(); NA.flush(); _save_atomic(CK_FR, FR); _save_atomic(CK_DONE, done)


def _ckpt_finalize(cand, VA, NA, FR, done):
    keep = done == 1
    if int(keep.sum()) < max(1, len(done) // 100):
        raise RuntimeError(
            f"[varch] only {int(keep.sum())}/{len(done)} frames embedded — refusing to "
            "finalize; checkpoint kept for resume"
        )
    gi = cand.global_index.values.astype(np.int64)
    np.save(OUT_VA, np.array(VA[keep])); np.save(OUT_NA, np.array(NA[keep]))
    np.save(OUT_GI, gi[keep]); np.save(OUT_FR, FR[keep])
    log(f"finalized {int(keep.sum()):,} building-bearing frames -> {OUT_VA} "
        f"(+non_arch, gi, arch_fraction); dropped {int((done == 2).sum()):,} low/no/sparse-building")
    del VA, NA
    for p in (CK_VA, CK_NA, CK_FR, CK_DONE, CK_ORDER):
        try: os.remove(p)
        except FileNotFoundError: pass


def run(cand, idx, args):
    import torch, torch.nn.functional as Fn
    from PIL import Image
    from torchvision.transforms import v2 as T
    from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
    import tarfile, io
    if not torch.cuda.is_available():
        sys.exit("[varch] needs GPU")
    wp = next((p for p in W7B if os.path.exists(p)), None) or sys.exit("[varch] DINOv3 weights missing")
    if os.path.exists(OUT_VA) and not os.path.exists(CK_DONE):
        log(f"up-to-date ({OUT_VA}) — skip"); return

    norm = T.Normalize(mean=MEAN, std=STD)
    def tf(img):
        img = _pad_square(img.convert("RGB"), GRAY)
        t = T.ToImage()(img); t = T.ToDtype(torch.float32, scale=True)(t)
        t = T.Resize(TARGET, interpolation=T.InterpolationMode.BICUBIC, antialias=True)(t)
        return norm(T.CenterCrop(TARGET)(t))

    log(f"loading segmenter {SEG_MODEL} + DINOv3-7B ...")
    proc = AutoImageProcessor.from_pretrained(SEG_MODEL)
    # Size-capped segmenter input (masks interpolated back via target_sizes);
    # unbounded pano inputs OOM'd the 2026-07-06 vtexture lane.
    proc.size = {"shortest_edge": 512, "longest_edge": 1024}
    seg = Mask2FormerForUniversalSegmentation.from_pretrained(SEG_MODEL).to("cuda").eval()
    ids = arch_class_ids(seg.config, include_walls=args.include_walls)
    log(f"arch class ids: {sorted(ids)} -> " + ", ".join(seg.config.id2label[i] for i in sorted(ids)))
    dino = torch.hub.load("facebookresearch/dinov3", "dinov3_vit7b16", pretrained=False)
    dino.load_state_dict(torch.load(wp, map_location="cpu", weights_only=True))
    dino = dino.to(dtype=torch.bfloat16, device="cuda").eval()

    VA, NA, FR, done, _ = _ckpt_init(cand)
    n = len(cand)
    main_pid = os.getpid()
    def _on_sig(signum, frame):
        if os.getpid() != main_pid: os._exit(0)
        signal.signal(signal.SIGTERM, signal.SIG_IGN); signal.signal(signal.SIGINT, signal.SIG_IGN)
        try: _ckpt_flush(VA, NA, FR, done)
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
    inflight: list[int] = []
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
                    with torch.inference_mode():
                        segmaps = []
                        for s0 in range(0, len(imgs), args.seg_batch):
                            sub = imgs[s0:s0 + args.seg_batch]
                            si = proc(images=sub, return_tensors="pt").to("cuda")
                            so = seg(**si)
                            segmaps += proc.post_process_semantic_segmentation(
                                so, target_sizes=[im.size[::-1] for im in sub])
                    arch_crops, na_crops, keep_rows = [], [], []
                    for j, ri in enumerate(ridx):
                        vc, na, frac, _dens = _crops(imgs[j], segmaps[j].cpu().numpy(),
                                                     ids, args.min_arch_frac, args.min_bbox_frac)
                        FR[ri] = frac
                        if vc is None:
                            done[ri] = 2
                            n_sparse += int(frac >= args.min_arch_frac)
                            continue
                        arch_crops.append(vc); na_crops.append(na); keep_rows.append(ri)
                    if keep_rows:
                        ev = embed_batch(arch_crops)
                        en = embed_batch(na_crops)
                        for k, ri in enumerate(keep_rows):
                            VA[ri] = ev[k]; NA[ri] = en[k]; done[ri] = 1
                    inflight = []
                    seen += len(chunk); chunks += 1
                    if chunks % CKPT_EVERY == 0:
                        _ckpt_flush(VA, NA, FR, done)
                    log(f"  {seen:,}/{len(pending):,} ({time.time()-t0:.0f}s) tar={tar} "
                        f"bbox-sparse-rej={n_sparse:,}")
        except Exception as e:
            if "CUDA" in repr(e):  # dead/dying context: checkpoint + exit for the watchdog
                if inflight:  # a deterministic culprit chunk must not livelock the watchdog
                    for ri in inflight:
                        if done[ri] == 0:
                            done[ri] = 2
                    log(f"marked {len(inflight)} in-flight rows as failed (possible culprit chunk)")
                _ckpt_flush(VA, NA, FR, done)
                log(f"CUDA failure on tar {tar} ({e}) — checkpoint saved; exit 99")
                sys.exit(99)
            log(f"tar {tar} error: {e}")
    log(f"crop gate: {n_sparse:,} frames had buildings but bbox too sparse "
        f"(in-bbox density < {args.min_bbox_frac})")
    _ckpt_flush(VA, NA, FR, done)
    _ckpt_finalize(cand, VA, NA, FR, done)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true", help="CPU: sample+resolve+reachability only")
    ap.add_argument("--smoke", action="store_true", help="GPU: a few frames end-to-end")
    ap.add_argument("--per-band", type=int, default=9000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seg-batch", type=int, default=4,
                    help="images per Mask2Former forward (activation-bounded)")
    ap.add_argument("--min-arch-frac", type=float, default=0.02,
                    help="min building share of the WHOLE frame to attempt a crop")
    ap.add_argument("--min-bbox-frac", type=float, default=0.15,
                    help="min building share WITHIN the crop bbox (reject mostly-gray crops)")
    ap.add_argument("--include-walls", action="store_true",
                    help="also count wall pixels as built fabric (default: buildings only)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(OUTDIR, exist_ok=True)
    if args.smoke:
        args.per_band = 40
    cand, idx = build_candidates(args.per_band, args.seed)
    cand.to_parquet(f"{OUTDIR}/candidates.parquet", index=False)
    log(f"candidate frames: {len(cand):,} -> {OUTDIR}/candidates.parquet")
    if args.plan:
        log("[plan] no GPU/extraction (drop --plan to run).")
        return
    run(cand, idx, args)


if __name__ == "__main__":
    main()
