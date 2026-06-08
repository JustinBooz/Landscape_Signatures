"""
V-JEPA 2.1 ViT-G/16 @ 384px Embedding Extraction  (third backbone)
===================================================================
Extracts 1664-D visual embeddings from the WebDataset .tar shards using the
frozen V-JEPA 2.1 target_encoder — a DIFFERENT representation FAMILY from
DINOv3 (JEPA latent prediction vs DINO self-distillation). If the raw V-JEPA
manifold is ALSO a continuum, the continuum finding is representation-general.

MODEL. app/vjepa_2_1 ``vit_gigantic_xformers`` (embed_dim 1664, depth 48,
heads 26, mlp 64/13, patch 16, tubelet 2, RoPE), built from the vjepa2_1 branch
in tools/vjepa2_repo, weights = the slimmed encoder-only checkpoint
(models/weights/vjepa2_1_vitG_384_encoder.pt — produced + strict-load-verified
by scripts/one_off/slim_vjepa21_checkpoint.py).

IMAGE PROTOCOL (native image path — what 2.1 ADDED, the user's choice).
V-JEPA 2.1 introduced an image modality: input (B,3,1,384,384) with T == 1
trips ``check_temporal_dim`` → ``patch_embed_img`` + ``img_mod_embed`` (the
image-specific patch embed + modality token), yielding 576 tokens. We mean-pool
the final-norm tokens → 1664-D → L2-normalize. (The official IN1K eval instead
replicates the image to an 18-frame *video* clip through the VIDEO path — ~9×
the compute and a different modality; ``--smoke`` quantifies the gap.)

PREPROCESSING mirrors the official image eval (evals/image_classification_frozen
/eval.py make_transforms, eval branch): resize shortest side → 438 (=384·256/224),
center-crop 384, ImageNet mean/std. JPEG draft decode (1/4-res DCT) for speed on
the 13.4 MP frames, as in the vith extractor.

OUTPUT (per tar, atomic, pair-interleaved like the vith extractor so the
(stem, sample_key, image_type) join to vith is exact):
  training_data_vjepa2/{stem}.pt =
    {embeddings[N,1664] bf16, coords[N,2] f32, sample_keys[N], image_type[N]}

Resumable: skips a tar whose .pt already exists. Drive-aware: processes every
shard currently mounted; re-run after mounting more drives (the chain driver
does this on a webhook prompt).

Usage:
  conda run -n baukultur_vpr python scripts/archive_ingestion/extract_vjepa2_embeddings.py
  ... --smoke 2000      # native-vs-18frame agreement + throughput, no writes
  ... --list-missing    # how many target stems still lack a .pt
"""

import argparse
import glob
import io
import json
import logging
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.multiprocessing as mp
import webdataset as wds
from PIL import Image
from pyproj import Transformer
from torchvision.transforms import v2 as T

try:
    mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass
try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

torch.set_float32_matmul_precision("high")
torch.backends.cudnn.benchmark = True
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# --- repo + model ----------------------------------------------------------
REPO = "/home/jubooz/landscape_signatures/tools/vjepa2_repo"
sys.path.insert(0, REPO)
WEIGHTS = "/home/jubooz/landscape_signatures/models/weights/vjepa2_1_vitG_384_encoder.pt"
OUTPUT_DIR = "/home/jubooz/landscape_signatures/training_data_vjepa2"
EXPECTED_DIM = 1664
CROP = 384
RESIZE_SHORT = int(CROP * 256 / 224)   # 438 — official eval ratio

SHARD_ROOTS = [
    "/media/jubooz/External_2/finished_shards",
    "/media/jubooz/New Volume/shards",
    "/media/jubooz/New Volume/landscape_signatures/baukultur_vpr/data/finished_shards",
    "/media/jubooz/External_1/Shards",
    "/media/jubooz/EXTERNAL_3",
]
BATCH = int(os.environ.get("VJEPA_BATCH", "64"))         # PAIRS per step (×2 images)
WORKERS = int(os.environ.get("VJEPA_WORKERS", "12"))     # decode workers (capped: share CPU w/ heavy chain)
PREFETCH = int(os.environ.get("VJEPA_PREFETCH", "6"))
CHUNK = int(os.environ.get("VJEPA_CHUNK", "40"))         # shards per multi-shard chunk
COMPILE = os.environ.get("VJEPA_COMPILE", "1") == "1"    # ON by default — the giant is compute-bound
COMPILE_MODE = os.environ.get("VJEPA_COMPILE_MODE", "reduce-overhead")  # CUDA graphs (fixed shape)
NFRAMES_VIDEO = 18                                        # the official image-as-video protocol

MIN_E, MAX_E = 2400000.0, 2900000.0
MIN_N, MAX_N = 1000000.0, 1350000.0
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    handlers=[logging.StreamHandler(sys.stdout),
                              logging.FileHandler("extract_vjepa2_embeddings.log")])
logger = logging.getLogger(__name__)
_wgs84_to_lv95 = Transformer.from_crs("epsg:4326", "epsg:2056", always_xy=True)


def normalize_coords_lv95(lat, lon):
    e, n = _wgs84_to_lv95.transform(lon, lat)
    return (2.0 * (e - MIN_E) / (MAX_E - MIN_E) - 1.0,
            2.0 * (n - MIN_N) / (MAX_N - MIN_N) - 1.0)


def fast_draft_transform(img_bytes: bytes) -> torch.Tensor:
    """Draft JPEG decode (≈1/4-res DCT) → resize shortest side to RESIZE_SHORT
    (bicubic, official eval) → center crop CROP. Returns uint8 CHW (GPU normalizes)."""
    img = Image.open(io.BytesIO(img_bytes))
    img.draft("RGB", (RESIZE_SHORT, RESIZE_SHORT))
    img.load()
    img = img.convert("RGB")
    w, h = img.size
    scale = RESIZE_SHORT / min(w, h)
    img = img.resize((max(int(w * scale), CROP), max(int(h * scale), CROP)),
                     Image.Resampling.BICUBIC)
    t = T.ToImage()(img)
    _, th, tw = t.shape
    dy, dx = (th - CROP) // 2, (tw - CROP) // 2
    return t[:, dy:dy + CROP, dx:dx + CROP]


def decode_sample_raw(sample):
    meta = {}
    try:
        meta = json.loads(sample.get("meta.json", b"{}"))
    except Exception:
        pass
    try:
        lat, lon = float(meta.get("lat", 0.0)), float(meta.get("lon", 0.0))
    except Exception:
        lat, lon = 0.0, 0.0
    t1 = fast_draft_transform(sample.get("img1.jpg", b""))
    t2 = fast_draft_transform(sample.get("img2.jpg", b""))
    ne, nn_ = normalize_coords_lv95(lat, lon)
    return t1, t2, ne, nn_, sample.get("__key__", ""), sample.get("__url__", "")


def collate_fn(batch):
    # PAIR-INTERLEAVED: row 2j = img1, row 2j+1 = img2 of pair j (vith parity →
    # exact (stem, sample_key, image_type) join). NOTE the 7b/vith collate stacks
    # img1s then img2s (blocked); we interleave on purpose.
    t1s, t2s, es, ns, keys, urls = zip(*batch)
    imgs, coords, skeys, stypes = [], [], [], []
    for j in range(len(keys)):
        imgs.append(t1s[j]); imgs.append(t2s[j])
        coords.append((es[j], ns[j])); coords.append((es[j], ns[j]))
        skeys.append(keys[j]); skeys.append(keys[j])
        stypes.append("img1"); stypes.append("img2")
    return (torch.stack(imgs, 0), torch.tensor(coords, dtype=torch.float32),
            skeys, stypes, list(urls))


_SKIP_DIRS = {"$RECYCLE.BIN", "System Volume Information", ".Trashes", ".Trash-1000",
              ".Spotlight-V100", ".fseventsd", "lost+found"}


def discover_shards():
    """Map ``dataset-*.tar`` basename -> path for every shard on a mounted drive.

    RECURSIVE walk (shards are NOT all at a predictable depth — e.g. '/New Volume'
    keeps most under /shards but some live elsewhere). Walks every /media/jubooz/*
    mount plus the explicit SHARD_ROOTS, pruning Windows/macOS system + hidden dirs.
    Dedup by basename (first hit wins). Only ``dataset-*.tar`` is collected, so stray
    archives are ignored and the target-stem filter in main() still applies."""
    bases = set(SHARD_ROOTS) | set(glob.glob("/media/jubooz/*"))
    seen = {}
    for base in sorted(bases):
        if not os.path.isdir(base):
            continue
        for dirpath, dirnames, filenames in os.walk(base, topdown=True):
            # prune junk / hidden dirs in place so os.walk never descends them
            dirnames[:] = [d for d in dirnames
                           if d not in _SKIP_DIRS and not d.startswith(".")]
            for fn in filenames:
                if fn.startswith("dataset-") and fn.endswith(".tar"):
                    seen.setdefault(fn, os.path.join(dirpath, fn))
    logger.info(f"  discovered {len(seen)} unique dataset shards across mounted drives")
    return seen


def target_stems():
    """Union of the 7b + vith shard stems — the full target set (so a drive that
    only the older runs saw is still scheduled)."""
    s = set()
    for d in ("training_data_7b", "training_data_vith16plus"):
        s |= {os.path.basename(p).replace(".pt", ".tar")
              for p in glob.glob(f"/home/jubooz/landscape_signatures/{d}/*.pt")}
    return s


# --- model -----------------------------------------------------------------
def build_model(device, num_frames=2, img_temporal_dim_size=1):
    from app.vjepa_2_1.models import vision_transformer as vit21
    model = vit21.vit_gigantic_xformers(
        img_size=(CROP, CROP), patch_size=16, num_frames=num_frames, tubelet_size=2,
        use_rope=True, uniform_power=True, img_temporal_dim_size=img_temporal_dim_size,
        use_sdpa=True, use_activation_checkpointing=False)
    sd = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=True)
    # KEEP weights float32 and run the forward under autocast(bf16): the RoPE
    # rotation upcasts q/k to float32 internally, so a manually-bf16 model hits a
    # q(float)/v(bf16) dtype mismatch in scaled_dot_product_attention. float32
    # weights + autocast is the faithful inference recipe (tensor-core speed,
    # matches pure-float32 at cos≈0.99999) and sidesteps the mismatch.
    model = model.to(device=device).eval()
    if COMPILE:
        # The giant (1.85B, 48 layers, 576 tokens @384px) is GPU-COMPUTE bound, so
        # kernel fusion + CUDA graphs is the biggest single throughput lever. CUDA
        # graphs (reduce-overhead) require a FIXED input shape — embed_image_path pads
        # every (incl. the last partial) batch to 2*BATCH so exactly ONE graph is
        # captured and never recompiled.
        model = torch.compile(model, mode=COMPILE_MODE)
    return model


def gpu_normalize(imgs_uint8, device, mean=[None], std=[None]):
    if mean[0] is None:
        mean[0] = IMAGENET_MEAN.to(device=device, dtype=torch.float32)
        std[0] = IMAGENET_STD.to(device=device, dtype=torch.float32)
    x = imgs_uint8.to(device=device, non_blocking=True).float().div_(255.0)
    return x.sub_(mean[0]).div_(std[0])             # float32; autocast handles bf16 inside


@torch.inference_mode()
def embed_image_path(model, imgs, fixed_n=None):
    """Native IMAGE path: (B,3,384,384) -> (B,3,1,384,384) -> mean-pool tokens -> unit.

    ``fixed_n`` pads the batch (repeating the last frame) to a constant image count so
    a torch.compile CUDA-graph captures a SINGLE shape — the last partial batch of each
    chunk would otherwise force an expensive recompile. Padding is sliced off the output."""
    n = imgs.shape[0]
    if fixed_n and n < fixed_n:
        imgs = torch.cat([imgs, imgs[-1:].expand(fixed_n - n, -1, -1, -1)], 0)
    x = imgs.unsqueeze(2)                            # T == 1 -> patch_embed_img + img_mod_embed
    with torch.autocast(x.device.type, dtype=torch.bfloat16):
        tok = model(x)                               # (B, 576, 1664) bf16
    emb = tok.float().mean(dim=1)                    # mean-pool tokens
    emb = torch.nn.functional.normalize(emb, p=2, dim=-1)
    return emb[:n]


@torch.inference_mode()
def embed_video_path(model_v, imgs, nframes=NFRAMES_VIDEO):
    """Official image-as-video protocol: replicate to nframes -> VIDEO path."""
    x = imgs.unsqueeze(2).repeat(1, 1, nframes, 1, 1)
    with torch.autocast(x.device.type, dtype=torch.bfloat16):
        tok = model_v(x)                             # (B, 9*576, 1664) bf16
    emb = tok.float().mean(dim=1)
    return torch.nn.functional.normalize(emb, p=2, dim=-1)


class AsyncPrefetcher:
    def __init__(self, loader, device):
        self.it = iter(loader); self.device = device
        self.stream = torch.cuda.Stream(device=device); self.nb = None; self._pre()

    def _pre(self):
        try:
            imgs, coords, skeys, stypes, urls = next(self.it)
        except StopIteration:
            self.nb = None; return
        with torch.cuda.stream(self.stream):
            g = gpu_normalize(imgs, self.device)
        self.nb = (g, coords, skeys, stypes, urls)

    def __iter__(self): return self

    def __next__(self):
        if self.nb is None:
            raise StopIteration
        torch.cuda.current_stream(self.device).wait_stream(self.stream)
        b = self.nb; self._pre(); return b


def make_loader(shard_paths):
    ds = (wds.WebDataset(shard_paths, shardshuffle=False, empty_check=False,
                         handler=wds.warn_and_continue)
          .map(decode_sample_raw, handler=wds.warn_and_continue))
    return torch.utils.data.DataLoader(ds, batch_size=BATCH, num_workers=WORKERS,
                                       collate_fn=collate_fn, pin_memory=True,
                                       prefetch_factor=PREFETCH)


def process_chunk(model, device, shard_list, ci, nch, t_all):
    shard_paths = [p for _, p in shard_list]
    acc = defaultdict(lambda: {"embs": [], "coords": [], "keys": [], "types": []})
    n_imgs, t0 = 0, time.time()
    try:
        for imgs, coords, skeys, stypes, urls in AsyncPrefetcher(make_loader(shard_paths), device):
            emb = embed_image_path(model, imgs, fixed_n=2 * BATCH).cpu()   # (2B, 1664), fixed shape
            B = len(urls)
            for j in range(B):
                for r in (2 * j, 2 * j + 1):                    # pair-interleaved rows
                    acc[urls[j]]["embs"].append(emb[r].unsqueeze(0))
                    acc[urls[j]]["coords"].append(coords[r].unsqueeze(0))
                    acc[urls[j]]["keys"].append(skeys[r])
                    acc[urls[j]]["types"].append(stypes[r])
            n_imgs += emb.shape[0]
    except Exception as e:
        logger.warning(f"  chunk error: {e}")
        import traceback; traceback.print_exc(); torch.cuda.empty_cache()

    saved = 0
    for url, d in acc.items():
        if not d["embs"]:
            continue
        stem = os.path.basename(url).replace(".tar", "")
        out = os.path.join(OUTPUT_DIR, f"{stem}.pt")
        all_emb = torch.cat(d["embs"], 0).to(torch.bfloat16)
        assert all_emb.shape[1] == EXPECTED_DIM
        assert all_emb.shape[0] == len(d["keys"]) == len(d["types"])
        torch.save({"embeddings": all_emb, "coords": torch.cat(d["coords"], 0),
                    "sample_keys": d["keys"], "image_type": d["types"]}, out + ".tmp")
        os.rename(out + ".tmp", out); saved += 1
    dt = time.time() - t0
    logger.info(f"  chunk {ci+1}/{nch}: {saved} shards, {n_imgs} imgs in {dt:.0f}s "
                f"({n_imgs/max(dt,1):.0f} img/s) | total {time.time()-t_all:.0f}s")
    del acc; torch.cuda.empty_cache()
    return saved


# --- smoke -----------------------------------------------------------------
@torch.inference_mode()
def smoke(n_target=2000):
    device = torch.device("cuda")
    shard_map = discover_shards()
    if not shard_map:
        logger.error("no shards mounted for smoke"); return
    path = sorted(shard_map.values())[0]
    logger.info(f"[smoke] model build (image + video heads share weights)…")
    model = build_model(device)
    logger.info(f"[smoke] sampling ~{n_target} images from {os.path.basename(path)}")
    loader = make_loader([path])
    imgs_native, t_img, t_vid = [], 0.0, 0.0
    en, ev = [], []
    seen = 0
    for imgs, coords, skeys, stypes, urls in AsyncPrefetcher(loader, device):
        t = time.time(); a = embed_image_path(model, imgs); torch.cuda.synchronize(); t_img += time.time() - t
        t = time.time(); b = embed_video_path(model, imgs); torch.cuda.synchronize(); t_vid += time.time() - t
        en.append(a.cpu()); ev.append(b.cpu()); seen += a.shape[0]
        if seen >= n_target:
            break
    A = torch.cat(en, 0)[:n_target]; B = torch.cat(ev, 0)[:n_target]
    cos = torch.nn.functional.cosine_similarity(A, B, dim=-1)
    # within-sample kNN@10 overlap between the two protocols
    def knn(E, k=10):
        S = E @ E.T; S.fill_diagonal_(-2.0)
        return S.topk(k, dim=1).indices.numpy()
    ka, kb = knn(A), knn(B)
    jac = np.mean([len(set(ka[i]) & set(kb[i])) / len(set(ka[i]) | set(kb[i]))
                   for i in range(len(ka))])
    rep = {"n": int(n_target),
           "cosine_native_vs_18frame_mean": float(cos.mean()),
           "cosine_native_vs_18frame_p10": float(cos.kthvalue(max(1, n_target // 10)).values),
           "knn10_overlap_jaccard": float(jac),
           "img_per_s_native": float(n_target / t_img),
           "img_per_s_18frame": float(n_target / t_vid),
           "speed_ratio_18frame_over_native": float(t_vid / max(t_img, 1e-6)),
           "embedding_dim": int(A.shape[1]), "compile": COMPILE, "batch_pairs": BATCH}
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, "smoke_report.json"), "w") as f:
        json.dump(rep, f, indent=2)
    logger.info(f"[smoke] {json.dumps(rep, indent=2)}")
    return rep


# --- throughput benchmark --------------------------------------------------
def _compute_ceiling(device, sweep):
    """Pure GPU compute throughput on SYNTHETIC tensors (no decode), eager vs
    compiled, across batch sizes — the model's true ceiling and the VRAM/batch
    limit, isolated from the decode pipeline."""
    global COMPILE
    out = []
    for compiled in (False, True):
        COMPILE = compiled
        for bp in sweep:
            fixed = 2 * bp
            try:
                torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                model = build_model(device)
                x = torch.randn(fixed, 3, CROP, CROP, device=device)   # one static batch
                for _ in range(3):                                     # warmup (compile/autotune)
                    embed_image_path(model, x, fixed_n=fixed)
                torch.cuda.synchronize()
                iters = 12; s = time.time()
                for _ in range(iters):
                    embed_image_path(model, x, fixed_n=fixed)
                torch.cuda.synchronize()
                ips = iters * fixed / (time.time() - s)
                vram = torch.cuda.max_memory_allocated() / 1e9
                out.append({"compiled": compiled, "batch_pairs": bp, "imgs": fixed,
                            "compute_img_per_s": round(ips, 1), "peak_vram_gb": round(vram, 1)})
                logger.info(f"[bench compute] compile={compiled} pairs={bp} ({fixed} imgs): "
                            f"{ips:.0f} img/s, peak {vram:.1f}GB")
                del model, x; torch.cuda.empty_cache()
            except RuntimeError as e:
                logger.warning(f"[bench compute] compile={compiled} pairs={bp} FAILED "
                               f"({str(e)[:90]}) — likely OOM; skipping larger")
                torch.cuda.empty_cache(); break
    return out


def _decode_ceiling(device, n_target=6000):
    """Multi-shard decode+collate rate (no model) — can WORKERS keep the GPU fed?
    Uses the production loader over a CHUNK of shards, exactly like extraction."""
    sm = discover_shards()
    shards = [p for _, p in sorted(sm.items())[:CHUNK]]
    if not shards:
        return None
    loader = make_loader(shards)
    n, t0, warm = 0, None, 0
    for imgs, *_ in loader:
        if warm < 2:                       # skip worker spin-up
            warm += 1; t0 = time.time(); continue
        n += imgs.shape[0]
        if n >= n_target:
            break
    rate = n / (time.time() - t0) if t0 else 0.0
    logger.info(f"[bench decode] {WORKERS} workers, {len(shards)} shards: {rate:.0f} img/s")
    return round(rate, 1)


@torch.inference_mode()
def bench():
    """Separate the two regimes (compute ceiling vs decode ceiling); production
    throughput = min(best compute, decode). Writes bench_report.json + ETA."""
    device = torch.device("cuda")
    total_imgs = 7_215_436
    sweep = [int(x) for x in os.environ.get("VJEPA_BENCH_PAIRS", "32,48,64,96,128").split(",")]
    compute = _compute_ceiling(device, sweep)
    decode = _decode_ceiling(device)
    best_c = max((r for r in compute if r["compiled"]), key=lambda r: r["compute_img_per_s"], default=None) \
        or max(compute, key=lambda r: r["compute_img_per_s"], default=None)
    prod = min(best_c["compute_img_per_s"], decode) if (best_c and decode) else (
        best_c["compute_img_per_s"] if best_c else None)
    rep = {"compute_sweep": compute, "decode_img_per_s": decode,
           "best_compute": best_c, "production_img_per_s_est": prod,
           "eta_hours_7p2M": round(total_imgs / (prod * 3600), 1) if prod else None,
           "compile_mode": COMPILE_MODE, "workers": WORKERS, "crop": CROP}
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, "bench_report.json"), "w") as f:
        json.dump(rep, f, indent=2)
    if best_c:
        bound = "DECODE" if (decode and decode < best_c["compute_img_per_s"]) else "COMPUTE"
        logger.info(f"[bench] compute ceiling {best_c['compute_img_per_s']:.0f} img/s "
                    f"@ pairs={best_c['batch_pairs']} ({best_c['peak_vram_gb']:.1f}GB); "
                    f"decode {decode} img/s; {bound}-bound; "
                    f"production~{prod:.0f} img/s; ETA {rep['eta_hours_7p2M']}h. "
                    f"-> VJEPA_BATCH={best_c['batch_pairs']}"
                    + (f"; raise VJEPA_WORKERS (decode-bound)" if bound == "DECODE" else ""))
    return rep


# --- main ------------------------------------------------------------------
@torch.inference_mode()
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    targets = target_stems()
    done = {os.path.basename(f).replace(".pt", ".tar")
            for f in glob.glob(os.path.join(OUTPUT_DIR, "*.pt"))}
    shard_map = discover_shards()
    remaining = [(n, p) for n, p in sorted(shard_map.items())
                 if n in targets and n not in done]
    logger.info(f"targets={len(targets)} done={len(done)} mounted={len(shard_map)} "
                f"remaining(mounted)={len(remaining)}")
    if not remaining:
        logger.info("nothing to do for currently-mounted drives."); return

    model = build_model(device)
    logger.info(f"warmup (compile={COMPILE}/{COMPILE_MODE}, batch={BATCH} pairs={2*BATCH} imgs)…")
    wt = time.time()
    _ = embed_image_path(model, torch.zeros(2 * BATCH, 3, CROP, CROP, dtype=torch.float32, device=device),
                         fixed_n=2 * BATCH)
    torch.cuda.synchronize()
    logger.info(f"warmup OK in {time.time()-wt:.0f}s, dim={_.shape[-1]}")

    # interleave across drives for IO parallelism
    groups = defaultdict(list)
    for n, p in remaining:
        groups["/".join(p.split("/")[:4])].append((n, p))
    inter, iters = [], {d: iter(s) for d, s in groups.items()}
    while iters:
        for d in list(iters):
            try: inter.append(next(iters[d]))
            except StopIteration: del iters[d]
    chunks = [inter[i:i + CHUNK] for i in range(0, len(inter), CHUNK)]
    t_all = time.time(); total = 0
    for ci, ch in enumerate(chunks):
        total += process_chunk(model, device, ch, ci, len(chunks), t_all)
    logger.info(f"DONE {total} shards in {(time.time()-t_all)/60:.1f} min "
                f"(re-run after mounting more drives)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", type=int, metavar="N", default=0,
                    help="compare native vs 18-frame protocol on ~N images, then exit")
    ap.add_argument("--bench", action="store_true",
                    help="sweep batch sizes (compile ON) for max img/s + VRAM + ETA, then exit")
    ap.add_argument("--list-missing", action="store_true")
    args = ap.parse_args()
    if args.bench:
        bench()
    elif args.list_missing:
        tg = target_stems()
        done = {os.path.basename(f).replace(".pt", ".tar")
                for f in glob.glob(os.path.join(OUTPUT_DIR, "*.pt"))}
        mounted = set(discover_shards())
        miss = tg - done
        print(f"targets={len(tg)} done={len(done)} missing={len(miss)} "
              f"of-missing-mounted={len(miss & mounted)} not-mounted={len(miss - mounted)}")
    elif args.smoke:
        smoke(args.smoke)
    else:
        main()
