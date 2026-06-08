"""
DINOv3 ViT-H+/16 (vith16plus) Embedding Extraction — MAX THROUGHPUT v4
=======================================================================
Extracts 1280D visual embeddings from the WebDataset .tar shards using the
frozen vith16plus backbone.

PROFILED BOTTLENECK (single-threaded, per sample):
  tar read:    1.2 ms  (0.5%)
  JPEG decode: 199 ms  (80.6%)  ← DOMINANT — 13.4MP images!
  resize+crop: 47 ms   (19%)
  total:       247 ms

KEY OPTIMISATIONS:
  1. Image.draft() — partial JPEG DCT decode at 1/4 resolution: 3.8× speedup
     (199ms → ~52ms per sample, or ~26ms per image)
  2. Multi-shard DataLoader — each worker opens a DIFFERENT .tar file,
     eliminating sequential file-handle contention
  3. torch.compile(mode='reduce-overhead') for Triton-fused inference
  4. Async double-buffered CUDA streams (overlap H2D + inference)
  5. TF32 tensor cores, cudnn.benchmark, expandable_segments

Output: /home/jubooz/landscape_signatures/training_data_vith16plus/{shard}.pt
        dict{embeddings[N,1280] bf16, coords[N,2] f32, sample_keys[N], image_type[N]}
"""

import os
import sys
import glob
import time
import io
import json
import logging
from collections import defaultdict

import torch
import torch.nn.functional as F
import torch.multiprocessing as mp
import numpy as np
import webdataset as wds
from PIL import Image
from torchvision.transforms import v2 as T
from pyproj import Transformer

try:
    mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass
try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

# ---------------------------------------------------------------------------
torch.set_float32_matmul_precision("high")
torch.backends.cudnn.benchmark = True
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# ---------------------------------------------------------------------------
WEIGHTS_PATH = "/home/jubooz/landscape_signatures/models/weights/dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth"
OUTPUT_DIR   = "/home/jubooz/landscape_signatures/training_data_vith16plus"
SHARD_ROOTS  = [
    "/media/jubooz/External_2/finished_shards",
    "/media/jubooz/New Volume/shards",
    "/media/jubooz/New Volume/landscape_signatures/baukultur_vpr/data/finished_shards",
    "/media/jubooz/External_1/Shards",
    "/media/jubooz/EXTERNAL_3",
]
BATCH_SIZE   = int(os.environ.get("VITH_BATCH", "64"))
NUM_WORKERS  = int(os.environ.get("VITH_WORKERS", "20"))
PREFETCH     = int(os.environ.get("VITH_PREFETCH", "4"))
CHUNK_SIZE   = int(os.environ.get("VITH_CHUNK", "40"))   # shards per multi-shard chunk
TARGET_SIZE  = 518
HUB_REPO     = "facebookresearch/dinov3"
HUB_MODEL    = "dinov3_vith16plus"
EXPECTED_DIM = 1280

MIN_EASTING, MAX_EASTING   = 2400000.0, 2900000.0
MIN_NORTHING, MAX_NORTHING = 1000000.0, 1350000.0
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout),
              logging.FileHandler("extract_vith16plus_embeddings.log")])
logger = logging.getLogger(__name__)

_wgs84_to_lv95 = Transformer.from_crs("epsg:4326", "epsg:2056", always_xy=True)


def normalize_coords_lv95(lat, lon):
    e, n = _wgs84_to_lv95.transform(lon, lat)
    ne = 2.0 * (e - MIN_EASTING) / (MAX_EASTING - MIN_EASTING) - 1.0
    nn_ = 2.0 * (n - MIN_NORTHING) / (MAX_NORTHING - MIN_NORTHING) - 1.0
    return ne, nn_


def fast_draft_transform(img_bytes: bytes) -> torch.Tensor:
    """JPEG draft decode at reduced resolution + resize + center crop.

    Uses PIL Image.draft() to decode at ~1/4 resolution in the DCT domain
    (3.8× faster than full decode for 13.4 MP images), then bilinear resize
    to TARGET_SIZE and center crop.
    """
    img = Image.open(io.BytesIO(img_bytes))
    # draft() hints the JPEG decoder to output at a smaller size directly
    # from DCT coefficients — never decompresses the full 13.4 MP
    img.draft("RGB", (TARGET_SIZE, TARGET_SIZE))
    img.load()
    img = img.convert("RGB")

    # Now img is ~768×1088 (1/4 of original). Resize to target.
    w, h = img.size
    scale = TARGET_SIZE / min(w, h)
    new_w, new_h = int(w * scale), int(h * scale)
    img = img.resize((new_w, new_h), Image.Resampling.BILINEAR)

    t = T.ToImage()(img)
    _, th, tw = t.shape
    dy = (th - TARGET_SIZE) // 2
    dx = (tw - TARGET_SIZE) // 2
    return t[:, dy:dy+TARGET_SIZE, dx:dx+TARGET_SIZE]


def decode_sample_raw(sample):
    """WebDataset raw decoder: receives raw bytes, does fast draft decode."""
    key = sample.get("__key__", "")
    url = sample.get("__url__", "")

    img1_bytes = sample.get("img1.jpg", b"")
    img2_bytes = sample.get("img2.jpg", b"")

    meta_bytes = sample.get("meta.json", b"{}")
    try:
        meta = json.loads(meta_bytes)
    except Exception:
        meta = {}

    try:
        lat = float(meta.get("lat", 0.0))
        lon = float(meta.get("lon", 0.0))
    except Exception:
        lat, lon = 0.0, 0.0

    t1 = fast_draft_transform(img1_bytes)
    t2 = fast_draft_transform(img2_bytes)
    ne, nn_ = normalize_coords_lv95(lat, lon)
    # Return shard URL so we can split outputs per-shard
    return t1, t2, ne, nn_, key, url


def collate_fn(batch):
    img1s, img2s, eastings, northings, keys, urls = zip(*batch)
    all_imgs = torch.stack(img1s + img2s, dim=0)
    coords = torch.tensor(list(zip(eastings, northings)) * 2, dtype=torch.float32)
    sample_keys = list(keys) + list(keys)
    image_types = ["img1"] * len(keys) + ["img2"] * len(keys)
    # Track which shard each PAIR came from (only need once per pair, not per img)
    return all_imgs, coords, sample_keys, image_types, list(urls)


def discover_shards():
    """Map tar basename -> path for every tar currently mounted (deduped)."""
    roots = list(SHARD_ROOTS)
    for base in sorted(glob.glob("/media/jubooz/*")):
        roots += [base, os.path.join(base, "shards"),
                  os.path.join(base, "finished_shards"), os.path.join(base, "Shards")]
    seen = {}
    for root in roots:
        if not os.path.isdir(root):
            continue
        for p in sorted(glob.glob(os.path.join(root, "*.tar"))):
            seen.setdefault(os.path.basename(p), p)
    logger.info(f"  discovered {len(seen)} unique tars across mounted drives")
    return seen


# ───────────────────────────── GPU Normalisation ────────────────────────────
_gpu_mean = None
_gpu_std = None


def gpu_preprocess(imgs_uint8: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Move uint8 batch to GPU, convert to bf16, normalise — fused."""
    global _gpu_mean, _gpu_std
    if _gpu_mean is None:
        _gpu_mean = IMAGENET_MEAN.to(device=device, dtype=torch.bfloat16)
        _gpu_std = IMAGENET_STD.to(device=device, dtype=torch.bfloat16)
    imgs = imgs_uint8.to(device=device, non_blocking=True)
    imgs = imgs.to(dtype=torch.bfloat16).div_(255.0)
    imgs.sub_(_gpu_mean).div_(_gpu_std)
    return imgs


# ─────────────── Double-buffered async prefetch with CUDA streams ───────────
class AsyncPrefetcher:
    """Overlaps GPU H2D transfer of the NEXT batch with inference on CURRENT."""

    def __init__(self, loader, device):
        self.loader = iter(loader)
        self.device = device
        self.stream = torch.cuda.Stream(device=device)
        self.next_batch = None
        self._preload()

    def _preload(self):
        try:
            imgs_uint8, coords, skeys, stypes, urls = next(self.loader)
        except StopIteration:
            self.next_batch = None
            return
        with torch.cuda.stream(self.stream):
            imgs_gpu = gpu_preprocess(imgs_uint8, self.device)
        self.next_batch = (imgs_gpu, coords, skeys, stypes, urls)

    def __iter__(self):
        return self

    def __next__(self):
        if self.next_batch is None:
            raise StopIteration
        torch.cuda.current_stream(self.device).wait_stream(self.stream)
        batch = self.next_batch
        self._preload()
        return batch


def process_chunk(model, device, shard_list, chunk_idx, total_chunks,
                  global_shard_offset, total_remaining, total_start):
    """Process a chunk of shards using multi-shard DataLoader.

    Uses raw (no-decode) WebDataset so we control JPEG decoding with draft().
    Each DataLoader worker gets assigned different .tar files via
    WebDataset's automatic shard splitting (nodesplitter/workersplitter).
    """
    shard_paths = [path for _, path in shard_list]

    logger.info(f"\n{'='*60}")
    logger.info(f"CHUNK {chunk_idx+1}/{total_chunks}: {len(shard_list)} shards")
    logger.info(f"{'='*60}")

    chunk_t0 = time.time()

    # Multi-shard: WebDataset splits shards across workers automatically!
    # With 40 shards and 20 workers, each worker gets ~2 shards to read in
    # parallel — no contention on a single tar file.
    dataset = (
        wds.WebDataset(shard_paths, shardshuffle=False, empty_check=False,
                       handler=wds.warn_and_continue)
        .map(decode_sample_raw, handler=wds.warn_and_continue))

    dl = torch.utils.data.DataLoader(
        dataset, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS,
        collate_fn=collate_fn, pin_memory=True, prefetch_factor=PREFETCH)

    # Per-shard accumulators: URL → {embs, coords, keys, types}
    shard_data = defaultdict(lambda: {"embs": [], "coords": [], "keys": [], "types": []})
    n_imgs = 0

    try:
        prefetcher = AsyncPrefetcher(dl, device)
        for bi, (imgs_bf16, coords, skeys, stypes, urls) in enumerate(prefetcher):
            emb = F.normalize(model(imgs_bf16), p=2, dim=-1).cpu()

            # Split results by source shard URL
            # Each batch has B pairs → B*2 images. urls has B entries (one per pair).
            B = len(urls)
            for j in range(B):
                url = urls[j]
                # img1 is at index j, img2 is at index B+j
                shard_data[url]["embs"].append(emb[j].unsqueeze(0))
                shard_data[url]["embs"].append(emb[B + j].unsqueeze(0))
                shard_data[url]["coords"].append(coords[j].unsqueeze(0))
                shard_data[url]["coords"].append(coords[B + j].unsqueeze(0))
                shard_data[url]["keys"].append(skeys[j])
                shard_data[url]["keys"].append(skeys[B + j])
                shard_data[url]["types"].append(stypes[j])
                shard_data[url]["types"].append(stypes[B + j])

            n_imgs += imgs_bf16.size(0)
            if (bi + 1) % 20 == 0:
                elapsed = time.time() - chunk_t0
                rate = n_imgs / elapsed if elapsed > 0 else 0
                logger.info(f"  batch {bi+1}: {n_imgs} images ({rate:.0f} img/s)")
    except Exception as e:
        logger.warning(f"  error in chunk: {e}")
        import traceback
        traceback.print_exc()
        torch.cuda.empty_cache()

    # Save per-shard .pt files
    saved = 0
    for url, data in shard_data.items():
        if not data["embs"]:
            continue
        # Extract shard name from URL path
        shard_basename = os.path.basename(url)
        stem = shard_basename.replace(".tar", "")
        out_path = os.path.join(OUTPUT_DIR, f"{stem}.pt")

        all_emb = torch.cat(data["embs"], dim=0)
        all_c = torch.cat(data["coords"], dim=0)
        assert all_emb.shape[0] == len(data["keys"]) == len(data["types"])

        torch.save({"embeddings": all_emb, "coords": all_c,
                    "sample_keys": data["keys"], "image_type": data["types"]},
                   out_path + ".tmp")
        os.rename(out_path + ".tmp", out_path)
        saved += 1

    chunk_dt = time.time() - chunk_t0
    chunk_rate = n_imgs / chunk_dt if chunk_dt > 0 else 0
    elapsed_total = time.time() - total_start
    shards_done = global_shard_offset + saved
    rate_shards = shards_done / elapsed_total * 60 if elapsed_total > 0 else 0
    eta = (total_remaining - shards_done) / rate_shards if rate_shards > 0 else float("inf")

    logger.info(f"  chunk {chunk_idx+1} done: {saved} shards, {n_imgs} imgs "
                f"in {chunk_dt:.0f}s ({chunk_rate:.0f} img/s)")
    logger.info(f"  PROGRESS: {shards_done}/{total_remaining} shards | "
                f"{rate_shards:.1f} shards/min | ETA: {eta:.0f} min")

    del shard_data
    torch.cuda.empty_cache()
    return saved


@torch.inference_mode()
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Load model ──────────────────────────────────────────────────────────
    logger.info(f"Loading {HUB_MODEL} (pretrained=False)...")
    model = torch.hub.load(HUB_REPO, HUB_MODEL, pretrained=False)
    state_dict = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model = model.to(dtype=torch.bfloat16, device=device).eval()

    # ── Compile model ───────────────────────────────────────────────────────
    logger.info("Compiling model with torch.compile(mode='reduce-overhead')...")
    model = torch.compile(model, mode="reduce-overhead")

    logger.info("Warmup: compiling Triton kernels...")
    warmup_t0 = time.time()
    dummy = torch.zeros(BATCH_SIZE, 3, TARGET_SIZE, TARGET_SIZE,
                        dtype=torch.bfloat16, device=device)
    out = model(dummy)
    out_dim = int(out.shape[-1])
    logger.info(f"Warmup done in {time.time()-warmup_t0:.1f}s. output dim = {out_dim}")
    assert out_dim == EXPECTED_DIM, f"expected {EXPECTED_DIM}D, got {out_dim}D"
    del dummy, out
    torch.cuda.empty_cache()

    # ── Discover & resume ───────────────────────────────────────────────────
    shard_map = discover_shards()
    logger.info(f"shards discovered on mounted drives: {len(shard_map)}")
    completed = {os.path.basename(f).replace(".pt", ".tar")
                 for f in glob.glob(os.path.join(OUTPUT_DIR, "*.pt"))}
    remaining = [(name, path) for name, path in sorted(shard_map.items())
                 if name not in completed]
    logger.info(f"completed: {len(completed)} | remaining (mounted): {len(remaining)}")
    if not remaining:
        logger.info("Nothing to do for currently-mounted drives.")
        return

    # ── Interleave across drives for I/O parallelism ────────────────────────
    drive_groups = defaultdict(list)
    for name, path in remaining:
        parts = path.split("/")
        drive = "/".join(parts[:4]) if len(parts) >= 4 else "unknown"
        drive_groups[drive].append((name, path))

    interleaved = []
    drive_iters = {d: iter(shards) for d, shards in drive_groups.items()}
    while drive_iters:
        exhausted = []
        for drive, it in drive_iters.items():
            try:
                interleaved.append(next(it))
            except StopIteration:
                exhausted.append(drive)
        for d in exhausted:
            del drive_iters[d]

    logger.info(f"Drives: {', '.join(f'{d}: {len(s)}' for d, s in drive_groups.items())}")

    # ── Process in multi-shard chunks ───────────────────────────────────────
    total_start = time.time()
    total_saved = 0
    chunks = [interleaved[i:i+CHUNK_SIZE] for i in range(0, len(interleaved), CHUNK_SIZE)]

    for ci, chunk in enumerate(chunks):
        saved = process_chunk(
            model, device, chunk, ci, len(chunks),
            total_saved, len(remaining), total_start)
        total_saved += saved

    total_elapsed = (time.time() - total_start) / 60
    logger.info(f"\nDONE {total_saved} shards in {total_elapsed:.1f} min")
    logger.info("Re-run after mounting the remaining drives to extract the rest.")


if __name__ == "__main__":
    main()
