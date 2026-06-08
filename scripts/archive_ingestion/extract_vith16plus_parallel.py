"""
DINOv3 ViT-H+/16 Embedding Extraction — PARALLEL WORKER
=========================================================
Run multiple instances of this script simultaneously to saturate both GPU
VRAM and USB I/O bandwidth.  Each instance takes an EXPLICIT list of .tar
shard paths to process, so there is zero overlap between workers.

The output directory and atomic .tmp→rename write pattern are shared with
the main extract_vith16plus_embeddings.py — both scripts can safely write
to the same OUTPUT_DIR concurrently.

Usage
-----
# Worker 1: shards 0 → 599  (pass absolute paths via a file)
python extract_vith16plus_parallel.py --shard-file /tmp/worker1_shards.txt

# Worker 2: shards 600 → 920
python extract_vith16plus_parallel.py --shard-file /tmp/worker2_shards.txt

# Or specify a shard directory slice by index (0-based, inclusive):
python extract_vith16plus_parallel.py \
    --shard-dir /media/jubooz/External_1/Shards \
    --start 600 --end 920 \
    --worker-id 2

Key env-var overrides (same as main script):
  VITH_BATCH   (default 48  — lower per worker to share VRAM)
  VITH_WORKERS (default 12  — fewer workers per instance)
  VITH_PREFETCH(default 4)
  VITH_CHUNK   (default 40)
"""

import argparse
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

# ── Globals ──────────────────────────────────────────────────────────────────
torch.set_float32_matmul_precision("high")
torch.backends.cudnn.benchmark = True
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

WEIGHTS_PATH = "/home/jubooz/landscape_signatures/models/weights/dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth"
OUTPUT_DIR   = "/home/jubooz/landscape_signatures/training_data_vith16plus"
HUB_REPO     = "facebookresearch/dinov3"
HUB_MODEL    = "dinov3_vith16plus"
EXPECTED_DIM = 1280
TARGET_SIZE  = 518

# Lower defaults per worker so two instances comfortably share 32 GB VRAM
BATCH_SIZE   = int(os.environ.get("VITH_BATCH",    "48"))
NUM_WORKERS  = int(os.environ.get("VITH_WORKERS",  "12"))
PREFETCH     = int(os.environ.get("VITH_PREFETCH", "4"))
CHUNK_SIZE   = int(os.environ.get("VITH_CHUNK",    "40"))

MIN_EASTING, MAX_EASTING   = 2400000.0, 2900000.0
MIN_NORTHING, MAX_NORTHING = 1000000.0, 1350000.0
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

_wgs84_to_lv95 = Transformer.from_crs("epsg:4326", "epsg:2056", always_xy=True)


def normalize_coords_lv95(lat, lon):
    e, n = _wgs84_to_lv95.transform(lon, lat)
    ne = 2.0 * (e - MIN_EASTING) / (MAX_EASTING - MIN_EASTING) - 1.0
    nn_ = 2.0 * (n - MIN_NORTHING) / (MAX_NORTHING - MIN_NORTHING) - 1.0
    return ne, nn_


def fast_draft_transform(img_bytes: bytes) -> torch.Tensor:
    img = Image.open(io.BytesIO(img_bytes))
    img.draft("RGB", (TARGET_SIZE, TARGET_SIZE))
    img.load()
    img = img.convert("RGB")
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
    key   = sample.get("__key__", "")
    url   = sample.get("__url__", "")
    img1  = sample.get("img1.jpg", b"")
    img2  = sample.get("img2.jpg", b"")
    try:
        meta = json.loads(sample.get("meta.json", b"{}"))
    except Exception:
        meta = {}
    try:
        lat = float(meta.get("lat", 0.0))
        lon = float(meta.get("lon", 0.0))
    except Exception:
        lat, lon = 0.0, 0.0
    t1 = fast_draft_transform(img1)
    t2 = fast_draft_transform(img2)
    ne, nn_ = normalize_coords_lv95(lat, lon)
    return t1, t2, ne, nn_, key, url


def collate_fn(batch):
    img1s, img2s, eastings, northings, keys, urls = zip(*batch)
    all_imgs = torch.stack(img1s + img2s, dim=0)
    coords = torch.tensor(list(zip(eastings, northings)) * 2, dtype=torch.float32)
    sample_keys = list(keys) + list(keys)
    image_types = ["img1"] * len(keys) + ["img2"] * len(keys)
    return all_imgs, coords, sample_keys, image_types, list(urls)


# ── GPU helpers ───────────────────────────────────────────────────────────────
_gpu_mean = _gpu_std = None

def gpu_preprocess(imgs_uint8, device):
    global _gpu_mean, _gpu_std
    if _gpu_mean is None:
        _gpu_mean = IMAGENET_MEAN.to(device=device, dtype=torch.bfloat16)
        _gpu_std  = IMAGENET_STD.to(device=device, dtype=torch.bfloat16)
    imgs = imgs_uint8.to(device=device, non_blocking=True)
    imgs = imgs.to(dtype=torch.bfloat16).div_(255.0)
    imgs.sub_(_gpu_mean).div_(_gpu_std)
    return imgs


class AsyncPrefetcher:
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
                  global_saved, total_remaining, total_start, logger, worker_id):
    shard_paths = [p for _, p in shard_list]
    logger.info(f"\n{'='*60}")
    logger.info(f"[W{worker_id}] CHUNK {chunk_idx+1}/{total_chunks}: {len(shard_list)} shards")
    logger.info(f"{'='*60}")
    chunk_t0 = time.time()

    dataset = (
        wds.WebDataset(shard_paths, shardshuffle=False, empty_check=False,
                       handler=wds.warn_and_continue)
        .map(decode_sample_raw, handler=wds.warn_and_continue)
    )
    dl = torch.utils.data.DataLoader(
        dataset, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS,
        collate_fn=collate_fn, pin_memory=True, prefetch_factor=PREFETCH)

    shard_data = defaultdict(lambda: {"embs": [], "coords": [], "keys": [], "types": []})
    n_imgs = 0

    try:
        prefetcher = AsyncPrefetcher(dl, device)
        for bi, (imgs_bf16, coords, skeys, stypes, urls) in enumerate(prefetcher):
            emb = F.normalize(model(imgs_bf16), p=2, dim=-1).cpu()
            B = len(urls)
            for j in range(B):
                url = urls[j]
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
                logger.info(f"  [W{worker_id}] batch {bi+1}: {n_imgs} images ({rate:.0f} img/s)")
    except Exception as e:
        logger.warning(f"  [W{worker_id}] error in chunk: {e}")
        import traceback; traceback.print_exc()
        torch.cuda.empty_cache()

    saved = 0
    for url, data in shard_data.items():
        if not data["embs"]:
            continue
        stem = os.path.basename(url).replace(".tar", "")
        out_path = os.path.join(OUTPUT_DIR, f"{stem}.pt")
        all_emb = torch.cat(data["embs"], dim=0)
        all_c   = torch.cat(data["coords"], dim=0)
        torch.save({"embeddings": all_emb, "coords": all_c,
                    "sample_keys": data["keys"], "image_type": data["types"]},
                   out_path + ".tmp")
        os.rename(out_path + ".tmp", out_path)
        saved += 1

    chunk_dt = time.time() - chunk_t0
    rate = n_imgs / chunk_dt if chunk_dt > 0 else 0
    total_elapsed = time.time() - total_start
    done = global_saved + saved
    rate_s = done / total_elapsed * 60 if total_elapsed > 0 else 0
    eta = (total_remaining - done) / rate_s if rate_s > 0 else float("inf")

    logger.info(f"  [W{worker_id}] chunk {chunk_idx+1} done: {saved} shards, {n_imgs} imgs "
                f"in {chunk_dt:.0f}s ({rate:.0f} img/s)")
    logger.info(f"  [W{worker_id}] PROGRESS: {done}/{total_remaining} shards | "
                f"{rate_s:.1f} shards/min | ETA: {eta:.0f} min")
    del shard_data
    torch.cuda.empty_cache()
    return saved


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description="Parallel ViT-H/16+ embedding worker")
    parser.add_argument("--shard-file", type=str, default=None,
                        help="Path to a text file with one shard .tar path per line")
    parser.add_argument("--shard-dir", type=str, default=None,
                        help="Directory to glob for *.tar shards")
    parser.add_argument("--start", type=int, default=0,
                        help="Start index into sorted shard list (0-based, inclusive)")
    parser.add_argument("--end", type=int, default=None,
                        help="End index into sorted shard list (exclusive). Default: all.")
    parser.add_argument("--worker-id", type=int, default=1,
                        help="Worker ID for log labelling (default: 1)")
    args = parser.parse_args()

    worker_id = args.worker_id
    log_file = f"extract_vith16plus_worker{worker_id}.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout),
                  logging.FileHandler(log_file)])
    logger = logging.getLogger(__name__)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Build shard list ──────────────────────────────────────────────────────
    if args.shard_file:
        with open(args.shard_file) as f:
            all_paths = [l.strip() for l in f if l.strip()]
    elif args.shard_dir:
        all_paths = sorted(glob.glob(os.path.join(args.shard_dir, "*.tar")))
    else:
        parser.error("Provide --shard-file or --shard-dir")

    end_idx = args.end if args.end is not None else len(all_paths)
    all_paths = all_paths[args.start:end_idx]
    logger.info(f"[W{worker_id}] {len(all_paths)} total shards in assigned slice")

    # ── Filter already-completed ──────────────────────────────────────────────
    completed = {os.path.basename(f).replace(".pt", ".tar")
                 for f in glob.glob(os.path.join(OUTPUT_DIR, "*.pt"))}
    remaining = [(os.path.basename(p), p) for p in all_paths
                 if os.path.basename(p) not in completed]
    logger.info(f"[W{worker_id}] completed: {len(all_paths)-len(remaining)} | remaining: {len(remaining)}")
    if not remaining:
        logger.info(f"[W{worker_id}] Nothing to do.")
        return

    # ── Load + compile model ──────────────────────────────────────────────────
    logger.info(f"[W{worker_id}] Loading {HUB_MODEL}...")
    model = torch.hub.load(HUB_REPO, HUB_MODEL, pretrained=False)
    sd = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(sd)
    model = model.to(dtype=torch.bfloat16, device=device).eval()

    logger.info(f"[W{worker_id}] Compiling with torch.compile(mode='reduce-overhead')...")
    model = torch.compile(model, mode="reduce-overhead")

    logger.info(f"[W{worker_id}] Warmup...")
    dummy = torch.zeros(BATCH_SIZE, 3, TARGET_SIZE, TARGET_SIZE,
                        dtype=torch.bfloat16, device=device)
    out = model(dummy)
    assert out.shape[-1] == EXPECTED_DIM, f"dim mismatch: {out.shape[-1]}"
    logger.info(f"[W{worker_id}] Warmup done. output dim = {out.shape[-1]}")
    del dummy, out
    torch.cuda.empty_cache()

    # ── Process chunks ────────────────────────────────────────────────────────
    total_start = time.time()
    total_saved = 0
    chunks = [remaining[i:i+CHUNK_SIZE] for i in range(0, len(remaining), CHUNK_SIZE)]

    for ci, chunk in enumerate(chunks):
        saved = process_chunk(model, device, chunk, ci, len(chunks),
                              total_saved, len(remaining), total_start, logger, worker_id)
        total_saved += saved

    total_elapsed = (time.time() - total_start) / 60
    logger.info(f"\n[W{worker_id}] DONE {total_saved} shards in {total_elapsed:.1f} min")


if __name__ == "__main__":
    main()
