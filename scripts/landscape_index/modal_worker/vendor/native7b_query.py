"""Native DINOv3-7B query encoder reproducing the archived descriptor (scripts/archive_ingestion/extract_7b_embeddings.py).

Archive recipe: PIL RGB -> torchvision v2 ToImage/ToDtype(scale=True) -> if not 518x518: Resize(518, bicubic,
antialias=True) + CenterCrop(518) -> ImageNet mean/std -> dinov3_vit7b16 with bf16 weights, bf16 forward (no
autocast) -> model(x) (= final-norm class token) -> L2.  The archive ran on CUDA with torch.compile; this CPU path is
not bit-identical and its difference is measured by query_feasibility.py.

Memory: the model is built on the meta device and filled from the memory-mapped float32 checkpoint (assign=True),
then cast once to bfloat16, so a 27 GB float32 copy is never allocated.
"""
from __future__ import annotations

import hashlib
import io
import resource
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path("/home/jubooz/landscape_signatures")
WEIGHTS = REPO / "models/weights/dinov3_vit7b16_pretrain_lvd1689m-a955f4ea.pth"
TARGET = 518
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
CONTRACT = "dinov3-vit7b16-518-bf16-cls-l2-v1"


def rss_gib():
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 2 ** 20
    return float("nan")


def peak_rss_gib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20


def load(threads=4, device="cpu"):
    """device 'cuda' requires a prior gpu_admission.admit() (CUDA_VISIBLE_DEVICES pinned to the admitted card)."""
    import torch
    torch.set_num_threads(threads)
    sys.path.insert(0, str(REPO / "tools/dinov3"))
    from dinov3.hub.backbones import dinov3_vit7b16
    t = time.time()
    with torch.device("meta"):
        model = dinov3_vit7b16(pretrained=False)
    sd = torch.load(WEIGHTS, map_location="cpu", mmap=True, weights_only=True)
    model.load_state_dict(sd, strict=True, assign=True)
    model = model.to(dtype=torch.bfloat16, device=device).eval()
    del sd
    info = dict(load_seconds=time.time() - t, rss_gib_after_load=rss_gib(), peak_rss_gib=peak_rss_gib(), device=str(device))
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
        info.update(vram_allocated_gib=torch.cuda.memory_allocated() / 2 ** 30, device_name=torch.cuda.get_device_name(0))
    return model, info


def transform(blob):
    import torch
    from PIL import Image
    from torchvision.transforms import v2 as T
    img = Image.open(io.BytesIO(blob)).convert("RGB")
    t = T.ToImage()(img)
    t = T.ToDtype(torch.float32, scale=True)(t)
    if not (t.shape[1] == TARGET and t.shape[2] == TARGET):
        t = T.Resize(TARGET, interpolation=T.InterpolationMode.BICUBIC, antialias=True)(t)
        t = T.CenterCrop(TARGET)(t)
    return T.Normalize(mean=MEAN, std=STD)(t)


def encode(model, blob):
    import torch
    t0 = time.time()
    x = transform(blob).unsqueeze(0)
    t1 = time.time()
    dev = next(model.parameters()).device
    with torch.inference_mode():
        cls = model(x.to(device=dev, dtype=torch.bfloat16)).float()[0]
        if dev.type == "cuda":
            torch.cuda.synchronize()
    t2 = time.time()
    v = cls.cpu().numpy()
    if not np.isfinite(v).all() or np.linalg.norm(v) == 0:
        raise ValueError("invalid native 7B descriptor")
    return v / np.linalg.norm(v), dict(preprocess_s=t1 - t0, forward_s=t2 - t1,
                                       input_sha256=hashlib.sha256(blob).hexdigest())
