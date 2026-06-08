"""Inference backend for the landscape-signatures webapp.

Loads DINOv3 ViT-7B16 + the bidirectional phase-1 model once at startup and
keeps them warm in VRAM. Exposes:

  POST /predict      multipart image  ->  per-cluster probability + top-K detail
  GET  /health       JSON readiness

Run with:
    conda activate baukultur_vpr
    python webapp/inference_server.py --port 8766
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import v2 as T

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# Make project root importable
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bidirectional_model.inference import load_model_from_checkpoint  # noqa: E402

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DINOV3_WEIGHTS = ROOT / "models/weights/dinov3_vit7b16_pretrain_lvd1689m-a955f4ea.pth"
CHECKPOINT_PATH = ROOT / "bidirectional_model/checkpoints/phase1/final.pt"
CLUSTERS_JSON = ROOT / "webapp/data/clusters.json"
MEDOIDS_JSON = ROOT / "webapp/data/medoids.json"
TARGET_SIZE = 518
HUB_REPO = "facebookresearch/dinov3"
HUB_MODEL = "dinov3_vit7b16"
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("inference")


# ---------------------------------------------------------------------------
# Globals (populated at startup)
# ---------------------------------------------------------------------------
class State:
    device: torch.device | None = None
    dinov3: torch.nn.Module | None = None
    joint: torch.nn.Module | None = None
    transform = None
    clusters: list[dict] = []
    medoids: dict[int, dict] = {}


STATE = State()


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------
def _build_transform():
    normalize = T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    def transform(img: Image.Image) -> torch.Tensor:
        t = T.ToImage()(img)
        t = T.ToDtype(torch.float32, scale=True)(t)
        if t.shape[1] != TARGET_SIZE or t.shape[2] != TARGET_SIZE:
            t = T.Resize(TARGET_SIZE, interpolation=T.InterpolationMode.BICUBIC, antialias=True)(t)
            t = T.CenterCrop(TARGET_SIZE)(t)
        return normalize(t)

    return transform


def _load_dinov3(device: torch.device) -> torch.nn.Module:
    t0 = time.time()
    log.info("torch.hub.load DINOv3 architecture ...")
    model = torch.hub.load(HUB_REPO, HUB_MODEL, pretrained=False, source="github")
    log.info("loading weights from %s", DINOV3_WEIGHTS)
    sd = torch.load(DINOV3_WEIGHTS, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "model" in sd:
        sd = sd["model"]
    model.load_state_dict(sd, strict=False)
    model = model.to(dtype=torch.bfloat16, device=device).eval()
    log.info("DINOv3 ready in %.1fs", time.time() - t0)
    return model


def _load_joint(device: torch.device):
    t0 = time.time()
    log.info("loading bidirectional checkpoint %s", CHECKPOINT_PATH)
    model, spec, payload = load_model_from_checkpoint(
        str(CHECKPOINT_PATH), map_location=device, head="cluster_softmax"
    )
    log.info(
        "JointModel ready in %.1fs (step %d, spec %s)",
        time.time() - t0,
        payload.get("step", -1),
        payload["config"]["spec_name"],
    )
    return model


def _load_metadata():
    with CLUSTERS_JSON.open() as f:
        STATE.clusters = json.load(f)
    with MEDOIDS_JSON.open() as f:
        for m in json.load(f):
            STATE.medoids[int(m["cluster_id"])] = m


# ---------------------------------------------------------------------------
# Inference path
# ---------------------------------------------------------------------------
@torch.no_grad()
def _embed_image(pil: Image.Image) -> torch.Tensor:
    """Image -> 4096-D L2-normed embedding (1, 4096)."""
    x = STATE.transform(pil).unsqueeze(0).to(STATE.device, dtype=torch.bfloat16)
    feat = STATE.dinov3(x)  # forward should yield CLS feature
    if isinstance(feat, dict):
        feat = feat.get("x_norm_clstoken") or feat.get("cls_token") or feat.get("x")
    feat = feat.float()
    feat = F.normalize(feat, dim=-1)
    return feat  # (1, 4096)


@torch.no_grad()
def _predict(pil: Image.Image, top_k: int = 5) -> dict:
    emb = _embed_image(pil)  # (1, 4096) fp32, L2-normed
    z = STATE.joint.embedding_tower(emb.to(STATE.device, dtype=torch.float32))  # (1, joint_dim) L2-normed
    logits = STATE.joint.head(z)  # (1, n_clusters)
    probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()  # (n_clusters,)
    return _build_response(probs, z, top_k=top_k)


def _build_response(probs: np.ndarray, z: torch.Tensor, top_k: int = 5) -> dict:
    n = len(probs)
    idx_sorted = np.argsort(-probs)
    top_idx = idx_sorted[:top_k].tolist()

    info_by_id = {int(c["cluster_id"]): c for c in STATE.clusters}
    top_clusters = []
    for cid in top_idx:
        meta = info_by_id.get(cid, {})
        med = STATE.medoids.get(cid, {})
        top_clusters.append(
            {
                "cluster_id": int(cid),
                "probability": float(probs[cid]),
                "cluster_size": int(meta.get("cluster_size", 0)),
                "dominant_typology_name": meta.get("dominant_typology_name", "?"),
                "candidate_signature_flag": bool(meta.get("candidate_signature_flag", False)),
                "overall_cluster_confidence": float(meta.get("overall_cluster_confidence") or 0.0),
                "typology_purity": float(meta.get("typology_purity") or 0.0),
                "medoid_image_id": med.get("medoid_image_id"),
                "top_nearest_image_ids": (med.get("top_nearest_image_ids") or [])[:8],
                "spatial_sample_image_ids": (med.get("spatial_sample_image_ids") or [])[:8],
            }
        )

    # Quantize the full probability vector to uint16 to keep the payload small
    # ((p * 65535) rounded). Frontend re-divides by 65535 to get a float.
    quant = (probs * 65535.0).clip(0, 65535).round().astype(np.uint16).tolist()

    return {
        "n_clusters": n,
        "top_clusters": top_clusters,
        "probabilities_q16": quant,         # length-N int array, scale 1/65535
        "joint_embedding": z.squeeze(0).cpu().tolist(),
        "entropy": float(-(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum()),
        "argmax_prob": float(probs.max()),
    }


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(title="Landscape Signatures Predictor")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # local dev; tighten for prod
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def _startup():
    STATE.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("device: %s", STATE.device)
    STATE.transform = _build_transform()
    STATE.dinov3 = _load_dinov3(STATE.device)
    STATE.joint = _load_joint(STATE.device)
    _load_metadata()
    log.info("ready -- n_clusters=%d, n_medoids=%d", len(STATE.clusters), len(STATE.medoids))


@app.get("/health")
def health():
    return {
        "device": str(STATE.device),
        "dinov3_loaded": STATE.dinov3 is not None,
        "joint_loaded": STATE.joint is not None,
        "n_clusters": len(STATE.clusters),
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...), top_k: int = 5):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail=f"not an image (got {file.content_type})")
    try:
        raw = await file.read()
        if len(raw) > 30 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="image too large (>30 MB)")
        pil = Image.open(io.BytesIO(raw)).convert("RGB")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"decode failed: {e}") from e
    t0 = time.time()
    result = _predict(pil, top_k=top_k)
    result["latency_ms"] = round((time.time() - t0) * 1000, 1)
    result["image_size"] = list(pil.size)
    log.info("predict ok  size=%s  top1=#%d (p=%.3f)  in %.0fms",
             pil.size, result["top_clusters"][0]["cluster_id"], result["top_clusters"][0]["probability"],
             result["latency_ms"])
    return JSONResponse(result)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
