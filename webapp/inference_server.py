"""Inference backend for the landscape-signatures webapp.

Loads DINOv3 ViT-7B16 + the bidirectional **phase-6 structured-sphere model of
record** (phase6_structured/best_val_nll.pt: scaled backbone + MDN field +
veg/arch semantic blocks on native4096, K=116, held-out clu_acc 0.833 — the best
of any phase; override via --checkpoint / BIDIR_CHECKPOINT) once at startup and
keeps them warm in VRAM. Exposes:

  POST /predict      multipart image  ->  continuous location field + per-community
                                          probability + top-K detail
  GET  /field_grid   JSON: the static Swiss grid (lon/lat) the field is sampled on
  GET  /health       JSON readiness

Two model outputs are returned per image:
  * ``field_w`` — the model's PRIMARY output: the continuous location field
    p(location | image) from the MDN density head, sampled on the Swiss grid
    (quantized log-density). This is "where in Switzerland does this scene belong".
  * per-community probability — the Map-B **cluster head**, an interpretive ANCHOR
    OVERLAY over the continuum (not the primary output).

NOTE: loading DINOv3-7B is GPU-heavy; start this only when a GPU window is free.

Run with:
    conda activate baukultur_vpr
    python webapp/inference_server.py --port 8766 [--checkpoint PATH]
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import os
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

from bidirectional_model.inference import (  # noqa: E402
    density_logprob_grid,
    load_model_from_checkpoint,
    swiss_grid_lv95,
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DINOV3_WEIGHTS = ROOT / "models/weights/dinov3_vit7b16_pretrain_lvd1689m-a955f4ea.pth"
CHECKPOINT_PATH = Path(os.environ.get(
    "BIDIR_CHECKPOINT",
    ROOT / "bidirectional_model/checkpoints/phase6_structured/best_val_nll.pt",
))
CLUSTERS_JSON = ROOT / "webapp/data/clusters.json"
MEDOIDS_JSON = ROOT / "webapp/data/medoids.json"
TARGET_SIZE = 518
# The continuous location field p(location|image) is sampled on a regular LV95
# grid at this spacing (m). 3 km => ~8.6k cells over the CH bbox: cheap to
# evaluate (one MDN forward) and small to ship (one uint8 per cell per request).
FIELD_SPACING_M = 3000.0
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
    # Continuous-field grid (built once at startup)
    grid_normed: torch.Tensor | None = None      # (G, 2) normalized LV95, on device
    grid_lon: list[float] = []                    # (G,) WGS84 lon for the webapp
    grid_lat: list[float] = []                    # (G,) WGS84 lat
    grid_shape: tuple[int, int] = (0, 0)
    norm_affine: tuple | None = None              # normalized -> LV95 (sx, cx, sy, cy)
    tf_wgs = None                                 # pyproj LV95 -> WGS84 transformer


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


def _build_field_grid(device: torch.device):
    """Sample the Swiss LV95 grid the MDN field is evaluated on, and pre-convert
    it to WGS84 lon/lat so the webapp (a deck MapView) can draw it directly.

    The grid is static: only the per-image density weights change per request.
    If pyproj is unavailable the field is simply disabled (predict still returns
    the cluster head) — the webapp treats a missing grid as "field off".
    """
    lv95, normed, shape = swiss_grid_lv95(FIELD_SPACING_M)
    try:
        from pyproj import Transformer
        tf = Transformer.from_crs("EPSG:2056", "EPSG:4326", always_xy=True)
        lon, lat = tf.transform(lv95[:, 0], lv95[:, 1])
    except Exception as e:  # pyproj missing / proj-data issue -> field off
        log.warning("field grid disabled (no lon/lat transform): %s", e)
        return
    STATE.grid_normed = torch.as_tensor(normed, dtype=torch.float32, device=device)
    STATE.grid_lon = np.asarray(lon, dtype=np.float32).round(5).tolist()
    STATE.grid_lat = np.asarray(lat, dtype=np.float32).round(5).tolist()
    STATE.grid_shape = (int(shape[0]), int(shape[1]))
    # normalized-coords -> LV95 affine (exact; fitted from the grid pair) + the
    # WGS84 transformer — used to place the MDN mixture MODES on the map
    A = np.vstack([normed[:, 0], np.ones(len(normed))]).T
    sx, cx = np.linalg.lstsq(A, lv95[:, 0], rcond=None)[0]
    Ay = np.vstack([normed[:, 1], np.ones(len(normed))]).T
    sy, cy = np.linalg.lstsq(Ay, lv95[:, 1], rcond=None)[0]
    STATE.norm_affine = (float(sx), float(cx), float(sy), float(cy))
    STATE.tf_wgs = tf
    log.info("field grid ready: %d cells @ %.0fm (%dx%d); norm affine sx=%.0f sy=%.0f",
             len(STATE.grid_lon), FIELD_SPACING_M, shape[0], shape[1], sx, sy)


@torch.no_grad()
def _field_weights(z: torch.Tensor) -> list[int] | None:
    """The continuous location field p(location|image), sampled on the Swiss grid.

    Returns a per-cell uint8 (0-255) linear map of the grid log-density (min->0,
    max->255) aligned to STATE.grid_lon/lat, or None if the model has no density
    head / the grid is disabled. Linear-in-log keeps the whole field visible
    (a plain exp() collapses a sharp field to one cell); the webapp gamma-adjusts
    with its intensity slider.
    """
    if STATE.joint.density_head is None or STATE.grid_normed is None:
        return None
    params = STATE.joint.density_head(z)                       # batched, row 0 = our image
    logp = density_logprob_grid(params, STATE.grid_normed, row=0)   # (G,) nats
    logp = logp.float()
    lo = torch.quantile(logp, 0.02)                           # robust floor (ignore -inf tails)
    hi = logp.max()
    w = ((logp - lo) / torch.clamp(hi - lo, min=1e-6)).clamp(0, 1)
    return (w * 255.0).round().to(torch.uint8).cpu().tolist()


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
def _top_modes(z: torch.Tensor, k: int = 10) -> list | None:
    """PLONK-style location prediction: the MDN mixture's top modes for this
    image as (lon, lat, weight, sigma_km). Multiple modes are the honest output
    of a multimodal field — a look that exists in several valleys yields
    several candidates. This is the PRIMARY Predict readout; the dense field
    raster is disabled until its rendering is properly tooled (?field=1 keeps
    the raw grid weights reachable for that work)."""
    if STATE.joint.density_head is None or STATE.tf_wgs is None or STATE.norm_affine is None:
        return None
    p = STATE.joint.density_head(z)
    w = torch.softmax(p.logits[0].float(), dim=-1).cpu().numpy()          # (K,)
    means = p.means[0].float().cpu().numpy()                              # (K, 2) normalized (E, N)
    L = p.scale_tril[0].float().cpu().numpy()                             # (K, 2, 2)
    sx, cx, sy, cy = STATE.norm_affine
    east = means[:, 0] * sx + cx
    north = means[:, 1] * sy + cy
    lon, lat = STATE.tf_wgs.transform(east, north)
    cov = L @ np.swapaxes(L, 1, 2)
    sig_m = np.sqrt(0.5 * (cov[:, 0, 0] * sx * sx + cov[:, 1, 1] * sy * sy))
    order = np.argsort(-w)[:k]
    return [{"lon": round(float(lon[i]), 5), "lat": round(float(lat[i]), 5),
             "weight": round(float(w[i]), 4), "sigma_km": round(float(sig_m[i]) / 1000.0, 1)}
            for i in order]


@torch.no_grad()
def _predict(pil: Image.Image, top_k: int = 5, want_field: bool = False) -> dict:
    emb = _embed_image(pil)  # (1, 4096) fp32, L2-normed
    z = STATE.joint.embedding_tower(emb.to(STATE.device, dtype=torch.float32))  # (1, joint_dim) L2-normed
    logits = STATE.joint.head(z)  # (1, n_clusters)
    probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()  # (n_clusters,)
    resp = _build_response(probs, z, top_k=top_k)
    resp["modes"] = _top_modes(z)                # PRIMARY: p(location|image) mixture modes
    if want_field:                               # dense grid weights only on request
        resp["field_w"] = _field_weights(z)
    return resp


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
    _build_field_grid(STATE.device)
    log.info("ready -- n_clusters=%d, n_medoids=%d, field_cells=%d",
             len(STATE.clusters), len(STATE.medoids), len(STATE.grid_lon))


@app.get("/health")
def health():
    return {
        "device": str(STATE.device),
        "dinov3_loaded": STATE.dinov3 is not None,
        "joint_loaded": STATE.joint is not None,
        "checkpoint": CHECKPOINT_PATH.parent.name,
        "n_clusters": len(STATE.clusters),
        "field": STATE.grid_normed is not None and STATE.joint is not None
        and STATE.joint.density_head is not None,
        "field_cells": len(STATE.grid_lon),
    }


@app.get("/field_grid")
def field_grid():
    """Static grid the continuous field is sampled on (fetched once by the webapp)."""
    if STATE.grid_normed is None:
        raise HTTPException(status_code=404, detail="field grid disabled (no pyproj)")
    return {
        "lon": STATE.grid_lon,
        "lat": STATE.grid_lat,
        "spacing_m": FIELD_SPACING_M,
        "shape": list(STATE.grid_shape),
        "n": len(STATE.grid_lon),
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...), top_k: int = 5, field: int = 0):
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
    result = _predict(pil, top_k=top_k, want_field=bool(field))
    result["latency_ms"] = round((time.time() - t0) * 1000, 1)
    result["image_size"] = list(pil.size)
    m0 = (result.get("modes") or [{}])[0]
    log.info("predict ok  size=%s  mode1=(%s, %s, w=%s)  top1=#%d  in %.0fms",
             pil.size, m0.get("lat"), m0.get("lon"), m0.get("weight"),
             result["top_clusters"][0]["cluster_id"], result["latency_ms"])
    return JSONResponse(result)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--checkpoint", default=None, help="override bidirectional checkpoint (default: phase6_structured/best_val_nll.pt)")
    args = ap.parse_args()
    if args.checkpoint:
        global CHECKPOINT_PATH
        CHECKPOINT_PATH = Path(args.checkpoint)
    log.info("checkpoint: %s", CHECKPOINT_PATH)
    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
