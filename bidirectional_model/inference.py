"""Inference helpers for the bidirectional image-context model.

Three things this module supports:

1. Load a trained checkpoint into a fresh ``JointModel``, recovering the
   spec from the stored config so the towers match the trained sizes.
2. Encode batches of image embeddings (``encode_images``) or context dicts
   (``encode_contexts``) onto the joint sphere. ``encode_coords_only`` is a
   thin wrapper for the phase-1 spec that only needs LV95 coords.
3. Build a Swiss-wide LV95 grid for the CH covariate stack (the dense map
   you score after training to visualize cluster fields).

Inference is purely PyTorch + numpy; no pandas / parquet load is needed
unless the caller wants to embed real on-disk rows, in which case the
``build_dataset`` helper from ``data.py`` is the right entry point.
"""

from __future__ import annotations

import dataclasses
import math
import os
from typing import Iterable, Mapping

import numpy as np
import torch

from .data import collate_fn  # noqa: F401  (re-exported for convenience)
from .feature_spec import FeatureSpec, coords_only_feature_spec, default_feature_spec
from .loss import mdn_log_prob
from .model import (
    ClusterSoftmaxHead,
    ContextTower,
    EmbeddingTower,
    JointForward,
    JointModel,
    MDNHead,
    MDNParams,
    OrderedLatent,
    RankHead,
    VMFMixtureHead,
)
from .train import SPEC_FACTORIES, build_model  # noqa: F401  (re-exported)
from .train import TrainConfig
from . import data as _data


# ---------------------------------------------------------------------------
# Checkpoint loading
# ---------------------------------------------------------------------------
def load_model_from_checkpoint(
    ckpt_path: str,
    *,
    map_location: str | torch.device = "cpu",
    head: str = "cluster_softmax",
) -> tuple[JointModel, FeatureSpec, dict]:
    """Restore a ``JointModel`` from a training checkpoint.

    Returns ``(model, spec, payload)`` so callers can inspect ``payload["step"]``
    and ``payload["config"]`` without reloading. The model is in eval mode.
    """
    payload = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    cfg_dict = payload["config"]
    spec = SPEC_FACTORIES[cfg_dict["spec_name"]]()
    # We don't need the optimizer state; rebuild a TrainConfig only to drive
    # `build_model`, since the architectural fields live there.
    cfg = TrainConfig(**{k: v for k, v in cfg_dict.items() if k in TrainConfig.__dataclass_fields__})
    # A checkpoint trained before the density head existed has no such key; force
    # the flag off in that case so build_model() / _density_head() agree and we
    # don't fabricate a phantom head whose weights aren't in the state_dict.
    cfg = dataclasses.replace(cfg, use_density_head=bool(cfg_dict.get("use_density_head", False)))

    def _density_head() -> MDNHead | None:
        # Rebuild the continuous density head exactly as the trainer did, so the
        # state_dict keys line up. Key off the *stored* config dict, not the
        # TrainConfig default: checkpoints trained before this field existed have
        # no density head, so a missing key must mean "no head" (not the new
        # default of True), otherwise we'd fabricate a phantom randomly-init head.
        if not cfg_dict.get("use_density_head", False):
            return None
        return MDNHead(
            in_dim=cfg.joint_dim,
            n_components=cfg_dict.get("density_components", 64),
            hidden_dim=cfg_dict.get("density_hidden", 256),
            # missing key = pre-hedge checkpoint = no hedge component
            hedge=cfg_dict.get("density_hedge", False),
        )

    def _ws4_modules() -> tuple[OrderedLatent | None, RankHead | None]:
        # Mirror build_model for the WS4 modules so head-swap loads don't drop a
        # trained RankHead. Same missing-key-means-off rule as _density_head:
        # pre-WS4 checkpoints have no keys => no modules => state_dict matches.
        ordered = (
            OrderedLatent(
                dim=cfg.joint_dim,
                min_rank=cfg_dict.get("ordered_min_rank", 16),
                geom_p=cfg_dict.get("ordered_geom_p", 0.02),
            )
            if cfg_dict.get("ordered_latent", False)
            else None
        )
        rank_head = (
            RankHead(
                in_dim=cfg.joint_dim,
                hidden_dim=cfg_dict.get("rank_head_hidden", 64),
            )
            if cfg_dict.get("use_rank_head", False)
            else None
        )
        return ordered, rank_head

    if head == "cluster_softmax":
        model = build_model(cfg, spec)
    elif head == "vmf_mixture":
        emb_tower = EmbeddingTower(
            in_dim=cfg.embedding_dim,
            hidden_dims=cfg.embedding_hidden,
            out_dim=cfg.joint_dim,
        )
        ctx_tower = ContextTower(
            spec=spec, hidden_dims=cfg.context_hidden, out_dim=cfg.joint_dim
        )
        # mu must be supplied by caller via `replace_head` after loading;
        # we initialize random here just so state_dict shapes line up. A
        # --no-cluster-head checkpoint stores n_clusters=None: the placeholder
        # shape is arbitrary then (its keys aren't in the state_dict anyway).
        mu_init = torch.randn(cfg.n_clusters or 1, cfg.joint_dim)
        head_mod = VMFMixtureHead(mu_init=mu_init, kappa_init=10.0, learn_mu=False)
        ordered, rank_head = _ws4_modules()
        model = JointModel(
            emb_tower,
            ctx_tower,
            head=head_mod,
            density_head=_density_head(),
            ordered_latent=ordered,
            rank_head=rank_head,
        )
    elif head == "none":
        emb_tower = EmbeddingTower(
            in_dim=cfg.embedding_dim,
            hidden_dims=cfg.embedding_hidden,
            out_dim=cfg.joint_dim,
        )
        ctx_tower = ContextTower(
            spec=spec, hidden_dims=cfg.context_hidden, out_dim=cfg.joint_dim
        )
        ordered, rank_head = _ws4_modules()
        model = JointModel(
            emb_tower,
            ctx_tower,
            head=None,
            density_head=_density_head(),
            ordered_latent=ordered,
            rank_head=rank_head,
        )
    else:
        raise ValueError(f"unknown head kind: {head}")

    # `strict=False` so loading a checkpoint trained with a different head
    # works as long as the towers match. The caller is responsible for
    # initializing the new head (e.g. via medoids for vMF).
    missing, unexpected = model.load_state_dict(payload["model_state"], strict=False)
    if unexpected:
        print(f"[load_model_from_checkpoint] WARNING unexpected keys: {unexpected}")
    if missing and head != "cluster_softmax":
        # Acceptable when swapping heads at inference time.
        print(f"[load_model_from_checkpoint] head re-init: {missing}")

    model.to(map_location)
    model.eval()
    return model, spec, payload


def replace_head_with_vmf(
    model: JointModel,
    *,
    mu_init: torch.Tensor,
    kappa_init: float = 10.0,
    learn_mu: bool = False,
) -> JointModel:
    """Swap the trained ClusterSoftmaxHead for a frozen-mu vMF head.

    This is the production inference path: train with ClusterSoftmaxHead for
    optimization stability, then move to vMF for interpretable per-cluster
    concentration parameters.
    """
    head = VMFMixtureHead(mu_init=mu_init, kappa_init=kappa_init, learn_mu=learn_mu)
    head.to(next(model.parameters()).device)
    model.head = head
    return model


# ---------------------------------------------------------------------------
# Encoders
# ---------------------------------------------------------------------------
@torch.no_grad()
def encode_images(
    model: JointModel,
    embeddings: torch.Tensor | np.ndarray,
    *,
    batch_size: int = 1024,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Push image embeddings through the image tower; return (N, joint_dim) L2-normed."""
    if isinstance(embeddings, np.ndarray):
        embeddings = torch.as_tensor(embeddings)
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    out_chunks: list[torch.Tensor] = []
    for i in range(0, len(embeddings), batch_size):
        chunk = embeddings[i : i + batch_size].to(device=device, dtype=torch.float32)
        out_chunks.append(model.embedding_tower(chunk).cpu())
    return torch.cat(out_chunks, dim=0)


@torch.no_grad()
def encode_contexts(
    model: JointModel,
    batches: Iterable[dict],
    *,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Push a stream of collated context dicts through the context tower.

    Each ``batch`` is expected to look like the output of ``collate_fn`` (or at
    minimum carry ``coords`` + the mappings the tower's spec needs).
    """
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    chunks: list[torch.Tensor] = []
    for batch in batches:
        coords = batch["coords"].to(device)
        nums = {k: v.to(device) for k, v in batch.get("nums", {}).items()}
        num_masks = {k: v.to(device) for k, v in batch.get("num_masks", {}).items()}
        cats = {k: v.to(device) for k, v in batch.get("cats", {}).items()}
        hash_cats = {k: v.to(device) for k, v in batch.get("hash_cats", {}).items()}
        nuisances = {k: v.to(device) for k, v in batch.get("nuisances", {}).items()}
        z = model.context_tower(coords, nums, num_masks, cats, hash_cats, nuisances)
        chunks.append(z.cpu())
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def encode_coords_only(
    model: JointModel,
    coords_normed: torch.Tensor | np.ndarray,
    *,
    batch_size: int = 8192,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Phase-1 convenience: encode bare normed coords through the context tower.

    The spec attached to ``model.context_tower`` must be ``coords_only_feature_spec()``
    (i.e. no numerics / cats / hash / nuisances), otherwise the tower will
    try to look up missing dict entries and raise. We check that up front.
    """
    spec: FeatureSpec = model.context_tower.spec
    if (
        spec.numerics
        or spec.categoricals
        or spec.hash_categoricals
        or spec.nuisance_categoricals
    ):
        raise ValueError(
            "encode_coords_only requires a coords-only spec; got "
            f"{len(spec.numerics)} numerics / {len(spec.categoricals)} cats / "
            f"{len(spec.hash_categoricals)} hash / {len(spec.nuisance_categoricals)} nuisances"
        )
    if isinstance(coords_normed, np.ndarray):
        coords_normed = torch.as_tensor(coords_normed)
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    chunks: list[torch.Tensor] = []
    for i in range(0, len(coords_normed), batch_size):
        chunk = coords_normed[i : i + batch_size].to(device=device, dtype=torch.float32)
        z = model.context_tower(chunk, {}, {}, {}, {}, {})
        chunks.append(z.cpu())
    return torch.cat(chunks, dim=0)


# ---------------------------------------------------------------------------
# Retrieval helpers
# ---------------------------------------------------------------------------
@torch.no_grad()
def top_k_clusters(
    z_img: torch.Tensor,
    model: JointModel,
    *,
    k: int = 5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return top-k cluster ids and scores for each row of ``z_img``.

    Requires the model to have a head attached. Works for both
    ClusterSoftmaxHead and VMFMixtureHead since both return per-cluster logits.
    """
    if model.head is None:
        raise ValueError("model has no head attached; cannot do cluster retrieval")
    logits = model.head(z_img.to(next(model.parameters()).device))
    scores, idx = logits.topk(k, dim=-1)
    return idx.cpu(), scores.cpu()


@torch.no_grad()
def cosine_retrieval(
    query: torch.Tensor,
    bank: torch.Tensor,
    *,
    k: int = 10,
    chunk_size: int = 8192,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-k cosine retrieval ``bank @ query.T``.

    Both query and bank are assumed L2-normed (the towers always normalize).
    The matmul is chunked along the bank axis; note the full (Nb, Q) score
    matrix is still accumulated before top-k, so keep Q modest for huge banks.
    """
    if query.dim() != 2 or bank.dim() != 2:
        raise ValueError("query and bank must be 2-D")
    if query.shape[1] != bank.shape[1]:
        raise ValueError("dim mismatch between query and bank")

    Nb = bank.shape[0]
    all_scores = []
    for start in range(0, Nb, chunk_size):
        end = min(start + chunk_size, Nb)
        block = bank[start:end] @ query.t()  # (chunk, Q)
        # block[i, q] = <bank[start+i], query[q]>
        all_scores.append(block)
    big = torch.cat(all_scores, dim=0)  # (Nb, Q)
    scores, top_rows = big.topk(k, dim=0)
    return top_rows.t().contiguous(), scores.t().contiguous()


# ---------------------------------------------------------------------------
# Swiss grid for the CH-wide covariate stack
# ---------------------------------------------------------------------------
def swiss_grid_lv95(spacing_m: float = 1000.0) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """Regular LV95 grid covering the CH bbox at ``spacing_m`` metres.

    Returns ``(lv95_xy, normed_xy, (n_rows, n_cols))``. The grid is rectangular
    (no Switzerland-polygon mask); callers can clip downstream.
    """
    import sys as _sys
    _sys.path.insert(
        0,
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "graph_pipeline"),
    )
    import config as gp_config  # noqa

    east = np.arange(gp_config.MIN_EASTING, gp_config.MAX_EASTING + 1.0, spacing_m)
    north = np.arange(gp_config.MIN_NORTHING, gp_config.MAX_NORTHING + 1.0, spacing_m)
    EE, NN = np.meshgrid(east, north, indexing="xy")  # (rows, cols)
    n_rows, n_cols = EE.shape
    lv95 = np.stack([EE.ravel(), NN.ravel()], axis=1).astype(np.float64)

    e_mid = 0.5 * (gp_config.MIN_EASTING + gp_config.MAX_EASTING)
    e_half = 0.5 * (gp_config.MAX_EASTING - gp_config.MIN_EASTING)
    n_mid = 0.5 * (gp_config.MIN_NORTHING + gp_config.MAX_NORTHING)
    n_half = 0.5 * (gp_config.MAX_NORTHING - gp_config.MIN_NORTHING)
    normed = np.stack(
        [
            (lv95[:, 0] - e_mid) / e_half,
            (lv95[:, 1] - n_mid) / n_half,
        ],
        axis=1,
    ).astype(np.float32)
    return lv95, normed, (n_rows, n_cols)


@torch.no_grad()
def encode_swiss_grid(
    model: JointModel,
    spacing_m: float = 1000.0,
    *,
    batch_size: int = 8192,
    device: str | torch.device | None = None,
) -> tuple[torch.Tensor, np.ndarray, tuple[int, int]]:
    """Build a CH grid at ``spacing_m`` metres and run it through the context tower.

    Returns ``(z_ctx_grid, lv95_xy, (n_rows, n_cols))`` so callers can both do
    retrieval against the grid and reshape predictions back to an image.
    Requires a coords-only-compatible model (will route through
    ``encode_coords_only``).
    """
    lv95, normed, (n_rows, n_cols) = swiss_grid_lv95(spacing_m)
    z = encode_coords_only(model, normed, batch_size=batch_size, device=device)
    return z, lv95, (n_rows, n_cols)


# ---------------------------------------------------------------------------
# Continuous density: p(location | image) from the MDN head
# ---------------------------------------------------------------------------
@torch.no_grad()
def image_location_density(
    model: JointModel,
    embeddings: torch.Tensor | np.ndarray,
    *,
    batch_size: int = 1024,
    device: str | torch.device | None = None,
) -> MDNParams:
    """Run images through the tower + density head; return batched ``MDNParams``.

    Each row of the returned params is the Gaussian-mixture description of
    ``p(location | image)`` for one image, in normalized LV95 coords. Requires a
    model with a density head attached (load the checkpoint with the head that was
    trained; ``use_density_head`` is read from the stored config).
    """
    if model.density_head is None:
        raise ValueError("model has no density head; reload a density-trained checkpoint")
    if isinstance(embeddings, np.ndarray):
        embeddings = torch.as_tensor(embeddings)
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    logits, means, tril = [], [], []
    for i in range(0, len(embeddings), batch_size):
        chunk = embeddings[i : i + batch_size].to(device=device, dtype=torch.float32)
        z = model.embedding_tower(chunk)
        p = model.density_head(z)
        logits.append(p.logits.cpu())
        means.append(p.means.cpu())
        tril.append(p.scale_tril.cpu())
    return MDNParams(
        logits=torch.cat(logits, 0),
        means=torch.cat(means, 0),
        scale_tril=torch.cat(tril, 0),
    )


@torch.no_grad()
def density_logprob_grid(
    params: MDNParams,
    grid_normed: torch.Tensor | np.ndarray,
    *,
    row: int = 0,
    chunk_size: int = 65536,
) -> torch.Tensor:
    """Evaluate one image's mixture density at every point of a coordinate grid.

    Parameters
    ----------
    params : batched ``MDNParams`` (from ``image_location_density``).
    grid_normed : (G, 2) normalized LV95 coords (e.g. from ``swiss_grid_lv95``).
    row : which image row of ``params`` to evaluate.

    Returns
    -------
    (G,) log-density in nats over the grid — a continuous heatmap, reshape with
    the grid's ``(n_rows, n_cols)`` for plotting.
    """
    if isinstance(grid_normed, np.ndarray):
        grid_normed = torch.as_tensor(grid_normed)
    grid_normed = grid_normed.to(torch.float32)
    if grid_normed.dim() != 2 or grid_normed.shape[1] != 2:
        raise ValueError(f"grid_normed must be (G, 2), got {tuple(grid_normed.shape)}")

    # Slice the single row's params (K, ...) and broadcast across a grid chunk.
    logit_r = params.logits[row]        # (K,)
    mean_r = params.means[row]          # (K, 2)
    tril_r = params.scale_tril[row]     # (K, 2, 2)

    out = torch.empty(grid_normed.shape[0], dtype=torch.float32)
    for s in range(0, grid_normed.shape[0], chunk_size):
        g = grid_normed[s : s + chunk_size]          # (g, 2)
        gn = g.shape[0]
        chunk_params = MDNParams(
            logits=logit_r.unsqueeze(0).expand(gn, -1),
            means=mean_r.unsqueeze(0).expand(gn, -1, -1),
            scale_tril=tril_r.unsqueeze(0).expand(gn, -1, -1, -1),
        )
        out[s : s + gn] = mdn_log_prob(chunk_params, g)
    return out


@torch.no_grad()
def swiss_density_heatmap(
    model: JointModel,
    embedding_row: torch.Tensor | np.ndarray,
    *,
    spacing_m: float = 2000.0,
    device: str | torch.device | None = None,
) -> tuple[torch.Tensor, np.ndarray, tuple[int, int]]:
    """Convenience: one image -> CH-wide log-density heatmap.

    Returns ``(logprob_grid, lv95_xy, (n_rows, n_cols))``. Reshape
    ``logprob_grid`` to ``(n_rows, n_cols)`` to render.
    """
    emb = np.asarray(embedding_row, dtype=np.float32).reshape(1, -1)
    params = image_location_density(model, emb, device=device)
    _lv95, normed, shape = swiss_grid_lv95(spacing_m)
    logp = density_logprob_grid(params, normed, row=0)
    return logp, _lv95, shape


__all__ = [
    "cosine_retrieval",
    "density_logprob_grid",
    "encode_coords_only",
    "encode_contexts",
    "encode_images",
    "encode_swiss_grid",
    "image_location_density",
    "load_model_from_checkpoint",
    "replace_head_with_vmf",
    "swiss_density_heatmap",
    "swiss_grid_lv95",
    "top_k_clusters",
]
