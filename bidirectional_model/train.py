"""Training loop for the bidirectional image-context model.

This trains the backbone of the continuous Swiss landscape-signature field
(overview.md sec.6): the context tower uses ``coords_only_feature_spec()`` (only
Fourier-encoded LV95 coords — honoring the sec.6.4 leakage contract, which
forbids location-derived geodata/LABES from conditioning the image->location
direction). The objective combines three terms:

  - symmetric InfoNCE on the joint sphere (builds the continuous manifold; the
    geo-Gaussian soft target encourages geographically near images to sit near
    each other, i.e. a smooth field);
  - a continuous mixture-density NLL (``MDNHead``) giving exactly-evaluable
    p(location | image) over R^2 — the field as a differentiable density;
  - a Map-B cluster-CE head over the canonical reference Leiden clusters.
    **Demoted per WS4**: an optional interpretive overlay (anchors on the
    continuum), droppable via ``--no-cluster-head``; never the primary output.

Flag-gated WS4 terms (all default OFF; defaults are byte-identical to the
legacy backbone): the WS1-parameterized ordered latent + location-conditioned
rank head (``--ordered-latent``, ``--rank-head``), WS2a localizability as
density-spread supervision (``--spread-weight``) and as an adaptive geo kernel
(``--adaptive-geo-sigma``), WS2b gradient-field edge preservation
(``--edge-weight``), and the partition-ensemble co-association/stability terms.

Two hard gates run before any step (CLAUDE.md / future_work.md WS4):
  - F8: the dataset layer refuses unrepaired manifests and pre-repair encoder
    caches (see ``data.require_alignment_repair`` / provenance stamps);
  - §6.3: training refuses to start without a PASSING ``eval_field`` report
    (the landscape-vs-coverage go/no-go); override only via
    ``--allow-unverified-field`` for debug runs.

A discrete grid-softmax is deliberately NOT used (it breaks differentiability at
cell boundaries). Flow matching is an escalation only (not implemented here).

Usage (after `fit_and_save_encoders` has been run once for the chosen spec)::

    python -m bidirectional_model.train \\
        --spec coords_only \\
        --batch-size 256 \\
        --num-steps 50000 \\
        --val-every 1000 \\
        --ckpt-dir bidirectional_model/checkpoints/phase1

Resume::

    python -m bidirectional_model.train --resume <ckpt.pt> --num-steps 50000

The script is deliberately single-process / single-GPU. Distributed training
can be added later; for a 7.2M-row in-memory dataset on one consumer GPU
(a 5090 in practice) the bottleneck is the model forward, not data loading.

Train/val split: ``spatial_block_split`` (buffered spatial blocks) is the
split of record; the legacy ``burst`` split leaks co-located captures
(2026-07-06 audit finding 1) and exists only to reproduce old checkpoints.
The geo-Gaussian soft target is metric since the same audit (``--geo-sigma-m``,
metres, isotropic on the ground).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from .data import (
    BatchIterator,
    LandscapeDataset,
    PrefetchingBatchIterator,
    StratifiedBurstAwareBatchSampler,
    build_dataset,
    collate_fn,  # noqa: F401  (kept exported for callers that still want DataLoader path)
    gp_config,
)
from .feature_spec import (
    FeatureSpec,
    coords_hires_feature_spec,
    coords_only_feature_spec,
    default_feature_spec,
)
from .loss import JointLoss, JointLossConfig
from .ensemble import load_partition_ensemble, native_preferring_weight
from .model import (
    ClusterSoftmaxHead,
    ContextTower,
    EmbeddingTower,
    JointModel,
    MDNHead,
    OrderedLatent,
    RankHead,
    TextureHead,
    StabilityHead,
)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
SPEC_FACTORIES = {
    "coords_only": coords_only_feature_spec,
    "coords_hires": coords_hires_feature_spec,
    "default": default_feature_spec,
}


@dataclass
class TrainConfig:
    spec_name: str = "coords_only"
    # None = infer K from the active reference label file (max id + 1). The
    # labels follow REDUCTION_TAG (native4096 for the canonical raw clustering;
    # unset = the legacy pca256 baseline, which infers to the familiar 157).
    n_clusters: int | None = None

    # Architecture
    embedding_dim: int = 4096
    joint_dim: int = 256
    embedding_hidden: tuple[int, ...] = (1024, 512)
    context_hidden: tuple[int, ...] = (512, 512)
    # Map-B Leiden head — DEMOTED to an optional interpretive overlay (WS4).
    # True keeps the legacy objective byte-identical; --no-cluster-head drops it.
    use_cluster_head: bool = True

    # WS1-parameterized adaptive latent (future_work.md WS4). Default OFF =
    # the fixed-width joint sphere, byte-identical to the legacy backbone.
    ordered_latent: bool = False
    ordered_min_rank: int = 16
    ordered_geom_p: float = 0.02
    use_rank_head: bool = False
    rank_head_hidden: int = 64
    rank_weight: float = 0.0          # WS1 local-ID supervision on the rank head

    # WS2 supervision (location-derived => location-side / output-side only).
    spread_weight: float = 0.0        # WS2a localizability -> density spread
    spread_pairs: int = 4096
    edge_weight: float = 0.0          # WS2b gradient field -> edge preservation
    edge_max_dist_m: float = 2000.0
    adaptive_geo_sigma: bool = False  # WS2a localizability-adaptive geo kernel
    adaptive_geo_strength: float = 1.0

    # §6.3 landscape-vs-coverage gate: path to the eval_field JSON report that
    # must PASS before training starts (see check_field_gate).
    field_report: str = "bidirectional_model/eval/field_report.json"
    allow_unverified_field: bool = False

    # Loss
    info_nce_weight: float = 1.0
    cluster_ce_weight: float = 0.3
    # Geo-Gaussian soft-target bandwidth in METRES (the kernel is built from
    # LV95 coords, isotropic on the ground). Replaces the pre-2026-07-06
    # `geo_sigma` (normed units), which was 1.43x anisotropic: 0.01 normed
    # meant 2.5 km east-west but only 1.75 km north-south (audit finding 2).
    geo_sigma_m: float | None = 2500.0

    # Continuous mixture-density head (the field as a differentiable density).
    use_density_head: bool = True
    density_components: int = 64
    density_hidden: int = 256
    # Learned hedge component (phase-4): the MDN owns its own broad
    # "can't localize" mass — bounds held-out NLL in training. Default OFF
    # so pre-hedge checkpoints reconstruct exactly (missing key = off).
    density_hedge: bool = False
    # lambda_density on the MDN-NLL term. Active only when use_density_head=True.
    density_weight: float = 1.0
    # v2 retrain (§B2 item 1): interval-coverage calibration term on the MDN —
    # targets the standing cov@90 ~0.69 -> 0.90 open item. Default 0.0 keeps the
    # objective byte-identical; needs the density head. The complementary
    # POST-HOC route (variance-temperature scaling fit on val) lives in
    # eval_field --calibrate-density; both are part of the v2 retrain lane.
    cov_calib_weight: float = 0.0
    cov_calib_samples: int = 64

    # Ensemble co-association + stability (overview.md sec.6.7). All default OFF so
    # the objective is byte-identical to the current backbone unless enabled.
    # Setting coassoc_weight>0 or (use_stability_head and stability_weight>0) loads
    # the partition ensemble and adds the corresponding term(s).
    coassoc_weight: float = 0.0
    coassoc_tau: float = 0.2
    use_stability_head: bool = False
    stability_weight: float = 0.0
    stability_hidden: int = 128
    # Partition-ensemble selection. Glob(s) under graph_pipeline outputs, optional
    # exclusions (e.g. a half-written run), and the weight given to diagnostic
    # (non-native) baselines relative to the canonical native runs.
    ensemble_globs: tuple[str, ...] = ("leiden_*.npy",)
    ensemble_exclude: tuple[str, ...] = ()
    ensemble_baseline_weight: float = 0.25

    # Texture composition aux target (TextureHead). Default OFF = byte-identical.
    # Makes pattern composition (co-varying with culture + geography) a load-bearing
    # signature dimension; leakage-safe (z_img -> composition axes, target-only).
    use_texture_head: bool = False
    texture_weight: float = 0.0
    texture_axes: int = 6
    texture_hidden: int = 256
    # Architecture aux head (the buildings twin of the texture head; targets =
    # data.ARCH_AXES building attributes, ~1.6M supervised rows). Default OFF.
    use_arch_head: bool = False
    arch_weight: float = 0.0
    arch_axes: int = 4
    arch_hidden: int = 256

    # Structured sphere (phase-6): first-class, controllable veg/arch axes of the
    # LEARNED sphere. Block heads read only their slice + predict the subspace coords
    # (dense aux veg_coords/arch_coords); arch masked to building-present; a GRL source
    # adversary strips capture-source from the arch block. Default OFF = byte-identical.
    structured_sphere: bool = False
    veg_block_dims: int = 32
    arch_block_dims: int = 48
    block_head_hidden: int = 128
    block_veg_target: int = 16      # = B_veg dim
    block_arch_target: int = 48     # = B_arch_perp dim
    veg_block_weight: float = 0.0
    arch_block_weight: float = 0.0
    # v2 character heads: multi-task the veg/arch blocks with NEW patch-pooled
    # "character" targets read from the SAME block slices. Default OFF => byte-identical.
    use_veg_char_head: bool = False
    veg_char_weight: float = 0.0
    veg_char_target: int = 8
    use_arch_char_head: bool = False
    arch_char_weight: float = 0.0
    arch_char_target: int = 16
    source_adv_weight: float = 0.0
    source_adv_hidden: int = 64
    source_adv_lambda: float = 1.0
    n_sources: int = 6
    # phase-6b: learned uncertainty weighting of block terms (auto-tunes the block
    # weights + scales to new categories) + DANN λ-ramp for the source adversary
    # (grow reversal 0->max over training; a constant λ fights the block before it
    # forms — phase-6 plateaued source_adv_acc at ~0.30 vs chance 0.167).
    uncertainty_weight_blocks: bool = False
    source_adv_lambda_ramp: bool = False
    source_adv_lambda_max: float = 3.0
    # phase-6c: supervise the blocks on SOURCE-RESIDUALIZED subspace coords (the
    # linear per-source signal removed from the TARGET), so faithful block
    # prediction is source-invariant by construction and the adversary is only a
    # light nonlinear cleanup. Phase-6b showed a source-laden target + adversary
    # is a losing tug-of-war (source_adv_acc rose to 0.38 as block fit -> perfect).
    residualize_source_targets: bool = False

    # Optimization. Default B=2048 saturates the 5090 (~395 step/s pure
    # compute) and gives a 2048-way contrastive signal per step, comfortably
    # in the regime where InfoNCE accuracy is meaningful for retrieval.
    batch_size: int = 2048
    num_steps: int = 50_000
    lr: float = 1e-3
    weight_decay: float = 0.01
    warmup_steps: int = 1_000
    grad_clip: float = 1.0

    # Sampling
    sampler_oversample: float = 1.5
    sampler_weight_cap: float = 50.0
    val_fraction: float = 0.02
    # Train/val split. "spatial_block" (default) holds out whole spatial blocks
    # with a buffer ring dropped from train — the split of record since the
    # 2026-07-06 audit measured that the legacy "burst" split leaks: 61% of
    # rows share their 50 m cell with another burst (co-located captures from
    # different passes/providers), so most burst-val rows had a <=50 m twin in
    # train. "burst" reproduces the legacy split (phase-1/phase-2 checkpoints).
    split_mode: str = "spatial_block"
    split_block_m: float = 2000.0
    split_buffer_m: float = 1000.0

    # Logging / checkpointing
    val_every: int = 500
    log_every: int = 25
    ckpt_every: int = 2_000
    ckpt_dir: str = "bidirectional_model/checkpoints/phase1"

    # Hardware
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp: bool = True
    # Prefetch is OFF by default: with float16 PCIe transfers the fetch step
    # is ~10 ms and the GIL contention from a worker thread costs more than
    # it saves. Only re-enable if your memmap is on a slow device.
    prefetch_depth: int = 0

    seed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def required_aux_targets(self) -> tuple[str, ...]:
        """Aux supervision columns the enabled terms need (data.AUX_TARGET_NAMES)."""
        names: list[str] = []
        if self.spread_weight > 0.0 or self.adaptive_geo_sigma:
            names.append("localizability")
        if self.edge_weight > 0.0:
            names.append("gradient")
        if self.rank_weight > 0.0:
            names.append("local_id")
        if self.use_texture_head and self.texture_weight > 0.0:
            names.append("texture")
        if self.use_arch_head and self.arch_weight > 0.0:
            names.append("arch")
        if self.structured_sphere:
            if self.veg_block_weight > 0.0:
                names.append("veg_coords")
            if self.arch_block_weight > 0.0:
                names.append("arch_coords")
            if self.source_adv_weight > 0.0:
                names.append("source_id")
            if self.use_veg_char_head and self.veg_char_weight > 0.0:
                names.append("veg_char")
            if self.use_arch_char_head and self.arch_char_weight > 0.0:
                names.append("arch_char")
        return tuple(names)


# ---------------------------------------------------------------------------
# Seed
# ---------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Train/val split
# ---------------------------------------------------------------------------
def burst_aware_split(
    burst_keys: np.ndarray, val_fraction: float, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """LEGACY split: hold out ``val_fraction`` of *bursts* (not rows).

    Keeps a capture (pano / 50 m street cell) on one side of the split, but
    co-located captures — a google and an apple pano at the same corner, the
    same road on different passes — are DIFFERENT bursts, so this split is not
    spatially independent: measured 2026-07-06, 61% of rows share their 50 m
    cell with another burst, i.e. most "held-out" rows have a <=50 m twin in
    train (audit finding 1). Retained only to reproduce the phase-1/phase-2
    checkpoints; use ``spatial_block_split`` for anything reported.
    """
    rng = np.random.default_rng(seed)
    unique_bursts = np.unique(burst_keys)
    rng.shuffle(unique_bursts)
    n_val = int(len(unique_bursts) * val_fraction)
    val_bursts = set(unique_bursts[:n_val].tolist())
    val_mask = np.isin(burst_keys, np.fromiter(val_bursts, dtype=np.int64))
    train_idx = np.nonzero(~val_mask)[0].astype(np.int64)
    val_idx = np.nonzero(val_mask)[0].astype(np.int64)
    return train_idx, val_idx


def spatial_block_split(
    burst_keys: np.ndarray,
    coords_lv95: np.ndarray,
    val_fraction: float,
    *,
    block_m: float = 2000.0,
    buffer_m: float = 1000.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Spatially buffered, burst-respecting holdout — the split of record.

    The unit of holdout is a ``block_m`` LV95 grid block: whole bursts follow
    the block of their first row, blocks are drawn at random until ~
    ``val_fraction`` of ROWS are held out, and every block within ``buffer_m``
    (block-quantized Chebyshev ring) of a val block is dropped from train
    entirely. Guarantee: no train row lies within ``r * block_m`` of a val
    block (r = ceil(buffer/block) >= 1), minus at most a burst's own ~50 m
    spatial extent — so val rows never have a near-duplicate co-located twin
    in train, closing the leak the legacy burst split had (audit finding 1).
    Buffer rows belong to NEITHER side; expect len(train)+len(val) < N.
    """
    n = len(burst_keys)
    coords = np.asarray(coords_lv95, dtype=np.float64)
    if coords.shape != (n, 2) or not np.isfinite(coords).all():
        raise ValueError("coords_lv95 must be a finite (N, 2) array")
    if not (0.0 < val_fraction < 1.0):
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")
    if block_m <= 0 or buffer_m < 0:
        raise ValueError("block_m must be > 0 and buffer_m >= 0")

    # One representative row per burst (first occurrence) -> the burst's block.
    _, first_pos, inverse = np.unique(burst_keys, return_index=True, return_inverse=True)
    bx = np.floor(coords[first_pos, 0] / block_m).astype(np.int64)
    by = np.floor(coords[first_pos, 1] / block_m).astype(np.int64)
    burst_block = bx * 1_000_000 + by  # LV95 => by/block_m << 1e6: collision-free
    burst_rows = np.bincount(inverse)

    # Draw shuffled blocks until ~val_fraction of ROWS are covered.
    blocks, block_inverse = np.unique(burst_block, return_inverse=True)
    block_rows = np.bincount(block_inverse, weights=burst_rows.astype(np.float64))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(blocks))
    csum = np.cumsum(block_rows[order])
    n_val_blocks = int(np.searchsorted(csum, val_fraction * n) + 1)
    val_blocks = blocks[order[:n_val_blocks]]

    # Buffer ring: every block within r blocks (Chebyshev) of a val block.
    r = max(1, int(math.ceil(buffer_m / block_m))) if buffer_m > 0 else 0
    vx, vy = val_blocks // 1_000_000, val_blocks % 1_000_000
    offs = np.arange(-r, r + 1, dtype=np.int64)
    ring = (
        (vx[:, None, None] + offs[None, :, None]) * 1_000_000
        + (vy[:, None, None] + offs[None, None, :])
    ).ravel()
    buffer_blocks = np.setdiff1d(ring, val_blocks)

    is_val = np.isin(burst_block, val_blocks)
    is_buf = np.isin(burst_block, buffer_blocks) & ~is_val
    row_val = is_val[inverse]
    row_buf = is_buf[inverse]
    train_idx = np.nonzero(~row_val & ~row_buf)[0].astype(np.int64)
    val_idx = np.nonzero(row_val)[0].astype(np.int64)
    return train_idx, val_idx


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------
def build_model(cfg: TrainConfig, spec: FeatureSpec) -> JointModel:
    emb_tower = EmbeddingTower(
        in_dim=cfg.embedding_dim,
        hidden_dims=cfg.embedding_hidden,
        out_dim=cfg.joint_dim,
    )
    ctx_tower = ContextTower(
        spec=spec,
        hidden_dims=cfg.context_hidden,
        out_dim=cfg.joint_dim,
    )
    head = None
    if cfg.use_cluster_head:
        if cfg.n_clusters is None:
            raise ValueError(
                "cfg.n_clusters is None — resolve it (resolve_n_clusters) before "
                "build_model, or pass an explicit count"
            )
        head = ClusterSoftmaxHead(in_dim=cfg.joint_dim, n_clusters=cfg.n_clusters)
    density_head = (
        MDNHead(
            in_dim=cfg.joint_dim,
            n_components=cfg.density_components,
            hidden_dim=cfg.density_hidden,
            hedge=cfg.density_hedge,
        )
        if cfg.use_density_head
        else None
    )
    stability_head = (
        StabilityHead(in_dim=cfg.joint_dim, hidden_dim=cfg.stability_hidden)
        if cfg.use_stability_head
        else None
    )
    ordered = (
        OrderedLatent(
            dim=cfg.joint_dim,
            min_rank=cfg.ordered_min_rank,
            geom_p=cfg.ordered_geom_p,
        )
        if cfg.ordered_latent
        else None
    )
    rank_head = (
        RankHead(in_dim=cfg.joint_dim, hidden_dim=cfg.rank_head_hidden)
        if cfg.use_rank_head
        else None
    )
    texture_head = (
        TextureHead(
            in_dim=cfg.joint_dim,
            n_axes=cfg.texture_axes,
            hidden_dim=cfg.texture_hidden,
        )
        if cfg.use_texture_head
        else None
    )
    arch_head = (
        TextureHead(  # same generic z->(B,k) module; only the target differs
            in_dim=cfg.joint_dim,
            n_axes=cfg.arch_axes,
            hidden_dim=cfg.arch_hidden,
        )
        if cfg.use_arch_head
        else None
    )
    veg_block_head = arch_block_head = source_adversary = None
    veg_char_block_head = arch_char_block_head = None
    if cfg.structured_sphere:
        from .model import SourceAdversary, SphereBlockHead
        if cfg.veg_block_dims > 0 and cfg.veg_block_weight > 0.0:
            veg_block_head = SphereBlockHead(
                cfg.veg_block_dims, cfg.block_veg_target, cfg.block_head_hidden)
        if cfg.arch_block_dims > 0 and cfg.arch_block_weight > 0.0:
            arch_block_head = SphereBlockHead(
                cfg.arch_block_dims, cfg.block_arch_target, cfg.block_head_hidden)
        if cfg.source_adv_weight > 0.0 and cfg.arch_block_dims > 0:
            source_adversary = SourceAdversary(
                cfg.arch_block_dims, cfg.n_sources, cfg.source_adv_hidden)
        # v2 character heads read the SAME veg/arch block slices (multi-task blocks).
        if cfg.use_veg_char_head and cfg.veg_char_weight > 0.0 and cfg.veg_block_dims > 0:
            veg_char_block_head = SphereBlockHead(
                cfg.veg_block_dims, cfg.veg_char_target, cfg.block_head_hidden)
        if cfg.use_arch_char_head and cfg.arch_char_weight > 0.0 and cfg.arch_block_dims > 0:
            arch_char_block_head = SphereBlockHead(
                cfg.arch_block_dims, cfg.arch_char_target, cfg.block_head_hidden)
    return JointModel(
        emb_tower,
        ctx_tower,
        head=head,
        density_head=density_head,
        stability_head=stability_head,
        texture_head=texture_head,
        arch_head=arch_head,
        veg_block_head=veg_block_head,
        arch_block_head=arch_block_head,
        veg_char_block_head=veg_char_block_head,
        arch_char_block_head=arch_char_block_head,
        source_adversary=source_adversary,
        veg_block_dims=cfg.veg_block_dims if cfg.structured_sphere else 0,
        arch_block_dims=cfg.arch_block_dims if cfg.structured_sphere else 0,
        veg_char_target=cfg.veg_char_target if cfg.structured_sphere else 0,
        arch_char_target=cfg.arch_char_target if cfg.structured_sphere else 0,
        source_adv_lambda=cfg.source_adv_lambda,
        ordered_latent=ordered,
        rank_head=rank_head,
    )


def resolve_n_clusters(cfg: TrainConfig) -> TrainConfig:
    """Fill ``n_clusters`` from the active reference label file when unset.

    Also validates an explicit count against the labels so a tag/K mismatch
    (e.g. ``--n-clusters 157`` with ``REDUCTION_TAG=native4096``) fails loudly
    instead of silently mis-sizing the overlay head.
    """
    if not cfg.use_cluster_head:
        return cfg
    from .data import load_canonical_cluster_labels

    labels = load_canonical_cluster_labels()
    k = int(np.max(labels)) + 1
    if cfg.n_clusters is None:
        print(f"[train] n_clusters inferred from reference labels: {k}")
        return dataclasses.replace(cfg, n_clusters=k)
    if cfg.n_clusters < k:
        raise ValueError(
            f"--n-clusters {cfg.n_clusters} is smaller than the reference label "
            f"range (max id {k - 1}); the active REDUCTION_TAG labels have {k} "
            "clusters"
        )
    return cfg


# ---------------------------------------------------------------------------
# Section 6.3 go/no-go gate (landscape-driven, not coverage-driven)
# ---------------------------------------------------------------------------
def check_field_gate(cfg: TrainConfig) -> None:
    """Refuse to train without a passing ``eval_field`` report.

    The pre-registered no-go (overview.md §6.3 / future_work.md WS4 gate 4):
    if `p(location|image)` does not beat the coverage prior, training would
    just learn where vehicles drove. Passing = some evaluated space clears the
    same thresholds ``eval_field`` prints in its verdict line
    (mean gain > 0.1 nats AND >60% of queries with positive gain).
    """
    if cfg.allow_unverified_field:
        print("[train] WARNING: §6.3 field gate BYPASSED (--allow-unverified-field) "
              "— debug runs only, results are not reportable")
        return
    if not os.path.exists(cfg.field_report):
        raise RuntimeError(
            f"§6.3 gate: no eval_field report at {cfg.field_report}. Run "
            "`python -m bidirectional_model.eval_field` against the current "
            "checkpoint/split first (training before the landscape-vs-coverage "
            "go/no-go is forbidden; see future_work.md WS4). Use "
            "--allow-unverified-field only for throwaway debug runs."
        )
    with open(cfg.field_report) as f:
        report = json.load(f)
    spaces = report.get("spaces", {})
    passing = [
        name
        for name, r in spaces.items()
        if r.get("headline_conditional_minus_prior", {}).get("mean_gain_nats", 0.0) > 0.1
        and r.get("headline_conditional_minus_prior", {}).get(
            "frac_queries_positive_gain", 0.0
        ) > 0.6
    ]
    if not passing:
        raise RuntimeError(
            f"§6.3 gate: eval_field report {cfg.field_report} has NO passing "
            f"space (evaluated: {list(spaces) or 'none'}) — the field is "
            "coverage-dominated; do not train. Fix the representation/split "
            "first or consciously bypass with --allow-unverified-field."
        )
    print(f"[train] §6.3 field gate PASSED via space(s): {passing}")


# ---------------------------------------------------------------------------
# LR schedule
# ---------------------------------------------------------------------------
def lr_at_step(step: int, *, base_lr: float, warmup: int, total: int) -> float:
    """Linear warmup -> cosine decay to 0."""
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    progress = min(1.0, progress)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def set_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


# ---------------------------------------------------------------------------
# Step
# ---------------------------------------------------------------------------
def forward_loss(
    model: JointModel,
    loss_fn: JointLoss,
    batch: dict,
) -> tuple[torch.Tensor, dict]:
    out = model(
        batch["embedding"],
        batch["coords"],
        batch["nums"],
        batch["num_masks"],
        batch["cats"],
        batch["hash_cats"],
        batch["nuisances"],
    )
    lo = loss_fn(
        out,
        coords=batch["coords"],
        cluster_labels=batch["cluster_id"],
        partition_labels=batch.get("partition_labels"),
        partition_weights=batch.get("partition_weights"),
        aux=batch.get("aux"),
        aux_masks=batch.get("aux_masks"),
        coords_lv95=batch["coords_lv95"],
    )

    # Retrieval @1 diagnostic.
    with torch.no_grad():
        B = out.logits.shape[0]
        preds_i2c = out.logits.argmax(dim=1)
        preds_c2i = out.logits.t().argmax(dim=1)
        labels = torch.arange(B, device=out.logits.device)
        retrieval_i2c = (preds_i2c == labels).float().mean().item()
        retrieval_c2i = (preds_c2i == labels).float().mean().item()
        cluster_acc = (
            (out.head_logits.argmax(dim=-1) == batch["cluster_id"]).float().mean().item()
            if out.head_logits is not None
            else float("nan")
        )
        # source-adversary accuracy on the arch block: LOW is good (source stripped;
        # chance = 1/n_sources). Diagnostic only.
        source_adv_acc = float("nan")
        _aux = batch.get("aux") or {}
        if out.source_adv_logits is not None and "source_id" in _aux:
            source_adv_acc = (
                (out.source_adv_logits.argmax(dim=-1) == _aux["source_id"].long())
                .float().mean().item()
            )

    metrics = {
        "loss/total": lo.total.item(),
        "loss/info_nce": lo.info_nce.item(),
        "loss/info_nce_i2c": lo.info_nce_img_to_ctx.item(),
        "loss/info_nce_c2i": lo.info_nce_ctx_to_img.item(),
        "loss/cluster_ce": lo.cluster_ce.item() if lo.cluster_ce is not None else float("nan"),
        "loss/density_nll": lo.density_nll.item() if lo.density_nll is not None else float("nan"),
        "loss/cov_calib": lo.cov_calib.item() if lo.cov_calib is not None else float("nan"),
        "loss/coassoc": lo.coassoc.item() if lo.coassoc is not None else float("nan"),
        "loss/stability": lo.stability.item() if lo.stability is not None else float("nan"),
        "loss/density_spread": (
            lo.density_spread.item() if lo.density_spread is not None else float("nan")
        ),
        "loss/edge_preservation": (
            lo.edge_preservation.item() if lo.edge_preservation is not None else float("nan")
        ),
        "loss/rank_sup": lo.rank_sup.item() if lo.rank_sup is not None else float("nan"),
        "loss/texture": lo.texture.item() if lo.texture is not None else float("nan"),
        "loss/arch": lo.arch.item() if lo.arch is not None else float("nan"),
        "loss/veg_block": lo.veg_block.item() if lo.veg_block is not None else float("nan"),
        "loss/arch_block": lo.arch_block.item() if lo.arch_block is not None else float("nan"),
        "loss/veg_char": lo.veg_char.item() if lo.veg_char is not None else float("nan"),
        "loss/arch_char": lo.arch_char.item() if lo.arch_char is not None else float("nan"),
        "loss/source_adv": lo.source_adv.item() if lo.source_adv is not None else float("nan"),
        "metric/source_adv_acc": source_adv_acc,
        "metric/source_adv_lambda": float(getattr(model, "source_adv_lambda", float("nan"))),
        "loss/target_entropy": lo.target_entropy.item(),
        "metric/active_rank": (
            float(out.active_rank) if out.active_rank is not None else float("nan")
        ),
        "metric/rank_pred_mean": (
            out.rank_pred.float().mean().item() if out.rank_pred is not None else float("nan")
        ),
        "metric/retrieval_at1_i2c": retrieval_i2c,
        "metric/retrieval_at1_c2i": retrieval_c2i,
        "metric/cluster_acc": cluster_acc,
        "metric/tau": out.tau.item(),
    }
    return lo.total, metrics


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
@torch.no_grad()
def validate(
    model: JointModel,
    loss_fn: JointLoss,
    val_dataset: LandscapeDataset,
    cfg: TrainConfig,
    max_batches: int = 20,
) -> dict:
    model.eval()
    device = torch.device(cfg.device)
    sampler = StratifiedBurstAwareBatchSampler(
        dataset=val_dataset,
        batch_size=cfg.batch_size,
        num_batches=max_batches,
        seed=cfg.seed + 1,
        oversample=cfg.sampler_oversample,
        weight_cap=cfg.sampler_weight_cap,
    )
    loader = BatchIterator(
        val_dataset,
        sampler,
        device=device,
        pin_memory=(device.type == "cuda"),
    )
    aggregated: dict[str, list[float]] = {}
    for batch in loader:
        _, metrics = forward_loss(model, loss_fn, batch)
        for k, v in metrics.items():
            if not math.isnan(v):
                aggregated.setdefault(k, []).append(v)
    model.train()
    return {k: float(np.mean(vs)) for k, vs in aggregated.items()}


# ---------------------------------------------------------------------------
# Checkpoint
# ---------------------------------------------------------------------------
def save_checkpoint(
    path: str,
    *,
    model: JointModel,
    optimizer: torch.optim.Optimizer,
    step: int,
    cfg: TrainConfig,
    extra: dict | None = None,
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "step": step,
        "config": cfg.to_dict(),
        "extra": extra or {},
    }
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_checkpoint(
    path: str,
    *,
    model: JointModel,
    optimizer: torch.optim.Optimizer | None = None,
    map_location: str | torch.device = "cpu",
) -> dict:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(payload["model_state"])
    if optimizer is not None and "optimizer_state" in payload:
        optimizer.load_state_dict(payload["optimizer_state"])
    return payload


# ---------------------------------------------------------------------------
# Training entry point
# ---------------------------------------------------------------------------
def train(cfg: TrainConfig, resume: str | None = None) -> None:
    # Hard gates first, before any heavy work (future_work.md WS4): the §6.3
    # landscape-vs-coverage go/no-go, then size the (optional, demoted) overlay
    # head from the active reference labels so config.json records reality.
    check_field_gate(cfg)
    cfg = resolve_n_clusters(cfg)

    set_seed(cfg.seed)
    device = torch.device(cfg.device)
    spec = SPEC_FACTORIES[cfg.spec_name]()

    os.makedirs(cfg.ckpt_dir, exist_ok=True)
    log_path = os.path.join(cfg.ckpt_dir, "metrics.jsonl")
    config_path = os.path.join(cfg.ckpt_dir, "config.json")
    # Environment-driven provenance that the TrainConfig itself does not carry:
    # which variant + reduction tag the labels/dataset came from. Recorded in
    # config.json AND every checkpoint's `extra` (pre-fix runs only recorded it
    # in the launch driver's log).
    provenance = {
        "landscape_variant": gp_config.VARIANT,
        "reduction_tag": gp_config.active_reduction_tag(),
    }
    with open(config_path, "w") as f:
        json.dump({**cfg.to_dict(), "provenance": provenance}, f, indent=2)
    print(f"[train] config written to {config_path} (provenance: {provenance})")

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    # Partition ensemble (overview.md sec.6.7): only loaded when a term needs it.
    needs_ensemble = cfg.coassoc_weight > 0.0 or (
        cfg.use_stability_head and cfg.stability_weight > 0.0
    )
    ensemble = None
    if needs_ensemble:
        ensemble = load_partition_ensemble(
            include_globs=cfg.ensemble_globs,
            exclude_substrings=cfg.ensemble_exclude,
            weight_fn=native_preferring_weight(cfg.ensemble_baseline_weight),
        )
        print(
            f"[train] partition ensemble: {ensemble.n_partitions} runs, "
            f"weights in [{ensemble.weights.min():.2f}, {ensemble.weights.max():.2f}]"
        )

    print("[train] loading dataset (this can take a few minutes for 7.2M rows)...")
    t0 = time.time()
    aux_names = cfg.required_aux_targets()
    if aux_names:
        print(f"[train] aux supervision targets: {list(aux_names)}")
    full = build_dataset(spec, partition_ensemble=ensemble, aux_target_names=aux_names,
                         residualize_source=cfg.residualize_source_targets)
    print(f"[train] dataset loaded: {len(full):,} rows in {time.time() - t0:.1f}s")

    if cfg.split_mode == "spatial_block":
        train_idx, val_idx = spatial_block_split(
            full.burst_keys,
            full.coords_lv95,
            cfg.val_fraction,
            block_m=cfg.split_block_m,
            buffer_m=cfg.split_buffer_m,
            seed=cfg.seed,
        )
        n_buffer = len(full) - len(train_idx) - len(val_idx)
        print(
            f"[train] split (spatial_block, {cfg.split_block_m:.0f} m blocks, "
            f"{cfg.split_buffer_m:.0f} m buffer): {len(train_idx):,} train / "
            f"{len(val_idx):,} val / {n_buffer:,} buffer-dropped"
        )
    elif cfg.split_mode == "burst":
        print(
            "[train] WARNING: legacy 'burst' split — NOT spatially independent "
            "(61% of rows have a <=50 m other-burst twin); held-out metrics are "
            "place-recognition-inflated. Reproduction runs only."
        )
        train_idx, val_idx = burst_aware_split(
            full.burst_keys, cfg.val_fraction, seed=cfg.seed
        )
        print(f"[train] split: {len(train_idx):,} train / {len(val_idx):,} val")
    else:
        raise ValueError(f"unknown split_mode: {cfg.split_mode!r}")

    # We hold one parquet+memmap in memory and only swap _active.
    train_ds = LandscapeDataset.__new__(LandscapeDataset)
    train_ds.__dict__.update(full.__dict__)
    train_ds._active = train_idx
    val_ds = LandscapeDataset.__new__(LandscapeDataset)
    val_ds.__dict__.update(full.__dict__)
    val_ds._active = val_idx

    # ------------------------------------------------------------------
    # Model + loss + optimizer (before the sampler: resume must know
    # start_step so the sampler can skip to the right stream position)
    # ------------------------------------------------------------------
    model = build_model(cfg, spec).to(device)
    loss_fn = JointLoss(
        JointLossConfig(
            info_nce_weight=cfg.info_nce_weight,
            cluster_ce_weight=cfg.cluster_ce_weight,
            geo_sigma_m=cfg.geo_sigma_m,
            density_weight=cfg.density_weight if cfg.use_density_head else 0.0,
            cov_calib_weight=cfg.cov_calib_weight if cfg.use_density_head else 0.0,
            cov_calib_samples=cfg.cov_calib_samples,
            coassoc_weight=cfg.coassoc_weight,
            coassoc_tau=cfg.coassoc_tau,
            stability_weight=cfg.stability_weight if cfg.use_stability_head else 0.0,
            spread_weight=cfg.spread_weight,
            spread_pairs=cfg.spread_pairs,
            edge_weight=cfg.edge_weight,
            edge_max_dist_m=cfg.edge_max_dist_m,
            rank_weight=cfg.rank_weight if cfg.use_rank_head else 0.0,
            texture_weight=cfg.texture_weight if cfg.use_texture_head else 0.0,
            arch_weight=cfg.arch_weight if cfg.use_arch_head else 0.0,
            veg_block_weight=cfg.veg_block_weight if cfg.structured_sphere else 0.0,
            arch_block_weight=cfg.arch_block_weight if cfg.structured_sphere else 0.0,
            veg_char_weight=(
                cfg.veg_char_weight if (cfg.structured_sphere and cfg.use_veg_char_head) else 0.0
            ),
            arch_char_weight=(
                cfg.arch_char_weight if (cfg.structured_sphere and cfg.use_arch_char_head) else 0.0
            ),
            source_adv_weight=cfg.source_adv_weight if cfg.structured_sphere else 0.0,
            uncertainty_weight_blocks=cfg.uncertainty_weight_blocks and cfg.structured_sphere,
            adaptive_geo_sigma=cfg.adaptive_geo_sigma,
            adaptive_geo_strength=cfg.adaptive_geo_strength,
        )
    ).to(device)
    # No weight decay on 1-D/scalar params (LayerNorm gains, biases, log_tau,
    # per-cluster kappa/bias): decaying them drags the temperature and the
    # normalization gains toward arbitrary values (standard CLIP practice).
    decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim > 1]
    no_decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim <= 1]
    # The uncertainty weighter's learned log-sigmas live on loss_fn (phase-6b);
    # they are 0-d scalars -> no weight decay. Empty unless uncertainty weighting.
    no_decay_params += [p for p in loss_fn.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": cfg.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=cfg.lr,
        betas=(0.9, 0.95),
    )
    # NOTE: the autocast below runs bf16, which has fp32's exponent range — the
    # GradScaler's loss scaling is a no-op for it (it exists for fp16). Kept
    # as-is because scaler.is_enabled() doubles as the use-autocast switch and
    # the phase-1 run validated this exact path.
    scaler = torch.amp.GradScaler("cuda", enabled=(cfg.use_amp and device.type == "cuda"))

    start_step = 0
    if resume:
        print(f"[train] resuming from {resume}")
        payload = load_checkpoint(resume, model=model, optimizer=optimizer, map_location=device)
        start_step = payload.get("step", 0)
        print(f"[train] resumed at step {start_step}")

    train_sampler = StratifiedBurstAwareBatchSampler(
        dataset=train_ds,
        batch_size=cfg.batch_size,
        num_batches=cfg.num_steps,
        seed=cfg.seed,
        oversample=cfg.sampler_oversample,
        weight_cap=cfg.sampler_weight_cap,
        # Continue the seed-deterministic batch stream where the checkpoint
        # left off instead of replaying it from batch 0 (audit finding 4).
        skip_batches=min(start_step, cfg.num_steps),
    )
    if start_step:
        print(f"[train] resume: sampler skips the first {start_step} batches "
              "so the stream continues instead of replaying")
    train_loader: object = BatchIterator(
        train_ds,
        train_sampler,
        device=device,
        pin_memory=(device.type == "cuda"),
    )
    if cfg.prefetch_depth > 0:
        train_loader = PrefetchingBatchIterator(train_loader, queue_size=cfg.prefetch_depth)

    n_params = model.count_parameters()
    print(f"[train] model has {n_params:,} trainable params")

    # ------------------------------------------------------------------
    # Loop
    # ------------------------------------------------------------------
    model.train()
    step = start_step
    step_time = time.time()
    log_file = open(log_path, "a", buffering=1)
    completed = False
    # Automatic model selection (phase-3 lesson: val MDN NLL degraded
    # monotonically after ~6k while the field gain was flat — the deliverable
    # checkpoint is the best-val one, never blindly final.pt).
    best_val = {"loss/total": float("inf"), "loss/density_nll": float("inf")}
    best_names = {"loss/total": "best_val_loss.pt", "loss/density_nll": "best_val_nll.pt"}

    try:
        for batch in train_loader:
            if step >= cfg.num_steps:
                break

            lr = lr_at_step(step, base_lr=cfg.lr, warmup=cfg.warmup_steps, total=cfg.num_steps)
            set_lr(optimizer, lr)

            # DANN λ-ramp: grow the source-adversary reversal strength 0 -> max over
            # training (a constant λ fights the arch block before it forms).
            if (cfg.structured_sphere and cfg.source_adv_lambda_ramp
                    and model.source_adversary is not None):
                p = step / max(1, cfg.num_steps)
                model.source_adv_lambda = cfg.source_adv_lambda_max * (
                    2.0 / (1.0 + math.exp(-10.0 * p)) - 1.0)

            optimizer.zero_grad(set_to_none=True)

            if scaler.is_enabled():
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    loss, metrics = forward_loss(model, loss_fn, batch)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss, metrics = forward_loss(model, loss_fn, batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()

            metrics["lr"] = lr
            metrics["step"] = step

            if step % cfg.log_every == 0:
                dt = time.time() - step_time
                step_time = time.time()
                print(
                    f"[step {step:>7}] "
                    f"loss={metrics['loss/total']:.4f} "
                    f"nce={metrics['loss/info_nce']:.4f} "
                    f"cce={metrics['loss/cluster_ce']:.4f} "
                    f"mdn_nll={metrics['loss/density_nll']:.4f} "
                    f"ca={metrics['loss/coassoc']:.4f} "
                    f"st={metrics['loss/stability']:.4f} "
                    f"i2c@1={metrics['metric/retrieval_at1_i2c']:.3f} "
                    f"clu_acc={metrics['metric/cluster_acc']:.3f} "
                    f"tau={metrics['metric/tau']:.4f} "
                    f"lr={lr:.2e} "
                    f"({dt:.1f}s / {cfg.log_every} steps)"
                )
                log_file.write(json.dumps({"phase": "train", **metrics}) + "\n")

            if step > 0 and step % cfg.val_every == 0:
                val_metrics = validate(model, loss_fn, val_ds, cfg)
                val_metrics["step"] = step
                print(
                    f"[val   {step:>7}] "
                    f"loss={val_metrics.get('loss/total', float('nan')):.4f} "
                    f"i2c@1={val_metrics.get('metric/retrieval_at1_i2c', float('nan')):.3f} "
                    f"clu_acc={val_metrics.get('metric/cluster_acc', float('nan')):.3f}"
                )
                log_file.write(json.dumps({"phase": "val", **val_metrics}) + "\n")
                for key, fname in best_names.items():
                    v = val_metrics.get(key)
                    if v is not None and math.isfinite(v) and v < best_val[key]:
                        best_val[key] = v
                        save_checkpoint(
                            os.path.join(cfg.ckpt_dir, fname),
                            model=model, optimizer=optimizer, step=step, cfg=cfg,
                            extra={"provenance": provenance, "selected_on": key,
                                   "val_value": v},
                        )
                        print(f"[train] new best {key}={v:.4f} -> {fname}")

            if step > 0 and step % cfg.ckpt_every == 0:
                ckpt_path = os.path.join(cfg.ckpt_dir, f"step_{step:07d}.pt")
                save_checkpoint(
                    ckpt_path, model=model, optimizer=optimizer, step=step, cfg=cfg,
                    extra={"provenance": provenance},
                )
                print(f"[train] checkpoint saved: {ckpt_path}")

            step += 1
        completed = True
    finally:
        log_file.close()
        if step > start_step:
            # A crash/interrupt salvages to a distinct name: "final.pt" must
            # only ever mean a cleanly finished run — a failed resume would
            # otherwise overwrite a good final.pt with mid-crash weights.
            name = "final.pt" if completed else f"interrupt_step_{step:07d}.pt"
            out_path = os.path.join(cfg.ckpt_dir, name)
            save_checkpoint(
                out_path, model=model, optimizer=optimizer, step=step, cfg=cfg,
                extra={"provenance": provenance},
            )
            print(f"[train] {'final' if completed else 'INTERRUPT'} checkpoint: {out_path}")
        else:
            # A crash before the first step would otherwise write init weights
            # as "final.pt" (bit us 2026-06-12: NaN sampler weights at step 0).
            print("[train] no steps completed — final checkpoint NOT written")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _parse_args() -> tuple[TrainConfig, str | None]:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--spec", choices=list(SPEC_FACTORIES), default="coords_only")
    # Architecture (defaults = the phase-1/2 towers; the phase-3 scaled run
    # passes deeper/wider values — capacity must be able to actually exploit
    # the frozen 4096-D DINOv3 input, not just project it).
    p.add_argument("--joint-dim", type=int, default=256,
                   help="joint-sphere dim (256 is the documented representation "
                        "of record — change only with cause)")
    p.add_argument("--embedding-hidden", type=int, nargs="+", default=[1024, 512],
                   help="hidden widths of the image tower (4096 -> ... -> joint)")
    p.add_argument("--context-hidden", type=int, nargs="+", default=[512, 512],
                   help="hidden widths of the context tower (Fourier -> ... -> joint)")
    p.add_argument("--density-hidden", type=int, default=256,
                   help="MDN head hidden width")
    p.add_argument("--texture-hidden", type=int, default=256,
                   help="texture head hidden width")
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--num-steps", type=int, default=50_000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-steps", type=int, default=1_000)
    p.add_argument("--val-every", type=int, default=500)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--ckpt-every", type=int, default=2_000)
    p.add_argument("--ckpt-dir", default="bidirectional_model/checkpoints/phase1")
    p.add_argument("--val-fraction", type=float, default=0.02)
    p.add_argument("--split-mode", choices=("spatial_block", "burst"),
                   default="spatial_block",
                   help="'spatial_block' (default) = buffered spatial holdout, the "
                        "split of record; 'burst' = the legacy leaky split, kept "
                        "only to reproduce the phase-1/phase-2 checkpoints")
    p.add_argument("--split-block-m", type=float, default=2000.0)
    p.add_argument("--split-buffer-m", type=float, default=1000.0)
    p.add_argument("--n-clusters", type=int, default=None,
                   help="overlay-head size; default: inferred from the active "
                        "REDUCTION_TAG reference labels (max id + 1)")
    p.add_argument("--no-cluster-head", action="store_true",
                   help="drop the (demoted, WS4) Leiden interpretive-overlay head")
    p.add_argument("--geo-sigma-m", type=float, default=2500.0,
                   help="geo-Gaussian soft-target bandwidth in METRES (isotropic "
                        "on the ground; replaces the anisotropic normed-unit "
                        "--geo-sigma)")
    p.add_argument("--cluster-ce-weight", type=float, default=0.3)
    # WS4 adaptive latent + WS1/WS2 supervision (all default OFF; defaults are
    # byte-identical to the legacy backbone).
    p.add_argument("--ordered-latent", action="store_true",
                   help="nested-dropout ordered latent (WS1-parameterized capacity)")
    p.add_argument("--ordered-min-rank", type=int, default=16)
    p.add_argument("--ordered-geom-p", type=float, default=0.02)
    p.add_argument("--rank-head", action="store_true",
                   help="location-conditioned active-rank head (reads z_ctx only)")
    p.add_argument("--rank-head-hidden", type=int, default=64)
    p.add_argument("--rank-weight", type=float, default=0.0,
                   help="lambda on WS1 local-ID rank supervision (needs --rank-head)")
    p.add_argument("--spread-weight", type=float, default=0.0,
                   help="lambda on WS2a localizability->density-spread ranking "
                        "(needs the density head)")
    p.add_argument("--spread-pairs", type=int, default=4096)
    p.add_argument("--edge-weight", type=float, default=0.0,
                   help="lambda on WS2b gradient-field edge preservation (z_ctx side)")
    p.add_argument("--edge-max-dist-m", type=float, default=2000.0)
    p.add_argument("--adaptive-geo-sigma", action="store_true",
                   help="scale the geo-Gaussian kernel per row by WS2a localizability")
    p.add_argument("--adaptive-geo-strength", type=float, default=1.0)
    p.add_argument("--field-report", default="bidirectional_model/eval/field_report.json",
                   help="eval_field JSON for the §6.3 landscape-vs-coverage gate")
    p.add_argument("--allow-unverified-field", action="store_true",
                   help="bypass the §6.3 gate (debug only; results not reportable)")
    p.add_argument("--no-density-head", action="store_true",
                   help="disable the continuous mixture-density head (debug/ablation)")
    p.add_argument("--density-components", type=int, default=64)
    p.add_argument("--density-weight", type=float, default=1.0)
    p.add_argument("--density-hedge", action="store_true",
                   help="add a fixed-wide hedge component with learned weight to "
                        "the MDN (calibrated sharpness; bounds held-out NLL)")
    p.add_argument("--cov-calib-weight", type=float, default=0.0,
                   help="lambda on the MDN interval-coverage calibration term "
                        "(v2 retrain, cov@90 open item; needs the density head; "
                        "0 = byte-identical objective)")
    p.add_argument("--cov-calib-samples", type=int, default=64,
                   help="Monte-Carlo samples per row for the coverage term")
    p.add_argument("--ensemble-glob", nargs="+", default=["leiden_*.npy"],
                   help="glob(s) for the co-association partition ensemble "
                        "(e.g. leiden_native4096_*.npy for the canonical runs only)")
    # Ensemble co-association + stability (overview.md sec.6.7); default off.
    p.add_argument("--coassoc-weight", type=float, default=0.0,
                   help="lambda on the ensemble co-association contrastive term")
    p.add_argument("--coassoc-tau", type=float, default=0.2)
    p.add_argument("--stability-head", action="store_true",
                   help="attach the stability/boundary-ness head")
    p.add_argument("--stability-weight", type=float, default=0.0,
                   help="lambda on the stability BCE (needs --stability-head)")
    p.add_argument("--texture-head", action="store_true",
                   help="attach the texture-composition head (z_img -> composition axes)")
    p.add_argument("--texture-weight", type=float, default=0.0,
                   help="lambda on the texture Huber (needs --texture-head)")
    p.add_argument("--arch-head", action="store_true",
                   help="attach the architecture head (z_img -> building-attribute axes)")
    p.add_argument("--arch-weight", type=float, default=0.0,
                   help="lambda on the architecture Huber (needs --arch-head)")
    p.add_argument("--arch-hidden", type=int, default=256,
                   help="architecture head hidden width")
    # Structured sphere (phase-6)
    p.add_argument("--structured-sphere", action="store_true",
                   help="carve the joint sphere into veg/arch/rest blocks supervised by "
                        "the subspace coords + a GRL source adversary on the arch block")
    p.add_argument("--veg-block-dims", type=int, default=32)
    p.add_argument("--arch-block-dims", type=int, default=48)
    p.add_argument("--veg-block-weight", type=float, default=0.0,
                   help="lambda on the veg-block subspace-coord Huber (needs --structured-sphere)")
    p.add_argument("--arch-block-weight", type=float, default=0.0,
                   help="lambda on the arch-block Huber (building-present frames)")
    # v2 character heads (multi-task the veg/arch blocks; need --structured-sphere)
    p.add_argument("--veg-char-head", action="store_true",
                   help="multi-task the veg block with the v2 veg-character target")
    p.add_argument("--veg-char-weight", type=float, default=0.0,
                   help="lambda on the veg-character Huber (needs --veg-char-head)")
    p.add_argument("--veg-char-target", type=int, default=8,
                   help="veg-character target dim (k)")
    p.add_argument("--arch-char-head", action="store_true",
                   help="multi-task the arch block with the v2 arch-character target")
    p.add_argument("--arch-char-weight", type=float, default=0.0,
                   help="lambda on the arch-character Huber (needs --arch-char-head)")
    p.add_argument("--arch-char-target", type=int, default=16,
                   help="arch-character target dim (k)")
    p.add_argument("--source-adv-weight", type=float, default=0.0,
                   help="lambda on the GRL source-adversary CE (strips capture-source from arch block)")
    p.add_argument("--source-adv-lambda", type=float, default=1.0,
                   help="gradient-reversal strength for the source adversary (constant if no ramp)")
    p.add_argument("--uncertainty-weight-blocks", action="store_true",
                   help="phase-6b: learned uncertainty weighting of the block terms "
                        "(auto-tunes the weights; scales to new categories)")
    p.add_argument("--source-adv-lambda-ramp", action="store_true",
                   help="phase-6b: DANN λ-ramp (grow reversal 0->max over training)")
    p.add_argument("--source-adv-lambda-max", type=float, default=3.0)
    p.add_argument("--residualize-source-targets", action="store_true",
                   help="phase-6c: supervise blocks on source-residualized subspace coords "
                        "(source-invariant target; adversary becomes light cleanup)")
    p.add_argument("--ensemble-baseline-weight", type=float, default=0.25,
                   help="weight of diagnostic (non-native) partitions vs native runs")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", default=None)
    args = p.parse_args()

    if args.rank_weight > 0.0 and not args.rank_head:
        p.error("--rank-weight needs --rank-head")
    if args.spread_weight > 0.0 and args.no_density_head:
        p.error("--spread-weight needs the density head (drop --no-density-head)")
    if args.cov_calib_weight > 0.0 and args.no_density_head:
        p.error("--cov-calib-weight needs the density head (drop --no-density-head)")
    if args.stability_weight > 0.0 and not args.stability_head:
        p.error("--stability-weight needs --stability-head")
    if args.texture_weight > 0.0 and not args.texture_head:
        p.error("--texture-weight needs --texture-head")
    if args.arch_weight > 0.0 and not args.arch_head:
        p.error("--arch-weight needs --arch-head")
    if args.veg_char_weight > 0.0 and not args.veg_char_head:
        p.error("--veg-char-weight needs --veg-char-head")
    if args.arch_char_weight > 0.0 and not args.arch_char_head:
        p.error("--arch-char-weight needs --arch-char-head")
    if (args.veg_block_weight > 0.0 or args.arch_block_weight > 0.0
            or args.source_adv_weight > 0.0) and not args.structured_sphere:
        p.error("--veg/arch-block-weight and --source-adv-weight need --structured-sphere")
    if (args.veg_char_head or args.arch_char_head) and not args.structured_sphere:
        p.error("--veg-char-head/--arch-char-head need --structured-sphere")
    if args.no_cluster_head and args.n_clusters is not None:
        p.error("--n-clusters is meaningless with --no-cluster-head")

    cfg = TrainConfig(
        spec_name=args.spec,
        n_clusters=args.n_clusters,
        joint_dim=args.joint_dim,
        embedding_hidden=tuple(args.embedding_hidden),
        context_hidden=tuple(args.context_hidden),
        density_hidden=args.density_hidden,
        texture_hidden=args.texture_hidden,
        use_cluster_head=not args.no_cluster_head,
        ordered_latent=args.ordered_latent,
        ordered_min_rank=args.ordered_min_rank,
        ordered_geom_p=args.ordered_geom_p,
        use_rank_head=args.rank_head,
        rank_head_hidden=args.rank_head_hidden,
        rank_weight=args.rank_weight,
        spread_weight=args.spread_weight,
        spread_pairs=args.spread_pairs,
        edge_weight=args.edge_weight,
        edge_max_dist_m=args.edge_max_dist_m,
        adaptive_geo_sigma=args.adaptive_geo_sigma,
        adaptive_geo_strength=args.adaptive_geo_strength,
        field_report=args.field_report,
        allow_unverified_field=args.allow_unverified_field,
        batch_size=args.batch_size,
        num_steps=args.num_steps,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        val_every=args.val_every,
        log_every=args.log_every,
        ckpt_every=args.ckpt_every,
        ckpt_dir=args.ckpt_dir,
        val_fraction=args.val_fraction,
        split_mode=args.split_mode,
        split_block_m=args.split_block_m,
        split_buffer_m=args.split_buffer_m,
        geo_sigma_m=args.geo_sigma_m,
        cluster_ce_weight=args.cluster_ce_weight,
        use_density_head=not args.no_density_head,
        density_components=args.density_components,
        density_weight=args.density_weight,
        density_hedge=args.density_hedge,
        cov_calib_weight=args.cov_calib_weight,
        cov_calib_samples=args.cov_calib_samples,
        ensemble_globs=tuple(args.ensemble_glob),
        coassoc_weight=args.coassoc_weight,
        coassoc_tau=args.coassoc_tau,
        use_stability_head=args.stability_head,
        stability_weight=args.stability_weight,
        use_texture_head=args.texture_head,
        texture_weight=args.texture_weight,
        use_arch_head=args.arch_head,
        arch_weight=args.arch_weight,
        arch_hidden=args.arch_hidden,
        structured_sphere=args.structured_sphere,
        veg_block_dims=args.veg_block_dims,
        arch_block_dims=args.arch_block_dims,
        veg_block_weight=args.veg_block_weight,
        arch_block_weight=args.arch_block_weight,
        use_veg_char_head=args.veg_char_head,
        veg_char_weight=args.veg_char_weight,
        veg_char_target=args.veg_char_target,
        use_arch_char_head=args.arch_char_head,
        arch_char_weight=args.arch_char_weight,
        arch_char_target=args.arch_char_target,
        source_adv_weight=args.source_adv_weight,
        source_adv_lambda=args.source_adv_lambda,
        uncertainty_weight_blocks=args.uncertainty_weight_blocks,
        source_adv_lambda_ramp=args.source_adv_lambda_ramp,
        source_adv_lambda_max=args.source_adv_lambda_max,
        residualize_source_targets=args.residualize_source_targets,
        ensemble_baseline_weight=args.ensemble_baseline_weight,
        use_amp=not args.no_amp,
        seed=args.seed,
    )
    if args.device is not None:
        cfg = dataclasses.replace(cfg, device=args.device)
    return cfg, args.resume


def main() -> None:
    cfg, resume = _parse_args()
    print(f"[train] config: {json.dumps(cfg.to_dict(), indent=2)}")
    train(cfg, resume=resume)


if __name__ == "__main__":
    main()
