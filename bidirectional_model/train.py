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
  - a Map-B cluster-CE head over the 157 canonical Leiden clusters (interpretable
    anchors / a partition of the field).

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
can be added later; for a 7.2M-row in-memory dataset with one A100 the
bottleneck is the model forward, not data loading.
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
)
from .feature_spec import FeatureSpec, coords_only_feature_spec, default_feature_spec
from .loss import JointLoss, JointLossConfig
from .ensemble import load_partition_ensemble, native_preferring_weight
from .model import (
    ClusterSoftmaxHead,
    ContextTower,
    EmbeddingTower,
    JointModel,
    MDNHead,
    StabilityHead,
)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
SPEC_FACTORIES = {
    "coords_only": coords_only_feature_spec,
    "default": default_feature_spec,
}


@dataclass
class TrainConfig:
    spec_name: str = "coords_only"
    n_clusters: int = 157

    # Architecture
    embedding_dim: int = 4096
    joint_dim: int = 256
    embedding_hidden: tuple[int, ...] = (1024, 512)
    context_hidden: tuple[int, ...] = (512, 512)

    # Loss
    info_nce_weight: float = 1.0
    cluster_ce_weight: float = 0.3
    # geo_sigma in normed-coord units (~250 km / unit). 0.01 ≈ 2.5 km kernel.
    geo_sigma: float | None = 0.01

    # Continuous mixture-density head (the field as a differentiable density).
    use_density_head: bool = True
    density_components: int = 64
    density_hidden: int = 256
    # lambda_density on the MDN-NLL term. Active only when use_density_head=True.
    density_weight: float = 1.0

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
    """Hold out ``val_fraction`` of *bursts* (not rows) for validation.

    Splitting at the row level would leak: paired pano crops share a burst,
    so a held-out row could have its alter-ego in train. We split at the
    burst level so an entire pano (or 50 m street cell) is either in train
    or val, never both.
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
    head = ClusterSoftmaxHead(in_dim=cfg.joint_dim, n_clusters=cfg.n_clusters)
    density_head = (
        MDNHead(
            in_dim=cfg.joint_dim,
            n_components=cfg.density_components,
            hidden_dim=cfg.density_hidden,
        )
        if cfg.use_density_head
        else None
    )
    stability_head = (
        StabilityHead(in_dim=cfg.joint_dim, hidden_dim=cfg.stability_hidden)
        if cfg.use_stability_head
        else None
    )
    return JointModel(
        emb_tower,
        ctx_tower,
        head=head,
        density_head=density_head,
        stability_head=stability_head,
    )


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

    metrics = {
        "loss/total": lo.total.item(),
        "loss/info_nce": lo.info_nce.item(),
        "loss/info_nce_i2c": lo.info_nce_img_to_ctx.item(),
        "loss/info_nce_c2i": lo.info_nce_ctx_to_img.item(),
        "loss/cluster_ce": lo.cluster_ce.item() if lo.cluster_ce is not None else float("nan"),
        "loss/density_nll": lo.density_nll.item() if lo.density_nll is not None else float("nan"),
        "loss/coassoc": lo.coassoc.item() if lo.coassoc is not None else float("nan"),
        "loss/stability": lo.stability.item() if lo.stability is not None else float("nan"),
        "loss/target_entropy": lo.target_entropy.item(),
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
    set_seed(cfg.seed)
    device = torch.device(cfg.device)
    spec = SPEC_FACTORIES[cfg.spec_name]()

    os.makedirs(cfg.ckpt_dir, exist_ok=True)
    log_path = os.path.join(cfg.ckpt_dir, "metrics.jsonl")
    config_path = os.path.join(cfg.ckpt_dir, "config.json")
    with open(config_path, "w") as f:
        json.dump(cfg.to_dict(), f, indent=2)
    print(f"[train] config written to {config_path}")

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
    full = build_dataset(spec, partition_ensemble=ensemble)
    print(f"[train] dataset loaded: {len(full):,} rows in {time.time() - t0:.1f}s")

    train_idx, val_idx = burst_aware_split(
        full.burst_keys, cfg.val_fraction, seed=cfg.seed
    )
    print(f"[train] split: {len(train_idx):,} train / {len(val_idx):,} val")

    # We hold one parquet+memmap in memory and only swap _active.
    train_ds = LandscapeDataset.__new__(LandscapeDataset)
    train_ds.__dict__.update(full.__dict__)
    train_ds._active = train_idx
    val_ds = LandscapeDataset.__new__(LandscapeDataset)
    val_ds.__dict__.update(full.__dict__)
    val_ds._active = val_idx

    train_sampler = StratifiedBurstAwareBatchSampler(
        dataset=train_ds,
        batch_size=cfg.batch_size,
        num_batches=cfg.num_steps,
        seed=cfg.seed,
        oversample=cfg.sampler_oversample,
        weight_cap=cfg.sampler_weight_cap,
    )
    train_loader: object = BatchIterator(
        train_ds,
        train_sampler,
        device=device,
        pin_memory=(device.type == "cuda"),
    )
    if cfg.prefetch_depth > 0:
        train_loader = PrefetchingBatchIterator(train_loader, queue_size=cfg.prefetch_depth)

    # ------------------------------------------------------------------
    # Model + loss + optimizer
    # ------------------------------------------------------------------
    model = build_model(cfg, spec).to(device)
    loss_fn = JointLoss(
        JointLossConfig(
            info_nce_weight=cfg.info_nce_weight,
            cluster_ce_weight=cfg.cluster_ce_weight,
            geo_sigma=cfg.geo_sigma,
            density_weight=cfg.density_weight if cfg.use_density_head else 0.0,
            coassoc_weight=cfg.coassoc_weight,
            coassoc_tau=cfg.coassoc_tau,
            stability_weight=cfg.stability_weight if cfg.use_stability_head else 0.0,
        )
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        betas=(0.9, 0.95),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(cfg.use_amp and device.type == "cuda"))

    start_step = 0
    if resume:
        print(f"[train] resuming from {resume}")
        payload = load_checkpoint(resume, model=model, optimizer=optimizer, map_location=device)
        start_step = payload.get("step", 0)
        print(f"[train] resumed at step {start_step}")

    n_params = model.count_parameters()
    print(f"[train] model has {n_params:,} trainable params")

    # ------------------------------------------------------------------
    # Loop
    # ------------------------------------------------------------------
    model.train()
    step = start_step
    step_time = time.time()
    log_file = open(log_path, "a", buffering=1)

    try:
        for batch in train_loader:
            if step >= cfg.num_steps:
                break

            lr = lr_at_step(step, base_lr=cfg.lr, warmup=cfg.warmup_steps, total=cfg.num_steps)
            set_lr(optimizer, lr)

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

            if step > 0 and step % cfg.ckpt_every == 0:
                ckpt_path = os.path.join(cfg.ckpt_dir, f"step_{step:07d}.pt")
                save_checkpoint(
                    ckpt_path, model=model, optimizer=optimizer, step=step, cfg=cfg
                )
                print(f"[train] checkpoint saved: {ckpt_path}")

            step += 1
    finally:
        log_file.close()
        final_path = os.path.join(cfg.ckpt_dir, "final.pt")
        save_checkpoint(final_path, model=model, optimizer=optimizer, step=step, cfg=cfg)
        print(f"[train] final checkpoint: {final_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _parse_args() -> tuple[TrainConfig, str | None]:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--spec", choices=list(SPEC_FACTORIES), default="coords_only")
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
    p.add_argument("--n-clusters", type=int, default=157)
    p.add_argument("--geo-sigma", type=float, default=0.01)
    p.add_argument("--cluster-ce-weight", type=float, default=0.3)
    p.add_argument("--no-density-head", action="store_true",
                   help="disable the continuous mixture-density head (debug/ablation)")
    p.add_argument("--density-components", type=int, default=64)
    p.add_argument("--density-weight", type=float, default=1.0)
    # Ensemble co-association + stability (overview.md sec.6.7); default off.
    p.add_argument("--coassoc-weight", type=float, default=0.0,
                   help="lambda on the ensemble co-association contrastive term")
    p.add_argument("--coassoc-tau", type=float, default=0.2)
    p.add_argument("--stability-head", action="store_true",
                   help="attach the stability/boundary-ness head")
    p.add_argument("--stability-weight", type=float, default=0.0,
                   help="lambda on the stability BCE (needs --stability-head)")
    p.add_argument("--ensemble-baseline-weight", type=float, default=0.25,
                   help="weight of diagnostic (non-native) partitions vs native runs")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", default=None)
    args = p.parse_args()

    cfg = TrainConfig(
        spec_name=args.spec,
        n_clusters=args.n_clusters,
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
        geo_sigma=args.geo_sigma,
        cluster_ce_weight=args.cluster_ce_weight,
        use_density_head=not args.no_density_head,
        density_components=args.density_components,
        density_weight=args.density_weight,
        coassoc_weight=args.coassoc_weight,
        coassoc_tau=args.coassoc_tau,
        use_stability_head=args.stability_head,
        stability_weight=args.stability_weight,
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
