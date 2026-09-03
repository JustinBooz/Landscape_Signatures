"""Section 6.3 evaluation: is the Swiss landscape-signature field landscape-driven
or coverage-driven?

A continuous field is smooth *by construction*, so smoothness proves nothing. The
decisive question (overview.md sec.6.3) is whether knowing an image tells you more
about *where it is* than the dataset's sampling prior already does — i.e. whether
``p(location | image)`` beats the image-free marginal ``p(location)`` (which here is
essentially Mapillary coverage density). If it doesn't, the model is a robust
representation of *where vehicles drove*, not of *Swiss landscapes*.

This script answers that **with the existing coords-only checkpoint** — it needs no
density head. It estimates the densities *non-parametrically* from embedding-space
nearest neighbors, so it is a model-light, near-assumption-free probe you can run
before investing in the MDN / flow-matching heads.

Metrics
-------
1. **Conditional-vs-prior log-likelihood gain** (the headline). For held-out query
   images, a kNN kernel-density estimate of ``p(location | image)`` is built from the
   geographic locations of each query's nearest neighbors in embedding space; its
   log-density at the query's true location is compared to a kNN estimate of the
   image-free prior ``p(location)`` (same kernel, same support). The mean gain in
   *nats* (and bits) is a lower bound on the mutual information I(image; location).
   Positive, well-separated-from-zero gain ⇒ the field is landscape-driven.
   Computed for BOTH the raw DINOv3 embedding and the trained joint-sphere
   projection, so you can see how much the contrastive training added.

2. **Spatial neighbor preservation.** Median geographic distance from a query to its
   top-1 embedding neighbor vs. the median distance to a random reference image
   (the coverage baseline). Ratio < 1 ⇒ embedding neighbors are geographically
   closer than chance.

3. **LABES / cluster / STL alignment.** Whether embedding neighbors are more similar
   in independent landscape descriptors (LABES indicators; Leiden cluster; STL class
   if a per-point column is available) than random pairs. Quantifies whether the
   field's structure tracks landscape character, not just coordinates.

All metrics are computed on **subsamples** (no dense all-pairs, no N×N over 7.2M —
per the project constraint). kNN is rectangular query×reference retrieval, chunked.

Split + exclusion (2026-07-06 audit finding 1): the default query/ref split is the
buffered ``spatial_block_split`` (no ref within the buffer of a query block);
``--split burst`` reproduces the legacy reports, whose burst split let co-located
captures cross the split. ``--exclude-radius-m R`` additionally drops conditional-KDE
neighbors within R metres of the query's true location, so the gain cannot come from
exact-spot recognition at all — the strictest, generalization-only variant.

Usage
-----
    conda run -n baukultur_vpr python -m bidirectional_model.eval_field \
        --ckpt bidirectional_model/checkpoints/phase1/final.pt \
        --n-ref 200000 --n-query 5000 --k 50 --bandwidth-m 5000 \
        --space both --out bidirectional_model/eval/field_report

Writes ``<out>.json`` (full numbers) and ``<out>.md`` (a readable summary).
Nothing is trained; the checkpoint is only used in eval mode for the joint space,
and ``--space raw`` skips the model entirely.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np
import torch

from . import data as _data
from .feature_spec import coords_only_feature_spec


LN2 = math.log(2.0)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass
class EvalConfig:
    ckpt: str = "bidirectional_model/checkpoints/phase1/final.pt"
    n_ref: int = 200_000          # reference bank size (drawn from TRAIN bursts)
    n_query: int = 5_000          # held-out queries (drawn from VAL bursts)
    n_prior: int = 30_000         # ref coords used for the image-free prior KDE
    k: int = 50                   # neighbors per query for the conditional KDE
    bandwidth_m: float = 5_000.0  # Gaussian KDE bandwidth in metres
    knn_temperature: float = 0.05  # softmax temp on cosine sims for neighbor weights
    space: str = "both"           # "raw" | "joint" | "both"
    val_fraction: float = 0.02
    # Query/ref split. "spatial_block" (default) = the buffered spatial holdout
    # (train.spatial_block_split), so no ref sits within the buffer of a query
    # block; "burst" reproduces the legacy reports (leaky: co-located captures
    # cross the split — 2026-07-06 audit finding 1).
    split: str = "spatial_block"
    split_block_m: float = 2000.0
    split_buffer_m: float = 1000.0
    # >0: drop conditional-KDE neighbors within this many metres of the query's
    # true location. Removes the trivial place-recognition channel (a co-located
    # twin in the ref bank) so the gain measures generalization: "the embedding
    # says where this KIND of place is", not "I have seen this exact spot".
    exclude_radius_m: float = 0.0
    # >0: shrink the conditional KDE toward the prior, p^ = (1-eps)*KDE + eps*prior.
    # Repairs the estimator's unbounded log-loss: without it, one confidently-
    # wrong query (all k neighbors in another region) contributes tens of
    # negative nats — under the leak-free spatial split those queries are no
    # longer rescued by co-located twins and a ~26% tail flipped the MEAN gain
    # sign (2026-07-06: mean -0.762 vs median +1.51, 73.5% positive). Bounds the
    # per-query gain at log(eps); positives shrink by at most log(1-eps); a
    # coverage-only field still cannot pass (gain stays ~0 < the 0.1 gate).
    prior_floor_eps: float = 0.0
    seed: int = 0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    q_chunk: int = 512            # query rows per kNN matmul block
    labes_indicators: int = 12    # how many LABES indicators to score for alignment
    out: str = "bidirectional_model/eval/field_report"
    # --- post-hoc MDN density calibration (v2 retrain, §B2 item 1) ---
    # `--calibrate-density` switches this script into the standalone variance-
    # temperature scaler: fit a single scalar s (Sigma -> s^2 Sigma on every
    # mixture component) on one half of the held-out val queries so HPD coverage
    # at the nominal level hits its target, and report before/after cov@50/90 on
    # the OTHER half. Complements the in-training --cov-calib-weight term.
    calibrate_density: bool = False
    calib_n_query: int = 4_000        # val queries (split into fit/report halves)
    calib_n_samples: int = 512        # Monte-Carlo draws per query for HPD mass
    calib_target_level: float = 0.9   # the nominal level the fit targets
    calib_s_min: float = 0.5
    calib_s_max: float = 8.0
    calib_s_steps: int = 25           # log-spaced temperature grid

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Data loading (column-selective, memmap gather — never the full 7.2M embeddings)
# ---------------------------------------------------------------------------
@dataclass
class _Sources:
    norm_xy: np.ndarray        # (N, 2) normalized coords
    lv95_xy: np.ndarray        # (N, 2) metres
    burst_keys: np.ndarray     # (N,)
    cluster: np.ndarray        # (N,)
    embeddings: np.memmap      # (N, D) float16
    labes_path: Optional[str]
    stl: Optional[np.ndarray]  # (N,) per-point STL class id, or None


def _load_sources(want_labes: bool) -> _Sources:
    import pyarrow.parquet as pq

    # F8 gate: refuse pre-repair manifest meta (coords would be misaligned
    # with embedding rows; same contract as the training data layer).
    _data.require_alignment_repair()
    gp = _data.gp_config
    cols = [
        "global_index",
        "norm_easting",
        "norm_northing",
        "lv95_easting",
        "lv95_northing",
        "pano_id",
        "source",
    ]
    manifest = pq.read_table(gp.manifest_path(), columns=cols).to_pandas()
    n = len(manifest)
    assert (manifest["global_index"].to_numpy() == np.arange(n)).all(), (
        "manifest not in global_index order"
    )

    norm_xy = np.stack(
        [
            manifest["norm_easting"].to_numpy(np.float32),
            manifest["norm_northing"].to_numpy(np.float32),
        ],
        axis=1,
    )
    lv95_xy = np.stack(
        [
            manifest["lv95_easting"].to_numpy(np.float64),
            manifest["lv95_northing"].to_numpy(np.float64),
        ],
        axis=1,
    )
    burst_keys = _data.build_burst_keys(
        manifest["pano_id"],
        manifest["source"],
        manifest["lv95_easting"],
        manifest["lv95_northing"],
    )
    cluster = np.asarray(_data.load_canonical_cluster_labels()).astype(np.int64)
    embeddings = _data.open_embedding_memmap()
    assert embeddings.shape[0] == n, "embedding memmap row count mismatch"

    # Optional per-point STL class, if a master parquet exposes one.
    stl = _try_load_stl(n)

    labes_path = _data.LABES_PATH if (want_labes and os.path.exists(_data.LABES_PATH)) else None
    return _Sources(
        norm_xy=norm_xy,
        lv95_xy=lv95_xy,
        burst_keys=burst_keys,
        cluster=cluster,
        embeddings=embeddings,
        labes_path=labes_path,
        stl=stl,
    )


def _try_load_stl(n: int) -> Optional[np.ndarray]:
    """Best-effort: a per-point STL class column from the s14 master parquet.

    The exact filename/column isn't guaranteed, so we probe a few candidates and
    return None (skip the STL metric) if nothing matches.
    """
    import pyarrow.parquet as pq

    gp = _data.gp_config
    candidates = [
        os.path.join(gp.OUTPUT_DIR, "master_per_image.parquet"),
        os.path.join(gp.OUTPUT_DIR, "final_per_image.parquet"),
        os.path.join(gp.OUTPUT_DIR, "s14_master.parquet"),
    ]
    col_candidates = ("stl_typ_nr", "stl_class", "stl_dominant", "stl_typ")
    for path in candidates:
        if not os.path.exists(path):
            continue
        try:
            schema = pq.read_schema(path)
            for col in col_candidates:
                if col in schema.names:
                    arr = pq.read_table(path, columns=[col]).to_pandas()[col]
                    codes = arr.astype("category").cat.codes.to_numpy().astype(np.int64)
                    if len(codes) == n:
                        return codes
        except Exception:
            continue
    return None


# ---------------------------------------------------------------------------
# Embedding spaces
# ---------------------------------------------------------------------------
def _gather_embeddings(memmap: np.memmap, idx: np.ndarray) -> np.ndarray:
    """Gather rows (sorted I/O for memmap speed) and return float32, restored order."""
    order = np.argsort(idx)
    sorted_idx = idx[order]
    rows = np.ascontiguousarray(memmap[sorted_idx]).astype(np.float32)
    out = np.empty_like(rows)
    out[order] = rows
    return out


def _encode_joint(emb_raw: np.ndarray, ckpt: str, device: str) -> np.ndarray:
    """Project raw embeddings onto the trained joint sphere (image tower)."""
    from .inference import encode_images, load_model_from_checkpoint

    model, _spec, _payload = load_model_from_checkpoint(ckpt, map_location=device, head="none")
    z = encode_images(model, emb_raw, batch_size=4096, device=device)
    return z.numpy().astype(np.float32)


def _l2norm(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


# ---------------------------------------------------------------------------
# kNN retrieval (rectangular query x reference, chunked on device)
# ---------------------------------------------------------------------------
@torch.no_grad()
def _knn(
    queries: np.ndarray,
    bank: np.ndarray,
    k: int,
    *,
    device: str,
    q_chunk: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Top-k cosine neighbors of each query within ``bank``.

    Both inputs are L2-normed upstream so cosine == dot. Returns
    ``(idx (Q, k), sim (Q, k))``. ``bank`` lives on ``device`` as fp16 to fit a
    200k x 4096 reference comfortably; sims are upcast to fp32 for top-k.
    """
    dev = torch.device(device)
    bank_t = torch.as_tensor(bank, device=dev, dtype=torch.float16)
    Q = queries.shape[0]
    idx_out = np.empty((Q, k), dtype=np.int64)
    sim_out = np.empty((Q, k), dtype=np.float32)
    for s in range(0, Q, q_chunk):
        q = torch.as_tensor(queries[s : s + q_chunk], device=dev, dtype=torch.float16)
        sims = (q @ bank_t.t()).float()  # (q, n_ref)
        topv, topi = sims.topk(k, dim=1)
        idx_out[s : s + q.shape[0]] = topi.cpu().numpy()
        sim_out[s : s + q.shape[0]] = topv.cpu().numpy()
    return idx_out, sim_out


def _mask_excluded_neighbors(
    nbr_sim: np.ndarray,      # (Q, k)
    nbr_lv95: np.ndarray,     # (Q, k, 2)
    query_lv95: np.ndarray,   # (Q, 2)
    radius_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """-inf the similarity of neighbors within ``radius_m`` of the query's true location.

    With a positive radius, a <=radius co-located twin of the query capture in
    the ref bank cannot carry the conditional KDE — the gain then measures what
    the embedding knows about where this KIND of place is (generalization),
    not exact-spot recognition (2026-07-06 audit finding 1). Returns the masked
    sims and a per-query "still has >=1 neighbor" validity mask.
    """
    if radius_m <= 0:
        return nbr_sim, np.ones(nbr_sim.shape[0], dtype=bool)
    d = np.linalg.norm(nbr_lv95 - query_lv95[:, None, :], axis=2)
    keep = d >= radius_m
    masked = np.where(keep, nbr_sim, -np.inf).astype(np.float32)
    return masked, keep.any(axis=1)


def _apply_prior_floor(cond: np.ndarray, prior: np.ndarray, eps: float) -> np.ndarray:
    """log((1-eps) * p_cond + eps * p_prior), elementwise over queries.

    The eps-mixture shrinkage toward the prior (see EvalConfig.prior_floor_eps):
    bounds each query's conditional-minus-prior gain below at log(eps), leaves
    positive gains nearly untouched (shrink <= |log(1-eps)|), and cannot make a
    coverage-only field pass the gate (its gain stays ~0).
    """
    if eps <= 0:
        return cond
    return np.logaddexp(math.log1p(-eps) + cond, math.log(eps) + prior)


# ---------------------------------------------------------------------------
# Kernel-density estimates of p(location | image) and p(location)
# ---------------------------------------------------------------------------
def _log_gauss2d(d2: np.ndarray, h: float) -> np.ndarray:
    """log N(.; 0, h^2 I_2) for squared distances ``d2`` (metres^2)."""
    return -math.log(2.0 * math.pi * h * h) - d2 / (2.0 * h * h)


def _conditional_logp(
    query_lv95: np.ndarray,   # (Q, 2)
    nbr_lv95: np.ndarray,     # (Q, k, 2)
    nbr_sim: np.ndarray,      # (Q, k)
    h: float,
    temperature: float,
) -> np.ndarray:
    """Similarity-weighted kNN KDE log-density at each query's true location."""
    # neighbor weights ~ softmax(cos_sim / temp)
    logw = nbr_sim / max(temperature, 1e-6)
    logw = logw - logw.max(axis=1, keepdims=True)
    logw = logw - np.log(np.exp(logw).sum(axis=1, keepdims=True))  # normalized log-weights
    diff = nbr_lv95 - query_lv95[:, None, :]
    d2 = (diff ** 2).sum(axis=2)              # (Q, k)
    log_kernel = _log_gauss2d(d2, h)          # (Q, k)
    terms = logw + log_kernel
    m = terms.max(axis=1, keepdims=True)
    return (m[:, 0] + np.log(np.exp(terms - m).sum(axis=1)))


def _prior_logp(
    query_lv95: np.ndarray,   # (Q, 2)
    prior_lv95: np.ndarray,   # (M, 2)
    h: float,
    *,
    device: str,
    chunk: int = 8192,
) -> np.ndarray:
    """Image-free KDE log-density: uniform mixture over a sample of all ref coords."""
    dev = torch.device(device)
    q = torch.as_tensor(query_lv95, device=dev, dtype=torch.float32)        # (Q, 2)
    M = prior_lv95.shape[0]
    const = math.log(2.0 * math.pi * h * h)
    running_max = torch.full((q.shape[0],), -math.inf, device=dev)
    running_sum = torch.zeros(q.shape[0], device=dev)
    for s in range(0, M, chunk):
        p = torch.as_tensor(prior_lv95[s : s + chunk], device=dev, dtype=torch.float32)  # (c, 2)
        d2 = torch.cdist(q, p).pow(2)                # (Q, c)
        logk = -const - d2 / (2.0 * h * h)           # (Q, c)
        block_max = logk.max(dim=1).values
        new_max = torch.maximum(running_max, block_max)
        running_sum = running_sum * torch.exp(running_max - new_max) + torch.exp(
            logk - new_max[:, None]
        ).sum(dim=1)
        running_max = new_max
    logp = running_max + torch.log(running_sum) - math.log(M)
    return logp.cpu().numpy()


# ---------------------------------------------------------------------------
# Alignment metrics (neighbor pairs vs random pairs)
# ---------------------------------------------------------------------------
def _neighbor_vs_random_distance(
    query_lv95: np.ndarray,
    nbr_top1_lv95: np.ndarray,
    ref_lv95: np.ndarray,
    rng: np.random.Generator,
) -> dict:
    nbr_d = np.linalg.norm(query_lv95 - nbr_top1_lv95, axis=1)
    rand_ref = ref_lv95[rng.integers(0, ref_lv95.shape[0], size=query_lv95.shape[0])]
    rand_d = np.linalg.norm(query_lv95 - rand_ref, axis=1)
    return {
        "median_neighbor_dist_m": float(np.median(nbr_d)),
        "median_random_dist_m": float(np.median(rand_d)),
        "ratio_neighbor_over_random": float(np.median(nbr_d) / max(np.median(rand_d), 1e-9)),
    }


def _cluster_agreement(
    query_cluster: np.ndarray,
    nbr_top1_cluster: np.ndarray,
    ref_cluster: np.ndarray,
    rng: np.random.Generator,
) -> dict:
    nbr_agree = float((query_cluster == nbr_top1_cluster).mean())
    rand_ref = ref_cluster[rng.integers(0, ref_cluster.shape[0], size=query_cluster.shape[0])]
    rand_agree = float((query_cluster == rand_ref).mean())
    return {
        "neighbor_cluster_agreement": nbr_agree,
        "random_cluster_agreement": rand_agree,
        "lift": float(nbr_agree / max(rand_agree, 1e-9)),
    }


def _labes_alignment(
    labes_path: str,
    q_idx: np.ndarray,
    ref_idx: np.ndarray,
    nbr_top1_ref_pos: np.ndarray,   # position into ref_idx of each query's top-1 nbr
    n_indicators: int,
    rng: np.random.Generator,
) -> dict:
    """Mean |Δindicator| for neighbor pairs vs random pairs, standardized per column.

    Lower-for-neighbors ⇒ embedding neighbors are more alike in LABES than chance,
    i.e. the field tracks landscape character beyond coordinates.
    """
    import pyarrow.parquet as pq

    schema = pq.read_schema(labes_path)
    ind_cols = [c for c in schema.names if c.startswith("labes_ind")][:n_indicators]
    if not ind_cols:
        return {"available": False}
    need = np.unique(np.concatenate([q_idx, ref_idx]))
    tbl = pq.read_table(labes_path, columns=["global_index", *ind_cols]).to_pandas()
    tbl = tbl.set_index("global_index")
    vals = tbl.loc[need].to_numpy(np.float64)
    pos = {int(g): i for i, g in enumerate(need)}
    # per-column std for standardization (NaN-robust)
    col_std = np.nanstd(vals, axis=0)
    col_std[~np.isfinite(col_std) | (col_std < 1e-9)] = 1.0

    q_pos = np.array([pos[int(g)] for g in q_idx])
    nbr_g = ref_idx[nbr_top1_ref_pos]
    nbr_pos = np.array([pos[int(g)] for g in nbr_g])
    rand_g = ref_idx[rng.integers(0, ref_idx.shape[0], size=q_idx.shape[0])]
    rand_pos = np.array([pos[int(g)] for g in rand_g])

    def _mean_abs_delta(a_pos: np.ndarray, b_pos: np.ndarray) -> float:
        d = np.abs(vals[a_pos] - vals[b_pos]) / col_std[None, :]
        return float(np.nanmean(d))

    nbr_delta = _mean_abs_delta(q_pos, nbr_pos)
    rand_delta = _mean_abs_delta(q_pos, rand_pos)
    return {
        "available": True,
        "n_indicators": len(ind_cols),
        "neighbor_mean_abs_delta_z": nbr_delta,
        "random_mean_abs_delta_z": rand_delta,
        "ratio_neighbor_over_random": float(nbr_delta / max(rand_delta, 1e-9)),
    }


def _stl_agreement(
    stl: np.ndarray, q_idx: np.ndarray, nbr_g: np.ndarray, rng: np.random.Generator
) -> dict:
    q_stl = stl[q_idx]
    nbr_stl = stl[nbr_g]
    nbr_agree = float((q_stl == nbr_stl).mean())
    rand_agree = float((q_stl == stl[rng.integers(0, stl.shape[0], size=q_idx.shape[0])]).mean())
    return {
        "available": True,
        "neighbor_stl_agreement": nbr_agree,
        "random_stl_agreement": rand_agree,
        "lift": float(nbr_agree / max(rand_agree, 1e-9)),
    }


# ---------------------------------------------------------------------------
# One space (raw or joint)
# ---------------------------------------------------------------------------
def _evaluate_space(
    name: str,
    q_vec: np.ndarray,
    ref_vec: np.ndarray,
    *,
    src: _Sources,
    q_idx: np.ndarray,
    ref_idx: np.ndarray,
    prior_lv95: np.ndarray,
    cfg: EvalConfig,
    rng: np.random.Generator,
) -> dict:
    q_lv95 = src.lv95_xy[q_idx]
    ref_lv95 = src.lv95_xy[ref_idx]

    nbr_idx, nbr_sim = _knn(
        _l2norm(q_vec), _l2norm(ref_vec), cfg.k, device=cfg.device, q_chunk=cfg.q_chunk
    )
    nbr_lv95 = ref_lv95[nbr_idx]                 # (Q, k, 2)

    # Optional exclusion radius: co-located refs cannot carry the conditional
    # KDE. Queries with every neighbor excluded are dropped from the metrics
    # (counted below) — they carry no estimate, not a zero.
    nbr_sim, valid_q = _mask_excluded_neighbors(
        nbr_sim, nbr_lv95, q_lv95, cfg.exclude_radius_m
    )
    n_dropped = int((~valid_q).sum())
    if n_dropped:
        q_idx = q_idx[valid_q]
        q_lv95 = q_lv95[valid_q]
        nbr_idx = nbr_idx[valid_q]
        nbr_sim = nbr_sim[valid_q]
        nbr_lv95 = nbr_lv95[valid_q]

    # Top-1 = highest-similarity NON-EXCLUDED neighbor (with radius 0 this is
    # column 0, byte-identical to the pre-audit behavior).
    top1_col = np.argmax(nbr_sim, axis=1)
    top1_pos = nbr_idx[np.arange(len(nbr_idx)), top1_col]  # position into ref_idx
    top1_lv95 = ref_lv95[top1_pos]
    top1_g = ref_idx[top1_pos]

    cond = _conditional_logp(q_lv95, nbr_lv95, nbr_sim, cfg.bandwidth_m, cfg.knn_temperature)
    prior = _prior_logp(q_lv95, prior_lv95, cfg.bandwidth_m, device=cfg.device)
    cond = _apply_prior_floor(cond, prior, cfg.prior_floor_eps)
    gain = cond - prior

    # Tail forensics: how often is the retrieval a confident regional miss?
    d_top1 = np.linalg.norm(q_lv95 - top1_lv95, axis=1)

    out = {
        "headline_conditional_minus_prior": {
            "mean_gain_nats": float(np.mean(gain)),
            "mean_gain_bits": float(np.mean(gain) / LN2),
            "median_gain_nats": float(np.median(gain)),
            "frac_queries_positive_gain": float((gain > 0).mean()),
            "gain_quantiles_nats": {
                f"p{q:02d}": float(np.percentile(gain, q)) for q in (5, 25, 75, 95)
            },
            "frac_top1_neighbor_beyond_20km": float((d_top1 > 20_000.0).mean()),
            "mean_cond_logp": float(np.mean(cond)),
            "mean_prior_logp": float(np.mean(prior)),
            "bandwidth_m": cfg.bandwidth_m,
            "exclude_radius_m": cfg.exclude_radius_m,
            "prior_floor_eps": cfg.prior_floor_eps,
            "n_queries_scored": int(len(q_idx)),
            "n_queries_dropped_all_neighbors_excluded": n_dropped,
        },
        "spatial_neighbor_preservation": _neighbor_vs_random_distance(
            q_lv95, top1_lv95, ref_lv95, rng
        ),
        "cluster_alignment": _cluster_agreement(
            src.cluster[q_idx], src.cluster[top1_g], src.cluster[ref_idx], rng
        ),
    }
    if src.labes_path is not None:
        out["labes_alignment"] = _labes_alignment(
            src.labes_path, q_idx, ref_idx, top1_pos, cfg.labes_indicators, rng
        )
    if src.stl is not None:
        out["stl_alignment"] = _stl_agreement(src.stl, q_idx, top1_g, rng)
    return out


# ---------------------------------------------------------------------------
# Post-hoc MDN density calibration (v2 retrain, DEFERRED_BACKLOG §B2 item 1)
# ---------------------------------------------------------------------------
# The trained density is overconfident: HPD coverage at nominal 90% sat at
# ~0.69-0.70 across phases 4-6 (the single standing quantitative open item).
# This is the POST-HOC half of the two-pronged fix: fit ONE scalar variance
# temperature s (Sigma_k -> s^2 Sigma_k, i.e. scale_tril -> s * scale_tril, on
# every component incl. the hedge) on held-out val queries, so that the HPD
# coverage at the nominal target level hits its target. The mixture means,
# weights and mode locations are untouched — only the spread is re-scaled, so
# localization deliverables are invariant and only calibration moves.
#
# The per-query calibration quantity u (the HPD mass needed to cover the truth)
# is estimated by Monte Carlo from the mixture itself: u = P_{x~q}(q(x) >=
# q(truth)). eval_field_deliverables computes the same u by grid enumeration
# normalized over the CH grid; the MC estimate includes off-grid mass (a
# near-negligible difference for a field over Switzerland) and needs no grid,
# which also makes it exactly testable on synthetic mixtures (--selftest).
def _scale_mdn_variance(params, s: float):
    """MDNParams with every component's covariance scaled by s^2 (tril by s)."""
    from .model import MDNParams

    return MDNParams(
        logits=params.logits,
        means=params.means,
        scale_tril=params.scale_tril * float(s),
    )


@torch.no_grad()
def _mc_hpd_mass(params, coords_normed: torch.Tensor, *, n_samples: int, seed: int) -> np.ndarray:
    """Hard-indicator Monte-Carlo HPD mass at the truth, deterministic per seed."""
    from .loss import mdn_hpd_mass_at_truth

    gen_state = torch.random.get_rng_state()
    try:
        torch.manual_seed(seed)
        u = mdn_hpd_mass_at_truth(
            params, coords_normed, n_samples=n_samples, logp_temp=0.0
        )
    finally:
        torch.random.set_rng_state(gen_state)
    return u.cpu().numpy().astype(np.float64)


def _coverage_stats(u: np.ndarray) -> dict:
    us = np.sort(u)
    ecdf_dev = float(np.mean(np.abs(us - (np.arange(1, len(us) + 1) / len(us)))))
    return {
        "coverage_at_nominal_50": float((u <= 0.5).mean()),
        "coverage_at_nominal_80": float((u <= 0.8).mean()),
        "coverage_at_nominal_90": float((u <= 0.9).mean()),
        "mean_abs_ecdf_deviation": ecdf_dev,
    }


def fit_variance_temperature(
    params,
    coords_normed: torch.Tensor,
    *,
    target_level: float = 0.9,
    s_min: float = 0.5,
    s_max: float = 8.0,
    s_steps: int = 25,
    n_samples: int = 512,
    seed: int = 0,
) -> tuple[float, list[dict]]:
    """Grid-fit the scalar variance temperature on (params, truths).

    Chooses the s whose coverage at ``target_level`` is closest to the target;
    ties broken by the smaller mean |ECDF deviation| (full-distribution
    calibration). Returns ``(s_best, per-s table)``. Coverage@level is
    monotone-increasing in s in practice (wider density => smaller u), so a
    log-spaced grid brackets the crossing; s_steps=25 resolves it to ~10%.
    """
    if not (0.0 < target_level < 1.0):
        raise ValueError(f"target_level must be in (0, 1), got {target_level}")
    if not (0.0 < s_min < s_max):
        raise ValueError(f"need 0 < s_min < s_max, got {s_min}, {s_max}")
    table: list[dict] = []
    grid = np.logspace(math.log10(s_min), math.log10(s_max), s_steps)
    for s in grid:
        u = _mc_hpd_mass(
            _scale_mdn_variance(params, float(s)), coords_normed,
            n_samples=n_samples, seed=seed,
        )
        st = _coverage_stats(u)
        cov = float((u <= target_level).mean())
        table.append({"s": float(s), f"coverage_at_{target_level:g}": cov, **st})
    errs = np.array([abs(row[f"coverage_at_{target_level:g}"] - target_level) for row in table])
    devs = np.array([row["mean_abs_ecdf_deviation"] for row in table])
    # closest coverage; break near-ties (within half a query's worth) on ECDF dev
    tol = 0.5 / max(coords_normed.shape[0], 1)
    near = errs <= errs.min() + tol
    cand = np.where(near)[0]
    best = int(cand[np.argmin(devs[cand])])
    return float(table[best]["s"]), table


def run_density_calibration(cfg: EvalConfig) -> dict:
    """Standalone post-hoc scaler: fit s on half the val queries, report the rest.

    Loads the checkpoint's MDN, draws ``calib_n_query`` held-out val queries from
    the leak-free spatial split, fits the variance temperature on the first half
    and reports before/after coverage on the second (never the fit half — the
    reported numbers are honest held-out calibration). Writes
    ``<out>_calibration.json`` (incl. the fitted ``variance_temperature`` for
    inference-side use) and ``<out>_calibration.md``.
    """
    from .inference import image_location_density, load_model_from_checkpoint
    from .train import spatial_block_split

    t0 = time.time()
    print(f"[calibrate] config: {json.dumps(cfg.to_dict(), indent=2)}")
    src = _load_sources(want_labes=False)
    if cfg.split != "spatial_block":
        raise ValueError(
            "density calibration must run on the leak-free spatial_block split "
            f"(got --split {cfg.split!r}); the burst split's co-located twins "
            "would understate the miscalibration being fixed"
        )
    _train_idx, val_idx = spatial_block_split(
        src.burst_keys, src.lv95_xy, cfg.val_fraction,
        block_m=cfg.split_block_m, buffer_m=cfg.split_buffer_m, seed=cfg.seed,
    )
    rng = np.random.default_rng(cfg.seed)
    q_idx = np.sort(rng.choice(val_idx, size=min(cfg.calib_n_query, len(val_idx)), replace=False))
    # fit/report halves are disjoint by a random permutation of the queries
    perm = rng.permutation(len(q_idx))
    half = len(q_idx) // 2
    fit_rows, rep_rows = perm[:half], perm[half:]
    print(f"[calibrate] val queries: {len(q_idx):,} ({len(fit_rows):,} fit / "
          f"{len(rep_rows):,} report)")

    model, _spec, payload = load_model_from_checkpoint(cfg.ckpt, map_location=cfg.device)
    if model.density_head is None:
        raise RuntimeError(f"{cfg.ckpt} has no density head — nothing to calibrate")

    q_raw = _gather_embeddings(src.embeddings, q_idx)
    params = image_location_density(model, q_raw, batch_size=1024, device=cfg.device)
    coords = torch.as_tensor(src.norm_xy[q_idx], dtype=torch.float32)

    def _rows(params_all, rows):
        from .model import MDNParams

        r = torch.as_tensor(rows, dtype=torch.long)
        return MDNParams(
            logits=params_all.logits[r],
            means=params_all.means[r],
            scale_tril=params_all.scale_tril[r],
        )

    s_best, table = fit_variance_temperature(
        _rows(params, fit_rows), coords[fit_rows],
        target_level=cfg.calib_target_level,
        s_min=cfg.calib_s_min, s_max=cfg.calib_s_max, s_steps=cfg.calib_s_steps,
        n_samples=cfg.calib_n_samples, seed=cfg.seed,
    )
    rep_params = _rows(params, rep_rows)
    rep_coords = coords[rep_rows]
    before = _coverage_stats(_mc_hpd_mass(
        rep_params, rep_coords, n_samples=cfg.calib_n_samples, seed=cfg.seed + 1))
    after = _coverage_stats(_mc_hpd_mass(
        _scale_mdn_variance(rep_params, s_best), rep_coords,
        n_samples=cfg.calib_n_samples, seed=cfg.seed + 1))
    # NLL cost of the widening (per-row exact density, normed measure).
    from .loss import mdn_nll

    nll_before = float(mdn_nll(rep_params, rep_coords).item())
    nll_after = float(mdn_nll(_scale_mdn_variance(rep_params, s_best), rep_coords).item())

    results = {
        "config": cfg.to_dict(),
        "checkpoint": cfg.ckpt,
        "checkpoint_step": payload.get("step"),
        "variance_temperature": s_best,
        "target_level": cfg.calib_target_level,
        "n_fit": int(len(fit_rows)),
        "n_report": int(len(rep_rows)),
        "report_before": {**before, "mean_nll_normed": nll_before},
        "report_after": {**after, "mean_nll_normed": nll_after},
        "fit_table": table,
        "note": (
            "u estimated by Monte-Carlo HPD from the mixture itself (off-grid mass "
            "included); eval_field_deliverables' grid HPD is the CH-normalized twin. "
            "Apply at inference as scale_tril *= variance_temperature."
        ),
        "elapsed_s": round(time.time() - t0, 1),
    }
    out = cfg.out + "_calibration"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out + ".json", "w") as f:
        json.dump(results, f, indent=2)
    md = [
        "# Post-hoc MDN variance-temperature calibration",
        "",
        f"- checkpoint: `{cfg.ckpt}` (step {results['checkpoint_step']})",
        f"- fitted variance temperature s = **{s_best:.3f}** "
        f"(target: coverage@{cfg.calib_target_level:g} = {cfg.calib_target_level:g}; "
        f"{len(fit_rows):,} fit / {len(rep_rows):,} report queries, spatial split)",
        "",
        "| metric (report half) | before | after |",
        "|---|---|---|",
        f"| coverage@50% | {before['coverage_at_nominal_50']:.3f} | {after['coverage_at_nominal_50']:.3f} |",
        f"| coverage@80% | {before['coverage_at_nominal_80']:.3f} | {after['coverage_at_nominal_80']:.3f} |",
        f"| coverage@90% | {before['coverage_at_nominal_90']:.3f} | {after['coverage_at_nominal_90']:.3f} |",
        f"| mean abs ECDF dev | {before['mean_abs_ecdf_deviation']:.3f} | {after['mean_abs_ecdf_deviation']:.3f} |",
        f"| mean NLL (normed) | {nll_before:.3f} | {nll_after:.3f} |",
        "",
        "> Means / weights / modes are untouched (only Sigma is scaled): mode "
        "localization is invariant, only the density's honesty about its own "
        "uncertainty changes.",
    ]
    with open(out + ".md", "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"[calibrate] s={s_best:.3f}  cov@90 {before['coverage_at_nominal_90']:.3f} "
          f"-> {after['coverage_at_nominal_90']:.3f}  (wrote {out}.json/.md, "
          f"{results['elapsed_s']}s)")
    return results


def selftest_calibration(device: str = "cpu") -> None:
    """Known-answer smoke of the post-hoc scaler on a synthetic mixture.

    Truths are drawn from a K-component 2-D mixture with scales sigma_true; the
    'model' is handed the SAME mixture but 2x overconfident (scale_tril / 2).
    A correct scaler must (a) read the overconfidence (cov@90 well below 0.9
    before), (b) recover s ~ 2, (c) restore cov@90 ~ 0.9 after. Fails loudly.
    CPU-only, seconds.
    """
    from .model import MDNParams

    torch.manual_seed(0)
    B, K = 600, 3
    logits = torch.randn(B, K) * 0.5
    means = (torch.rand(B, K, 2) - 0.5) * 1.0
    sig = 0.02 + 0.06 * torch.rand(B, K)
    tril_true = torch.zeros(B, K, 2, 2)
    tril_true[..., 0, 0] = sig
    tril_true[..., 1, 1] = sig
    true_params = MDNParams(logits=logits, means=means, scale_tril=tril_true)
    mix = torch.distributions.Categorical(logits=logits)
    comp = torch.distributions.MultivariateNormal(loc=means, scale_tril=tril_true)
    truths = torch.distributions.MixtureSameFamily(mix, comp).sample()  # (B, 2)

    overconf = _scale_mdn_variance(true_params, 0.5)  # 2x too tight
    before = _coverage_stats(_mc_hpd_mass(overconf, truths, n_samples=512, seed=1))
    s_best, _table = fit_variance_temperature(
        overconf, truths, target_level=0.9, s_min=0.5, s_max=8.0, s_steps=25,
        n_samples=512, seed=1,
    )
    after = _coverage_stats(_mc_hpd_mass(
        _scale_mdn_variance(overconf, s_best), truths, n_samples=512, seed=2))
    print(f"[selftest] overconfident cov@90 = {before['coverage_at_nominal_90']:.3f} "
          f"(expected << 0.9)")
    print(f"[selftest] fitted s = {s_best:.3f} (expected ~2)")
    print(f"[selftest] calibrated cov@90 = {after['coverage_at_nominal_90']:.3f} "
          f"(expected ~0.9)")
    assert before["coverage_at_nominal_90"] < 0.75, (
        f"selftest: the 2x-overconfident mixture should read cov@90 << 0.9, got "
        f"{before['coverage_at_nominal_90']:.3f}"
    )
    assert 1.5 <= s_best <= 3.0, (
        f"selftest: fitted temperature {s_best:.3f} outside [1.5, 3.0] — the "
        "scaler did not recover the injected 2x overconfidence"
    )
    assert abs(after["coverage_at_nominal_90"] - 0.9) <= 0.05, (
        f"selftest: calibrated cov@90 {after['coverage_at_nominal_90']:.3f} not "
        "within 0.05 of 0.9"
    )
    print("[selftest] density-calibration selftest PASSED")


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def run(cfg: EvalConfig) -> dict:
    from .train import burst_aware_split, spatial_block_split

    t0 = time.time()
    print(f"[eval_field] config: {json.dumps(cfg.to_dict(), indent=2)}")
    want_labes = True
    src = _load_sources(want_labes=want_labes)
    n = src.norm_xy.shape[0]
    print(f"[eval_field] loaded {n:,} rows in {time.time() - t0:.1f}s "
          f"(labes={'yes' if src.labes_path else 'no'}, stl={'yes' if src.stl is not None else 'no'})")

    # Query/ref split mirrors training. "spatial_block" (default) is the
    # leak-free split of record; "burst" reproduces the legacy reports.
    if cfg.split == "spatial_block":
        train_idx, val_idx = spatial_block_split(
            src.burst_keys, src.lv95_xy, cfg.val_fraction,
            block_m=cfg.split_block_m, buffer_m=cfg.split_buffer_m, seed=cfg.seed,
        )
    elif cfg.split == "burst":
        print("[eval_field] WARNING: legacy 'burst' split — co-located captures "
              "cross the split (audit finding 1); reproduction runs only")
        train_idx, val_idx = burst_aware_split(src.burst_keys, cfg.val_fraction, seed=cfg.seed)
    else:
        raise ValueError(f"unknown split: {cfg.split!r}")
    rng = np.random.default_rng(cfg.seed)
    ref_idx = np.sort(rng.choice(train_idx, size=min(cfg.n_ref, len(train_idx)), replace=False))
    q_idx = np.sort(rng.choice(val_idx, size=min(cfg.n_query, len(val_idx)), replace=False))
    prior_pos = rng.choice(ref_idx.shape[0], size=min(cfg.n_prior, ref_idx.shape[0]), replace=False)
    prior_lv95 = src.lv95_xy[ref_idx[prior_pos]]
    print(f"[eval_field] ref={len(ref_idx):,}  query={len(q_idx):,}  prior_sample={len(prior_lv95):,}")

    # Gather raw embeddings once (both spaces derive from these).
    t1 = time.time()
    ref_raw = _gather_embeddings(src.embeddings, ref_idx)
    q_raw = _gather_embeddings(src.embeddings, q_idx)
    print(f"[eval_field] gathered embeddings in {time.time() - t1:.1f}s "
          f"(ref {ref_raw.shape}, query {q_raw.shape})")

    results: dict = {
        "config": cfg.to_dict(),
        "n_rows": int(n),
        "n_ref": int(len(ref_idx)),
        "n_query": int(len(q_idx)),
        "spaces": {},
    }

    if cfg.space in ("raw", "both"):
        print("[eval_field] evaluating RAW DINOv3 space ...")
        results["spaces"]["raw"] = _evaluate_space(
            "raw", q_raw, ref_raw, src=src, q_idx=q_idx, ref_idx=ref_idx,
            prior_lv95=prior_lv95, cfg=cfg, rng=np.random.default_rng(cfg.seed + 1),
        )

    if cfg.space in ("joint", "both"):
        print("[eval_field] projecting to joint sphere + evaluating ...")
        q_joint = _encode_joint(q_raw, cfg.ckpt, cfg.device)
        ref_joint = _encode_joint(ref_raw, cfg.ckpt, cfg.device)
        results["spaces"]["joint"] = _evaluate_space(
            "joint", q_joint, ref_joint, src=src, q_idx=q_idx, ref_idx=ref_idx,
            prior_lv95=prior_lv95, cfg=cfg, rng=np.random.default_rng(cfg.seed + 2),
        )

    results["elapsed_s"] = round(time.time() - t0, 1)
    _write_reports(cfg, results)
    return results


def _write_reports(cfg: EvalConfig, results: dict) -> None:
    os.makedirs(os.path.dirname(cfg.out) or ".", exist_ok=True)
    with open(cfg.out + ".json", "w") as f:
        json.dump(results, f, indent=2)

    lines = ["# Section 6.3 field evaluation: landscape-driven vs coverage-driven", ""]
    lines.append(f"- rows={results['n_rows']:,}  ref={results['n_ref']:,}  query={results['n_query']:,}")
    lines.append(f"- bandwidth={cfg.bandwidth_m:.0f} m  k={cfg.k}  elapsed={results['elapsed_s']}s")
    lines.append(
        f"- split={cfg.split}  exclude_radius={cfg.exclude_radius_m:.0f} m"
        f"  prior_floor_eps={cfg.prior_floor_eps:g}"
        + ("  (legacy leaky split — reproduction only)" if cfg.split == "burst" else "")
    )
    lines.append("")
    for space, r in results["spaces"].items():
        h = r["headline_conditional_minus_prior"]
        sp = r["spatial_neighbor_preservation"]
        verdict = (
            "LANDSCAPE-DRIVEN ✅" if h["mean_gain_nats"] > 0.1 and h["frac_queries_positive_gain"] > 0.6
            else "WEAK / COVERAGE-DOMINATED ⚠️"
        )
        lines += [
            f"## {space} space — {verdict}",
            f"- conditional−prior gain: **{h['mean_gain_nats']:.3f} nats** "
            f"({h['mean_gain_bits']:.3f} bits), median {h['median_gain_nats']:.3f}",
            f"- queries with positive gain: {h['frac_queries_positive_gain'] * 100:.1f}%",
            f"- neighbor vs random distance: {sp['median_neighbor_dist_m'] / 1000:.1f} km "
            f"vs {sp['median_random_dist_m'] / 1000:.1f} km "
            f"(ratio {sp['ratio_neighbor_over_random']:.3f})",
            f"- cluster agreement lift: {r['cluster_alignment']['lift']:.2f}×",
        ]
        if "labes_alignment" in r and r["labes_alignment"].get("available"):
            la = r["labes_alignment"]
            lines.append(
                f"- LABES |Δ| neighbor/random: {la['ratio_neighbor_over_random']:.3f} "
                f"(<1 ⇒ neighbors more alike; {la['n_indicators']} indicators)"
            )
        if "stl_alignment" in r and r["stl_alignment"].get("available"):
            lines.append(f"- STL class agreement lift: {r['stl_alignment']['lift']:.2f}×")
        lines.append("")
    lines.append(
        "> Interpretation: a positive, well-separated conditional−prior gain means the "
        "image carries location information beyond the Mapillary coverage prior — the "
        "field is landscape-driven. A gain near zero means the smooth field is mostly "
        "reproducing where vehicles drove."
    )
    with open(cfg.out + ".md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[eval_field] wrote {cfg.out}.json and {cfg.out}.md")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _parse_args() -> tuple[EvalConfig, bool]:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ckpt", default=EvalConfig.ckpt)
    p.add_argument("--n-ref", type=int, default=EvalConfig.n_ref)
    p.add_argument("--n-query", type=int, default=EvalConfig.n_query)
    p.add_argument("--n-prior", type=int, default=EvalConfig.n_prior)
    p.add_argument("--k", type=int, default=EvalConfig.k)
    p.add_argument("--bandwidth-m", type=float, default=EvalConfig.bandwidth_m)
    p.add_argument("--knn-temperature", type=float, default=EvalConfig.knn_temperature)
    p.add_argument("--space", choices=("raw", "joint", "both"), default=EvalConfig.space)
    p.add_argument("--val-fraction", type=float, default=EvalConfig.val_fraction)
    p.add_argument("--split", choices=("spatial_block", "burst"), default=EvalConfig.split,
                   help="'spatial_block' (default) = buffered leak-free holdout; "
                        "'burst' reproduces the legacy (leaky) reports")
    p.add_argument("--split-block-m", type=float, default=EvalConfig.split_block_m)
    p.add_argument("--split-buffer-m", type=float, default=EvalConfig.split_buffer_m)
    p.add_argument("--exclude-radius-m", type=float, default=EvalConfig.exclude_radius_m,
                   help=">0 drops conditional-KDE neighbors within this many metres "
                        "of the query's true location (no exact-spot recognition)")
    p.add_argument("--prior-floor-eps", type=float, default=EvalConfig.prior_floor_eps,
                   help=">0 shrinks the conditional KDE toward the prior, "
                        "p^=(1-eps)*KDE+eps*prior — bounds the unbounded log-loss "
                        "tail (confident regional misses) at log(eps)")
    p.add_argument("--seed", type=int, default=EvalConfig.seed)
    p.add_argument("--device", default=EvalConfig.device)
    p.add_argument("--labes-indicators", type=int, default=EvalConfig.labes_indicators)
    p.add_argument("--out", default=EvalConfig.out)
    # Post-hoc MDN calibration mode (v2 retrain, §B2 item 1).
    # `--fit-sigma-temp` is the B2-spec spelling; both set the same mode.
    p.add_argument("--calibrate-density", "--fit-sigma-temp",
                   dest="calibrate_density", action="store_true",
                   help="run the standalone post-hoc variance-temperature scaler "
                        "on the checkpoint's MDN instead of the kNN probe: fit s "
                        "on half the val queries, report before/after cov@50/90 "
                        "on the other half; writes <out>_calibration.json/.md")
    p.add_argument("--selftest-calibration", action="store_true",
                   help="known-answer smoke of the scaler on a synthetic 2x-"
                        "overconfident mixture (CPU, seconds, no data touched)")
    p.add_argument("--calib-n-query", type=int, default=EvalConfig.calib_n_query)
    p.add_argument("--calib-n-samples", type=int, default=EvalConfig.calib_n_samples)
    p.add_argument("--calib-target-level", type=float, default=EvalConfig.calib_target_level)
    p.add_argument("--calib-s-min", type=float, default=EvalConfig.calib_s_min)
    p.add_argument("--calib-s-max", type=float, default=EvalConfig.calib_s_max)
    p.add_argument("--calib-s-steps", type=int, default=EvalConfig.calib_s_steps)
    a = p.parse_args()
    return EvalConfig(
        ckpt=a.ckpt, n_ref=a.n_ref, n_query=a.n_query, n_prior=a.n_prior, k=a.k,
        bandwidth_m=a.bandwidth_m, knn_temperature=a.knn_temperature, space=a.space,
        val_fraction=a.val_fraction, split=a.split, split_block_m=a.split_block_m,
        split_buffer_m=a.split_buffer_m, exclude_radius_m=a.exclude_radius_m,
        prior_floor_eps=a.prior_floor_eps,
        seed=a.seed, device=a.device,
        labes_indicators=a.labes_indicators, out=a.out,
        calibrate_density=a.calibrate_density,
        calib_n_query=a.calib_n_query, calib_n_samples=a.calib_n_samples,
        calib_target_level=a.calib_target_level, calib_s_min=a.calib_s_min,
        calib_s_max=a.calib_s_max, calib_s_steps=a.calib_s_steps,
    ), a.selftest_calibration


def main() -> None:
    cfg, selftest = _parse_args()
    if selftest:
        selftest_calibration()
        return
    if cfg.calibrate_density:
        run_density_calibration(cfg)
        return
    run(cfg)


if __name__ == "__main__":
    main()
