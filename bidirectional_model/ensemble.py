"""Partition ensemble: turn the many Leiden/HDBSCAN clustering runs into a
robustness-weighted *co-association* signal for training (overview.md sec.6.7).

Motivation
----------
The pipeline produces dozens of partitions of the same 7.2M points across
``DR tier x k x graph x resolution x seed`` (plus HDBSCAN). Any single one — e.g.
the 157-cluster ``pca256_k100_snn_jaccard_res100_seed0`` reference — is an
arbitrary slice of a continuum. Rather than supervise the model on one partition,
we distil the *whole ensemble* into a soft target:

    C[i, j] = (weighted fraction of partitions in which i and j are co-clustered)

Pairs that cluster together across many independent configs are robustly similar;
pairs that never co-cluster are robustly different; everything else is graded.
``C`` is the partition-*invariant* structure — exactly the "stable across the
robustness checks" notion the project already reports, expressed as a continuous
similarity instead of a discrete label.

This module owns three things:
1. discovering the on-disk partition files (resilient to runs still in progress),
2. materialising them into one ``(N, P)`` aligned label matrix + per-partition
   weights (so demoted PCA tiers do not dominate the canonical native runs),
3. the pure-torch per-batch co-association kernel ``coassociation_matrix`` used by
   ``loss.py`` (computed B x B *within a batch* — never the N x N over 7.2M).

Nothing here loads embeddings or trains; it only reads small int label vectors.
"""

from __future__ import annotations

import glob
import os
import sys
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import torch

# Reuse the graph-pipeline path config (single source of truth for OUTPUT_DIR).
# Import it directly via the same sys.path shim data.py uses, rather than importing
# data — that keeps `coassociation_matrix` (used by loss.py) free of the heavy
# pandas import the dataset pulls in.
sys.path.insert(
    0,
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "graph_pipeline"),
)
import config as gp_config  # noqa: E402


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------
def _tag_from_leiden_filename(path: str) -> str:
    """Extract the reduction tag from ``leiden_{tag}_k{..}_{graph}_res{..}_seed{..}.npy``.

    Returns the tag (e.g. ``pca256``, ``native4096``, ``umap64``) or ``""`` if the
    name does not match the expected leiden layout.
    """
    base = os.path.basename(path)
    if not base.startswith("leiden_") or not base.endswith(".npy"):
        return ""
    core = base[len("leiden_") : -len(".npy")]
    # tag is everything before the first "_k<digits>" segment.
    parts = core.split("_")
    tag_parts: list[str] = []
    for p in parts:
        if p.startswith("k") and p[1:].isdigit():
            break
        tag_parts.append(p)
    return "_".join(tag_parts)


def discover_partition_files(
    *,
    include_globs: Sequence[str] = ("leiden_*.npy",),
    exclude_substrings: Sequence[str] = (),
) -> list[str]:
    """Glob the output dir for partition label files, sorted for determinism.

    Defaults to every Leiden labelling. Pass e.g. ``("leiden_native*.npy",)`` to
    restrict to the canonical raw runs, or add ``"hdbscan_*_full_labels.npy"`` to
    fold in the density comparators. ``exclude_substrings`` drops any matching path
    (handy to skip a half-written run while the pipeline is still producing
    artifacts).
    """
    out_dir = gp_config.OUTPUT_DIR
    paths: list[str] = []
    for pattern in include_globs:
        paths.extend(glob.glob(os.path.join(out_dir, pattern)))
    paths = [p for p in paths if not any(s in p for s in exclude_substrings)]
    return sorted(set(paths))


def native_preferring_weight(baseline: float = 0.25) -> Callable[[str], float]:
    """Weight fn: canonical ``native*`` runs get 1.0, all diagnostic baselines
    (pca/umap/pacmap/hdbscan) get ``baseline``.

    Per the 2026-06-02 canonical decision (CANONICAL = direct raw graph
    clustering), the native runs are the gold standard and the DR tiers are
    secondary diagnostics — so they should not swamp the co-association signal.
    With the native runs not yet on disk, an all-baseline ensemble simply weights
    every run equally at ``baseline`` (the ratios are what matter, not the scale).
    """
    def _w(path: str) -> float:
        tag = _tag_from_leiden_filename(path)
        return 1.0 if tag.startswith("native") else float(baseline)

    return _w


# ---------------------------------------------------------------------------
# Materialised ensemble
# ---------------------------------------------------------------------------
@dataclass
class PartitionEnsemble:
    """An aligned stack of partitions over all N rows.

    Attributes
    ----------
    labels : (N, P) int32 — per-partition cluster id; negative = "no assignment"
        (HDBSCAN noise / ignore), excluded from co-association.
    weights : (P,) float32 — per-partition contribution to the co-association.
    names : list[str] — basenames of the source files, P long, for provenance.
    """
    labels: np.ndarray
    weights: np.ndarray
    names: list[str]

    @property
    def n_rows(self) -> int:
        return int(self.labels.shape[0])

    @property
    def n_partitions(self) -> int:
        return int(self.labels.shape[1])


def load_partition_ensemble(
    paths: Sequence[str] | None = None,
    *,
    include_globs: Sequence[str] = ("leiden_*.npy",),
    exclude_substrings: Sequence[str] = (),
    weight_fn: Callable[[str], float] | None = None,
    expected_n: int | None = None,
) -> PartitionEnsemble:
    """Load + align partition label files into one ``(N, P)`` int32 matrix.

    All files are length-N npy arrays positionally aligned by ``global_index``
    (the same contract every pipeline artifact obeys). int32 (~1 GB at N=7.2M,
    P~40): int16 overflowed in practice — the native4096 *mutual*-graph Leiden
    runs fragment into >56k communities (2026-07-06 phase-4 launch). The range
    guard stays so a pathological file still can't silently wrap.
    """
    if paths is None:
        paths = discover_partition_files(
            include_globs=include_globs, exclude_substrings=exclude_substrings
        )
    paths = list(paths)
    if not paths:
        raise FileNotFoundError(
            "no partition files found; pass paths= or check include_globs against "
            f"{gp_config.OUTPUT_DIR}"
        )

    weight_fn = weight_fn or native_preferring_weight()

    # Determine N from the first file; assert the rest match (alignment contract).
    first = np.load(paths[0], mmap_mode="r")
    n = int(first.shape[0])
    if expected_n is not None and n != expected_n:
        raise ValueError(f"partition {paths[0]} has {n} rows, expected {expected_n}")

    labels = np.empty((n, len(paths)), dtype=np.int32)
    weights = np.empty(len(paths), dtype=np.float32)
    names: list[str] = []
    lo, hi = np.iinfo(np.int32).min, np.iinfo(np.int32).max
    for j, p in enumerate(paths):
        arr = np.asarray(np.load(p, mmap_mode="r"))
        if arr.shape[0] != n:
            raise ValueError(
                f"partition {p} has {arr.shape[0]} rows, misaligned with {n} "
                f"(global_index alignment is a hard contract)"
            )
        amax, amin = int(arr.max()), int(arr.min())
        if amax > hi or amin < lo:
            raise ValueError(
                f"partition {p} has ids outside int32 range [{amin}, {amax}]; "
                "bump the dtype in load_partition_ensemble"
            )
        labels[:, j] = arr.astype(np.int32, copy=False)
        weights[j] = weight_fn(p)
        names.append(os.path.basename(p))

    return PartitionEnsemble(labels=labels, weights=weights, names=names)


# ---------------------------------------------------------------------------
# Per-batch co-association kernel (pure torch; B x B, never N x N)
# ---------------------------------------------------------------------------
def coassociation_matrix(
    labels: torch.Tensor,
    weights: torch.Tensor | None = None,
    *,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Weighted co-association matrix for a batch.

    Parameters
    ----------
    labels : (B, P) int tensor — per-partition cluster id for each batch row;
        negative entries are treated as "no assignment" and excluded from both
        numerator and denominator (so HDBSCAN noise never spuriously co-clusters).
    weights : (P,) float tensor or None — per-partition weight (defaults to ones).

    Returns
    -------
    (B, B) float tensor ``C`` in [0, 1]. ``C[i, j]`` is the weighted fraction of
    partitions in which i and j share a cluster, among the partitions where both
    are validly assigned. Pairs with no jointly-valid partition get 0. The
    diagonal is 1 (every point co-clusters with itself); callers that use ``C`` as
    a contrastive target are expected to mask it.

    Implementation note: accumulates over the P partitions one at a time, so peak
    memory is O(B^2), never O(B^2 * P) and never O(N^2).
    """
    if labels.dim() != 2:
        raise ValueError(f"labels must be (B, P), got {tuple(labels.shape)}")
    B, P = labels.shape
    if weights is None:
        weights = labels.new_ones(P, dtype=torch.float32)
    weights = weights.to(torch.float32)

    num = labels.new_zeros((B, B), dtype=torch.float32)
    den = labels.new_zeros((B, B), dtype=torch.float32)
    for p in range(P):
        col = labels[:, p]
        valid = col >= 0
        both_valid = (valid.unsqueeze(0) & valid.unsqueeze(1)).to(torch.float32)
        eq = (col.unsqueeze(0) == col.unsqueeze(1)).to(torch.float32) * both_valid
        w = weights[p]
        num += w * eq
        den += w * both_valid
    C = torch.where(den > eps, num / den.clamp_min(eps), torch.zeros_like(num))
    return C


__all__ = [
    "PartitionEnsemble",
    "coassociation_matrix",
    "discover_partition_files",
    "load_partition_ensemble",
    "native_preferring_weight",
]
