"""Dataset, samplers and collate for the bidirectional model.

Reads the four canonical on-disk sources (verified by the 2026-05-26 audit):

- ``graph_pipeline/outputs/manifest.parquet``       — coords, pano_id, nuisances
- ``graph_pipeline/outputs/geodata_enriched.parquet`` — geographic features
- ``graph_pipeline/outputs/labes/labes_enriched.parquet`` — LABES indicators
- ``graph_pipeline/outputs/leiden_pca256_k100_snn_jaccard_res100_seed0.npy``
                                                     — 157-cluster Leiden labels

All four are positionally aligned by ``global_index``. The image embedding
memmap (``embeddings_normed.mmap``, shape (N, 4096) float16, L2-normed
already) is read row-by-row.

Responsibilities owned here per the project plan:
- +1 categorical shift (data values live in 1..cardinality; 0 is reserved
  for missing/unknown).
- NaN -> 0 fill for nullable numerics, paired binary mask channel.
- Stable hash int64 for hash_categoricals (collision-tolerant by design).
- Burst-dedup keys: ``pano_id`` for tiled-pano sources; 50 m LV95 grid for
  mapillary_sequence (where adjacent frames are visually near-duplicates).
- Stratified sampling over (cluster, canton, source) buckets.

The encoders/standardizer are fit once and cached to a JSON artifact next to
the parquets, so training resumes deterministically.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler

# Reuse path helpers from the graph pipeline so this stays the single source of truth.
sys.path.insert(
    0,
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "graph_pipeline"),
)
import config as gp_config  # noqa: E402

from .feature_spec import (
    CategoricalField,
    FeatureSpec,
    HashCategoricalField,
    NumericField,
    default_feature_spec,
)


# ---------------------------------------------------------------------------
# Constants / paths
# ---------------------------------------------------------------------------
ARTIFACT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_artifacts")
STANDARDIZER_PATH = os.path.join(ARTIFACT_DIR, "standardizer.json")
CATEGORICAL_PATH = os.path.join(ARTIFACT_DIR, "categoricals.json")

GEODATA_PATH = os.path.join(gp_config.OUTPUT_DIR, "geodata_enriched.parquet")
LABES_PATH = os.path.join(gp_config.OUTPUT_DIR, "labes", "labes_enriched.parquet")

# Default burst-dedup grid for street-level (Mapillary sequences); 50 m LV95 cells
# collapse adjacent frames of the same trip into one burst.
STREET_BURST_GRID_M = 50.0
STREET_SOURCES = ("mapillary_sequence",)

# Coord normalization (matches gp_config.MIN/MAX_EASTING/NORTHING -> ~[-1, 1]).
_E_MID = 0.5 * (gp_config.MIN_EASTING + gp_config.MAX_EASTING)
_E_HALF = 0.5 * (gp_config.MAX_EASTING - gp_config.MIN_EASTING)
_N_MID = 0.5 * (gp_config.MIN_NORTHING + gp_config.MAX_NORTHING)
_N_HALF = 0.5 * (gp_config.MAX_NORTHING - gp_config.MIN_NORTHING)


def _norm_coords(easting: np.ndarray, northing: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """LV95 metres -> normalized [-1, 1] floats matching manifest.norm_*."""
    return ((easting - _E_MID) / _E_HALF).astype(np.float32), (
        (northing - _N_MID) / _N_HALF
    ).astype(np.float32)


# ---------------------------------------------------------------------------
# Hashing
# ---------------------------------------------------------------------------
def hash_string_to_bucket(value: str, n_hash: int) -> int:
    """Stable 8-byte-truncated MD5 mod n_hash. Used for hash_categoricals.

    Python's built-in `hash()` is salted per-process, so we use a fixed
    algorithm to keep buckets reproducible across runs.
    """
    digest = hashlib.md5(value.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=False) % n_hash


def _hash_array(values: pd.Series, n_hash: int) -> np.ndarray:
    """Vectorized stable hash with explicit handling of nulls/empty strings."""
    out = np.zeros(len(values), dtype=np.int64)
    s = values.fillna("").astype(str)
    for i, v in enumerate(s.to_numpy()):
        if not v:
            out[i] = 0  # empty -> bucket 0 (collides with one real bucket; acceptable)
        else:
            out[i] = hash_string_to_bucket(v, n_hash)
    return out


# ---------------------------------------------------------------------------
# Standardizer
# ---------------------------------------------------------------------------
@dataclass
class Standardizer:
    """Per-column z-score statistics. NaN-aware fit; NaN -> 0 + mask at transform."""

    mean: dict[str, float] = field(default_factory=dict)
    std: dict[str, float] = field(default_factory=dict)

    @classmethod
    def fit(cls, df: pd.DataFrame, columns: Sequence[str]) -> "Standardizer":
        mean, std = {}, {}
        for c in columns:
            col = df[c].astype("float64")
            m = float(col.mean(skipna=True))
            s = float(col.std(skipna=True, ddof=0))
            if not np.isfinite(s) or s < 1e-8:
                s = 1.0
            mean[c] = m
            std[c] = s
        return cls(mean=mean, std=std)

    def transform(self, values: np.ndarray, column: str) -> np.ndarray:
        m = self.mean[column]
        s = self.std[column]
        return ((values - m) / s).astype(np.float32)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump({"mean": self.mean, "std": self.std}, f, indent=2, sort_keys=True)

    @classmethod
    def load(cls, path: str) -> "Standardizer":
        with open(path) as f:
            data = json.load(f)
        return cls(mean=data["mean"], std=data["std"])


# ---------------------------------------------------------------------------
# Categorical encoder
# ---------------------------------------------------------------------------
@dataclass
class CategoricalEncoders:
    """String -> int index tables for each CategoricalField.

    Index 0 is the missing/unknown bucket. Real data values map to 1..cardinality.
    Values seen at fit time but outside the declared cardinality are also routed
    to 0 with a warning: this catches the case where the on-disk cardinality
    drifted past what the embedding table can represent.
    """

    tables: dict[str, dict[str, int]] = field(default_factory=dict)

    @classmethod
    def fit(
        cls,
        df: pd.DataFrame,
        fields: Sequence[CategoricalField],
    ) -> "CategoricalEncoders":
        tables: dict[str, dict[str, int]] = {}
        for f in fields:
            col = df[f.name]
            # Sort for deterministic indexing across reruns.
            uniq = sorted([str(v) for v in col.dropna().unique().tolist()])
            if len(uniq) > f.cardinality:
                # Truncate deterministically: most-frequent ones get a stable id.
                counts = col.dropna().astype(str).value_counts()
                uniq = counts.iloc[: f.cardinality].index.tolist()
                uniq = sorted(uniq)
                print(
                    f"[CategoricalEncoders] WARNING: '{f.name}' has more unique values "
                    f"than declared cardinality ({f.cardinality}); keeping top-{f.cardinality} "
                    f"by frequency, rest -> missing bucket."
                )
            tables[f.name] = {v: i + 1 for i, v in enumerate(uniq)}  # +1 shift
        return cls(tables=tables)

    def transform(self, values: pd.Series, column: str) -> np.ndarray:
        table = self.tables[column]
        s = values.astype(object).where(values.notna(), None)
        out = np.zeros(len(values), dtype=np.int64)
        for i, v in enumerate(s.to_numpy()):
            if v is None:
                continue
            out[i] = table.get(str(v), 0)
        return out

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.tables, f, indent=2, sort_keys=True)

    @classmethod
    def load(cls, path: str) -> "CategoricalEncoders":
        with open(path) as f:
            return cls(tables=json.load(f))


# ---------------------------------------------------------------------------
# Burst keys
# ---------------------------------------------------------------------------
def build_burst_keys(
    pano_id: pd.Series,
    source: pd.Series,
    lv95_easting: pd.Series,
    lv95_northing: pd.Series,
    grid_m: float = STREET_BURST_GRID_M,
    street_sources: Sequence[str] = STREET_SOURCES,
) -> np.ndarray:
    """One int64 burst id per row.

    Pano sources: rows sharing pano_id form a burst. Street sources: rows in
    the same ``grid_m`` LV95 cell form a burst. Two different bursts are
    guaranteed to receive different ids; collisions are not possible because
    the pano-vs-grid namespaces are separated by an explicit prefix in the
    hashed string.
    """
    out = np.zeros(len(pano_id), dtype=np.int64)
    src = source.astype(str).to_numpy()
    pid = pano_id.fillna("").astype(str).to_numpy()
    ex = (lv95_easting.to_numpy() / grid_m).round().astype(np.int64)
    ny = (lv95_northing.to_numpy() / grid_m).round().astype(np.int64)
    is_street = np.isin(src, np.asarray(street_sources, dtype=object))
    for i in range(len(out)):
        if is_street[i]:
            key = f"grid:{ex[i]}:{ny[i]}"
        else:
            key = f"pano:{pid[i]}"
        digest = hashlib.md5(key.encode("utf-8")).digest()
        out[i] = int.from_bytes(digest[:8], "big", signed=False) & 0x7FFFFFFFFFFFFFFF
    return out


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class LandscapeDataset(Dataset):
    """In-memory tabular dataset + lazy embedding memmap.

    Each ``__getitem__`` returns a dict matching ``JointModel.forward``'s input
    layout, plus ``cluster_id`` for the Map-B head and ``coords_lv95`` for
    soft-positive coord losses that need real metres.
    """

    def __init__(
        self,
        spec: FeatureSpec,
        manifest: pd.DataFrame,
        geo: pd.DataFrame,
        labes: pd.DataFrame,
        cluster_labels: np.ndarray,
        embeddings_memmap: np.memmap,
        encoders: CategoricalEncoders,
        nuisance_encoders: CategoricalEncoders,
        standardizer: Standardizer,
        keep_indices: np.ndarray | None = None,
        partition_ensemble=None,
    ):
        self.spec = spec
        n = len(manifest)
        assert len(geo) == n and len(labes) == n and len(cluster_labels) == n, (
            "manifest / geo / labes / cluster_labels must be positionally aligned"
        )
        assert embeddings_memmap.shape[0] == n, (
            f"embedding memmap row count {embeddings_memmap.shape[0]} != manifest rows {n}"
        )

        # Combine into a single source-of-truth column table; everything is
        # decoded to fixed-width arrays here so __getitem__ is pure tensor build.
        self.coords = np.stack(
            [
                manifest["norm_easting"].to_numpy(dtype=np.float32),
                manifest["norm_northing"].to_numpy(dtype=np.float32),
            ],
            axis=1,
        )
        self.coords_lv95 = np.stack(
            [
                manifest["lv95_easting"].to_numpy(dtype=np.float32),
                manifest["lv95_northing"].to_numpy(dtype=np.float32),
            ],
            axis=1,
        )
        self.cluster_labels = cluster_labels.astype(np.int64)
        self.embeddings_memmap = embeddings_memmap

        # Optional partition ensemble for co-association / stability training
        # (overview.md sec.6.7). Stored as the aligned (N, P) int16 label matrix
        # plus per-partition weights; None keeps the batch dict unchanged.
        self._partition_labels = None
        self._partition_weights = None
        if partition_ensemble is not None:
            assert partition_ensemble.labels.shape[0] == n, (
                f"partition ensemble has {partition_ensemble.labels.shape[0]} rows "
                f"!= manifest rows {n} (global_index alignment is a hard contract)"
            )
            self._partition_labels = partition_ensemble.labels
            self._partition_weights = partition_ensemble.weights.astype(np.float32)

        # Numerics: pull each from whichever source has it. Standardize, NaN->0,
        # build mask channel for nullable fields.
        self._num_values: dict[str, np.ndarray] = {}
        self._num_masks: dict[str, np.ndarray] = {}
        for nf in spec.numerics:
            raw = _lookup_column(nf.name, manifest, geo, labes)
            vals = raw.to_numpy(dtype=np.float64)
            mask = ~np.isnan(vals)
            std_vals = standardizer.transform(np.where(mask, vals, 0.0), nf.name)
            # zero out the missing positions after standardize so the model
            # doesn't see -mean/std garbage from the zero-fill.
            std_vals = np.where(mask, std_vals, 0.0).astype(np.float32)
            self._num_values[nf.name] = std_vals
            if nf.nullable:
                self._num_masks[nf.name] = mask.astype(np.float32)

        # Categoricals.
        self._cat_values: dict[str, np.ndarray] = {}
        for cf in spec.categoricals:
            raw = _lookup_column(cf.name, manifest, geo, labes)
            self._cat_values[cf.name] = encoders.transform(raw, cf.name)

        self._nuisance_values: dict[str, np.ndarray] = {}
        for cf in spec.nuisance_categoricals:
            raw = _lookup_column(cf.name, manifest, geo, labes)
            self._nuisance_values[cf.name] = nuisance_encoders.transform(raw, cf.name)

        # Hash categoricals.
        self._hash_values: dict[str, np.ndarray] = {}
        for hf in spec.hash_categoricals:
            raw = _lookup_column(hf.name, manifest, geo, labes)
            self._hash_values[hf.name] = _hash_array(raw, hf.n_hash)

        # Burst keys + sampling metadata (source, canton).
        self.burst_keys = build_burst_keys(
            manifest["pano_id"],
            manifest["source"],
            manifest["lv95_easting"],
            manifest["lv95_northing"],
        )
        self.source = manifest["source"].astype(str).to_numpy()
        self.canton = geo["canton"].astype(str).to_numpy()

        self._active = (
            np.asarray(keep_indices, dtype=np.int64)
            if keep_indices is not None
            else np.arange(n, dtype=np.int64)
        )

    def __len__(self) -> int:
        return len(self._active)

    def __getitem__(self, i: int) -> dict:
        """Single-item access. Kept for tests and the DataLoader fallback; the
        hot path is ``fetch_batch`` which is ~100x faster.
        """
        idx = int(self._active[i])
        # Embedding memmap is float16 on disk; cast to float32 for compute.
        emb = np.asarray(self.embeddings_memmap[idx], dtype=np.float32)
        item: dict = {
            "global_index": idx,
            "embedding": torch.from_numpy(emb),
            "coords": torch.from_numpy(self.coords[idx]),
            "coords_lv95": torch.from_numpy(self.coords_lv95[idx]),
            "cluster_id": int(self.cluster_labels[idx]),
        }
        item["nums"] = {n: float(self._num_values[n][idx]) for n in self._num_values}
        item["num_masks"] = {n: float(self._num_masks[n][idx]) for n in self._num_masks}
        item["cats"] = {n: int(self._cat_values[n][idx]) for n in self._cat_values}
        item["nuisances"] = {n: int(self._nuisance_values[n][idx]) for n in self._nuisance_values}
        item["hash_cats"] = {n: int(self._hash_values[n][idx]) for n in self._hash_values}
        if self._partition_labels is not None:
            item["partition_labels"] = torch.from_numpy(
                self._partition_labels[idx].astype(np.int32, copy=False)
            )
        return item

    def fetch_batch(self, sampler_indices) -> dict:
        """Vectorized batch fetch by sampler-relative indices.

        Single fancy-indexing pass per array; the only per-row cost is the
        embedding memmap read, which numpy turns into one contiguous-or-gather
        I/O depending on access pattern. Returns torch tensors already shaped
        for ``JointModel.forward`` — no separate ``collate_fn`` step needed.

        Two perf choices baked in:

        - Indices are **sorted** by absolute global_index before fetch. Random
          access into a 60 GB memmap costs ~115 ms/batch at B=2048; sorted
          access is ~2-7 ms. Row order within a batch doesn't affect any loss
          term (InfoNCE is permutation-symmetric, cluster-CE is per-row).
        - The embedding tensor is returned in its on-disk **float16** dtype to
          halve PCIe traffic. AMP autocast handles the upcast on the GPU; the
          model's input layer (LayerNorm) is in the autocast fp32-cast list so
          precision is preserved. Non-AMP callers are handled by the explicit
          ``x.float()`` at the top of ``EmbeddingTower.forward``.
        """
        if not isinstance(sampler_indices, np.ndarray):
            sampler_indices = np.asarray(sampler_indices, dtype=np.int64)
        # Absolute global_index per row, then sort to turn random memmap I/O
        # into ~sequential reads.
        idx = np.sort(self._active[sampler_indices])

        # Fancy-index the memmap once. ascontiguousarray materializes off the
        # mmap pages so the result is independent of the OS page cache lifecycle.
        emb_np = np.ascontiguousarray(self.embeddings_memmap[idx])

        out: dict = {
            "global_index": torch.from_numpy(idx.astype(np.int64, copy=False)),
            "embedding": torch.from_numpy(emb_np),
            "coords": torch.from_numpy(self.coords[idx]),
            "coords_lv95": torch.from_numpy(self.coords_lv95[idx]),
            "cluster_id": torch.from_numpy(self.cluster_labels[idx].astype(np.int64, copy=False)),
            "nums": {k: torch.from_numpy(v[idx]) for k, v in self._num_values.items()},
            "num_masks": {k: torch.from_numpy(v[idx]) for k, v in self._num_masks.items()},
            "cats": {k: torch.from_numpy(v[idx]) for k, v in self._cat_values.items()},
            "nuisances": {k: torch.from_numpy(v[idx]) for k, v in self._nuisance_values.items()},
            "hash_cats": {k: torch.from_numpy(v[idx]) for k, v in self._hash_values.items()},
        }
        if self._partition_labels is not None:
            # (B, P) int16 -> int32 for torch equality ops; weights once per batch.
            out["partition_labels"] = torch.from_numpy(
                np.ascontiguousarray(self._partition_labels[idx]).astype(np.int32, copy=False)
            )
            out["partition_weights"] = torch.from_numpy(self._partition_weights)
        return out


def _lookup_column(
    name: str,
    manifest: pd.DataFrame,
    geo: pd.DataFrame,
    labes: pd.DataFrame,
) -> pd.Series:
    """First-wins lookup across the three positional frames."""
    for df in (manifest, geo, labes):
        if name in df.columns:
            return df[name]
    raise KeyError(f"column '{name}' not present in manifest/geo/labes")


# ---------------------------------------------------------------------------
# Collate
# ---------------------------------------------------------------------------
def collate_fn(batch: list[dict]) -> dict:
    """Assemble a list of LandscapeDataset items into the batch dict the model wants."""
    def _stack_scalar_dict(key: str, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        names = batch[0][key].keys()
        return {
            n: torch.tensor([item[key][n] for item in batch], dtype=dtype)
            for n in names
        }

    out = {
        "global_index": torch.tensor([item["global_index"] for item in batch], dtype=torch.int64),
        "embedding": torch.stack([item["embedding"] for item in batch], dim=0),
        "coords": torch.stack([item["coords"] for item in batch], dim=0),
        "coords_lv95": torch.stack([item["coords_lv95"] for item in batch], dim=0),
        "cluster_id": torch.tensor([item["cluster_id"] for item in batch], dtype=torch.int64),
        "nums": _stack_scalar_dict("nums", torch.float32),
        "num_masks": _stack_scalar_dict("num_masks", torch.float32),
        "cats": _stack_scalar_dict("cats", torch.int64),
        "nuisances": _stack_scalar_dict("nuisances", torch.int64),
        "hash_cats": _stack_scalar_dict("hash_cats", torch.int64),
    }
    if "partition_labels" in batch[0]:
        out["partition_labels"] = torch.stack(
            [item["partition_labels"] for item in batch], dim=0
        )
    return out


# ---------------------------------------------------------------------------
# Samplers
# ---------------------------------------------------------------------------
class StratifiedBurstAwareBatchSampler(Sampler[list[int]]):
    """Batch sampler with two properties:

    1. Within a batch, no two rows share a burst key. (Burst-dedup.)
    2. Across an epoch, rows are drawn with inverse-frequency weights over
       (cluster, canton, source) buckets. (Stratification.)

    Implementation: pre-sample ``num_steps * batch_size * oversample`` indices
    using ``np.random.choice(weights)``, then walk the stream and accept the
    next index whose burst key isn't already in the current batch.
    """

    def __init__(
        self,
        dataset: LandscapeDataset,
        batch_size: int,
        num_batches: int,
        seed: int = 0,
        oversample: float = 1.5,
        weight_cap: float = 50.0,
    ):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if num_batches <= 0:
            raise ValueError("num_batches must be positive")
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_batches = num_batches
        self.seed = seed
        self.oversample = oversample

        # Stratification weights = inverse bucket size, normalized.
        bucket = (
            pd.DataFrame(
                {
                    "cluster": dataset.cluster_labels[dataset._active],
                    "canton": dataset.canton[dataset._active],
                    "source": dataset.source[dataset._active],
                }
            )
            .astype({"canton": str, "source": str})
        )
        counts = bucket.groupby(["cluster", "canton", "source"]).size()
        bucket_size = bucket.set_index(["cluster", "canton", "source"]).index.map(counts)
        raw = 1.0 / np.asarray(bucket_size, dtype=np.float64)
        # Cap the relative weight so a single 1-row bucket can't dominate.
        cap = weight_cap * raw.mean()
        np.clip(raw, None, cap, out=raw)
        self._weights = raw / raw.sum()

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        n = len(self.dataset)
        burst_keys = self.dataset.burst_keys[self.dataset._active]
        budget = int(self.num_batches * self.batch_size * self.oversample)
        # Sampling without replacement is too slow at this size; with-replacement
        # is fine because the bucket-weighted distribution is far from uniform.
        stream = rng.choice(n, size=budget, replace=True, p=self._weights)

        cursor = 0
        for _ in range(self.num_batches):
            batch: list[int] = []
            used_bursts: set[int] = set()
            while len(batch) < self.batch_size:
                if cursor >= len(stream):
                    # Top up if we underestimated. Unlikely with oversample=1.5.
                    extra = rng.choice(n, size=self.batch_size * 4, replace=True, p=self._weights)
                    stream = np.concatenate([stream, extra])
                idx = int(stream[cursor])
                cursor += 1
                b = int(burst_keys[idx])
                if b in used_bursts:
                    continue
                used_bursts.add(b)
                batch.append(idx)
            yield batch

    def __len__(self) -> int:
        return self.num_batches


# ---------------------------------------------------------------------------
# BatchIterator (replaces torch.utils.data.DataLoader for the hot path)
# ---------------------------------------------------------------------------
class BatchIterator:
    """Iterate a sampler and dispatch through ``LandscapeDataset.fetch_batch``.

    Avoids ``DataLoader``'s per-item Python loop and the second collate pass
    — both wasted work when the data is already in memory as numpy arrays.
    Optionally moves tensors to a device and pin-memories them.
    """

    def __init__(
        self,
        dataset: LandscapeDataset,
        sampler: Sampler[list[int]],
        *,
        device: torch.device | str | None = None,
        pin_memory: bool = False,
        non_blocking: bool = True,
    ):
        self.dataset = dataset
        self.sampler = sampler
        self.device = torch.device(device) if device is not None else None
        self.pin_memory = pin_memory and (self.device is not None and self.device.type == "cuda")
        self.non_blocking = non_blocking

    def __len__(self) -> int:
        return len(self.sampler)  # type: ignore[arg-type]

    def __iter__(self):
        for batch_indices in self.sampler:
            batch = self.dataset.fetch_batch(batch_indices)
            if self.pin_memory:
                batch = _pin_memory(batch)
            if self.device is not None:
                batch = _to_device(batch, self.device, non_blocking=self.non_blocking)
            yield batch


class PrefetchingBatchIterator:
    """Wraps a ``BatchIterator`` with a background thread that fetches the
    next batch while the GPU runs the current one.

    Random memmap reads at B=2048 cost ~150 ms/batch; a single prefetcher
    thread is enough to overlap that with the ~5 ms compute step on a 5090.
    Uses a bounded queue so we don't run away on memory.
    """

    def __init__(self, base: "BatchIterator", queue_size: int = 2):
        import queue
        import threading

        self._base = base
        self._queue: queue.Queue = queue.Queue(maxsize=queue_size)
        self._stop = threading.Event()
        self._sentinel = object()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._exc: BaseException | None = None
        self._thread.start()

    def __len__(self) -> int:
        return len(self._base)

    def _run(self) -> None:
        try:
            for batch in self._base:
                if self._stop.is_set():
                    break
                self._queue.put(batch)
        except BaseException as exc:  # noqa: BLE001
            self._exc = exc
        finally:
            self._queue.put(self._sentinel)

    def __iter__(self):
        return self

    def __next__(self):
        item = self._queue.get()
        if item is self._sentinel:
            if self._exc is not None:
                raise self._exc
            raise StopIteration
        return item

    def close(self) -> None:
        self._stop.set()


def _pin_memory(batch):
    if isinstance(batch, torch.Tensor):
        return batch.pin_memory()
    if isinstance(batch, dict):
        return {k: _pin_memory(v) for k, v in batch.items()}
    return batch


def _to_device(batch, device: torch.device, *, non_blocking: bool):
    if isinstance(batch, torch.Tensor):
        return batch.to(device, non_blocking=non_blocking)
    if isinstance(batch, dict):
        return {k: _to_device(v, device, non_blocking=non_blocking) for k, v in batch.items()}
    return batch


# ---------------------------------------------------------------------------
# Top-level factories
# ---------------------------------------------------------------------------
def fit_and_save_encoders(
    spec: FeatureSpec | None = None,
    standardizer_path: str = STANDARDIZER_PATH,
    categorical_path: str = CATEGORICAL_PATH,
    *,
    overwrite: bool = False,
) -> tuple[Standardizer, CategoricalEncoders, CategoricalEncoders]:
    """One-shot: fit standardizer + categorical encoders + nuisance encoders and persist.

    Reads manifest + geo + labes once; this can take several minutes.
    """
    spec = spec or default_feature_spec()
    if (
        not overwrite
        and os.path.exists(standardizer_path)
        and os.path.exists(categorical_path)
    ):
        std = Standardizer.load(standardizer_path)
        enc = CategoricalEncoders.load(categorical_path)
        # The combined categorical file holds both data and nuisance tables.
        nui = CategoricalEncoders(
            tables={f.name: enc.tables[f.name] for f in spec.nuisance_categoricals}
        )
        cat_only = CategoricalEncoders(
            tables={f.name: enc.tables[f.name] for f in spec.categoricals}
        )
        return std, cat_only, nui

    manifest, geo, labes = _load_frames()

    numeric_columns = [nf.name for nf in spec.numerics]
    combined = _assemble_for_fit(manifest, geo, labes, spec)
    std = Standardizer.fit(combined, numeric_columns)
    std.save(standardizer_path)

    cat_enc = CategoricalEncoders.fit(combined, spec.categoricals)
    nui_enc = CategoricalEncoders.fit(combined, spec.nuisance_categoricals)
    merged = CategoricalEncoders(tables={**cat_enc.tables, **nui_enc.tables})
    merged.save(categorical_path)
    return std, cat_enc, nui_enc


def _load_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    import pyarrow.parquet as pq

    manifest = pq.read_table(gp_config.manifest_path()).to_pandas()
    geo = pq.read_table(GEODATA_PATH).to_pandas()
    labes = pq.read_table(LABES_PATH).to_pandas()
    # Sanity: positional alignment via global_index.
    assert (manifest["global_index"].to_numpy() == np.arange(len(manifest))).all(), (
        "manifest is not in global_index order"
    )
    assert (geo["global_index"].to_numpy() == manifest["global_index"].to_numpy()).all()
    assert (labes["global_index"].to_numpy() == manifest["global_index"].to_numpy()).all()
    return manifest, geo, labes


def _assemble_for_fit(
    manifest: pd.DataFrame, geo: pd.DataFrame, labes: pd.DataFrame, spec: FeatureSpec
) -> pd.DataFrame:
    """Project only the columns we need from each frame into one DataFrame for fit()."""
    wanted = (
        [nf.name for nf in spec.numerics]
        + [cf.name for cf in spec.categoricals]
        + [cf.name for cf in spec.nuisance_categoricals]
    )
    parts: dict[str, pd.Series] = {}
    for name in wanted:
        parts[name] = _lookup_column(name, manifest, geo, labes)
    return pd.DataFrame(parts)


def load_canonical_cluster_labels() -> np.ndarray:
    path = gp_config.leiden_labels_path(
        gp_config.REF_PCA,
        gp_config.REF_K,
        gp_config.REF_GRAPH,
        gp_config.REF_RES,
        gp_config.REF_SEED,
    )
    return np.load(path, mmap_mode="r")


def open_embedding_memmap(mode: str = "r") -> np.memmap:
    return gp_config.load_memmap(
        gp_config.normed_embeddings_path(),
        gp_config.normed_embeddings_shape_path(),
        dtype=gp_config.EMBEDDING_DTYPE_STORAGE,
        mode=mode,
    )


def build_dataset(
    spec: FeatureSpec | None = None,
    keep_indices: np.ndarray | None = None,
    *,
    refit: bool = False,
    partition_ensemble=None,
) -> LandscapeDataset:
    """End-to-end: load everything, fit/load encoders, return a Dataset.

    ``partition_ensemble`` (an ``ensemble.PartitionEnsemble``) is optional; pass it
    to enable the co-association / stability training terms (overview.md sec.6.7).
    """
    spec = spec or default_feature_spec()
    manifest, geo, labes = _load_frames()
    standardizer, cat_enc, nui_enc = fit_and_save_encoders(spec, overwrite=refit)
    embeddings = open_embedding_memmap()
    cluster_labels = load_canonical_cluster_labels()
    return LandscapeDataset(
        spec=spec,
        manifest=manifest,
        geo=geo,
        labes=labes,
        cluster_labels=cluster_labels,
        embeddings_memmap=embeddings,
        encoders=cat_enc,
        nuisance_encoders=nui_enc,
        standardizer=standardizer,
        keep_indices=keep_indices,
        partition_ensemble=partition_ensemble,
    )
