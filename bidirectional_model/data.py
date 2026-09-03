"""Dataset, samplers and collate for the bidirectional model.

Reads the four canonical on-disk sources (verified by the 2026-05-26 audit):

- ``graph_pipeline/outputs/manifest.parquet``       — coords, pano_id, nuisances
- ``graph_pipeline/outputs/geodata_enriched.parquet`` — geographic features
- ``graph_pipeline/outputs/labes/labes_enriched.parquet`` — LABES indicators
- the reference Leiden labels for the ACTIVE reduction tag (``REDUCTION_TAG``,
  e.g. ``leiden_native4096_k100_snn_jaccard_res100_seed0.npy`` = the canonical
  raw clustering, K=116; unset falls back to the legacy pca256 baseline)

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
# Encoder caches are keyed by LANDSCAPE_VARIANT so a 7b fit can never be
# silently consumed by a vith16plus/vjepa2 run (the sidecars differ per variant).
ARTIFACT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_artifacts")
STANDARDIZER_PATH = os.path.join(ARTIFACT_DIR, f"standardizer_{gp_config.VARIANT}.json")
CATEGORICAL_PATH = os.path.join(ARTIFACT_DIR, f"categoricals_{gp_config.VARIANT}.json")
PROVENANCE_PATH = os.path.join(ARTIFACT_DIR, f"provenance_{gp_config.VARIANT}.json")

GEODATA_PATH = os.path.join(gp_config.OUTPUT_DIR, "geodata_enriched.parquet")
LABES_PATH = os.path.join(gp_config.OUTPUT_DIR, "labes", "labes_enriched.parquet")

# F8 (2026-06-05): manifest meta + geodata/LABES sidecars are valid ONLY when the
# alignment certificate is present in the variant's output dir (CLAUDE.md
# cross-variant alignment rules). v1 variants carry the F8 repair marker;
# `*_v2` variants carry its generation-scoped replacement,
# V2_ALIGNMENT_ATTESTED.marker (written by the corrected-manifest build only
# after the D16 crop audits + image_uid-keyed sidecar re-join validation pass —
# v2/PREREG_AMENDMENTS; the v1 repair marker never certifies a v2 row space).
ALIGNMENT_MARKER_NAME = (
    "V2_ALIGNMENT_ATTESTED.marker"
    if gp_config.VARIANT.endswith("_v2")
    else "META_ALIGNMENT_REPAIRED.marker"
)
ALIGNMENT_MARKER_PATH = os.path.join(gp_config.OUTPUT_DIR, ALIGNMENT_MARKER_NAME)

# WS2a/WS2b/WS1 per-image supervision artifacts (global_index-aligned, full N).
LOCALIZABILITY_PATH = os.path.join(gp_config.OUTPUT_DIR, "localizability_per_image.parquet")
GRADIENT_PATH = os.path.join(gp_config.OUTPUT_DIR, "gradient_per_image.parquet")
WS1_UNITS_PATH = os.path.join(gp_config.OUTPUT_DIR, "ws1_units.parquet")
WS1_UNIT_GEOMETRY_PATH = os.path.join(gp_config.OUTPUT_DIR, "ws1_unit_geometry.parquet")
# on-disk artifact keeps its legacy directory/file name (data path, not renamed)
TEXTURE_PATH = os.path.join(gp_config.OUTPUT_DIR, "floristic", "floristic_enriched.parquet")
TEXTURE_AXES = ("axis_1", "axis_2", "axis_3", "axis_4", "axis_5", "axis_6")

# Structured-sphere block targets (phase-6), dense global_index-aligned npy from
# bidirectional_model.precompute_block_targets (positional by construction).
SUBSPACE_DIR = os.path.join(gp_config.OUTPUT_DIR, "subspaces")
# v2 patch-pooled veg/arch CHARACTER targets (Stage 2/3 of v2/BIDIR_MODEL_SPEC.md);
# dense global_index-aligned npy, same row space as SUBSPACE_DIR. Overridable so the
# targets can live outside the variant output dir while they are being built.
SUBSPACE_V2_DIR = os.environ.get(
    "SUBSPACE_V2_DIR", os.path.join(gp_config.OUTPUT_DIR, "subspaces_v2")
)

# Aux supervision targets the dataset can attach to batches (WS4 plumbing):
#   localizability — WS2a density-corrected geographic distinctiveness (k=100);
#                    supervises the MDN density spread (tight where high).
#   gradient      — WS2b nugget-corrected perceptual-edge magnitude; supervises
#                    edge preservation of the location->signature map.
#   local_id      — WS1 per-unit intrinsic dimension (TwoNN, matched n=2000)
#                    joined per image (municipality, h3_r6 fallback); supervises
#                    the location-conditioned active rank.
#   texture     — full effort-corrected pattern-composition ordination axes
#                    (TEXTURE_AXES, a VECTOR target, one row-mask); supervises the
#                    TextureHead so pattern composition (co-varying with culture +
#                    geography) is a load-bearing dimension of the signature.
#   arch        — per-image BUILDING attributes from geodata (ARCH_AXES: year,
#                    log densities, log footprint area; z-scored; row-masked to
#                    frames actually near a building). The architecture twin of
#                    "texture": location-derived, hence TARGET-ONLY (sec.6.4).
#                    The recoverability gate showed building YEAR is the
#                    strongest beyond-geography signal measured (skill 0.24-0.33,
#                    p~0), so unlike texture this head has measured headroom.
#   veg_coords / arch_coords — vegetation / architecture SUBSPACE coordinates of the
#                    raw embedding (structured-sphere block targets); arch_coords is
#                    NaN off building-present frames so its row-mask = building-present.
#   source_id      — capture-source class (for the GRL source adversary on the arch block).
#   veg_char / arch_char — v2 patch-pooled vegetation / architecture CHARACTER targets
#                    (SUBSPACE_V2_DIR/{veg,arch}_char.npy). NEW targets for the SAME veg/arch
#                    block slices (multi-task the blocks); vector, NaN rows masked automatically.
AUX_TARGET_NAMES = ("localizability", "gradient", "local_id", "texture", "arch",
                    "veg_coords", "arch_coords", "source_id", "veg_char", "arch_char")

# Architecture aux target definition (see load_aux_targets):
ARCH_AXES = (
    "nearest_building_year",        # raw years -> z-scored
    "building_density_100m",        # log1p -> z-scored
    "building_density_250m",        # log1p -> z-scored
    "nearest_building_area_m2",     # log1p -> z-scored
)
ARCH_MAX_GWR_M = 50.0               # a frame "has" a building if one is <= 50 m away
ARCH_YEAR_RANGE = (1850.0, 2025.0)  # mirrors the recoverability gate's support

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
# F8 alignment gate + encoder-cache provenance
# ---------------------------------------------------------------------------
def require_alignment_repair() -> None:
    """Hard F8 gate: refuse to touch manifest/sidecars without the repair marker.

    Pre-repair manifests carried scrambled meta (broken pano_id => leaky burst
    split, F8 2026-06-05). Any dataset built from an unrepaired variant is
    invalid, so this raises rather than warns. The synthetic battery variant has
    no marker by construction and is exempt. ``BIDIR_SKIP_ALIGNMENT_GATE=1`` is
    an explicit escape hatch for forensics only — never for training.
    """
    if gp_config.VARIANT == "synthetic":
        return
    if os.environ.get("BIDIR_SKIP_ALIGNMENT_GATE", "") == "1":
        return
    if not os.path.exists(ALIGNMENT_MARKER_PATH):
        if gp_config.VARIANT.endswith("_v2"):
            hint = (
                "The v2 manifest-build lane (build_corrected_manifest.py + the "
                "image_uid sidecar re-join validation) must attest alignment first "
                "(see v2/PREREG_AMENDMENTS)."
            )
        else:
            hint = (
                "Run scripts/one_off/repair_meta_alignment.py first "
                "(see CLAUDE.md, cross-variant alignment rules)."
            )
        raise RuntimeError(
            f"{ALIGNMENT_MARKER_NAME} missing for variant "
            f"'{gp_config.VARIANT}' ({ALIGNMENT_MARKER_PATH}). The manifest meta/"
            "sidecars are not certified aligned; refusing to build a "
            f"dataset from them. {hint}"
        )


def _mtime_or_none(path: str) -> float | None:
    return os.path.getmtime(path) if os.path.exists(path) else None


def current_provenance(spec: FeatureSpec) -> dict:
    """The provenance stamp describing what the encoder caches were fit against."""
    import time

    return {
        "variant": gp_config.VARIANT,
        "manifest_path": gp_config.manifest_path(),
        "manifest_mtime": _mtime_or_none(gp_config.manifest_path()),
        "alignment_marker_mtime": _mtime_or_none(ALIGNMENT_MARKER_PATH),
        "spec_numerics": sorted(nf.name for nf in spec.numerics),
        "spec_categoricals": sorted(cf.name for cf in spec.categoricals),
        "spec_nuisances": sorted(cf.name for cf in spec.nuisance_categoricals),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def write_artifact_provenance(spec: FeatureSpec, path: str = PROVENANCE_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(current_provenance(spec), f, indent=2, sort_keys=True)


def check_artifact_provenance(spec: FeatureSpec, path: str = PROVENANCE_PATH) -> None:
    """Refuse cached encoders that predate the F8 repair or the current manifest.

    A cache without a stamp is pre-F8 by definition (the stamp was introduced
    with the gate) and is refused. A stamp whose recorded marker/manifest mtimes
    differ from the on-disk ones means the inputs changed after the fit.
    """
    rebuild_hint = (
        "rebuild via `python -m bidirectional_model.rebuild_artifacts` "
        "(or fit_and_save_encoders(overwrite=True))"
    )
    if not os.path.exists(path):
        raise RuntimeError(
            f"encoder caches exist but {os.path.basename(path)} is missing — "
            f"they predate the F8 provenance stamp and may have been fit on a "
            f"pre-repair manifest; {rebuild_hint}."
        )
    with open(path) as f:
        stamp = json.load(f)
    cur = current_provenance(spec)
    for key in ("variant", "manifest_mtime", "alignment_marker_mtime"):
        if stamp.get(key) != cur[key]:
            raise RuntimeError(
                f"encoder-cache provenance mismatch on '{key}' "
                f"(cached {stamp.get(key)!r} vs current {cur[key]!r}); the caches "
                f"were fit against different inputs — {rebuild_hint}."
            )
    for key in ("spec_numerics", "spec_categoricals", "spec_nuisances"):
        if stamp.get(key) != cur[key]:
            raise RuntimeError(
                f"encoder-cache provenance mismatch on '{key}': the cached fit "
                f"used a different FeatureSpec — {rebuild_hint}."
            )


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
    # fillna BEFORE astype(str): pandas astype(str) PRESERVES NaN — it does not
    # stringify it. ~1.5% of rows have NaN source/pano_id since the F8 meta
    # repair left unmatched rows blank; without the fill they all share one
    # "pano:" burst (max 1 of them per batch). Rows without a pano_id fall
    # through to the grid branch — co-located frames still burst together.
    src = source.fillna("missing").astype(str).to_numpy()
    pid = pano_id.fillna("").astype(str).to_numpy()
    ex = (lv95_easting.to_numpy() / grid_m).round().astype(np.int64)
    ny = (lv95_northing.to_numpy() / grid_m).round().astype(np.int64)
    is_street = np.isin(src, np.asarray(street_sources, dtype=object))
    for i in range(len(out)):
        if is_street[i] or not pid[i]:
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
        aux_targets: Mapping[str, np.ndarray] | None = None,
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

        # Optional per-image aux supervision targets (WS2a localizability,
        # WS2b gradient, WS1 local_id — see AUX_TARGET_NAMES). Stored as
        # float32 value + mask pairs (NaN -> 0 + mask 0); None keeps the
        # batch dict unchanged so the default path is byte-identical.
        self._aux_values: dict[str, np.ndarray] = {}
        self._aux_masks: dict[str, np.ndarray] = {}
        if aux_targets:
            for name, arr in aux_targets.items():
                arr = np.asarray(arr, dtype=np.float32)
                assert arr.shape[0] == n and arr.ndim in (1, 2), (
                    f"aux target '{name}' has shape {arr.shape}, expected ({n},) or "
                    f"({n}, k) (global_index alignment is a hard contract)"
                )
                if arr.ndim == 1:
                    mask = np.isfinite(arr)
                    self._aux_values[name] = np.where(mask, arr, 0.0).astype(np.float32)
                else:
                    # vector aux (e.g. texture axes): a row is valid iff ALL axes are
                    # present (a cell either has an composition or it doesn't).
                    mask = np.isfinite(arr).all(axis=1)
                    self._aux_values[name] = np.where(mask[:, None], arr, 0.0).astype(np.float32)
                self._aux_masks[name] = mask.astype(np.float32)  # always (n,) row-level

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
        # fillna BEFORE astype(str): pandas astype(str) preserves NaN, and NaN
        # bucket keys are dropped by groupby -> NaN sampler weights (crashed
        # the 2026-06-12 phase-2 launch; ~1.5% of rows have NaN source meta
        # since the F8 repair left unmatched rows blank).
        self.source = manifest["source"].fillna("missing").astype(str).to_numpy()
        self.canton = geo["canton"].fillna("missing").astype(str).to_numpy()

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
        if self._aux_values:
            item["aux"] = {
                n: (float(v[idx]) if v.ndim == 1 else torch.from_numpy(v[idx].astype(np.float32)))
                for n, v in self._aux_values.items()
            }
            item["aux_masks"] = {n: float(self._aux_masks[n][idx]) for n in self._aux_masks}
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
        if self._aux_values:
            out["aux"] = {k: torch.from_numpy(v[idx]) for k, v in self._aux_values.items()}
            out["aux_masks"] = {k: torch.from_numpy(v[idx]) for k, v in self._aux_masks.items()}
        if self._partition_labels is not None:
            # (B, P) labels as int32 for torch equality ops; weights once per batch.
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
    if "aux" in batch[0]:
        # aux values may be scalar (per-image float) or vector (e.g. texture axes);
        # stack tensors, tensor-ize scalars. aux_masks are always per-row scalars.
        out["aux"] = {}
        for nm in batch[0]["aux"]:
            vals = [item["aux"][nm] for item in batch]
            out["aux"][nm] = (
                torch.stack(vals, dim=0) if torch.is_tensor(vals[0])
                else torch.tensor(vals, dtype=torch.float32)
            )
        out["aux_masks"] = _stack_scalar_dict("aux_masks", torch.float32)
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
        skip_batches: int = 0,
    ):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if num_batches <= 0:
            raise ValueError("num_batches must be positive")
        if not (0 <= skip_batches <= num_batches):
            raise ValueError(
                f"skip_batches must be in [0, num_batches], got {skip_batches}"
            )
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_batches = num_batches
        self.seed = seed
        self.oversample = oversample
        # Resume support: walk (but do not yield) the first `skip_batches`
        # batches so a resumed run CONTINUES the seed-deterministic stream
        # instead of replaying it from batch 0 (2026-07-06 audit finding 4).
        self.skip_batches = skip_batches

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
        if not np.isfinite(raw).all():
            # groupby drops NaN keys, so a NaN bucket key maps to NaN size and
            # would silently poison the whole probability vector.
            raise ValueError(
                "non-finite stratification weights — NaN bucket keys? "
                "(cluster/canton/source must be NaN-free; see LandscapeDataset fillna)"
            )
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

        # Vectorized acceptance walk (2026-07-06 phase-4). Semantics are
        # IDENTICAL to the original per-item Python loop — walk the stream in
        # order, accept the first occurrence of each burst key, stop exactly at
        # the item that fills the batch — but chunked through numpy/pandas, so
        # the old B=4096 sampler cliff (19 step/s) is gone and B=8192 is cheap.
        cursor = 0
        for batch_no in range(self.num_batches):
            parts: list[np.ndarray] = []
            used = np.empty(0, dtype=burst_keys.dtype)  # bursts already in batch
            need = self.batch_size
            while need > 0:
                if cursor >= len(stream):
                    # Top up if we underestimated. Unlikely with oversample=1.5.
                    extra = rng.choice(n, size=self.batch_size * 4, replace=True, p=self._weights)
                    stream = np.concatenate([stream, extra])
                take = min(len(stream) - cursor, max(need + 16, int(need * 1.25)))
                chunk = stream[cursor : cursor + take]
                keys = burst_keys[chunk]
                # order-preserving first occurrence within the chunk ...
                ok = ~pd.Series(keys).duplicated().to_numpy()
                # ... and not already used earlier in this batch
                if used.size:
                    ok &= ~np.isin(keys, used)
                sel = np.nonzero(ok)[0]
                if len(sel) >= need:
                    accepted = chunk[sel[:need]]
                    # consume the stream up to AND INCLUDING the filling item,
                    # exactly like the sequential walk did
                    cursor += int(sel[need - 1]) + 1
                    need = 0
                else:
                    accepted = chunk[sel]
                    cursor += take
                    need -= len(sel)
                if accepted.size:
                    parts.append(accepted)
                    used = np.concatenate([used, burst_keys[accepted]])
            batch = np.concatenate(parts).tolist()
            # Skipped batches are still BUILT (the acceptance walk advances the
            # stream identically), just not yielded — so batch `skip_batches + i`
            # here is bit-identical to batch `skip_batches + i` of a fresh run.
            if batch_no >= self.skip_batches:
                yield batch

    def __len__(self) -> int:
        return self.num_batches - self.skip_batches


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

    Note the fit is over ALL rows (train + val): mildly transductive
    preprocessing. Irrelevant for the coords-only spec (nothing to fit); if the
    rich ``default`` spec is ever trained for real, refit on the train split.
    """
    spec = spec or default_feature_spec()
    if (
        not overwrite
        and os.path.exists(standardizer_path)
        and os.path.exists(categorical_path)
    ):
        # F8: refuse caches without a provenance stamp matching the current
        # repaired manifest (pre-repair fits poisoned downstream eval).
        check_artifact_provenance(spec)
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
    write_artifact_provenance(spec)
    return std, cat_enc, nui_enc


def _load_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    import pyarrow.parquet as pq

    require_alignment_repair()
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
    """Reference Leiden labels for the ACTIVE reduction tag.

    Honors ``REDUCTION_TAG`` (e.g. ``native4096`` for the canonical raw-graph
    clustering, per the 2026-06-02 decision); unset falls back to the legacy
    ``pca{selected}`` baseline so existing runs are byte-identical.
    """
    tag = gp_config.active_reduction_tag()
    path = gp_config.leiden_labels_path_tag(
        tag,
        gp_config.REF_K,
        gp_config.REF_GRAPH,
        gp_config.REF_RES,
        gp_config.REF_SEED,
    )
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"reference Leiden labels for tag '{tag}' not found at {path}; "
            "set REDUCTION_TAG to a tag whose reference run exists "
            "(e.g. native4096) or run the pipeline for it first"
        )
    return np.load(path, mmap_mode="r")


def _require_global_index_ordered(gi: np.ndarray, path: str) -> None:
    """Hard guard for positional loads: the file must be in 0..N-1 row order.

    Every aux load below is POSITIONAL (row i -> embedding/manifest row i). A
    re-sorted rebuild would silently misalign every label to the wrong image —
    a length check alone cannot catch it, so verify instead of trusting.
    """
    if not np.array_equal(gi, np.arange(len(gi))):
        raise ValueError(
            f"{path} is not global_index-ordered (rows must be 0..N-1); the "
            "aux-target load is positional and would misalign labels to images "
            "— re-sort the parquet by global_index"
        )


def _load_gi_ordered_column(path: str, column: str) -> np.ndarray:
    """Read one full-N float column, verifying global_index order first."""
    import pyarrow.parquet as pq

    tbl = pq.read_table(path, columns=["global_index", column])
    _require_global_index_ordered(
        tbl.column("global_index").to_numpy(zero_copy_only=False), path
    )
    return tbl.column(column).to_numpy(zero_copy_only=False).astype(np.float32)


def load_aux_targets(
    names: Sequence[str],
    n_expected: int | None = None,
    residualize_source: bool = False,
) -> dict[str, np.ndarray]:
    """Load per-image aux supervision columns (see ``AUX_TARGET_NAMES``).

    Returns ``{name: (N,) float32}`` with NaN marking rows without a defined
    target (the dataset converts NaN to value-0 + mask-0). All sources are
    global_index-aligned full-N artifacts from the WS1/WS2 steps; a requested
    name whose artifact is missing raises — these are measured supervision
    fields, silently training without them would be a different experiment.
    Every parquet with a ``global_index`` column is order-VERIFIED before the
    positional load (``ws1_units`` has no such column; it is covered by the
    caller's ``n_expected`` length check only).
    """
    import pyarrow.parquet as pq

    out: dict[str, np.ndarray] = {}
    for name in names:
        if name == "localizability":
            arr = _load_gi_ordered_column(
                LOCALIZABILITY_PATH, "localizability_corrected_k100"
            )
        elif name == "gradient":
            arr = _load_gi_ordered_column(GRADIENT_PATH, "gradient_corrected")
        elif name == "local_id":
            arr = _per_image_local_id()
        elif name == "arch":
            cols = ["global_index", "nearest_gwr_distance_m", *ARCH_AXES]
            tbl = pq.read_table(GEODATA_PATH, columns=cols)
            _require_global_index_ordered(
                tbl.column("global_index").to_numpy(zero_copy_only=False), GEODATA_PATH
            )
            g = {c: tbl.column(c).to_numpy(zero_copy_only=False).astype(np.float64)
                 for c in cols[1:]}
            year = g["nearest_building_year"]
            raw = np.stack(
                [
                    year,
                    np.log1p(g["building_density_100m"]),
                    np.log1p(g["building_density_250m"]),
                    np.log1p(g["nearest_building_area_m2"]),
                ],
                axis=1,
            )
            with np.errstate(invalid="ignore"):
                ok = (
                    (g["nearest_gwr_distance_m"] <= ARCH_MAX_GWR_M)
                    & (g["building_density_100m"] >= 1)
                    & (year >= ARCH_YEAR_RANGE[0])
                    & (year <= ARCH_YEAR_RANGE[1])
                    & np.isfinite(raw).all(axis=1)
                )
            arr = np.where(ok[:, None], raw, np.nan)
            # z-score per axis over the DEFINED rows so the masked Huber
            # (delta=1) is scale-sane; deterministic given the geodata.
            mu = arr[ok].mean(axis=0)
            sd = arr[ok].std(axis=0)
            sd[~np.isfinite(sd) | (sd < 1e-8)] = 1.0
            arr = ((arr - mu) / sd).astype(np.float32)
        elif name == "texture":
            tbl = pq.read_table(TEXTURE_PATH, columns=["global_index", *TEXTURE_AXES])
            _require_global_index_ordered(
                tbl.column("global_index").to_numpy(zero_copy_only=False), TEXTURE_PATH
            )
            arr = np.stack(
                [tbl.column(c).to_numpy(zero_copy_only=False).astype(np.float32)
                 for c in TEXTURE_AXES],
                axis=1,
            )  # (N, k) vector target; rows in low-data cells are NaN -> masked
        elif name == "veg_coords":
            # phase-6c: source-residualized targets (predicting them faithfully is
            # source-invariant by construction; residualize_block_targets.py).
            fn = "veg_coords_resid.npy" if residualize_source else "veg_coords.npy"
            arr = np.load(os.path.join(SUBSPACE_DIR, fn)).astype(np.float32)
        elif name == "arch_coords":
            fn = "arch_coords_resid.npy" if residualize_source else "arch_coords.npy"
            arr = np.load(os.path.join(SUBSPACE_DIR, fn)).astype(np.float32)
            present = np.load(os.path.join(SUBSPACE_DIR, "arch_present.npy"))
            # NaN off building-present frames -> the dataset's all-axes-finite row
            # mask becomes exactly the building-present mask (arch supervised there).
            arr = np.where(present[:, None], arr, np.nan).astype(np.float32)
        elif name == "source_id":
            arr = np.load(os.path.join(SUBSPACE_DIR, "source_id.npy")).astype(np.float32)
        elif name in ("veg_char", "arch_char"):
            # v2 patch-pooled character targets: (N, k) float32, NaN rows masked by
            # the dataset's all-axes-finite vector rule. Built later (Stage 2/3 of
            # v2/BIDIR_MODEL_SPEC.md) — a clear error until then is intentional.
            path = os.path.join(SUBSPACE_V2_DIR, f"{name}.npy")
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"aux target '{name}' expects {path} (override the directory with "
                    "$SUBSPACE_V2_DIR); it is produced by Stage 2/3 of "
                    "v2/BIDIR_MODEL_SPEC.md and is not on disk yet"
                )
            arr = np.load(path).astype(np.float32)
        else:
            raise KeyError(f"unknown aux target '{name}'; known: {AUX_TARGET_NAMES}")
        if n_expected is not None and arr.shape[0] != n_expected:
            raise ValueError(
                f"aux target '{name}' has {arr.shape[0]} rows, expected {n_expected}"
            )
        out[name] = arr
    return out


def _per_image_local_id() -> np.ndarray:
    """WS1 local intrinsic dimension per image: municipality unit, h3_r6 fallback.

    Maps each image's spatial-unit membership (``ws1_units.parquet``) to the
    unit's matched-n TwoNN estimate (``ws1_unit_geometry.parquet``,
    ``twonn_n2000``). Units below the WS1 pre-registered n-floor are absent
    from the geometry table and yield NaN (masked downstream).

    ``ws1_units.parquet`` carries NO global_index column, so its positional
    contract cannot be verified here — only the caller's ``n_expected`` length
    check covers it. If s17 is ever re-run with a different row order, add the
    column there and verify like the other aux sources.
    """
    import pyarrow.parquet as pq

    units = pq.read_table(
        WS1_UNITS_PATH, columns=["municipality", "h3_r6"]
    ).to_pandas()
    geom = pd.read_parquet(
        WS1_UNIT_GEOMETRY_PATH, columns=["level", "unit", "twonn_n2000"]
    )
    out = np.full(len(units), np.nan, dtype=np.float32)
    for level, col in (("municipality", "municipality"), ("h3_r6", "h3_r6")):
        lut = (
            geom.loc[geom["level"] == level]
            .set_index("unit")["twonn_n2000"]
            .to_dict()
        )
        if not lut:
            continue
        vals = units[col].map(lut).to_numpy(dtype=np.float32, na_value=np.nan)
        fill = np.isnan(out) & ~np.isnan(vals)
        out[fill] = vals[fill]
    return out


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
    aux_target_names: Sequence[str] = (),
    residualize_source: bool = False,
) -> LandscapeDataset:
    """End-to-end: load everything, fit/load encoders, return a Dataset.

    ``partition_ensemble`` (an ``ensemble.PartitionEnsemble``) is optional; pass it
    to enable the co-association / stability training terms (overview.md sec.6.7).
    ``aux_target_names`` (subset of ``AUX_TARGET_NAMES``) attaches the WS1/WS2
    per-image supervision columns; empty keeps batches byte-identical.
    """
    spec = spec or default_feature_spec()
    manifest, geo, labes = _load_frames()
    standardizer, cat_enc, nui_enc = fit_and_save_encoders(spec, overwrite=refit)
    embeddings = open_embedding_memmap()
    cluster_labels = load_canonical_cluster_labels()
    aux = (
        load_aux_targets(aux_target_names, n_expected=len(manifest),
                         residualize_source=residualize_source)
        if aux_target_names
        else None
    )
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
        aux_targets=aux,
    )
