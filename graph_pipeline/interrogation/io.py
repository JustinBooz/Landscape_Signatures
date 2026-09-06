"""Shared I/O for the v2 embedding-interrogation methods (see v2/INTERROGATION_METHODS.md).

Every planned method (CAV, LEACE, curvature, hubness, SAE, iVICA, text-bridge, topology — none
coded yet; this module is the only implemented file) builds on these loaders so the layer is
coherent and reuses the existing data contracts. Read-only w.r.t. canonical artifacts.
Positional alignment: embeddings row i == manifest global_index i == geodata[i] == labes[i].

Hardened per audit V2-24 (v2/AUDIT_2026-07-15.md):
- Row count n comes from the s02 shape sidecar (embeddings_normed_shape.json), NEVER from
  filesize//rowbytes (which silently floors truncated files); the mmap filesize must match
  n*d*2 EXACTLY, and n is cross-checked against the manifest row count (raise, not warn).
- Manifest meta + geodata/LABES loads are gated on META_ALIGNMENT_REPAIRED.marker (the F8
  contract, CLAUDE.md cross-variant alignment rules), mirroring
  bidirectional_model.data.require_alignment_repair and s15-s20.
- Paths and dims route through graph_pipeline/config.py when it is importable and describes
  the requested variant; otherwise fall back to the documented layout.

Review hardening (2026-07-15, C16-C18):
- config.py is loaded by explicit file path with a __file__ identity check, so a stray
  'config' module elsewhere on sys.path can never silently shadow it (C16).
- geodata()/labes() footer-check their parquet row count against the variant's
  authoritative n before loading — they are positional joins like the manifest (C17).
- Cached manifest frames are returned as shallow copies with read-only numpy blocks, so
  a consumer's in-place mutation cannot poison the process-wide cache (C18).
"""
from __future__ import annotations
import os, json, functools
import numpy as np

# --- paths (prefer config; fall back to the documented layout) ------------------------------------
_REPO = os.environ.get("LS_REPO", "/home/jubooz/landscape_signatures")


@functools.lru_cache(maxsize=1)
def _try_config():
    """graph_pipeline.config for the ACTIVE variant (LANDSCAPE_VARIANT env), or None.

    config.py is a singleton keyed by the env var, so it can only describe one variant per
    process; `_cfg_for` routes through it exactly when the requested variant matches.

    Shadowing guard (review C16): a module literally named 'config' is highly shadowable —
    a plain `import config` would silently pick up whatever 'config' sits earlier on
    sys.path (or is already in sys.modules) and mis-route every path in this file. So:
    reuse sys.modules['config'] ONLY if its __file__ is graph_pipeline/config.py; otherwise
    load graph_pipeline/config.py by explicit file path (under a private module name, so we
    never clobber the foreign module), and verify the loaded module's __file__ before
    trusting it.
    """
    import importlib.util, sys
    gp = os.path.realpath(os.path.join(_REPO, "graph_pipeline"))
    cfg_path = os.path.join(gp, "config.py")
    try:
        existing = sys.modules.get("config")
        if existing is not None:
            f = getattr(existing, "__file__", None)
            if f and os.path.realpath(f) == cfg_path:
                return existing  # the genuine singleton, already imported
            # foreign 'config' module — do NOT trust it; load ours explicitly below
        if not os.path.isfile(cfg_path):
            return None
        spec = importlib.util.spec_from_file_location(
            "_ls_graph_pipeline_config", cfg_path)
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod_file = os.path.realpath(getattr(mod, "__file__", ""))
        if not (mod_file == cfg_path or mod_file.startswith(gp + os.sep)):
            return None  # paranoia: only trust a module that IS graph_pipeline/config.py
        return mod
    except Exception:
        return None


def _cfg_for(variant: str):
    """The config module iff it is importable AND describes `variant`, else None."""
    cfg = _try_config()
    return cfg if (cfg is not None and getattr(cfg, "VARIANT", None) == variant) else None


# Native embedding dim per variant (from CLAUDE.md data contract) — fallback when config
# is unavailable; when config is importable for the variant, cfg.EMBEDDING_DIM wins.
# v2 trio added 2026-07-16 (WSF_READINESS B11 fix): 7b_v2/aim_v2/vjepa2_v2. AIM NOTE:
# aim_v2 shares the 4096 width (and therefore the "native4096" TAG STRING) with 7b —
# an unrelated space; disambiguate by VARIANT, never by tag (config.py D17 note).
NATIVE_DIM = {"7b": 4096, "vith16plus": 1280, "vjepa2": 1664,
              "7b_v2": 4096, "aim_v2": 4096, "vjepa2_v2": 1664,
              "vitl_v2": 1024}   # fourth backbone (2026-09-06): rows by 7B row
VARIANT_OUT = {"7b": "outputs", "vith16plus": "outputs_vith16plus", "vjepa2": "outputs_vjepa2",
               "7b_v2": "outputs_v2_7b", "aim_v2": "outputs_v2_aim",
               "vjepa2_v2": "outputs_v2_vjepa2", "vitl_v2": "outputs_v2_vitl"}


def out_dir(variant: str = "7b") -> str:
    cfg = _cfg_for(variant)
    if cfg is not None:
        return cfg.OUTPUT_DIR
    if variant not in VARIANT_OUT:
        raise ValueError(
            f"unknown variant {variant!r}; expected one of {sorted(VARIANT_OUT)} "
            f"(or run with LANDSCAPE_VARIANT={variant} so graph_pipeline/config.py resolves it)")
    return os.path.join(_REPO, "graph_pipeline", VARIANT_OUT[variant])


def native_dim(variant: str = "7b") -> int:
    cfg = _cfg_for(variant)
    if cfg is not None:
        return int(cfg.EMBEDDING_DIM)
    if variant not in NATIVE_DIM:
        raise ValueError(
            f"unknown variant {variant!r}; expected one of {sorted(NATIVE_DIM)} "
            f"(or run with LANDSCAPE_VARIANT={variant} so graph_pipeline/config.py resolves it)")
    return NATIVE_DIM[variant]


def manifest_path(variant: str = "7b") -> str:
    return os.path.join(out_dir(variant), "manifest.parquet")


# --- integrity gates (V2-24) -----------------------------------------------------------------------
def require_alignment_marker(variant: str = "7b") -> None:
    """Alignment-attestation gate, GENERATION-SCOPED (WSF_READINESS B19 class):

    * v1 variants: META_ALIGNMENT_REPAIRED.marker (the F8 repair contract — CLAUDE.md
      cross-variant alignment rules; scripts/one_off/repair_meta_alignment.py).
    * *_v2 variants: V2_ALIGNMENT_ATTESTED.marker (written by
      scripts/archive_ingestion/build_corrected_manifest.py --write-marker after the
      crop_version/{0,2} audit + image_uid-keyed sidecar re-join validation). The v1
      marker name must NOT be accepted under *_v2 — it attests a repair of a different
      generation's rows.

    Raises (never warns) when absent. The synthetic battery variant has no marker by
    construction and is exempt (mirrors bidirectional_model.data.require_alignment_repair).
    """
    if variant == "synthetic":
        return
    if variant.endswith("_v2"):
        marker = os.path.join(out_dir(variant), "V2_ALIGNMENT_ATTESTED.marker")
        if not os.path.exists(marker):
            raise RuntimeError(
                f"V2_ALIGNMENT_ATTESTED.marker missing for variant {variant!r} ({marker}). "
                "The v2 manifest/sidecars are not attested (row order == extraction order "
                "== mmap order; crop_version {0,2} audit; image_uid sidecar re-join). Run "
                "build_corrected_manifest.py --variant "
                f"{variant} --write-marker first (WSF_READINESS B1).")
        return
    marker = os.path.join(out_dir(variant), "META_ALIGNMENT_REPAIRED.marker")
    if not os.path.exists(marker):
        raise RuntimeError(
            f"META_ALIGNMENT_REPAIRED.marker missing for variant {variant!r} ({marker}). "
            "Manifest meta / geodata / LABES sidecars are not certified post-F8-repair; "
            "refusing to load them. Run scripts/one_off/repair_meta_alignment.py first "
            "(see CLAUDE.md, cross-variant alignment rules).")


def _read_shape_sidecar(shape_path: str, expect_dim: int | None = None) -> tuple[int, int]:
    """(n, d) from the s02 shape sidecar — the AUTHORITATIVE row count for the mmap.

    s02_normalize writes {"shape": [n, d], "dtype": "float16", "complete": true} next to
    embeddings_normed.mmap (the synthetic harness omits the "complete" key; when present it
    must be truthy). Refusing to fall back to filesize//rowbytes is the point (V2-24): that
    silently floors truncated files.
    """
    if not os.path.exists(shape_path):
        raise FileNotFoundError(
            f"shape sidecar not found: {shape_path} — cannot establish the authoritative row "
            "count (s02_normalize writes it next to embeddings_normed.mmap); refusing to derive "
            "n from filesize, which silently floors truncated files")
    with open(shape_path) as f:
        meta = json.load(f)
    try:
        n, d = (int(x) for x in meta["shape"])
    except Exception as e:
        raise ValueError(f"malformed shape sidecar {shape_path}: {meta!r}") from e
    if not meta.get("complete", True):
        raise RuntimeError(
            f"{shape_path} reports complete=false — s02 normalize did not finish; "
            "the memmap is partial")
    if n <= 0 or d <= 0:
        raise ValueError(f"non-positive shape in {shape_path}: ({n}, {d})")
    if expect_dim is not None and d != expect_dim:
        raise ValueError(
            f"{shape_path} says d={d} but the variant's native dim is {expect_dim} — "
            "wrong variant/artifact pairing")
    return n, d


def _check_mmap_size(mmap_path: str, n: int, d: int, itemsize: int = 2) -> None:
    """Filesize must equal n*d*itemsize EXACTLY (float16 => itemsize 2). Raise on mismatch."""
    size = os.path.getsize(mmap_path)
    expected = n * d * itemsize
    if size != expected:
        kind = "truncated" if size < expected else "oversized"
        raise RuntimeError(
            f"embeddings memmap size mismatch: {mmap_path} is {size} bytes but the shape "
            f"sidecar implies exactly {expected} (= {n} rows x {d} dims x {itemsize} B) — "
            f"file looks {kind}; refusing the silent filesize//rowbytes floor (V2-24)")


def manifest_len(variant: str = "7b") -> int:
    """Manifest row count from the parquet footer (cheap — no column data is read)."""
    import pyarrow.parquet as pq
    return pq.ParquetFile(manifest_path(variant)).metadata.num_rows


def embeddings_shape(variant: str = "7b") -> tuple[int, int]:
    """Authoritative (n, d) of the normed embeddings, from the s02 shape sidecar."""
    shape_path = os.path.join(out_dir(variant), "embeddings_normed_shape.json")
    return _read_shape_sidecar(shape_path, expect_dim=native_dim(variant))


# --- loaders ---------------------------------------------------------------------------------------
def embeddings_mmap(variant: str = "7b") -> np.memmap:
    """L2-normed native embeddings as a float16 memmap, shape (N, native_dim(variant)).

    n comes from the s02 shape sidecar (never filesize); the filesize must match exactly;
    and when the manifest is present its row count must equal n (raise on any mismatch).
    """
    p = os.path.join(out_dir(variant), "embeddings_normed.mmap")
    if not os.path.exists(p):
        raise FileNotFoundError(f"embeddings memmap not found: {p} (set LS_REPO / check variant)")
    n, d = embeddings_shape(variant)
    _check_mmap_size(p, n, d)
    mp = manifest_path(variant)
    if os.path.exists(mp):
        n_manifest = manifest_len(variant)
        if n_manifest != n:
            raise RuntimeError(
                f"row-count mismatch: {p} has n={n} (per shape sidecar) but {mp} has "
                f"{n_manifest} rows — positional alignment is broken; refusing to load")
    return np.memmap(p, dtype=np.float16, mode="r", shape=(n, d))


def _freeze_df(df):
    """Best-effort mutation guard for cached frames (review C18): mark the
    underlying numpy blocks read-only so an in-place cell write raises instead
    of silently corrupting the process-wide cache. ExtensionArray-backed
    columns (e.g. Arrow strings) are skipped — freezing is defensive only and
    must never fail the load."""
    try:
        for arr in df._mgr.arrays:  # pandas internal, stable across 1.x-3.x
            if isinstance(arr, np.ndarray):
                arr.setflags(write=False)
            else:
                base = getattr(arr, "_ndarray", None)
                if isinstance(base, np.ndarray):
                    base.setflags(write=False)
    except Exception:
        pass
    return df


@functools.lru_cache(maxsize=8)
def _manifest(variant: str = "7b", cols: tuple = ()):
    # Manifest meta is F8-gated (CLAUDE.md); coords ride along under the same gate.
    require_alignment_marker(variant)
    import pandas as pd
    df = pd.read_parquet(manifest_path(variant), columns=list(cols) or None)
    shape_path = os.path.join(out_dir(variant), "embeddings_normed_shape.json")
    if os.path.exists(shape_path):
        n, _ = _read_shape_sidecar(shape_path)
        if len(df) != n:
            raise RuntimeError(
                f"row-count mismatch: {manifest_path(variant)} has {len(df)} rows but the "
                f"embeddings shape sidecar says n={n} — positional alignment is broken")
    return _freeze_df(df)


def manifest_cols(cols, variant: str = "7b"):
    """Manifest columns as a DataFrame (cached). Pass a tuple/list of column names.

    Cache-mutation guard (review C18): the lru_cache holds ONE frame per
    (variant, cols) — handing that object out directly would let any consumer's
    in-place mutation (sort_values/dropna(inplace=True), column assignment)
    silently poison every later io.py consumer in the process, misaligning meta
    against the row-ordered embeddings. Pragmatic guard, deliberately NOT a
    deep copy (7.2M rows): each caller gets a cheap SHALLOW copy (structural
    in-place ops rearrange the caller's frame, never the cache — under pandas
    copy-on-write shared blocks are copied on first write), and the cached
    frame's numpy blocks are frozen read-only (_freeze_df) so direct cell
    writes raise instead of corrupting shared data."""
    return _manifest(variant, tuple(cols)).copy(deep=False)


def source_labels(variant: str = "7b") -> np.ndarray:
    """Per-row provider string ('google'/'apple'/'bing'/'mapillary_sequence'/'mapillary_pano'/NaN)."""
    return manifest_cols(["source"], variant)["source"].to_numpy()


def lv95(variant: str = "7b") -> np.ndarray:
    """(N,2) LV95 easting/northing (EPSG:2056)."""
    m = manifest_cols(["lv95_easting", "lv95_northing"], variant)
    return m[["lv95_easting", "lv95_northing"]].to_numpy()


def _check_positional_rows(parquet_path: str, variant: str) -> None:
    """geodata/labes are POSITIONAL sidecars (row i == manifest global_index i ==
    embeddings row i) — cross-check the parquet FOOTER row count against the
    variant's authoritative n BEFORE loading any data, and raise on mismatch
    (review C17; mirrors the _manifest check). Authoritative n = the s02 shape
    sidecar when present, else the manifest footer; if neither exists there is
    nothing to check against."""
    import pyarrow.parquet as pq
    n_rows = pq.ParquetFile(parquet_path).metadata.num_rows
    shape_path = os.path.join(out_dir(variant), "embeddings_normed_shape.json")
    if os.path.exists(shape_path):
        n, _ = _read_shape_sidecar(shape_path)
    elif os.path.exists(manifest_path(variant)):
        n = manifest_len(variant)
    else:
        return
    if n_rows != n:
        raise RuntimeError(
            f"row-count mismatch: {parquet_path} has {n_rows} rows but variant "
            f"{variant!r}'s row space is n={n} — positional alignment is broken "
            f"(stale or foreign-row-space sidecar?); refusing to load (V2-24)")


def geodata(cols=None, variant: str = "7b"):
    require_alignment_marker(variant)  # F8 gate: sidecar valid only post-repair
    import pandas as pd
    p = os.path.join(out_dir(variant), "geodata_enriched.parquet")
    _check_positional_rows(p, variant)  # positional join — row count must match (C17)
    return pd.read_parquet(p, columns=cols)


def labes(cols=None, variant: str = "7b"):
    require_alignment_marker(variant)  # F8 gate: sidecar valid only post-repair
    import pandas as pd
    p = os.path.join(out_dir(variant), "labes", "labes_enriched.parquet")
    _check_positional_rows(p, variant)  # positional join — row count must match (C17)
    return pd.read_parquet(p, columns=cols)


# --- sampling with the spatial-block discipline ---------------------------------------------------
def source_mask(source: str, variant: str = "7b") -> np.ndarray:
    return source_labels(variant) == source


def matched_sample(masks: dict, n: int, seed: int = 0) -> dict:
    """Draw the SAME n indices-count from each named row-mask (for fair per-source comparison)."""
    rng = np.random.RandomState(seed)
    out = {}
    for name, mask in masks.items():
        idx = np.flatnonzero(mask)
        out[name] = idx if len(idx) <= n else rng.choice(idx, n, replace=False)
    return out


def spatial_blocks(variant: str = "7b", block_m: float = 5000.0) -> np.ndarray:
    """Integer spatial-block id per row on a `block_m` LV95 grid — for leak-free train/val folds
    (mirrors the bidirectional model's buffered spatial-block split rationale)."""
    xy = lv95(variant)
    return ((xy[:, 0] // block_m).astype(np.int64) << 20) + (xy[:, 1] // block_m).astype(np.int64)


# --- graph / kNN artifact loaders (curvature.py, hubness.py) --------------------------------------
def native_tag(variant: str = "7b") -> str:
    """The variant's raw native reduction tag (e.g. 'native4096'). REMINDER: the tag
    string is NOT unique across variants (7b vs aim_v2) — always pair it with the
    variant in reports."""
    return f"native{native_dim(variant)}"


def knn_arrays(variant: str = "7b", k: int = 100, tag: str | None = None):
    """(neighbors, distances) s04 kNN mmaps for the variant/tag, row-count validated.

    neighbors: (N, k) int (int64 on disk for v1 native runs); distances: (N, k) float32.
    A stale kNN vs a new manifest is the silent-garbage class (WSF B-item) — row counts
    are checked against the authoritative n."""
    tag = tag or native_tag(variant)
    od = out_dir(variant)
    npath = os.path.join(od, f"neighbors_k{k}_{tag}.npy")
    dpath = os.path.join(od, f"distances_k{k}_{tag}.npy")
    if not os.path.exists(npath):
        raise FileNotFoundError(f"kNN neighbors not found: {npath} (run s04 for {variant}/{tag})")
    nbrs = np.load(npath, mmap_mode="r")
    dists = np.load(dpath, mmap_mode="r") if os.path.exists(dpath) else None
    n, _ = embeddings_shape(variant)
    if nbrs.shape[0] != n:
        raise RuntimeError(
            f"kNN rows {nbrs.shape[0]} != embeddings n {n} for {variant}/{tag} — stale "
            f"kNN against a new manifest; refusing (silent numba-garbage class)")
    if dists is not None and dists.shape != nbrs.shape:
        raise RuntimeError(f"kNN distances shape {dists.shape} != neighbors {nbrs.shape}")
    return nbrs, dists


def graph_csr(variant: str = "7b", graph_type: str = "snn_jaccard", k: int = 100,
              tag: str | None = None):
    """The s05 sparse graph (CSR) for variant/type/k/tag, or raise if consumed/absent.

    NOTE: v1 graph .npz files are deleted after s06 consumes them (disk policy) — callers
    must degrade to the kNN-array route when this raises FileNotFoundError."""
    from scipy import sparse
    tag = tag or native_tag(variant)
    p = os.path.join(out_dir(variant), f"graph_{graph_type}_k{k}_{tag}.npz")
    if not os.path.exists(p):
        raise FileNotFoundError(
            f"graph not found: {p} (v1 graphs are deleted post-s06; use the kNN route)")
    return sparse.load_npz(p)


# --- reduction-tag artifact I/O (so methods flow through make_axis_atlas / webapp) ----------------
def save_tag_matrix(name: str, arr: np.ndarray, variant: str = "7b"):
    """Persist a (N,k) interpretation matrix as a reduction-tag-style artifact."""
    d = os.path.join(out_dir(variant), "interrogation"); os.makedirs(d, exist_ok=True)
    p = os.path.join(d, f"{name}.npy"); np.save(p, arr); return p


def load_rows(variant: str, idx: np.ndarray, dtype=np.float32) -> np.ndarray:
    """Materialize selected embedding rows into RAM as float32 (L2-normed already)."""
    emb = embeddings_mmap(variant)
    return np.asarray(emb[idx], dtype=dtype)


if __name__ == "__main__":  # smoke
    import sys
    v = sys.argv[1] if len(sys.argv) > 1 else "7b"
    emb = embeddings_mmap(v); src = source_labels(v)
    assert emb.shape[0] == len(src), "embeddings/manifest row-count mismatch"
    print(f"[{v}] embeddings {emb.shape} {emb.dtype}; sources:",
          {s: int((src == s).sum()) for s in ["google", "apple", "bing", "mapillary_sequence", "mapillary_pano"]})
