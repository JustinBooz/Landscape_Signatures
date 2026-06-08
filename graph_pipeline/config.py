"""
Graph-Based Embedding Analysis Pipeline — Shared Configuration
===============================================================
Central configuration for all pipeline steps. Import this module
from any step script to get paths, parameters, and logging setup.
"""

import os
import sys
import logging

# ---------------------------------------------------------------------------
# Variant (which embedding backbone this run targets)
# ---------------------------------------------------------------------------
# Selected via the LANDSCAPE_VARIANT env var. Default "7b" reproduces the
# original paths/dims EXACTLY, so existing artifacts and any in-flight run are
# untouched. "vith16plus" routes to a separate output dir and dim.
VARIANT = os.environ.get("LANDSCAPE_VARIANT", "7b")

_VARIANT_CONFIG = {
    "7b": {
        "pt_dir": "/home/jubooz/landscape_signatures/training_data_7b",
        "out_subdir": "outputs",
        "embedding_dim": 4096,
    },
    "vith16plus": {
        "pt_dir": "/home/jubooz/landscape_signatures/training_data_vith16plus",
        "out_subdir": "outputs_vith16plus",
        "embedding_dim": 1280,
    },
    # V-JEPA 2.1 ViT-G/16 @ 384px (third backbone, a DIFFERENT representation
    # FAMILY from DINOv3 — JEPA latent-prediction vs DINO self-distillation).
    # Frozen target_encoder (the official eval checkpoint_key) of
    # vjepa2_1_vitG_384.pt; embeddings = mean-pooled final-norm tokens of the
    # NATIVE image path (patch_embed_img + img_mod_embed, the modality 2.1 was
    # pretrained with), L2-normed. Extraction:
    # scripts/archive_ingestion/extract_vjepa2_embeddings.py. Tag: native1664.
    # Purpose: representation-generality of the continuum finding — if the raw
    # V-JEPA manifold also resists partitioning, the finding is not a DINOv3
    # artifact; if not, that contrast is itself the result.
    "vjepa2": {
        "pt_dir": "/home/jubooz/landscape_signatures/training_data_vjepa2",
        "out_subdir": "outputs_vjepa2",
        "embedding_dim": 1664,
    },
    # Synthetic known-answer validation (synthetic_validation.py): datasets with
    # known K / intrinsic dim / topology are run through the REAL steps to verify
    # the machinery. The harness writes the normed memmap + manifest directly
    # (the s02 data contract) and isolates each dataset via SYNTH_OUT; pt_dir is
    # unused. Never used unless LANDSCAPE_VARIANT=synthetic is set explicitly.
    "synthetic": {
        "pt_dir": os.environ.get("SYNTH_PT_DIR", "/tmp/synthetic_pt_unused"),
        "out_subdir": os.environ.get("SYNTH_OUT", "outputs_synthetic"),
        "embedding_dim": int(os.environ.get("SYNTH_DIM", "64")),
    },
}
if VARIANT not in _VARIANT_CONFIG:
    raise ValueError(
        f"Unknown LANDSCAPE_VARIANT={VARIANT!r}; expected one of {list(_VARIANT_CONFIG)}")
_VC = _VARIANT_CONFIG[VARIANT]

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PT_DIR = _VC["pt_dir"]
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, _VC["out_subdir"])
REPORTS_DIR = os.path.join(OUTPUT_DIR, "reports")

# Ensure output dirs exist
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Embedding parameters
# ---------------------------------------------------------------------------
EMBEDDING_DIM = _VC["embedding_dim"]
EMBEDDING_DTYPE_STORAGE = "float16"   # for memmap storage
EMBEDDING_DTYPE_COMPUTE = "float32"   # for PCA/FAISS/indexing

# ---------------------------------------------------------------------------
# PCA parameters
# ---------------------------------------------------------------------------
PCA_DIMS = [128, 256, 512]
PCA_BATCH_SIZE = 40_000
PCA_DEFAULT_DIM = 256                 # default unless 128 proves sufficient
PCA_NEIGHBOR_SAMPLE_SIZE = 100_000    # number of QUERY points for preservation
# Reference POOL the queries' true-kNN are drawn from. Making the pool much
# larger than the query set is what makes the "ground-truth" neighbors approach
# the global kNN (a 100k within-sample kNN is ~70x too sparse vs the 7.2M graph
# the pipeline actually builds). Audit 2026-05-31, items 7/8.
PCA_NEIGHBOR_POOL_SIZE = 1_000_000
PCA_RECALL_THRESHOLD = 0.95           # if recall@50 for 128D >= this, use 128

# ---------------------------------------------------------------------------
# FAISS kNN parameters
# ---------------------------------------------------------------------------
KNN_K_VALUES = [50, 100, 200]
KNN_DEFAULT_K = 100
FAISS_NLIST = 4096                    # IVF cluster count
FAISS_NPROBE = 128                    # search-time probe count
FAISS_RECALL_SAMPLE_SIZE = 100_000

# ---------------------------------------------------------------------------
# Graph parameters
# ---------------------------------------------------------------------------
GRAPH_TYPES = ["symmetric", "mutual", "snn_jaccard", "mutual_snn_jaccard"]
GRAPH_DEFAULT_TYPE = "snn_jaccard"
# Weak-edge prune threshold on SNN-Jaccard weights. Single source of truth so
# the GPU (cuGraph) and CPU (igraph) Leiden paths prune identically — previously
# both hardcoded 0.08 and only pruned graphs above PRUNE_EDGE_THRESHOLD, which
# left k=50/100 unpruned while k=200 was pruned (confounding the k-stability
# comparison). PRUNE_ALWAYS=True prunes every graph at the same threshold for a
# methodologically consistent comparison across k; the default preserves the old
# memory-driven behavior. Whichever is used is logged per run for provenance.
PRUNE_JACCARD_MIN = 0.08
PRUNE_EDGE_THRESHOLD = 800_000_000    # prune graphs above this many upper-tri edges
PRUNE_ALWAYS = False                  # set True to prune ALL graphs consistently

# ---------------------------------------------------------------------------
# Leiden parameters
# ---------------------------------------------------------------------------
LEIDEN_RESOLUTIONS = [0.25, 0.5, 1.0, 2.0, 4.0]

# Reference Leiden grid — k / graph / resolution / seed that identify THE reference
# clustering. Steps resolve the reference TAG via config.active_reduction_tag() (the
# canonical RAW native tag, e.g. native4096/native1280) — NOT via REF_PCA. REF_PCA is
# retained ONLY as the legacy PCA-baseline anchor for s07f's diagnostic comparison; it
# is NOT the canonical reference, and no step loads "the reference clustering" from it.
REF_PCA = 256
REF_K = 100
REF_GRAPH = "snn_jaccard"
REF_RES = 1.0
REF_SEED = 0

# Number of concurrent Leiden workers in leiden_parallel.py.
# Set to 1 for GPU acceleration to avoid VRAM fragmentation and ensure absolute stability.
LEIDEN_MAX_PARALLEL = 1

# ---------------------------------------------------------------------------
# HDBSCAN auxiliary parameters (s09 — FULL-DATA only)
# ---------------------------------------------------------------------------
# s09 runs HDBSCAN on ALL 7.2M points via the s04 kNN graph (no subsample, no PCA).
# min_cluster_size / min_samples are used at full semantics; finer tiers with lower
# min_samples let HDBSCAN recover Leiden-scale structure, and s07h takes the best
# match across all tiers.
#
# IMPORTANT (2026-06-04): on the raw native embeddings the default EOM ("excess of
# mass") extraction COLLAPSES to ~2 mega-clusters at every tier (the mutual-
# reachability hierarchy is continuum-like → the most-massive stable cluster swallows
# almost everything). s09 therefore ALSO emits a LEAF extraction (`*_leaf` columns),
# which recovers the fine density modes; s07h/s07e/s14 take the best match across BOTH.
# The finer tiers below (mcs 100/250 at ms=25) reuse the cached ms=25 MST (no new GPU
# MST build) and give leaf a fair shot at Leiden-scale (~hundreds of) modes. Distinct
# min_samples values drive a NEW GPU MST each (ms ∈ {25, 50, 99}); keep the count small.
HDBSCAN_SETTINGS = [
    {"min_cluster_size": 100,    "min_samples": 25},   # finer (reuses ms=25 MST; leaf modes)
    {"min_cluster_size": 250,    "min_samples": 25},   # finer (reuses ms=25 MST; leaf modes)
    {"min_cluster_size": 500,    "min_samples": 25},
    {"min_cluster_size": 1_000,  "min_samples": 50},
    {"min_cluster_size": 2_500,  "min_samples": 50},
    {"min_cluster_size": 5_000,  "min_samples": 100},
    {"min_cluster_size": 20_000, "min_samples": 100},
]

# s09 clusters ALL 7.2M points with HDBSCAN on the FAISS kNN graph already produced by
# s04 for the active tag (neighbors/distances_k{k}_{tag}.npy — the same artifact the
# canonical run computes), converted to a sparse mutual-reachability distance graph. NO
# subsample, NO 1-NN lift, NO PCA fallback. Raw kNN graphs are usually disconnected
# (hdbscan rejects that), so s09 bridges components with high-distance edges (top-of-
# hierarchy merges; within-component structure untouched). min_cluster_size / min_samples
# are used at FULL semantics; min_samples is capped at k-1 since the graph stores only k
# neighbors per point. HDBSCAN_KNN_K (env) overrides which k graph to use (default: largest).
# CPU jobs for HDBSCAN core-distance computation. Keep modest when a GPU job is running
# concurrently — a 20-core HDBSCAN starves the CUDA host thread (the s04 abort cause).
# -1 = all cores; raise once the GPU lane is idle.
HDBSCAN_N_JOBS = 8

# ---------------------------------------------------------------------------
# UMAP visualization parameters
# ---------------------------------------------------------------------------
UMAP_SAMPLE_SIZES = [250_000, 500_000]
UMAP_SETTINGS = [
    {"n_neighbors": 100, "min_dist": 0.1},
    {"n_neighbors": 300, "min_dist": 0.2},
]
UMAP_METRIC = "cosine"
UMAP_N_COMPONENTS = 2

# ---------------------------------------------------------------------------
# Coordinate constants (EPSG:2056 / CH1903+ / LV95)
# ---------------------------------------------------------------------------
MIN_EASTING = 2_400_000.0
MAX_EASTING = 2_900_000.0
MIN_NORTHING = 1_000_000.0
MAX_NORTHING = 1_350_000.0

# ---------------------------------------------------------------------------
# Medoid parameters
# ---------------------------------------------------------------------------
MEDOID_MAX_SAMPLE = 5_000           # max members to use for medoid computation
MEDOID_TOP_NEAREST = 20
MEDOID_RANDOM_SAMPLE = 100
MEDOID_SPATIAL_SAMPLE = 100

# ---------------------------------------------------------------------------
# Random state
# ---------------------------------------------------------------------------
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Output file paths (functions to generate paths with parameters)
# ---------------------------------------------------------------------------
def manifest_path():
    return os.path.join(OUTPUT_DIR, "manifest.parquet")

def normed_embeddings_path():
    return os.path.join(OUTPUT_DIR, "embeddings_normed.mmap")

def normed_embeddings_shape_path():
    return os.path.join(OUTPUT_DIR, "embeddings_normed_shape.json")

def pca_path(dim):
    return os.path.join(OUTPUT_DIR, f"pca_{dim}.mmap")

def pca_shape_path(dim):
    return os.path.join(OUTPUT_DIR, f"pca_{dim}_shape.json")

def pca_model_path(dim):
    return os.path.join(OUTPUT_DIR, f"pca_{dim}_model.pkl")

def pca_variance_report_path():
    return os.path.join(OUTPUT_DIR, "pca_variance_report.csv")

def pca_neighbor_preservation_path():
    return os.path.join(OUTPUT_DIR, "pca_neighbor_preservation.csv")

def pca_selected_dim_path():
    return os.path.join(OUTPUT_DIR, "pca_selected_dim.txt")

# --- Reduction-tag abstraction --------------------------------------------
# A "reduction tag" is a short string identifying a dimensionality reduction,
# e.g. "pca512", "umap64", "pacmap128". PCA keeps its legacy "pca{dim}" naming
# so all existing files and in-flight runs are unaffected; non-linear methods
# (umap, pacmap) flow through the same downstream code via these tag-based paths.
def reduction_tag(method, dim):
    return f"{method}{dim}"

def reduced_embeddings_path(tag):
    """Memmap for a reduced embedding set.
    - "pca{d}"   -> legacy pca_{d}.mmap
    - "native{d}"-> the full normed embeddings (no reduction; e.g. vith16plus 1280D)
    - else       -> reduced_{tag}.mmap (umap/pacmap)
    """
    if tag.startswith("pca"):
        return pca_path(int(tag[3:]))
    if tag.startswith("native"):
        return normed_embeddings_path()
    return os.path.join(OUTPUT_DIR, f"reduced_{tag}.mmap")

def reduced_shape_path(tag):
    if tag.startswith("pca"):
        return pca_shape_path(int(tag[3:]))
    if tag.startswith("native"):
        return normed_embeddings_shape_path()
    return os.path.join(OUTPUT_DIR, f"reduced_{tag}_shape.json")

def reduced_model_path(tag):
    return os.path.join(OUTPUT_DIR, f"reduced_{tag}_model.pkl")

def dr_selected_path(method):
    return os.path.join(OUTPUT_DIR, f"dr_selected_{method}.txt")

def dr_neighbor_preservation_path():
    return os.path.join(OUTPUT_DIR, "dr_neighbor_preservation.csv")

def dr_method_comparison_path():
    return os.path.join(OUTPUT_DIR, "dr_method_comparison.csv")

def get_selected_reduction(method, default_dim=None):
    """Return the selected tag for a method (e.g. 'umap64'), or None/default."""
    p = dr_selected_path(method)
    if os.path.exists(p):
        with open(p, 'r') as f:
            return f"{method}{int(f.read().strip())}"
    return f"{method}{default_dim}" if default_dim is not None else None

def dim_from_tag(tag):
    """Trailing integer of a reduction tag, e.g. 'umap64'->64, 'pca512'->512."""
    digits = "".join(ch for ch in str(tag) if ch.isdigit())
    return int(digits) if digits else 0

def active_reduction_tag():
    """The reduction the stage scripts should operate on.

    Controlled by env REDUCTION_TAG (e.g. 'umap64', 'pacmap128', 'native1280').
    When unset, defaults to f"pca{selected_pca_dim}" so legacy PCA runs behave
    EXACTLY as before.
    """
    t = os.environ.get("REDUCTION_TAG")
    return t if t else f"pca{get_selected_pca_dim()}"

def reference_only():
    """When env REFERENCE_ONLY is truthy, stages restrict to the single reference
    Leiden config (REF_K/REF_GRAPH/REF_RES/REF_SEED) and a single k for kNN — used
    for the fast DR-method comparison sweep. Unset = full behavior (unchanged)."""
    return os.environ.get("REFERENCE_ONLY", "").lower() in ("1", "true", "yes")

def lean_comparison():
    """LEAN_COMPARISON=1 builds ONLY what the s07f/s07e benchmark consumes per
    candidate DR tag: kNN at REF_K, the REF_GRAPH graph, and the reference-config
    Leiden run across the seed grid (for the seed-ARI reproducibility pillar).
    It SKIPS the k/graph/resolution perturbations (those characterise the chosen
    reference/canonical config's stability, not every comparison tag). ~2-3x less
    GPU/CPU per tag. Unlike REFERENCE_ONLY it keeps the 5-seed grid so seed-ARI is
    still measurable. Run the full grid for the canonical winner afterwards."""
    return os.environ.get("LEAN_COMPARISON", "").lower() in ("1", "true", "yes")

def knn_k_values():
    """k values for s04 — just the reference k in reference-only / lean mode."""
    return [REF_K] if (reference_only() or lean_comparison()) else KNN_K_VALUES

def knn_neighbors_path_tag(tag, k):
    return os.path.join(OUTPUT_DIR, f"neighbors_k{k}_{tag}.npy")

def knn_distances_path_tag(tag, k):
    return os.path.join(OUTPUT_DIR, f"distances_k{k}_{tag}.npy")

def graph_path_tag(graph_type, k, tag):
    return os.path.join(OUTPUT_DIR, f"graph_{graph_type}_k{k}_{tag}.npz")

def leiden_labels_path_tag(tag, k, graph_type, res, seed):
    res_str = f"{res:.2f}".replace(".", "")
    return os.path.join(OUTPUT_DIR,
        f"leiden_{tag}_k{k}_{graph_type}_res{res_str}_seed{seed}.npy")


# --- Legacy PCA-keyed paths (delegate to tag-based; identical filenames) ----
def knn_neighbors_path(k, pca_dim=None):
    pca_dim = pca_dim or PCA_DEFAULT_DIM
    return knn_neighbors_path_tag(f"pca{pca_dim}", k)

def knn_distances_path(k, pca_dim=None):
    pca_dim = pca_dim or PCA_DEFAULT_DIM
    return knn_distances_path_tag(f"pca{pca_dim}", k)

def faiss_recall_path():
    return os.path.join(OUTPUT_DIR, "faiss_recall_diagnostics.csv")

def graph_path(graph_type, k, pca_dim=None):
    pca_dim = pca_dim or PCA_DEFAULT_DIM
    return graph_path_tag(graph_type, k, f"pca{pca_dim}")

def graph_stats_path():
    return os.path.join(OUTPUT_DIR, "graph_stats.csv")

def leiden_labels_path(pca_dim, k, graph_type, res, seed):
    return leiden_labels_path_tag(f"pca{pca_dim}", k, graph_type, res, seed)

def leiden_parquet_path():
    return os.path.join(OUTPUT_DIR, "cluster_labels_leiden.parquet")

def stability_matrix_path():
    return os.path.join(OUTPUT_DIR, "leiden_stability_matrix.csv")

def cluster_size_dist_path():
    return os.path.join(OUTPUT_DIR, "cluster_size_distributions.csv")

def stable_cluster_summary_path():
    return os.path.join(OUTPUT_DIR, "stable_cluster_summary.csv")

def medoids_path(res):
    res_str = f"{res:.2f}".replace(".", "")
    return os.path.join(OUTPUT_DIR, f"cluster_medoids_res{res_str}.parquet")

def cluster_confidence_path():
    return os.path.join(OUTPUT_DIR, "cluster_confidence.parquet")

def finch_labels_path():
    """Full-data FINCH hierarchy labels (written by s09b)."""
    return os.path.join(OUTPUT_DIR, "finch_labels.parquet")

def hdbscan_pointwise_labels_path():
    """Full-data point-wise HDBSCAN labels over all 7.2M points (written by s09)."""
    return os.path.join(OUTPUT_DIR, "hdbscan_pointwise_labels.parquet")

def hdbscan_noise_summary_path():
    return os.path.join(OUTPUT_DIR, "hdbscan_noise_summary.csv")

def hdbscan_vs_leiden_path():
    return os.path.join(OUTPUT_DIR, "hdbscan_vs_leiden_contingency.csv")

# --- Soft-mixture paradigm (s09c) + topology (s07i) ------------------------
# The soft / probabilistic mixture is a CO-EQUAL clustering paradigm alongside
# Leiden (graph), HDBSCAN (density, s09) and spherical k-means (centroid, s07h):
# it is the only one that emits membership PROBABILITIES, so the only one that can
# represent transitions / perceptual gradients (per-point entropy = ambiguity).
# Fit full-data on the RAW active tag, independent of Leiden.
def softmix_pointwise_path(tag):
    """Per-image soft-mixture labels/top/second/entropy for every model (s09c)."""
    return os.path.join(OUTPUT_DIR, f"softmix_pointwise_{tag}.parquet")

def softmix_summary_path(tag):
    return os.path.join(OUTPUT_DIR, f"softmix_summary_{tag}.csv")

def softmix_vs_leiden_path(tag):
    return os.path.join(OUTPUT_DIR, f"softmix_vs_leiden_contingency_{tag}.csv")

def persistent_homology_path(tag):
    """Full-data H0 persistence verdict (s07i), computed on ALL points via the
    k=200 kNN-graph MST — never a subsample."""
    return os.path.join(OUTPUT_DIR, f"persistent_homology_{tag}.json")

def umap_sample_path(n):
    return os.path.join(OUTPUT_DIR, f"umap_sample_{n // 1000}k.parquet")

def spatial_summary_path():
    return os.path.join(OUTPUT_DIR, "cluster_spatial_summary.parquet")

def cluster_spatial_validation_path():
    return os.path.join(OUTPUT_DIR, "cluster_spatial_validation.parquet")

def region_enrichment_path():
    return os.path.join(OUTPUT_DIR, "cluster_region_enrichment.csv")

def external_validation_path(tag=None):
    # TAG-AWARE (audit F3, 2026-06-04): the per-cluster STL summary belongs to ONE
    # reference clustering. A bare, tag-agnostic name let a stale PCA-256 file (157
    # clusters) survive a native4096 run (116 clusters) and get merged by cluster_id
    # onto the wrong physical clusters. Suffix by tag so each clustering owns its file.
    tag = tag or active_reduction_tag()
    return os.path.join(OUTPUT_DIR, f"external_validation_summary_{tag}.csv")

def external_validation_legacy_path():
    """The pre-F3 bare filename — read only to MIGRATE an already-correct file to the
    tag-aware name (validated against the reference cluster count first)."""
    return os.path.join(OUTPUT_DIR, "external_validation_summary.csv")

def negative_control_path():
    return os.path.join(OUTPUT_DIR, "negative_control_results.csv")

def negative_control_pvalues_path():
    return os.path.join(OUTPUT_DIR, "negative_control_pvalues.parquet")

def master_parquet_path():
    return os.path.join(OUTPUT_DIR, "landscape_embedding_analysis_master.parquet")

def cluster_signatures_summary_path():
    return os.path.join(OUTPUT_DIR, "cluster_signatures_summary.parquet")

def method_summary_path():
    return os.path.join(REPORTS_DIR, "README_method_summary.md")


# --- Rigor / audit-fix outputs (2026-05-31) --------------------------------
def stl_enrichment_path():
    """Per-cluster STL enrichment vs the coverage marginal (s12b)."""
    return os.path.join(OUTPUT_DIR, "stl_enrichment_summary.parquet")

def production_recall_path():
    """Recall of the PRODUCTION FAISS index vs exact brute-force kNN (s04)."""
    return os.path.join(OUTPUT_DIR, "faiss_production_recall.csv")

def cross_method_consensus_path():
    """Per-anchor-cluster consensus across backbones x DR methods (s07e)."""
    return os.path.join(OUTPUT_DIR, "cross_method_consensus.parquet")

def cross_paradigm_path():
    """Per-cluster cross-paradigm gate: density recovery + modal separation (s07h)."""
    return os.path.join(OUTPUT_DIR, "cross_paradigm_support.parquet")

def cross_method_point_consensus_path():
    return os.path.join(OUTPUT_DIR, "cross_method_point_consensus.npy")

def config_benchmark_path():
    """Best-configuration scoreboard across backbones x DR tags (s07f)."""
    return os.path.join(OUTPUT_DIR, "config_benchmark_scoreboard.csv")

def canonical_config_path():
    """Data-driven canonical config chosen by the benchmark (s07f) — the canonical
    reduction/clustering is a SUPPORT RESULT of the cross-method comparison, not a
    hand-picked reference."""
    return os.path.join(OUTPUT_DIR, "canonical_config.json")

def nuisance_control_path():
    """Per-cluster nuisance confound analysis (s11b)."""
    return os.path.join(OUTPUT_DIR, "cluster_nuisance_control.parquet")

def location_weighted_path():
    """Per-cluster frame- vs location-weighted robustness metrics (s11c)."""
    return os.path.join(OUTPUT_DIR, "cluster_location_weighted.parquet")

# "Location" unit for the frame-vs-location robustness check (s11c): collapse
# co-located near-duplicate frames. Matches the bidirectional model's burst keys —
# pano_id for tiled-pano sources, a LOC_GRID_M grid cell for street sequences.
LOC_GRID_M = 50.0
LOC_STREET_SOURCES = ("mapillary_sequence",)


def get_canonical_config():
    """Return the benchmark-selected canonical config dict, or None if s07f has
    not run yet. Downstream provenance checks compare REF_* against this."""
    import json
    p = canonical_config_path()
    if os.path.exists(p):
        try:
            return json.load(open(p))
        except Exception:
            return None
    return None


# Nuisance variables (capture-side confounds, NOT landscape). A visual cluster
# that is really "one camera / one source / UGC" is an artifact, not a signature.
# s11b scores per-cluster enrichment + AMI(cluster, nuisance) for these.
NUISANCE_FIELDS = ["source", "source_dataset", "image_type", "is_ugc", "suffix"]
# Coarse spatial cell (metres) for the spatially-matched null (s13): controls for
# the spatial autocorrelation of geodata (nearby points trivially share geodata).
SPATIAL_NULL_CELL_M = 10_000.0


# --- Cross-variant discovery (for cross-backbone consensus / benchmarking) --
def all_variant_output_dirs():
    """Return existing per-variant output dirs (7b -> outputs, vith16plus -> ...).

    Cross-backbone analyses align labelings by global_index across these dirs.
    Only dirs that exist on disk are returned.
    """
    candidates = {
        "7b": os.path.join(BASE_DIR, "outputs"),
        "vith16plus": os.path.join(BASE_DIR, "outputs_vith16plus"),
        "vjepa2": os.path.join(BASE_DIR, "outputs_vjepa2"),
    }
    return {v: d for v, d in candidates.items() if os.path.isdir(d)}


def reference_matches(pca_dim, k, graph, res, seed):
    """True iff the given config equals the canonical reference (REF_*).

    Used to assert that a pre-registered criteria file points at the SAME
    clustering the pipeline actually validates (audit item 1 — provenance)."""
    return (int(pca_dim) == int(REF_PCA) and int(k) == int(REF_K)
            and str(graph) == str(REF_GRAPH) and float(res) == float(REF_RES)
            and int(seed) == int(REF_SEED))


# ---------------------------------------------------------------------------
# Utility: get selected PCA dimension (reads from file, defaults to 256)
# ---------------------------------------------------------------------------
def get_selected_pca_dim():
    """Read the selected PCA dimension from the selection file, or return default."""
    path = pca_selected_dim_path()
    if os.path.exists(path):
        with open(path, 'r') as f:
            return int(f.read().strip())
    return PCA_DEFAULT_DIM


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
def setup_logging(name, log_file=None):
    """Configure logging for a pipeline step. Logs go to LANDSCAPE_LOG_DIR if set
    (the test suite points this at a tmp dir so tests never pollute the production
    step logs), else BASE_DIR."""
    if log_file is None:
        log_dir = os.environ.get("LANDSCAPE_LOG_DIR", BASE_DIR)
        os.makedirs(log_dir, exist_ok=True)
        log_file = os.path.join(log_dir, f"{name}.log")

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    # Avoid duplicate handlers on re-import
    if not logger.handlers:
        fmt = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s')
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        logger.addHandler(sh)

        fh = logging.FileHandler(log_file)
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


# ---------------------------------------------------------------------------
# Utility: load memmap with shape metadata
# ---------------------------------------------------------------------------
def load_memmap(mmap_path, shape_path, dtype='float32', mode='r'):
    """Load a numpy memmap with shape read from a JSON sidecar."""
    import json
    import numpy as np
    with open(shape_path, 'r') as f:
        meta = json.load(f)
    shape = tuple(meta['shape'])
    return np.memmap(mmap_path, dtype=dtype, mode=mode, shape=shape)


def load_reduced(tag, mode='r'):
    """Load the reduced-embedding memmap for any reduction tag, using the dtype
    recorded in its shape sidecar (native=float16, pca/umap/pacmap=float32)."""
    import json
    import numpy as np
    shape_path = reduced_shape_path(tag)
    with open(shape_path, 'r') as f:
        meta = json.load(f)
    dtype = meta.get('dtype', 'float32')
    return np.memmap(reduced_embeddings_path(tag), dtype=dtype, mode=mode,
                     shape=tuple(meta['shape']))
