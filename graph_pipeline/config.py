"""
Graph-Based Embedding Analysis Pipeline — Shared Configuration
===============================================================
Central configuration for all pipeline steps. Import this module
from any step script to get paths, parameters, and logging setup.

v2 GENERATION MECHANICS (2026-07-16, WSF_READINESS WP2)
-------------------------------------------------------
* REDUCTION_TAG guard (B2): under a `*_v2` variant `active_reduction_tag()`
  RAISES when env REDUCTION_TAG is unset instead of silently defaulting to the
  demoted pca{selected} baseline. Every v2 invocation (drivers included) must
  export REDUCTION_TAG=native{EMBEDDING_DIM} explicitly.
* Per-MILESTONE output isolation (B3): env V2_MILESTONE=M1|M2|M3 suffixes the
  variant OUTPUT_DIR (outputs_v2_7b -> outputs_v2_7b_M1, ...). The v2 campaign
  runs an M1 -> M2 -> M3 ladder where M2 swaps the fov72 embeddings at the SAME
  N, same tag, same filenames — every existence-based checkpoint in s05–s10 and
  the rigor/WS1 families would silently reuse M1 state, and merge-by-key files
  (graph_stats.csv, cluster_labels_leiden.parquet) would mix milestones in one
  file. Milestone dirs make cross-milestone reuse structurally impossible.
  Unset = the plain per-variant dir; setting it for a non-v2 variant raises.
  all_variant_output_dirs() applies the same suffix, so cross-backbone analyses
  under a milestone only ever see same-milestone peers.
* v2 nuisance registration (B17): NUISANCE_FIELDS gains camera_type /
  crop_version / license / fov_binned under `*_v2` (see the block below; the
  fov->fov_binned recipe is pinned here via FOV_BIN_EDGES/bin_fov()).
* LOC_STREET_SOURCES includes the v2 expansion source (B14) so s11c never
  collapses the ~6.6M pano_id-less expansion frames into one "location".
* PRUNE_ALWAYS is True for `*_v2` (pre-registered uniform Jaccard>=0.08 prune
  across every k — see the graph-parameters block; v1 keeps legacy behavior).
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
    # ----- Dataset-v2 rebuild variant space (see v2/PROGRAM_SPEC.md) ---------
    # The v2 variants isolate the Dataset-v2 rebuild (corrected crops, fresh
    # 3-backbone re-extraction) from the canonical v1 artifacts. The v2 trio is
    # 7b_v2 | aim_v2 | vjepa2_v2 — three DIFFERENT SSL paradigms (D17). 7b_v2
    # and vjepa2_v2 mirror their v1 base variant exactly except for the OUTPUT
    # dir and the .pt input dir; aim_v2 is v2-only (it has no v1 counterpart,
    # and vith16plus has no v2 counterpart — see the aim_v2 block below).
    # The pt_dirs are the Phase-3 extractor OUTPUT dirs (fresh per-variant .pt
    # sets over the corrected + expansion tars); they do not exist yet — Phase 3
    # creates and pins them (v2/REVISION_PLAN.md Phase 3). NOTE: v2 manifests
    # are built by build_corrected_manifest.py, NOT s01 (audit V2-28).
    # Canonical variants ("7b"/"vith16plus"/"vjepa2") must NEVER be pointed at
    # v2 data, and v2 variants must never write into the canonical output dirs.
    # SINGLE-GENERATION (review C16): the *_v2 variants live in the v2 row space
    # only. ALL cross-variant machinery is generation-scoped — the F8 alignment
    # map (cross_variant_alignment.parquet, built by
    # scripts/one_off/build_cross_variant_rowmap.py) maps between the v1 corpora
    # ONLY and must never be applied to *_v2 rows; cross-variant analysis among
    # the v2 backbones requires its OWN v2 rowmap built over the v2 manifests
    # (none exists yet). all_variant_output_dirs() below enforces the same
    # scoping (a *_v2 run sees only v2 output dirs). Never mix v1 and v2
    # variants in one cross-backbone analysis.
    "7b_v2": {
        "pt_dir": "/home/jubooz/landscape_signatures/training_data_v2_7b",
        "out_subdir": "outputs_v2_7b",
        "embedding_dim": 4096,
    },
    # AIM-7B (apple/aim-7B, AIMv1) — the v2 THIRD BACKBONE, REPLACING
    # vith16plus (user decision 2026-07-15: v2/DECISIONS_2026-07-15.md D17,
    # which reverses D10; amendment v2/PREREG_AMENDMENTS.md #3). The v1
    # "vith16plus" variant above is UNTOUCHED — v1 canonical artifacts keep
    # working; there is simply no vith16plus_v2.
    #
    # Why: AIM is autoregressive PURE-PIXEL SSL (causal ViT predicting
    # raster-order normalized patch pixels) — a THIRD distinct paradigm next
    # to DINOv3 self-distillation (7b_v2) and V-JEPA2 masked-latent
    # prediction (vjepa2_v2). Representation-generality across three SSL
    # objectives is a far stronger claim than across two DINOv3 sizes + JEPA;
    # vith16plus was only a within-DINOv3-family scale control.
    #
    # REGISTERED EXTRACTION PROTOCOL (pinned by the user; do not vary):
    #   * Framing is IDENTICAL across backbones — the same corrected 518
    #     crop. Only the model's input resize differs: AIM runs at its
    #     NATIVE 224px (patch-14 -> 256 tokens), NOT the 518 crop. AIM was
    #     trained/benchmarked at 224 (84.0% frozen attentive probe), and
    #     interpolating positional embeddings to 518 on a CAUSAL model is
    #     off-distribution. Precedent: vjepa2 already runs at its native
    #     384px, not 518.
    #   * Readout = patch-token MEAN-POOL (AIM has NO CLS token), then
    #     L2-norm. Pooling is fixed for the whole study.
    #   * Tag = native<width>, width read from the loaded checkpoint.
    #
    # embedding_dim: PINNED 2026-07-15 = 4096, READ FROM THE LOADED CHECKPOINT
    # by the aim-setup lane (never from memory or a paper table, per
    # v2/PEER_BACKBONE.md): the width is
    # preprocessor.patchifier.proj.weight.shape[0] of
    # aim_7b_5bimgs_attnprobe_backbone.pth. Forensic record:
    # v2/aim_lane/aim_contract_report.json ("ckpt_trunk_width": 4096; patch 14,
    # 32 blocks, 6,445,404,160 params, no CLS token, 256 tokens @224).
    #
    # TAG COLLISION IS NOW ACTUAL, NOT HYPOTHETICAL: 4096 == 7b's width, so
    # AIM's registered "native<width>" tag is the SAME STRING as DINOv3-7B's
    # ("native4096") while the SPACES are unrelated (autoregressive-pixel @224
    # vs self-distillation @518). It never collides on disk — tags are scoped
    # by variant OUTPUT_DIR (aim_v2 -> outputs_v2_aim) — only in cross-backbone
    # REPORTS. Disambiguate by VARIANT, never by tag: write
    # "aim_v2/native4096" vs "7b_v2/native4096" in any cross-backbone table.
    "aim_v2": {
        "pt_dir": "/home/jubooz/landscape_signatures/training_data_v2_aim",
        "out_subdir": "outputs_v2_aim",
        "embedding_dim": 4096,  # verified from the checkpoint 2026-07-15; NOT from a paper
    },
    "vjepa2_v2": {
        "pt_dir": "/home/jubooz/landscape_signatures/training_data_v2_vjepa2",
        "out_subdir": "outputs_v2_vjepa2",
        "embedding_dim": 1664,
    },
    # ViT-L/16 (dinov3_vitl16, the DINO.txt-aligned distilled model) — the FOURTH
    # BACKBONE (user 2026-09-06 ~21:30, completeness pass): the DINO-pair partner
    # of the environment-axes frame and the patch-stream model, now put through
    # the same apparatus as the trio (dictionary + cross-model match, variety
    # field + zone tree; geometry battery + confirm chain at low priority).
    # Rows are BY 7B ROW: the CLS gather (outputs_v2_vitl/cls_gather, sample keys
    # verified per shard) is keyed by the 7B manifest row, so the manifest is the
    # 7B manifest verbatim and every image-level sidecar is inherited 1:1.
    # No .pt shards exist (pt_dir unused): embeddings_normed.mmap is written by
    # scripts/one_off/build_vitl_variant.py (L2 of the raw CLS gather).
    # NOT in all_variant_output_dirs() (the trio's cross-backbone steps are
    # complete and their alignment table has no vitl column yet); the match and
    # the zone-partner steps name the pair explicitly.
    "vitl_v2": {
        "pt_dir": "/home/jubooz/landscape_signatures/training_data_v2_vitl_UNUSED",
        "out_subdir": "outputs_v2_vitl",
        "embedding_dim": 1024,
    },
    # Isolated-signal recomputation (user 2026-09-24 03:50; v2/isolated_signal_recomputation_prereg.md):
    # frame vectors rebuilt from the converged ViT-L region dictionary by 7B row —
    # capture-removed (primary), full reconstruction and landscape-only (controls).
    # Written by scripts/one_off/isolated_signal_reconstruction.py; no .pt shards.
    # NOT in all_variant_output_dirs() (never a cross-backbone peer of the trio).
    "vitl_iso_v2": {"pt_dir": "/home/jubooz/landscape_signatures/training_data_v2_vitl_UNUSED", "out_subdir": "outputs_v2_vitl_iso", "embedding_dim": 1024},
    "vitl_rec_v2": {"pt_dir": "/home/jubooz/landscape_signatures/training_data_v2_vitl_UNUSED", "out_subdir": "outputs_v2_vitl_rec", "embedding_dim": 1024},
    "vitl_lo_v2": {"pt_dir": "/home/jubooz/landscape_signatures/training_data_v2_vitl_UNUSED", "out_subdir": "outputs_v2_vitl_lo", "embedding_dim": 1024},
    # Tunnel-evidence atoms excluded from the capture/mixed-removed ViT-L arm.
    # Separate output generation: old iso PCA, geometry and regions cannot be reused.
    "vitl_tunnel_v2": {"pt_dir": "/home/jubooz/landscape_signatures/training_data_v2_vitl_UNUSED", "out_subdir": "outputs_v2_vitl_tunnel", "embedding_dim": 1024},
    # Dense eligible-image geometry population, preserving original 7B rows in
    # original_row.npy. This is separate from the all-row ViT-L region arm.
    "vitl_content_v2": {"pt_dir": "/home/jubooz/landscape_signatures/training_data_v2_vitl_UNUSED", "out_subdir": "outputs_v2_vitl_content_geometry", "embedding_dim": 1024},
    # Region-first exterior sensitivity: dense eligible rows with exact original-row map.
    # This is a provisional axis/geometry population, not a certified clean-exterior corpus.
    "vitl_regionfirst_v2": {"pt_dir": "/home/jubooz/landscape_signatures/training_data_v2_vitl_UNUSED", "out_subdir": "outputs_v2_vitl_regionfirst_geometry", "embedding_dim": 1024},
    # All region atoms retained under the same provisional part bits. Sensitivity only.
    "vitl_regionfirst_allatom_v2": {"pt_dir": "/home/jubooz/landscape_signatures/training_data_v2_vitl_UNUSED", "out_subdir": "outputs_v2_vitl_regionfirst_all_atom_geometry", "embedding_dim": 1024},
    "vitl_exterior_v1_v2": {"pt_dir": "/home/jubooz/landscape_signatures/training_data_v2_vitl_UNUSED", "out_subdir": "outputs_v2_vitl_exterior_v1_geometry", "embedding_dim": 1024},
    "vitl_maskaware_regionmean_v2": {"pt_dir": "/home/jubooz/landscape_signatures/training_data_v2_vitl_UNUSED", "out_subdir": "outputs_v2_vitl_maskaware_regionmean_geometry", "embedding_dim": 127},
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
if _VC.get("embedding_dim") is None:
    # A variant whose trunk width is still PENDING. Refuse to run rather than
    # guess: EMBEDDING_DIM sets the s02 memmap shape, and a wrong width there
    # reinterprets every row without raising anything (the silent-corruption
    # class this project has been bitten by — see results_1_audit.md F8).
    # (No variant is pending today — aim_v2, the last one, was pinned to the
    # checkpoint-verified 4096 on 2026-07-15. This guard stands for the next.)
    raise ValueError(
        f"LANDSCAPE_VARIANT={VARIANT!r} has no pinned embedding_dim (PLACEHOLDER). "
        f"This backbone's trunk width must be READ FROM THE LOADED CHECKPOINT by its "
        f"setup lane and then pinned as a LITERAL in graph_pipeline/config.py — never "
        f"taken from memory, a paper table, or an env var (an env-overridable width "
        f"reintroduces exactly the silent-corruption risk this guard exists to stop).")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PT_DIR = _VC["pt_dir"]
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, _VC["out_subdir"])

# --- Per-MILESTONE output isolation (v2 M-ladder; WSF_READINESS B3) ----------
# See the module docstring. V2_MILESTONE=M1|M2|M3 suffixes OUTPUT_DIR so the
# fov90->fov72 swap (same N, same tag, same filenames) can never silently reuse
# a previous milestone's checkpoints or mix milestones inside merge-by-key
# files. FAIL-LOUD contract: any misuse raises at import.
V2_MILESTONE = os.environ.get("V2_MILESTONE", "").strip()
if V2_MILESTONE:
    if not VARIANT.endswith("_v2"):
        raise ValueError(
            f"V2_MILESTONE={V2_MILESTONE!r} is set but LANDSCAPE_VARIANT={VARIANT!r} "
            f"is not a *_v2 variant. The milestone ladder (M1/M2/M3) exists only for "
            f"the v2 generation — unset V2_MILESTONE or select a v2 variant. Refusing "
            f"to suffix a canonical v1 output dir.")
    if V2_MILESTONE not in ("M1", "M2", "M3"):
        raise ValueError(
            f"V2_MILESTONE={V2_MILESTONE!r} invalid; expected M1, M2 or M3 "
            f"(the registered milestone ladder — v2/STAGING.md).")
    # M1 is CANONICAL-UNSUFFIXED (the orchestrator's convention): V2_MILESTONE=M1
    # normalizes to the plain outputs_v2_* dir so a manual `V2_MILESTONE=M1` export
    # and the driver's unsuffixed M1 converge on ONE directory (VERIFY-2 (d)3
    # footgun: two disjoint "M1" dirs). Only M2/M3 get a suffix.
    if V2_MILESTONE != "M1":
        OUTPUT_DIR = f"{OUTPUT_DIR}_{V2_MILESTONE}"

def milestone_suffix() -> str:
    """The OUTPUT_DIR milestone suffix in effect ('' for v1, unset, or M1;
    '_M2'/'_M3' otherwise). Consumers that build variant dirs OUTSIDE config
    (interp_common, the rowmap builder) MUST append this to every v2 out_subdir
    so cross-variant reads/writes stay milestone-scoped (VERIFY-2 (d)1/(d)2)."""
    return "" if V2_MILESTONE in ("", "M1") else f"_{V2_MILESTONE}"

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
# v2 trim (2026-07-16): the DR-baseline question ("no DR promoted; native is
# canonical") was settled in v1 and is NOT re-litigated on v2 — only the pca256
# anchor is needed (s07l within-model ceilings, s07f benchmark, criteria yaml).
# Fitting 128/512 at 13.8M x 3 variants is pure cost with no consumer.
if VARIANT.endswith("_v2"):
    PCA_DIMS = [256]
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
# methodologically consistent comparison across k. v2: PRE-REGISTERED
# PRUNE_ALWAYS=True (WSF_READINESS §2 core; amendment draft in
# v2/PREREG_AMENDMENTS_DRAFTS.md) — at N2≈13.8M the reference k=100 graph
# crosses PRUNE_EDGE_THRESHOLD while k=50 does not, so the legacy memory-driven
# rule would prune the REFERENCE clustering and confound the k axis. v1
# variants keep the legacy default (False) so existing results are unaffected.
# Whichever is used is logged per run for provenance.
PRUNE_JACCARD_MIN = 0.08
PRUNE_EDGE_THRESHOLD = 800_000_000    # prune graphs above this many upper-tri edges
PRUNE_ALWAYS = VARIANT.endswith("_v2")  # v2: uniform prune (registered); v1: legacy

# --- GPU Leiden VRAM guard (2026-07-17, ~17M-row scale audit) -------------
# The cuGraph path's device peak is ~28-36 B per post-prune undirected edge:
# the cuDF edge frame (src i32 + dst i32 + weight f32 = 12 B/edge) is alive
# CONCURRENTLY with the renumbered internal graph (~16-24 B/edge working set)
# during from_cudf_edgelist. Empirical anchor: v1 7.2M x k=100 native4096
# (580M edges, unpruned) ran fine on the 32 GB card (peak <= ~21 GB). At
# N~17M x k=200 the Jaccard>=0.08-pruned graph is ~1.32B edges => 37-47 GB
# peak => guaranteed rmm managed-memory oversubscription (the documented
# cuGraph worker-wedge mode). Guard, GPU path ONLY (CPU/igraph is host-RAM
# bound and unaffected):
#   1. if the post-prune upper-tri edge count exceeds GPU_LEIDEN_MAX_EDGES,
#      raise the Jaccard floor to GPU_PRUNE_JACCARD_ESCALATED (logged loudly
#      + recorded in the run's .meta.json as prune_jaccard_escalated);
#   2. if STILL above budget, fall back gracefully to the CPU igraph path
#      for that graph (standard prune rule, no escalated floor on CPU).
# 900M edges ~= 25-32 GB peak at 28-36 B/edge — the most the 32 GB card can
# take without UVM thrash. Both knobs are env-overridable for smaller cards.
# Defaults are calibrated so NO v1-scale graph (max 580M post-prune edges at
# 7.2M rows) ever triggers the guard -> v1 GPU behavior is byte-identical.
GPU_LEIDEN_MAX_EDGES = int(os.environ.get("GPU_LEIDEN_MAX_EDGES", 900_000_000))
GPU_PRUNE_JACCARD_ESCALATED = float(
    os.environ.get("GPU_PRUNE_JACCARD_ESCALATED", 0.12))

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
if (VARIANT == 'vitl_maskaware_regionmean_v2'
        and str(os.environ.get('REDUCTION_TAG', '')).endswith('_atomtoken_exact')):
    # The masked 8x8 sparse-atom token instrument exact-reranks its candidates to 50
    # exact neighbors. Every '*_atomtoken_exact' tag (pooled native127 shortlist, or the
    # audited sketch family, 2026-09-25) uses that direct-token graph; the pooled
    # native127 tag itself keeps k=100.
    REF_K = 50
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

    v2 GUARD (WSF_READINESS B2): under a `*_v2` variant an unset REDUCTION_TAG
    RAISES instead of defaulting — a driver that forgets the export would
    otherwise run the ENTIRE canonical s04->s10 grid on the demoted pca256
    baseline, silently. NOTE this fires at import time in modules that compute
    the tag at module level (leiden_parallel.ACTIVE_TAG) — that early, loud
    failure is intended.
    """
    t = os.environ.get("REDUCTION_TAG")
    if t:
        return t
    if VARIANT.endswith("_v2"):
        raise RuntimeError(
            f"REDUCTION_TAG is unset under LANDSCAPE_VARIANT={VARIANT!r}. The v2 "
            f"canonical grid clusters the RAW native tag; a silent default would "
            f"run everything on the demoted PCA baseline (WSF_READINESS B2). "
            f"Export REDUCTION_TAG=native{EMBEDDING_DIM} explicitly on EVERY v2 "
            f"invocation (drivers included — the s09 GPU-MST subprocess inherits "
            f"the environment).")
    return f"pca{get_selected_pca_dim()}"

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

def graded_concordance_profiles_path():
    """Per-community continuous clustering-concordance profile (s07j)."""
    return os.path.join(OUTPUT_DIR, "graded_concordance_profiles.parquet")

def graded_concordance_curves_path():
    """Community- and row-weighted threshold curves for the s07j profile."""
    return os.path.join(OUTPUT_DIR, "graded_concordance_curves.parquet")

def graded_concordance_source_methods_path():
    """Per-method/per-community nuisance-stratified co-association (s07j)."""
    return os.path.join(OUTPUT_DIR, "graded_concordance_source_methods.parquet")

def graded_concordance_summary_path():
    return os.path.join(OUTPUT_DIR, "graded_concordance_summary.json")

def graded_concordance_report_path():
    return os.path.join(OUTPUT_DIR, "graded_concordance_report.md")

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
# v2 (WSF_READINESS B14): the M3 expansion rows (source="mapillary_expansion",
# emitted by build_corrected_manifest.py) are single street-level frames with NO
# pano_id — if they took the pano branch, fillna("")+factorize would map ~6.6M
# rows to ONE location id, destroying location_count/redundancy/coherence. They
# must always take the grid-cell branch.
LOC_GRID_M = 50.0
LOC_STREET_SOURCES = ("mapillary_sequence", "mapillary_expansion")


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
# v2 registered nuisance additions (WSF_READINESS B17; draft amendment logged in
# v2/PREREG_AMENDMENTS_DRAFTS.md — s24's factor list is registered): camera_type
# (fisheye amendment #6), crop_version (D16 {0,2} provenance), license, and fov
# BINNED to a categorical (`fov_binned`, recipe pinned below) before enrichment.
# v2-conditional so v1 s11b outputs are byte-identical. Under `*_v2`, s11b must
# HARD-FAIL on any missing registered column (WP4) — never silently skip.
V2_EXTRA_NUISANCE_FIELDS = ["camera_type", "crop_version", "license", "fov_binned"]
if VARIANT.endswith("_v2"):
    NUISANCE_FIELDS = NUISANCE_FIELDS + V2_EXTRA_NUISANCE_FIELDS

# fov (degrees, continuous manifest column) -> `fov_binned` categorical: the
# SINGLE pinned recipe for every consumer (s11b nuisance battery, s24 factors,
# seq-residual clause reporting). Edges bracket the v2 emission modes: apple
# below-horizon-capped crops (median 38.95deg, mean 45.41, max 66.5 — measured,
# amendment #8), the fov72 (M2) and fov90 (M1) reprojected variants, and the
# variable native seq/expansion frames. NaN / out-of-range -> FOV_MISSING_LABEL
# (the hard-contract "missing" bucket stays index 0 downstream via data.py).
FOV_BIN_EDGES = (0.0, 45.0, 60.0, 80.0, 100.0, 180.0)
FOV_BIN_LABELS = ("fov_0_45", "fov_45_60", "fov_60_80", "fov_80_100", "fov_100_180")
FOV_MISSING_LABEL = "missing"


def bin_fov(values):
    """Vectorized fov(deg) -> fov_binned labels per FOV_BIN_EDGES (right-open
    bins, last bin closed). NaN / out-of-range -> FOV_MISSING_LABEL. Returns an
    object ndarray of strings — the pinned recipe; do not re-implement."""
    import numpy as np
    v = np.asarray(values, dtype=np.float64)
    out = np.full(v.shape, FOV_MISSING_LABEL, dtype=object)
    ok = np.isfinite(v) & (v >= FOV_BIN_EDGES[0]) & (v <= FOV_BIN_EDGES[-1])
    if ok.any():
        idx = np.digitize(v[ok], FOV_BIN_EDGES[1:-1], right=False)
        idx = np.clip(idx, 0, len(FOV_BIN_LABELS) - 1)
        out[ok] = np.asarray(FOV_BIN_LABELS, dtype=object)[idx]
    return out
# Coarse spatial cell (metres) for the spatially-matched null (s13): controls for
# the spatial autocorrelation of geodata (nearby points trivially share geodata).
SPATIAL_NULL_CELL_M = 10_000.0


# --- Cross-variant discovery (for cross-backbone consensus / benchmarking) --
def all_variant_output_dirs():
    """Return existing per-variant output dirs (7b -> outputs, vith16plus -> ...).

    Cross-backbone analyses align labelings by global_index across these dirs.
    Only dirs that exist on disk are returned. GENERATION-SCOPED: v1 and v2
    corpora have different row spaces, so a v1 run sees only the canonical
    dirs and a *_v2 run sees only the v2 dirs — they must never be mixed in
    one cross-backbone analysis (see v2/PROGRAM_SPEC.md).
    """
    if VARIANT.endswith("_v2"):
        # MILESTONE-SCOPED (B3): under V2_MILESTONE the peer dirs carry the same
        # suffix, so a milestone run can never cross-compare against another
        # milestone's (same-N, same-tag) outputs.
        _sfx = f"_{V2_MILESTONE}" if V2_MILESTONE else ""
        candidates = {
            "7b_v2": os.path.join(BASE_DIR, f"outputs_v2_7b{_sfx}"),
            "aim_v2": os.path.join(BASE_DIR, f"outputs_v2_aim{_sfx}"),
            "vjepa2_v2": os.path.join(BASE_DIR, f"outputs_v2_vjepa2{_sfx}"),
            # fourth backbone (2026-09-09, geometry battery): s07l/s07m/s07n resolve
            # variant dirs through this map. Cross-backbone iterators (s07e/s07h)
            # therefore see a fourth dir once it exists — it carries the substrate,
            # kNN, HDBSCAN and (after p3) the reference Leiden labels.
            "vitl_v2": os.path.join(BASE_DIR, f"outputs_v2_vitl{_sfx}"),
        }
    else:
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
# Content fingerprints for checkpoint safety (audit V2-07, decision D16)
# ---------------------------------------------------------------------------
def pt_set_fingerprint(pt_input):
    """STAT-based fingerprint of a step's INPUT file set (audit V2-07 / D16).

    sha1 hex over the sorted list of (basename, size, mtime_ns) of the input
    files. `pt_input` is either a directory (its *.pt files are globbed) or an
    iterable of file paths (any files — s03/s04 pass the s02 mmap + its shape
    sidecar). Fingerprint INPUTS only: merely reading a file never changes its
    size/mtime, so a normal same-data resume can never trip a mismatch.

    HONEST SEMANTICS (review C14): this is a *stat* fingerprint, NOT a content
    hash. Relocating/re-copying byte-identical data (plain cp, rsync without
    -a/-p, cross-volume moves) refreshes mtime and therefore CHANGES the
    fingerprint — a false "inputs changed" that forces a deliberate rebuild.
    That conservatism is intended (a spurious rebuild beats a silently-corrupt
    resume); preserve mtimes (cp -p / rsync -a) when relocating inputs to keep
    checkpoints valid. Conversely, an mtime-and-size-preserving content swap
    is NOT detected.

    An EMPTY input set (missing directory, no .pt files, empty path list) is a
    ValueError (review C15): hashing the empty list yields a "valid"-looking
    fingerprint, so an unmounted/renamed input volume would be misdiagnosed as
    "the data changed" with destructive rebuild advice — refuse to compare
    instead.
    """
    import glob as _glob
    import hashlib
    if isinstance(pt_input, (str, os.PathLike)):
        d = str(pt_input)
        if not os.path.isdir(d):
            raise ValueError(
                f"pt_set_fingerprint: {d!r} is not a directory — inputs "
                f"missing/unmounted/renamed? Refusing to fingerprint an unavailable "
                f"input set (pass a directory of .pt files or an iterable of paths).")
        # exclude patch sidecars — they are not shards of the embedding set being
        # fingerprinted (glob-pollution class, 2026-08-02)
        paths = [p for p in _glob.glob(os.path.join(d, "*.pt"))
                 if not p.endswith((".patch16x256.pt", ".patchfull256.pt"))]
    else:
        paths = [str(p) for p in pt_input]
    if not paths:
        raise ValueError(
            "pt_set_fingerprint: EMPTY input set (no files resolved) — inputs "
            "missing/unmounted? Refusing to hash an empty list: comparing it "
            "against a recorded fingerprint would misreport 'data changed' and "
            "advise deleting valid artifacts. Mount/restore the input data and "
            "re-run.")
    entries = []
    for p in paths:
        st = os.stat(p)
        entries.append((os.path.basename(p), st.st_size, st.st_mtime_ns))
    entries.sort()
    h = hashlib.sha1()
    for name, size, mtime_ns in entries:
        h.update(f"{name}\t{size}\t{mtime_ns}\n".encode())
    return h.hexdigest()


def check_input_fingerprint(recorded, current, artifact_desc, log=None,
                            rebuild_hint=""):
    """Enforce the D16 checkpoint rule: LEGACY (no fingerprint recorded) =
    warn-and-proceed (v1 artifacts keep working); RECORDED-but-MISMATCHED =
    raise (the inputs changed under a stale checkpoint — resuming would
    silently corrupt outputs, audit V2-07)."""
    emit = log.warning if log is not None else print
    if not recorded:
        emit(f"[FINGERPRINT] {artifact_desc}: legacy checkpoint (no input "
             f"fingerprint recorded) — proceeding; current inputs {current[:12]}")
        return
    if recorded != current:
        raise RuntimeError(
            f"[FINGERPRINT] {artifact_desc}: recorded input fingerprint "
            f"{recorded[:12]} != current {current[:12]} — the input file set's "
            f"stat fingerprint (name/size/mtime) changed since this checkpoint was "
            f"written: either the data itself changed, or it was relocated/re-copied "
            f"without preserving mtimes (cp -p / rsync -a). If the data truly changed, "
            f"resuming would corrupt outputs: delete the stale artifact(s)"
            f"{' (' + rebuild_hint + ')' if rebuild_hint else ''} and re-run to "
            f"rebuild. If it was only relocated with identical content, restore the "
            f"original mtimes (or knowingly rebuild).")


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
