#!/usr/bin/env python
"""corpus_pass: the attention lane's single-read corpus pass. BUILT 2026-09-21 and REGISTERED 2026-09-22; NOT queued
or launched. The registered instruments are v2/attention_graph_pass_prereg.md and
v2/attention_spatial_index_prereg.md. The corpus run remains hard-gated behind the scene caption backfill, MoGe-3
t1369/refine-1 re-certification and pin, a real/GPU smoke, explicit placement and a separate launch arm.

Rulings followed (v2/DECISIONS.md section 1, all 2026-09-21): 15:32 the frozen backbone's own attention, not the SAE atoms;
17:51 "remove sam"; 18:52 the spatial index ("mostly right"); 19:24 MoGe-3 the only depth model; 19:35 the same settings
everywhere; 20:46 MoGe-3 corpus setting (1369 tokens, refine 0 historically, corrected to refine 1 on 2026-09-22,
pending its held re-certification) and ONE read per photo; 20:51 the x1.25 band
(24-37.5 m) confirmed, the run comes after the backfill; 20:56 / 20:58 store DINO.txt node vectors and score words as the
FINAL AUTOMATIC STAGE of the same driver (bare + templated, vocabulary sha1 stamped, readers refuse a mismatch);
21:16 the word stage may rank an OPEN vocabulary (the largest it can rank; DINO.txt has no text decoder); 21:37 MoGe-3's
33x33 depth + normal grid is kept; 21:42 each node keeps its MoGe-3 metric distance plus a tier from the DIODE profile
(FOV known: metric <= 45 m, rough 45-100 m, order only beyond; FOV guessed: metric <= 30 m, rough 30-100 m; no depth
apart), and Mapillary sequence / expansion frames take their FOV from their own lens estimate (the tar's meta.json).
Review 2026-09-21 ~22:40 (CPU only): corpus-scale runs need ATTN_PASS_GO=1, stores on NTFS need ATTN_ALLOW_NTFS=1, a
failed shard is never written or marked done and does not stop the others, a shard is done only when the pass holds
exactly the frames the certified stream decoded, gate-only arrays are dropped per frame (memory), MoGe-3 runs under
torch's default precision flags on the card, the word stage resumes per shard and refuses an incomplete store.
23:13 (user, verbatim "1. Full, we will find/make space 2. Don't filter 3. Yes to all defaults"): (1) FULL layout: the
aligned AND the raw vector of every part (the 8 finest parts) of every layer for EVERY frame, the kept MoGe-3 grid and the
word files; the store is not yet placed, so every output family has its own root (below); (2) the open vocabulary is not
filtered (rankings for analysis only, never published); (3a) split_solver lanczos; (3b) CSLS hubness correction; (3c)
open vocabulary bare terms only, the measured vocabulary bare + channel-B templated; (3d) surface orientation measured
against gravity. The 2026-09-22 correction uses recorded Apple rig gravity for same-capture metadata, MoGe-3's
per-photo estimate when reliable otherwise, then camera axes as a flagged fallback. The registered CPU-pilot amendment
keeps layers 6/12/18/24 and depth 3/eight parts, derives fragmentation geometry from labels, retains node log-depth
MAD/IQR and attention-head dispersion, and adds neither a depth-4/16-part nor PQ-insurance store.

Output families, each with its own root (placement is not part of the instrument: not in CFG, not in its sha1):
  graph    the anchor (--out): store/<stem>.agraph (graph + spatial index + attention + camera + node distances),
           store/<stem>.rows.json (written LAST; every family file's name, size and sha1), claims/, gates/,
           placement.json. ext4 only.
  raw      <stem>.vraw       raw backbone vectors, every part x layer, int8 + fp16 scale      ext4 | NTFS* | exFAT**
  aligned  <stem>.valigned   DINO.txt aligned vectors, same layout                          ext4 | NTFS* | exFAT**
  grid     <stem>.grid       MoGe-3 33x33 depth, valid share, normals                       ext4 | NTFS* | exFAT**
  words    <stem>.words      word rankings (record in the file's header) + words_meta.json   ext4 | NTFS* | exFAT**
  sample   <stem>.agraph_sample  the fit-sample row list (the word reference is built from it)  ext4 only
  * NTFS only with ATTN_ALLOW_NTFS=1; ** exFAT only with ATTN_ALLOW_EXFAT=1 (one large file per shard; a folder may
  never reach 5,000 files, F27). Roots come from --root-<family> or the anchor's placement.json, never from the
  environment; a run whose roots differ from the store's placement.json is refused.

Per photo, one decode feeds (a) the certified DINO.txt model (DINOv3 ViT-L/16 LVD-1689M + its 2-block text-alignment
head, dinotxt_bridge._model) with attention hooks at layers 6/12/18/24, and (b) MoGe-3 ViT-L at the adopted setting.
Per layer, separately (no layer reuses another layer's parts): the patch graph of that layer's own final-norm tokens
(cosine clipped at 0), nested two-way normalised cuts at the mean of the Fiedler vector (TokenCut's rule) to depth 3 with
every split's cut cost and eigenvalue kept; part->part attention (keys renormalised over patches; CLS + registers removed,
the removed shares kept); CLS->part attention per head; per node the precision-free spatial index (angles, three-way
distance zone at 30 m with the confirmed x1.25 band and the x1.5 / x2.0 shares beside it, occlusion layer, surface
orientation against gravity, ground-geometry call); per touching pair the sign-only relations; node vectors (DINO.txt
aligned; raw backbone) of every part as int8 + fp16 scale. Words: stored node vectors ranked against two sha-stamped
vocabulary families (the measured caption vocabulary, bare + channel-B templated; the open vocabulary, bare, unfiltered),
CSLS hubness-corrected, with a matched node null and a random-dictionary null; stored for the configured node set (all
frames: depths 1-2; fit sample: depths 1-3); any other node set is rescored later from the stored aligned vectors by the
same stage (`ondemand`). A ranking, never a name. The pass selects, thresholds and names nothing beyond the ruled bands.

Subcommands (env /media/jubooz/DISK_2/conda_envs/attention_pass; CPU unless a GPU run is armed by the driver):
  battery                  synthetic known-answer battery -> marker; every other stage refuses without a valid marker
  vocab-open               build the open vocabulary (source files copied, each sha1-stamped; size and rules recorded)
  textvec                  text-vector caches per vocabulary family and form (sha-stamped; truncation identity self-check)
  smoke                    the 8 quick-look photos end to end (gates, store, words, verify, timings) -> corpus_pass_smoke/
  run --shard-range a:b    the per-shard pass (claims, resume, identity gates, atomic writes, rows.json last)
  words                    the final automatic stage over a store (both families, both nulls, sha stamps)
  ondemand                 the same word stage for another node set (e.g. depths 1-3 on every frame) into its own
                           folder, compared node by node with the stored words
  verify                   structure + sha checks over a store (every family file); exit 3 = RESCORE NEEDED
  placement                per-drive check of a proposed placement: projected bytes per family vs free space minus
                           the keep-free margins (the driver runs it before anything is written)
  bench                    timings for the projection: eigh vs lanczos cuts (1 thread), word-stage throughput
  project                  projected corpus wall-clock / cores / storage per family + a placement proposal
Driver (NOT launched): scripts/one_off/_run_attention_corpus_pass.sh (its header holds the future gated launch line).
"""
import argparse
import glob
import hashlib
import io
import itertools
import json
import math
import os
import struct
import sys
import threading
import time

# ------------------------------------------------------------------------------------------------ environment first
# torch.hub must reuse the verified dino.txt weight copies in ~/.cache/torch (env_pass/ENV_NOTES.md), and
# depth_reliability sets TORCH_HOME to DISK_2 when unset, so pin it BEFORE any import that could touch it.
os.environ.setdefault("TORCH_HOME", "/home/jubooz/.cache/torch")
_C = "/media/jubooz/DISK_2/depth_metric_cache"
for _k, _v in (("HF_HOME", "/media/jubooz/DISK_2/hf_cache"), ("HF_HUB_OFFLINE", "1"), ("TMPDIR", "/media/jubooz/DISK_2/tmp"),
               ("TRITON_CACHE_DIR", f"{_C}/triton"), ("TORCHINDUCTOR_CACHE_DIR", f"{_C}/inductor"),
               ("FLEX_GEMM_AUTOTUNE_CACHE_PATH", f"{_C}/flex_gemm/autotune_cache.json")):
    os.environ.setdefault(_k, _v)
os.environ["DR_VARIANT"] = "t1369_r1"          # the registered MoGe-3 setting (refine-1, certified 2026-09-27 23:45, cfg sha 68bf00a3); read by depth_reliability at import

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
GP = os.path.dirname(HERE)
R = os.path.dirname(GP)
sys.path.insert(0, HERE)
sys.path.insert(0, GP)
sys.path.insert(0, os.path.join(R, "scripts", "archive_ingestion"))
VITL_OUT = os.path.join(GP, "outputs_v2_vitl")
QL = os.path.join(VITL_OUT, "attention_lane", "quicklook")
DR_R0 = os.path.join(VITL_OUT, "attention_lane", "depth_reliability_t1369_r1", "ours")   # the certified refine-1 run (name kept for the gate code)
SMOKE_OUT = os.path.join(VITL_OUT, "attention_lane", "corpus_pass_smoke")
OPEN_VOCAB_DIR = os.path.join(VITL_OUT, "attention_lane", "open_vocabulary")
CACHE = "/media/jubooz/DISK_2/attention_pass_cache"                 # ext4; weight-sha cache + text-vector caches
TEXTVEC_DIR = os.path.join(CACHE, "textvec")
BATTERY_DIR = os.path.join(GP, "outputs_synthetic", "attention_corpus_pass_battery")
MARKER = os.path.join(BATTERY_DIR, "ATTN_CORPUS_PASS_BATTERY_CERTIFIED.marker")
RUN_MANIFEST_STREAM = os.path.join(VITL_OUT, "run_manifest.json")
STREAM_INDEX = os.path.join(VITL_OUT, "patch_stream_index.json")
MANIFEST = os.path.join(VITL_OUT, "manifest.parquet")
FIT_SAMPLE_UIDS = os.path.join(R, "training_data_v2_7b", "patch_fit_sample_uids_2026-09-02.txt")
MEASURED_DIR = os.path.join(VITL_OUT, "region_terms")
IO_PROJECTION = os.path.join(HERE, "io_bench", "projection.json")
HUB_CKPT = os.path.join(os.environ["TORCH_HOME"], "hub", "checkpoints")
SNAP_GLOB = "/media/jubooz/DISK_2/hf_cache/hub/models--PIA-SPACE-LAB--*/snapshots/*"
TIMM_LEMMAS = "/home/jubooz/anaconda3/envs/baukultur_vpr/lib/python3.11/site-packages/timm/data/_info/imagenet_synset_to_lemma.txt"
DICT_WORDS = "/usr/share/dict/american-english"
PASS_ENV = "/media/jubooz/DISK_2/conda_envs/attention_pass"

# ================================================================================================ the pinned config
# Every registered choice is a field here; the sha1 of this dict goes into every output, so a changed choice can never
# be mixed with outputs made under another.
CFG = {
    "contract": "attention-graph-pass-v1",
    # REGISTERED 2026-09-22 after the CPU design pilots. These fields make the negative decisions (no depth-4 / 16-part
    # store and no PQ insurance store) part of the output identity too, rather than leaving them implicit in absent code.
    "cpu_pilot_amendment": {
        "registered": "2026-09-22",
        "evidence_root": "outputs_v2_vitl/attention_lane/pilots",
        "layers": [6, 12, 18, 24],
        "stored_split_depth": 3,
        "fragmentation": "derive 4- and 8-connected piece count, largest-piece share and geometry from stored labels",
        "node_logdepth_dispersion": ["mad_sigma", "iqr"],
        "part_attention_head_dispersion": "population standard deviation over 16 heads",
        "depth4_16part_store": False,
        "pq_insurance_store": False,
    },
    # registered layers (1-indexed; block index = layer - 1)
    "layers": [6, 12, 18, 24],
    # open choice 3: split depth (at most 2**depth parts per layer); a group under min_split_patches is not split
    "split_depth": 3,
    "min_split_patches": 8,
    "affinity": "W = max(cos, 0) of the layer's final-norm patch tokens (Deep Spectral Methods), fp64, diagonal kept",
    "split_rule": "2nd eigenvector of the normalised Laplacian (Fiedler, D^-1/2 scaled), split at its mean (TokenCut)",
    # open choice 4: where / how the splits are solved. 'eigh' = the quick look's exact dense method (quicklook.py:173);
    # 'lanczos' = ARPACK eigsh on D^-1/2 W D^-1/2 (bench: identical parts on 32/32 real layer graphs, ~4x cheaper).
    # SETTLED 2026-09-21 23:13 (3a): lanczos
    "split_solver": "lanczos",
    # attention
    "attention": {"recompute": "softmax(q k^T * scale) after RoPE from the block's own qkv (quicklook.hook)",
                  "hook_check": "first batch of every shard: recomputed A @ V vs the fused output, rel err",
                  "pp_heads": "mean",
                  "pp_head_dispersion": "population_std",  # registered CPU-pilot amendment: one 8x8 fp16 matrix
                  "keys_removed": "CLS + 4 registers; rows renormalised over the 1,089 patches; removed shares kept",
                  "recompute_precision": "fp32, tf32 disabled during the recompute"},
    # vectors
    "vectors": {"aligned": "mean of the DINO.txt head's 1,024-d patch outputs over the node's patches",
                "raw": "mean of the backbone's final-norm 1,024-d patch tokens (the head's input) over the node's patches",
                "quant": "int8 per-vector max-abs, fp16 scale (the stream's certified format)",
                # open choice 1 SETTLED 2026-09-21 23:13 (1): FULL. Aligned AND raw for every part (the 2**depth finest
                # parts) of every layer, for every frame. Parents = count-weighted means of children (exact up to int8)
                "layout": "full", "stored_depth": 3, "families": ["aligned", "raw"],
                "insurance_store": "none (registered after the CPU VPR pilot: neither depth-4/16-part nor PQ64)"},
    # where the store goes is NOT part of the instrument: every output family has its own root (FAMILIES below),
    # recorded in the anchor's placement.json and in each shard's rows.json, outside this config's sha1
    # MoGe-3: the registered t1369_r1 config of depth_reliability.py (its sha1 is checked at start); open choice 5 = batch
    "moge": {"variant": "t1369_r1", "adopted_cfg_sha1": "68bf00a3165521a4c8bca54cb33eafdbdc594ee6", "batch_size": 1,
             "fov": "the crop's HFOV where the frame's FOV is known ('given'), else None (MoGe-3's own estimate). Known = "
                    "the manifest FOV (apple, google, both Mapillary panorama sources), else for Mapillary sequence / "
                    "expansion frames the per-frame lens estimate in the tar's own meta.json (fov_h_deg of the stored, "
                    "undistorted image; lens_status estimated or imputed; DECISIONS 2026-09-21 21:42), read in the same "
                    "single pass over the tar",
             "gpu_flags": "torch defaults around every MoGe-3 call (matmul tf32 off, float32 matmul precision "
                          "'highest', cudnn tf32 on), as the reliability test ran; the tower's tf32 is not inherited",
             "cpu_note": "MoGe's fp16 path cannot run on CPU (conv_stack.py:170); CPU checks call it in fp32"},
    # the MoGe-3 33x33 grid is KEPT (DECISIONS 2026-09-21 21:37 (1), adopted): cell depth (median of MoGe-valid pixels,
    # inf when < 50 % of the cell is valid) fp16, the cell's valid share uint8 (x255), the cell's mean normal int8 (x127)
    "keep_moge_grid": True,
    # per node: MoGe-3 metric distance (the node's median z-depth, raw, no bias correction) plus its tier (DECISIONS
    # 2026-09-21 21:42, approved). Tier edges are inclusive at the upper end; no depth (sky / < 50 % valid) its own tier.
    # The DIODE outdoor profile at t1369_r1 (cell level, by TRUE distance) is pinned beside it as the error band table.
    "metric_tiers": {
        "codes": {"0": "no node", "1": "metric", "2": "rough", "3": "order only", "4": "no depth (sky / < 50 % valid)"},
        "fov_known": {"metric_max_m": 45.0, "rough_max_m": 100.0},
        "fov_guessed": {"metric_max_m": 30.0, "rough_max_m": 100.0},
        "diode_profile": {
            "source": "outputs_v2_vitl/attention_lane/depth_reliability_t1369_r1/public/summary.json runs.*.cell",
            "source_sha1": "10230d5ab02efbe3f8ef6fbf7d293a8d6f5a9c84",
            "bins_m": ["0-10", "10-20", "20-24", "24-30", "30-37.5", "37.5-45", "45-100", "100-300", ">300"],
            "given": {"median_abs_rel": [0.2225, 0.0925, 0.0925, 0.1025, 0.1275, 0.1575, 0.1875, 0.3675, None],
                      "delta1": [0.5449, 0.8163, 0.8475, 0.8048, 0.7398, 0.6678, 0.5577, 0.1499, 0.0],
                      "median_ln_ratio": [0.1975, 0.0475, -0.0025, -0.0075, -0.0925, -0.1575, -0.1775, -0.4625, None]},
            "est": {"median_abs_rel": [0.1475, 0.1225, 0.1175, 0.1275, 0.2075, 0.2175, 0.2275, 0.3775, None],
                    "delta1": [0.6715, 0.7345, 0.7398, 0.6997, 0.491, 0.4147, 0.4145, 0.1335, 0.0],
                    "median_ln_ratio": [0.0025, -0.0525, -0.0725, -0.1025, -0.2075, -0.2375, -0.2375, -0.4775, None]},
            "note": "binned by TRUE distance on DIODE; looked up at the node's predicted distance, so a band, not a "
                    "correction"}},
    # spatial index (the reliability test's EVAL_CFG rules; asserted equal at import so they cannot drift)
    "spatial": {"boundary_m": 30.0, "band_factors": [1.25, 1.5, 2.0], "band_default": 1.25,
                "cell_rule": "median of MoGe-valid pixels when >= 50 % of the cell is valid, else no depth",
                "node_depth": "median of the node's MoGe-valid pixels; < 50 % valid = no depth",
                "node_depth_dispersion": ("over the node's MoGe-valid pixels when the node has depth: log-depth "
                                          "MAD sigma = 1.4826 * median absolute deviation and log-depth IQR; fp16"),
                "fragmentation": ("no duplicate store: 4- and 8-connected piece geometry is derived exactly at read "
                                  "time from the stored 33x33 labels"),
                "gravity_policy": ("Apple resolve=metadata + pano_orientation: recorded rig gravity mapped into the "
                                   "stored face; otherwise MoGe-3 up when reliable; otherwise flagged camera axes. "
                                   "Apple map passed two-fold tar-held-out validation on 479 faces"),
                "ground_up_deg": 30, "camera_height_m_assumed": {"google": 2.5, "apple": 2.5, "mapillary_pano": 2.0,
                                                                 "mapillary_pano_ch": 2.0},
                # SETTLED 2026-09-21 23:13 (3d): against GRAVITY from MoGe-3's per-photo up estimate
                "orientation": "dominant normal component per valid pixel in the gravity frame: up u = MoGe-3's "
                               "per-photo up estimate, towards t = the camera's backward direction (0,0,-1) with its "
                               "u component removed, sideways s = u x t; classes sideways |n.s|, up n.u, down -n.u, "
                               "towards n.t; a node's class holds > 50 % of its valid pixels, else mixed. When the "
                               "estimate is unreliable: camera axes (sideways |x|, up -y, down +y, towards -z), the "
                               "frame's gravity flag cleared (cam_flags 8, node flags 16)",
                "up_estimate": {"rule": "depth_reliability.moge_horizon's rule: mean MoGe-3 normal of the valid "
                                        "pixels below the crop's centre row within cone_deg of camera up; unreliable "
                                        "when fewer than min_px qualify; averaged in float64 (the reliability test's "
                                        "float32 sum drifts up to ~0.05 deg); the camera record's horizon row, pitch, "
                                        "roll and height come from this same estimate by the reliability test's "
                                        "formulas",
                                "cone_deg": 30, "min_px": 1000,
                                "note": "the estimate exists only for cameras within ~30 deg of level; there flat "
                                        "ground is 'up' on camera axes too, so gravity changes the class of sloped "
                                        "and tilted surfaces, not of flat ground (battery section 4b)"},
                "occlusion": "layer 0 with no touching neighbour in front, else 1 + max layer of neighbours in front",
                "boundary": "'occludes' when > 50 % of the finite boundary cell pairs differ by more than the band "
                            "factor, else 'touching'; undetermined with no finite pair"},
    # open choice 8: identity-gate tolerances
    "gates": {"stream_cos_median": 0.999, "stream_cos_min": 0.995, "gate_n_frames": 2048, "hook_rel_err": 1e-4,
              "moge_zone_agree": 0.99, "moge_ln_ratio_median": 0.002},
    "precision": {"vitl_gpu": "tf32 (the stream's registered precision)", "vitl_cpu": "fp32 highest",
                  "moge_gpu": "fp16 autocast (adopted)", "moge_cpu": "fp32 (fp16 impossible on CPU)"},
    # words: the final automatic stage (20:56 / 20:58 / 21:16)
    "words": {"top_k": 10,
              # SETTLED 2026-09-21 23:13 (3c): the open vocabulary bare only; the measured one bare + channel-B templated
              "families": {"measured": {"forms": ["bare", "templated"]},
                           "open": {"forms": ["bare"]}},
              # 2026-09-24 all-corpus discovery correction: words are stored at every registered depth for every
              # frame. The 200k fit sample remains only the CSLS/null reference; it never limits semantic discovery.
              "node_depths_all_frames": [1, 2, 3], "node_depths_fit_sample": [1, 2, 3],
              # SETTLED 2026-09-21 23:13 (3b): 'csls' = standard CSLS, 2 cos(x,t) - r_x - r_t (r_t: mean of the term's
              # csls_k nearest reference nodes; r_x: mean of the node's csls_k nearest terms of the same vocabulary),
              # on modality-centred vectors (channel-B Amendment 2). 'zscore' = per-term mean / sd over the reference
              "hubness": "csls",
              "csls_k": 10,
              "strata": "layer x depth x size band (node patch count); finest level with >= min_ref reference nodes",
              "size_band_edges": [0, 17, 34, 68, 136, 272, 545, 1090],
              "min_ref": 500, "n_ref_max": 20000,
              "reference": "nodes of fit-sample frames (all depths)",
              "node_null": {"kind": "gaussian_cov", "n": 1000,
                            "rule": "random directions with the reference nodes' mean and covariance, each rescaled to "
                                    "the norm of a random reference node; scored identically; p at rank r = share of "
                                    "null nodes whose rank-r score >= the real one"},
              "vocab_null": {"n": 10000,
                             "rule": "a random dictionary with the family's text mean and covariance; share of its "
                                     "words scoring >= the kept word on the same node"},
              "seed": 20260921, "node_chunk": 256},
    "text": {"method": "encode_text -> patch half [1024:] -> L2 -> mean over templates -> L2 (dinotxt_bridge.embed_texts); "
                       "bare = the single template '{0}'; context cut after the end token (causal text tower, argmax "
                       "pooling: exact in real arithmetic; checked numerically before every build)",
             "truncation_check_cos_min": 0.99999, "batch": 256},
    "open_vocab": {"sources": {
        "dinotxt_bpe_whole_words": "every entry of the DINO.txt tokenizer (bpe_simple_vocab_16e6) that ends a word, "
                                   "decodes to letters only and encodes back to itself as ONE token",
        "scowl_wamerican": "/usr/share/dict/american-english (Debian wamerican 2020.12.07-2, SCOWL)",
        "wordnet_imagenet21k_lemmas": "WordNet 3.0 noun-synset lemmas of ImageNet-21k (timm 1.0.27 "
                                      "imagenet_synset_to_lemma.txt), multi-word phrases kept"},
        "normalise": "the tokenizer's own cleaning (ftfy + html unescape + whitespace) and lower case; duplicates merged",
        "drop": ["possessives ending in 's (dictionary inflections)", "entries without a letter"],
        # SETTLED 2026-09-21 23:13 (2): no content filter; offensive entries of the source lists stay. Rankings for
        # analysis only, never published (the website freeze and the public-copy rules stand)
        "content_filter": "none",
        "wordnet_via_nltk": "not available offline (no nltk_data anywhere on this machine); the ImageNet-21k lemma list "
                            "is the WordNet source that is"},
}
NREG, NPRE, G, NP, CROP, D = 4, 5, 33, 33 * 33, 518, 1024
DEPTH = CFG["split_depth"]
NSLOT, NSPLIT, NNODE = 2 ** DEPTH, 2 ** DEPTH - 1, 2 ** (DEPTH + 1) - 2
PAIRS = [(d, a, b) for d in range(1, DEPTH + 1) for a, b in itertools.combinations(range(2 ** d), 2)]
PAIR_INDEX = {k: i for i, k in enumerate(PAIRS)}
KS = CFG["spatial"]["band_factors"]
B_M = CFG["spatial"]["boundary_m"]
SOURCES = ["apple", "commons", "flickr", "google", "mapillary_expansion", "mapillary_pano", "mapillary_pano_ch",
           "mapillary_sequence", "unknown"]
LEVEL_SOURCES = ("google", "apple", "mapillary_pano", "mapillary_pano_ch")
UID_SEP = "::"
EDGES = np.round(np.arange(G + 1) * CROP / G).astype(int)
CELL_OF_PX = (np.searchsorted(EDGES, np.arange(CROP), side="right") - 1).astype(np.int64)
PIX_CELL = (CELL_OF_PX[:, None] * G + CELL_OF_PX[None, :]).ravel()          # (518*518,) cell index of each pixel
NODE_FIELDS = ["flags", "zone_calls", "k1.25_near", "k1.25_boundary", "k1.25_far", "no_depth", "k1.5_near", "k1.5_far",
               "k2.0_near", "k2.0_far", "occl_k1.25", "occl_k1.5", "occl_k2.0", "or_sideways", "or_up", "or_down",
               "or_towards", "or_class", "elev_med", "elev_min", "elev_max", "ground"]
NODE_NB = len(NODE_FIELDS)
CAMERA_FIELDS = ["fov_given_deg", "fov_moge_deg", "fx_n", "fy_n", "cx_n", "cy_n", "horizon_row_moge", "pitch_down_deg",
                 "roll_deg", "cam_height_m_moge",
                 # the gravity frame (23:13 (3d)): MoGe-3's up estimate in camera axes (NaN when unreliable), its angle
                 # from camera up, and the mean resultant length of the normals it averages (1 = all agree)
                 "up_x", "up_y", "up_z", "up_angle_from_camera_up_deg", "up_resultant",
                 # actual orientation-frame up (recorded Apple rig where available, else the MoGe estimate)
                 "gravity_up_x", "gravity_up_y", "gravity_up_z"]
CAM_FLAG = {"fov_known": 1, "level": 2, "horizon_found": 4, "orientation_gravity": 8, "gravity_recorded": 16}
NODE_FLAG = {"exists": 1, "has_depth": 2, "level": 4, "fov_known": 8, "orientation_gravity": 16,
             "gravity_recorded": 32}
GRAVITY_SOURCES = {0: "camera axes (no reliable gravity)", 1: "MoGe-3 estimated up", 2: "Apple recorded rig pitch/roll"}
FOV_SOURCES = {0: "none (MoGe-3 estimates it)", 1: "manifest", 2: "Mapillary lens estimate (estimated)",
               3: "Mapillary lens estimate (imputed)"}
TIER = {"none": 0, "metric": 1, "rough": 2, "order": 3, "no_depth": 4}
N_CORPUS, N_FIT_SAMPLE, N_SHARDS = 16_576_564, 200_000, 2_028

# ------------------------------------------------------------------------------------------------ output families
# One packed file per shard per family (rows.json and the claims live with the graph family, the anchor). 'large' =
# the family's folder holds only one large file per shard (+ at most one global json), so it may go on NTFS with
# ATTN_ALLOW_NTFS=1 (DISK_1: large files only) and on exFAT with ATTN_ALLOW_EXFAT=1 (never enabled by this code).
FAMILIES = {
    "graph": {"ext": ".agraph", "large": False, "ntfs_ok": False, "exfat_ok": False, "files_per_shard": 2},
    "raw": {"ext": ".vraw", "large": True, "ntfs_ok": True, "exfat_ok": True, "files_per_shard": 1},
    "aligned": {"ext": ".valigned", "large": True, "ntfs_ok": True, "exfat_ok": True, "files_per_shard": 1},
    "grid": {"ext": ".grid", "large": True, "ntfs_ok": True, "exfat_ok": True, "files_per_shard": 1},
    "words": {"ext": ".words", "large": True, "ntfs_ok": True, "exfat_ok": True, "files_per_shard": 1},
    "sample": {"ext": ".agraph_sample", "large": False, "ntfs_ok": False, "exfat_ok": False, "files_per_shard": 1},
}
SHARD_FAMILIES = ("raw", "aligned", "grid", "sample")        # written by the pass beside the graph file
MAX_FILES_PER_DIR = 5000                                     # F27: exFAT keeps a folder as an unindexed list
EXT_FS, NTFS_FS, EXFAT_FS = ("ext4", "ext3", "xfs", "btrfs"), ("ntfs", "ntfs3"), ("exfat",)
# keep-free margins per mount (pipeline session 2026-09-21 ~22:50); any other mount keeps DEFAULT_KEEP_FREE_GIB
KEEP_FREE_GIB = {"/": 80, "/media/jubooz/DISK_2": 40, "/media/jubooz/EXTERNAL_4": 20}
DEFAULT_KEEP_FREE_GIB = 10


def cfg_sha1(c=None):
    return hashlib.sha1(json.dumps(CFG if c is None else c, sort_keys=True, separators=(",", ":"),
                                   default=str).encode()).hexdigest()


def code_sha1():
    return hashlib.sha1(open(os.path.abspath(__file__), "rb").read()).hexdigest()


def log(*a):
    print(f"[attn-pass {time.strftime('%m-%d %H:%M:%S')}]", *a, flush=True)


def jdump(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    os.replace(tmp, path)


def sha1_file(p, bufsize=1 << 24):
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(bufsize), b""):
            h.update(b)
    return h.hexdigest()


def vocab_sha1(terms):
    """The project's vocabulary identity (s37_region_terms.vocab_sha / s38b_channel_b.vocab_sha1): sha1 of the ORDERED
    term list joined by newlines. Every text matrix and word file carries it; readers refuse a mismatch (audit F17)."""
    return hashlib.sha1("\n".join(str(t) for t in terms).encode()).hexdigest()


def rss_gb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 2 ** 20
    return 0.0


def rss_watchdog(cap_gb):
    def loop():
        while True:
            if rss_gb() > cap_gb:
                sys.stderr.write(f"[attn-pass] RSS {rss_gb():.1f} GB > cap {cap_gb} GB -> abort\n")
                sys.stderr.flush()
                os._exit(99)
            time.sleep(0.2)
    threading.Thread(target=loop, daemon=True).start()


# ================================================================================================ packed container
# One file per shard, deterministic bytes (no timestamps; sorted names; 64-byte alignment), memory-mappable per array.
MAGIC = b"AGRAPH01"


def _pad64(n):
    return (n + 63) // 64 * 64


def write_packed(path, arrays, meta=None):
    names = sorted(arrays)
    arrs = {n: np.ascontiguousarray(arrays[n]) for n in names}
    hdr = {"arrays": [], "meta": meta or {}}
    off = 0
    for n in names:
        a = arrs[n]
        hdr["arrays"].append({"name": n, "dtype": a.dtype.str, "shape": list(a.shape), "offset": off})
        off += _pad64(a.nbytes)
    hb = json.dumps(hdr, sort_keys=True, separators=(",", ":"), default=str).encode()
    head = _pad64(16 + len(hb))
    tmp = path + ".tmp"
    h, size = hashlib.sha1(), 0
    with open(tmp, "wb") as f:
        parts = [MAGIC + struct.pack("<Q", len(hb)) + hb + b"\0" * (head - 16 - len(hb))]
        for n in names:
            parts += [memoryview(arrs[n].reshape(-1).view(np.uint8)) if arrs[n].nbytes else b"",
                      b"\0" * (_pad64(arrs[n].nbytes) - arrs[n].nbytes)]
        for part in parts:
            if len(part):
                f.write(part)
                h.update(part)
                size += len(part)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return h.hexdigest(), size            # the sha1 and size of exactly the bytes written (= sha1_file(path))


def read_packed_meta(path):
    """Only the header's meta (no arrays): the word files keep their resume record there."""
    with open(path, "rb") as f:
        if f.read(8) != MAGIC:
            raise ValueError(f"not a packed attention-graph file: {path}")
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))["meta"]


def read_packed(path, mmap=True):
    with open(path, "rb") as f:
        if f.read(8) != MAGIC:
            raise ValueError(f"not a packed attention-graph file: {path}")
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    head = _pad64(16 + n)
    out = {}
    for e in hdr["arrays"]:
        dt, shp = np.dtype(e["dtype"]), tuple(e["shape"])
        cnt = int(np.prod(shp)) if shp else 1
        if mmap and cnt:
            out[e["name"]] = np.memmap(path, dtype=dt, mode="r", offset=head + e["offset"], shape=shp)
        else:
            with open(path, "rb") as f:
                f.seek(head + e["offset"])
                out[e["name"]] = np.frombuffer(f.read(cnt * dt.itemsize), dtype=dt).reshape(shp).copy()
    return out, hdr["meta"]


# ================================================================================================ pure operators: graph
def fiedler(Ws, solver):
    """2nd eigenvector of the normalised Laplacian of Ws, D^-1/2-scaled, sign fixed (largest |entry| positive), and its
    eigenvalue. 'eigh' = quicklook.graph_maps.fiedler exactly; 'lanczos' = the same vector by ARPACK."""
    d = Ws.sum(1)
    Dh = 1.0 / np.sqrt(d)
    if solver == "eigh":
        from scipy import linalg
        Lm = np.eye(len(d)) - Dh[:, None] * Ws * Dh[None, :]
        vals, vecs = linalg.eigh(Lm, subset_by_index=[0, 1])
        u, lam = vecs[:, 1] * Dh, float(vals[1])
    elif solver == "lanczos":
        from scipy.sparse.linalg import eigsh
        S = Dh[:, None] * Ws * Dh[None, :]
        v0 = np.sqrt(d) / np.linalg.norm(np.sqrt(d)) + 1e-3 * np.cos(np.arange(len(d)))
        vals, vecs = eigsh(S, k=2, which="LA", tol=1e-8, v0=v0)
        j = int(np.argsort(vals)[0])
        u, lam = vecs[:, j] * Dh, float(1.0 - vals[j])
    else:
        raise ValueError(solver)
    if u[np.argmax(np.abs(u))] < 0:
        u = -u
    return u, lam


def affinity(pt):
    Fn = np.asarray(pt, np.float64)
    Fn = Fn / np.linalg.norm(Fn, axis=1, keepdims=True)
    return np.clip(Fn @ Fn.T, 0, None)


def nested_cuts(W, depth=DEPTH, min_n=None, solver=None):
    """quicklook.graph_maps' recursion (quicklook.py:184-196) with every split's normalised-cut cost and eigenvalue kept.
    Returns slot (n,) uint8 in 0..2**depth-1: the depth-`depth` descendant index; a group that stops early (fewer than
    min_n patches) takes its LEFTMOST depth-`depth` descendant slot, so parents stay exact unions of slots (quicklook
    wrote the stopping depth's own index there, which collides across depths). ncut / lam are (2**depth - 1,) in heap
    order of the node being split (root 0, then 1-2, 3-6); NaN = no split."""
    min_n = CFG["min_split_patches"] if min_n is None else min_n
    solver = CFG["split_solver"] if solver is None else solver
    n = len(W)
    slot = np.zeros(n, np.uint8)
    ncut = np.full(2 ** depth - 1, np.nan)
    lam = np.full(2 ** depth - 1, np.nan)
    stack = [(np.arange(n), 0, 0)]
    while stack:
        idx, d, g = stack.pop()
        if d == depth or len(idx) < min_n:
            slot[idx] = g << (depth - d)
            continue
        Ws = W[np.ix_(idx, idx)]
        u, l2 = fiedler(Ws, solver)
        side = u > u.mean()
        h = 2 ** d - 1 + g
        lam[h] = l2
        a, b = np.nonzero(~side)[0], np.nonzero(side)[0]
        if len(a) and len(b):
            cut = Ws[np.ix_(a, b)].sum()
            deg = Ws.sum(1)
            ncut[h] = float(cut / deg[a].sum() + cut / deg[b].sum())
        stack.append((idx[~side], d + 1, 2 * g))
        stack.append((idx[side], d + 1, 2 * g + 1))
    return slot, ncut, lam


def pack_labels(slots_by_layer):
    """(L, 1089) uint8 slots -> (1089,) uint16, 3 bits per layer (layer i in bits 3i..3i+2)."""
    out = np.zeros(slots_by_layer.shape[1], np.uint16)
    for i, s in enumerate(slots_by_layer):
        out |= (s.astype(np.uint16) & 7) << (3 * i)
    return out


def unpack_labels(packed, n_layers):
    p = np.asarray(packed).astype(np.uint16)
    return np.stack([((p >> (3 * i)) & 7).astype(np.uint8) for i in range(n_layers)], axis=-2)


def node_of_slot(slot, d):
    return np.asarray(slot) >> (DEPTH - d)


def heap(d, j):
    return 2 ** d - 1 + j


def slot_onehot(slot):
    M = np.zeros((len(slot), NSLOT), np.float64)
    M[np.arange(len(slot)), slot] = 1.0
    return M


def children_to_parents(v_slot, n_slot):
    """Slot quantities (…, 8, X) with counts (…, 8) -> dict depth -> ((…, 2**d, X) count-weighted means, counts)."""
    out = {DEPTH: (v_slot, n_slot)}
    v, n = v_slot, n_slot.astype(np.float64)
    for d in range(DEPTH - 1, 0, -1):
        n2 = n[..., 0::2] + n[..., 1::2]
        w = np.where(n2 > 0, n2, 1.0)
        v = (v[..., 0::2, :] * n[..., 0::2, None] + v[..., 1::2, :] * n[..., 1::2, None]) / w[..., None]
        n = n2
        out[d] = (v, n)
    return out


# ================================================================================================ pure operators: attention
def attention_from_qk(q, k, scale):
    """q, k (H, N, dh) after RoPE -> A (H, N, N) = softmax(q k^T * scale), fp32 (tf32 disabled by the caller on GPU)."""
    import torch
    return torch.softmax((q.float() @ k.float().transpose(-1, -2)) * scale, dim=-1)


def pool_attention(A, slot):
    """A (H, 1094, 1094) torch (rows = queries). slot (1089,) uint8. Returns numpy:
    pp (H, 8, 8): part a -> part b = mean over a's patches of their attention on b's patches, keys renormalised over the
    1,089 patches (CLS + registers removed); cls (H, 8): CLS -> part, renormalised over patches; cls_removed (H, 2): the
    CLS row's raw share on itself and on the 4 registers; slot_removed (H, 8): mean over the part's patches of the raw
    share on CLS + registers. Empty slots are zero (their count is 0)."""
    import torch
    Ap = A[:, NPRE:, :]                                        # patch queries
    rem = Ap[:, :, :NPRE].sum(-1)                              # (H, 1089) raw share on CLS + registers
    App = Ap[:, :, NPRE:] / (1.0 - rem).clamp_min(1e-12)[..., None]
    M = torch.from_numpy(slot_onehot(slot)).to(A.device, A.dtype)
    cnt = M.sum(0)
    w = torch.where(cnt > 0, cnt, torch.ones_like(cnt))
    pp = (M.T @ App @ M) / w[None, :, None]                    # (H, 8, 8)
    a = A[:, 0, :]
    cls_self, cls_reg = a[:, 0], a[:, 1:NPRE].sum(-1)
    cls = (a[:, NPRE:] / (1.0 - cls_self - cls_reg).clamp_min(1e-12)[:, None]) @ M
    slot_rem = (rem @ M) / w[None, :]
    return (pp.cpu().numpy(), cls.cpu().numpy(), torch.stack([cls_self, cls_reg], -1).cpu().numpy(),
            slot_rem.cpu().numpy(), cnt.cpu().numpy())


def pool_attention_direct(A, members):
    """Reference for the battery: the same quantities for an arbitrary node given its patch index list, computed
    straight from A (no slots, no parents)."""
    A = np.asarray(A, np.float64)
    Ap = A[:, NPRE:, :]
    rem = Ap[:, :, :NPRE].sum(-1)
    App = Ap[:, :, NPRE:] / (1.0 - rem)[..., None]
    out = {}
    for ka, ma in members.items():
        for kb, mb in members.items():
            out[("pp", ka, kb)] = App[:, ma][:, :, mb].sum(-1).mean(-1)          # (H,)
        a = A[:, 0, :]
        out[("cls", ka)] = (a[:, NPRE:] / (1 - a[:, 0] - a[:, 1:NPRE].sum(-1))[:, None])[:, ma].sum(-1)
        out[("rem", ka)] = rem[:, ma].mean(-1)
    return out


def attention_head_dispersion(pp_heads):
    """Registered part-to-part edge dispersion: population standard deviation over the 16 attention heads."""
    return np.asarray(pp_heads, np.float32).std(axis=-3, ddof=0)


def parents_attention(pp, cls, slot_rem, cnt):
    """Exact parent quantities from slot quantities + counts: rows = count-weighted mean over children, columns = sum.
    pp (H, 8, 8), cls (H, 8), slot_rem (H, 8), cnt (8,) -> dict depth -> (pp_d, cls_d, rem_d, cnt_d)."""
    out = {DEPTH: (pp, cls, slot_rem, cnt)}
    p, c, r, n = pp, cls, slot_rem, cnt.astype(np.float64)
    for d in range(DEPTH - 1, 0, -1):
        n2 = n[0::2] + n[1::2]
        w = np.where(n2 > 0, n2, 1.0)
        prow = (p[:, 0::2, :] * n[None, 0::2, None] + p[:, 1::2, :] * n[None, 1::2, None]) / w[None, :, None]
        p = prow[:, :, 0::2] + prow[:, :, 1::2]
        c = c[:, 0::2] + c[:, 1::2]
        r = (r[:, 0::2] * n[None, 0::2] + r[:, 1::2] * n[None, 1::2]) / w[None, :]
        n = n2
        out[d] = (p, c, r, n)
    return out


# ================================================================================================ pure operators: spatial
def call3(d, k):
    """The reliability test's three-way call (depth_reliability.call3): near if d < B/k, far if d > B*k (inf = far),
    boundary otherwise. 0 near, 1 boundary, 2 far."""
    d = np.asarray(d, dtype=np.float64)
    c = np.full(d.shape, 1, np.int8)
    c[d < B_M / k] = 0
    c[d > B_M * k] = 2
    return c


def pool_cells(depth, mask, normal):
    """Vectorised depth_reliability.pool33 / pool33_normal (same cell edges, same 50 % rule, np.median semantics):
    cell depth (33, 33) = median of the cell's valid pixels, inf when < 50 % valid; cell normal = renormalised mean."""
    valid = mask.ravel()
    cell = PIX_CELL
    n_px = np.bincount(cell, minlength=NP)
    n_v = np.bincount(cell[valid], minlength=NP)
    share = n_v / n_px
    dv = depth.ravel()[valid]
    order = np.lexsort((dv, cell[valid]))
    cs, ds = cell[valid][order], dv[order]
    starts = np.searchsorted(cs, np.arange(NP))
    lo = starts + (n_v - 1) // 2
    hi = starts + n_v // 2
    med = np.full(NP, np.inf)
    ok = (n_v > 0) & (share >= 0.5)
    med[ok] = (ds[lo[ok]] + ds[hi[ok]]) / 2.0
    nv = normal.reshape(-1, 3)[valid].astype(np.float64)
    s = np.stack([np.bincount(cell[valid], weights=nv[:, i], minlength=NP) for i in range(3)], -1)
    cn = np.zeros((NP, 3))
    cn[ok] = s[ok] / n_v[ok, None]
    cn[ok] /= np.linalg.norm(cn[ok], axis=1, keepdims=True) + 1e-12
    return med.reshape(G, G), share.reshape(G, G), cn.reshape(G, G, 3)


def group_stats_sorted(vals_sorted, labs_sorted, ng):
    """Groupwise median / min / max of values already sorted ascending, labels aligned. np.median semantics."""
    order = np.argsort(labs_sorted, kind="stable")          # radix sort for small ints; keeps value order
    ls, vs = labs_sorted[order], vals_sorted[order]
    starts = np.searchsorted(ls, np.arange(ng))
    ends = np.searchsorted(ls, np.arange(ng), side="right")
    n = ends - starts
    med, mn, mx = np.full(ng, np.nan), np.full(ng, np.nan), np.full(ng, np.nan)
    h = n > 0
    med[h] = (vs[starts[h] + (n[h] - 1) // 2] + vs[starts[h] + n[h] // 2]) / 2.0
    mn[h], mx[h] = vs[starts[h]], vs[ends[h] - 1]
    return med, mn, mx, n


def group_quantiles_sorted(vals_sorted, labs_sorted, ng, qs=(0.25, 0.5, 0.75)):
    """Linear quantiles by small integer group. `vals_sorted` is globally ascending, so a stable label sort leaves
    each group's values ascending. Empty groups are NaN. This matches np.quantile's default linear interpolation."""
    vals_sorted = np.asarray(vals_sorted, np.float64)
    labs_sorted = np.asarray(labs_sorted, np.int64)
    order = np.argsort(labs_sorted, kind="stable")
    ls, vs = labs_sorted[order], vals_sorted[order]
    starts = np.searchsorted(ls, np.arange(ng))
    ends = np.searchsorted(ls, np.arange(ng), side="right")
    n = ends - starts
    out = np.full((len(qs), ng), np.nan, np.float64)
    for qi, q in enumerate(qs):
        h = n > 0
        pos = (n[h] - 1) * float(q)
        lo = np.floor(pos).astype(np.int64)
        hi = np.ceil(pos).astype(np.int64)
        w = pos - lo
        out[qi, h] = vs[starts[h] + lo] * (1.0 - w) + vs[starts[h] + hi] * w
    return out, n


def fragmentation_geometry(slot, depth=DEPTH):
    """Derive node geometry from one layer's stored finest-slot labels; nothing here is stored twice.

    Returns one record per node at `depth`: cell count, centroid and box plus 4/8-connected piece count and largest
    piece share. A depth below DEPTH merges the registered nested slots exactly by right shift.
    """
    from scipy import ndimage
    if not 1 <= int(depth) <= DEPTH:
        raise ValueError(f"depth must be 1..{DEPTH}, got {depth}")
    grid = np.asarray(slot, np.uint8).reshape(G, G) >> (DEPTH - int(depth))
    ng = 2 ** int(depth)
    rows, cols = np.mgrid[0:G, 0:G]
    out = []
    for g in range(ng):
        m = grid == g
        n = int(m.sum())
        rec = {"node": g, "n_cells": n, "centroid_row": None, "centroid_col": None, "bbox": None,
               "pieces4": 0, "largest_piece_share4": None, "pieces8": 0, "largest_piece_share8": None}
        if n:
            rec.update(centroid_row=float(rows[m].mean()), centroid_col=float(cols[m].mean()),
                       bbox=[int(rows[m].min()), int(rows[m].max()), int(cols[m].min()), int(cols[m].max())])
            for conn, suffix in ((1, "4"), (2, "8")):
                lab, npc = ndimage.label(m, structure=ndimage.generate_binary_structure(2, conn))
                sizes = np.bincount(lab.ravel())[1:]
                rec[f"pieces{suffix}"] = int(npc)
                rec[f"largest_piece_share{suffix}"] = float(sizes.max() / n)
        out.append(rec)
    return out


def rel_depth_code(da, db, k):
    """depth_reliability.rel_depth as a code: 0 undetermined, 1 a in front, 2 b in front."""
    if not np.isfinite(da) and not np.isfinite(db):
        return 0
    if da * k < db:
        return 1
    if db * k < da:
        return 2
    return 0


def u8share(x):
    return np.clip(np.rint(np.asarray(x, np.float64) * 255.0), 0, 255).astype(np.uint8)


def i8deg(x):
    """degrees -> int8 two's complement in a uint8 (-128 = unknown)."""
    x = np.asarray(x, np.float64)
    v = np.where(np.isfinite(x), np.clip(np.rint(x), -127, 127), -128).astype(np.int16)
    return (v & 0xFF).astype(np.uint8)


def frame_geometry(source, fov, w, h, fov_src=None):
    """depth_reliability.cmd_geometry for one frame: the stream's crop (shortest edge -> 518, centre crop), the crop's
    principal point, focal length and HFOV where the frame's FOV is known, and level-by-construction. `fov` is the
    stored image's horizontal FOV (manifest, or a Mapillary lens estimate: fov_h_deg of the undistorted image, whose
    principal point is the frame centre, undistort_lens.py:109); fov_src is its FOV_SOURCES code (1 = manifest when a
    FOV is given without a code). Level by construction only for the rendered faces with their manifest FOV."""
    sc = CROP / min(w, h)
    w2, h2 = max(int(round(w * sc)), CROP), max(int(round(h * sc)), CROP)
    sx, dx, dy = w2 / w, (w2 - CROP) // 2, (h2 - CROP) // 2
    known = fov is not None and np.isfinite(fov)
    src_code = (1 if fov_src is None else int(fov_src)) if known else 0
    geo = {"source": source, "stored_wh": [int(w), int(h)], "cx_crop": w2 / 2 - dx, "cy_crop": h2 / 2 - dy,
           "manifest_fov_deg": float(fov) if known and src_code == 1 else None, "fov_src": src_code,
           "stored_hfov_deg": float(fov) if known else None}
    if known:
        f = (w / 2) / math.tan(math.radians(fov / 2)) * sx
        geo["f_crop_px"] = f
        geo["crop_hfov_deg"] = 2 * math.degrees(math.atan((CROP / 2) / f))
    else:
        geo["f_crop_px"] = geo["crop_hfov_deg"] = None
    geo["level_by_construction"] = bool(source in LEVEL_SOURCES and known and src_code == 1)
    return geo


def lens_fov(meta, image_type):
    """The per-frame FOV of a Mapillary sequence / expansion frame from its tar meta.json (undistort_seq.py:100-112:
    '<field>_<img1|img2>'; undistort_expansion.py:94-99: unsuffixed): (fov_h_deg, FOV_SOURCES code) when lens_status is
    'estimated' or 'imputed' (the frame was undistorted with that focal) and the FOV is a finite angle, else None."""
    if not isinstance(meta, dict):
        return None
    st = meta.get(f"lens_status_{image_type}", meta.get("lens_status"))
    fov = meta.get(f"fov_h_deg_{image_type}", meta.get("fov_h_deg"))
    if st not in ("estimated", "imputed"):
        return None
    try:
        fov = float(fov)
    except (TypeError, ValueError):
        return None
    if not (np.isfinite(fov) and 1.0 < fov < 179.0):
        return None
    return fov, (2 if st == "estimated" else 3)


APPLE_FACE = {("face0_face2", "img1"): "back", ("face0_face2", "img2"): "front",
              ("face1_face3", "img1"): "left", ("face1_face3", "img2"): "right"}
APPLE_RIG_MAP = {"front": np.array(((1, 0), (0, -1))), "back": np.array(((-1, 0), (0, 1))),
                 "left": np.array(((0, -1), (-1, 0))), "right": np.array(((0, 1), (1, 0)))}


def apple_recorded_gravity(meta, image_type):
    """Recorded Apple rig pitch/roll -> up vector in this stored face's camera axes. Returns None for donor/fallback
    metadata: only resolve=metadata is the same capture. The signed face map passed a two-fold held-out-tar check on
    479 vertical-line faces (pilots/gravity/apple_oos.json)."""
    if not isinstance(meta, dict) or meta.get("resolve") != "metadata":
        return None
    face = APPLE_FACE.get((meta.get("suffix"), image_type))
    orient = meta.get("pano_orientation")
    if face is None or not isinstance(orient, dict):
        return None
    try:
        pr = np.degrees([float(orient["pitch"]), float(orient["roll"])])
    except (KeyError, TypeError, ValueError):
        return None
    if not np.isfinite(pr).all():
        return None
    pitch, roll = APPLE_RIG_MAP[face] @ pr
    # Invert the camera-record formulas: pitch=atan2(-uz,-uy), roll=atan2(ux,-uy).
    tp, tr = math.tan(math.radians(pitch)), math.tan(math.radians(roll))
    v = 1.0 / math.sqrt(1.0 + tp * tp + tr * tr)
    up = np.array([v * tr, -v, -v * tp], np.float64)
    return {"up": up, "face": face, "pitch_down_deg": float(pitch), "roll_deg": float(roll)}


def node_tiers(dist, known):
    """Metric-distance tier per node (DECISIONS 21:42): dist = the node's median depth (inf = no depth, NaN = no node);
    known = the frame's FOV was given to MoGe-3. Upper edges inclusive."""
    t = CFG["metric_tiers"]["fov_known" if known else "fov_guessed"]
    d = np.asarray(dist, np.float64)
    out = np.full(d.shape, TIER["none"], np.uint8)
    ex = ~np.isnan(d)
    out[ex & ~np.isfinite(d)] = TIER["no_depth"]
    fin = ex & np.isfinite(d)
    out[fin & (d <= t["metric_max_m"])] = TIER["metric"]
    out[fin & (d > t["metric_max_m"]) & (d <= t["rough_max_m"])] = TIER["rough"]
    out[fin & (d > t["rough_max_m"])] = TIER["order"]
    return out


def decode_distance(dist_m, tier, fov_known):
    """Reader view of one node's metric distance: metres (raw), tier name and the DIODE error band of the bin its
    predicted distance falls in (given or estimated FOV)."""
    names = {v: k for k, v in TIER.items()}
    prof = CFG["metric_tiers"]["diode_profile"]["given" if fov_known else "est"]
    d = float(dist_m)
    out = {"metres": d if np.isfinite(d) else None, "tier": names[int(tier)]}
    if np.isfinite(d):
        b = int(np.searchsorted([10.0, 20.0, 24.0, 30.0, 37.5, 45.0, 100.0, 300.0], d, side="right"))
        out.update(diode_bin=CFG["metric_tiers"]["diode_profile"]["bins_m"][b],
                   diode_median_abs_rel=prof["median_abs_rel"][b], diode_delta1=prof["delta1"][b])
    return out


def up_estimate(run, full=False):
    """MoGe-3's per-photo up direction by the reliability test's rule (depth_reliability.moge_horizon: the mean normal
    of the valid pixels below the crop's centre row whose normal lies within cone_deg of camera up; unreliable below
    min_px), averaged in float64: the reliability test's float32 running sum over ~134,000 pixels drifts by up to
    ~0.05 deg (battery 4b). Returns (u float64 (3,) in camera axes or None when unreliable, n_px, mean resultant
    length R); full=True adds the horizon record from the same estimate with the reliability test's formulas."""
    ue = CFG["spatial"]["up_estimate"]
    nrm = run["normal"]
    rows = (np.arange(CROP) + 0.5)[:, None]
    sel = run["mask"] & (rows > CROP / 2) & (-nrm[..., 1] >= math.cos(math.radians(ue["cone_deg"])))
    n = int(sel.sum())
    if n < ue["min_px"]:
        return (None, n, float("nan"), {"n_px": n, "horizon_row": None}) if full else (None, n, float("nan"))
    m = nrm[sel].astype(np.float64).mean(0)
    nm = float(np.linalg.norm(m))
    u = m / nm
    if not full:
        return u, n, nm
    f, cy = float(run["intrinsics"][1, 1]) * CROP, float(run["intrinsics"][1, 2]) * CROP
    hz = {"n_px": n, "up_cam": u.tolist(), "pitch_down_deg": math.degrees(math.atan2(-u[2], -u[1])),
          "roll_deg": math.degrees(math.atan2(u[0], -u[1])), "horizon_row": float(cy - f * u[2] / u[1]),
          "cam_height_m": float(np.median(-(np.asarray(run["points"], np.float64)[sel] @ u)))}
    return u, n, nm, hz


def orientation_frame(u):
    """(sideways s, up u, towards t) of the gravity frame from an up direction u in camera axes: t = the camera's
    backward direction (0, 0, -1) with its u component removed, s = u x t. For u = camera up (0, -1, 0) this is exactly
    the camera axes: s = (1, 0, 0), t = (0, 0, -1)."""
    u = np.asarray(u, np.float64) / np.linalg.norm(u)
    z = np.array([0.0, 0.0, -1.0])
    t = z - (z @ u) * u
    t /= np.linalg.norm(t)
    return np.cross(u, t), u, t


def orientation_classes(nv, frame):
    """Per-pixel class 0 sideways, 1 up, 2 down, 3 towards. frame None = camera axes (the reliability test's
    expression, bit for bit); else (s, u, t) from orientation_frame."""
    if frame is None:
        return np.stack([np.abs(nv[:, 0]), -nv[:, 1], nv[:, 1], -nv[:, 2]], 1).argmax(1)
    s, u, t = (np.asarray(x, np.float64) for x in frame)
    nv = np.asarray(nv, np.float64)
    nu = nv @ u
    return np.stack([np.abs(nv @ s), nu, -nu, nv @ t], 1).argmax(1)


def spatial_frame(slots_layers, run, geo, orient="gravity"):
    """The spatial index of one frame for every layer's nodes (depths 1..DEPTH) and touching pairs.
    slots_layers (L, 1089) uint8; run = MoGe-3 outputs (depth (518,518) inf where invalid, mask, normal, points,
    intrinsics (3,3) normalised); geo = frame_geometry(). orient: 'gravity' (the pass: MoGe-3's up estimate, camera
    axes as the flagged fallback) or 'camera' (checks only: camera axes, as the reliability test's parts_attrs).
    Returns node_attr (L, 14, NODE_NB) uint8, edge_attr (L, 35, 4) uint8, camera (15,) float32, flags uint8, extra dict
    (medians for the checks, the up estimate's pixel count; not stored except as noted by cpu_stage)."""
    sp = CFG["spatial"]
    depth, mask, nrm = run["depth"], run["mask"], run["normal"]
    L = len(slots_layers)
    pd, vshare, cnorm = pool_cells(depth, mask, nrm)
    known = geo["crop_hfov_deg"] is not None
    level = geo["level_by_construction"]
    f = geo["f_crop_px"] if known else float(run["intrinsics"][0, 0]) * CROP
    cx, cy = geo["cx_crop"], geo["cy_crop"]
    valid = mask.ravel()
    dv = depth.ravel()[valid]
    o_d = np.argsort(dv, kind="stable")
    dv_s = dv[o_d]
    log_dv = np.log(dv.astype(np.float64))
    o_log = np.argsort(log_dv, kind="stable")
    log_dv_s = log_dv[o_log]
    nv = nrm.reshape(-1, 3)[valid]
    u_up, up_n, up_r, hz = up_estimate(run, full=True)          # MoGe estimate retained in the camera record
    u_recorded = geo.get("recorded_gravity_up")
    u_recorded = np.asarray(u_recorded, np.float64) if u_recorded is not None else None
    u_gravity = u_recorded if u_recorded is not None else u_up
    gravity = orient == "gravity" and u_gravity is not None
    gravity_recorded = gravity and u_recorded is not None
    gravity_src = 2 if gravity_recorded else (1 if gravity else 0)
    ocls = orientation_classes(nv, orientation_frame(u_gravity) if gravity else None)
    zc = {k: call3(dv, k) for k in KS}
    if level:
        pc = np.arange(CROP) + 0.5
        elev = np.degrees(np.arctan2(cy - pc[:, None], np.sqrt(f ** 2 + (pc[None, :] - cx) ** 2))).ravel()
        o_e = np.argsort(elev, kind="stable")
        elev_s = elev[o_e]
    # ground geometry (level sources): cells entirely below the horizon row, >= 50 % valid, normal within UP of camera up
    if level:
        vc = (EDGES[:-1] + EDGES[1:]) / 2.0
        below = (EDGES[:-1] >= cy)[:, None] & np.ones((1, G), bool)
        has_n = np.linalg.norm(cnorm, axis=-1) > 0.5
        up_ok = -cnorm[..., 1] >= math.cos(math.radians(sp["ground_up_deg"]))
        gmask = below & has_n & up_ok & np.isfinite(pd)
        h_cam = sp["camera_height_m_assumed"][geo["source"]]
        dgeom = np.where(below, h_cam * f / np.maximum(vc[:, None] - cy, 1e-6), np.nan) * np.ones((1, G))
    node_attr = np.zeros((L, NNODE, NODE_NB), np.uint8)
    edge_attr = np.zeros((L, len(PAIRS), 4), np.uint8)
    extra = {"median_depth": np.full((L, NNODE), np.nan), "ground_med": np.full((L, NNODE), np.nan),
             "logdepth_mad": np.full((L, NNODE), np.nan), "logdepth_iqr": np.full((L, NNODE), np.nan)}
    rows = np.arange(G)[:, None] * np.ones((1, G), int)
    for li in range(L):
        slot = slots_layers[li].reshape(G, G).astype(np.int64)
        for d in range(1, DEPTH + 1):
            ng = 2 ** d
            lab_c = slot >> (DEPTH - d)
            lab_px = lab_c.ravel()[PIX_CELL]
            n_px = np.bincount(lab_px, minlength=ng)
            lv = lab_px[valid]
            n_v = np.bincount(lv, minlength=ng)
            vs = np.where(n_px > 0, n_v / np.maximum(n_px, 1), 0.0)
            med, _, _, _ = group_stats_sorted(dv_s, lv[o_d], ng)
            dmed = np.where(vs >= 0.5, med, np.inf)
            lq, _ = group_quantiles_sorted(log_dv_s, lv[o_log], ng)
            lmed = lq[1]
            absdev = np.abs(log_dv - lmed[lv])
            o_ad = np.argsort(absdev, kind="stable")
            amad, _, _, _ = group_stats_sorted(absdev[o_ad], lv[o_ad], ng)
            lmad = 1.4826 * amad
            liqr = lq[2] - lq[0]
            oc = np.bincount(lv * 4 + ocls, minlength=ng * 4).reshape(ng, 4)
            osh = oc / np.maximum(n_v, 1)[:, None]
            zsh = {k: np.bincount(lv * 3 + zc[k], minlength=ng * 3).reshape(ng, 3) / np.maximum(n_px, 1)[:, None]
                   for k in KS}
            if level:
                em, emn, emx, _ = group_stats_sorted(elev_s, lab_px[o_e], ng)
            # edges at this depth: 4-neighbour cell pairs across node boundaries
            pa, pb, va, vb = [], [], [], []
            for A_, B_, dA, dB in ((lab_c[:, :-1], lab_c[:, 1:], pd[:, :-1], pd[:, 1:]),
                                   (lab_c[:-1, :], lab_c[1:, :], pd[:-1, :], pd[1:, :])):
                m = A_ != B_
                a0, b0, x0, y0 = A_[m], B_[m], dA[m], dB[m]
                sw = a0 > b0
                pa.append(np.where(sw, b0, a0)); pb.append(np.where(sw, a0, b0))
                va.append(np.where(sw, y0, x0)); vb.append(np.where(sw, x0, y0))
            pa, pb, va, vb = map(np.concatenate, (pa, pb, va, vb))
            key = pa * ng + pb
            nlen = np.bincount(key, minlength=ng * ng)
            fin = ~(~np.isfinite(va) & ~np.isfinite(vb))
            with np.errstate(invalid="ignore", divide="ignore"):
                r = np.maximum(va, vb) / np.minimum(va, vb)
            nfin = np.bincount(key[fin], minlength=ng * ng)
            jumps = {k: np.bincount(key[fin & (r > k)], minlength=ng * ng) for k in KS}
            rmin = np.array([rows[lab_c == g].min() if (lab_c == g).any() else G for g in range(ng)])
            rmax = np.array([rows[lab_c == g].max() if (lab_c == g).any() else -1 for g in range(ng)])
            # ground per node
            if level:
                gmed = np.full(ng, np.nan)
                mmed = np.full(ng, np.nan)
                for g in range(ng):
                    sel = gmask & (lab_c == g)
                    if sel.any():
                        gmed[g] = float(np.median(dgeom[sel]))
                        mmed[g] = float(np.median(pd[sel]))
            # occlusion layers per band factor over this depth's touching pairs
            rel = {}
            for a in range(ng):
                for b in range(a + 1, ng):
                    if nlen[a * ng + b] > 0:
                        rel[(a, b)] = {k: rel_depth_code(dmed[a], dmed[b], k) for k in KS}
            occl = {}
            for k in KS:
                front = {g: [] for g in range(ng)}
                for (a, b), rr in rel.items():
                    if rr[k] == 1:
                        front[b].append(a)
                    elif rr[k] == 2:
                        front[a].append(b)
                lay = {}
                for g in sorted(range(ng), key=lambda q: (dmed[q], q)):
                    lay[g] = 0 if not front[g] else 1 + max(lay[q] for q in front[g])
                occl[k] = lay
            for g in range(ng):
                ni = heap(d, g) - 1
                rec = node_attr[li, ni]
                exists = n_px[g] > 0
                flags = (NODE_FLAG["exists"] if exists else 0) | (NODE_FLAG["has_depth"] if vs[g] >= 0.5 else 0) | \
                    (NODE_FLAG["level"] if level else 0) | (NODE_FLAG["fov_known"] if known else 0) | \
                    (NODE_FLAG["orientation_gravity"] if gravity else 0) | \
                    (NODE_FLAG["gravity_recorded"] if gravity_recorded else 0)
                rec[0] = flags
                if not exists:
                    continue
                zcode = 0
                for i, k in enumerate(KS):
                    c = 3 if not np.isfinite(dmed[g]) else int(call3(np.array([dmed[g]]), k)[0])
                    zcode |= c << (2 * i)
                rec[1] = zcode
                rec[2:5] = u8share(zsh[1.25][g])
                rec[5] = u8share(1.0 - vs[g])
                rec[6], rec[7] = u8share(zsh[1.5][g][0]), u8share(zsh[1.5][g][2])
                rec[8], rec[9] = u8share(zsh[2.0][g][0]), u8share(zsh[2.0][g][2])
                rec[10:13] = [min(occl[k][g], 255) for k in KS]
                if vs[g] >= 0.5:
                    rec[13:17] = u8share(osh[g])
                    rec[17] = int(osh[g].argmax()) if osh[g].max() > 0.5 else 4
                else:
                    rec[17] = 5
                if level:
                    rec[18:21] = i8deg([em[g], emn[g], emx[g]])
                    if np.isfinite(gmed[g]):
                        # bits 0-1: ground-geometry call (1 near, 2 boundary, 3 far; 0 = no ground cells);
                        # bits 2-3: MoGe-3's call on the same ground cells (1-3 as above; 0 = no depth)
                        gc = int(call3(np.array([gmed[g]]), 1.25)[0]) + 1
                        mc = 0 if not np.isfinite(mmed[g]) else int(call3(np.array([mmed[g]]), 1.25)[0]) + 1
                        rec[21] = gc | (mc << 2)
                        extra["ground_med"][li, ni] = gmed[g]
                else:
                    rec[18:21] = i8deg([np.nan] * 3)
                extra["median_depth"][li, ni] = dmed[g]
                if vs[g] >= 0.5:
                    extra["logdepth_mad"][li, ni] = lmad[g]
                    extra["logdepth_iqr"][li, ni] = liqr[g]
            for a in range(ng):
                for b in range(a + 1, ng):
                    pi = PAIR_INDEX[(d, a, b)]
                    kk = a * ng + b
                    ln = int(nlen[kk])
                    e = edge_attr[li, pi]
                    e[0], e[1] = ln & 0xFF, (ln >> 8) & 0xFF
                    if ln == 0:
                        e[2] = 0b11111111
                        e[3] = 0b11111111
                        continue
                    ra = 0
                    for i, k in enumerate(KS):
                        ra |= rel[(a, b)][k] << (2 * i)
                    ab = 1 if rmax[a] < rmin[b] else (2 if rmax[b] < rmin[a] else 0)
                    e[2] = ra | (ab << 6)
                    rb = 0
                    for i, k in enumerate(KS):
                        if nfin[kk] == 0:
                            t = 0
                        else:
                            t = 2 if jumps[k][kk] / nfin[kk] > 0.5 else 1
                        rb |= t << (2 * i)
                    if level and np.isfinite(gmed[a]) and np.isfinite(gmed[b]):
                        grel = rel_depth_code(gmed[a], gmed[b], 1.25)
                    else:
                        grel = 3
                    e[3] = rb | (grel << 6)
    K = run["intrinsics"]
    ux, uy, uz = (float(x) for x in u_up) if u_up is not None else (np.nan, np.nan, np.nan)
    gx, gy, gz = (float(x) for x in u_gravity) if gravity else (np.nan, np.nan, np.nan)
    camera = np.array([geo["crop_hfov_deg"] if known else np.nan,
                       2 * math.degrees(math.atan(0.5 / float(K[0, 0]))),
                       K[0, 0], K[1, 1], K[0, 2], K[1, 2],
                       hz.get("horizon_row", np.nan) if hz.get("horizon_row") is not None else np.nan,
                       hz.get("pitch_down_deg", np.nan), hz.get("roll_deg", np.nan), hz.get("cam_height_m", np.nan),
                       ux, uy, uz,
                       math.degrees(math.acos(min(1.0, max(-1.0, -uy)))) if u_up is not None else np.nan, up_r,
                       gx, gy, gz],
                      np.float32)
    flags = (CAM_FLAG["fov_known"] if known else 0) | (CAM_FLAG["level"] if level else 0) | \
        (CAM_FLAG["horizon_found"] if hz.get("horizon_row") is not None else 0) | \
        (CAM_FLAG["orientation_gravity"] if gravity else 0) | \
        (CAM_FLAG["gravity_recorded"] if gravity_recorded else 0)
    extra["up_n_px"], extra["orientation_gravity"] = up_n, gravity
    extra["gravity_src"] = gravity_src
    extra["pd"], extra["cell_share"], extra["cnorm"] = pd, vshare, cnorm
    extra["node_dist_tier"] = node_tiers(extra["median_depth"], known)
    return node_attr, edge_attr, camera, flags, extra


def decode_node_attr(rec):
    """uint8 node record -> dict (the reader's view)."""
    rec = np.asarray(rec)
    zn = {0: "near", 1: "boundary", 2: "far", 3: "no_depth"}
    orn = ["sideways", "up", "down", "towards", "mixed", "none"]
    sgn = lambda v: None if int(v) == 128 else (int(v) - 256 if int(v) > 127 else int(v))   # noqa: E731
    frame = "recorded gravity" if rec[0] & NODE_FLAG["gravity_recorded"] else \
        ("estimated gravity" if rec[0] & NODE_FLAG["orientation_gravity"] else "camera axes (fallback)")
    out = {"exists": bool(rec[0] & 1), "has_depth": bool(rec[0] & 2), "level": bool(rec[0] & 4),
           "fov_known": bool(rec[0] & 8),
           "orientation_frame": frame,
           "zone": {k: zn[(int(rec[1]) >> (2 * i)) & 3] for i, k in enumerate(KS)},
           "px_share_k1.25": {"near": rec[2] / 255, "boundary": rec[3] / 255, "far": rec[4] / 255,
                              "no_depth": rec[5] / 255},
           "px_share_k1.5": {"near": rec[6] / 255, "far": rec[7] / 255},
           "px_share_k2.0": {"near": rec[8] / 255, "far": rec[9] / 255},
           "occlusion_layer": {k: int(rec[10 + i]) for i, k in enumerate(KS)},
           "orientation_shares": {o: rec[13 + i] / 255 for i, o in enumerate(orn[:4])},
           "orientation": orn[int(rec[17])],
           "elevation_deg": {"median": sgn(rec[18]), "min": sgn(rec[19]), "max": sgn(rec[20])}}
    gz = {0: "no_depth", 1: "near", 2: "boundary", 3: "far"}
    g = int(rec[21])
    out["ground_geometry_call_k1.25"] = gz[g & 3] if g & 3 else None
    out["moge_call_on_ground_cells_k1.25"] = gz[(g >> 2) & 3] if g & 3 else None
    return out


def decode_edge(e):
    e = np.asarray(e)
    ln = int(e[0]) | (int(e[1]) << 8)
    if ln == 0:
        return {"touching_cells": 0}
    rn = {0: "undetermined", 1: "a_in_front", 2: "b_in_front", 3: "n.a."}
    bn = {0: "undetermined", 1: "touching", 2: "occludes", 3: "n.a."}
    an = {0: "undetermined", 1: "a_above", 2: "b_above", 3: "n.a."}
    return {"touching_cells": ln,
            "depth_rel": {k: rn[(int(e[2]) >> (2 * i)) & 3] for i, k in enumerate(KS)},
            "above_below": an[(int(e[2]) >> 6) & 3],
            "boundary": {k: bn[(int(e[3]) >> (2 * i)) & 3] for i, k in enumerate(KS)},
            "ground_rel_k1.25": rn[(int(e[3]) >> 6) & 3]}


# ================================================================================================ quantisation
def quant8(x):
    import extract_vitl_patch_stream as X
    return X.quantize_int8_np(np.asarray(x, np.float32))


def dequant8(q, s):
    return q.astype(np.float32) * s.astype(np.float32)[..., None]


# ================================================================================================ models
def assert_cpu_or_armed(device):
    """No GPU in the build: CPU needs CUDA_VISIBLE_DEVICES to be empty; a GPU run needs the driver's arming variable."""
    if device == "cpu":
        if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
            sys.exit("CPU run: set CUDA_VISIBLE_DEVICES= (empty) so no GPU is visible")
        return
    if os.environ.get("ATTN_PASS_GPU_ARMED") != "1":
        sys.exit("GPU use is not armed (ATTN_PASS_GPU_ARMED=1 is set only by the approved driver after the backfill)")


def weight_shas():
    """sha1 of the two snapshot weight files (the stream's model_shas), cached by path + size + mtime on DISK_2."""
    import dinotxt_bridge as B
    snap = glob.glob(SNAP_GLOB)[0]
    head = glob.glob(snap + "/*dinotxt_vision_head_and_text_encoder*.pth")[0]
    bb = glob.glob(snap + "/*pretrain_lvd1689m*.pth")[0]
    os.makedirs(CACHE, exist_ok=True)
    cp = os.path.join(CACHE, "weight_sha1_cache.json")
    cache = json.load(open(cp)) if os.path.exists(cp) else {}
    out = {}
    for k, p in (("head", head), ("backbone", bb)):
        rp = os.path.realpath(p)
        st = os.stat(rp)
        key = f"{rp}|{st.st_size}|{int(st.st_mtime)}"
        if key not in cache:
            cache[key] = sha1_file(rp)
        out[f"{k}_file"], out[f"{k}_sha1"] = os.path.basename(p), cache[key]
    jdump(cache, cp)
    out["bridge_module_sha1"] = sha1_file(B.__file__)
    return out


def hub_copy_check():
    """torch.hub loads the dino.txt weights from its own copies (file name = the blob sha256); check them (cached)."""
    names = {"backbone": "8aa4cbddda325040fc78db2c272754af6ebe8ff2c55f6ec4f1964d8890f66035",
             "head_and_text": "a442d8f52a3a7ad715bf6b7d8117fb3a84d54249389b0a13f6956cd0d2eca4f0"}
    cp = os.path.join(CACHE, "hub_sha256_cache.json")
    cache = json.load(open(cp)) if os.path.exists(cp) else {}
    out = {}
    for k, name in names.items():
        p = os.path.join(HUB_CKPT, name)
        if not os.path.exists(p):
            out[k] = False
            continue
        st = os.stat(p)
        key = f"{p}|{st.st_size}|{int(st.st_mtime)}"
        if key not in cache:
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for b in iter(lambda: f.read(1 << 24), b""):
                    h.update(b)
            cache[key] = h.hexdigest()
        out[k] = cache[key] == name
    jdump(cache, cp)
    return out


def load_dinotxt(torch, device, keep_text=False):
    """dinotxt_bridge._model() exactly as the stream loads it; its closing .cuda() is a no-op during that one call on
    CPU (identity_gate.py:178); the module file is never edited (it is pinned by the stream)."""
    import dinotxt_bridge as B
    orig = torch.nn.Module.cuda
    if device == "cpu":
        torch.nn.Module.cuda = lambda self, *a, **k: self
    try:
        model, tok, meta = B._model()
    finally:
        torch.nn.Module.cuda = orig
    if device == "cpu":
        assert all(p.device.type == "cpu" for p in model.parameters())
    vm = model.visual_model
    assert vm.use_class_token and vm.use_patch_tokens and vm.patch_tokens_pooler_type == "mean"
    assert int(vm.num_register_tokens) == NREG and len(vm.backbone.blocks) == 24
    if not keep_text:
        model.text_model = None
    return model, tok, meta


def norm_like_gil(bb, out):
    """The final norm exactly as get_intermediate_layers(norm=True) applies it (vision_transformer.py:296-305)."""
    import torch
    if bb.untie_cls_and_patch_norms:
        return torch.cat((bb.cls_norm(out[:, :NPRE]), bb.norm(out[:, NPRE:])), dim=1)
    return bb.norm(out)


class Tower:
    """The certified DINO.txt vision tower with capture hooks. forward(uint8 (B,3,518,518)) -> dict of CPU/GPU tensors:
    pt_raw (B,1089,1024), pt_al (B,1089,1024), cls_raw, global (B,2048), tokens {layer: (B,1089,1024) final-norm},
    qk {layer: (q, k) (B,16,1094,64) after RoPE}; hook rel err per layer when check=True."""

    def __init__(self, torch, model, device, layers):
        import extract_vitl_patch_stream as X
        from ws3d_causal_ablation import IMAGENET_MEAN, IMAGENET_STD
        self.torch, self.model, self.device, self.X = torch, model, device, X
        self.vm = model.visual_model
        self.bb = self.vm.backbone
        self.P_patch = int(self.bb.patch_size)
        self.blocks0 = [l - 1 for l in layers]
        self.layers = list(layers)
        self.mean = torch.tensor(np.array(IMAGENET_MEAN, np.float32).reshape(1, 3, 1, 1)).to(device)
        self.std = torch.tensor(np.array(IMAGENET_STD, np.float32).reshape(1, 3, 1, 1)).to(device)
        self.scale = {}
        self.cap_qk, self.cap_x, self.err = {}, {}, {}
        self.check = False
        self.decomp_checked = None
        for li in self.blocks0:
            self._hook(li)

    def _hook(self, li):
        torch = self.torch
        attn = self.bb.blocks[li].attn
        orig = attn.compute_attention
        self.scale[li] = float(attn.scale)
        me = self

        def ca(qkv, attn_bias=None, rope=None):
            B, N, _ = qkv.shape
            C, H = attn.qkv.in_features, attn.num_heads
            t = qkv.reshape(B, N, 3, H, C // H)
            q, k, v = [z.transpose(1, 2) for z in torch.unbind(t, 2)]
            if rope is not None:
                q, k = attn.apply_rope(q, k, rope)
            out = orig(qkv, attn_bias=attn_bias, rope=rope)
            me.cap_qk[li] = (q.float(), k.float())
            if me.check:
                with me.fp32_matmul():
                    A = torch.softmax((q.float() @ k.float().transpose(-1, -2)) * attn.scale, dim=-1)
                    o2 = (A @ v.float()).transpose(1, 2).reshape(B, N, C)
                me.err[li] = (o2 - out.float()).abs().max().item() / (out.float().abs().max().item() + 1e-9)
                del A, o2
            return out
        attn.compute_attention = ca
        self.bb.blocks[li].register_forward_hook(lambda m, i, o, _li=li: me.cap_x.__setitem__(_li, o))

    def fp32_matmul(self):
        torch = self.torch
        dev = self.device

        class _Ctx:
            def __enter__(s):
                if dev != "cpu":
                    s.prev = torch.backends.cuda.matmul.allow_tf32
                    torch.backends.cuda.matmul.allow_tf32 = False

            def __exit__(s, *e):
                if dev != "cpu":
                    torch.backends.cuda.matmul.allow_tf32 = s.prev
        return _Ctx()

    def _pre(self, x_u8):
        F = self.torch.nn.functional
        x = x_u8.to(self.device).float().div_(255.0)
        x = (x - self.mean) / self.std
        H, W = x.shape[-2:]
        nH, nW = -(-H // self.P_patch) * self.P_patch, -(-W // self.P_patch) * self.P_patch
        if (H, W) != (nH, nW):
            x = F.interpolate(x, size=(nH, nW), mode="bicubic", align_corners=False)
        return x

    def forward(self, x_u8, check=False):
        torch = self.torch
        if self.device != "cpu":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
        else:
            torch.set_float32_matmul_precision("highest")
        self.cap_qk.clear()
        self.cap_x.clear()
        self.err.clear()
        self.check = check
        x = self._pre(x_u8)
        with torch.no_grad():
            cls_raw, pt_raw, reg = self.vm.get_backbone_features(x)
            image_tokens = self.vm.head(torch.cat([cls_raw.unsqueeze(1), reg, pt_raw], dim=1))
            proj_cls, pt_al = image_tokens[:, 0], image_tokens[:, NREG + 1:]
            if self.decomp_checked is None:           # Tower.forward's identity self-check (once per process)
                g_ref, pt_ref, raw_ref = self.model.encode_image_with_patch_tokens(x)
                g_here = torch.cat([proj_cls, pt_al.mean(1)], dim=-1)
                self.decomp_checked = {}
                for a, b, nm in ((g_ref, g_here, "global"), (pt_ref, pt_al, "aligned"), (raw_ref, pt_raw, "raw")):
                    err = (a.float() - b.float()).abs().max().item()
                    assert err <= 1e-3 * (a.float().abs().max().item() + 1e-6), f"decomposition differs ({nm}: {err})"
                    self.decomp_checked[nm] = err
                self.cap_qk.clear()
                self.cap_x.clear()
                x2 = self._pre(x_u8)
                cls_raw, pt_raw, reg = self.vm.get_backbone_features(x2)
                image_tokens = self.vm.head(torch.cat([cls_raw.unsqueeze(1), reg, pt_raw], dim=1))
                proj_cls, pt_al = image_tokens[:, 0], image_tokens[:, NREG + 1:]
            tokens = {}
            for li, lay in zip(self.blocks0, self.layers):
                tokens[lay] = norm_like_gil(self.bb, self.cap_x[li])[:, NPRE:]
            same = (tokens[24] - pt_raw).abs().max().item() if 24 in tokens else None
        out = {"pt_raw": pt_raw.float(), "pt_al": pt_al.float(), "cls_raw": cls_raw.float(),
               "global": torch.cat([proj_cls.float(), pt_al.float().mean(1)], dim=-1),
               "tokens": {k: v.float() for k, v in tokens.items()},
               "qk": {lay: self.cap_qk[li] for li, lay in zip(self.blocks0, self.layers)},
               "hook_rel_err": {lay: self.err.get(li) for li, lay in zip(self.blocks0, self.layers)},
               "l24_tokens_vs_pt_raw_maxabs": same}
        return out


def load_moge_model(torch, device):
    """depth_reliability.load_moge at the adopted variant: checkpoint sha256, code commits (clean trees), strict keys, the
    pinned infer() signature. Returns (model, record, DR module)."""
    import depth_reliability as DR
    assert DR.MOGE_CFG.get("variant") == CFG["moge"]["variant"], DR.MOGE_CFG.get("variant")
    model, rec = DR.load_moge(torch, torch.device(device))
    rec["moge_cfg_sha1"] = DR.MOGE_SHA1
    rec["moge_cfg_sha1_batch_normalised"] = moge_cfg_sha1_batch1(DR)
    return model, rec, DR


def moge_cfg_sha1_batch1(DR):
    """The adopted config's sha1 with the batch size set back to 1 (open choice 5): equal to the registered t1369_r1 sha1
    whatever batch this run uses."""
    c = json.loads(json.dumps(DR.MOGE_CFG))
    c["batch_size"] = 1
    return DR.cfg_sha1(c)


class moge_precision:
    """The reliability test called MoGe-3 under torch's default precision flags (depth_reliability.py sets none):
    matmul tf32 off, float32 matmul precision 'highest', cudnn tf32 on. The tower sets tf32 on (the stream's registered
    precision) before MoGe-3 runs in the same process, so every MoGe-3 call restores the defaults and puts the tower's
    flags back afterwards. No-op on CPU."""

    def __init__(self, torch, device):
        self.torch, self.on = torch, device != "cpu"

    def __enter__(self):
        if self.on:
            b = self.torch.backends
            self.prev = (self.torch.get_float32_matmul_precision(), b.cuda.matmul.allow_tf32, b.cudnn.allow_tf32)
            self.torch.set_float32_matmul_precision("highest")
            b.cuda.matmul.allow_tf32 = False
            b.cudnn.allow_tf32 = True

    def __exit__(self, *e):
        if self.on:
            b = self.torch.backends
            self.torch.set_float32_matmul_precision(self.prev[0])
            b.cuda.matmul.allow_tf32, b.cudnn.allow_tf32 = self.prev[1], self.prev[2]


def run_moge_batch(torch, model, DR, chws, fovs, device):
    """MoGe-3 at MOGE_CFG's pinned keywords (depth_reliability.run_moge), fov_x the only per-call value. Frames are
    grouped by given / estimated FOV; batch size from CFG (1 = the adopted call exactly). CPU: fp32 (fp16 cannot run).
    GPU: torch's default precision flags around each call (moge_precision)."""
    bs = int(CFG["moge"]["batch_size"])
    kw0 = dict(DR.MOGE_CFG["infer_kwargs"])
    if device == "cpu":
        kw0["use_fp16"] = False
    outs = [None] * len(chws)
    idx_given = [i for i, f in enumerate(fovs) if f is not None]
    idx_est = [i for i, f in enumerate(fovs) if f is None]
    t_total = 0.0
    for group in (idx_given, idx_est):
        for s in range(0, len(group), bs):
            ii = group[s:s + bs]
            x = torch.from_numpy(np.stack([np.ascontiguousarray(chws[i]) for i in ii])).to(device).float().div(255.0)
            kw = dict(kw0)
            if fovs[ii[0]] is None:
                kw["fov_x"] = None
            else:
                kw["fov_x"] = float(fovs[ii[0]]) if len(ii) == 1 else torch.tensor([float(fovs[i]) for i in ii],
                                                                                    device=device)
            if len(ii) == 1:
                x = x[0]
            if device != "cpu":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad(), moge_precision(torch, device):
                o = model.infer(x, **kw)
            if device != "cpu":
                torch.cuda.synchronize()
            t_total += time.perf_counter() - t0
            for j, i in enumerate(ii):
                g = (lambda k: o[k] if len(ii) == 1 else o[k][j])
                r = {k: g(k).float().cpu().numpy() for k in ("depth", "normal", "points", "intrinsics")}
                r["mask"] = g("mask").cpu().numpy().astype(bool)
                r["depth"] = np.where(r["mask"], r["depth"], np.inf)
                outs[i] = r
    return outs, t_total


# ================================================================================================ frame processing
# Three stages per batch. device_stage (GPU in the corpus run): the tower forward with its hooks and MoGe-3.
# cpu_stage (a process pool; pure numpy / scipy): per layer the affinity and nested cuts, then the spatial index.
# attach_stage (device): attention pooling from the stored q, k given the parts, and the node vectors.
# Pipeline overlaps batch k's CPU stage with batch k+1's device stage (two batches in flight).
def device_stage(torch, tower, moge, DR, chws, geos, device, check_hook=False):
    t0 = time.perf_counter()
    out = tower.forward(torch.from_numpy(np.stack(chws)), check=check_hook)
    t_v = time.perf_counter() - t0
    runs, t_m = run_moge_batch(torch, moge, DR, chws, [g["crop_hfov_deg"] for g in geos], device)
    return out, runs, {"vitl_s": t_v / len(chws), "moge_s": t_m / len(chws)}


def cpu_stage(tokens, run, geo):
    """One frame: tokens (L, 1089, 1024) float32 final-norm patch tokens of each hooked layer; run = MoGe-3 outputs;
    geo = frame_geometry. No torch here, so it runs unchanged in the pool."""
    L = len(tokens)
    slots = np.zeros((L, NP), np.uint8)
    ncut = np.full((L, NSPLIT), np.nan, np.float32)
    lam = np.full((L, NSPLIT), np.nan, np.float32)
    ta = tc = 0.0
    for li in range(L):
        t1 = time.perf_counter()
        W = affinity(tokens[li])
        t2 = time.perf_counter()
        slots[li], ncut[li], lam[li] = nested_cuts(W)
        tc += time.perf_counter() - t2
        ta += t2 - t1
    t3 = time.perf_counter()
    node_attr, edge_attr, camera, cflags, extra = spatial_frame(slots, run, geo)
    md = extra["median_depth"]
    lmad, liqr = extra["logdepth_mad"], extra["logdepth_iqr"]
    return {"slots": slots, "ncut": ncut, "lam": lam, "node_attr": node_attr, "edge_attr": edge_attr,
            "camera": camera, "cam_flags": cflags, "up_n_px": int(extra["up_n_px"]),
            "mask_invalid": float(1 - run["mask"].mean()), "pd": extra["pd"],
            # kept grid (21:37) and per-node metric distance + tier (21:42); quantised here so the pool pipes stay small
            "grid_depth": np.where(np.isfinite(extra["pd"]), np.minimum(extra["pd"], 65000.0),
                                   extra["pd"]).astype(np.float16),                   # inf stays inf (no depth)
            "grid_valid": u8share(extra["cell_share"]),
            "grid_normal": np.clip(np.rint(extra["cnorm"] * 127.0), -127, 127).astype(np.int8),
            "node_dist_m": np.where(np.isfinite(md), np.minimum(md, 65000.0), md).astype(np.float16),
            "node_dist_tier": extra["node_dist_tier"],
            "node_logdepth_mad": np.where(np.isfinite(lmad), np.minimum(lmad, 65000.0), lmad).astype(np.float16),
            "node_logdepth_iqr": np.where(np.isfinite(liqr), np.minimum(liqr, 65000.0), liqr).astype(np.float16),
            "fov_src": int(geo.get("fov_src", 0)), "gravity_src": int(extra["gravity_src"]),
            "timing": {"affinity_s": ta, "cuts_s": tc, "spatial_s": time.perf_counter() - t3}}


def attach_stage(torch, tower, out, b, slots, sample_flag):
    """Device part after the cuts: part->part and CLS->part attention recomputed from the stored q, k (tf32 off), and
    the aligned and raw vectors of every part (the finest slots) of every layer (full layout, 23:13 (1)); sample_flag
    only marks the frame for the fit-sample row list."""
    L = len(CFG["layers"])
    t0 = time.perf_counter()
    pp_all = np.zeros((L, 16, NSLOT, NSLOT), np.float32)
    cls_all = np.zeros((L, 16, NSLOT), np.float32)
    clsrem = np.zeros((L, 16, 2), np.float32)
    slotrem = np.zeros((L, 16, NSLOT), np.float32)
    al_slot = np.zeros((L, NSLOT, D), np.float32)
    raw_slot = np.zeros((L, NSLOT, D), np.float32)
    cnts = np.zeros((L, NSLOT), np.float64)
    pt_al, pt_raw = out["pt_al"][b], out["pt_raw"][b]
    for li, lay in enumerate(CFG["layers"]):
        q, k = out["qk"][lay]
        with tower.fp32_matmul():
            A = attention_from_qk(q[b], k[b], tower.scale[lay - 1])
            pp_all[li], cls_all[li], clsrem[li], slotrem[li], cnts[li] = pool_attention(A, slots[li])
        del A
    t1 = time.perf_counter()
    for li in range(L):
        M = torch.from_numpy(slot_onehot(slots[li]).astype(np.float32)).to(pt_al.device)
        w = M.sum(0).clamp_min(1.0)[:, None]
        with tower.fp32_matmul():
            al_slot[li] = ((M.T @ pt_al) / w).cpu().numpy()
            raw_slot[li] = ((M.T @ pt_raw) / w).cpu().numpy()
    P = torch.from_numpy(tower.X.pool_operator()).to(pt_al.device)
    fr = {"attn_pp": pp_all.mean(1) if CFG["attention"]["pp_heads"] == "mean" else pp_all,
          "attn_pp_head_sd": attention_head_dispersion(pp_all), "attn_cls": cls_all,
          "attn_cls_removed": clsrem, "attn_slot_removed": slotrem.mean(1), "cnts": cnts,
          "al_slot": al_slot, "raw_slot": raw_slot, "fit_sample": bool(sample_flag),
          "pooled8x8_al": tower.X.pool_regions(pt_al[None].float(), P)[0].cpu().numpy(),
          "pooled8x8_raw": tower.X.pool_regions(pt_raw[None].float(), P)[0].cpu().numpy(),
          "global": out["global"][b].cpu().numpy(), "cls_raw": out["cls_raw"][b].cpu().numpy(),
          "hook_rel_err": dict(out["hook_rel_err"]),
          "l24_tokens_vs_pt_raw_maxabs": out.get("l24_tokens_vs_pt_raw_maxabs"),
          "timing": {"attn_pool_s": t1 - t0, "vectors_s": time.perf_counter() - t1}}
    fr["_pp_heads"] = pp_all
    return fr


def quantise_vectors(fr):
    """Replace a frame's float32 part vectors by their int8 + fp16-scale form at once (65.6 KB per frame instead of
    262 KB), so a 20,000-frame shard holds ~1.3 GB of vectors until it is written."""
    if "al_slot" in fr:
        fr["al_q"], fr["al_s"] = quant8(fr.pop("al_slot"))
    if "raw_slot" in fr:
        fr["raw_q"], fr["raw_s"] = quant8(fr.pop("raw_slot"))
    return fr


_WORKER = {}


def _slot_layout():
    L = len(CFG["layers"])
    spec = [("tokens", (L, NP, D), np.float32), ("depth", (CROP, CROP), np.float32), ("mask", (CROP, CROP), np.bool_),
            ("normal", (CROP, CROP, 3), np.float32), ("points", (CROP, CROP, 3), np.float32),
            ("intrinsics", (3, 3), np.float64)]
    lay, off = {}, 0
    for name, shp, dt in spec:
        lay[name] = (off, shp, np.dtype(dt).str)
        off += _pad64(int(np.prod(shp)) * np.dtype(dt).itemsize)
    return lay, off


def _slot_views(buf, layout, per_slot, slot):
    return {n: np.ndarray(shp, np.dtype(dt), buffer=buf, offset=slot * per_slot + off)
            for n, (off, shp, dt) in layout.items()}


def _pool_init(shm_name, layout, per_slot):
    import signal
    from multiprocessing import shared_memory
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    shm = shared_memory.SharedMemory(name=shm_name)
    _WORKER.update(shm=shm, layout=layout, per_slot=per_slot)


def _pool_job(args):
    slot, geo = args
    v = _slot_views(_WORKER["shm"].buf, _WORKER["layout"], _WORKER["per_slot"], slot)
    run = {"depth": v["depth"], "mask": v["mask"], "normal": v["normal"], "points": v["points"],
           "intrinsics": v["intrinsics"]}
    return cpu_stage(v["tokens"], run, geo)


class CpuPool:
    """cpu_stage in a spawned process pool (1 BLAS thread each, so N workers use N cores); inputs travel through one
    shared-memory ring of n_slots frame slots (tokens + MoGe-3 outputs, ~26 MB per slot), results (small) through the
    pool's pipes. workers = 0 runs cpu_stage in this process (the same function, the same inputs)."""

    def __init__(self, workers, n_slots):
        self.workers = int(workers)
        self.layout, self.per_slot = _slot_layout()
        self.pool = self.shm = None
        if self.workers > 0:
            import multiprocessing as mp
            from multiprocessing import shared_memory
            self.shm = shared_memory.SharedMemory(create=True, size=self.per_slot * n_slots)
            saved = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
            os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
            try:
                self.pool = mp.get_context("spawn").Pool(self.workers, initializer=_pool_init,
                                                         initargs=(self.shm.name, self.layout, self.per_slot))
            finally:
                for k, v in saved.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v

    def submit(self, items, slot0):
        """items: list of (tokens (L,1089,1024) float32, MoGe run dict, geo). Returns a handle for get()."""
        if self.pool is None:
            return [cpu_stage(t, r, g) for t, r, g in items]
        args = []
        for i, (t, r, g) in enumerate(items):
            v = _slot_views(self.shm.buf, self.layout, self.per_slot, slot0 + i)
            v["tokens"][...] = t
            for k in ("depth", "mask", "normal", "points", "intrinsics"):
                v[k][...] = r[k]
            args.append((slot0 + i, g))
        return self.pool.map_async(_pool_job, args)

    def get(self, handle, timeout=None):
        """A pool worker that dies (segfault, OOM kill) makes map_async wait forever: the timeout turns that into an
        error the per-shard handler can act on (Pipeline.reset rebuilds the pool)."""
        return handle if isinstance(handle, list) else handle.get(timeout)

    def close(self):
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
        if self.shm is not None:
            self.shm.close()
            self.shm.unlink()

    def terminate(self):
        if self.pool is not None:
            self.pool.terminate()
            self.pool.join()
        if self.shm is not None:
            self.shm.close()
            self.shm.unlink()


class Pipeline:
    """Batch k's CPU stage overlaps batch k+1's device stage. push() returns the frames of the PREVIOUS batch as
    (row, frame dict) pairs; flush() returns the last batch's."""

    def __init__(self, torch, tower, moge, DR, device, batch, workers, keep_debug=False, pool_timeout_s=900.0):
        self.torch, self.tower, self.moge, self.DR, self.device = torch, tower, moge, DR, device
        self.batch, self.keep_debug, self.workers, self.timeout = batch, keep_debug, workers, pool_timeout_s
        self.pool = CpuPool(workers, 2 * batch)
        self.pending = None
        self.broken = False
        self.k = 0

    def reset(self):
        """After a failed shard: drop the in-flight batch (it belongs to that shard) once its pool job has finished, so
        its shared-memory slots are free; a pool that timed out or failed is terminated and rebuilt."""
        p, self.pending = self.pending, None
        if p is not None and not isinstance(p["handle"], list):
            try:
                p["handle"].get(self.timeout)
            except Exception:                                                   # noqa: BLE001
                self.broken = True
        if self.broken:
            try:
                self.pool.terminate()
            except Exception:                                                   # noqa: BLE001
                pass
            self.pool = CpuPool(self.workers, 2 * self.batch)
            self.broken = False

    def push(self, rows, chws, geos, sflags, check_hook=False):
        out, runs, tdev = device_stage(self.torch, self.tower, self.moge, self.DR, chws, geos, self.device, check_hook)
        items = []
        for b in range(len(chws)):
            tok = np.stack([out["tokens"][lay][b].cpu().numpy() for lay in CFG["layers"]]).astype(np.float32)
            items.append((tok, runs[b], geos[b]))
        handle = self.pool.submit(items, (self.k % 2) * self.batch)
        done = self._finish() if self.pending is not None else []
        self.pending = {"rows": rows, "out": out, "runs": runs if self.keep_debug else None, "sflags": sflags,
                        "handle": handle, "tdev": tdev, "items": items if self.keep_debug else None}
        self.k += 1
        return done

    def flush(self):
        return self._finish() if self.pending is not None else []

    def _finish(self):
        p, self.pending = self.pending, None
        try:
            res = self.pool.get(p["handle"], self.timeout)
        except Exception:
            self.broken = True                   # reset() rebuilds the pool; the caller's shard fails
            raise
        done = []
        for b, (row, r) in enumerate(zip(p["rows"], res)):
            fr = attach_stage(self.torch, self.tower, p["out"], b, r["slots"], p["sflags"][b])
            tm = dict(p["tdev"])
            tm.update(r["timing"])
            tm.update(fr.pop("timing"))
            fr.update({k: r[k] for k in ("slots", "ncut", "lam", "node_attr", "edge_attr", "camera", "cam_flags",
                                         "up_n_px", "mask_invalid", "grid_depth", "grid_valid", "grid_normal",
                                         "node_dist_m", "node_dist_tier", "node_logdepth_mad", "node_logdepth_iqr",
                                         "fov_src", "gravity_src")})
            fr["timing"] = tm
            if self.keep_debug:
                fr["debug"] = {"run": p["runs"][b], "pd": r["pd"], "tokens": p["items"][b][0], "cpu": r,
                               "pt_al": p["out"]["pt_al"][b].cpu().numpy(), "pt_raw": p["out"]["pt_raw"][b].cpu().numpy()}
            else:
                fr.pop("_pp_heads", None)
            done.append((row, fr))
        return done

    def close(self):
        self.pool.close()


def assemble_families(N, done_rows, frames, stored_wh, src_codes):
    """Per-shard arrays of every family written by the pass (fixed shapes; rows not done stay zero, rows_done False):
    {'graph': ..., 'raw': ..., 'aligned': ..., 'grid': ..., 'sample': ...}. The frames' quantised vectors are popped as
    they are copied, so the shard's vectors exist once in memory."""
    L = len(CFG["layers"])
    pp_shape = (N, L, NSLOT, NSLOT) if CFG["attention"]["pp_heads"] == "mean" else (N, L, 16, NSLOT, NSLOT)
    done = np.zeros(N, bool)
    done[list(done_rows)] = True
    g = {"rows_done": done.copy(), "labels": np.zeros((N, NP), np.uint16),
           "split_ncut": np.full((N, L, NSPLIT), np.nan, np.float16), "split_lambda": np.full((N, L, NSPLIT), np.nan,
                                                                                             np.float16),
           "attn_pp": np.zeros(pp_shape, np.float16), "attn_cls": np.zeros((N, L, 16, NSLOT), np.float16),
           "attn_pp_head_sd": np.zeros((N, L, NSLOT, NSLOT), np.float16),
           "attn_cls_removed": np.zeros((N, L, 16, 2), np.float16),
           "attn_slot_removed": np.zeros((N, L, NSLOT), np.float16),
           "node_attr": np.zeros((N, L, NNODE, NODE_NB), np.uint8), "edge_attr": np.zeros((N, L, len(PAIRS), 4),
                                                                                           np.uint8),
           "camera": np.full((N, len(CAMERA_FIELDS)), np.nan, np.float16), "cam_flags": np.zeros(N, np.uint8),
           "up_n_px": np.zeros(N, np.uint32),
           "source": np.full(N, SOURCES.index("unknown"), np.uint8), "stored_wh": np.zeros((N, 2), np.uint16),
           "mask_invalid": np.zeros(N, np.uint8),
           # 21:42: per-node metric distance + tier; the FOV's source per frame
           "node_dist_m": np.full((N, L, NNODE), np.nan, np.float16),
           "node_dist_tier": np.zeros((N, L, NNODE), np.uint8),
           "node_logdepth_mad": np.full((N, L, NNODE), np.nan, np.float16),
           "node_logdepth_iqr": np.full((N, L, NNODE), np.nan, np.float16),
           "fov_src": np.zeros(N, np.uint8), "gravity_src": np.zeros(N, np.uint8)}
    vec = {fam: {"rows_done": done.copy(), f"vec_{k}_q": np.zeros((N, L, NSLOT, D), np.int8),
                 f"vec_{k}_s": np.zeros((N, L, NSLOT), np.float16)} for fam, k in (("aligned", "al"), ("raw", "raw"))}
    # 21:37: the kept MoGe-3 grid
    grid = {"rows_done": done.copy(), "moge_depth33": np.full((N, G, G), np.nan, np.float16),
            "moge_valid33": np.zeros((N, G, G), np.uint8), "moge_normal33": np.zeros((N, G, G, 3), np.int8)}
    srows = []
    for r, fr in zip(done_rows, frames):
        g["labels"][r] = pack_labels(fr["slots"])
        g["split_ncut"][r], g["split_lambda"][r] = fr["ncut"], fr["lam"]
        g["attn_pp"][r], g["attn_pp_head_sd"][r], g["attn_cls"][r] = \
            fr["attn_pp"], fr["attn_pp_head_sd"], fr["attn_cls"]
        g["attn_cls_removed"][r], g["attn_slot_removed"][r] = fr["attn_cls_removed"], fr["attn_slot_removed"]
        g["node_attr"][r], g["edge_attr"][r] = fr["node_attr"], fr["edge_attr"]
        g["camera"][r], g["cam_flags"][r], g["up_n_px"][r] = fr["camera"], fr["cam_flags"], fr["up_n_px"]
        g["mask_invalid"][r] = u8share(fr["mask_invalid"])
        g["node_dist_m"][r], g["node_dist_tier"][r] = fr["node_dist_m"], fr["node_dist_tier"]
        g["node_logdepth_mad"][r], g["node_logdepth_iqr"][r] = \
            fr["node_logdepth_mad"], fr["node_logdepth_iqr"]
        g["fov_src"][r] = fr["fov_src"]
        g["gravity_src"][r] = fr["gravity_src"]
        quantise_vectors(fr)
        for fam, k in (("aligned", "al"), ("raw", "raw")):
            vec[fam][f"vec_{k}_q"][r], vec[fam][f"vec_{k}_s"][r] = fr.pop(f"{k}_q"), fr.pop(f"{k}_s")
        grid["moge_depth33"][r], grid["moge_valid33"][r] = fr["grid_depth"], fr["grid_valid"]
        grid["moge_normal33"][r] = fr["grid_normal"]
        if fr.get("fit_sample"):
            srows.append(r)
    for r, wh in stored_wh.items():
        g["stored_wh"][r] = wh
    for r, c in src_codes.items():
        g["source"][r] = c
    return {"graph": g, "aligned": vec["aligned"], "raw": vec["raw"], "grid": grid,
            "sample": {"rows": np.asarray(sorted(srows), np.int32)}}


# ================================================================================================ store: placement
class DiskLow(Exception):
    """A family's drive would drop below its keep-free margin: the process stops (rc 77), nothing more is written."""


def _existing(path):
    p = os.path.realpath(path)
    while not os.path.exists(p):
        p = os.path.dirname(p)
    return p


def _mount_of(path):
    """(mount point, fs type, source) of the mount holding `path` (its nearest existing ancestor), from /proc/mounts."""
    p = _existing(path)
    best = ("", None, None)
    with open("/proc/mounts") as f:
        for line in f:
            parts = line.split()
            mnt = parts[1].replace("\\040", " ")
            if (p == mnt or p.startswith(mnt.rstrip("/") + "/")) and len(mnt) >= len(best[0]):
                best = (mnt, parts[2], parts[0])
    return best


def mount_point(path):
    return _mount_of(path)[0]


def fs_type(path):
    """File system of the mount holding `path`. A FUSE block mount shows 'fuseblk' for ntfs-3g AND exfat-fuse alike, so
    it is resolved through lsblk to its real type; an unresolvable one stays 'fuseblk' and is refused."""
    mnt, t, dev = _mount_of(path)
    if t == "fuseblk" and dev and dev.startswith("/dev/"):
        try:
            import subprocess
            r = subprocess.run(["/usr/bin/lsblk", "-no", "FSTYPE", dev], capture_output=True, text=True, timeout=10)
            real = r.stdout.strip().lower()
            if real in ("ntfs", "exfat", "vfat"):
                return real
        except Exception:                                                       # noqa: BLE001
            pass
    return t


def family_fs_allowed(fam, t, allow_ntfs, allow_exfat):
    """ext4 / xfs / btrfs: every family. NTFS: only the large-file families and only with ATTN_ALLOW_NTFS=1. exFAT:
    only the large-file families and only with ATTN_ALLOW_EXFAT=1. The graph anchor (rows.json, claims) and the
    sample family: ext4-class only. FAT, an unresolved FUSE mount and anything else: never."""
    spec = FAMILIES[fam]
    if t in EXT_FS:
        return True
    if t in NTFS_FS:
        return bool(spec["ntfs_ok"] and allow_ntfs)
    if t in EXFAT_FS:
        return bool(spec["exfat_ok"] and allow_exfat)
    return False


def free_bytes(path):
    st = os.statvfs(_existing(path))
    return st.f_bavail * st.f_frsize


def keep_free_bytes(mnt):
    return int(KEEP_FREE_GIB.get(mnt, DEFAULT_KEEP_FREE_GIB) * 2 ** 30)


def family_dir(dirs, fam):
    return dirs["store"] if fam == "graph" else dirs[fam]


def family_path(dirs, fam, stem):
    return os.path.join(family_dir(dirs, fam), stem + FAMILIES[fam]["ext"])


def resolve_placement(anchor, roots=None):
    """{family: folder} of a store. The graph family is <anchor>/store; every other family is roots[fam] when this run
    asks for one, else what the anchor's placement.json records, else <anchor>/<fam>. A requested root that differs
    from the recorded one is REFUSED: the families of one store never move silently."""
    anchor = os.path.realpath(anchor)
    pj = os.path.join(anchor, "placement.json")
    rec = json.load(open(pj)) if os.path.exists(pj) else None
    fams = {"graph": os.path.join(anchor, "store")}
    for fam in FAMILIES:
        if fam == "graph":
            continue
        want = (roots or {}).get(fam)
        want = os.path.realpath(want) if want else None
        have = (rec or {}).get("families", {}).get(fam)
        if want and have and want != have:
            sys.exit(f"REFUSED: family '{fam}' of the store at {anchor} lives at {have}; this run asks for {want}. "
                     f"Pass the recorded root (or move the family deliberately and edit {pj})")
        fams[fam] = want or have or os.path.join(anchor, fam)
    return fams, rec


def owned_file(fam, name):
    ext = FAMILIES[fam]["ext"]
    return name.endswith(ext) or name.endswith(ext + ".tmp") or (fam == "graph" and name.endswith(".rows.json")) or \
        (fam == "words" and name in ("words_meta.json", "words_meta.json.tmp"))


def check_folder_capacity(folder_fams, n_stems_all):
    """Per folder: foreign entries + every shard's family files + 2 global files must stay under MAX_FILES_PER_DIR
    (F27). One listing per folder (cheap at these sizes; exFAT wedged at ~160,000). Returns {folder: counts}."""
    out = {}
    for folder, fams in folder_fams.items():
        n_all = n_foreign = 0
        if os.path.isdir(folder):
            for e in os.scandir(folder):
                n_all += 1
                if not any(owned_file(f, e.name) for f in fams):
                    n_foreign += 1
        final = n_foreign + sum(FAMILIES[f]["files_per_shard"] for f in fams) * n_stems_all + 2
        out[folder] = {"entries_now": n_all, "foreign": n_foreign, "max_final": final}
        if final >= MAX_FILES_PER_DIR:
            sys.exit(f"REFUSED: folder {folder} ({', '.join(fams)}) would hold up to {final} files; the limit is "
                     f"{MAX_FILES_PER_DIR - 1} per folder (F27)")
    return out


def open_store(anchor, roots=None, write=("graph", "raw", "aligned", "grid", "sample", "words"), go=False,
               allow_ntfs=None, allow_exfat=None, n_stems_all=N_SHARDS):
    """Resolve the store's family folders, check the file system of every family this command WRITES before anything
    is created (nothing is made on a refused drive), check each written folder's file-count ceiling, create the
    folders, and record placement.json in the anchor (first use). ATTN_ALLOW_NTFS / ATTN_ALLOW_EXFAT are read here
    (the user's explicit decisions); the family roots never come from the environment."""
    allow_ntfs = os.environ.get("ATTN_ALLOW_NTFS") == "1" if allow_ntfs is None else allow_ntfs
    allow_exfat = os.environ.get("ATTN_ALLOW_EXFAT") == "1" if allow_exfat is None else allow_exfat
    anchor = os.path.realpath(anchor)
    fams, rec = resolve_placement(anchor, roots)
    moved = [f"{f}: recorded on {rec['mounts'][f]}, now on {mount_point(p)}" for f, p in fams.items()
             if rec and rec.get("mounts", {}).get(f) and rec["mounts"][f] != mount_point(p)]
    if moved:
        sys.exit("REFUSED: a family's drive is not the one recorded in placement.json (drive not mounted?): " +
                 "; ".join(moved))
    fs = {f: fs_type(p) for f, p in fams.items()}
    bad = [f"{f} -> {fams[f]} ({fs[f]})" for f in write if not family_fs_allowed(f, fs[f], allow_ntfs, allow_exfat)]
    if bad:
        sys.exit("REFUSED (file system): " + "; ".join(bad) + ". ext4 for every family; NTFS only for raw / aligned / "
                 "grid / words with ATTN_ALLOW_NTFS=1; exFAT only for those with ATTN_ALLOW_EXFAT=1; the graph anchor "
                 "and the sample list ext4 only")
    folder_fams = {}
    for f in write:
        folder_fams.setdefault(fams[f], []).append(f)
    cap = check_folder_capacity(folder_fams, n_stems_all)
    dirs = {"anchor": anchor, "store": fams["graph"], "claims": os.path.join(anchor, "claims"),
            "gates": os.path.join(anchor, "gates"), **{f: p for f, p in fams.items() if f != "graph"},
            "fs": fs, "mount": {f: mount_point(p) for f, p in fams.items()}, "capacity": cap}
    for p in [dirs["store"], dirs["claims"], dirs["gates"]] + [fams[f] for f in write]:
        os.makedirs(p, exist_ok=True)
    pj = os.path.join(anchor, "placement.json")
    if rec is None or (go and not rec.get("corpus")):
        jdump({"families": fams, "fs": fs, "mounts": dirs["mount"], "corpus": bool(go or (rec or {}).get("corpus")),
               "created": (rec or {}).get("created") or time.strftime("%Y-%m-%dT%H:%M:%S"),
               "note": "placement is not part of the instrument (not in the config sha1); every shard's rows.json "
                       "records each family file's name, size and sha1"}, pj)
    return dirs


def check_space_for_write(dirs, fam_bytes):
    """fam_bytes: family -> bytes about to be written. Per mount: free space after the write must stay at or above the
    mount's keep-free margin, else DiskLow (the worker stops; the next launch resumes once space is made)."""
    need = {}
    for fam, b in fam_bytes.items():
        m = dirs["mount"][fam]
        need[m] = need.get(m, 0) + int(b)
    for m, b in need.items():
        fr = free_bytes(m)
        if fr - b < keep_free_bytes(m):
            raise DiskLow(f"{m}: {fr / 2 ** 30:.1f} GiB free, this shard needs {b / 2 ** 30:.2f} GiB, the margin is "
                          f"{keep_free_bytes(m) / 2 ** 30:.0f} GiB")


def refuse_corpus_without_go(anchor, n_stems):
    """Nothing reaches a corpus store (placement.json 'corpus': true), and nothing runs over more than 2 shards,
    without the approved driver's ATTN_PASS_GO=1."""
    pj = os.path.join(anchor, "placement.json")
    corpus = False
    if os.path.exists(pj):
        try:
            corpus = bool(json.load(open(pj)).get("corpus"))
        except Exception:                                                       # noqa: BLE001
            corpus = True                                                       # unreadable: treat as a corpus
    if (corpus or n_stems > 2) and os.environ.get("ATTN_PASS_GO") != "1":
        sys.exit(f"REFUSED: a corpus-scale run ({n_stems} shards into {anchor}) needs ATTN_PASS_GO=1, which only the "
                 f"approved driver's launch line sets; smokes use --out <folder> and at most 2 shards")


def stream_n_done(stem):
    """Frames the certified patch stream decoded for this shard (its rows.json), or None when it cannot be read. The
    pass must reproduce exactly that set (rows absent from a tar are absent for both)."""
    try:
        root = json.load(open(STREAM_INDEX)).get(stem)
        return int(json.load(open(os.path.join(root, stem + ".vitl.rows.json")))["n_done"]) if root else None
    except Exception:                                                           # noqa: BLE001
        return None


def identity_record(model_shas, moge_sha, device):
    return {"contract": CFG["contract"], "cfg_sha1": cfg_sha1(), "code_sha1": code_sha1(), "model_shas": model_shas,
            "moge_cfg_sha1_batch_normalised": moge_sha,
            "device_class": "cpu" if device == "cpu" else "gpu"}


def is_done(dirs, stem, n_rows, ident):
    """A shard is done when its rows.json (written last) exists, is complete, carries the current identity, and every
    family file it records exists in the store's placement with the recorded size (sha1: `verify`)."""
    rj = os.path.join(dirs["store"], stem + ".rows.json")
    if not os.path.exists(rj):
        return False
    try:
        rec = json.load(open(rj))
    except Exception:
        return False
    if rec.get("rows") != n_rows or rec.get("partial"):
        return False
    if not all(rec.get("identity", {}).get(k) == v for k, v in ident.items()):
        return False
    fams = rec.get("families") or {}
    if set(fams) != {"graph", *SHARD_FAMILIES}:
        return False
    for fam, info in fams.items():
        try:
            if os.path.getsize(family_path(dirs, fam, stem)) != info.get("bytes"):
                return False
        except OSError:
            return False
    return True


def proc_identity(pid):
    """(boot id, start time in clock ticks) of a live process, or None: a pid alone can be reused (after a reboot, or
    over days of other jobs), so a claim records both and a live pid with another identity is a stale claim."""
    try:
        with open(f"/proc/{int(pid)}/stat") as f:
            st = int(f.read().rsplit(")", 1)[1].split()[19])                    # field 22: starttime
        with open("/proc/sys/kernel/random/boot_id") as f:
            return f.read().strip(), st
    except (OSError, ValueError, IndexError):
        return None


def claim(dirs, stem, tag):
    """Atomic per-shard claim (O_EXCL, the stream's claim_stem logic): a claim whose process is gone (dead pid, or a
    live pid whose boot id / start time differ from the recorded ones) is taken over."""
    path = os.path.join(dirs["claims"], stem + ".claim")
    me = proc_identity(os.getpid())
    body = json.dumps({"pid": os.getpid(), "tag": tag, "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
                       "boot_id": me[0] if me else None, "start_ticks": me[1] if me else None})
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, body.encode())
            os.close(fd)
            return True
        except FileExistsError:
            try:
                other = json.load(open(path))
            except Exception:
                other = {}
            if other.get("pid") == os.getpid() and (other.get("start_ticks") in (None, me[1] if me else None)):
                return True
            try:
                pid = int(other.get("pid"))
            except (TypeError, ValueError):
                pid = None
            if pid is None or pid <= 0:                  # being written right now, or a writer died mid-write
                try:
                    if time.time() - os.path.getmtime(path) < 60:
                        return False
                except FileNotFoundError:
                    continue
                alive = False
            else:
                try:
                    os.kill(pid, 0)
                    alive = True
                except ProcessLookupError:
                    alive = False
                except PermissionError:
                    return False
            if alive:
                ident = proc_identity(other.get("pid"))
                if other.get("start_ticks") is None or ident == (other.get("boot_id"), other.get("start_ticks")):
                    return False                                                # the claimant is still running
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
    return False


def release(dirs, stem):
    try:
        os.unlink(os.path.join(dirs["claims"], stem + ".claim"))
    except FileNotFoundError:
        pass


def family_meta(fam, stem):
    base = {"stem": stem, "family": fam, "contract": CFG["contract"], "cfg_sha1": cfg_sha1(), "layers": CFG["layers"]}
    if fam == "graph":
        base.update(node_fields=NODE_FIELDS, pairs=PAIRS, camera_fields=CAMERA_FIELDS, sources=SOURCES,
                    fov_sources=FOV_SOURCES, metric_tiers=CFG["metric_tiers"], cam_flags=CAM_FLAG,
                    node_flags=NODE_FLAG,
                    gravity_sources=GRAVITY_SOURCES,
                    cpu_pilot_amendment=CFG["cpu_pilot_amendment"],
                    derived_fragmentation=("fragmentation_geometry(unpack_labels(labels)[row, layer], depth): exact "
                                           "piece count, largest-piece share, centroid and box from labels"),
                    depth_dispersion=("node_logdepth_mad = 1.4826*MAD(log z); node_logdepth_iqr = Q75-Q25(log z); "
                                      "fp16, NaN for a missing node or a node without depth"),
                    head_dispersion=("attn_pp_head_sd = population std over 16 heads at the stored depth-3 slots; "
                                     "attn_cls retains all 16 heads"))
    elif fam in ("raw", "aligned"):
        k = "raw" if fam == "raw" else "al"
        base["arrays"] = (f"vec_{k}_q (N, layers, {NSLOT} parts, {D}) int8 + vec_{k}_s (N, layers, {NSLOT}) fp16 scale; "
                          f"part j of layer i = slot j of that layer's labels (depth {DEPTH}); a parent's vector = "
                          f"the count-weighted mean of its children; rows_done as in the graph file")
        base["vector"] = CFG["vectors"][fam]
    elif fam == "grid":
        base["arrays"] = ("moge_depth33 fp16 (inf = < 50 % valid), moge_valid33 uint8 (share x255), moge_normal33 int8 "
                          "(x127, OpenCV camera axes)")
    elif fam == "sample":
        base["arrays"] = "rows int32: the shard's fit-sample rows (the word stage's reference is built from them)"
    return base


def write_shard(dirs, stem, fam_arrays, rows_rec, check_space=True):
    """Atomic writes (tmp + rename per file): the sample, raw, aligned and grid files, then the graph file, then
    rows.json LAST with every family file's name, size and sha1. A shard killed mid-write has no (new) rows.json and is
    simply redone. The drive of every family is checked against its keep-free margin first (DiskLow)."""
    order = [f for f in SHARD_FAMILIES if f in fam_arrays] + ["graph"]
    if check_space:
        check_space_for_write(dirs, {f: sum(np.asarray(v).nbytes for v in fam_arrays[f].values()) + (1 << 16)
                                     for f in order})
    rows_rec["families"] = {}
    for fam in order:
        p = family_path(dirs, fam, stem)
        if dirs["fs"].get(fam) in EXFAT_FS:
            check_folder_capacity({os.path.dirname(p): [fam]}, N_SHARDS)
        sha, size = write_packed(p, fam_arrays[fam], meta=family_meta(fam, stem))
        rows_rec["families"][fam] = {"file": os.path.basename(p), "bytes": size, "sha1": sha}
    rows_rec["store_sha1"] = rows_rec["families"]["graph"]["sha1"]
    rows_rec["placement"] = {f: family_dir(dirs, f) for f in order}
    rows_rec["saved_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    jdump(rows_rec, os.path.join(dirs["store"], stem + ".rows.json"))


# ================================================================================================ geometry lookup
def manifest_rows_for(stem, keys=None):
    """(sample_key, image_type) -> (source, fov) for one shard, from the v2 manifest (embedding_file = <stem>.pt)."""
    import pyarrow.compute as pc
    import pyarrow.dataset as ds
    t = ds.dataset(MANIFEST).to_table(columns=["sample_key", "image_type", "source", "fov"],
                                      filter=pc.field("embedding_file") == f"{stem}.pt").to_pydict()
    out = {}
    for sk, it, src, fov in zip(t["sample_key"], t["image_type"], t["source"], t["fov"]):
        out[(sk, it)] = (src, None if fov is None or fov != fov else float(fov))
    return out


def prefetch_tar(tar_path, wanted, depth, row_key=None):
    """One background thread reads the tar sequentially (streaming mode, like the stream) and decodes each wanted member
    once; the main thread takes (row, chw, wh, lens, meta) items from a bounded queue, so reading and decoding overlap
    the device work. lens = lens_fov() of the frame's own <sample_key>.meta.json in the same tar (Mapillary sequence /
    expansion tars write it right after the key's images: undistort_seq.py:96-117, undistort_expansion.py:84-111), or
    None. A key's decoded images wait (at most two) until its meta.json or the next key arrives; a meta.json that comes
    first is kept for its key. row_key: row -> (sample_key, image_type); None disables the meta lookup. None marks the
    end; ('error', exc) forwards a reader failure. The reader stops at the next member once `stop` is set."""
    import queue
    import tarfile
    q, stop = queue.Queue(maxsize=depth), threading.Event()
    keys_wanted = {k for k, _ in row_key.values()} if row_key else set()

    def put(item):
        while True:
            try:
                q.put(item, timeout=1.0)
                return
            except queue.Full:
                if stop.is_set():                # nobody is reading any more: drop it and let the thread end
                    return

    def emit(items, meta):
        for r, chw, wh in items:
            put((r, chw, wh, lens_fov(meta, row_key[r][1]) if row_key else None, meta if row_key else None))

    def reader():
        buf_key, buf, metas = None, [], {}
        try:
            with tarfile.open(tar_path, "r|") as tf:
                for m in tf:
                    if stop.is_set():
                        break
                    if not m.isfile():
                        continue
                    if row_key and m.name.endswith(".meta.json"):
                        k = m.name[:-len(".meta.json")]
                        if k not in keys_wanted:
                            continue
                        try:
                            meta = json.loads(tf.extractfile(m).read())
                        except Exception:                                    # noqa: BLE001
                            meta = None
                        if k == buf_key:
                            emit(buf, meta)
                            buf_key, buf = None, []
                        else:
                            if buf:
                                emit(buf, None)
                                buf_key, buf = None, []
                            metas = {k: meta}
                        continue
                    r = wanted.get(m.name)
                    if r is None:
                        continue
                    item = decode_one((r, tf.extractfile(m).read()))
                    if not row_key:
                        emit([item], None)
                        continue
                    k = row_key[r][0]
                    if k in metas:
                        emit([item], metas[k])
                        continue
                    if k != buf_key:
                        if buf:
                            emit(buf, None)
                        buf_key, buf, metas = k, [], {}
                    buf.append(item)
                if buf and not stop.is_set():
                    emit(buf, None)
        except Exception as e:                                               # noqa: BLE001
            put(("error", e, None, None, None))
        finally:
            put(None)
    threading.Thread(target=reader, daemon=True).start()
    return q, stop


def drain_reader(q, stop, wait_s=30.0):
    """Stop a prefetch reader early (partial smoke or a failed shard) and let its thread exit."""
    import queue
    stop.set()
    t0 = time.time()
    while time.time() - t0 < wait_s:
        try:
            if q.get(timeout=1.0) is None:
                return
        except queue.Empty:
            continue


def jpeg_size(b):
    from PIL import Image
    return Image.open(io.BytesIO(b)).size


def decode_one(args):
    """The stream's _decode plus the stored image size (needed for the crop's FOV); one read, one decode."""
    import extract_vitl_patch_stream as X
    row, b = args
    r, chw = X._decode((row, b))
    try:
        wh = jpeg_size(b) if chw is not None else None
    except Exception:
        wh = None
    return r, chw, wh


# ================================================================================================ identity gates
def gate_models(model_shas, moge_rec, device):
    """Gate 1 (weights + bridge module = the certified stream's) and gate 3a (MoGe-3 config = the registered t1369_r1,
    batch aside; checkpoint sha256 and code commits are checked inside depth_reliability.load_moge)."""
    st = json.load(open(RUN_MANIFEST_STREAM))["model_shas"]
    res = {"stream_model_shas": st, "pass_model_shas": model_shas,
           "weights_equal_stream": all(model_shas.get(k) == st.get(k) for k in ("head_sha1", "backbone_sha1",
                                                                                "bridge_module_sha1")),
           "hub_copies_intact": hub_copy_check(),
           "moge_cfg_sha1_batch_normalised": moge_rec["moge_cfg_sha1_batch_normalised"],
           "moge_cfg_equal_adopted": moge_rec["moge_cfg_sha1_batch_normalised"] == CFG["moge"]["adopted_cfg_sha1"],
           "moge_ckpt_sha256": moge_rec.get("ckpt_sha256"), "moge_commit": moge_rec.get("moge_commit")}
    res["pass"] = bool(res["weights_equal_stream"] and all(res["hub_copies_intact"].values())
                       and res["moge_cfg_equal_adopted"])
    return res


def cos_rows(a, b):
    a = np.asarray(a, np.float64).reshape(-1, np.shape(a)[-1])
    b = np.asarray(b, np.float64).reshape(-1, np.shape(b)[-1])
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-30)


def gate_stream_compare(pairs):
    """pairs: list of (name, pass array, reference array). Cosine per row; floors from CFG['gates']."""
    g = CFG["gates"]
    res = {}
    ok = True
    for name, a, b in pairs:
        c = cos_rows(a, b)
        res[name] = {"n": int(c.size), "cos_median": float(np.median(c)), "cos_min": float(c.min())}
        ok &= res[name]["cos_median"] >= g["stream_cos_median"] and res[name]["cos_min"] >= g["stream_cos_min"]
    res["pass"] = bool(ok)
    return res


def gate_moge_compare(pd_pass, ref_npz_path, run_name):
    """Gate 3b: the pass's 33x33 cell depths vs the stored reliability run at the adopted setting."""
    z = np.load(ref_npz_path)
    ref = z[f"patch_{run_name}"].astype(np.float64)
    both = np.isfinite(ref) & np.isfinite(pd_pass)
    agree = float((call3(pd_pass, 1.25) == z[f"call_k1.25_{run_name}"]).mean())
    lr = float(np.median(np.abs(np.log(pd_pass[both] / ref[both])))) if both.any() else 0.0
    g = CFG["gates"]
    return {"zone_agree": agree, "median_abs_ln_ratio": lr, "n_finite_cells": int(both.sum()),
            "pass": bool(agree >= g["moge_zone_agree"] and lr <= g["moge_ln_ratio_median"])}


# ================================================================================================ text vectors
def family_paths(family):
    if family == "measured":
        return {"vocab": os.path.join(MEASURED_DIR, "vocabulary.parquet"),
                "vocab_meta": os.path.join(MEASURED_DIR, "vocabulary_meta.json"),
                "templated": os.path.join(MEASURED_DIR, "text_patch_matrix.npy")}
    return {"vocab": os.path.join(OPEN_VOCAB_DIR, "vocabulary.parquet"),
            "vocab_meta": os.path.join(OPEN_VOCAB_DIR, "vocabulary_meta.json"),
            "templated": os.path.join(TEXTVEC_DIR, "open_templated_{sha}.npy")}


def load_terms(family):
    import pandas as pd
    return [str(t) for t in pd.read_parquet(family_paths(family)["vocab"], columns=["term"]).term]


def textvec_path(family, form, vsha):
    if family == "measured" and form == "templated":
        return family_paths("measured")["templated"]
    return os.path.join(TEXTVEC_DIR, f"{family}_{form}_{vsha[:12]}.npy")


def load_text_matrix(family, form):
    """The (V, 1024) patch-space text matrix of one family and form, REFUSED unless its meta carries the sha1 of the
    vocabulary currently on disk (F17). Returns (terms, T float32 L2-normed, record)."""
    terms = load_terms(family)
    vs = vocab_sha1(terms)
    p = textvec_path(family, form, vs)
    mp = p.replace(".npy", "_meta.json")
    if not (os.path.exists(p) and os.path.exists(mp)):
        raise FileNotFoundError(f"text matrix missing for {family}/{form} (vocab {vs[:8]}): run `textvec`")
    meta = json.load(open(mp))
    if meta.get("vocab_sha1") != vs:
        raise RuntimeError(f"F17: {os.path.basename(p)} was built for vocabulary {str(meta.get('vocab_sha1'))[:8]}, "
                           f"the vocabulary on disk is {vs[:8]}: rebuild the text matrix")
    T = np.load(p).astype(np.float32)
    if T.shape[0] != len(terms):
        raise RuntimeError(f"F17: {os.path.basename(p)} has {T.shape[0]} rows, vocabulary {len(terms)}")
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-6)
    return terms, T, {"family": family, "form": form, "vocab_sha1": vs, "matrix": p,
                      "matrix_sha1": sha1_file(p), "n_terms": len(terms)}


def encode_texts(torch, model, tok, texts, device, batch, truncate=True):
    """model.encode_text on the patch half, L2-normalised per text. truncate=True cuts each batch after its longest
    end token (the text tower is causal with argmax pooling: identical in real arithmetic)."""
    toks = tok.tokenize(texts)                                   # (n, 77), the tokenizer's own context length
    eot = toks.argmax(-1)
    order = np.argsort(eot.numpy(), kind="stable")
    out = np.zeros((len(texts), D), np.float32)
    with torch.no_grad():
        for s in range(0, len(texts), batch):
            ii = order[s:s + batch]
            tt = toks[ii]
            if truncate:
                tt = tt[:, :int(eot[ii].max()) + 1]
            E = model.encode_text(tt.to(device)).float()
            half = E.shape[-1] // 2
            out[ii] = torch.nn.functional.normalize(E[:, half:], dim=-1).cpu().numpy()
    return out


def build_text_matrix(torch, model, tok, terms, templates, device, batch):
    """dinotxt_bridge.embed_texts semantics: per template L2 -> mean over templates -> L2 (patch half)."""
    acc = np.zeros((len(terms), D), np.float64)
    for tp in templates:
        acc += encode_texts(torch, model, tok, [tp.format(t) for t in terms], device, batch)
    acc /= np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-12)
    return acc.astype(np.float32)


# ================================================================================================ open vocabulary
def build_open_vocabulary():
    import regex
    import pandas as pd
    sys.path.insert(0, os.path.join(R, "tools", "dinov3"))
    from dinov3.eval.text.tokenizer import get_tokenizer
    from dinov3.thirdparty.CLIP.clip.simple_tokenizer import basic_clean, whitespace_clean
    snap = glob.glob(SNAP_GLOB)[0]
    bpe = glob.glob(snap + "/bpe_simple_vocab*.gz")[0]
    tok = get_tokenizer(bpe)
    norm = lambda s: whitespace_clean(basic_clean(s)).lower()    # noqa: E731  (the tokenizer's own cleaning)
    letters = regex.compile(r"^\p{L}+$")
    has_letter = regex.compile(r"\p{L}")
    src = {}
    ww = []
    for t, i in tok.encoder.items():
        if not t.endswith("</w>"):
            continue
        try:
            s = bytearray([tok.byte_decoder[c] for c in t[:-4]]).decode("utf-8")
        except Exception:
            continue
        if letters.match(s) and tok.encode(s) == [i]:
            ww.append(s)
    src["dinotxt_bpe_whole_words"] = ww
    raw = [ln.rstrip("\n") for ln in open(DICT_WORDS, encoding="utf-8")]
    src["scowl_wamerican"] = [x for x in raw if x and not x.endswith("'s")]
    lem = []
    for line in open(TIMM_LEMMAS, encoding="utf-8"):
        _, lems = line.rstrip("\n").split("\t")
        lem += [x.strip() for x in lems.split(",") if x.strip()]
    src["wordnet_imagenet21k_lemmas"] = lem
    bits = {"dinotxt_bpe_whole_words": 1, "scowl_wamerican": 2, "wordnet_imagenet21k_lemmas": 4}
    terms = {}
    dropped = {k: 0 for k in bits}
    for k, lst in src.items():
        for x in lst:
            n = norm(x)
            if not n or not has_letter.search(n):
                dropped[k] += 1
                continue
            terms[n] = terms.get(n, 0) | bits[k]
    order = sorted(terms)
    df = pd.DataFrame({"term": order, "sources": [terms[t] for t in order],
                       "multiword": [" " in t for t in order],
                       "n_bpe_tokens": [len(tok.encode(t)) for t in order]})
    df["term_id"] = np.arange(len(df))
    os.makedirs(os.path.join(OPEN_VOCAB_DIR, "sources"), exist_ok=True)
    copies = {}
    import shutil
    for name, p in (("bpe_simple_vocab_16e6.txt.gz", bpe), ("american-english", DICT_WORDS),
                    ("imagenet_synset_to_lemma.txt", TIMM_LEMMAS)):
        dst = os.path.join(OPEN_VOCAB_DIR, "sources", name)
        shutil.copyfile(p, dst)
        copies[name] = {"from": os.path.realpath(p), "sha1": sha1_file(dst), "bytes": os.path.getsize(dst)}
    df.to_parquet(os.path.join(OPEN_VOCAB_DIR, "vocabulary.parquet"), index=False)
    vs = vocab_sha1(order)
    meta = {"vocab_sha1": vs, "n_terms": len(order), "n_multiword": int(df.multiword.sum()),
            "per_source_raw": {k: len(v) for k, v in src.items()},
            "per_source_after_merge": {k: int(((df.sources & b) > 0).sum()) for k, b in bits.items()},
            "only_in_source": {k: int((df.sources == b).sum()) for k, b in bits.items()},
            "dropped_no_letter": dropped, "rules": CFG["open_vocab"], "source_files": copies,
            "tokenizer": {"bpe": os.path.basename(bpe), "n_entries": len(tok.encoder)},
            "order": "sorted by the normalised term (code-point order)", "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    jdump(meta, os.path.join(OPEN_VOCAB_DIR, "vocabulary_meta.json"))
    return meta


# ================================================================================================ words: scoring
def l2n(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def size_band(n):
    return (np.searchsorted(CFG["words"]["size_band_edges"], np.asarray(n), side="right") - 1).astype(np.int64)


def stratum_keys(layer, depth, band):
    """Finest -> coarsest stratum keys of a node: (layer, depth, size band), (layer, depth), (layer,), ()."""
    return [(int(layer), int(depth), int(band)), (int(layer), int(depth)), (int(layer),), ()]


def gaussian_like(X, n, rng, norms=None):
    """n draws with X's mean and covariance (eigendecomposition of the sample covariance, fp64); each rescaled to a
    norm drawn from `norms` when given (the equal-norm node null)."""
    X = np.asarray(X, np.float64)
    mu = X.mean(0)
    Xc = X - mu
    C = (Xc.T @ Xc) / max(len(X) - 1, 1)
    ev, U = np.linalg.eigh(C)
    ev = np.clip(ev, 0, None)
    Y = mu + (rng.standard_normal((n, len(ev))) * np.sqrt(ev)) @ U.T
    if norms is not None:
        Y *= (rng.choice(norms, n) / np.maximum(np.linalg.norm(Y, axis=1), 1e-12))[:, None]
    return Y.astype(np.float32)


class FamilyForm:
    """One vocabulary family in one form: the F17-checked text matrix, centred with the family's own text mean
    (channel-B Amendment 2), and a random dictionary drawn with the same mean and covariance (the vocabulary null)."""

    def __init__(self, torch, family, form, rng, dev="cpu"):
        self.family, self.form, self.name = family, form, f"{family}.{form}"
        self.terms, T, self.rec = load_text_matrix(family, form)
        Tt = torch.from_numpy(T).to(dev)
        self.mu_txt = Tt.mean(0)
        self.Tc = l2n(Tt - self.mu_txt)
        R_ = gaussian_like(T, CFG["words"]["vocab_null"]["n"], rng)
        self.Rc = l2n(l2n(torch.from_numpy(R_).to(dev)) - self.mu_txt)


def term_stats(torch, Xc, TT, chunk=512):
    """Per-term reference statistics over the reference nodes, chunked: zscore -> (mean, sd); csls -> (mean of the
    top-k similarities, None)."""
    W = CFG["words"]
    n, V = Xc.shape[0], TT.shape[0]
    if W["hubness"] == "zscore":
        s1 = torch.zeros(V, dtype=torch.float64, device=Xc.device)
        s2 = torch.zeros(V, dtype=torch.float64, device=Xc.device)
        for i in range(0, n, chunk):
            C = Xc[i:i + chunk] @ TT.T
            s1 += C.sum(0, dtype=torch.float64)
            s2 += (C * C).sum(0, dtype=torch.float64)
        m = s1 / n
        sd = torch.sqrt(torch.clamp(s2 / n - m * m, min=1e-12))
        return m.float(), sd.float().clamp_min(1e-6)
    kk = min(W["csls_k"], n)
    top = None
    for i in range(0, n, chunk):
        C = Xc[i:i + chunk] @ TT.T
        t = C.topk(min(kk, C.shape[0]), dim=0).values
        top = t if top is None else torch.cat([top, t]).topk(kk, dim=0).values
    return top.mean(0), None


def node_rx(C):
    """CSLS r_x: the mean of each node's csls_k largest cosines to the vocabulary's (centred) terms."""
    return C.topk(min(CFG["words"]["csls_k"], C.shape[1]), dim=1).values.mean(1)


def hub_correct(C, st, rx=None):
    """Hubness-corrected scores from the cosines C (nodes x terms). zscore: (C - mean_t) / sd_t. csls: the standard
    2 C - r_x - r_t; r_x from C itself unless given (the random dictionary takes the node's r_x against the REAL
    vocabulary, so its shares compare like with like)."""
    m, s = st
    if s is not None:                                                   # zscore
        return (C - m) / s
    if rx is None:
        rx = node_rx(C)
    return 2 * C - m[None, :] - rx[:, None]


def score_matrix(Xc, Tc, st):
    """Hubness-corrected scores of centred node vectors against centred text vectors."""
    return hub_correct(Xc @ Tc.T, st)


class Reference:
    """The size-matched node reference (fit-sample nodes) per stratum key, resolved finest-first (>= min_ref nodes),
    'all' as the last resort (flagged). Statistics are built lazily per key and cached."""

    def __init__(self, torch, ref_X, ref_layer, ref_depth, ref_n, ffs, rng, dev="cpu"):
        self.torch, self.ffs, self.rng, self.dev = torch, ffs, rng, dev
        self.ref_X = ref_X                       # float16 or float32; each key's subset is cast when used
        band = size_band(ref_n)
        self.by = {}
        for i, (lay, dep, b) in enumerate(zip(ref_layer, ref_depth, band)):
            for key in stratum_keys(lay, dep, b):
                self.by.setdefault(key, []).append(i)
        self.stats = {}

    def resolve(self, layer, depth, band):
        keys = stratum_keys(layer, depth, band)
        for key in keys:
            if len(self.by.get(key, [])) >= CFG["words"]["min_ref"]:
                return key, False
        return keys[-1], True

    def get(self, key):
        if key in self.stats:
            return self.stats[key]
        torch, W = self.torch, CFG["words"]
        # each key draws from its own seeded generator, so its subsample and node null do not depend on the order in
        # which keys are first requested (reading order, resume, which shards come first)
        krng = np.random.default_rng(int(hashlib.sha1(f"{key}|{W['seed']}".encode()).hexdigest()[:12], 16))
        idx = np.asarray(self.by.get(key, []))
        if len(idx) > W["n_ref_max"]:
            idx = np.sort(krng.choice(idx, W["n_ref_max"], replace=False))
        Xr = np.asarray(self.ref_X[idx], np.float32)
        Xn = l2n(torch.from_numpy(Xr).to(self.dev))
        mu = Xn.mean(0)
        Xc = l2n(Xn - mu)
        st = {"n_ref": int(len(idx)), "mu_img": mu, "ff": {}}
        Yn = torch.from_numpy(gaussian_like(Xr, W["node_null"]["n"], krng,
                                            np.linalg.norm(Xr.astype(np.float64), axis=1))).to(self.dev)
        Yc = l2n(l2n(Yn) - mu)
        for ff in self.ffs:
            s = {"real": term_stats(torch, Xc, ff.Tc), "null_dict": term_stats(torch, Xc, ff.Rc)}
            tops = []
            for i in range(0, len(Yc), 512):
                tops.append(score_matrix(Yc[i:i + 512], ff.Tc, s["real"]).topk(W["top_k"], dim=1).values)
            s["node_null_rank"] = torch.cat(tops)                       # (n_null, K), descending per null node
            st["ff"][ff.name] = s
        self.stats[key] = st
        return st


def score_nodes(torch, X, keys, ffs, ref):
    """X (n, 1024) raw aligned node vectors; keys: the resolved stratum key per node. Returns per family-form dict of
    ids (n,K) int32, score (n,K) (the hubness-corrected score: CSLS by default), p_node (n,K) (rank-matched node
    null), share_vocab (n,K) (random dictionary)."""
    W = CFG["words"]
    K = W["top_k"]
    n = len(X)
    out = {ff.name: {"ids": np.zeros((n, K), np.int32), "score": np.zeros((n, K), np.float32),
                     "p_node": np.zeros((n, K), np.float32), "share_vocab": np.zeros((n, K), np.float32)}
           for ff in ffs}
    groups = {}
    for i, k in enumerate(keys):
        groups.setdefault(k, []).append(i)
    for key, ii in groups.items():
        st = ref.get(key)
        for s0 in range(0, len(ii), W["node_chunk"]):
            sel = np.asarray(ii[s0:s0 + W["node_chunk"]])
            Xc = l2n(l2n(torch.from_numpy(np.asarray(X[sel], np.float32)).to(st["mu_img"].device)) - st["mu_img"])
            for ff in ffs:
                s = st["ff"][ff.name]
                C = Xc @ ff.Tc.T
                rx = node_rx(C) if s["real"][1] is None else None           # csls: the node's r_x, real vocabulary
                top = hub_correct(C, s["real"], rx).topk(K, dim=1)
                zt = top.values
                zr = hub_correct(Xc @ ff.Rc.T, s["null_dict"], rx)
                share = (zr[:, None, :] >= zt[:, :, None]).float().mean(-1)
                nr = s["node_null_rank"]
                pn = ((nr[None, :, :] >= zt[:, None, :]).float().sum(1) + 1.0) / (nr.shape[0] + 1.0)
                o = out[ff.name]
                o["ids"][sel] = top.indices.cpu().numpy().astype(np.int32)
                o["score"][sel] = zt.cpu().numpy()
                o["p_node"][sel] = pn.cpu().numpy()
                o["share_vocab"][sel] = share.cpu().numpy()
    return out


# ================================================================================================ words: store readers
def shard_nodes(dirs, stem, only_rows=None, depths_all=None, depths_sample=None):
    """Node vectors of one shard for the word stage, vectorised, from the stored aligned vectors of every part of every
    frame (full layout, 23:13 (1)) and the label counts: a parent = the count-weighted mean of its children. Nodes of
    depths `depths_all` for the done frames outside the fit sample, `depths_sample` for fit-sample frames (defaults:
    the configured node set, CFG words.node_depths_*; `ondemand` passes others). Empty nodes are skipped.
    Returns X float32 (m, 1024) and a dict of per-node arrays: row, layer, depth, heap, n, fit_sample."""
    W = CFG["words"]
    depths_all = W["node_depths_all_frames"] if depths_all is None else list(depths_all)
    depths_sample = W["node_depths_fit_sample"] if depths_sample is None else list(depths_sample)
    arr, _ = read_packed(family_path(dirs, "graph", stem))
    L = len(CFG["layers"])
    lays = np.asarray(CFG["layers"])
    done = np.flatnonzero(np.asarray(arr["rows_done"]))
    if only_rows is not None:
        done = np.intersect1d(done, np.asarray(sorted(only_rows), np.int64))
    X, meta = [], {k: [] for k in ("row", "layer", "depth", "heap", "n", "fit_sample")}
    n = len(done)
    if not n:
        return np.zeros((0, D), np.float32), {k: np.zeros(0, np.int64) for k in meta}
    va, _ = read_packed(family_path(dirs, "aligned", stem))
    lab = unpack_labels(np.asarray(arr["labels"])[done], L).astype(np.int64)      # (n, L, 1089)
    off = (np.arange(n)[:, None] * L + np.arange(L)[None, :])[..., None] * NSLOT
    cnt = np.bincount((off + lab).ravel(), minlength=n * L * NSLOT).reshape(n, L, NSLOT).astype(np.float64)
    v3 = dequant8(np.asarray(va["vec_al_q"])[done], np.asarray(va["vec_al_s"])[done])  # (n, L, 8, D)
    par = children_to_parents(v3, cnt)
    srows = sample_rows_of(dirs, stem)
    is_s = np.isin(done, np.asarray(sorted(srows), np.int64))

    def emit(vecs, counts, rows, d, fit):
        # vecs (k, L, 2**d, D); counts (k, L, 2**d)
        k = len(rows)
        if not k:
            return
        rr = np.repeat(rows, L * 2 ** d)
        ll = np.tile(np.repeat(lays, 2 ** d), k)
        jj = np.tile(np.arange(2 ** d), k * L)
        cc = counts.reshape(-1)
        ok = cc > 0
        X.append(np.asarray(vecs, np.float32).reshape(-1, D)[ok])
        meta["row"].append(rr[ok]); meta["layer"].append(ll[ok]); meta["depth"].append(np.full(ok.sum(), d))
        meta["heap"].append(2 ** d - 1 + jj[ok]); meta["n"].append(cc[ok])
        meta["fit_sample"].append(np.full(ok.sum(), fit))
    for sel, depths, fit in ((~is_s, depths_all, False), (is_s, depths_sample, True)):
        if sel.any():
            for d in depths:
                emit(par[d][0][sel], par[d][1][sel], done[sel], d, fit)
    if not X:
        return np.zeros((0, D), np.float32), {k: np.zeros(0, np.int64) for k in meta}
    return np.concatenate(X).astype(np.float32), {k: np.concatenate(v) for k, v in meta.items()}


def sample_rows_of(dirs, stem):
    sp = family_path(dirs, "sample", stem)
    return set(np.asarray(read_packed(sp, mmap=False)[0]["rows"]).tolist()) if os.path.exists(sp) else set()


def node_set_record(depths_all=None, depths_sample=None):
    W = CFG["words"]
    return {"all_frames": list(W["node_depths_all_frames"] if depths_all is None else depths_all),
            "fit_sample": list(W["node_depths_fit_sample"] if depths_sample is None else depths_sample)}


def words_meta_record(ffs, ref_sha, dirs, stem, node_set=None):
    rj = os.path.join(dirs["store"], stem + ".rows.json")
    return {"families": {ff.name: ff.rec for ff in ffs}, "reference_sha1": ref_sha, "cfg_sha1": cfg_sha1(),
            "code_sha1": code_sha1(), "store_rows_sha1": sha1_file(rj), "seed": CFG["words"]["seed"],
            "hubness": CFG["words"]["hubness"], "top_k": CFG["words"]["top_k"],
            "node_set": node_set or node_set_record()}


def words_path(words_dir, stem):
    return os.path.join(words_dir, stem + FAMILIES["words"]["ext"])


def read_words(words_dir, stem, family, form):
    """The reader: refuses (RuntimeError) unless the vocabulary and text matrix on disk are the ones the word file was
    scored against (F17). The file's record sits in its own header. Returns a list of dicts (node + verbatim terms,
    scores, null shares)."""
    p = words_path(words_dir, stem)
    meta = read_packed_meta(p)["record"]
    name = f"{family}.{form}"
    rec = meta["families"][name]
    terms = load_terms(family)
    cur = vocab_sha1(terms)
    if cur != rec["vocab_sha1"]:
        raise RuntimeError(f"F17 REFUSED: {stem} words for {name} were scored against vocabulary "
                           f"{rec['vocab_sha1'][:8]}, the vocabulary on disk is {cur[:8]} -- RESCORE NEEDED")
    if sha1_file(rec["matrix"]) != rec["matrix_sha1"]:
        raise RuntimeError(f"F17 REFUSED: text matrix {rec['matrix']} changed since scoring -- RESCORE NEEDED")
    arr, _ = read_packed(p)
    ids = np.asarray(arr[f"{name}.ids"])
    if ids.size and (ids.min() < 0 or ids.max() >= len(terms)):
        raise RuntimeError("word ids outside the vocabulary")
    out = []
    for i in range(len(ids)):
        out.append({"row": int(arr["node_row"][i]), "layer": int(arr["node_layer"][i]), "heap": int(arr["node_heap"][i]),
                    "n_patches": int(arr["node_n"][i]), "hubness": meta["hubness"],
                    "terms": [terms[j] for j in ids[i]],
                    "score": np.asarray(arr[f"{name}.score"][i], np.float32).tolist(),
                    "p_node": np.asarray(arr[f"{name}.p_node"][i], np.float32).tolist(),
                    "share_vocab": np.asarray(arr[f"{name}.share_vocab"][i], np.float32).tolist()})
    return out


def staleness(words_dir):
    """'RESCORE NEEDED' when any family's vocabulary on disk differs from the one the words were scored against."""
    mp = os.path.join(words_dir, "words_meta.json")
    if not os.path.exists(mp):
        return {"status": "no words yet"}
    meta = json.load(open(mp))
    res = {"status": "current", "families": {}}
    for name, rec in meta["families"].items():
        fam = name.split(".")[0]
        try:
            cur = vocab_sha1(load_terms(fam))
        except Exception as e:                                               # noqa: BLE001
            cur = f"unreadable ({e})"
        res["families"][name] = {"scored": rec["vocab_sha1"], "on_disk": cur}
        if cur != rec["vocab_sha1"]:
            res["status"] = "RESCORE NEEDED"
    return res


def ref_pool_update(pool, X, M, prio, cap):
    """Bottom-k reference sampling per finest stratum key: keep the `cap` nodes with the smallest priority. Uniform within
    a key and independent of the order the shards arrive in (the battery checks the order independence)."""
    code = M["layer"].astype(np.int64) * 1000 + M["depth"] * 100 + size_band(M["n"])
    for c in np.unique(code):
        ii = np.flatnonzero(code == c)
        old = pool.get(int(c))
        P_ = np.concatenate([old[0], prio[ii]]) if old else prio[ii]
        X_ = np.concatenate([old[1], X[ii].astype(np.float16)]) if old else X[ii].astype(np.float16)
        N_ = np.concatenate([old[2], M["n"][ii]]) if old else M["n"][ii]
        if len(P_) > cap:
            k = np.argpartition(P_, cap)[:cap]
            P_, X_, N_ = P_[k], X_[k], N_[k]
        o = np.argsort(P_, kind="stable")
        pool[int(c)] = (P_[o], X_[o], N_[o])


def run_words(torch, dirs, stems, allow_partial=False, device="cpu", row_chunk=2048, words_dir=None, depths_all=None,
              depths_sample=None):
    """The final automatic stage. Refuses without current text matrices (F17) or when a shard is not done under the
    current config (unless allow_partial: smoke stores). Reference = fit-sample nodes of the listed shards, always at
    the configured fit-sample depths (so another node set, `ondemand`, is scored against the SAME reference). One
    packed file per shard in words_dir (default: the store's words family), its record in the file's header."""
    W = CFG["words"]
    t0 = time.perf_counter()
    words_dir = words_dir or dirs["words"]
    node_set = node_set_record(depths_all, depths_sample)
    rng = np.random.default_rng(W["seed"])
    dev = "cpu" if device == "cpu" else device
    ffs = [FamilyForm(torch, fam, form, rng, dev) for fam, spec in W["families"].items() for form in spec["forms"]]
    log("words: " + ", ".join(f"{f.name} ({f.rec['n_terms']:,} terms, vocab {f.rec['vocab_sha1'][:8]})" for f in ffs)
        + f"; hubness {W['hubness']}; node set {node_set} -> {words_dir}")
    for stem in stems:
        rj = os.path.join(dirs["store"], stem + ".rows.json")
        if not os.path.exists(rj):
            raise SystemExit(f"words REFUSED: {stem} has no rows.json (shard not done)")
        rr = json.load(open(rj))
        if not allow_partial and (rr.get("partial") or rr.get("identity", {}).get("cfg_sha1") != cfg_sha1()):
            raise SystemExit(f"words REFUSED: {stem} is partial or was made under another config")
    # the reference: fit-sample nodes, at most n_ref_max per finest stratum key, chosen by the smallest seeded
    # per-node priority (bottom-k: uniform within the key and independent of the order shards are read); fp16 in RAM
    cap = W["n_ref_max"]
    pool = {}
    for stem in stems:
        srows = sample_rows_of(dirs, stem)
        if not srows:
            continue
        X, M = shard_nodes(dirs, stem, only_rows=srows)
        seed = int(hashlib.sha1(f"{stem}|{W['seed']}".encode()).hexdigest()[:12], 16)
        ref_pool_update(pool, X, M, np.random.default_rng(seed).random(len(X)), cap)
    if not pool:
        raise SystemExit("words REFUSED: no fit-sample nodes to build the reference from")
    keys_sorted = sorted(pool)
    RX = np.concatenate([pool[c][1] for c in keys_sorted])
    RN = np.concatenate([pool[c][2] for c in keys_sorted])
    RL = np.concatenate([np.full(len(pool[c][1]), c // 1000) for c in keys_sorted])
    RD = np.concatenate([np.full(len(pool[c][1]), (c // 100) % 10) for c in keys_sorted])
    del pool                                                   # the corpus reference is ~4 GB in fp16: one copy only
    ref = Reference(torch, RX, RL, RD, RN, ffs, rng, dev)
    ref_sha = hashlib.sha1(RX.tobytes() + RL.tobytes() + RD.tobytes() + RN.tobytes() + cfg_sha1().encode()).hexdigest()
    t_ref0 = time.perf_counter() - t0
    tim = {"setup_s": t_ref0, "score_s": 0.0, "n_nodes": 0, "n_stems_resumed": 0}
    levels = {}
    for stem in stems:
        t1 = time.perf_counter()
        # resume: a shard whose word file was scored under the same reference, vocabularies, text matrices, config,
        # code, store rows and node set is kept as it is (the reference and every null are order-independent, so a
        # rescore would give the same bytes)
        wp = words_path(words_dir, stem)
        if os.path.exists(wp):
            try:
                old = read_packed_meta(wp).get("record", {})
                cur = words_meta_record(ffs, ref_sha, dirs, stem, node_set)
                if all(old.get(k) == v for k, v in cur.items()):
                    tim["n_stems_resumed"] += 1
                    for k_, v_ in old.get("reference_levels_used", {}).items():
                        levels[k_] = levels.get(k_, 0) + v_
                    continue
            except Exception:                                                   # noqa: BLE001
                pass
        stem_levels = {}
        arr_s, _ = read_packed(family_path(dirs, "graph", stem))
        done = np.flatnonzero(np.asarray(arr_s["rows_done"]))
        parts = {"node_row": [], "node_layer": [], "node_heap": [], "node_n": []}
        res_all = {ff.name: {k: [] for k in ("ids", "score", "p_node", "share_vocab")} for ff in ffs}
        below = 0
        for c0 in range(0, len(done), row_chunk):
            X, M = shard_nodes(dirs, stem, only_rows=set(done[c0:c0 + row_chunk].tolist()),
                               depths_all=node_set["all_frames"], depths_sample=node_set["fit_sample"])
            band = size_band(M["n"])
            keys = []
            cache = {}
            for lay, dep, b in zip(M["layer"], M["depth"], band):
                kk = (int(lay), int(dep), int(b))
                if kk not in cache:
                    cache[kk] = ref.resolve(*kk)
                key, bl = cache[kk]
                keys.append(key)
                below += bl
                levels[str(key)] = levels.get(str(key), 0) + 1
                stem_levels[str(key)] = stem_levels.get(str(key), 0) + 1
            res = score_nodes(torch, X, keys, ffs, ref)
            parts["node_row"].append(M["row"].astype(np.int32)); parts["node_layer"].append(M["layer"].astype(np.uint8))
            parts["node_heap"].append(M["heap"].astype(np.uint8)); parts["node_n"].append(M["n"].astype(np.uint16))
            for name, o in res.items():
                for k in o:
                    res_all[name][k].append(o[k])
        arr = {k: np.concatenate(v) if v else np.zeros(0) for k, v in parts.items()}
        for name, o in res_all.items():
            arr[f"{name}.ids"] = np.concatenate(o["ids"]) if o["ids"] else np.zeros((0, W["top_k"]), np.int32)
            for k in ("score", "p_node", "share_vocab"):
                arr[f"{name}.{k}"] = (np.concatenate(o[k]) if o[k] else np.zeros((0, W["top_k"]))).astype(np.float16)
        wm = words_meta_record(ffs, ref_sha, dirs, stem, node_set)
        wm.update(n_nodes=int(len(arr["node_row"])), n_nodes_reference_below_min=int(below),
                  reference_levels_used=stem_levels)
        m_w = mount_point(words_dir)                          # the keep-free margin holds for the words too
        need_w = sum(np.asarray(v).nbytes for v in arr.values()) + (1 << 16)
        if free_bytes(m_w) - need_w < keep_free_bytes(m_w):
            raise DiskLow(f"{m_w}: {free_bytes(m_w) / 2 ** 30:.1f} GiB free, the words of {stem} need "
                          f"{need_w / 2 ** 30:.3f} GiB, the margin is {keep_free_bytes(m_w) / 2 ** 30:.0f} GiB")
        write_packed(wp, arr, meta={"stem": stem, "family_forms": [f.name for f in ffs], "record": wm})
        tim["score_s"] += time.perf_counter() - t1
        tim["n_nodes"] += int(len(arr["node_row"]))
    tim["reference_stats_s_included_in_score"] = "per stratum key, built lazily on first use"
    meta = {"families": {f.name: f.rec for f in ffs}, "reference_sha1": ref_sha, "n_reference_nodes": int(len(RX)),
            "reference_levels_used": levels, "reference_keys_built": {str(k): v["n_ref"] for k, v in ref.stats.items()},
            "node_set": node_set, "cfg_words": W, "cfg_sha1": cfg_sha1(), "code_sha1": code_sha1(), "stems": stems,
            "timing": tim, "allow_partial": allow_partial, "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    jdump(meta, os.path.join(words_dir, "words_meta.json"))
    log(f"words done: {tim['n_nodes']} nodes in {tim['score_s']:.1f} s (+ setup {t_ref0:.1f} s)")
    return meta


def compare_words(dir_a, dir_b, stems, names):
    """Node-by-node comparison of two word folders over the nodes they share (same row, layer, heap): top-k ids equal
    and the largest score difference, per family-form; plus the nodes only one of them holds."""
    res = {"per_family_form": {}, "n_nodes_a": 0, "n_nodes_b": 0, "n_shared": 0, "only_a": 0, "only_b": {}}
    for stem in stems:
        A, _ = read_packed(words_path(dir_a, stem), mmap=False)
        B, _ = read_packed(words_path(dir_b, stem), mmap=False)
        ka = {(int(r), int(l_), int(h)): i for i, (r, l_, h) in enumerate(zip(A["node_row"], A["node_layer"],
                                                                                  A["node_heap"]))}
        kb = {(int(r), int(l_), int(h)): i for i, (r, l_, h) in enumerate(zip(B["node_row"], B["node_layer"],
                                                                                  B["node_heap"]))}
        shared = sorted(set(ka) & set(kb))
        res["n_nodes_a"] += len(ka)
        res["n_nodes_b"] += len(kb)
        res["n_shared"] += len(shared)
        res["only_a"] += len(set(ka) - set(kb))
        for k in set(kb) - set(ka):
            dd = int(math.log2(k[2] + 1))                          # heap 1-2 depth 1, 3-6 depth 2, 7-14 depth 3
            res["only_b"][f"depth{dd}"] = res["only_b"].get(f"depth{dd}", 0) + 1
        ia, ib = [ka[k] for k in shared], [kb[k] for k in shared]
        for nm in names:
            r = res["per_family_form"].setdefault(nm, {"n": 0, "ids_equal": 0, "score_maxabs": 0.0,
                                                       "p_node_maxabs": 0.0})
            if not shared:
                continue
            eq = (np.asarray(A[f"{nm}.ids"])[ia] == np.asarray(B[f"{nm}.ids"])[ib]).all(1)
            r["n"] += len(shared)
            r["ids_equal"] += int(eq.sum())
            for f_ in ("score", "p_node"):
                d = np.abs(np.asarray(A[f"{nm}.{f_}"], np.float32)[ia] - np.asarray(B[f"{nm}.{f_}"], np.float32)[ib])
                r[f"{f_}_maxabs"] = max(r[f"{f_}_maxabs"], float(d.max()))
    return res


# ================================================================================================ the per-shard run
def load_models(torch, device, threads):
    torch.set_num_threads(threads)
    dev_rec = {"device": device}
    if device != "cpu":
        free, total = torch.cuda.mem_get_info(torch.device(device))
        dev_rec.update(name=torch.cuda.get_device_name(torch.device(device)), free_GB=round(free / 2 ** 30, 1),
                       total_GB=round(total / 2 ** 30, 1))
        if free / 2 ** 30 < 16:
            sys.exit(f"refusing: only {free / 2 ** 30:.1f} GB free on {dev_rec['name']} (the pass needs >= 16 GB)")
    t0 = time.perf_counter()
    model, _tok, meta = load_dinotxt(torch, device)
    tower = Tower(torch, model, device, CFG["layers"])
    moge, mrec, DR = load_moge_model(torch, device)
    shas = weight_shas()
    return tower, moge, mrec, DR, shas, {"load_s": time.perf_counter() - t0, "bridge_meta": meta, **dev_rec}


def sample_uids():
    return {ln.strip() for ln in open(FIT_SAMPLE_UIDS) if ln.strip() and not ln.startswith("#")}


def stream_sidecar_rows(stem, rows):
    """The stream's own per-frame references for gate 1: 8x8 aligned regions (int8 dequantised) and global / raw CLS."""
    import torch
    idx = json.load(open(STREAM_INDEX))
    root = idx.get(stem)
    if not root:
        return None
    p = torch.load(os.path.join(root, stem + ".vitl.patch8x8_1024.pt"), map_location="cpu", weights_only=False,
                   mmap=True)
    c = torch.load(os.path.join(root, stem + ".vitl.cls.pt"), map_location="cpu", weights_only=False, mmap=True)
    rr = np.asarray(rows)
    al = dequant8(p["q"][rr].numpy(), p["scale"][rr].numpy())
    return {"aligned": al, "global": c["global"][rr].float().numpy(), "cls_raw": c["cls_raw"][rr].float().numpy()}


class ShardFailed(Exception):
    """A shard that must not be marked done (it is retried on the next launch); the other shards go on."""


def cmd_run(a):
    import torch
    import extract_vitl_patch_stream as X
    refuse_without_marker()
    assert_cpu_or_armed(a.device)
    if not a.out:
        sys.exit("run: --out <anchor> is required (the store is not yet placed; the driver passes the approved roots)")
    root = a.out
    stems = X.cls_stems()
    lo, hi = (a.shard_range.split(":") + [""])[:2]
    stems = stems[int(lo or 0):int(hi) if hi else None]
    refuse_corpus_without_go(root, len(stems))
    rss_watchdog(a.rss_cap_gb)
    dirs = open_store(root, roots_from_args(a), write=("graph",) + SHARD_FAMILIES,
                      go=os.environ.get("ATTN_PASS_GO") == "1")
    log("placement: " + ", ".join(f"{f} -> {family_dir(dirs, f)} ({dirs['fs'][f]})" for f in ("graph",) + SHARD_FAMILIES))
    tower, moge, mrec, DR, shas, lrec = load_models(torch, a.device, a.threads)
    gm = gate_models(shas, mrec, a.device)
    tag = a.tag or f"pid{os.getpid()}"
    jdump(gm, os.path.join(dirs["gates"], f"models_{tag}.json"))
    if not gm["pass"]:
        log(f"GATE FAILED (models): {json.dumps(gm)[:600]}")
        return 10
    ident = identity_record({k: shas[k] for k in ("head_sha1", "backbone_sha1", "bridge_module_sha1")},
                            mrec["moge_cfg_sha1_batch_normalised"], a.device)
    su = sample_uids()
    gate_n = CFG["gates"]["gate_n_frames"]
    gate_frames = 0
    gate_pairs = {"aligned": ([], []), "global": ([], []), "cls_raw": ([], [])}
    n_skipped, failed = 0, []
    pipe = Pipeline(torch, tower, moge, DR, a.device, a.batch, a.graph_workers, pool_timeout_s=a.read_timeout_s)
    try:
        for stem in stems:
            keys, types = X.load_cls_shard(stem)
            N = len(keys)
            N_eff = min(N, a.max_rows) if a.max_rows else N
            if not a.max_rows and is_done(dirs, stem, N, ident):
                continue
            if not claim(dirs, stem, tag):
                n_skipped += 1
                continue
            reader = None
            try:
                if not a.max_rows and is_done(dirs, stem, N, ident):     # finished by a peer since the first look
                    continue
                t0 = time.perf_counter()
                tar_path = X.resolve_tar(stem)
                s_done = stream_n_done(stem)
                if tar_path is None and not (s_done == 0 and not a.max_rows):
                    raise ShardFailed(f"tar unresolvable (the stream decoded {s_done} rows of it)")
                mf = manifest_rows_for(stem)
                wanted = {X.member_name(k, t): i for i, (k, t) in enumerate(zip(keys, types)) if i < N_eff}
                row_key = {i: (keys[i], types[i]) for i in wanted.values()}
                frames_by_row, stored_wh, src_codes, tm_acc = {}, {}, {}, {}
                gate_rows = []                          # frames that keep the gate-only arrays (this process's first)
                state = {"first": True, "first_rows": [], "n_fail": 0, "n_lens_fov": 0}

                def take(done):
                    for r, fr in done:
                        if gate_frames + len(gate_rows) < gate_n:
                            gate_rows.append(r)
                        else:                           # gate-only arrays (~0.5 MB per frame) are not kept
                            for k in ("pooled8x8_al", "pooled8x8_raw", "global", "cls_raw"):
                                fr.pop(k, None)
                        frames_by_row[r] = quantise_vectors(fr)          # int8 at once: ~66 KB per frame held
                        for k, v in fr["timing"].items():
                            tm_acc[k] = tm_acc.get(k, 0.0) + v

                def push(buf):
                    geos, sflags = [], []
                    for r, _, wh, lens, meta in buf:
                        src, fov = mf.get((keys[r], types[r]), ("unknown", None))
                        fsrc = 1 if fov is not None else None
                        if fov is None and lens is not None:
                            fov, fsrc = lens
                            state["n_lens_fov"] += 1
                        geo = frame_geometry(src, fov, wh[0], wh[1], fsrc)
                        if src == "apple":
                            rg = apple_recorded_gravity(meta, types[r])
                            if rg is not None:
                                geo["recorded_gravity_up"] = rg["up"]
                                geo["recorded_gravity_face"] = rg["face"]
                        geos.append(geo)
                        sflags.append(X.uid_for(keys[r], types[r]) in su)
                        stored_wh[r] = wh
                        src_codes[r] = SOURCES.index(src) if src in SOURCES else SOURCES.index("unknown")
                    if state["first"]:
                        state["first_rows"] = [b[0] for b in buf]
                    take(pipe.push([b[0] for b in buf], [b[1] for b in buf], geos, sflags, check_hook=state["first"]))
                    state["first"] = False
                buf = []
                read_to_end = tar_path is None or not wanted
                if tar_path is not None and wanted:
                    q, stop = prefetch_tar(tar_path, wanted, 4 * a.batch, row_key)
                    reader = (q, stop)
                    while True:
                        item = q.get(timeout=a.read_timeout_s)      # a stalled reader raises queue.Empty
                        if item is None:
                            read_to_end = True
                            reader = None
                            break
                        if item[0] == "error":
                            raise item[1]
                        rr, chw, wh, lens, meta = item
                        if chw is None or wh is None:
                            state["n_fail"] += 1
                            continue
                        buf.append((rr, chw, wh, lens, meta))
                        if len(buf) == a.batch:
                            push(buf)
                            buf = []
                        if a.max_rows and len(frames_by_row) + len(buf) + a.batch * (pipe.pending is not None) \
                                >= N_eff:
                            break
                    if buf:
                        push(buf)
                take(pipe.flush())
                if reader is not None:                  # partial smoke: stop the reader, let its thread end
                    drain_reader(*reader)
                    reader = None
                # gate 2: the attention hook on the shard's first batch
                errs = [e for r in state["first_rows"] for e in frames_by_row[r]["hook_rel_err"].values()]
                if state["first_rows"] and (None in errs or max(errs) >= CFG["gates"]["hook_rel_err"]):
                    log(f"GATE FAILED (attention hook) on {stem}: {errs}")
                    return 12
                done_rows = sorted(frames_by_row)
                # the shard is complete only when the reader reached the end of the tar and the pass holds exactly
                # the frames the certified stream decoded (a missing drive or a short read is never 'done')
                if not a.max_rows:
                    if not read_to_end:
                        raise ShardFailed("the tar reader did not reach the end of the tar")
                    if s_done is not None and len(done_rows) != s_done:
                        raise ShardFailed(f"{len(done_rows)} frames done, the stream decoded {s_done}")
                # gate 1: the pass's own 8x8 pooled aligned regions and global / raw CLS vs the stream's sidecars
                if gate_frames < gate_n and gate_rows:
                    take_rows = sorted(gate_rows)
                    ref = stream_sidecar_rows(stem, take_rows)
                    if ref is not None:
                        for r_i, r in enumerate(take_rows):
                            fr = frames_by_row[r]
                            for nm, mine in (("aligned", fr["pooled8x8_al"]), ("global", fr["global"][None]),
                                             ("cls_raw", fr["cls_raw"][None])):
                                gate_pairs[nm][0].append(mine)
                                gate_pairs[nm][1].append(ref[nm][r_i] if nm == "aligned" else ref[nm][r_i][None])
                        gate_frames += len(take_rows)
                        gs = gate_stream_compare([(k, np.concatenate(v[0]), np.concatenate(v[1]))
                                                  for k, v in gate_pairs.items()])
                        gs["n_frames"] = gate_frames
                        jdump(gs, os.path.join(dirs["gates"], f"stream_{tag}.json"))
                        if not gs["pass"]:
                            log(f"GATE FAILED (stream): {json.dumps(gs)}")
                            return 11
                    for r in take_rows:
                        for k in ("pooled8x8_al", "pooled8x8_raw", "global", "cls_raw"):
                            frames_by_row[r].pop(k, None)
                missing = [i for i in range(N) if i not in frames_by_row]
                fam_arrays = assemble_families(N, done_rows, [frames_by_row[r] for r in done_rows], stored_wh,
                                               src_codes)
                frames_by_row.clear()                   # the vectors now live only in fam_arrays
                srows = fam_arrays["sample"]["rows"].tolist()
                nf = max(len(done_rows), 1)
                rows_rec = {"stem": stem, "rows": N, "n_done": len(done_rows), "n_missing": len(missing),
                            "missing_rows": missing[:10000], "n_decode_fail": state["n_fail"], "tar_path": tar_path,
                            "stream_n_done": s_done, "read_to_end": read_to_end,
                            "n_fov_from_lens_meta": state["n_lens_fov"],
                            "n_sample_rows": len(srows), "identity": ident, "partial": bool(a.max_rows),
                            "device": a.device, "threads": a.threads, "batch": a.batch,
                            "graph_workers": a.graph_workers,
                            "moge_precision_effective": "fp32" if a.device == "cpu" else "fp16",
                            "timing_s_per_frame": {k: v / nf for k, v in tm_acc.items()},
                            "seconds": time.perf_counter() - t0}
                rows_rec["n_orientation_gravity"] = int((fam_arrays["graph"]["cam_flags"]
                                                         & CAM_FLAG["orientation_gravity"]).astype(bool).sum())
                rows_rec["n_gravity_recorded"] = int((fam_arrays["graph"]["cam_flags"]
                                                       & CAM_FLAG["gravity_recorded"]).astype(bool).sum())
                write_shard(dirs, stem, fam_arrays, rows_rec)
                del fam_arrays
                log(f"{stem}: {len(done_rows)}/{N} rows ({len(srows)} fit-sample, {state['n_lens_fov']} FOV from the "
                    f"lens meta, {rows_rec['n_orientation_gravity']} gravity-frame, "
                    f"{rows_rec['n_gravity_recorded']} recorded), {rows_rec['seconds']:.1f} s, "
                    f"{len(done_rows) / rows_rec['seconds']:.2f} frames/s")
            except DiskLow as e:
                # a drive would drop below its keep-free margin: stop this worker at once (rc 77), nothing written for
                # this shard; the driver stops (no retry) and the next launch resumes after space is made
                if reader is not None:
                    drain_reader(*reader)
                log(f"DISK LOW on {stem}: {e} -- stopping (rc 77)")
                jdump({"stem": stem, "tag": tag, "error": f"DiskLow: {e}", "at": time.strftime("%Y-%m-%dT%H:%M:%S")},
                      os.path.join(dirs["gates"], f"disk_low_{tag}.json"))
                return 77
            except Exception as e:                                               # noqa: BLE001
                # one failed shard does not stop the others: it is not written, it is recorded, and the next launch
                # (the driver's retry, then its final sweep) redoes it; the pipeline drops the shard's in-flight batch
                if reader is not None:
                    drain_reader(*reader)
                pipe.reset()
                failed.append(stem)
                why = f"{type(e).__name__}: {e}" if str(e) else \
                    f"{type(e).__name__} (no item from the tar reader or the CPU pool within {a.read_timeout_s} s)"
                log(f"SHARD FAILED {stem}: {why}")
                jdump({"stem": stem, "tag": tag, "error": why,
                       "at": time.strftime("%Y-%m-%dT%H:%M:%S")},
                      os.path.join(dirs["gates"], f"failed_{stem}.json"))
                if len(failed) >= a.max_failed:
                    log(f"{len(failed)} shards failed in this process: stopping (rc 75)")
                    return 75
            finally:
                release(dirs, stem)
    finally:
        pipe.close()
    if failed:
        log(f"{len(failed)} shard(s) failed: {failed[:20]} (rc 75; relaunch to retry)")
        return 75
    return 76 if n_skipped else 0
# ================================================================================================ smoke
SMOKE_PHOTOS = (0, 6, 12, 19, 24, 30, 36, 42)       # one quick-look photo per source (apple ... mapillary_sequence)


def cmd_smoke(a):
    """The 8 quick-look photos end to end on CPU, through the same Pipeline / assemble / write / words code as
    the corpus run, into corpus_pass_smoke/. Photos come from their stored JPEG bytes (the fit-sample sidecars); the
    tar reader path is smoked separately by `run --shard-range 0:1 --out <smoke>/run`."""
    import torch
    refuse_without_marker()
    assert_cpu_or_armed(a.device)
    rss_watchdog(a.rss_cap_gb)
    out = a.out or (SMOKE_OUT if a.device == "cpu" else SMOKE_OUT + "_gpu")
    dirs = open_store(out, roots_from_args(a))
    rep = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "cfg_sha1": cfg_sha1(), "code_sha1": code_sha1(),
           "threads": a.threads, "photos": list(SMOKE_PHOTOS),
           "placement": {f: {"folder": family_dir(dirs, f), "fs": dirs["fs"][f], "mount": dirs["mount"][f]}
                         for f in FAMILIES}}
    photos = json.load(open(os.path.join(QL, "photos.json")))
    geo_ref = json.load(open(os.path.join(DR_R0, "photo_geometry.json")))["photos"]
    tower, moge, mrec, DR, shas, lrec = load_models(torch, a.device, a.threads)
    rep["load"] = {"load_s": lrec["load_s"], "rss_GB": rss_gb(), "device": lrec.get("device")}
    gm = gate_models(shas, mrec, a.device)
    rep["gate_models"] = gm
    log(f"gate models: {'PASS' if gm['pass'] else 'FAIL'}")
    su = sample_uids()
    chws, geos, sflags, recs = [], [], [], []
    geo_check = []
    t_dec = 0.0
    for n in SMOKE_PHOTOS:
        p = photos[n]
        z = np.load(os.path.join(QL, "maps", f"{n:02d}.npz"))
        t0 = time.perf_counter()
        _, chw, wh = decode_one((0, z["jpeg"].tobytes()))
        t_dec += time.perf_counter() - t0
        sk, it = p["uid"].split(UID_SEP)
        src, fov = manifest_rows_for(p["stem"]).get((sk, it), ("unknown", None))
        g = frame_geometry(src, fov, wh[0], wh[1])
        gr = geo_ref[n]
        geo_check.append({"n": n, "source": src,
                          "hfov_equal": (g["crop_hfov_deg"] is None and gr["crop_hfov_deg"] is None) or
                          abs((g["crop_hfov_deg"] or 0) - (gr["crop_hfov_deg"] or 0)) < 1e-9,
                          "cx_cy_equal": abs(g["cx_crop"] - gr["cx_crop"]) < 1e-9 and abs(g["cy_crop"] - gr["cy_crop"])
                          < 1e-9, "level_equal": g["level_by_construction"] == gr["level_by_construction"],
                          "decode_equals_quicklook_crop": bool(np.array_equal(chw, z["crop518"].transpose(2, 0, 1)))})
        chws.append(chw)
        geos.append(g)
        sflags.append(p["uid"] in su)
        recs.append({"n": n, "uid": p["uid"], "stem": p["stem"], "source": src, "fit_sample": p["uid"] in su,
                     "stored_wh": wh, "fov_given_deg": g["crop_hfov_deg"]})
    rep["geometry_vs_reliability_test"] = geo_check
    rep["decode_s_per_photo"] = t_dec / len(SMOKE_PHOTOS)
    got = []
    pipe = Pipeline(torch, tower, moge, DR, a.device, a.batch, a.graph_workers, keep_debug=True)
    t_all = time.perf_counter()
    try:
        for i in range(0, len(chws), a.batch):
            got += pipe.push(list(range(i, min(i + a.batch, len(chws)))), chws[i:i + a.batch], geos[i:i + a.batch],
                             sflags[i:i + a.batch], check_hook=True)
            log(f"pushed photos {i}..{min(i + a.batch, len(chws)) - 1}; rss {rss_gb():.1f} GB")
        got += pipe.flush()
    finally:
        pipe.close()
    rep["wall_s_per_photo_pipeline"] = (time.perf_counter() - t_all) / len(chws)
    frames = [fr for _, fr in sorted(got, key=lambda x: x[0])]
    tms = [fr["timing"] for fr in frames]
    # the pooled CPU stage (1-thread spawned workers, shared memory) vs the same function in this process (8 threads)
    peq = []
    for i, fr in enumerate(frames):
        dbg = fr["debug"]
        ref = cpu_stage(dbg["tokens"], dbg["run"], geos[i])
        peq.append({k: bool(np.array_equal(ref[k], dbg["cpu"][k], equal_nan=True))
                    for k in ("slots", "ncut", "lam", "node_attr", "edge_attr", "camera", "cam_flags", "up_n_px",
                              "grid_depth", "grid_valid", "grid_normal", "node_dist_m", "node_dist_tier",
                              "node_logdepth_mad", "node_logdepth_iqr", "gravity_src")})
        peq[-1]["ncut_maxabs"] = float(np.nanmax(np.abs(ref["ncut"] - dbg["cpu"]["ncut"])))
    rep["pool_vs_in_process"] = {"graph_workers": a.graph_workers, "per_photo": peq,
                                 "all_bitwise_equal": all(all(v for k, v in d.items() if k != "ncut_maxabs")
                                                          for d in peq)}
    log(f"pool vs in-process: all bitwise equal = {rep['pool_vs_in_process']['all_bitwise_equal']}")
    rep["decomposition_check"] = tower.decomp_checked
    rep["hook_rel_err_max"] = max(e for fr in frames for e in fr["hook_rel_err"].values() if e is not None)
    rep["timing_s_per_photo"] = {k: float(np.median([t[k] for t in tms])) for k in tms[0] if k.endswith("_s")}
    rep["timing_s_per_photo"]["wall_s"] = rep["wall_s_per_photo_pipeline"]
    rep["l24_tokens_vs_pt_raw_maxabs"] = max(fr["l24_tokens_vs_pt_raw_maxabs"] or 0.0 for fr in frames)
    # gate 1 (stream): the pass's own 8x8 pooled aligned + raw vs the fit-sample sidecar references (fp16)
    pairs_al, pairs_raw = [], []
    for n, fr in zip(SMOKE_PHOTOS, frames):
        p = photos[n]
        sc = torch.load(p["sidecar"], map_location="cpu", weights_only=False)
        pos = sc["uids"].index(p["uid"])
        pairs_al.append((fr["pooled8x8_al"], sc["aligned"][pos].float().numpy()))
        pairs_raw.append((fr["pooled8x8_raw"], sc["raw"][pos].float().numpy()))
    rep["gate_stream"] = gate_stream_compare([("aligned_8x8", np.concatenate([x[0] for x in pairs_al]),
                                               np.concatenate([x[1] for x in pairs_al])),
                                              ("raw_8x8", np.concatenate([x[0] for x in pairs_raw]),
                                               np.concatenate([x[1] for x in pairs_raw]))])
    log(f"gate stream: {'PASS' if rep['gate_stream']['pass'] else 'FAIL'} {json.dumps(rep['gate_stream'])}")
    # gate 3b (MoGe): cell depths vs the stored t1369_r1 run (GPU fp16) for the same FOV mode
    gmo = []
    for n, fr, g in zip(SMOKE_PHOTOS, frames, geos):
        run_name = "given" if g["crop_hfov_deg"] is not None else "est"
        r = gate_moge_compare(fr["debug"]["pd"], os.path.join(DR_R0, f"{n:02d}.npz"), run_name)
        r.update(n=n, run=run_name)
        gmo.append(r)
    rep["gate_moge"] = {"photos": gmo, "pass": all(r["pass"] for r in gmo),
                        "note": ("CPU fp32 vs the stored GPU fp16 run: device and precision differ (CFG moge.cpu_note)"
                                 if a.device == "cpu" else "GPU fp16 vs the stored GPU fp16 run")}
    log(f"gate moge: {'PASS' if rep['gate_moge']['pass'] else 'FAIL'}")
    # checks against the quick look and the reliability test (same code paths as the corpus run)
    chk = []
    for n, fr in zip(SMOKE_PHOTOS, frames):
        z = np.load(os.path.join(QL, "maps", f"{n:02d}.npz"))
        li24 = CFG["layers"].index(24)
        c = {"n": n, "l24_slots_equal_quicklook_groups": float((fr["slots"][li24].reshape(G, G) ==
                                                                z["graph_groups"]).mean())}
        # CLS -> part at L24, recomputed straight from the quick look's stored per-head CLS maps (fp16)
        for lay in (12, 18, 24):
            li = CFG["layers"].index(lay)
            m = z[f"cls_L{lay}"].astype(np.float64).reshape(16, -1)
            m = m / m.sum(-1, keepdims=True)
            direct = m @ slot_onehot(fr["slots"][li])
            c[f"cls_to_part_L{lay}_maxabs_vs_quicklook"] = float(np.abs(direct - fr["attn_cls"][li]).max())
        # spatial attributes vs depth_reliability.parts_attrs on the same MoGe outputs and the L24 parts
        dbg = fr["debug"]
        g = geos[SMOKE_PHOTOS.index(n)]
        known = g["crop_hfov_deg"] is not None
        f_px = g["f_crop_px"] if known else float(dbg["run"]["intrinsics"][0, 0]) * CROP
        parts, edges = DR.parts_attrs(fr["slots"][li24].reshape(G, G), dbg["run"], dbg["pd"], f_px,
                                      g["cx_crop"], g["cy_crop"], g["level_by_construction"], known)
        # parts_attrs measures orientation on camera axes: the parity check runs the pass's code on camera axes
        # (orient='camera'); the stored record is the gravity frame (23:13 (3d)), compared class by class below
        na_cam, ea_cam, _, _, _ = spatial_frame(fr["slots"], dbg["run"], g, orient="camera")
        c["parts_attrs_parity"] = parity_vs_parts_attrs(na_cam[li24], ea_cam[li24], parts, edges)
        c["stored_equals_camera_axes_except_orientation"] = bool(
            np.array_equal(np.delete(fr["node_attr"], [0, 13, 14, 15, 16, 17], axis=-1),
                           np.delete(na_cam, [0, 13, 14, 15, 16, 17], axis=-1)) and np.array_equal(fr["edge_attr"],
                                                                                                     ea_cam))
        ex_ = na_cam[..., 0] & 1 & (na_cam[..., 0] >> 1)                      # nodes that exist and have depth
        cls_g, cls_c = fr["node_attr"][..., 17], na_cam[..., 17]
        up_, n_up, r_up = up_estimate(dbg["run"])
        c["gravity"] = {"source": recs[SMOKE_PHOTOS.index(n)]["source"], "level_by_construction": g["level_by_construction"],
                        "estimate_reliable": up_ is not None, "up_n_px": n_up,
                        "up_angle_from_camera_up_deg": (round(math.degrees(math.acos(min(1.0, -float(up_[1])))), 3)
                                                        if up_ is not None else None),
                        "up_resultant": round(r_up, 4) if up_ is not None else None,
                        "stored_frame": "gravity" if fr["cam_flags"] & CAM_FLAG["orientation_gravity"] else "camera",
                        "nodes_with_depth": int(ex_.sum()),
                        "nodes_class_changed_vs_camera_axes": int(((cls_g != cls_c) & (ex_ > 0)).sum()),
                        "changes": sorted({f"{['sideways', 'up', 'down', 'towards', 'mixed', 'none'][int(x)]}->"
                                           f"{['sideways', 'up', 'down', 'towards', 'mixed', 'none'][int(y)]}"
                                           for x, y in zip(cls_c[(cls_g != cls_c) & (ex_ > 0)],
                                                           cls_g[(cls_g != cls_c) & (ex_ > 0)])})}
        chk.append(c)
    rep["checks"] = chk
    rep["gravity_summary"] = {
        "photos_gravity_frame": sum(c_["gravity"]["stored_frame"] == "gravity" for c_ in chk),
        "photos": len(chk),
        "level_faces_up_angle_deg": {str(c_["n"]): c_["gravity"]["up_angle_from_camera_up_deg"] for c_ in chk
                                     if c_["gravity"]["level_by_construction"]},
        "nodes_class_changed": sum(c_["gravity"]["nodes_class_changed_vs_camera_axes"] for c_ in chk),
        "nodes_with_depth": sum(c_["gravity"]["nodes_with_depth"] for c_ in chk)}
    log(f"gravity: {json.dumps(rep['gravity_summary'])}")
    # full-layout vectors (23:13 (1)): the stored int8 vectors of every part of every layer, and the parents made from
    # them, against direct means of the tokens over the same patches (aligned = the head's outputs, raw = the head's
    # input, i.e. the backbone's final-norm tokens)
    vchk = {"aligned": 1.0, "raw": 1.0}
    for fr in frames:
        dbg = fr["debug"]
        for fam, key, tok in (("aligned", "al_slot", dbg["pt_al"]), ("raw", "raw_slot", dbg["pt_raw"])):
            q_, s_ = quant8(fr[key])
            v3_ = dequant8(q_, s_)
            par_ = children_to_parents(v3_, fr["cnts"])
            for li in range(len(CFG["layers"])):
                for d in (1, 2, 3):
                    lab = node_of_slot(fr["slots"][li], d)
                    for j in range(2 ** d):
                        m_ = lab == j
                        if m_.any():
                            vchk[fam] = min(vchk[fam], float(cos_rows(par_[d][0][li, j][None],
                                                                      tok[m_].mean(0)[None])[0]))
    rep["vectors_full_layout_cos_min_vs_direct_means"] = vchk
    # write the pseudo-shard (same assemble / write path as the run)
    stem = "quicklook8"
    N = len(frames)
    grid_ref = [fr["debug"]["pd"] for fr in frames]
    fam_arrays = assemble_families(N, list(range(N)), frames, {i: r["stored_wh"] for i, r in enumerate(recs)},
                                   {i: SOURCES.index(r["source"]) for i, r in enumerate(recs)})
    srows = fam_arrays["sample"]["rows"].tolist()
    ident = identity_record({k: shas[k] for k in ("head_sha1", "backbone_sha1", "bridge_module_sha1")},
                            mrec["moge_cfg_sha1_batch_normalised"], a.device)
    rep["family_array_bytes_per_photo"] = {f: int(sum(np.asarray(v).nbytes for v in arrs.values()) / N)
                                           for f, arrs in fam_arrays.items()}
    rep["graph_array_bytes_per_photo"] = {k: int(np.asarray(v).nbytes / N) for k, v in fam_arrays["graph"].items()}
    tiers_ = np.asarray(fam_arrays["graph"]["node_dist_tier"])
    rep["metric_tiers_node_counts"] = {nm: int((tiers_ == c).sum()) for nm, c in TIER.items() if c}
    rep["fov_src_counts"] = {FOV_SOURCES[c]: int((np.asarray(fam_arrays["graph"]["fov_src"]) == c).sum())
                             for c in FOV_SOURCES}
    kg = []
    for i in range(N):
        a_, b_ = fam_arrays["grid"]["moge_depth33"][i].astype(np.float64), grid_ref[i]
        f_ = np.isfinite(b_)
        kg.append(bool(np.array_equal(np.isfinite(a_), f_) and (not f_.any() or
                                                                np.max(np.abs(a_[f_] / b_[f_] - 1)) < 1e-3)))
    rep["kept_grid_equals_pass_cells"] = all(kg)
    t0 = time.perf_counter()
    rows_rec = {"stem": stem, "rows": N, "n_done": N, "n_missing": 0, "photos": recs, "identity": ident,
                "partial": False, "device": a.device, "moge_precision_effective": "fp32" if a.device == "cpu" else "fp16",
                "timing_s_per_frame": rep["timing_s_per_photo"]}
    write_shard(dirs, stem, fam_arrays, rows_rec)
    rep["write_s_per_photo"] = (time.perf_counter() - t0) / N
    rep["file_bytes_per_photo"] = {f: v["bytes"] / N for f, v in rows_rec["families"].items()}
    rep["n_fit_sample_rows"] = len(srows)
    del tower, moge
    import gc
    gc.collect()
    # the word stage, exactly as the driver's final step (reference = the smoke's own fit-sample nodes: too few for
    # the registered strata, so every node falls back to the coarsest level; flagged in words_meta.json)
    t0 = time.perf_counter()
    wm = run_words(torch, dirs, [stem], allow_partial=True, device=a.device)
    rep["words"] = {"s": time.perf_counter() - t0, "n_nodes": wm["timing"]["n_nodes"],
                    "levels": wm["reference_levels_used"], "families": {k: {"n_terms": v["n_terms"],
                                                                            "vocab_sha1": v["vocab_sha1"]}
                                                                        for k, v in wm["families"].items()}}
    wf = words_path(dirs["words"], stem)
    rep["file_bytes_per_photo"]["words"] = os.path.getsize(wf) / N
    # resume: a second run of the stage keeps the shard (same reference, vocabularies, matrices, config, code, store,
    # node set) and leaves its bytes alone; removing the shard's word file makes it rescore to the identical bytes
    sha_a = sha1_file(wf)
    wm2 = run_words(torch, dirs, [stem], allow_partial=True, device=a.device)
    sha_b = sha1_file(wf)
    os.remove(wf)
    run_words(torch, dirs, [stem], allow_partial=True, device=a.device)
    sha_c = sha1_file(wf)
    rep["words_resume"] = {"second_run_resumed_stems": wm2["timing"]["n_stems_resumed"],
                           "bytes_unchanged_on_resume": sha_a == sha_b, "rescore_bytes_identical": sha_a == sha_c}
    log(f"words resume: {rep['words_resume']}")
    # read back through the refusing reader; show the top words of every depth-1 node at layer 24
    ex = {}
    for name in wm["families"]:
        fam, form = name.split(".")
        rows = read_words(dirs["words"], stem, fam, form)
        ex[name] = [{"photo": SMOKE_PHOTOS[r["row"]], "layer": r["layer"], "node": r["heap"], "n": r["n_patches"],
                     "top5": r["terms"][:5], "score1": round(r["score"][0], 3), "p_node1": round(r["p_node"][0], 4),
                     "share_vocab1": round(r["share_vocab"][0], 4)}
                    for r in rows if r["layer"] == 24 and r["heap"] in (1, 2)]
    rep["words_examples_L24_depth1"] = ex
    rep["staleness"] = staleness(dirs["words"])
    rep["verify"] = verify_store(dirs, [stem])
    rep["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    rep["peak_rss_GB"] = rss_gb()
    jdump(rep, os.path.join(out, "smoke_report.json"))
    log(f"smoke done -> {out}/smoke_report.json")
    return 0


def parity_vs_parts_attrs(node_attr_l, edge_attr_l, parts, edges):
    """The pass's vectorised node / edge attributes at depth 3 vs the reliability test's parts_attrs (same parts)."""
    zmap = {"near": "near", "boundary": "boundary", "far": "far"}
    res = {"n_parts": len(parts), "zone_equal": 0, "px_share_maxabs": 0.0, "orientation_equal": 0,
           "occlusion_equal": 0, "elevation_maxabs_deg": 0.0, "n_edges": len(edges), "edge_depth_rel_equal": 0,
           "edge_boundary_equal": 0, "edge_above_below_equal": 0}
    for p in parts:
        rec = decode_node_attr(node_attr_l[heap(DEPTH, p["part"]) - 1])
        mine = rec["zone"][1.25]
        mine = "far" if mine == "no_depth" else mine                        # parts_attrs counts no depth as far
        res["zone_equal"] += int(zmap[p["zone_k1.25"]] == mine)
        for z in ("near", "boundary", "far"):
            res["px_share_maxabs"] = max(res["px_share_maxabs"], abs(p["px_share_k1.25"][z] -
                                                                      rec["px_share_k1.25"][z]))
        res["orientation_equal"] += int(p["orientation"] == rec["orientation"])
        res["occlusion_equal"] += int(p["occlusion_layer_k1.25"] == rec["occlusion_layer"][1.25])
        if p["elevation_deg"] is not None and rec["elevation_deg"]["median"] is not None:
            res["elevation_maxabs_deg"] = max(res["elevation_maxabs_deg"],
                                              abs(p["elevation_deg"] - rec["elevation_deg"]["median"]))
    rn = {"a_in_front": "a_in_front", "b_in_front": "b_in_front", "undetermined": "undetermined"}
    for e in edges:
        mine = decode_edge(edge_attr_l[PAIR_INDEX[(DEPTH, e["a"], e["b"])]])
        if mine["touching_cells"] == 0:
            continue
        res["edge_depth_rel_equal"] += int(rn[e["depth_rel_k1.25"]] == mine["depth_rel"][1.25])
        res["edge_boundary_equal"] += int(e["boundary_k1.25"]["type"] == mine["boundary"][1.25])
        res["edge_above_below_equal"] += int(e["above_below"] == mine["above_below"])
    return res


# ================================================================================================ verify
def verify_store(dirs, stems, quick=False):
    """Structure + sha checks over every family: each family file rows.json records exists in the store's placement
    with the recorded size and (unless quick) sha1; the families agree on which rows are done; the vectors have the
    full layout; attention rows normalised; labels in range; metric tiers consistent; words current and complete."""
    res = {"stems": {}, "ok": True, "quick": bool(quick)}
    L = len(CFG["layers"])
    for stem in stems:
        r = {}
        rj = json.load(open(os.path.join(dirs["store"], stem + ".rows.json")))
        fams = rj.get("families") or {}
        r["families_recorded"] = sorted(fams)
        r["families_complete"] = set(fams) == {"graph", *SHARD_FAMILIES}
        fam_ok = {}
        for fam, info in fams.items():
            p = family_path(dirs, fam, stem)
            ok = os.path.exists(p) and os.path.getsize(p) == info.get("bytes")
            if ok and not quick:
                ok = sha1_file(p) == info.get("sha1")
            fam_ok[fam] = bool(ok)
        r["family_files_match_rows_json"] = fam_ok
        r["identity_current"] = rj.get("identity", {}).get("cfg_sha1") == cfg_sha1() and \
            rj.get("identity", {}).get("code_sha1") == code_sha1()
        arr, meta = read_packed(family_path(dirs, "graph", stem))
        rd = np.asarray(arr["rows_done"])
        done = np.flatnonzero(rd)
        agree = True
        for fam in ("raw", "aligned", "grid"):
            if fam_ok.get(fam):
                fa, fm = read_packed(family_path(dirs, fam, stem))
                agree &= bool(np.array_equal(np.asarray(fa["rows_done"]), rd)) and fm.get("stem") == stem
                if fam in ("raw", "aligned"):
                    k = "raw" if fam == "raw" else "al"
                    agree &= tuple(fa[f"vec_{k}_q"].shape) == (len(rd), L, NSLOT, D)
        r["families_agree_on_rows_and_layout"] = bool(agree)
        lab = unpack_labels(np.asarray(arr["labels"])[done], L)
        r["labels_in_range"] = bool((lab < NSLOT).all())
        r["n_done"] = int(len(done))
        if len(done):                               # a shard the stream itself left empty has no rows to check
            pp = np.asarray(arr["attn_pp"], np.float32)[done]
            hsd = np.asarray(arr["attn_pp_head_sd"], np.float32)[done]
            off = (np.arange(len(done))[:, None] * L + np.arange(L)[None, :])[..., None] * NSLOT
            cnt = np.bincount((off + lab.astype(np.int64)).ravel(),
                              minlength=len(done) * L * NSLOT).reshape(len(done), L, NSLOT)
            rows = pp.sum(-1)
            r["pp_row_sums_nonempty_minmax"] = [float(rows[cnt > 0].min()), float(rows[cnt > 0].max())]
            cls = np.asarray(arr["attn_cls"], np.float32)[done].sum(-1)
            r["cls_sums_minmax"] = [float(cls.min()), float(cls.max())]
            r["head_dispersion_valid"] = bool(hsd.shape == pp.shape and np.isfinite(hsd).all() and (hsd >= 0).all())
            # the metric tiers follow from the stored distances and the frame's FOV flag (21:42)
            known = (np.asarray(arr["cam_flags"])[done] & 1).astype(bool)
            dist = np.asarray(arr["node_dist_m"])[done].astype(np.float64)
            want = np.where(known[:, None, None], node_tiers(dist, True), node_tiers(dist, False))
            r["metric_tiers_consistent"] = bool(np.array_equal(want, np.asarray(arr["node_dist_tier"])[done]))
            # the node gravity flag follows the frame's (23:13 (3d))
            gf = (np.asarray(arr["cam_flags"])[done] & CAM_FLAG["orientation_gravity"]).astype(bool)
            gr = (np.asarray(arr["cam_flags"])[done] & CAM_FLAG["gravity_recorded"]).astype(bool)
            gs = np.asarray(arr["gravity_src"])[done]
            nf = np.asarray(arr["node_attr"])[done][..., 0]
            ex = (nf & 1).astype(bool)
            hd = (nf & NODE_FLAG["has_depth"]).astype(bool)
            mad = np.asarray(arr["node_logdepth_mad"], np.float32)[done]
            iqr = np.asarray(arr["node_logdepth_iqr"], np.float32)[done]
            r["depth_dispersion_consistent"] = bool(
                mad.shape == dist.shape and iqr.shape == dist.shape and np.isfinite(mad[hd]).all() and
                np.isfinite(iqr[hd]).all() and (mad[hd] >= 0).all() and (iqr[hd] >= 0).all() and
                np.isnan(mad[~hd]).all() and np.isnan(iqr[~hd]).all())
            r["orientation_flags_consistent"] = bool(np.array_equal(
                ((nf & NODE_FLAG["orientation_gravity"]) > 0)[ex], np.broadcast_to(gf[:, None, None], nf.shape)[ex]))
            r["gravity_source_consistent"] = bool(
                np.array_equal(gr, gs == 2) and np.array_equal(gf, gs > 0) and
                np.array_equal(((nf & NODE_FLAG["gravity_recorded"]) > 0)[ex],
                               np.broadcast_to(gr[:, None, None], nf.shape)[ex]))
            r["n_gravity_frame"] = int(gf.sum())
        else:
            r["pp_row_sums_nonempty_minmax"] = r["cls_sums_minmax"] = [1.0, 1.0]
            r["metric_tiers_consistent"] = r["orientation_flags_consistent"] = True
            r["gravity_source_consistent"] = True
            r["head_dispersion_valid"] = r["depth_dispersion_consistent"] = True
            r["n_gravity_frame"] = 0
        r["ok"] = bool(r["families_complete"] and all(fam_ok.values()) and r["families_agree_on_rows_and_layout"] and
                       r["labels_in_range"] and r["metric_tiers_consistent"] and r["orientation_flags_consistent"] and
                       r["gravity_source_consistent"] and r["head_dispersion_valid"] and
                       r["depth_dispersion_consistent"] and
                       abs(r["pp_row_sums_nonempty_minmax"][0] - 1) < 5e-3 and abs(r["pp_row_sums_nonempty_minmax"][1]
                                                                                   - 1) < 5e-3
                       and abs(r["cls_sums_minmax"][0] - 1) < 5e-3 and abs(r["cls_sums_minmax"][1] - 1) < 5e-3)
        res["stems"][stem] = r
        res["ok"] &= r["ok"]
    res["words_staleness"] = staleness(dirs["words"])
    if res["words_staleness"].get("status") != "no words yet":
        missing = [s for s in stems if not os.path.exists(words_path(dirs["words"], s))]
        res["words_missing_stems"] = missing[:50]
        res["words_complete"] = not missing
    return res


def cmd_verify(a):
    if not a.out or not os.path.isdir(os.path.join(a.out, "store")):
        sys.exit(f"verify: no store at {a.out}")              # never creates a store folder by itself
    dirs = open_store(a.out, roots_from_args(a), write=("graph",))
    stems = sorted(os.path.basename(p)[:-len(".rows.json")] for p in glob.glob(os.path.join(dirs["store"],
                                                                                            "*.rows.json")))
    res = verify_store(dirs, stems, quick=a.quick)
    jdump(res, os.path.join(dirs["gates"], "verify.json"))
    log(f"verify: {len(stems)} shards, ok={res['ok']}, words {res['words_staleness'].get('status')}"
        f"{'' if res.get('words_complete', True) else ' (INCOMPLETE)'}")
    if res["words_staleness"].get("status") == "RESCORE NEEDED":
        print("RESCORE NEEDED", flush=True)
        return 3
    return 0 if res["ok"] and res.get("words_complete", True) else 4


# ================================================================================================ textvec / vocab-open
def cmd_vocab_open(a):
    meta = build_open_vocabulary()
    log(f"open vocabulary: {meta['n_terms']:,} terms ({meta['n_multiword']:,} multi-word), vocab {meta['vocab_sha1'][:8]}"
        f" -> {OPEN_VOCAB_DIR}")
    return 0


def cmd_textvec(a):
    """Text-vector caches (patch space) for every family and form in CFG['words'], sha-stamped. Before building, a
    numerical check on 64 texts of the vocabulary: cut-after-end-token vs the full 77-token context."""
    import torch
    import dinotxt_bridge as B
    assert_cpu_or_armed(a.device)
    rss_watchdog(a.rss_cap_gb)
    torch.set_num_threads(a.threads)
    os.makedirs(TEXTVEC_DIR, exist_ok=True)
    model, tok, meta = load_dinotxt(torch, a.device, keep_text=True)
    model.visual_model = None
    templates_meta = B.meta_templates()
    shas = weight_shas()
    res = {}
    for fam, spec in CFG["words"]["families"].items():
        if a.family and fam != a.family:
            continue
        terms = load_terms(fam)
        vs = vocab_sha1(terms)
        for form in spec["forms"]:
            if fam == "measured" and form == "templated":
                mm = json.load(open(family_paths("measured")["templated"].replace(".npy", "_meta.json")))
                res[f"{fam}.{form}"] = {"existing_channel_b_matrix": True, "vocab_sha1_matches": mm.get("vocab_sha1") == vs}
                if mm.get("vocab_sha1") != vs:
                    raise SystemExit(f"F17: the channel-B templated matrix was built for {mm.get('vocab_sha1')}, "
                                     f"vocabulary on disk {vs}; rebuild it with s37_region_terms.build_text_matrices")
                continue
            p = textvec_path(fam, form, vs)
            mp = p.replace(".npy", "_meta.json")
            if os.path.exists(p) and os.path.exists(mp) and json.load(open(mp)).get("vocab_sha1") == vs:
                res[f"{fam}.{form}"] = {"cached": p}
                continue
            templates = ["{0}"] if form == "bare" else templates_meta
            rng = np.random.default_rng(0)
            probe = [terms[i] for i in rng.choice(len(terms), min(64, len(terms)), replace=False)]
            probe_t = [tp.format(t) for t in probe for tp in templates[:1]] + \
                      [templates[-1].format(t) for t in probe[:8]]
            full = encode_texts(torch, model, tok, probe_t, a.device, 64, truncate=False)
            cut = encode_texts(torch, model, tok, probe_t, a.device, 64, truncate=True)
            cmin = float((full * cut).sum(1).min())
            if cmin < CFG["text"]["truncation_check_cos_min"]:
                raise SystemExit(f"truncation check failed: cos min {cmin}")
            t0 = time.perf_counter()
            M = build_text_matrix(torch, model, tok, terms, templates, a.device, CFG["text"]["batch"])
            dt = time.perf_counter() - t0
            np.save(p, M.astype(np.float16))
            jdump({"family": fam, "form": form, "vocab_sha1": vs, "n_terms": len(terms), "dim": D,
                   "templates": templates if form == "bare" else f"meta_templates ({len(templates)})",
                   "method": CFG["text"]["method"], "truncation_check_cos_min": cmin,
                   "truncation_check_maxabs": float(np.abs(full - cut).max()),
                   "model_shas": {k: shas[k] for k in ("head_sha1", "backbone_sha1", "bridge_module_sha1")},
                   "device": a.device, "threads": a.threads, "seconds": dt, "texts_per_s": len(terms) * len(templates)
                   / dt, "matrix_sha1": sha1_file(p), "at": time.strftime("%Y-%m-%dT%H:%M:%S")}, mp)
            res[f"{fam}.{form}"] = {"built": p, "seconds": dt, "truncation_check_cos_min": cmin}
            log(f"textvec {fam}.{form}: {len(terms):,} terms in {dt:.0f} s ({len(terms) * len(templates) / dt:.1f}"
                f" texts/s), truncation check cos min {cmin:.7f}")
    jdump(res, os.path.join(TEXTVEC_DIR, "textvec_last.json"))
    return 0


# ================================================================================================ bench
def cmd_bench(a):
    """Timings for the projection, on the smoke photos and store (CPU): (1) the cuts with 'eigh' vs 'lanczos' on every
    real layer graph, ONE BLAS thread (run it with OPENBLAS_NUM_THREADS=1, as a pool worker runs); (2) the word stage's
    scoring throughput (real text matrices, both families, both nulls) on 4,096 nodes drawn like the smoke's nodes.
    A timing, not an instrument: nothing here is selected or stored beyond bench.json."""
    import torch
    assert_cpu_or_armed("cpu")
    out_dir = a.out or SMOKE_OUT
    torch.set_num_threads(a.threads)
    res = {"blas_threads_env": os.environ.get("OPENBLAS_NUM_THREADS"), "torch_threads": a.threads}
    model, _, _ = load_dinotxt(torch, "cpu")
    tower = Tower(torch, model, "cpu", CFG["layers"])
    t = {"affinity": [], "eigh": [], "lanczos": []}
    same, ncd = [], []
    for n in SMOKE_PHOTOS:
        z = np.load(os.path.join(QL, "maps", f"{n:02d}.npz"))
        _, chw, _ = decode_one((0, z["jpeg"].tobytes()))
        o = tower.forward(torch.from_numpy(chw[None]))
        for lay in CFG["layers"]:
            t0 = time.perf_counter()
            W = affinity(o["tokens"][lay][0].numpy())
            t["affinity"].append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            s1, n1, _ = nested_cuts(W, solver="eigh")
            t["eigh"].append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            s2, n2, _ = nested_cuts(W, solver="lanczos")
            t["lanczos"].append(time.perf_counter() - t0)
            same.append(bool(np.array_equal(s1, s2)))
            ncd.append(float(np.nanmax(np.abs(n1 - n2))))
    L = len(CFG["layers"])
    res["cuts"] = {"n_layer_graphs": len(same), "identical_parts": int(sum(same)), "ncut_maxabs": max(ncd),
                   "s_per_photo": {k: round(L * float(np.median(v)), 4) for k, v in t.items()}}
    del tower, model
    dirs = open_store(out_dir, write=())
    X, M = shard_nodes(dirs, "quicklook8")
    rng = np.random.default_rng(1)
    ffs = [FamilyForm(torch, f, fm, rng) for f, sp in CFG["words"]["families"].items() for fm in sp["forms"]]
    ref = Reference(torch, X, M["layer"], M["depth"], M["n"], ffs, rng)
    ref.get(())
    Y = gaussian_like(X, 4096, rng, np.linalg.norm(X.astype(np.float64), axis=1))
    t0 = time.perf_counter()
    score_nodes(torch, Y, [()] * len(Y), ffs, ref)
    dt = time.perf_counter() - t0
    V = sum(f.Tc.shape[0] for f in ffs) + sum(f.Rc.shape[0] for f in ffs)
    res["words"] = {"family_forms": [f.name for f in ffs], "vectors_scored_per_node": int(V),
                    "s_per_1000_nodes": round(1000 * dt / len(Y), 4), "flop_per_node": int(V * D * 2)}
    res["hubness"], res["split_solver"] = CFG["words"]["hubness"], CFG["split_solver"]
    jdump(res, os.path.join(out_dir, "bench.json"))
    log(json.dumps(res))
    return 0


# ================================================================================================ projection
def cmd_project(a):
    """Projected corpus cost: measured CPU numbers (smoke + bench) and the io bench's GPU rates (its own estimates:
    MoGe-3 on the 4090 and the hook / pooling overhead were not measured). Every figure says which it is."""
    out = a.out or SMOKE_OUT
    sm = json.load(open(os.path.join(out, "smoke_report.json")))
    bench = json.load(open(os.path.join(out, "bench.json"))) if os.path.exists(os.path.join(out, "bench.json")) else None
    io_ = json.load(open(IO_PROJECTION))
    N = N_CORPUS
    t = sm["timing_s_per_photo"]
    res = {"measured_cpu_s_per_photo_smoke": t, "decode_s_per_photo": sm["decode_s_per_photo"],
           "write_s_per_photo": sm["write_s_per_photo"],
           "cpu_only_corpus_days": round(N * t["wall_s"] / 86400, 1)}
    cut = {"eigh": t["cuts_s"], "lanczos": None}
    aff = t["affinity_s"]
    if bench:
        cut = {k: bench["cuts"]["s_per_photo"][k] for k in ("eigh", "lanczos")}
        aff = bench["cuts"]["s_per_photo"]["affinity"]
        res["cuts_bench"] = bench["cuts"]
    sp = t["spatial_s"]
    res["cpu_stage_s_per_photo (one core; affinity + cuts + spatial index)"] = {
        k: round(aff + v + sp, 3) for k, v in cut.items() if v is not None}
    rates = {k: v["both_img_s"] for k, v in io_["gpu"].items()}
    res["gpu_rate_img_s_both_cards (io bench; partly estimated)"] = rates
    res["corpus"] = {}
    for k, r in rates.items():
        d = {"days_steady": round(N / r / 86400, 2), "days_at_stream_efficiency_0.84": round(N / r / 86400 / 0.84, 2)}
        for solver, v in cut.items():
            if v is None:
                continue
            per = aff + v + sp
            d[f"cpu_pool_cores_needed_{solver}"] = round(r * per, 1)
            for cores in (8, 12, 16):
                d[f"cpu_bound_img_s_{solver}_{cores}_cores"] = round(cores / per, 1)
        res["corpus"][k] = d
    # storage per family: exact bytes per frame from the array layouts (the packed header and rows.json add < 0.2 GB
    # per family over 2,028 shards), the words at their node-set upper bound; measured file bytes beside them
    per_frame, per_node, n_all, n_fit = family_bytes_model()
    need = projected_family_bytes()
    meas = {"smoke_8_photos_all_fit_sample": sm.get("file_bytes_per_photo")}
    try:
        dirs = open_store(out, write=())
        for rp in sorted(glob.glob(os.path.join(dirs["store"], "*.rows.json"))):
            rr = json.load(open(rp))
            if rr.get("stem") == "quicklook8" or not rr.get("n_done") or rr.get("partial"):
                continue
            m = {f: v["bytes"] / rr["n_done"] for f, v in (rr.get("families") or {}).items()}
            wp = words_path(dirs["words"], rr["stem"])
            if os.path.exists(wp):
                m["words"] = os.path.getsize(wp) / rr["n_done"]
                m["words_nodes_per_frame"] = read_packed_meta(wp)["record"]["n_nodes"] / rr["n_done"]
            meas[f"real_shard {rr['stem']} ({rr['n_done']} frames, {rr.get('n_sample_rows', 0)} fit-sample)"] = m
    except SystemExit:
        pass
    res["storage"] = {
        "frames": N_CORPUS, "fit_sample_frames": N_FIT_SAMPLE, "shards": N_SHARDS,
        "bytes_per_frame_exact": per_frame, "words_bytes_per_node": per_node,
        "words_nodes_per_frame_max": {"all_frames": n_all, "fit_sample": n_fit},
        "measured_file_bytes_per_photo": meas,
        "projected_GB": {f: round(v / 1e9, 1) for f, v in need.items()},
        "projected_GiB": {f: round(v / 2 ** 30, 1) for f, v in need.items()},
        "total_GB": round(sum(need.values()) / 1e9, 1), "total_GiB": round(sum(need.values()) / 2 ** 30, 1)}
    res["placement_proposal"] = propose_placement(need)
    if bench:
        n_nodes = N_CORPUS * n_all + N_FIT_SAMPLE * (n_fit - n_all)
        w = bench["words"]
        res["words_stage"] = {"nodes": n_nodes, "hubness": bench.get("hubness"),
                              "cpu_s_per_1000_nodes_measured": w["s_per_1000_nodes"],
                              "cpu_days_measured_rate": round(n_nodes * w["s_per_1000_nodes"] / 1000 / 86400, 1),
                              "pflop": round(n_nodes * w["flop_per_node"] / 1e15, 1),
                              "one_gpu_hours_estimate": "about 1-3 h: the arithmetic is under an hour at 50-100 "
                                                        "TFLOP/s; reading the aligned family (~540 GB) and the top-k "
                                                        "/ null comparisons add the rest (ESTIMATE, not measured)"}
    jdump(res, os.path.join(out, "projection.json"))
    log(json.dumps(res, indent=1, default=str))
    return 0


# ================================================================================================ placement
# The drives the proposal may use (ext4 + DISK_1 NTFS for the large families), and the exFAT drives it may only
# LIST as a fallback (never enabled here: ATTN_ALLOW_EXFAT=1 is the user's call).
PROPOSAL_DRIVES = {"root": "/", "DISK_1": "/media/jubooz/DISK_1", "DISK_2": "/media/jubooz/DISK_2",
                   "EXTERNAL_4": "/media/jubooz/EXTERNAL_4"}
EXFAT_DRIVES = {"DISK_3": "/media/jubooz/DISK_3", "EXTERNAL_3": "/media/jubooz/EXTERNAL_3", "Data_1": "/media/jubooz/Data_1"}
HEADER_BYTES_MAX = 64 * 1024                  # packed header per file (measured: a few KB) and rows.json per shard


def family_bytes_model():
    """Exact array bytes per frame of every fixed-shape family (from assemble_families' own layouts), the words' bytes
    per node, and the configured node set's nodes per frame (an upper bound: empty parts get no words)."""
    fa = assemble_families(1, [], [], {}, {})
    per_frame = {f: int(sum(np.asarray(v).nbytes for v in arrs.values())) for f, arrs in fa.items()}
    per_frame["sample"] = 4                                    # one int32 row index per fit-sample frame
    W = CFG["words"]
    n_ff = sum(len(sp["forms"]) for sp in W["families"].values())
    per_node = 4 + 1 + 1 + 2 + n_ff * W["top_k"] * (4 + 2 + 2 + 2)        # row, layer, heap, n + ids / 3 x fp16
    L = len(CFG["layers"])
    n_all = L * sum(2 ** d for d in W["node_depths_all_frames"])
    n_fit = L * sum(2 ** d for d in W["node_depths_fit_sample"])
    return per_frame, per_node, n_all, n_fit


def projected_family_bytes():
    """Corpus bytes per family (upper bounds: headers and rows.json at HEADER_BYTES_MAX per shard, every word node)."""
    per_frame, per_node, n_all, n_fit = family_bytes_model()
    hdr = HEADER_BYTES_MAX * N_SHARDS
    out = {f: per_frame[f] * N_CORPUS + hdr for f in ("graph", "raw", "aligned", "grid")}
    out["graph"] += hdr                                                      # rows.json
    out["sample"] = per_frame["sample"] * N_FIT_SAMPLE + hdr
    out["words"] = per_node * (n_all * N_CORPUS + (n_fit - n_all) * N_FIT_SAMPLE) + hdr
    return out


def _drive_state(drives):
    out = {}
    for name, mnt in drives.items():
        if not (mnt == "/" or os.path.ismount(mnt)):
            continue
        out[name] = {"mount": mnt, "fs": fs_type(mnt), "free": free_bytes(mnt), "keep": keep_free_bytes(mnt)}
        out[name]["usable"] = out[name]["free"] - out[name]["keep"]
    return out


def _best_assignment(units, drives, allow_ntfs=True):
    """Every assignment of the units to the drives the file-system rules allow: the feasible one with the largest
    smallest headroom (ties: fewer drives), or, when none fits, the one with the smallest total overflow."""
    names = list(units)
    best_ok, best_over = None, None
    for combo in itertools.product(list(drives), repeat=len(names)):
        if any(not family_fs_allowed("graph" if u == "graph+sample" else u, drives[d]["fs"], allow_ntfs, False)
               for u, d in zip(names, combo)):
            continue
        use = {}
        for u, d in zip(names, combo):
            use[d] = use.get(d, 0) + units[u]
        over = {d: max(0, b - drives[d]["usable"]) for d, b in use.items()}
        tot = sum(over.values())
        rec = {"assign": dict(zip(names, combo)), "use": use, "overflow": {d: v for d, v in over.items() if v}}
        if tot == 0:
            head = min(drives[d]["usable"] - b for d, b in use.items())
            key = (head, -len(use))
            if best_ok is None or key > best_ok[0]:
                best_ok = (key, rec)
        elif best_over is None or tot < best_over[0]:
            best_over = (tot, rec)
    return (best_ok[1] if best_ok else None), (best_over[1] if best_over else None)


def _describe(rec, drives, units):
    if rec is None:
        return None
    gib = lambda b: round(b / 2 ** 30, 1)                                       # noqa: E731
    out = {"families_on": {d: [u for u, dd in rec["assign"].items() if dd == d] for d in rec["use"]},
           "per_drive": {d: {"writes_GiB": gib(b), "free_now_GiB": gib(drives[d]["free"]),
                             "free_after_GiB": gib(drives[d]["free"] - b), "keep_free_GiB": gib(drives[d]["keep"]),
                             "fs": drives[d]["fs"]} for d, b in rec["use"].items()}}
    if rec["overflow"]:
        out["shortfall_GiB"] = {d: gib(v) for d, v in rec["overflow"].items()}
    return out


def propose_placement(need):
    """A concrete placement of the families over root / DISK_1 / DISK_2 / EXTERNAL_4 within the keep-free margins
    (NTFS for the large families only), else the smallest shortfall; plus the smallest single exFAT fallback that
    would close it (listed, never enabled)."""
    units = {"graph+sample": need["graph"] + need["sample"], "raw": need["raw"], "aligned": need["aligned"],
             "grid": need["grid"], "words": need["words"]}
    drives = _drive_state(PROPOSAL_DRIVES)
    ok, over = _best_assignment(units, drives)
    res = {"units_GiB": {u: round(b / 2 ** 30, 1) for u, b in units.items()},
           "drives_now_GiB": {d: {"free": round(v["free"] / 2 ** 30, 1), "keep_free": round(v["keep"] / 2 ** 30, 1),
                                  "usable": round(v["usable"] / 2 ** 30, 1), "fs": v["fs"]} for d, v in drives.items()},
           "fits_without_exfat": ok is not None, "proposal": _describe(ok, drives, units),
           "smallest_shortfall": _describe(over, drives, units) if ok is None else None}
    fb = []
    xd = _drive_state(EXFAT_DRIVES)
    for u in ("grid", "words", "raw", "aligned"):
        for xname, x in xd.items():
            if x["fs"] not in EXFAT_FS or x["usable"] < units[u]:
                continue
            rest = {k: v for k, v in units.items() if k != u}
            ok2, _ = _best_assignment(rest, drives)
            if ok2 is not None:
                d = _describe(ok2, drives, rest)
                d["exfat"] = {"family": u, "drive": xname, "writes_GiB": round(units[u] / 2 ** 30, 1),
                              "free_now_GiB": round(x["free"] / 2 ** 30, 1),
                              "free_after_GiB": round((x["free"] - units[u]) / 2 ** 30, 1),
                              "files_in_its_folder": N_SHARDS}
                fb.append((units[u], -x["free"], d))
    fb.sort(key=lambda z: (z[0], z[1]))
    res["exfat_fallbacks_smallest_first"] = [z[2] for z in fb]
    res["exfat_note"] = ("exFAT is never enabled by this code: a fallback runs only with ATTN_ALLOW_EXFAT=1 in the "
                         "approved launch line, for one large file per shard (2,028 files in one folder, < 5,000)")
    return res


def placement_check(anchor, roots, allow_ntfs, allow_exfat):
    """The driver's pre-flight: resolve the store's placement (creating nothing), apply the file-system rules to every
    family, and per mount compare the bytes still to write (projected minus what the family's files already hold)
    with the free space minus the keep-free margin. Returns (ok, report)."""
    fams, rec = resolve_placement(anchor, roots)
    need = projected_family_bytes()
    rep = {"anchor": os.path.realpath(anchor), "recorded_placement": bool(rec), "families": {}, "mounts": {}}
    ok = True
    moved = [f for f, p in fams.items() if rec and rec.get("mounts", {}).get(f) and
             rec["mounts"][f] != mount_point(p)]
    if moved:
        rep["drive_changed_since_recorded"] = moved
        ok = False
    for f, folder in fams.items():
        t = fs_type(folder)
        allowed = family_fs_allowed(f, t, allow_ntfs, allow_exfat)
        have = 0
        if os.path.isdir(folder):
            for e in os.scandir(folder):
                if owned_file(f, e.name):
                    try:
                        have += e.stat().st_size
                    except OSError:
                        pass
        todo = max(0, need[f] - have)
        m = mount_point(folder)
        rep["families"][f] = {"folder": folder, "fs": t, "fs_allowed": allowed, "mount": m,
                              "projected_GiB": round(need[f] / 2 ** 30, 1), "written_GiB": round(have / 2 ** 30, 1),
                              "to_write_GiB": round(todo / 2 ** 30, 1)}
        ok &= allowed
        rep["mounts"].setdefault(m, {"to_write": 0})["to_write"] += todo
    for m, v in rep["mounts"].items():
        fr, kp, tw = free_bytes(m), keep_free_bytes(m), v.pop("to_write")
        v.update(free_GiB=round(fr / 2 ** 30, 1), keep_free_GiB=round(kp / 2 ** 30, 1), to_write_GiB=round(tw / 2 ** 30, 1),
                 free_after_GiB=round((fr - tw) / 2 ** 30, 1), fits=bool(fr - tw >= kp))
        ok &= v["fits"]
    rep["ok"] = bool(ok)
    return ok, rep


def cmd_placement(a):
    if not a.out:
        sys.exit("placement: --out <anchor> is required")
    ok, rep = placement_check(a.out, roots_from_args(a), os.environ.get("ATTN_ALLOW_NTFS") == "1",
                              os.environ.get("ATTN_ALLOW_EXFAT") == "1")
    print(json.dumps(rep, indent=1), flush=True)
    return 0 if ok else 5


def roots_from_args(a):
    """Family roots from the command line only (never from the environment: the driver's GPU identity smoke must not
    pick up the corpus roots)."""
    return {f: getattr(a, f"root_{f}", None) for f in FAMILIES if f != "graph" and getattr(a, f"root_{f}", None)}


def words_stems(dirs, allow_partial):
    """The shards the word stage covers: every rows.json of the store; without allow_partial the store must be complete
    (every stream shard done, none partial, all under the current config), since the reference is built from the
    fit-sample nodes of every shard."""
    import extract_vitl_patch_stream as X
    stems = sorted(os.path.basename(p)[:-len(".rows.json")] for p in glob.glob(os.path.join(dirs["store"],
                                                                                            "*.rows.json")))
    if not allow_partial:
        want = X.cls_stems()
        missing = sorted(set(want) - set(stems))
        bad = [s for s in stems if (lambda r: r.get("partial") or r.get("identity", {}).get("cfg_sha1")
                                    != cfg_sha1())(json.load(open(os.path.join(dirs["store"], s + ".rows.json"))))]
        if missing or bad or set(stems) - set(want):
            sys.exit(f"words REFUSED: the store is not complete ({len(missing)} of {len(want)} shards missing, "
                     f"{len(bad)} partial or under another config, {len(set(stems) - set(want))} unknown); "
                     f"first missing: {missing[:5]}")
    return stems


def parse_depths(s):
    return sorted({int(x) for x in str(s).split(",") if x.strip()}) if s else None


def cmd_ondemand(a):
    """The word stage for another node set (default: depths 1-3 on every frame) into its own folder, never over the
    stored words, against the SAME reference; then a node-by-node comparison with the stored words on the nodes both
    hold (report: <words-out>/ondemand_report.json)."""
    import torch
    refuse_without_marker()
    assert_cpu_or_armed(a.device)
    rss_watchdog(a.rss_cap_gb)
    torch.set_num_threads(a.threads)
    if not a.out or not a.words_out:
        sys.exit("ondemand: --out <anchor> and --words-out <folder> are required")
    dirs = open_store(a.out, roots_from_args(a), write=())
    wout = os.path.realpath(a.words_out)
    if wout == os.path.realpath(dirs["words"]):
        sys.exit("REFUSED: on-demand words go to their own folder, never over the stored words")
    t = fs_type(wout)
    if not family_fs_allowed("words", t, os.environ.get("ATTN_ALLOW_NTFS") == "1",
                             os.environ.get("ATTN_ALLOW_EXFAT") == "1"):
        sys.exit(f"REFUSED (file system): {wout} is on {t}")
    check_folder_capacity({wout: ["words"]}, N_SHARDS)
    os.makedirs(wout, exist_ok=True)
    stems = words_stems(dirs, a.allow_partial)
    da = parse_depths(a.node_depths) or [1, 2, 3]
    ds = parse_depths(a.node_depths_sample) or sorted(set(CFG["words"]["node_depths_fit_sample"]) | set(da))
    t0 = time.perf_counter()
    wm = run_words(torch, dirs, stems, allow_partial=a.allow_partial, device=a.device, words_dir=wout,
                   depths_all=da, depths_sample=ds)
    rep = {"node_set": wm["node_set"], "stems": stems, "seconds": time.perf_counter() - t0,
           "n_nodes": wm["timing"]["n_nodes"]}
    smp = os.path.join(dirs["words"], "words_meta.json")
    if os.path.exists(smp):
        sm = json.load(open(smp))
        have = [s for s in stems if os.path.exists(words_path(dirs["words"], s))]
        rep["stored_node_set"] = sm.get("node_set")
        rep["reference_sha1_equal"] = sm.get("reference_sha1") == wm["reference_sha1"]
        rep["compare_with_stored"] = compare_words(dirs["words"], wout, have, list(wm["families"]))
    jdump(rep, os.path.join(wout, "ondemand_report.json"))
    log(f"ondemand: {json.dumps(rep, default=str)[:1500]}")
    return 0


# ================================================================================================ battery
def refuse_without_marker():
    if not (os.path.exists(MARKER) and json.load(open(MARKER)).get("sha") == code_sha1()):
        sys.exit("REFUSED: the corpus-pass battery marker is missing or stale (run `battery`)")


def planted_tokens(rng, spec, dim=64, noise=0.35):
    """Tokens on the 33x33 grid with planted NESTED groups: level-1 halves (left/right), level-2 quarters, level-3
    eighths, each level adding its own direction with its own strength (stronger at the top)."""
    rr, cc = np.meshgrid(np.arange(G), np.arange(G), indexing="ij")
    g1 = (cc >= spec["c1"]).astype(int)
    g2 = g1 * 2 + (rr >= spec["r2"]).astype(int)
    g3 = g2 * 2 + ((cc % (G // 2 + 1)) >= spec["c3"]).astype(int)
    basis = rng.standard_normal((3, 8, dim))
    X = np.zeros((G, G, dim))
    for lvl, (g, s) in enumerate(((g1, spec["s"][0]), (g2, spec["s"][1]), (g3, spec["s"][2]))):
        X += s * basis[lvl][g]
    X += noise * rng.standard_normal(X.shape) + 3.0 * rng.standard_normal(dim)   # common offset (like real tokens)
    return X.reshape(NP, dim), {1: g1.ravel(), 2: g2.ravel(), 3: g3.ravel()}


def same_partition(a, b):
    """True when two labelings define the same partition (up to relabelling)."""
    pairs = set(zip(np.asarray(a).tolist(), np.asarray(b).tolist()))
    return len(pairs) == len(set(np.asarray(a).tolist())) == len(set(np.asarray(b).tolist()))


def synthetic_plane_run(f=259.0, h=2.5, wall_m=None, wall_rows=None):
    """A level camera (90 deg HFOV on the 518 crop, principal point at the centre) over flat ground at height h; sky
    (invalid) above the horizon; optionally a vertical wall at wall_m metres covering pixel rows wall_rows."""
    cx = cy = CROP / 2
    v = (np.arange(CROP) + 0.5)[:, None] * np.ones((1, CROP))
    depth = np.full((CROP, CROP), np.inf)
    mask = v > cy + 0.5
    depth[mask] = h * f / (v[mask] - cy)
    nrm = np.zeros((CROP, CROP, 3))
    nrm[..., 1] = -1.0                                                     # ground faces up (-y in the camera frame)
    if wall_m is not None:
        wr = np.zeros((CROP, CROP), bool)
        wr[wall_rows[0]:wall_rows[1]] = True
        wm = wr & ((depth > wall_m) | ~mask)
        depth[wm] = wall_m
        mask = mask | wm
        nrm[wm] = [0.0, 0.0, -1.0]                                          # the wall faces the camera
    u = (np.arange(CROP) + 0.5)[None, :] * np.ones((CROP, 1))
    pts = np.stack([(u - cx) / f * depth, (v - cy) / f * depth, depth], -1)
    K = np.array([[f / CROP, 0, 0.5], [0, f / CROP, 0.5], [0, 0, 1.0]])
    return {"depth": np.where(mask, depth, np.inf), "mask": mask, "normal": nrm.astype(np.float32),
            "points": np.where(mask[..., None], pts, 0.0), "intrinsics": K}


def synthetic_tilted_run(pitch_down_deg, roll_deg, f=259.0, h=2.5, ramp=None, keep=None):
    """Ray-cast MoGe-3-like outputs for a camera at height h, pitched down and rolled, over flat ground (world up
    normal), optionally with a ramp that rises at ramp=(start_m, slope_deg) away from the camera. World: X right, Y up,
    Z forward; camera axes OpenCV (x right, y down, z forward) as columns xc, yc, zc in world coordinates. keep: an
    optional (518, 518) mask of pixels allowed to be valid. Returns (run, label per pixel 0 ground / 1 ramp / 2 none,
    the true up direction in camera axes)."""
    th, ph = math.radians(pitch_down_deg), math.radians(roll_deg)
    xc, yc, zc = np.array([1.0, 0, 0]), np.array([0, -math.cos(th), -math.sin(th)]), np.array([0, -math.sin(th),
                                                                                              math.cos(th)])
    xc, yc = math.cos(ph) * xc + math.sin(ph) * yc, -math.sin(ph) * xc + math.cos(ph) * yc
    Rm = np.stack([xc, yc, zc], 1)                                         # camera -> world
    cx = cy = CROP / 2
    u = (np.arange(CROP) + 0.5)[None, :] * np.ones((CROP, 1))
    v = (np.arange(CROP) + 0.5)[:, None] * np.ones((1, CROP))
    dc = np.stack([(u - cx) / f, (v - cy) / f, np.ones_like(u)], -1)       # (518, 518, 3), z = 1
    dw = dc @ Rm.T
    C = np.array([0.0, h, 0.0])
    t = np.full((CROP, CROP), np.inf)
    lab = np.full((CROP, CROP), 2, np.int8)
    with np.errstate(divide="ignore", invalid="ignore"):
        tg = np.where(dw[..., 1] < 0, -h / dw[..., 1], np.inf)
        zg = C[2] + tg * dw[..., 2]
        g_ok = np.isfinite(tg) & ((ramp is None) | (zg < (ramp[0] if ramp else 0)))
        t[g_ok], lab[g_ok] = tg[g_ok], 0
        if ramp is not None:
            al = math.radians(ramp[1])
            nr = np.array([0.0, math.cos(al), -math.sin(al)])
            tr = (nr @ (np.array([0.0, 0.0, ramp[0]]) - C)) / (dw @ nr)
            zr = C[2] + tr * dw[..., 2]
            r_ok = ~g_ok & (tr > 0) & (zr >= ramp[0])
            t[r_ok], lab[r_ok] = tr[r_ok], 1
    mask = np.isfinite(t) if keep is None else np.isfinite(t) & keep
    lab[~mask] = 2
    up_w = np.array([0.0, 1.0, 0.0])
    n_by = {0: up_w, 1: None if ramp is None else np.array([0.0, math.cos(math.radians(ramp[1])),
                                                             -math.sin(math.radians(ramp[1]))])}
    nrm = np.zeros((CROP, CROP, 3))
    for k_, nw in n_by.items():
        if nw is not None:
            nrm[lab == k_] = Rm.T @ nw                                     # world normal in camera axes
    depth = np.where(mask, t, np.inf)                                      # z-depth: dc has z = 1
    pts = np.where(mask[..., None], dc * np.where(mask, t, 0.0)[..., None], 0.0)
    K = np.array([[f / CROP, 0, 0.5], [0, f / CROP, 0.5], [0, 0, 1.0]])
    run = {"depth": depth, "mask": mask, "normal": nrm.astype(np.float32), "points": pts.astype(np.float32),
           "intrinsics": K}
    return run, lab, Rm.T @ up_w


def cell_majority_slots(lab, code):
    """(1089,) uint8 slots from a pixel label map: each cell takes code[majority label of its pixels]."""
    cnt = np.stack([np.bincount(PIX_CELL, weights=(lab.ravel() == k).astype(float), minlength=NP) for k in (0, 1, 2)], 1)
    return np.asarray([code[int(k)] for k in cnt.argmax(1)], np.uint8)


def cmd_battery(a):
    import torch
    sys.path.insert(0, os.path.join(R, "tools", "dinov3"))
    torch.set_num_threads(min(a.threads, 8))
    os.makedirs(BATTERY_DIR, exist_ok=True)
    rng = np.random.default_rng(20260921)
    gates, info = {}, {}

    # 1. attention recompute identity (the real DINOv3 attention class, random weights, RoPE on a 6x6 grid + 5 prefix)
    import dinov3.layers.attention as DA
    from dinov3.layers.rope_position_encoding import RopePositionEmbedding
    torch.manual_seed(0)
    attn = DA.SelfAttention(64, num_heads=4, qkv_bias=True).eval()
    rope = RopePositionEmbedding(64, num_heads=4, base=100.0)
    xx = torch.randn(2, 5 + 36, 64)
    captured = {}
    orig = attn.compute_attention

    def ca(qkv, attn_bias=None, rope=None):
        B, N, _ = qkv.shape
        C, H = attn.qkv.in_features, attn.num_heads
        t = qkv.reshape(B, N, 3, H, C // H)
        q, k, v = [z.transpose(1, 2) for z in torch.unbind(t, 2)]
        if rope is not None:
            q, k = attn.apply_rope(q, k, rope)
        out = orig(qkv, attn_bias=attn_bias, rope=rope)
        A = torch.softmax((q.float() @ k.float().transpose(-1, -2)) * attn.scale, dim=-1)
        captured.update(q=q.float(), k=k.float(), A=A, err=((A @ v.float()).transpose(1, 2).reshape(B, N, C) -
                                                             out).abs().max().item() / out.abs().max().item())
        return out
    attn.compute_attention = ca
    with torch.no_grad():
        attn(xx, rope=rope(H=6, W=6))
    A2 = attention_from_qk(captured["q"][0], captured["k"][0], attn.scale)
    gates["attention_recompute_matches_fused"] = captured["err"] < 1e-5
    gates["attention_from_stored_qk_equals_hook"] = bool(torch.equal(A2, captured["A"][0]))
    info["attention_rel_err"] = captured["err"]

    # 2. planted-part graph recovery + cut costs in planted order + structure-free control + per-layer difference
    spec_a = {"c1": 16, "r2": 17, "c3": 8, "s": (3.0, 2.0, 1.2)}
    Xa, truth_a = planted_tokens(rng, spec_a)
    slot_a, nc_a, lm_a = nested_cuts(affinity(Xa), solver="eigh")
    slot_al, nc_al, _ = nested_cuts(affinity(Xa), solver="lanczos")
    rec = {d: same_partition(node_of_slot(slot_a, d), truth_a[d]) for d in (1, 2, 3)}
    gates["planted_nested_parts_recovered_d1_d2_d3"] = all(rec.values())
    lvl_cost = [np.nanmean(nc_a[0:1]), np.nanmean(nc_a[1:3]), np.nanmean(nc_a[3:7])]
    gates["cut_costs_rise_with_depth_as_planted"] = bool(lvl_cost[0] < lvl_cost[1] < lvl_cost[2])
    gates["lanczos_equals_eigh"] = bool(np.array_equal(slot_a, slot_al))
    Xn = 0.35 * rng.standard_normal((NP, 64)) + 3.0 * rng.standard_normal(64)
    _, nc_n, _ = nested_cuts(affinity(Xn))
    gates["structure_free_costs_higher"] = bool(np.nanmin(nc_n) > np.nanmax(nc_a[0:3]))
    info["ncut_planted_by_level"], info["ncut_noise_min"] = lvl_cost, float(np.nanmin(nc_n))
    spec_b = {"c1": 12, "r2": 10, "c3": 4, "s": (3.0, 2.0, 1.2)}
    Xb, truth_b = planted_tokens(np.random.default_rng(7), spec_b)
    slot_b, _, _ = nested_cuts(affinity(Xb))
    gates["layers_group_differently_when_planted_differently"] = bool(
        same_partition(node_of_slot(slot_b, 1), truth_b[1]) and not same_partition(slot_a, slot_b))
    # early-stop slots stay exact unions: a 12-patch graph with min_n 8 stops at depth 1 or 2
    Xs = rng.standard_normal((12, 16))
    ss, _, _ = nested_cuts(affinity(Xs), depth=3, min_n=8)
    # quicklook wrote the stopping depth's own index (0 / 1 at depth 1), which collides with deeper labels; the pass
    # writes the leftmost depth-3 descendant, so the depth-1 parts stay distinct
    Ws_ = affinity(Xs)
    leaves = []                                            # independent bookkeeping: (depth, gid, members) per leaf
    stack = [(np.arange(12), 0, 0)]
    while stack:
        idx, d_, g_ = stack.pop()
        if d_ == 3 or len(idx) < 8:
            leaves.append((d_, g_, idx))
            continue
        u_, _ = fiedler(Ws_[np.ix_(idx, idx)], "eigh")
        sd_ = u_ > u_.mean()
        stack += [(idx[~sd_], d_ + 1, 2 * g_), (idx[sd_], d_ + 1, 2 * g_ + 1)]
    ok_leaf = all(set(ss[m].tolist()) == {g_ << (3 - d_)} for d_, g_, m in leaves if len(m))
    gates["early_stop_slots_are_leftmost_descendants"] = bool(ok_leaf and len(set(ss.tolist())) ==
                                                               sum(1 for x in leaves if len(x[2])) and
                                                               len(set(node_of_slot(ss, 1).tolist())) == 2)
    info["early_stop_leaves"] = [(int(d_), int(g_), int(len(m))) for d_, g_, m in leaves]
    info["early_stop_slots"] = ss.tolist()

    # 3. node pooling identity vs direct pooling (vectors and attention), register renormalisation
    H = 4
    logits = torch.randn(H, NPRE + NP, NPRE + NP, dtype=torch.float64) * 2
    A = torch.softmax(logits, -1)
    slot = rng.integers(0, NSLOT, NP).astype(np.uint8)
    slot[slot == 5] = 4                                                       # one empty slot
    pp, cl, cr, sr, cnt = pool_attention(A, slot)
    par = parents_attention(pp, cl, sr, cnt)
    worst = 0.0
    for d in (1, 2, 3):
        lab = node_of_slot(slot, d)
        members = {j: np.flatnonzero(lab == j) for j in range(2 ** d) if (lab == j).any()}
        ref = pool_attention_direct(A.numpy(), members)
        pd_, cd_, rd_, nd_ = par[d]
        for ja in members:
            for jb in members:
                worst = max(worst, float(np.abs(ref[("pp", ja, jb)] - pd_[:, ja, jb]).max()))
            worst = max(worst, float(np.abs(ref[("cls", ja)] - cd_[:, ja]).max()))
            worst = max(worst, float(np.abs(ref[("rem", ja)] - rd_[:, ja]).max()))
    gates["attention_parents_equal_direct_pooling"] = worst < 1e-10
    ok_rows = np.allclose(pp.sum(-1)[:, cnt > 0], 1.0) and np.allclose(cl.sum(-1), 1.0)
    gates["register_removed_rows_renormalised_to_1"] = bool(ok_rows)
    gates["attention_head_dispersion_is_population_std"] = bool(
        np.array_equal(attention_head_dispersion(pp), np.asarray(pp, np.float32).std(0, ddof=0)) and
        CFG["attention"]["pp_head_dispersion"] == "population_std")
    Ap = A.numpy()[:, NPRE:, :]
    rem = Ap[:, :, :NPRE].sum(-1)
    App = Ap[:, :, NPRE:] / (1 - rem)[..., None]
    gates["removed_share_restores_original"] = bool(np.allclose(App * (1 - rem)[..., None] + 0, Ap[:, :, NPRE:]) and
                                                     np.allclose(App.sum(-1) * (1 - rem) + rem, 1.0))
    info["attention_parent_maxabs"] = worst
    V = rng.standard_normal((NP, 32))
    cnt_v = np.bincount(slot, minlength=NSLOT).astype(np.float64)
    vs = np.zeros((NSLOT, 32))
    for s in range(NSLOT):
        if cnt_v[s]:
            vs[s] = V[slot == s].mean(0)
    pv = children_to_parents(vs, cnt_v)
    wv = 0.0
    for d in (1, 2):
        lab = node_of_slot(slot, d)
        for j in range(2 ** d):
            if (lab == j).any():
                wv = max(wv, float(np.abs(V[lab == j].mean(0) - pv[d][0][j]).max()))
    gates["vector_parents_equal_direct_pooling"] = wv < 1e-12
    q8, s8 = quant8(vs.astype(np.float32))
    pq = children_to_parents(dequant8(q8, s8), cnt_v)
    cq = min(float(cos_rows(pq[d][0][pq[d][1] > 0], pv[d][0][pv[d][1] > 0]).min()) for d in (1, 2))
    gates["int8_parents_cos_ge_0.9999"] = cq >= 0.9999
    info["int8_parent_cos_min"] = cq
    packed = pack_labels(np.stack([slot, slot[::-1].copy(), (slot + 1) % 8, slot]))
    gates["label_packing_round_trip"] = bool(np.array_equal(unpack_labels(packed, 4),
                                                            np.stack([slot, slot[::-1], (slot + 1) % 8, slot])))
    fg_slot = np.full((G, G), 7, np.uint8)
    fg_slot[0, 0] = fg_slot[2, 2] = 0
    fg_slot[0, 1] = 1
    fg = fragmentation_geometry(fg_slot, 3)
    gates["fragmentation_geometry_derived_from_labels"] = bool(
        fg[0]["n_cells"] == 2 and fg[0]["pieces4"] == 2 and fg[0]["pieces8"] == 2 and
        fg[0]["largest_piece_share4"] == 0.5 and fg[0]["bbox"] == [0, 2, 0, 2] and
        fragmentation_geometry(fg_slot, 2)[0]["n_cells"] == 3)
    gates["cpu_pilot_storage_decisions_pinned"] = bool(
        CFG["layers"] == [6, 12, 18, 24] and CFG["split_depth"] == 3 and
        CFG["vectors"]["stored_depth"] == 3 and CFG["vectors"]["insurance_store"].startswith("none") and
        CFG["cpu_pilot_amendment"]["depth4_16part_store"] is False and
        CFG["cpu_pilot_amendment"]["pq_insurance_store"] is False)

    # 4. spatial-index geometry on a synthetic plane (known horizon / FOV / depth) + parity with parts_attrs
    import depth_reliability as DR
    run = synthetic_plane_run(wall_m=50.0, wall_rows=(262, 300))
    geo = {"source": "google", "crop_hfov_deg": 90.0, "f_crop_px": 259.0, "cx_crop": 259.0, "cy_crop": 259.0,
           "level_by_construction": True, "stored_wh": [518, 518]}
    rows_c = np.repeat(np.arange(G), G).reshape(G, G)
    band = np.clip((rows_c - 16) // 2, 0, 7)                                 # 8 horizontal bands below the horizon
    band[rows_c < 16] = 0
    slots_l = np.stack([band.ravel().astype(np.uint8)] * len(CFG["layers"]))
    na, ea, cam, cfl, ex = spatial_frame(slots_l, run, geo)
    li = 0
    dec = [decode_node_attr(na[li, heap(3, j) - 1]) for j in range(NSLOT)]
    # expected: elevation of each band = median over its pixels of atan2(cy - v, sqrt(f^2 + (u - cx)^2))
    pc = np.arange(CROP) + 0.5
    elev = np.degrees(np.arctan2(259 - pc[:, None], np.sqrt(259.0 ** 2 + (pc[None, :] - 259) ** 2)))
    lab_px = band.ravel()[PIX_CELL].reshape(CROP, CROP)
    e_err = max(abs(np.median(elev[lab_px == j]) - dec[j]["elevation_deg"]["median"]) for j in range(NSLOT))
    gates["plane_elevation_within_0.5deg"] = e_err <= 0.5 + 1e-9
    dm = ex["median_depth"][li, [heap(3, j) - 1 for j in range(NSLOT)]]
    exp_zone = ["no_depth" if not np.isfinite(x) else {0: "near", 1: "boundary", 2: "far"}[int(call3([x], 1.25)[0])]
                for x in dm]
    gates["plane_zone_calls_match_median_depth"] = [d_["zone"][1.25] for d_ in dec] == exp_zone
    ground_ok = all(d_["ground_geometry_call_k1.25"] in (None, d_["moge_call_on_ground_cells_k1.25"]) for d_ in dec)
    gates["plane_ground_geometry_agrees_with_depth"] = bool(ground_ok and any(d_["ground_geometry_call_k1.25"]
                                                                              for d_ in dec))
    gates["plane_orientation_up_for_ground_bands"] = all(dec[j]["orientation"] == "up" for j in range(3, 8))
    near_band = [j for j in range(NSLOT) if dec[j]["zone"][1.25] == "near"]
    fr_ok = True
    for j in range(NSLOT - 1):
        e = decode_edge(ea[li, PAIR_INDEX[(3, j, j + 1)]])
        if e["touching_cells"] and np.isfinite(dm[j]) and np.isfinite(dm[j + 1]) and dm[j + 1] * 1.25 < dm[j]:
            fr_ok &= e["depth_rel"][1.25] == "b_in_front" and e["above_below"] == "a_above"
    gates["plane_lower_band_in_front_and_below"] = bool(fr_ok and near_band)
    parts, edges = DR.parts_attrs(band, run, ex["pd"], 259.0, 259.0, 259.0, True, True)
    par_ = parity_vs_parts_attrs(na[li], ea[li], parts, edges)
    gates["plane_parity_with_parts_attrs"] = bool(par_["zone_equal"] == par_["n_parts"] and par_["px_share_maxabs"] <=
                                                  1 / 255 + 1e-9 and par_["orientation_equal"] == par_["n_parts"] and
                                                  par_["occlusion_equal"] == par_["n_parts"] and
                                                  par_["elevation_maxabs_deg"] <= 0.5 + 1e-9 and
                                                  par_["edge_depth_rel_equal"] == par_["n_edges"] and
                                                  par_["edge_boundary_equal"] == par_["n_edges"] and
                                                  par_["edge_above_below_equal"] == par_["n_edges"])
    pdr, _ = DR.pool33(run["depth"], run["mask"], np.inf)
    pdm, _, cnm = pool_cells(run["depth"], run["mask"], run["normal"])
    gates["cell_pooling_equals_reliability_pool33"] = bool(np.array_equal(pdr, pdm) and np.allclose(
        DR.pool33_normal(run["normal"], run["mask"]), cnm, atol=1e-6))
    info["plane_parity"] = par_
    info["plane_elevation_maxabs"] = e_err
    # the level plane: the up estimate is exactly camera up, so the gravity frame IS the camera axes (bit for bit)
    na_c, ea_c, _, cfl_c, _ = spatial_frame(slots_l, run, geo, orient="camera")
    gates["gravity_frame_equals_camera_axes_on_level_plane"] = bool(
        (cfl & CAM_FLAG["orientation_gravity"]) and not (cfl_c & CAM_FLAG["orientation_gravity"]) and
        np.array_equal(na[..., 1:], na_c[..., 1:]) and np.array_equal(ea, ea_c) and
        np.array_equal(na[..., 0] & ~np.uint8(NODE_FLAG["orientation_gravity"]), na_c[..., 0]))

    # 4b. orientation against gravity (23:13 (3d)) on ray-cast tilted cameras
    drift = {}

    def up_matches_reliability_test(r_, name):
        """Same pixels, same reliable / unreliable decision, and within the reliability test's float32 drift."""
        u_, n_, _, h_ = up_estimate(r_, full=True)
        hz_ = DR.moge_horizon(r_)
        if u_ is None or hz_.get("horizon_row") is None:
            return (u_ is None) == (hz_.get("horizon_row") is None) and n_ == hz_["n_px"]
        dr = np.asarray(hz_["up_cam"], np.float64)
        ang = math.degrees(math.acos(min(1.0, float(u_ @ dr / np.linalg.norm(dr)))))
        drift[name] = {"up_deg": round(ang, 4), "pitch_deg": round(h_["pitch_down_deg"] - hz_["pitch_down_deg"], 4),
                       "roll_deg": round(h_["roll_deg"] - hz_["roll_deg"], 4),
                       "horizon_row_px": round(h_["horizon_row"] - hz_["horizon_row"], 3),
                       "cam_height_rel": round(h_["cam_height_m"] / hz_["cam_height_m"] - 1, 5)}
        return bool(n_ == hz_["n_px"] and ang < 0.1 and abs(drift[name]["pitch_deg"]) < 0.1 and
                    abs(drift[name]["roll_deg"]) < 0.1 and abs(drift[name]["horizon_row_px"]) < 1.0 and
                    abs(drift[name]["cam_height_rel"]) < 0.01)
    geo_t = {"source": "mapillary_sequence", "crop_hfov_deg": 90.0, "f_crop_px": 259.0, "cx_crop": 259.0,
             "cy_crop": 259.0, "level_by_construction": False, "stored_wh": [518, 518]}
    # (i) pitched 20 deg down and rolled 10 deg (22.3 deg from level, inside the estimate's 30 deg cone) over flat
    # ground that turns into a 40-deg ramp 12 m ahead: the estimate recovers the true up; the ground is 'up' in both
    # frames (within 30 deg of level it cannot be otherwise); the ramp, 40 deg from level in the world but ~60 deg from
    # camera up, is 'up' against gravity and 'towards' on camera axes
    run_t, lab_t, up_true = synthetic_tilted_run(20.0, 10.0, ramp=(12.0, 40.0))
    u_t, n_t, R_t, hz_t = up_estimate(run_t, full=True)
    sl_t = np.stack([cell_majority_slots(lab_t, {0: 0, 1: 1, 2: 7})] * len(CFG["layers"]))
    na_g, _, cam_g, cfl_g, ex_g = spatial_frame(sl_t, run_t, geo_t)
    na_k, _, _, cfl_k, _ = spatial_frame(sl_t, run_t, geo_t, orient="camera")
    dg = [decode_node_attr(na_g[0, heap(3, j) - 1]) for j in (0, 1)]
    dk = [decode_node_attr(na_k[0, heap(3, j) - 1]) for j in (0, 1)]
    ang_err = math.degrees(math.acos(min(1.0, float(np.dot(u_t, up_true))))) if u_t is not None else 99.0
    # the reliability test's pitch is the tilt in the camera's own y-z plane: atan(tan 20 / cos 10) = 20.284 deg under
    # a 10-deg roll; its roll is exact
    pitch_formula = math.degrees(math.atan(math.tan(math.radians(20.0)) / math.cos(math.radians(10.0))))
    gates["gravity_up_estimate_recovers_tilt_within_0.01deg"] = bool(
        u_t is not None and ang_err < 0.01 and abs(hz_t["pitch_down_deg"] - pitch_formula) < 0.01 and
        abs(abs(hz_t["roll_deg"]) - 10.0) < 0.01 and abs(float(cam_g[CAMERA_FIELDS.index("up_angle_from_camera_up_deg")])
                                                         - math.degrees(math.acos(math.cos(math.radians(20)) *
                                                                                  math.cos(math.radians(10))))) < 0.05
        and abs(float(cam_g[CAMERA_FIELDS.index("pitch_down_deg")]) - pitch_formula) < 0.05)
    gates["gravity_ground_up_in_both_frames_when_tilted"] = bool(dg[0]["orientation"] == "up" and
                                                                  dk[0]["orientation"] == "up")
    gates["gravity_ramp_up_against_gravity_towards_on_camera_axes"] = bool(dg[1]["orientation"] == "up" and
                                                                            dk[1]["orientation"] == "towards")
    gates["gravity_flags_set_when_reliable"] = bool((cfl_g & CAM_FLAG["orientation_gravity"]) and
                                                    dg[0]["orientation_frame"] == "estimated gravity" and
                                                    not (cfl_k & CAM_FLAG["orientation_gravity"]) and
                                                    dk[0]["orientation_frame"] == "camera axes (fallback)")
    info["gravity_tilted"] = {"up_angle_err_deg": ang_err, "n_px": n_t, "resultant": R_t,
                              "pitch_down_deg": hz_t.get("pitch_down_deg"), "roll_deg": hz_t.get("roll_deg"),
                              "ground": {"gravity": dg[0]["orientation_shares"], "camera": dk[0]["orientation_shares"]},
                              "ramp": {"gravity": dg[1]["orientation_shares"], "camera": dk[1]["orientation_shares"]}}
    # (ii) the fallback, steep: pitched 50 deg down over flat ground. No normal lies within 30 deg of camera up, so
    # there is no estimate; the camera axes are used and flagged, and there the flat ground reads 'towards'. This is
    # the only kind of case where flat ground is not 'up' on camera axes, and the ruled estimate cannot reach it.
    run_s, lab_s, _ = synthetic_tilted_run(50.0, 0.0)
    sl_s = np.zeros((len(CFG["layers"]), NP), np.uint8)
    na_s, _, cam_s, cfl_s, ex_s = spatial_frame(sl_s, run_s, geo_t)
    ds_ = decode_node_attr(na_s[0, heap(3, 0) - 1])
    gates["gravity_fallback_steep_camera_flagged"] = bool(
        up_estimate(run_s)[0] is None and not (cfl_s & CAM_FLAG["orientation_gravity"]) and
        not (cfl_s & CAM_FLAG["horizon_found"]) and ds_["orientation_frame"] == "camera axes (fallback)" and
        ds_["orientation"] == "towards" and np.isnan(float(cam_s[CAMERA_FIELDS.index("up_x")])))
    # (iii) the fallback, too few pixels: a level camera whose valid ground is a 7 x 100 pixel strip (700 < 1,000)
    keep = np.zeros((CROP, CROP), bool)
    keep[CROP - 7:, :100] = True
    run_f, _, _ = synthetic_tilted_run(0.0, 0.0, keep=keep)
    u_f, n_f, _ = up_estimate(run_f)
    _, _, _, cfl_f, ex_f = spatial_frame(sl_s, run_f, geo_t)
    gates["gravity_fallback_too_few_pixels_flagged"] = bool(u_f is None and n_f == 700 and ex_f["up_n_px"] == 700 and
                                                            not (cfl_f & CAM_FLAG["orientation_gravity"]))
    gates["up_estimate_matches_reliability_test_rule_within_its_float32_drift"] = bool(all(
        up_matches_reliability_test(r_, nm_) for r_, nm_ in ((run, "level_plane"), (run_t, "tilted_20_10"),
                                                             (run_s, "steep_50"), (run_f, "few_px"))))
    info["reliability_test_up_float32_drift"] = drift
    gates["orientation_frame_is_camera_axes_for_camera_up"] = bool(all(
        np.array_equal(x, y) for x, y in zip(orientation_frame([0.0, -1.0, 0.0]),
                                             (np.array([1.0, 0, 0]), np.array([0, -1.0, 0]), np.array([0, 0, -1.0])))))
    info["gravity_fallbacks"] = {"steep_50deg": {"n_px": ex_s["up_n_px"], "orientation": ds_["orientation"]},
                                 "few_px": {"n_px": n_f}}
    # (iv) known Apple gravity: the held-out-certified face map, same-capture-only guard, and stored source flags
    meta_a = {"resolve": "metadata", "suffix": "face0_face2",
              "pano_orientation": {"pitch": math.radians(6.0), "roll": math.radians(3.0)}}
    ag = apple_recorded_gravity(meta_a, "img2")                         # front: pitch +6, roll -3
    ag_back = apple_recorded_gravity(meta_a, "img1")                    # back: pitch -6, roll +3
    ag_none = apple_recorded_gravity(dict(meta_a, resolve="metadata_nearest"), "img2")
    geo_a = dict(geo_t, recorded_gravity_up=ag["up"])
    na_a, _, cam_a, cfl_a, ex_a = spatial_frame(sl_s, run, geo_a)
    gates["apple_recorded_gravity_face_map_and_same_capture_guard"] = bool(
        abs(ag["pitch_down_deg"] - 6) < 1e-9 and abs(ag["roll_deg"] + 3) < 1e-9 and
        abs(ag_back["pitch_down_deg"] + 6) < 1e-9 and abs(ag_back["roll_deg"] - 3) < 1e-9 and ag_none is None)
    gates["apple_recorded_gravity_overrides_estimate_and_is_flagged"] = bool(
        ex_a["gravity_src"] == 2 and (cfl_a & CAM_FLAG["gravity_recorded"]) and
        np.allclose(cam_a[[CAMERA_FIELDS.index("gravity_up_x"), CAMERA_FIELDS.index("gravity_up_y"),
                           CAMERA_FIELDS.index("gravity_up_z")]], ag["up"], atol=5e-4) and
        np.all((na_a[..., 0][(na_a[..., 0] & NODE_FLAG["exists"]) > 0] & NODE_FLAG["gravity_recorded"]) > 0))
    info["apple_recorded_gravity"] = {"front_pitch_roll": [ag["pitch_down_deg"], ag["roll_deg"]],
                                      "back_pitch_roll": [ag_back["pitch_down_deg"], ag_back["roll_deg"]]}

    # 5. three-way zone calls at the band edges
    edge_ok = True
    for k, lo, hi in ((1.25, 24.0, 37.5), (1.5, 20.0, 45.0), (2.0, 15.0, 60.0)):
        eps = 1e-9
        got = call3([lo - eps, lo, lo + eps, hi - eps, hi, hi + eps, np.inf], k).tolist()
        edge_ok &= got == [0, 1, 1, 1, 1, 2, 2]
        edge_ok &= abs(B_M / k - lo) < 1e-12 and abs(B_M * k - hi) < 1e-12
    gates["zone_calls_exact_at_band_edges"] = bool(edge_ok)
    gates["zone_rule_equals_reliability_call3"] = bool(np.array_equal(
        call3(np.linspace(0, 100, 1001), 1.25), DR.call3(np.linspace(0, 100, 1001), 1.25)))
    # 5b. metric tiers (DECISIONS 21:42): FOV known 45 / 100 m, guessed 30 / 100 m, upper edges inclusive; no depth
    # (inf) and no node (NaN) apart
    dd = np.array([np.nan, np.inf, 0.5, 30.0, 30.0001, 45.0, 45.0001, 100.0, 100.0001, 5000.0])
    gates["metric_tiers_at_edges"] = bool(node_tiers(dd, True).tolist() == [0, 4, 1, 1, 1, 1, 2, 2, 3, 3] and
                                          node_tiers(dd, False).tolist() == [0, 4, 1, 1, 2, 2, 2, 2, 3, 3])
    dx = decode_distance(np.float16(40.0), TIER["metric"], True)
    gates["distance_band_lookup"] = bool(dx["diode_bin"] == "37.5-45" and dx["diode_median_abs_rel"] == 0.1575 and
                                         decode_distance(np.inf, TIER["no_depth"], False)["metres"] is None)
    # 5c. the kept grid and the node distances as cpu_stage stores them (the plane run of section 4, random tokens)
    tok_ = rng.standard_normal((len(CFG["layers"]), NP, 16)).astype(np.float32)
    cs_ = cpu_stage(tok_, run, geo)
    pdm_, shr_, cnm_ = pool_cells(run["depth"], run["mask"], run["normal"])
    fin_ = np.isfinite(pdm_)
    gd_ = cs_["grid_depth"].astype(np.float64)
    md_ = spatial_frame(cs_["slots"], run, geo)[4]["median_depth"]
    gates["kept_grid_and_node_distance_round_trip"] = bool(
        np.array_equal(np.isfinite(gd_), fin_) and np.all(np.abs(gd_[fin_] / pdm_[fin_] - 1) < 1e-3) and
        np.all(np.abs(cs_["grid_valid"] / 255.0 - shr_) <= 0.5 / 255 + 1e-9) and
        np.all(np.abs(cs_["grid_normal"] / 127.0 - cnm_) <= 0.5 / 127 + 1e-6) and
        np.array_equal(np.isnan(cs_["node_dist_m"].astype(np.float64)), np.isnan(md_)) and
        np.array_equal(cs_["node_dist_tier"], node_tiers(md_, True)) and cs_["fov_src"] == 0)
    has_depth_ = (cs_["node_attr"][..., 0] & NODE_FLAG["has_depth"]) > 0
    gates["node_logdepth_dispersion_stored_for_depth_nodes"] = bool(
        np.isfinite(cs_["node_logdepth_mad"][has_depth_]).all() and
        np.isfinite(cs_["node_logdepth_iqr"][has_depth_]).all() and
        (cs_["node_logdepth_mad"][has_depth_] >= 0).all() and
        (cs_["node_logdepth_iqr"][has_depth_] >= 0).all() and
        np.isnan(cs_["node_logdepth_mad"][~has_depth_]).all() and
        np.isnan(cs_["node_logdepth_iqr"][~has_depth_]).all())
    info["kept_grid_finite_cells"] = int(fin_.sum())

    # 6. word scoring on planted vectors: hubness, nulls, sha refusal, verbatim terms
    wr = word_battery(torch, rng)
    gates.update(wr["gates"])
    info["words"] = wr["info"]

    # 7. packed container determinism + resume after a simulated kill
    import tempfile
    with tempfile.TemporaryDirectory(dir="/media/jubooz/DISK_2/tmp") as td:
        arrs = {"a": rng.standard_normal((5, 3)).astype(np.float16), "b": np.arange(7, dtype=np.int32)}
        p1, p2 = os.path.join(td, "x.agraph"), os.path.join(td, "y.agraph")
        write_packed(p1, arrs, meta={"k": 1})
        write_packed(p2, dict(reversed(list(arrs.items()))), meta={"k": 1})
        back, m = read_packed(p1)
        gates["packed_round_trip"] = bool(all(np.array_equal(back[k], arrs[k]) for k in arrs) and m == {"k": 1})
        gates["packed_bytes_deterministic"] = sha1_file(p1) == sha1_file(p2)
        dirs = open_store(td)

        def fake_frames(n, seed):
            r_ = np.random.default_rng(seed)
            return [{"slots": np.stack([slot] * 4), "ncut": np.zeros((4, 7), np.float32),
                     "lam": np.zeros((4, 7), np.float32), "attn_pp": np.zeros((4, 8, 8), np.float32),
                     "attn_pp_head_sd": np.zeros((4, 8, 8), np.float32),
                     "attn_cls": np.zeros((4, 16, 8), np.float32), "attn_cls_removed": np.zeros((4, 16, 2), np.float32),
                     "attn_slot_removed": np.zeros((4, 8), np.float32), "node_attr": na, "edge_attr": ea,
                     "camera": cam, "cam_flags": cfl, "up_n_px": 1234, "mask_invalid": 0.1,
                     "al_slot": r_.standard_normal((4, NSLOT, D)).astype(np.float32),
                     "raw_slot": r_.standard_normal((4, NSLOT, D)).astype(np.float32),
                     "grid_depth": np.full((G, G), np.inf, np.float16), "grid_valid": np.zeros((G, G), np.uint8),
                     "grid_normal": np.zeros((G, G, 3), np.int8), "node_dist_m": np.full((4, NNODE), 12.0, np.float16),
                     "node_dist_tier": np.ones((4, NNODE), np.uint8),
                     "node_logdepth_mad": np.full((4, NNODE), 0.1, np.float16),
                     "node_logdepth_iqr": np.full((4, NNODE), 0.2, np.float16),
                     "fov_src": 1, "gravity_src": 1, "fit_sample": i == 0}
                    for i in range(n)]
        rr = {"stem": "s", "rows": 4, "identity": {"cfg_sha1": cfg_sha1()}}
        idn = {"cfg_sha1": cfg_sha1()}
        write_shard(dirs, "s", assemble_families(4, [0, 1, 3], fake_frames(3, 99), {0: (518, 518)}, {0: 3}), dict(rr))
        all_f = ("graph",) + SHARD_FAMILIES
        ref_bytes = {f: open(family_path(dirs, f, "s"), "rb").read() for f in all_f}
        rj1 = json.load(open(os.path.join(dirs["store"], "s.rows.json")))
        os.remove(os.path.join(dirs["store"], "s.rows.json"))                 # killed before rows.json
        open(family_path(dirs, "graph", "s") + ".tmp", "wb").write(b"partial")
        was_done = is_done(dirs, "s", 4, idn)
        write_shard(dirs, "s", assemble_families(4, [0, 1, 3], fake_frames(3, 99), {0: (518, 518)}, {0: 3}), dict(rr))
        rj2 = json.load(open(os.path.join(dirs["store"], "s.rows.json")))
        gates["resume_after_kill_byte_identical_every_family"] = bool(
            (not was_done) and all(open(family_path(dirs, f, "s"), "rb").read() == ref_bytes[f] for f in all_f) and
            is_done(dirs, "s", 4, idn) and rj2["families"] == rj1["families"] and
            all(rj2["families"][f]["sha1"] == sha1_file(family_path(dirs, f, "s")) for f in all_f))
        info["families_bytes_fake_shard"] = {f: v["bytes"] for f, v in rj2["families"].items()}
        pa_ = family_path(dirs, "aligned", "s")
        b_ = open(pa_, "rb").read()
        open(pa_, "wb").write(b_[:-64])
        short_ = is_done(dirs, "s", 4, idn)
        os.remove(pa_)
        lost_ = is_done(dirs, "s", 4, idn)
        open(pa_, "wb").write(b_)
        gates["resume_detects_missing_or_short_family_file"] = bool(not short_ and not lost_ and is_done(dirs, "s", 4, idn))
        # the full layout through the word-stage reader: both vectors of every part/layer are stored; after the
        # 2026-09-24 all-corpus amendment, the configured and on-demand sets both cover depths 1-3 everywhere;
        # every node is the count-weighted mean of the float parts
        ff_ = fake_frames(3, 99)
        Xd, Md = shard_nodes(dirs, "s")
        Xo, Mo = shard_nodes(dirs, "s", depths_all=[1, 2, 3])
        cnt_ = np.bincount(slot, minlength=NSLOT).astype(np.float64)
        n_nodes = {d: int(sum((cnt_.reshape(2 ** d, -1).sum(1) > 0))) for d in (1, 2, 3)}
        exp_d = 3 * 4 * (n_nodes[1] + n_nodes[2] + n_nodes[3])
        exp_o = 3 * 4 * (n_nodes[1] + n_nodes[2] + n_nodes[3])
        kd = {(int(r), int(l_), int(h)): i for i, (r, l_, h) in enumerate(zip(Md["row"], Md["layer"], Md["heap"]))}
        ko = {(int(r), int(l_), int(h)): i for i, (r, l_, h) in enumerate(zip(Mo["row"], Mo["layer"], Mo["heap"]))}
        same_ = set(kd) <= set(ko) and all(np.array_equal(Xd[kd[k]], Xo[ko[k]]) for k in kd)
        fr_of = {0: ff_[0], 1: ff_[1], 3: ff_[2]}
        cmin = 1.0
        for (r, l_, h), i in ko.items():
            d = int(math.log2(h + 1))
            j = h - (2 ** d - 1)
            ss = np.arange(j * 2 ** (DEPTH - d), (j + 1) * 2 ** (DEPTH - d))
            w_ = cnt_[ss]
            direct = (fr_of[r]["al_slot"][CFG["layers"].index(l_)][ss] * w_[:, None]).sum(0) / w_.sum()
            cmin = min(cmin, float(cos_rows(Xo[i][None], direct[None])[0]))
        gates["full_layout_vectors_every_part_every_layer_round_trip"] = bool(
            len(Xd) == exp_d and len(Xo) == exp_o and same_ and cmin >= 0.9999 and
            set(Md["depth"][Md["fit_sample"].astype(bool)].tolist()) == {1, 2, 3} and
            set(Md["depth"][~Md["fit_sample"].astype(bool)].tolist()) == {1, 2, 3})
        info["full_layout"] = {"nodes_stored_set": int(len(Xd)), "nodes_on_demand_1_3": int(len(Xo)),
                               "cos_min_vs_direct": cmin}
        # multi-root: families in their own folders, recorded in placement.json, reused without roots, moves refused
        a2 = os.path.join(td, "anchor2")
        roots2 = {"raw": os.path.join(td, "elsewhere", "raw"), "aligned": os.path.join(td, "elsewhere2", "al"),
                  "grid": os.path.join(td, "elsewhere", "grid")}
        d2 = open_store(a2, roots2)
        write_shard(d2, "s", assemble_families(4, [0, 1, 3], fake_frames(3, 99), {0: (518, 518)}, {0: 3}), dict(rr))
        in_place = all(os.path.exists(os.path.join(roots2[f], "s" + FAMILIES[f]["ext"])) for f in roots2) and \
            not os.path.exists(os.path.join(a2, "raw"))
        pj = json.load(open(os.path.join(a2, "placement.json")))
        d2b = open_store(a2)
        try:
            open_store(a2, {"raw": os.path.join(td, "moved_raw")})
            moved_refused = False
        except SystemExit:
            moved_refused = True
        # a family whose folder now resolves to another drive than the recorded one (e.g. its drive is not mounted
        # and the empty mount point on root would catch the files) is refused
        pj_path = os.path.join(a2, "placement.json")
        pj_saved = open(pj_path).read()
        pj_bad = json.loads(pj_saved)
        pj_bad["mounts"]["raw"] = "/media/jubooz/NOT_THIS_DRIVE"
        jdump(pj_bad, pj_path)
        try:
            open_store(a2)
            unmounted_refused = False
        except SystemExit:
            unmounted_refused = True
        pc_ok, pc_rep = placement_check(a2, None, False, False)
        open(pj_path, "w").write(pj_saved)
        gates["placement_drive_change_refused"] = bool(unmounted_refused and not pc_ok and
                                                       pc_rep.get("drive_changed_since_recorded") == ["raw"])
        gates["placement_multi_root_recorded_reused_moves_refused"] = bool(
            in_place and pj["families"]["raw"] == os.path.realpath(roots2["raw"]) and
            d2b["raw"] == os.path.realpath(roots2["raw"]) and is_done(d2b, "s", 4, idn) and moved_refused and
            not os.path.exists(os.path.join(td, "moved_raw")) and
            all(open(family_path(d2b, f, "s"), "rb").read() == ref_bytes[f] for f in SHARD_FAMILIES))
        # the file-count ceiling per folder (F27): foreign entries + every shard's files + 2 must stay under 5,000
        cf = os.path.join(td, "capacity")
        os.makedirs(cf)
        for i in range(10):
            open(os.path.join(cf, f"foreign{i}.txt"), "w").close()
        open(os.path.join(cf, "x.vraw"), "w").close()
        try:
            check_folder_capacity({cf: ["raw"]}, 4987)                     # 10 + 4,987 + 2 = 4,999
            under_ok = True
        except SystemExit:
            under_ok = False
        try:
            check_folder_capacity({cf: ["raw"]}, 4988)                     # 5,000
            over_refused = False
        except SystemExit:
            over_refused = True
        c2 = check_folder_capacity({cf: ["raw", "aligned"]}, N_SHARDS)
        cg = check_folder_capacity({os.path.join(td, "nofolder"): ["graph"]}, N_SHARDS)
        gates["folder_file_count_ceiling"] = bool(under_ok and over_refused and
                                                  c2[cf]["max_final"] == 10 + 2 * N_SHARDS + 2 and
                                                  list(cg.values())[0]["max_final"] == 2 * N_SHARDS + 2)
        # the file-system rule per family, and a refused family creates nothing (a stub stands in for exFAT / NTFS
        # mounts; the real drives are only probed read-only below)
        rule = {("graph", "ext4", 0, 0): 1, ("graph", "ntfs3", 1, 1): 0, ("graph", "exfat", 1, 1): 0,
                ("raw", "ntfs3", 0, 0): 0, ("raw", "ntfs3", 1, 0): 1, ("raw", "exfat", 1, 0): 0,
                ("raw", "exfat", 0, 1): 1, ("aligned", "exfat", 0, 1): 1, ("grid", "ntfs", 1, 0): 1,
                ("words", "exfat", 0, 1): 1, ("sample", "ntfs3", 1, 1): 0, ("sample", "exfat", 1, 1): 0,
                ("sample", "ext4", 0, 0): 1, ("raw", "vfat", 1, 1): 0, ("raw", "fuseblk", 1, 1): 0,
                ("raw", None, 1, 1): 0, ("words", "xfs", 0, 0): 1}
        gates["family_fs_rule_table"] = all(family_fs_allowed(f, t_, bool(n_), bool(x_)) == bool(v_)
                                            for (f, t_, n_, x_), v_ in rule.items())
        real_fs = globals()["fs_type"]
        fx, fn = os.path.join(td, "pretend_exfat"), os.path.join(td, "pretend_ntfs")

        def stub(p):
            rp = os.path.realpath(p)
            return "exfat" if rp.startswith(fx) else ("ntfs3" if rp.startswith(fn) else real_fs(p))

        def tryopen(anchor, roots, write, nt, ex):
            try:
                open_store(anchor, roots, write=write, allow_ntfs=nt, allow_exfat=ex)
                return True
            except SystemExit:
                return False
        globals()["fs_type"] = stub
        try:
            a3, a4, a6 = (os.path.join(td, k) for k in ("anchor3", "anchor4", "anchor6"))
            r1 = tryopen(a3, {"raw": fx + "/raw"}, ("graph", "raw"), False, False)
            made1 = os.path.exists(fx) or os.path.exists(a3)
            r2 = tryopen(a3, {"raw": fx + "/raw"}, ("graph", "raw"), False, True)
            r3 = tryopen(a4, {"sample": fx + "/sample"}, ("graph", "sample"), True, True)
            r4 = tryopen(fn + "/anchor", None, ("graph",), True, True)
            r5 = tryopen(a6, {"grid": fn + "/grid"}, ("graph", "grid"), False, False)
            made5 = os.path.exists(fn) or os.path.exists(a6)
            r6 = tryopen(a6, {"grid": fn + "/grid"}, ("graph", "grid"), True, False)
        finally:
            globals()["fs_type"] = real_fs
        gates["placement_fs_refusal_creates_nothing"] = bool(not r1 and not made1 and r2 and not r3 and not r4 and
                                                             not os.path.exists(fn + "/anchor") and not r5 and
                                                             not made5 and r6)
        info["mount_fs"] = {m: fs_type(m) for m in ("/", "/media/jubooz/DISK_1", "/media/jubooz/DISK_2",
                                                    "/media/jubooz/EXTERNAL_4", "/media/jubooz/DISK_3",
                                                    "/media/jubooz/EXTERNAL_3", "/media/jubooz/Data_1")
                            if m == "/" or os.path.ismount(m)}
        # the keep-free margin: a write that would cut into it raises DiskLow before any byte of the shard is written
        m_td = dirs["mount"]["raw"]
        saved_k = KEEP_FREE_GIB.get(m_td)
        KEEP_FREE_GIB[m_td] = 10 ** 7
        try:
            write_shard(dirs, "z", assemble_families(4, [0], fake_frames(1, 5), {}, {}), dict(rr))
            low = False
        except DiskLow:
            low = True
        finally:
            if saved_k is None:
                KEEP_FREE_GIB.pop(m_td, None)
            else:
                KEEP_FREE_GIB[m_td] = saved_k
        nothing_z = not any(os.path.exists(family_path(dirs, f, "z")) or os.path.exists(family_path(dirs, f, "z") +
                                                                                           ".tmp") for f in all_f)
        try:
            check_space_for_write(dirs, {"raw": 1024})
            fine = True
        except DiskLow:
            fine = False
        gates["disk_low_guard_stops_before_writing"] = bool(low and nothing_z and fine)
        gates["claims_exclusive"] = bool(claim(dirs, "t", "w") and claim(dirs, "t", "w"))
        json.dump({"pid": os.getppid()}, open(os.path.join(dirs["claims"], "u.claim"), "w"))
        gates["claims_live_peer_refused"] = not claim(dirs, "u", "w")
        json.dump({"pid": 2 ** 22 + 11}, open(os.path.join(dirs["claims"], "v.claim"), "w"))
        gates["claims_stale_taken_over"] = claim(dirs, "v", "w")
        # 8. the stream's tar reader with the size-returning decoder
        import tarfile
        from PIL import Image
        tp = os.path.join(td, "t.tar")
        with tarfile.open(tp, "w") as tf:
            for i in range(4):
                b = io.BytesIO()
                Image.fromarray(np.full((600, 900, 3), 40 * i, np.uint8)).save(b, "JPEG")
                info_ = tarfile.TarInfo(f"k{i}.img.jpg")
                info_.size = len(b.getvalue())
                tf.addfile(info_, io.BytesIO(b.getvalue()))
        got = []
        q_, _ = prefetch_tar(tp, {f"k{i}.img.jpg": i for i in (0, 1, 3)}, 2)
        while True:
            it = q_.get(timeout=30)
            if it is None:
                break
            got.append((it[0], it[1].shape, it[2]))
        gates["tar_prefetch_reader_decode_and_size"] = got == [(i, (3, CROP, CROP), (900, 600)) for i in (0, 1, 3)]
        # 8a. the lens FOV from the tar's own meta.json, in the single read: sequence layout (img1, img2, then the
        # key's meta with suffixed fields), expansion layout (img then unsuffixed meta), a meta that comes FIRST,
        # an unestimated frame and a key with no meta at all
        def jpg(i):
            b = io.BytesIO()
            Image.fromarray(np.full((600, 900, 3), 30 * i, np.uint8)).save(b, "JPEG")
            return b.getvalue()

        def add(tf, name, data):
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
        tp2 = os.path.join(td, "m.tar")
        with tarfile.open(tp2, "w") as tf:
            add(tf, "s1.img1.jpg", jpg(1)); add(tf, "s1.img2.jpg", jpg(2))
            add(tf, "s1.meta.json", json.dumps({"lens_status_img1": "estimated", "fov_h_deg_img1": 71.5,
                                                "lens_status_img2": "imputed", "fov_h_deg_img2": 55.25}).encode())
            add(tf, "e1.img.jpg", jpg(3))
            add(tf, "e1.meta.json", json.dumps({"lens_status": "estimated", "fov_h_deg": 88.0}).encode())
            add(tf, "e2.meta.json", json.dumps({"lens_status": "estimated", "fov_h_deg": 64.0}).encode())
            add(tf, "e2.img.jpg", jpg(4))
            add(tf, "e3.img.jpg", jpg(5))
            add(tf, "e3.meta.json", json.dumps({"lens_status": "unestimated"}).encode())
            add(tf, "g1.img.jpg", jpg(6))
            add(tf, "e4.img.jpg", jpg(7))
        rk = {0: ("s1", "img1"), 1: ("s1", "img2"), 2: ("e1", "img"), 3: ("e2", "img"), 4: ("e3", "img"),
              5: ("g1", "img"), 6: ("e4", "img")}
        q2, _ = prefetch_tar(tp2, {f"{k}.{t}.jpg": r for r, (k, t) in rk.items()}, 2, rk)
        got2, meta2 = {}, {}
        while True:
            it = q2.get(timeout=30)
            if it is None:
                break
            got2[it[0]] = it[3]
            meta2[it[0]] = it[4]
        gates["tar_lens_fov_from_meta_in_the_same_read"] = got2 == {0: (71.5, 2), 1: (55.25, 3), 2: (88.0, 2),
                                                                    3: (64.0, 2), 4: None, 5: None, 6: None}
        info["tar_lens_fov"] = {str(k): v for k, v in got2.items()}
        gates["tar_metadata_available_to_gravity_in_same_read"] = bool(
            meta2[0]["lens_status_img1"] == "estimated" and meta2[1]["lens_status_img2"] == "imputed" and
            meta2[2]["fov_h_deg"] == 88.0 and meta2[5] is None and meta2[6] is None)
        g_l = frame_geometry("mapillary_sequence", 71.5, 900, 600, 2)
        g_m = frame_geometry("google", 90.0, 900, 600)
        gates["lens_fov_geometry_not_level_manifest_level"] = bool(
            g_l["fov_src"] == 2 and not g_l["level_by_construction"] and g_l["manifest_fov_deg"] is None and
            abs(g_l["crop_hfov_deg"] - 2 * math.degrees(math.atan(math.tan(math.radians(71.5 / 2)) * 600 / 900)))
            < 1e-9 and g_m["fov_src"] == 1 and g_m["level_by_construction"])
        # 7b. claims: a live pid whose start time differs from the recorded one is a stale claim (pid reuse)
        me_ = proc_identity(os.getppid())
        json.dump({"pid": os.getppid(), "boot_id": me_[0], "start_ticks": me_[1] + 1},
                  open(os.path.join(dirs["claims"], "w.claim"), "w"))
        json.dump({"pid": os.getppid(), "boot_id": me_[0], "start_ticks": me_[1]},
                  open(os.path.join(dirs["claims"], "x.claim"), "w"))
        gates["claims_pid_reuse_taken_over_live_claimant_kept"] = bool(claim(dirs, "w", "w") and
                                                                        not claim(dirs, "x", "w"))
        # 7c. corpus-scale runs need the driver's ATTN_PASS_GO=1: a corpus store (placement.json 'corpus': true)
        # or more than 2 shards is refused without it; a <= 2-shard smoke into a fresh folder is allowed
        saved_go = os.environ.pop("ATTN_PASS_GO", None)
        a7 = os.path.join(td, "corpus_anchor")
        os.makedirs(a7)
        jdump({"families": {}, "corpus": True}, os.path.join(a7, "placement.json"))
        refused = []
        for root_, n_ in ((a7, 1), (os.path.join(td, "fresh"), 3)):
            try:
                refuse_corpus_without_go(root_, n_)
                refused.append(False)
            except SystemExit:
                refused.append(True)
        try:
            refuse_corpus_without_go(os.path.join(td, "fresh"), 1)
            refuse_corpus_without_go(td, 2)                               # td's own placement: corpus false
            smoke_ok = True
        except SystemExit:
            smoke_ok = False
        if saved_go is not None:
            os.environ["ATTN_PASS_GO"] = saved_go
        gates["corpus_run_refused_without_go_smoke_allowed"] = bool(all(refused) and smoke_ok)
    # 8b. the word reference sample does not depend on the order shards are read in
    rs = np.random.default_rng(11)
    chunks = []
    for _ in range(3):
        n_ = 400
        Mx = {"layer": rs.choice([12, 24], n_), "depth": rs.integers(1, 4, n_), "n": rs.integers(20, 600, n_)}
        chunks.append((rs.standard_normal((n_, 8)).astype(np.float32), Mx, rs.random(n_)))
    pa, pb = {}, {}
    for Xc_, Mc_, pc_ in chunks:
        ref_pool_update(pa, Xc_, Mc_, pc_, 25)
    for Xc_, Mc_, pc_ in reversed(chunks):
        ref_pool_update(pb, Xc_, Mc_, pc_, 25)
    gates["word_reference_sample_order_independent"] = bool(sorted(pa) == sorted(pb) and all(
        np.array_equal(pa[k][0], pb[k][0]) and np.array_equal(pa[k][1], pb[k][1]) for k in pa) and
        max(len(v[0]) for v in pa.values()) <= 25)
    # 9. frame geometry = the reliability test's for its 48 photos
    geo_ref = json.load(open(os.path.join(DR_R0, "photo_geometry.json")))["photos"]
    gok = True
    for gr in geo_ref:
        g = frame_geometry(gr["source"], gr["manifest_fov_deg"], *gr["stored_wh"])
        gok &= ((g["crop_hfov_deg"] is None) == (gr["crop_hfov_deg"] is None)) and \
            (g["crop_hfov_deg"] is None or abs(g["crop_hfov_deg"] - gr["crop_hfov_deg"]) < 1e-9) and \
            abs(g["cx_crop"] - gr["cx_crop"]) < 1e-9 and g["level_by_construction"] == gr["level_by_construction"]
    gates["frame_geometry_equals_reliability_test_48"] = bool(gok)
    # 10. config pins agree with the reliability test (no drift)
    gates["spatial_constants_equal_reliability_test"] = bool(
        DR.B_M == B_M and list(DR.KS) == KS and DR.UP0 == CFG["spatial"]["ground_up_deg"] and
        {k: v for k, v in DR.MAP_HEIGHT.items()} == CFG["spatial"]["camera_height_m_assumed"] and
        list(DR.ORIENT) == ["sideways", "up", "down", "towards"])
    gates["moge_variant_is_adopted"] = bool(DR.MOGE_CFG["infer_kwargs"]["num_tokens"] == 1369 and
                                            DR.MOGE_CFG["infer_kwargs"]["refine_steps"] == 1 and   # refine-1 (user 2026-09-22 10:53; certified 2026-09-27 23:45)
                                            DR.MOGE_CFG["infer_kwargs"]["use_fp16"] is True and
                                            moge_cfg_sha1_batch1(DR) == CFG["moge"]["adopted_cfg_sha1"])
    rep = {"gates": {k: bool(v) for k, v in gates.items()}, "info": info, "sha": code_sha1(), "cfg_sha1": cfg_sha1(),
           "verdict": "PASS" if all(gates.values()) else "FAIL", "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    jdump(rep, os.path.join(BATTERY_DIR, "battery_report.json"))
    for k, v in rep["gates"].items():
        log(f"gate {k}: {'PASS' if v else 'FAIL'}")
    log(f"battery verdict: {rep['verdict']}")
    if rep["verdict"] == "PASS":
        jdump({"verdict": "PASS", "sha": code_sha1(), "cfg_sha1": cfg_sha1(), "at": rep["at"]}, MARKER)
        return 0
    if os.path.exists(MARKER):
        os.remove(MARKER)
    return 1


def word_battery(torch, rng):
    """Planted vectors through the real word-stage code (FamilyForm, Reference, score_nodes, read_words)."""
    import tempfile
    import pandas as pd
    global MEASURED_DIR, OPEN_VOCAB_DIR, TEXTVEC_DIR
    gates, info = {}, {}
    saved = (MEASURED_DIR, OPEN_VOCAB_DIR, TEXTVEC_DIR, json.loads(json.dumps(CFG["words"])))
    td = tempfile.mkdtemp(dir="/media/jubooz/DISK_2/tmp")
    try:
        MEASURED_DIR = os.path.join(td, "measured")
        OPEN_VOCAB_DIR = os.path.join(td, "open")
        TEXTVEC_DIR = os.path.join(td, "tv")
        for p in (MEASURED_DIR, OPEN_VOCAB_DIR, TEXTVEC_DIR):
            os.makedirs(p)
        V, dim = 400, D
        terms = [f"term{i:03d}" for i in range(V)]
        T = rng.standard_normal((V, dim)).astype(np.float32)
        base = rng.standard_normal(dim).astype(np.float32)                 # shared image offset (like real vectors)
        hub = 7
        T[hub] = base / np.linalg.norm(base) * 2.0 + 0.4 * T[hub] / np.linalg.norm(T[hub])   # close to every image
        T /= np.linalg.norm(T, axis=1, keepdims=True)
        vs = vocab_sha1(terms)
        for fam, d_ in (("measured", MEASURED_DIR), ("open", OPEN_VOCAB_DIR)):
            pd.DataFrame({"term": terms}).to_parquet(os.path.join(d_, "vocabulary.parquet"), index=False)
        np.save(os.path.join(MEASURED_DIR, "text_patch_matrix.npy"), T.astype(np.float16))
        jdump({"vocab_sha1": vs}, os.path.join(MEASURED_DIR, "text_patch_matrix_meta.json"))
        for fam in ("measured", "open"):
            p = textvec_path(fam, "bare", vs)
            np.save(p, T.astype(np.float16))
            jdump({"vocab_sha1": vs}, p.replace(".npy", "_meta.json"))
        CFG["words"]["families"] = {"measured": {"forms": ["bare", "templated"]}, "open": {"forms": ["bare"]}}
        CFG["words"]["min_ref"] = 50
        CFG["words"]["node_null"]["n"] = 400
        CFG["words"]["vocab_null"]["n"] = 2000
        wrng = np.random.default_rng(5)
        ffs = [FamilyForm(torch, fam, form, wrng) for fam, sp in CFG["words"]["families"].items() for form in sp["forms"]]
        planted = 123
        n_ref = 600
        noise = lambda n: (base + 1.0 * wrng.standard_normal((n, dim))).astype(np.float32)   # noqa: E731
        ref = noise(n_ref)
        ref_obj = Reference(torch, ref, np.full(n_ref, 24), np.full(n_ref, 2), np.full(n_ref, 200), ffs, wrng)
        sig = noise(40) + 0.25 * np.sqrt(dim) * T[planted][None, :]
        nul = noise(200)
        X = np.concatenate([sig, nul])
        key0, below0 = ref_obj.resolve(24, 2, int(size_band(200)))
        keys = [key0] * len(X)
        res = score_nodes(torch, X, keys, ffs, ref_obj)
        gates["words_reference_resolves_finest_stratum"] = bool(key0 == (24, 2, int(size_band(200))) and not below0)
        o = res["measured.bare"]
        gates["words_planted_term_ranks_first"] = bool((o["ids"][:40, 0] == planted).mean() >= 0.95)
        gates["words_planted_p_node_small"] = bool(np.median(o["p_node"][:40, 0]) <= 0.01)
        gates["words_planted_share_vocab_small"] = bool(np.median(o["share_vocab"][:40, 0]) <= 0.001)
        pn = o["p_node"][40:, 0]
        gates["words_noise_p_node_spread"] = bool(0.2 <= np.median(pn) <= 0.8)
        # hubness: raw cosine puts the hub first on noise nodes; the corrected score does not
        raw_top = (torch.from_numpy(nul) / torch.from_numpy(nul).norm(dim=1, keepdim=True)) @ torch.from_numpy(T).T
        raw_hub = float((raw_top.argmax(1).numpy() == hub).mean())
        cor_hub = float((o["ids"][40:, 0] == hub).mean())
        gates["words_hub_first_raw_but_not_corrected"] = bool(raw_hub >= 0.5 and cor_hub <= 0.05)
        info.update(raw_hub_first=raw_hub, corrected_hub_first=cor_hub,
                    planted_top1=float((o["ids"][:40, 0] == planted).mean()),
                    planted_p_node_median=float(np.median(o["p_node"][:40, 0])),
                    noise_p_node_median=float(np.median(pn)))
        # the reference statistics of a key do not depend on the order keys are first requested (per-key seeds)
        lay_ = np.repeat([12, 24], n_ref // 2)
        ra = Reference(torch, ref, lay_, np.full(n_ref, 2), np.full(n_ref, 200), ffs[:1], np.random.default_rng(1))
        rb = Reference(torch, ref, lay_, np.full(n_ref, 2), np.full(n_ref, 200), ffs[:1], np.random.default_rng(2))
        ka, kb = (12,), (24,)
        sa = [ra.get(ka), ra.get(kb)]
        sb = [rb.get(kb), rb.get(ka)][::-1]
        nm_ = ffs[0].name
        gates["words_reference_stats_order_independent"] = bool(all(
            torch.equal(x["ff"][nm_]["node_null_rank"], y["ff"][nm_]["node_null_rank"]) and
            torch.equal(x["mu_img"], y["mu_img"]) for x, y in zip(sa, sb)))
        # the default is CSLS (23:13 (3b)): its score equals the direct formula 2 cos(x, t) - r_x - r_t, computed
        # independently in float64 (r_t: mean of the term's csls_k nearest reference nodes of the key; r_x: mean of
        # the node's csls_k nearest terms)
        gates["words_hubness_default_is_csls"] = bool(saved[3]["hubness"] == "csls" and CFG["words"]["hubness"] == "csls")
        st0, ff0, kk_ = ref_obj.get(key0), ffs[0], CFG["words"]["csls_k"]
        xs = np.asarray(X[:8], np.float32)
        Xc_ = l2n(l2n(torch.from_numpy(xs)) - st0["mu_img"])
        got_ = hub_correct(Xc_ @ ff0.Tc.T, st0["ff"][ff0.name]["real"]).numpy().astype(np.float64)
        Rn_ = ref.astype(np.float64) / np.linalg.norm(ref.astype(np.float64), axis=1, keepdims=True)
        mu_ = Rn_.mean(0)
        Rc_ = (Rn_ - mu_) / np.linalg.norm(Rn_ - mu_, axis=1, keepdims=True)
        Tc_ = ff0.Tc.numpy().astype(np.float64)
        r_t = np.sort(Rc_ @ Tc_.T, axis=0)[-kk_:].mean(0)
        xn_ = xs.astype(np.float64) / np.linalg.norm(xs.astype(np.float64), axis=1, keepdims=True)
        xc_ = (xn_ - mu_) / np.linalg.norm(xn_ - mu_, axis=1, keepdims=True)
        Cx_ = xc_ @ Tc_.T
        want_ = 2 * Cx_ - np.sort(Cx_, axis=1)[:, -kk_:].mean(1)[:, None] - r_t[None, :]
        info["csls_direct_maxabs"] = float(np.abs(got_ - want_).max())
        gates["words_csls_equals_direct_formula"] = info["csls_direct_maxabs"] < 1e-4
        # the z-score option recovers the planted term too
        CFG["words"]["hubness"] = "zscore"
        ref2 = Reference(torch, ref, np.full(n_ref, 24), np.full(n_ref, 2), np.full(n_ref, 200), ffs[:1],
                         np.random.default_rng(6))
        r2 = score_nodes(torch, sig, [key0] * len(sig), ffs[:1], ref2)
        gates["words_zscore_option_recovers_planted"] = bool((r2["measured.bare"]["ids"][:, 0] == planted).mean()
                                                             >= 0.95)
        CFG["words"]["hubness"] = "csls"
        # write through the real writer (the record in the file's header) and read back through the refusing reader
        dirs = open_store(os.path.join(td, "store"))
        jdump({"identity": {"cfg_sha1": cfg_sha1()}}, os.path.join(dirs["store"], "w.rows.json"))
        arr = {"node_row": np.arange(len(X), dtype=np.int32), "node_layer": np.full(len(X), 24, np.uint8),
               "node_heap": np.full(len(X), 3, np.uint8), "node_n": np.full(len(X), 200, np.uint16)}
        for name, oo in res.items():
            arr[f"{name}.ids"] = oo["ids"]
            for k in ("score", "p_node", "share_vocab"):
                arr[f"{name}.{k}"] = oo[k].astype(np.float16)
        write_packed(words_path(dirs["words"], "w"), arr,
                     meta={"stem": "w", "record": words_meta_record(ffs, "ref", dirs, "w")})
        jdump({"families": {f.name: f.rec for f in ffs}}, os.path.join(dirs["words"], "words_meta.json"))
        back = read_words(dirs["words"], "w", "measured", "bare")
        gates["words_terms_verbatim_from_vocabulary"] = bool(all(t in set(terms) for r in back for t in r["terms"]) and
                                                             back[0]["terms"][0] == terms[planted])
        gates["words_staleness_current"] = staleness(dirs["words"])["status"] == "current"
        # a re-sorted vocabulary: the reader refuses, the staleness check says RESCORE NEEDED, the loader refuses
        t2 = terms[:]
        t2[0], t2[1] = t2[1], t2[0]
        pd.DataFrame({"term": t2}).to_parquet(os.path.join(MEASURED_DIR, "vocabulary.parquet"), index=False)
        try:
            read_words(dirs["words"], "w", "measured", "bare")
            refused = False
        except RuntimeError as e:
            refused = "F17" in str(e)
        gates["words_reader_refuses_changed_vocabulary"] = refused
        gates["words_staleness_flags_rescore"] = staleness(dirs["words"])["status"] == "RESCORE NEEDED"
        try:
            load_text_matrix("measured", "templated")
            refused2 = False
        except RuntimeError as e:
            refused2 = "F17" in str(e)
        gates["words_text_matrix_refused_on_vocab_mismatch"] = refused2
    finally:
        MEASURED_DIR, OPEN_VOCAB_DIR, TEXTVEC_DIR = saved[0], saved[1], saved[2]
        CFG["words"] = saved[3]
        import shutil
        shutil.rmtree(td, ignore_errors=True)
    return {"gates": gates, "info": info}


# ================================================================================================ CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["battery", "vocab-open", "textvec", "smoke", "run", "words", "ondemand", "verify",
                                    "placement", "project", "bench"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "8")))
    ap.add_argument("--rss-cap-gb", type=float, default=12.0)
    ap.add_argument("--out", default=None, help="the store's anchor: the graph family, rows.json, claims, gates, "
                                                "placement.json (run / words / verify: required; smoke: "
                                                "corpus_pass_smoke/)")
    for f in FAMILIES:
        if f != "graph":
            ap.add_argument(f"--root-{f}", dest=f"root_{f}", default=None,
                            help=f"folder of the {f} family (default: the anchor's placement.json, else <anchor>/{f})")
    ap.add_argument("--shard-range", default="0:", help="run: lo:hi over the 2,028 sorted stems")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--graph-workers", type=int, default=0, help="CPU-stage pool size (0 = in this process)")
    ap.add_argument("--max-rows", type=int, default=0, help="run: smoke only (partial shard, never 'done')")
    ap.add_argument("--tag", default="")
    ap.add_argument("--read-timeout-s", type=float, default=900.0,
                    help="run: a tar reader (or the CPU pool) silent this long = that shard failed")
    ap.add_argument("--max-failed", type=int, default=25, help="run: stop this process (rc 75) after this many "
                                                                "failed shards (e.g. an unmounted drive)")
    ap.add_argument("--family", default=None)
    ap.add_argument("--allow-partial", action="store_true", help="words / ondemand: smoke stores")
    ap.add_argument("--quick", action="store_true", help="verify: sizes only, no sha1 re-read")
    ap.add_argument("--node-depths", default=None, help="ondemand: node depths for every frame (default 1,2,3)")
    ap.add_argument("--node-depths-sample", default=None, help="ondemand: node depths for fit-sample frames")
    ap.add_argument("--words-out", default=None, help="ondemand: its own words folder")
    a = ap.parse_args()
    if a.threads > 8 and a.device == "cpu":
        sys.exit("CPU work: at most 8 threads")
    if a.cmd == "battery":
        return cmd_battery(a)
    if a.cmd == "vocab-open":
        return cmd_vocab_open(a)
    if a.cmd == "textvec":
        return cmd_textvec(a)
    if a.cmd == "smoke":
        return cmd_smoke(a)
    if a.cmd == "run":
        return cmd_run(a)
    if a.cmd == "words":
        import torch
        refuse_without_marker()
        assert_cpu_or_armed(a.device)
        if not a.out:
            sys.exit("words: --out <anchor> is required")
        rss_watchdog(a.rss_cap_gb)
        torch.set_num_threads(a.threads)
        dirs = open_store(a.out, roots_from_args(a), write=("words",))
        try:
            run_words(torch, dirs, words_stems(dirs, a.allow_partial), allow_partial=a.allow_partial, device=a.device)
        except DiskLow as e:
            log(f"DISK LOW (words): {e} -- stopping (rc 77); the next launch resumes per shard")
            return 77
        return 0
    if a.cmd == "ondemand":
        return cmd_ondemand(a)
    if a.cmd == "verify":
        return cmd_verify(a)
    if a.cmd == "placement":
        return cmd_placement(a)
    if a.cmd == "project":
        return cmd_project(a)
    if a.cmd == "bench":
        return cmd_bench(a)


if __name__ == "__main__":
    sys.exit(main())
