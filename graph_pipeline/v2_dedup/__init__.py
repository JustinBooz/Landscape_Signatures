"""
graph_pipeline.v2_dedup — v2 scene-dedup machinery (WSF_READINESS B8 / M3; gate G6 / D5).

Three stages, each a standalone CLI module:

  phash.py           streaming 64-bit perceptual-hash pass over the v2 crop tars
                     (CPU-parallel, resumable via per-tar checkpoints) → a parquet
                     sidecar keyed by image_uid.
  selector.py        deterministic scene-level dedup over a v2 manifest
                     (exact-duplicate collapse on mapillary_image_id/pHash, then one
                     frame per pano-or-phash-bucket per 10 m LV95 cell, keep lowest
                     image_uid — mirroring o3b_id_protocol's thinned_indices
                     convention) → per-population row-index .npy files.
  export_subsets.py  materializes a rowset as an s02-contract dataset
                     (embeddings_normed.mmap + shape json + manifest subset) in an
                     isolated dir, runnable through the REAL steps via the
                     battery-certified LANDSCAPE_VARIANT=synthetic + SYNTH_OUT
                     injection route (_run_seqprobe_s07g.sh pattern).

G6 populations (registered, PREREGISTRATION.md §2): m1_pooled, within_corrected_google,
within_corrected_apple, within_seq, and (at M3) within_expansion — each × {full, deduped}
× dev-partition-only until the logged holdout freeze.

The dedup NEVER edits a manifest — manifests are 1:1 with mmap rows by contract; dedup is
a downstream row SELECTION only. No deduped-G6 number is quotable before the battery
re-certification with the dedup-variant dataset (WSF_READINESS M10).
"""

__all__ = ["phash", "selector", "export_subsets"]
