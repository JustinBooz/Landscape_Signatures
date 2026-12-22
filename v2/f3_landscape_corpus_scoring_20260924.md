# Full-corpus scoring for fitted F3-L DINO coordinates

Score every row of the attested ViT-L reconstruction for each fitted arm using its
own saved mean and signed basis. This is application of the fitted coordinates,
not a new fit or proof of semantics. Preserve all stored component IDs; the fitted
diagnostic dimension counts and later interpretations determine their uses. Native
geometry still refers to the original representation, not this projected frame.

Require completed, hashed fitted axes and the reconstruction attestation, exact
source byte shape, and unchanged source size/mtime before and after scoring. Use
65,536-row chunks and the tested common scoring function. Zero/nonfinite vectors
produce NaN score rows. Store an N×K float32 NPY array in attested native7B row
order; record counts and row ranges. No new UID order or image exclusion.

Resume checks pin input identity, shape and producer code. Each flushed output
block receives a checksum receipt; verify its bytes before skipping. If the output
array is missing while any block receipt exists, refuse instead of recreating an
empty array and trusting the receipts. No completion receipt until ranges cover
all N rows and source identity still agrees. Full-corpus output supports geographic
and conditional analysis after the new frame's interpretation is assessed.

Two-block end-to-end fixture passes exact scores, zero-vector missingness, unchanged
resume, corrupted-block refusal, and missing-array-with-receipts refusal. Receipt:
`review_2026-09-24/f3_landscape_corpus_score_checks.json`. Production is armed as
`f3-landscape-corpus-20260924.service`, waiting for fitted axes.
