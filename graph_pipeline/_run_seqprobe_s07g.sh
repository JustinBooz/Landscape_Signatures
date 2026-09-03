#!/bin/bash
# _run_seqprobe_s07g.sh — pre-launch within-clean-source continuum probe (decision D5; audit V2-12).
#
# Runs the CERTIFIED instruments (real s04 kNN -> s07i full-data H0 -> s07g incl. the V2
# density-mode-persistence gap) on the mapillary_sequence rows, SPATIALLY THINNED >=10 m
# (one frame per 10 m LV95 cell; kills the co-location chaining/redundancy confound), via the
# battery-certified synthetic-variant injection path (LANDSCAPE_VARIANT=synthetic + SYNTH_OUT):
# the exact steps that produced the v1 verdict run unmodified on the injected subset.
#
# GATED: multi-hour job (426,549 rows x 4096-D; kNN is the heavy stage — GPU strongly
# recommended). Do NOT run without an explicit go. Launch pattern (per repo memory):
#   systemd-run --user --unit seqprobe-s07g -p ManagedOOMPreference=avoid \
#     bash /home/jubooz/landscape_signatures/graph_pipeline/_run_seqprobe_s07g.sh --go
#
# Output: graph_pipeline/outputs_synthetic/seqprobe_7b/ (isolated; canonical untouched).
# Interpretation contract (PREREGISTRATION.md v2 G6): this probe UPDATES THE PRIOR on the
# within-clean-source continuum before Phase 1; the registered v2 gate populations are the
# corrected sources on M1, not this.
set -euo pipefail
GREP=/usr/bin/grep
export PATH=/home/jubooz/anaconda3/condabin:/home/jubooz/anaconda3/bin:$PATH
REPO=/home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
NAME=seqprobe_7b
DSET="$REPO/graph_pipeline/outputs_synthetic/$NAME"

if [[ "${1:-}" != "--go" ]]; then
  echo "GATED probe (multi-hour). Re-run with --go after explicit approval."
  echo "Plan: 1) export >=10m-thinned mapillary_sequence rows (426,549 x 4096, fp16 L2-normed)"
  echo "         to $DSET (synthetic-variant injection format);"
  echo "      2) run real s04_faiss_knn -> s07i_persistent_homology -> s07g_clusterability"
  echo "         under LANDSCAPE_VARIANT=synthetic SYNTH_OUT=outputs_synthetic/$NAME SYNTH_DIM=4096"
  echo "         REDUCTION_TAG=native4096."
  exit 0
fi

mkdir -p "$DSET"
if [[ ! -f "$DSET/embeddings_normed_shape.json" ]]; then
  echo "[seqprobe] exporting thinned seq rows ..."
  "$PY" - <<'EOF'
import os, json, numpy as np, pandas as pd
REPO = "/home/jubooz/landscape_signatures"
DSET = f"{REPO}/graph_pipeline/outputs_synthetic/seqprobe_7b"
THIN = 10.0
m = pd.read_parquet(f"{REPO}/graph_pipeline/outputs/manifest.parquet",
                    columns=["source", "lv95_easting", "lv95_northing"])
N = len(m)
mask = (m["source"] == "mapillary_sequence").values
cell = (np.floor(m["lv95_easting"].values / THIN).astype(np.int64) << 32) | \
       (np.floor(m["lv95_northing"].values / THIN).astype(np.int64) & 0xFFFFFFFF)
idx = np.nonzero(mask)[0]
order = np.argsort(cell[idx], kind="stable")
first = np.ones(len(order), dtype=bool); cs = cell[idx][order]
first[1:] = cs[1:] != cs[:-1]
sel = np.sort(idx[order[first]])
print(f"[seqprobe] {len(sel):,} thinned seq rows (from {mask.sum():,})")
src = np.memmap(f"{REPO}/graph_pipeline/outputs/embeddings_normed.mmap",
                dtype=np.float16, mode="r", shape=(N, 4096))
out = np.memmap(f"{DSET}/embeddings_normed.mmap", dtype=np.float16, mode="w+",
                shape=(len(sel), 4096))
B = 50_000
for i in range(0, len(sel), B):
    out[i:i+B] = src[sel[i:i+B]]
out.flush()
np.save(f"{DSET}/seqprobe_global_index.npy", sel)   # provenance: which canonical rows
with open(f"{DSET}/embeddings_normed_shape.json", "w") as f:
    json.dump({"shape": [int(len(sel)), 4096], "dtype": "float16", "complete": True}, f)
print("[seqprobe] export done")
EOF
fi

cd "$REPO/graph_pipeline"
export LANDSCAPE_VARIANT=synthetic SYNTH_OUT="outputs_synthetic/$NAME" SYNTH_DIM=4096 \
       REDUCTION_TAG=native4096 OMP_NUM_THREADS=8
# s04 WITHOUT REFERENCE_ONLY so k=200 exists for the maximally-scaled H0 (s07i's convention).
echo "[seqprobe] s04 kNN (k grid incl. 200) ..." ;  "$PY" s04_faiss_knn.py
echo "[seqprobe] s07i full-data H0 ..." ;  "$PY" s07i_persistent_homology.py
# Reference config for graph/Leiden (s07g's V2 gap needs the ref Leiden partition).
export REFERENCE_ONLY=1
echo "[seqprobe] s05 graph (ref config) ..." ; "$PY" s05_graph.py
echo "[seqprobe] s06 Leiden (ref config) ..." ; "$PY" s06_leiden.py
# CERTIFIED V2 instrument invocation (matches the battery: manifold null, modes readout) — the
# argparse DEFAULTS are the retired sphere/dispersion descriptor and MUST NOT carry the verdict.
echo "[seqprobe] s07g clusterability (certified V2 mode-persistence readout) ..."
"$PY" s07g_clusterability.py --gap-nulls 12 --gap-null manifold --gap-readout modes --gap-ensemble-verdict
echo "[seqprobe] DONE — results under $DSET (see s07g/s07i reports)."
