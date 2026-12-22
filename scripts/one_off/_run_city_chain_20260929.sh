#!/usr/bin/env bash
# City substrate, post-extraction chain: waits for both extraction units, then reference (card 1) -> words (both cards)
# -> fast assembly (CPU pool) -> sparse-format verification -> downstream instrument per city. Every stage resumable.
set -uo pipefail
R=/home/jubooz/landscape_signatures; A=$R/graph_pipeline/attention_lane; C=/media/jubooz/DISK_2/depth_metric_cache
PY=/media/jubooz/DISK_2/conda_envs/attention_pass/bin/python; PYD=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
ROOTDIR=$R/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929
LOG=$R/v2_data/logs/city_chain_20260929.log
say(){ echo "[city-chain $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HOME=/media/jubooz/DISK_2/hf_cache HF_HUB_OFFLINE=1 TORCH_HOME=/home/jubooz/.cache/torch
export TMPDIR=/media/jubooz/DISK_2/tmp TRITON_CACHE_DIR=$C/triton TORCHINDUCTOR_CACHE_DIR=$C/inductor FLEX_GEMM_AUTOTUNE_CACHE_PATH=$C/flex_gemm/autotune_cache.json
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONWARNINGS=ignore
while systemctl --user is-active --quiet city-scene-graphs-card0 || systemctl --user is-active --quiet city-scene-graphs-card1 || systemctl --user is-active --quiet city-scene-graphs-card1b; do sleep 300; done
say "extraction units finished"; $PY $R/scripts/one_off/run_city_scene_graphs_20260929.py status --root "$ROOTDIR" | tee -a "$LOG"
NSH=$($PYD -c "import glob;print(len(glob.glob('$ROOTDIR/store/*.receipt.json')))")
[ "$NSH" -ge 1619 ] || { say "REFUSED: only $NSH shard receipts (1,619 expected)"; exit 2; }
NFAIL=$($PYD -c "import json,glob;print(sum(json.load(open(f)).get('failed',0)+json.load(open(f)).get('undecodable',0)+json.load(open(f)).get('missing',0) for f in glob.glob('$ROOTDIR/store/*.receipt.json')))")
[ "$NFAIL" -eq 0 ] || { say "REFUSED: $NFAIL rows failed / undecodable / missing in the store receipts"; exit 2; }
cd "$A"
say "=== reference (card 1) ==="; CUDA_VISIBLE_DEVICES=1 $PY scene_graph_words.py reference --root "$ROOTDIR" >> "$LOG" 2>&1 || { say "reference failed"; exit 1; }
say "=== words (both cards) ==="; HALF=$($PYD -c "import glob;print(len(glob.glob('$ROOTDIR/store/*.npz'))//2)")
CUDA_VISIBLE_DEVICES=0 $PY scene_graph_words.py words --root "$ROOTDIR" --shard-range 0:$HALF >> "$LOG.words0" 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY scene_graph_words.py words --root "$ROOTDIR" --shard-range $HALF:1000000 >> "$LOG.words1" 2>&1 &
wait || { say "words failed"; exit 1; }
say "=== assemble (fast, 8 workers) ==="; OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $PY scene_graph_assemble_fast.py assemble --root "$ROOTDIR" --rule U8E8 --workers 8 >> "$LOG" 2>&1 || { say "assemble failed"; exit 1; }
say "=== verify (sparse format, sampled exact atom join) ==="; $PY scene_graph_verify_fast.py --root "$ROOTDIR" --rule U8E8 --sample 3 >> "$LOG" 2>&1 || { say "verification failed"; exit 1; }
say "chain complete; downstream per city is launched separately"
