#!/usr/bin/env bash
# Attention scene-graph campaign, production driver (Goal 8). Refuses unless every gate holds; every stage is resumable.
#   SG_RULE=U4E8|U8E8   the population rule (user's launch decision; the ledger for it must exist)
#   SG_ROOT=<dirA>[,<dirB>]  store root(s) on mounted drives; with two roots card 0 writes its half to dirA and card 1 to dirB; each needs half the projection + SG_KEEP_FREE_GB (default 40)
#   SG_GO=1             the explicit launch go (recorded in v2/DECISIONS.md with the clock time)
#   SG_STAGE=all|extract|reference|words|assemble|verify   (default all)
# Cards: PCI 0 = RTX 5090 (also the display), PCI 1 = RTX 4090; shard ranges are split between them for extract / words.
# Launch (after the gates): systemd-run --user --unit scene-graph-campaign -p ManagedOOMPreference=avoid /usr/bin/bash $PWD/scripts/one_off/_run_scene_graph_campaign.sh
set -euo pipefail
R=/home/jubooz/landscape_signatures; A=$R/graph_pipeline/attention_lane; PY=/media/jubooz/DISK_2/conda_envs/attention_pass/bin/python; LOG=$R/v2_data/logs/scene_graph_campaign.log
CAMP=$R/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign
RULE="${SG_RULE:-}"; ROOTDIR="${SG_ROOT:-}"; STAGE="${SG_STAGE:-all}"; KEEP="${SG_KEEP_FREE_GB:-40}"
say(){ echo "[scene-graph $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
refuse(){ say "REFUSED: $*"; exit 2; }
# ---- gates
[ "${SG_GO:-}" = "1" ] || refuse "SG_GO=1 not set (explicit launch go required)"
if [ "${SG_GATED:-}" != 1 ]; then
  exec bash "$R/scripts/one_off/_gated_run.sh" "${SG_RAM_GB:-32}" scene-graph-campaign env SG_GATED=1 bash "$0"
fi
[ -n "$RULE" ] || refuse "SG_RULE not set (U4E8 or U8E8)"
[ -f "$CAMP/ledger_${RULE}.parquet" ] || refuse "ledger for $RULE missing (scene_graph_ledger.py build --rule $RULE)"
[ -n "$ROOTDIR" ] || refuse "SG_ROOT not set"
ROOT0="${ROOTDIR%%,*}"; ROOT1="${ROOTDIR#*,}"; [ "$ROOT1" = "$ROOTDIR" ] && ROOT1="$ROOT0"
mkdir -p "$ROOT0" "$ROOT1"; for rt in "$ROOT0" "$ROOT1"; do mountpoint -q "$(df --output=target "$rt" | tail -1)" || refuse "$rt is not on a mounted filesystem"; done
for f in pass_battery.json words_battery.json assemble_battery.json ledger_battery.json; do [ -f "$CAMP/$f" ] || refuse "battery receipt $f missing"; done
grep -q '"verdict": "PASS"' $R/graph_pipeline/outputs_synthetic/attention_corpus_pass_battery/ATTN_CORPUS_PASS_BATTERY_CERTIFIED.marker || refuse "corpus_pass battery marker not PASS"
[ -f "$R/graph_pipeline/outputs_v2_vitl/attention_lane/depth_reliability_t1369_r1/summary.json" ] || refuse "MoGe t1369_r1 certification missing"
SMOKE=${SG_SMOKE_ROOT:-$CAMP/repair_smoke_v4}
PYTHONPATH="$A" "$PY" - "$SMOKE" "$CAMP" <<'PY' || refuse "current schema/coverage-certified repair smoke and CPU regression battery required"
import json,sys
from pathlib import Path
from scene_graph_contract import SCHEMA,code_hashes,sha_file
import scene_graph_contract
smoke=json.loads((Path(sys.argv[1])/'verify_complete.json').read_text())
battery=json.loads((Path(sys.argv[2])/'repair_battery.json').read_text())
for rec in (smoke,battery):
    assert rec['complete'] and rec['schema']==SCHEMA and rec['code']==code_hashes()
assert smoke['scope']=='smoke' and not smoke['production_complete']
assert smoke['all_rows_covered'] and smoke['rows_covered']>0
assert battery['test_sha256']==sha_file(Path(scene_graph_contract.__file__).with_name('test_scene_graph_contract.py'))
PY
for rt in "$ROOT0" "$ROOT1"; do [ ! -f "$rt/scope.json" ] || refuse "production root is smoke-scoped: $rt"; done
export CUDA_DEVICE_ORDER=PCI_BUS_ID
n0=$(nvidia-smi --query-gpu=name --format=csv,noheader -i 0); n1=$(nvidia-smi --query-gpu=name --format=csv,noheader -i 1)
[[ "$n0" == *5090* && "$n1" == *4090* ]] || refuse "GPU mapping unexpected: PCI0=$n0 PCI1=$n1"
busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l); [ "$busy" -eq 0 ] || refuse "GPUs busy ($busy compute processes)"
rows=$(python3 -c "import json;print(json.load(open('$CAMP/ledger_${RULE}_complete.json'))['eligible'])")
# Full atom associations and ternary evidence invalidate the old 96,345-byte estimate.
# A reviewed bytes/row projection is now mandatory; no silent storage truncation.
[ -n "${SG_BYTES_PER_ROW:-}" ] || refuse "SG_BYTES_PER_ROW required: re-project storage from corrected outputs including atoms/relations"
if [ "$ROOT0" = "$ROOT1" ]; then need_gb=$(python3 -c "print(int($rows*$SG_BYTES_PER_ROW/1e9)+$KEEP)"); else need_gb=$(python3 -c "print(int($rows*$SG_BYTES_PER_ROW/2e9)+$KEEP)"); fi
for rt in "$ROOT0" "$ROOT1"; do free_gb=$(df -BG --output=avail "$rt" | tail -1 | tr -dc '0-9'); [ "$free_gb" -ge "$need_gb" ] || refuse "$rt has ${free_gb} GB, needs ${need_gb} GB (+${KEEP} keep-free) for its share of $rows rows"; done
nshards=$(python3 -c "import pandas as pd;print(len(pd.read_parquet('$CAMP/shards_${RULE}.parquet')))"); half=$((nshards/2))
C=/media/jubooz/DISK_2/depth_metric_cache
export HF_HOME=/media/jubooz/DISK_2/hf_cache HF_HUB_OFFLINE=1 TORCH_HOME=/home/jubooz/.cache/torch TMPDIR=/media/jubooz/DISK_2/tmp TRITON_CACHE_DIR=$C/triton TORCHINDUCTOR_CACHE_DIR=$C/inductor FLEX_GEMM_AUTOTUNE_CACHE_PATH=$C/flex_gemm/autotune_cache.json
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
say "GO rule=$RULE rows=$rows shards=$nshards root=$ROOTDIR free=${free_gb}GB need=${need_gb}GB"
run_cards(){ # $1 = script, $2 = mode, $3 = root for card 0, $4 = root for card 1 (extract writes per card; words reads all roots)
  local s=$1 m=$2 R0=$3 R1=$4
  CUDA_VISIBLE_DEVICES=0 $PY $A/$s $m --root "$R0" --rule "$RULE" --shard-range 0:$half >> "$LOG.card0" 2>&1 &
  local p0=$!
  CUDA_VISIBLE_DEVICES=1 $PY $A/$s $m --root "$R1" --rule "$RULE" --shard-range $half:$nshards >> "$LOG.card1" 2>&1 &
  local p1=$!
  wait $p0; local r0=$?; wait $p1; local r1=$?; say "$s $m card0 rc=$r0 card1 rc=$r1"; [ $r0 -eq 0 ] && [ $r1 -eq 0 ]
}
if [ "$STAGE" = all ] || [ "$STAGE" = extract ]; then say "=== extract ==="; run_cards scene_graph_pass.py extract "$ROOT0" "$ROOT1" || exit 1; fi
if [ "$STAGE" = all ] || [ "$STAGE" = reference ]; then say "=== reference (streaming, 4090) ==="; CUDA_VISIBLE_DEVICES=1 $PY $A/scene_graph_words.py reference --root "$ROOTDIR" >> "$LOG" 2>&1 || exit 1; fi
if [ "$STAGE" = all ] || [ "$STAGE" = words ]; then say "=== words ==="; run_cards scene_graph_words.py words "$ROOTDIR" "$ROOTDIR" || exit 1; fi
if [ "$STAGE" = all ] || [ "$STAGE" = assemble ]; then
  say "=== assemble (CPU, ${SG_ASSEMBLE_PROCS:-12} processes over contiguous shard slices) ==="; P=${SG_ASSEMBLE_PROCS:-12}; pids=(); step=$(( (nshards + P - 1) / P ))
  for ((k=0;k<P;k++)); do a=$((k*step)); b=$(( (k+1)*step )); [ $b -gt $nshards ] && b=$nshards; [ $a -ge $b ] && continue
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 $PY $A/scene_graph_assemble.py assemble --root "$ROOTDIR" --rule "$RULE" --shard-range $a:$b >> "$LOG.assemble$k" 2>&1 & pids+=($!); done
  rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done; say "assemble rc=$rc"; [ $rc -eq 0 ] || exit 1
fi
if [ "$STAGE" = all ] || [ "$STAGE" = verify ]; then say "=== verify ==="; CUDA_VISIBLE_DEVICES= $PY $A/scene_graph_verify.py --root "$ROOTDIR" --rule "$RULE" >> "$LOG" 2>&1 || exit 1; fi
say "CAMPAIGN STAGES COMPLETE ($STAGE)"
