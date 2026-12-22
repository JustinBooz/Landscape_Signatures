#!/usr/bin/bash
# _run_attention_corpus_pass.sh: the attention lane's single-read corpus pass, end to end, with the word scoring as its
# FINAL AUTOMATIC STAGE (user 2026-09-21 20:56 / 20:58: no manual follow-up). Code: graph_pipeline/attention_lane/
# corpus_pass.py. Registration: v2/attention_graph_pass_prereg.md and v2/attention_spatial_index_prereg.md; the
# CPU-pilot amendment was registered 2026-09-22. Layout FULL (user 2026-09-21 23:13): both vectors of every part at every layer,
# the MoGe-3 grid and all-depth words, amended projection ~1,488.2 GiB (1.598 TB) in six output families.
#
# ACTIVE ALL-CORPUS EXTRACTION BASE for the landscape-attention scene-graph campaign (2026-09-24 correction).
# Landscape atoms center graph analysis but do not select the discovery population. Built and smoked on CPU only
# (2026-09-21); not launched. It may start only when ALL of these hold:
#   1. the scene caption backfill is finished (DECISIONS 2026-09-21 20:51: the corpus pass runs AFTER it). Checked below
#      the way the fd-name-sheet waiter reads it: fd_atoms/TARGETED_CAPTIONS_DONE.marker exists and is newer than
#      fd_atoms/conv_selection.marker (the converged re-selection deleted the previous DONE marker);
#   2. both registered instruments are current, and the code pins the CPU-pilot decisions: four layers, depth 3 / eight
#      parts, derived fragmentation, log-depth MAD + IQR, attention-head dispersion, no depth-4 or PQ insurance store;
#   3. the held MoGe-3 t1369/refine-1 accuracy and speed re-certification exists, and the code pins that result. Until
#      the caption lanes free a card and the re-certification lands, this driver refuses before touching a GPU;
#   4. the user has decided where each output family goes ("we will find/make space", 23:13): ALL SIX roots are set
#      explicitly in the launch line (no defaults; 'anchor' = <ATTN_STORE_ROOT>/<family>):
#        ATTN_STORE_ROOT    the anchor: graph + spatial index, rows.json, claims, gates, placement.json   (ext4 only)
#        ATTN_ROOT_RAW      raw backbone vectors      (~507 GiB)   ext4 | NTFS with ATTN_ALLOW_NTFS=1 | exFAT with ATTN_ALLOW_EXFAT=1
#        ATTN_ROOT_ALIGNED  DINO.txt aligned vectors  (~507 GiB)   ext4 | NTFS* | exFAT*
#        ATTN_ROOT_GRID     MoGe-3 33x33 grid         (~101 GiB)   ext4 | NTFS* | exFAT*
#        ATTN_ROOT_WORDS    all-depth word rankings   (~266 GiB)   ext4 | NTFS* | exFAT*
#        ATTN_ROOT_SAMPLE   validation row list only; excluded from discovery scoring (< 0.2 GiB)  ext4 only
#      Every root under /media/jubooz/<drive> needs that drive mounted (checked: an unmounted drive's empty mount point
#      sits on root and must never catch the store). The pre-flight (`corpus_pass.py placement`) then checks each
#      family's file system and, per drive, the bytes still to write against the free space minus the keep-free margin
#      (root 80 GiB, DISK_2 40, EXTERNAL_4 20, others 10). exFAT is never enabled here: only an explicit
#      ATTN_ALLOW_EXFAT=1 in the launch line allows it, one large file per shard (2,028 per folder, < 5,000, F27);
#   5. both GPUs run no other compute process (checked below).
#   6. the all-corpus native-row/atom-join + graph-assembler amendment is certified. This is a new 2026-09-24
#      gate after the user rejected a discovery sample; until its certificate exists, this driver refuses before GPU use.
#
# HISTORICAL GATED LAUNCH LINE — DO NOT USE. It predates the 09-24 all-depth word and all-corpus graph amendment;
# the current `project` + `placement` receipts and an explicit new launch line are required first:
#   systemd-run --user --unit=attention-corpus-pass --working-directory=/home/jubooz/landscape_signatures -p ManagedOOMPreference=avoid /usr/bin/env ATTN_PASS_GO=1 ATTN_ALLOW_NTFS=1 ATTN_STORE_ROOT=/home/jubooz/landscape_signatures/v2_data/attention_graph ATTN_ROOT_SAMPLE=anchor ATTN_ROOT_RAW=/home/jubooz/landscape_signatures/v2_data/attention_graph/raw ATTN_ROOT_GRID=/media/jubooz/EXTERNAL_4/v2_attention_graph/grid ATTN_ROOT_ALIGNED=/media/jubooz/DISK_1/v2_attention_graph/aligned ATTN_ROOT_WORDS=/media/jubooz/DISK_2/v2_attention_graph/words /usr/bin/bash /home/jubooz/landscape_signatures/scripts/one_off/_gated_run.sh 40 attention-corpus-pass /usr/bin/bash /home/jubooz/landscape_signatures/scripts/one_off/_run_attention_corpus_pass.sh
#
# Steps (each resumable; set -e stops the chain on a failure and the next launch resumes where it stopped):
#   0  guards (above) + the placement pre-flight (CPU, creates nothing) + the battery (CPU; its marker gates the rest)
#   1  text vectors on GPU 0 for every vocabulary family and form (cached ones are reused; F17 sha stamps)
#   2  GPU identity check on EACH card (the 8 quick-look photos, tf32 tower + fp16 MoGe-3) into its own smoke folder
#      (never the corpus roots) -> corpus_pass_smoke_gpu0/, corpus_pass_smoke_gpu1/
#   3  the pass: one worker per card over ALL shards (per-shard claims share the work; resume per shard), each with
#      its own CPU pool for the cuts + spatial index. A shard that fails is not written and does not stop the others
#      (rc 75); the worker is relaunched (up to ATTN_RETRIES) on its card and redoes only what is not done.
#      rc 77 = a drive would drop below its keep-free margin: STOP at once, no retry (make space, relaunch)
#   4  a final sweep on GPU 0 for shards a dead worker left claimed or that failed before; still failing -> STOP
#      before the words (the word stage refuses an incomplete store anyway)
#   5  words: the final automatic stage, on GPU 0 (both vocabulary families, CSLS, both nulls, sha-stamped;
#      depths 1-3 on every frame; full-corpus streaming reference; resumes per shard; rc 77 = disk low)
#   6  verify (CPU): every family file's size and sha1 against rows.json (re-reads ~1.4 TB: about 1-2 h);
#      exit 3 = RESCORE NEEDED (a vocabulary changed after scoring), 4 = structure error
# Logs: v2_data/logs/attention_corpus_pass*.log. nice 10 everywhere; caches on DISK_2; TORCH_HOME pinned (ENV_NOTES).
set -euo pipefail
R=/home/jubooz/landscape_signatures
PY=/media/jubooz/DISK_2/conda_envs/attention_pass/bin/python
SCRIPT=$R/graph_pipeline/attention_lane/corpus_pass.py
PREREG=$R/v2/attention_graph_pass_prereg.md
LOG=$R/v2_data/logs/attention_corpus_pass.log
RETRIES="${ATTN_RETRIES:-3}"
B0="${ATTN_BATCH_GPU0:-32}"                 # the 5090
B1="${ATTN_BATCH_GPU1:-16}"                 # the 4090 (MoGe-3 beside the tower)
W0="${ATTN_GRAPH_WORKERS_GPU0:-7}"          # CPU pool per card (lanczos, MoGe-3 batch 1: ~9 + 6 cores keep up with the cards;
                                            # 7 + 5 = 12 makes the pass CPU-bound at ~40.6 photos/s, ~5.6 days)
W1="${ATTN_GRAPH_WORKERS_GPU1:-5}"
C=/media/jubooz/DISK_2/depth_metric_cache
mkdir -p "$(dirname "$LOG")" /media/jubooz/DISK_2/tmp "$C/triton" "$C/inductor" "$C/flex_gemm"
export HF_HOME=/media/jubooz/DISK_2/hf_cache HF_HUB_OFFLINE=1 TMPDIR=/media/jubooz/DISK_2/tmp
export TORCH_HOME=/home/jubooz/.cache/torch TRITON_CACHE_DIR="$C/triton" TORCHINDUCTOR_CACHE_DIR="$C/inductor"
export FLEX_GEMM_AUTOTUNE_CACHE_PATH="$C/flex_gemm/autotune_cache.json" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 CUDA_DEVICE_ORDER=PCI_BUS_ID
say() { echo "[attention-corpus-pass $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

# ---------------------------------------------------------------------------------------------------------- 0 guards
[ "${ATTN_PASS_GO:-0}" = "1" ] || { say "REFUSED: not armed (ATTN_PASS_GO=1 is set only in the approved launch line)"; exit 2; }
SGCERT=$R/graph_pipeline/outputs_synthetic/attention_lane/ALL_CORPUS_SCENE_GRAPH_CERTIFIED.json
[ -s "$SGCERT" ] || {
  say "REFUSED: all-corpus native-row identity, missing-row handling and atom-to-node graph assembly are not yet certified ($SGCERT)"
  exit 2
}
for f in "$PREREG" "$R/v2/attention_spatial_index_prereg.md"; do
  if /usr/bin/grep -q "^\*\*DRAFT" "$f"; then say "REFUSED: $f is still a DRAFT (registration not approved)"; exit 2; fi
  if ! /usr/bin/grep -q "^\*\*REGISTERED 2026-09-22" "$f"; then say "REFUSED: $f lacks the current registration stamp"; exit 2; fi
done
# Registered CPU-pilot amendment: evidence exists and the executable config cannot drift from the decision.
for f in \
  "$R/graph_pipeline/outputs_v2_vitl/attention_lane/pilots/gravity/apple_oos.json" \
  "$R/graph_pipeline/outputs_v2_vitl/attention_lane/pilots/fragmentation/summary.json" \
  "$R/graph_pipeline/outputs_v2_vitl/attention_lane/pilots/graph_stability/results.json" \
  "$R/graph_pipeline/outputs_v2_vitl/attention_lane/pilots/vpr/summary.json"; do
  [ -s "$f" ] || { say "REFUSED: registered CPU-pilot evidence missing: $f"; exit 2; }
done
CUDA_VISIBLE_DEVICES= "$PY" - "$SCRIPT" <<'PY' || { say "REFUSED: corpus_pass.py does not implement the registered CPU-pilot amendment"; exit 2; }
import importlib.util, sys
spec = importlib.util.spec_from_file_location("attention_corpus_pass_guard", sys.argv[1])
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
c, a = m.CFG, m.CFG.get("cpu_pilot_amendment", {})
assert c["layers"] == [6, 12, 18, 24] and c["split_depth"] == 3 and c["vectors"]["stored_depth"] == 3
assert a.get("registered") == "2026-09-22" and a.get("depth4_16part_store") is False
assert a.get("pq_insurance_store") is False and c["attention"].get("pp_head_dispersion") == "population_std"
assert c["spatial"].get("node_depth_dispersion") and c["spatial"].get("fragmentation")
assert "Apple resolve=metadata" in c["spatial"].get("gravity_policy", "")
assert c["words"].get("node_depths_all_frames") == [1, 2, 3]
assert c["words"].get("reference") == "all successfully extracted corpus nodes (streaming exact)"
PY
# The user's refine-1 correction is a pre-launch gate, not silently weakened to the existing refine-0 evidence.
R1=$R/graph_pipeline/outputs_v2_vitl/attention_lane/depth_reliability_t1369_r1
[ -s "$R1/summary.json" ] && [ -s "$R1/speed_bench.json" ] || {
  say "REFUSED: MoGe-3 t1369/refine-1 accuracy + runtime re-certification is still pending ($R1)"; exit 2; }
CUDA_VISIBLE_DEVICES= "$PY" - "$SCRIPT" <<'PY' || { say "REFUSED: corpus_pass.py has not yet pinned the certified refine-1 result"; exit 2; }
import importlib.util, sys
spec = importlib.util.spec_from_file_location("attention_corpus_pass_depth_guard", sys.argv[1])
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
assert m.CFG["moge"]["variant"] == "t1369_r1"
assert "depth_reliability_t1369_r1" in m.CFG["metric_tiers"]["diode_profile"]["source"]
PY
# 1. after the scene caption backfill (DECISIONS 2026-09-21 20:51), read as the fd-name-sheet waiter reads it
FDA=$R/v2_data/caption_campaign/targeted/fd_atoms
if ! { [ -s "$FDA/TARGETED_CAPTIONS_DONE.marker" ] && [ "$FDA/TARGETED_CAPTIONS_DONE.marker" -nt "$FDA/conv_selection.marker" ]; }; then
  say "REFUSED: the scene caption backfill is not finished ($FDA/TARGETED_CAPTIONS_DONE.marker missing or older than conv_selection.marker)"; exit 2
fi
# 3. the placement is the user's decision: all six roots explicit
STORE="${ATTN_STORE_ROOT:-}"
[ -n "$STORE" ] || { say "REFUSED: ATTN_STORE_ROOT (the anchor) is not set: the store is not placed yet"; exit 2; }
ROOTS=()
declare -A FAMROOT=([graph]="$STORE")
for fam in raw aligned grid words sample; do
  var="ATTN_ROOT_${fam^^}"
  val="${!var:-}"
  [ -n "$val" ] || { say "REFUSED: $var is not set (every family root is set explicitly; 'anchor' = under ATTN_STORE_ROOT)"; exit 2; }
  if [ "$val" = "anchor" ]; then FAMROOT[$fam]="$STORE/$fam"; else FAMROOT[$fam]="$val"; ROOTS+=("--root-$fam" "$val"); fi
done
# every root under /media/jubooz/<drive> needs that drive MOUNTED (else its empty mount point on root would catch it)
for fam in graph raw aligned grid words sample; do
  p="${FAMROOT[$fam]}"
  case "$p" in /*) ;; *) say "REFUSED: $fam root '$p' is not an absolute path"; exit 2;; esac
  drive=$(echo "$p" | awk -F/ '$2=="media" && NF>=4 {print "/"$2"/"$3"/"$4}')
  if [ -n "$drive" ] && ! mountpoint -q "$drive"; then say "REFUSED: $fam root $p: $drive is not mounted"; exit 2; fi
  say "family $fam -> $p${drive:+ (drive $drive)}"
done
# the pre-flight: file system per family (ext4; NTFS / exFAT only with the explicit flags) and, per drive, the bytes
# still to write vs free space minus the keep-free margin. Creates nothing.
rc=0; CUDA_VISIBLE_DEVICES= nice -n 10 "$PY" "$SCRIPT" placement --out "$STORE" "${ROOTS[@]}" 2>&1 | tee -a "$LOG" || rc=${PIPESTATUS[0]}
[ "$rc" = "0" ] || { say "REFUSED: the placement pre-flight failed (rc $rc; 5 = a family's file system is not allowed, a drive changed, or a drive would drop below its keep-free margin)"; exit 2; }
for g in 0 1; do
  n=$(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader | /usr/bin/grep -c . || true)
  [ "$n" = "0" ] || { say "REFUSED: GPU $g runs $n compute process(es); the pass starts only on free cards"; exit 2; }
done
say "=== battery (CPU) ==="
CUDA_VISIBLE_DEVICES= nice -n 10 "$PY" "$SCRIPT" battery --threads 8 2>&1 | tee -a "$LOG"

export ATTN_PASS_GPU_ARMED=1               # corpus_pass.py refuses any GPU use without it
gpu() {  # gpu <card> <args...>
  local card=$1; shift
  say "GPU $card before: $(nvidia-smi -i "$card" --query-gpu=name,memory.used,memory.free,utilization.gpu --format=csv,noheader)"
  CUDA_VISIBLE_DEVICES="$card" nice -n 10 "$PY" "$SCRIPT" "$@" --device cuda:0 2>&1 | tee -a "$LOG.gpu$card"
  return "${PIPESTATUS[0]}"
}

# ---------------------------------------------------------------------------------------------- 1 text vectors (GPU 0)
say "=== 1 text vectors on GPU 0 ==="
gpu 0 textvec --threads 8

# -------------------------------------------------------------------------------- 2 GPU identity check on each card
SM=$R/graph_pipeline/outputs_v2_vitl/attention_lane
for g in 0 1; do
  say "=== 2 GPU identity check on GPU $g (8 quick-look photos, its own folder: never the corpus roots) ==="
  gpu "$g" smoke --out "$SM/corpus_pass_smoke_gpu$g" --batch 8 --graph-workers 4 --threads 8 --rss-cap-gb 16
  "$PY" - "$SM/corpus_pass_smoke_gpu$g/smoke_report.json" <<'EOF' | tee -a "$LOG"
import json, sys
r = json.load(open(sys.argv[1]))
ok = (r["gate_models"]["pass"] and r["gate_stream"]["pass"] and r["gate_moge"]["pass"] and r["hook_rel_err_max"] < 1e-4
      and r["words_resume"]["bytes_unchanged_on_resume"] and r["verify"]["ok"] and r["kept_grid_equals_pass_cells"]
      and all(c["parts_attrs_parity"]["zone_equal"] == c["parts_attrs_parity"]["n_parts"] for c in r["checks"]))
print(sys.argv[1], "GPU identity check:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
EOF
done

# ------------------------------------------------------------------------------------------------ 3 the pass (2 cards)
worker() {  # worker <card> <batch> <graph workers>: retried on failure; rc 76 = shards held by the peer (fine)
  local card=$1 batch=$2 gw=$3 i rc
  for i in $(seq 1 "$RETRIES"); do
    rc=0
    gpu "$card" run --out "$STORE" "${ROOTS[@]}" --shard-range 0: --batch "$batch" --graph-workers "$gw" \
      --tag "gpu$card" --threads 8 --rss-cap-gb 16 || rc=$?
    if [ "$rc" = "0" ] || [ "$rc" = "76" ]; then say "worker GPU $card rc=$rc"; return 0; fi
    if [ "$rc" -ge 10 ] && [ "$rc" -le 12 ]; then say "worker GPU $card: IDENTITY GATE FAILED rc=$rc -- stop"; return "$rc"; fi
    if [ "$rc" = "77" ]; then say "worker GPU $card: DISK LOW (rc 77, $STORE/gates/disk_low_gpu$card.json) -- stop, no retry"; return 77; fi
    say "worker GPU $card rc=$rc (attempt $i/$RETRIES); retrying in 60 s"; sleep 60
  done
  return "$rc"                              # 75 = some shards still failing: the final sweep tries once more
}
say "=== 3 the pass: GPU 0 (batch $B0, pool $W0) + GPU 1 (batch $B1, pool $W1) over all 2,028 shards ==="
worker 0 "$B0" "$W0" & P0=$!
sleep 120                                   # let the first worker settle into its footprint before the second
worker 1 "$B1" "$W1" & P1=$!
rc0=0; rc1=0; wait "$P0" || rc0=$?; wait "$P1" || rc1=$?
say "workers ended: GPU 0 rc=$rc0, GPU 1 rc=$rc1"
case "$rc0/$rc1" in
  0/0|0/75|75/0|75/75) ;;
  77/*|*/77) say "STOP: a drive reached its keep-free margin (rc 77); make space, then relaunch (the pass resumes per shard)"; exit 1;;
  *) say "a worker failed (not a per-shard failure); resume by relaunching"; exit 1;;
esac

# -------------------------------------------------------------------------------------------------- 4 final sweep
say "=== 4 final sweep on GPU 0 ==="
rc=0; gpu 0 run --out "$STORE" "${ROOTS[@]}" --shard-range 0: --batch "$B0" --graph-workers "$W0" --tag sweep \
  --threads 8 --rss-cap-gb 16 || rc=$?
[ "$rc" = "0" ] || { say "STOP: the sweep ended rc=$rc (75 = shards still failing: $STORE/gates/failed_*.json; 76 = a shard is claimed by a live process; 77 = disk low); the words are NOT scored"; exit 1; }

# ------------------------------------------------------------------------------------ 5 words: the final automatic stage
say "=== 5 words (final automatic stage) on GPU 0 ==="
rc=0; gpu 0 words --out "$STORE" "${ROOTS[@]}" --threads 8 --rss-cap-gb 16 || rc=$?
[ "$rc" = "0" ] || { say "STOP: the word stage ended rc=$rc (77 = disk low on the words drive); relaunch resumes per shard"; exit 1; }

# ----------------------------------------------------------------------------------------------------------- 6 verify
say "=== 6 verify (every family file's sha1; ~1-2 h) ==="
rc=0; CUDA_VISIBLE_DEVICES= nice -n 10 "$PY" "$SCRIPT" verify --out "$STORE" "${ROOTS[@]}" --threads 8 2>&1 | tee -a "$LOG" || rc=${PIPESTATUS[0]}
say "DONE (verify rc=$rc; 3 = RESCORE NEEDED, 4 = structure error)"
exit "$rc"
