#!/usr/bin/env bash
# _run_vitl_fourth_backbone.sh — ViT-L (dinov3_vitl16 CLS) as the FOURTH backbone
# through the existing apparatus (user ruling 2026-09-06 ~21:30, DECISIONS §5).
# Strict-sequential, artifact-gated, resumable (every stage skips on its artefact).
#
#   [0] build variant        (CPU)  scripts/one_off/build_vitl_variant.py
#   [1] dictionary, seed 0   (GPU)  interrogation.sae fit  m32768 k64, 20 epochs, matryoshka, codes
#   [2] seeds 1, 2           (GPU)  5 epochs each, no codes (as the trio)
#   [3] feature stats        (CPU)  interrogation.sae score
#   [4] battery + match      (CPU)  7b_v2 x vitl_v2 (Amendment 5 instrument, n_perm 500)
#   [5] variety field + zones      field(GPU) rotation splithalf(GPU) [certify] transitions(GPU)
#                                  appearance(GPU) [segment-certify] segment [certify-zones] zones
#   [6] zone partner record  (CPU)  graph_pipeline/s41_zone_partner_vitl.py
#   [7] marker outputs_v2_vitl/FOURTH_BACKBONE_DONE.marker
# GPU stages take a card with >= 20 GB free and no other compute app (both cards
# are shared with the refit, the screener and the caption pass — first come).
# Launch: systemd-run --user --unit=vitl-fourth -p ManagedOOMPreference=avoid \
#   --working-directory=/home/jubooz/landscape_signatures \
#   /usr/bin/bash scripts/one_off/_gated_run.sh 45 vitl-fourth /usr/bin/bash scripts/one_off/_run_vitl_fourth_backbone.sh
set -u
REPO=/home/jubooz/landscape_signatures; GP=$REPO/graph_pipeline; cd "$GP" || exit 1
export LANDSCAPE_VARIANT=vitl_v2 REDUCTION_TAG=native1024 PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
OUT=$GP/outputs_v2_vitl; VF=$OUT/variety_field/native1024; IN=$OUT/interrogation
LOG=$REPO/v2_data/logs/vitl_fourth_backbone.log; mkdir -p "$REPO/v2_data/logs" "$IN"
say(){ echo "[vitl-4th $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
WEBHOOK_URL=$(/usr/bin/grep -E '^WEBHOOK_URL=' "$REPO/.env" 2>/dev/null | head -1 | cut -d= -f2- | tr -d '"' | tr -d "'")
post(){ [ -n "${WEBHOOK_URL:-}" ] || return 0; local p; p=$(python3 -c 'import json,sys;print(json.dumps({"text":sys.argv[1]}))' "$1"); curl -s -m 12 -X POST -H 'Content-type: application/json' -d "$p" "$WEBHOOK_URL" >/dev/null 2>&1; return 0; }
die(){ say "FATAL: $1"; post ":x: vitl-fourth ABORTED: $1"; exit 1; }
[ -f "$OUT/FOURTH_BACKBONE_DONE.marker" ] && { say "already DONE"; exit 0; }
say "=== ViT-L fourth backbone (PID $$) ==="

gpu_free(){ local g=$1 need=$2 f apps bus
  f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$g" | tr -d ' ')
  bus=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i "$g" | tr -d ' ')
  apps=$(nvidia-smi --query-compute-apps=gpu_bus_id,process_name --format=csv,noheader 2>/dev/null | /usr/bin/grep -vi gnome-remote-desktop | /usr/bin/grep -c "$bus")
  [ "${f:-0}" -ge "$need" ] && [ "${apps:-1}" -eq 0 ]; }
# a GPU stage also needs host RAM (the streaming fit pages a 34 GB memmap; other lanes' link/null stages
# hold up to ~115 GB): require RAM_NEED_G available on two consecutive checks before taking a card
RAM_NEED_G=${RAM_NEED_G:-40}
wait_gpu(){ local need=$1 w=0 ok=0 a
  while true; do
    a=$(free -g | awk '/^Mem:/{print $7}')
    if [ "${a:-0}" -ge "$RAM_NEED_G" ]; then ok=$((ok+1)); else ok=0; fi
    if [ $ok -ge 2 ]; then for g in 0 1; do gpu_free "$g" "$need" && { echo "$g"; return 0; }; done; fi
    [ $((w % 1800)) -eq 0 ] && echo "[vitl-4th $(date '+%m-%d %H:%M:%S')]   waiting for a card with >= ${need} MiB free and no compute app, and >= ${RAM_NEED_G} G RAM available (now ${a} G) (${w}s)" >> "$LOG"   # log only: stdout is the captured GPU id
    sleep 60; w=$((w + 60)); done; }
# run a GPU python stage with up to 3 attempts, re-picking the emptiest card each time
gpu_stage(){ local name=$1; shift; local rc=1
  for attempt in 1 2 3; do G=$(wait_gpu 20000); say "[$name] attempt $attempt on GPU $G"
    ( env CUDA_VISIBLE_DEVICES=$G "$@" ) >> "$LOG" 2>&1; rc=$?; [ $rc -eq 0 ] && return 0
    say "[$name] rc=$rc (attempt $attempt)"; sleep 120; done; return $rc; }
cpu_stage(){ local name=$1; shift; say "[$name] start"; ( env CUDA_VISIBLE_DEVICES= nice -n 10 "$@" ) >> "$LOG" 2>&1; local rc=$?; say "[$name] rc=$rc"; return $rc; }

# ---- [0] build ----
if [ -f "$OUT/V2_ALIGNMENT_ATTESTED.marker" ] && python3 -c 'import json,sys;sys.exit(0 if json.load(open(sys.argv[1])).get("complete") else 1)' "$OUT/embeddings_normed_shape.json" 2>/dev/null; then say "[0] variant present — skip"; else
  cpu_stage build "$PY" "$REPO/scripts/one_off/build_vitl_variant.py" || die "build variant"
fi
# ---- [1] dictionary seed 0 (streaming fit; resumes from its ckpt) ----
STEM=sae_native1024_m32768_k64
if [ -s "$IN/${STEM}_summary.json" ] && [ -s "$IN/${STEM}_codes.npz" ]; then say "[1] dictionary present — skip"; else
  gpu_stage fit-s0 "$PY" -m interrogation.sae fit --variant vitl_v2 --tag native1024 --dict-size 32768 --k 64 --epochs 20 --matryoshka --seed 0 --device cuda || die "dictionary fit seed 0"
  post ":books: vitl_v2 dictionary fitted (m32768 k64, 20 epochs) — codes written"
fi
# ---- [2] seeds 1, 2 ----
for sd in 1 2; do
  if [ -s "$IN/${STEM}_seed${sd}_summary.json" ]; then say "[2] seed $sd present — skip"; continue; fi
  gpu_stage fit-s$sd "$PY" -m interrogation.sae fit --variant vitl_v2 --tag native1024 --dict-size 32768 --k 64 --epochs 5 --matryoshka --seed $sd --no-codes --device cuda || die "dictionary fit seed $sd"
done
# ---- [3] feature stats ----
if [ -s "$IN/${STEM}_feature_stats.parquet" ]; then say "[3] feature stats present — skip"; else
  cpu_stage score "$PY" -m interrogation.sae score --variant vitl_v2 --tag native1024 --dict-size 32768 --k 64 || die "score"
fi
# ---- [4] battery + match 7b_v2 x vitl_v2 (anchor 7B; outputs under outputs_v2_7b/interrogation) ----
MJ=$GP/outputs_v2_7b/interrogation/sae_crossmodel_match_7b_v2_vitl_v2.json
if [ -s "$MJ" ] && [ -s "${MJ%.json}_evidence.npz" ]; then say "[4] match present — skip"; else
  cpu_stage battery env OMP_NUM_THREADS=4 SAE_NULL_JOBS=4 "$PY" -m interrogation.sae battery --device cpu || die "SAE battery"
  cpu_stage match env SAE_NULL_JOBS=2 OMP_NUM_THREADS=4 "$PY" -m interrogation.sae match --variants 7b_v2,vitl_v2 --dict-size 32768 --k 64 --n-perm 500 || die "match 7b_v2 x vitl_v2"
  [ -s "$MJ" ] || die "match wrote no summary at $MJ"
  post ":link: 7B x ViT-L cross-model atom match done"
fi
# ---- [5] variety field + zones ----
mkdir -p "$VF"
[ -s "$VF/variety_field_sites.parquet" ] && say "[5] field present — skip" || gpu_stage field "$PY" s27_dimension_regions.py --stage field || die "field"
[ -s "$VF/variety_field_rotation.parquet" ] && say "[5] rotation present — skip" || cpu_stage rotation "$PY" s27_dimension_regions.py --stage rotation || die "rotation"
[ -s "$VF/variety_field_splithalf.parquet" ] && say "[5] splithalf present — skip" || gpu_stage splithalf "$PY" s27_dimension_regions.py --stage splithalf || die "splithalf"
if ! env LANDSCAPE_VARIANT=7b_v2 REDUCTION_TAG=native4096 "$PY" - <<'EOF' >> "$LOG" 2>&1
import json, sys, os; sys.path.insert(0, "/home/jubooz/landscape_signatures/graph_pipeline")
import config, s27_dimension_regions as D
m = os.path.join(config.BASE_DIR, "DIMREGION_TRANSITIONS_CERTIFIED.marker")
ok = os.path.exists(m) and json.load(open(m)).get("code_sha1") == D._code_sha1()
print("[vitl-4th] transitions marker valid:", ok); sys.exit(0 if ok else 1)
EOF
then gpu_stage certify-transitions "$PY" s27_dimension_regions.py --stage certify || die "transitions certify"; fi
[ -s "$VF/variety_field_transitions.parquet" ] && say "[5] transitions present — skip" || gpu_stage transitions "$PY" s27_dimension_regions.py --stage transitions || die "transitions"
[ -s "$VF/variety_field_appearance.parquet" ] && say "[5] appearance present — skip" || gpu_stage appearance "$PY" s27_dimension_regions.py --stage appearance || die "appearance"
# segmenter certification is code-sha pinned; re-certify when stale (synthetic, CPU)
if ! env LANDSCAPE_VARIANT=7b_v2 REDUCTION_TAG=native4096 "$PY" - <<'EOF' >> "$LOG" 2>&1
import json, sys; sys.path.insert(0, "/home/jubooz/landscape_signatures/graph_pipeline")
import s27_segment as S
ok = json.load(open(S.MARKER)).get("code_sha1") == S._code_sha1()
print("[vitl-4th] segment marker valid:", ok); sys.exit(0 if ok else 1)
EOF
then cpu_stage segment-certify "$PY" s27_segment.py --stage certify || die "segment certify"; fi
[ -s "$VF/dimregions_assignment.parquet" ] && say "[5] segment present — skip" || cpu_stage segment "$PY" s27_segment.py --stage segment || die "segment"
if ! env LANDSCAPE_VARIANT=7b_v2 REDUCTION_TAG=native4096 "$PY" - <<'EOF' >> "$LOG" 2>&1
import json, sys; sys.path.insert(0, "/home/jubooz/landscape_signatures/graph_pipeline")
import s27_segment as S
ok = json.load(open(S.ZONES_MARKER)).get("code_sha1") == S._code_sha1()
print("[vitl-4th] zones marker valid:", ok); sys.exit(0 if ok else 1)
EOF
then cpu_stage certify-zones "$PY" s27_segment.py --stage certify-zones || die "zones certify"; fi
[ -s "$VF/dimzones_assignment.parquet" ] && say "[5] zones present — skip" || cpu_stage zones "$PY" s27_segment.py --stage zones || die "zones"
# ---- [6] zone partner record (fourth partner cut; K-sweep table; badge extension) ----
if [ -s "$VF/zone_partner_vs_7b.json" ]; then say "[6] partner record present — skip"; else
  cpu_stage partner "$PY" s41_zone_partner_vitl.py --variant vitl_v2 || die "zone partner record"
fi
touch "$OUT/FOURTH_BACKBONE_DONE.marker"
say "DONE — dictionary + match + variety field + zones + partner record for vitl_v2"
post ":white_check_mark: ViT-L fourth backbone DONE (dictionary, 7B match, zones, partner record)"
