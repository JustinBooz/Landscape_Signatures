#!/usr/bin/env bash
# Serial CPU queue of the parked review items (user 2026-09-17 13:05 "queue all of the cpu work"). One unit, items in
# order, each skip-if-done, each writing to its own root; nothing here touches a running lane or a certified module.
# Never edit while running. Items needing the cooled dictionary wait for the COOLED markers inside their script.
set -u
REPO=/home/jubooz/landscape_signatures; cd "$REPO/graph_pipeline" || exit 1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; Q=$REPO/scripts/one_off/cpu_queue; LOG=$REPO/v2_data/logs/cpu_queue_2026-09-17.log
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1
say(){ echo "[cpu-queue $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
run(){ local name=$1 done_file=$2; shift 2
  if [ -e "$done_file" ]; then say "$name: done — skip"; return 0; fi
  say "=== $name ==="; nice -n 10 "$@" >>"$LOG" 2>&1; rc=$?; say "$name END rc=$rc"; return $rc; }
O7=outputs_v2_7b
run frequency-decile   "$O7/interrogation/crossmodel_match_by_frequency.md"          $PY $Q/cross_model_frequency_decile.py
run contributor        "$O7/content_regions/contributor_concentration.md"             $PY $Q/contributor_concentration.py
run persistence-sweep  "$O7/content_regions/persistence_sweep/sweep.md"                $PY $Q/persistence_bar_sweep.py
run pseudodrive        "$O7/content_regions_pseudodrive/lineage_split_half_sensitivity.md" $PY $Q/regions_pseudodrive_check.py
run stl-buffered       "$O7/content_regions/stl_check_buffer_sensitivity.json"         $PY $Q/stl_buffered_holdout.py
run cooled-reports     "outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv/seed_reproducibility_reports.md" $PY $Q/cooled_dictionary_reports.py
# s07l cross-representation geometry battery on the cross-family pairs (registered; ≈ 1 CPU-day per pair) — last
export CROSS_VARIANT_ALIGNMENT=$REPO/graph_pipeline/outputs_v2_7b/cross_variant_alignment.parquet
for pair in "aim_v2 native4096" "vjepa2_v2 native1664"; do set -- $pair
  run "s07l-7b-$1" "$O7/geometry_concordance_7b_v2-native4096_vs_$1-$2.json" $PY s07l_geometry_concordance.py --variant-a 7b_v2 --tag-a native4096 --variant-b $1 --tag-b $2
done
run "s07l-aim-vjepa2" "outputs_v2_aim/geometry_concordance_aim_v2-native4096_vs_vjepa2_v2-native1664.json" $PY s07l_geometry_concordance.py --variant-a aim_v2 --tag-a native4096 --variant-b vjepa2_v2 --tag-b native1664
say "=== QUEUE DONE ==="
