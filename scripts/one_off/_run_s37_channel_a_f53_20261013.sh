#!/usr/bin/env bash
# AUD F53 recompute of s37 channel A (Claude, 2026-10-13; user: "yes record and recompute"). The 09-19 run averaged the int8
# region-axis codes without their per-(frame, cell) scale (s37 :538), so the 510 axis-pole term tables are wrong; the atom
# tables never read that store. Same stage, environment and dictionary as the 09-19 run (_run_s37_region_terms.sh; log
# 09-19 09:04: primary config tag 'conv', GPU channel A, n_perm 100, min_frames 30), with the fixed module:
#   1. copy the 09-19 channel-A + agreement outputs to region_terms/_superseded_F53_20261013/ (for the comparison)
#   2. battery + channel-a on the 4090 (via _gpu_slot.sh card 1)   3. agree (CPU; restamps REGION_TERMS_DONE with the new sha)
#   4. before/after comparison (s37_f53_compare_20261013.py -> region_terms/f53_comparison.json)
# Channel B is not rerun: its poles use the fp32 fit-sample scores (lattice8/<variant>/fit_scores.npy).
set -u
R=/home/jubooz/landscape_signatures; cd $R/graph_pipeline
PY=/home/jubooz/anaconda3/envs/dinotxt/bin/python; LOG=$R/v2_data/logs/s37_region_terms_f53_20261013.log; RC=$R/v2_data/logs/s37_region_terms_f53_20261013.RC
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True S36_TAG=conv
say(){ echo "[s37-f53 $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
fail(){ say "ABORT: $1"; echo "$2" > "$RC"; exit "$2"; }
rm -f "$RC"
T=outputs_v2_vitl/region_terms; OLD=$T/_superseded_F53_20261013
if [ ! -f $OLD/COPIED ]; then
  mkdir -p $OLD && cp -p $T/{atom_terms_channel_a.parquet,axis_pole_terms_channel_a.parquet,term_localization_channel_a.json,channel_a_meta.json,atom_terms_agreement.parquet,agreement_summary.json,REGION_TERMS_DONE.marker} $OLD/ \
    && date -Is > $OLD/COPIED || fail "copy of the 09-19 outputs" 2
fi
say "=== battery + channel-a on card 1 (S36_TAG=$S36_TAG, module sha $(sha1sum s37_region_terms.py | cut -c1-12)) ==="
bash $R/scripts/one_off/_gpu_slot.sh 1 s37-f53 bash -c "$PY s37_region_terms.py battery >>$LOG 2>&1 && $PY s37_region_terms.py channel-a >>$LOG 2>&1" || fail "battery/channel-a" 3
say "=== agree ==="; CUDA_VISIBLE_DEVICES= $PY s37_region_terms.py agree >>"$LOG" 2>&1 || fail agree 4
say "=== comparison ==="; CUDA_VISIBLE_DEVICES= $PY $R/scripts/one_off/s37_f53_compare_20261013.py >>"$LOG" 2>&1 || fail comparison 5
say "=== ALL DONE ==="; echo 0 > "$RC"
