#!/usr/bin/env bash
# Bounded real-row check of the r3 release verification (review R4-2), CPU only, niced: inputs, ladder, atoms, three capped core fits and an
# 8,000-row evaluation of capture_fold:0 under the r3 code; then the artefact verifier on the real folder (bounded mode) and on scratch
# copies whose rows.npz / atoms.npz were altered (each must be refused). No card is used.
set -u
R=/home/jubooz/landscape_signatures; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; G=$R/v2_data/biel_field_multiscale_20261019_r3; B=$G/bounded; REC=$B/recipe_bounded.json
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= PYTHONWARNINGS=ignore; cd $R
cpu(){ echo "== [cpu] $* $(date '+%T')"; /usr/bin/time -f "   wall %e s, max rss %M kB" $PY -u scripts/biel_field_ms_r3/biel_field_ms_r3.py "$@" --recipe $REC --out $B --device cpu; echo "   rc=$?"; }
cpu inputs; cpu ladder; cpu atoms --protocol capture_fold:0
for v in blind multires neighbour; do cpu fit --protocol capture_fold:0 --variant $v --epochs 2; done
cpu evaluate --protocol capture_fold:0 --rows 8000
echo "== verify (real folder, bounded mode) $(date '+%T')"; $PY scripts/biel_field_ms_r3/biel_field_ms_r3.py verify --lane A --recipe $REC --out $B --bounded-ok; echo "   rc=$?"
$PY -u scripts/biel_field_ms_r3/release_mutation_check_r3.py
echo "== all done $(date '+%T')"
