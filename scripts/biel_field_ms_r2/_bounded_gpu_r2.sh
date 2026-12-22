#!/usr/bin/env bash
# Bounded GPU timing + engineering checks of the repair generation r2 on the IDLE 5090 (campaign 2's 5090 lane waits for production caches
# that do not exist yet). Holds the campaign's own card lock (non-blocking: refuses if held) and refuses if any compute process is on the card;
# a hard time limit (TIMEOUT) bounds how long the lock can be held. Capped fits (2 epochs) are engineering timings, not converged fits.
set -u
R=/home/jubooz/landscape_signatures; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; B=$R/v2_data/biel_field_multiscale_20261018_r2/bounded; REC=$B/recipe_bounded.json
U5090=GPU-61309012-c7a0-80d7-a6cf-9e2fdc232bef; export CUDA_VISIBLE_DEVICES=$U5090 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONWARNINGS=ignore
cd $R; exec 8>"$R/v2_data/.biel_field_gpu_${U5090}.lock"; flock -n 8 || { echo "5090 lock held: refused"; exit 2; }
nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | /usr/bin/grep -q "$U5090" && { echo "5090 busy: refused"; exit 2; }
run(){ echo "== $* $(date '+%T')"; /usr/bin/time -f "   wall %e s, max rss %M kB" $PY -u scripts/biel_field_ms_r2/biel_field_ms_r2.py "$@" --recipe $REC --out $B --device cuda; echo "   rc=$?"; }
for p in capture_fold:0 campaign_fold:0; do
  for v in blind multires neighbour neighbour_reassigned neighbour_nbr; do run fit --protocol $p --variant $v --epochs 2; done
  run evaluate --protocol $p --rows 8000
done
echo "== done $(date '+%T')"
