#!/usr/bin/env bash
# Final bounded checks of the repair generation r2, one code identity throughout (engineering; capped fits are timings, not converged fits):
#   CPU: inputs, ladder (bounded 2,000 / 300)
#   GPU (IDLE 5090 only): atoms, five capped fits and an 8,000-row evaluation for capture_fold:0 and campaign_fold:0 (the full-row timing
#   evaluation runs separately on CPU: _timing_cpu_r2.sh).
# Guards (campaign 2 keeps priority): the campaign's own 5090 card lock taken non-blocking; refusal if any compute process is on the card,
# once the campaign's prod_aligned cache exists, or after CUTOFF; every stage gets --deadline-unix CUTOFF, so fits stop at a checkpoint and
# evaluations before a new part (exit 3, resumable). RuntimeMaxSec on the unit bounds everything else.
set -u
R=/home/jubooz/landscape_signatures; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; B=$R/v2_data/biel_field_multiscale_20261018_r2/bounded; F=$R/v2_data/biel_field_multiscale_20261018_r2/bounded_fullrow_timing
REC=$B/recipe_bounded.json; CAMP=$R/v2_data/biel_field_campaign2_20261016; CUTOFF=${CUTOFF:?unix time}
U5090=GPU-61309012-c7a0-80d7-a6cf-9e2fdc232bef; export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONWARNINGS=ignore
cd $R
cpu(){ echo "== [cpu] $* $(date '+%T')"; CUDA_VISIBLE_DEVICES= /usr/bin/time -f "   wall %e s, max rss %M kB" $PY -u scripts/biel_field_ms_r2/biel_field_ms_r2.py "$@" --recipe $REC --device cpu; echo "   rc=$?"; }
cpu inputs --out $B; cpu ladder --out $B
exec 8>"$R/v2_data/.biel_field_gpu_${U5090}.lock"; flock -n 8 || { echo "5090 lock held: refused"; exit 2; }
guard(){ [ "$(date +%s)" -lt "$CUTOFF" ] || { echo "cutoff reached"; return 1; }; [ -e $CAMP/cache/prod_aligned/manifest.json ] && { echo "campaign prod_aligned cache exists: the 5090 is the campaign's"; return 1; }
         nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | /usr/bin/grep -q "$U5090" && { echo "5090 busy"; return 1; }; return 0; }
gpu(){ guard || exit 3; echo "== [gpu] $* $(date '+%T')"; CUDA_VISIBLE_DEVICES=$U5090 /usr/bin/time -f "   wall %e s, max rss %M kB" $PY -u scripts/biel_field_ms_r2/biel_field_ms_r2.py "$@" --recipe $REC --device cuda --deadline-unix $CUTOFF; rc=$?; echo "   rc=$rc"; [ $rc = 3 ] && exit 3; return 0; }
for p in capture_fold:0 campaign_fold:0; do
  gpu atoms --protocol $p --out $B
  for v in blind multires neighbour neighbour_reassigned neighbour_nbr; do gpu fit --protocol $p --variant $v --epochs 2 --out $B; done
  gpu evaluate --protocol $p --rows 8000 --out $B
done
echo "== gpu part done $(date +%T)"
# query routes with the final code (CPU): export of the capture_fold:0 capped fits + deterministic examples
cpu export --protocol capture_fold:0 --variant multires --export-name capture_fold_0__multires --out $B; cpu examples --export-name capture_fold_0__multires --out $B
echo "== all done $(date '+%T')"
