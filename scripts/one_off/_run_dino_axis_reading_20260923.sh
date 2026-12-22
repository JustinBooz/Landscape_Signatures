#!/usr/bin/env bash
# Continue the authorized primary run, preserving the certified default ranks.
set -euo pipefail
cd /home/jubooz/landscape_signatures
exec 8>v2_data/.dino_axis_reading_20260923.lock
flock -n 8
unit=dino-axis-geometry-20260923.service
out=/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_7b/explanatory_axes_20260923
while true; do
  # Successful transient units can unload; the atomic fit receipt survives.
  [ -s "$out/fit.done.json" ] && break
  state=$(systemctl --user show "$unit" -p ActiveState --value)
  case "$state" in
    active|activating|deactivating) sleep 30;;
    inactive)
      [ "$(systemctl --user show "$unit" -p Result --value)" = success ] || exit 1
      [ "$(systemctl --user show "$unit" -p ExecMainStatus --value)" = 0 ] || exit 1
      break;;
    *) echo "Geometry unit failed or unavailable: $state" >&2; exit 1;;
  esac
done
[ -s "$out/fit.done.json" ] || { echo 'Geometry receipt absent' >&2; exit 1; }
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1
bash scripts/one_off/_gated_run.sh 20 dino-axis-caption-freeze \
  nice -n 5 /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python \
  scripts/one_off/prepare_dino_axis_caption_cache.py --out "$out/caption_source"
bash scripts/one_off/_run_dino_explanatory_axes.sh snapshot --cache "$out/caption_source/caption_terms_cache.parquet"
bash scripts/one_off/_run_dino_explanatory_axes.sh semantic
bash scripts/one_off/_run_dino_explanatory_axes.sh scales --rank 64
for peer in aim_v2 vjepa2_v2 vitl_v2; do
  bash scripts/one_off/_run_dino_explanatory_axes.sh peer --peer "$peer" --rank 64
done
echo 'Primary DINO axis run complete: four pole frames, K64 geographic decomposition and three peer panels.'
