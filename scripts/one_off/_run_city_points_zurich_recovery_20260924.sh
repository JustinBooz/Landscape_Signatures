#!/usr/bin/env bash
set -euo pipefail
R=/home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
cd "$R"
for unit in iso-geom-iso-after-f3-20260924.service f3-landscape-recovery-20260924.service f3-landscape-consumers-recovery-20260924.service; do
  while :; do
    state=$(systemctl --user show "$unit" -p ActiveState --value)
    case "$state" in active|activating|deactivating) sleep 30;; *) break;; esac
  done
done
test "$(systemctl --user show f3-landscape-recovery-20260924.service -p Result --value)" = success
test "$(systemctl --user show f3-landscape-consumers-recovery-20260924.service -p Result --value)" = success
for unit in f3-landscape-post-20260924.service f3-landscape-corpus-20260924.service f3-landscape-photos-20260924.service f3-landscape-coverage-20260924.service f3-landscape-external-caption-20260924.service; do
  while :; do
    state=$(systemctl --user show "$unit" -p ActiveState --value)
    case "$state" in active|activating|deactivating) sleep 30;; *) break;; esac
  done
done
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 SETTLE_S=30
exec "$R/scripts/one_off/_gated_run.sh" 70 city-zurich-points-recovery \
  nice -n 5 env CUDA_VISIBLE_DEVICES= "$PY" scripts/one_off/city_regions_points.py \
  --cities Zürich --workers 1 --null 10
