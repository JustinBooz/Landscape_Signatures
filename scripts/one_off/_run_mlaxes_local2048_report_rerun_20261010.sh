#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
export PYTHONPATH=$PWD/graph_pipeline
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 SETTLE_S=5
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 NUMEXPR_NUM_THREADS=16 MLAXES_THREADS=16
export GEO_LARGE_LOCAL=1
export GEO_LARGE_RESULT_ROOTS=/media/jubooz/Data_1/cloud_axis_structure_20261006/cloud_recovery_h4wyfp8p2yx8dn/fine_20261006:/media/jubooz/Data_1/cloud_axis_structure_20261005
export MLAXES_GEO_HOURS=48
export MLAXES_TRANCHE_JOINT=none
export MLAXES_GEO_STORAGE_RESERVE_GIB=20   # release bulk redirected to DISK_1/Data_1 (17:13); EXTERNAL_1 holds only records
export MLAXES_TWO_COMPONENT=1
export MLAXES_CALIBRATE_PRIMARY_ONLY=1
export MLAXES_DEFER_PLACE_CALIBRATION=1
export MLAXES_ROOT_CAP_GB=600            # out-cap accounting follows symlinks (~250 GB apparent, 48 GB real); free-space reserve + watchers protect the disk   # user 21:10 'Ok defer it': place-error envelopes in the addendum   # user 2026-10-07 20:33: 'finish the primary. I need that as a minimum deliverable. queue the rest to start after it finishes'          # two-component release instrument (user 16:32); adapter mlaxes_local2048_two_component_20261007.py          # bounded analysis of available candidates (user 15:58); joint trials deferred
unset MLAXES_GEO_CLOUD_CONFIG
# 2026-10-10 (Claude): report rerun only, same environment as supervisor v9 (lines above copied verbatim). The v9 local_extensions
# rerun stopped after two CUDA faults on card 0 (12:49, 14:42) and its watchdog's one relaunch; it is held, state intact
# (release/local/9cccd25cb955-7777ac27c7e4ac28: converged local rank-1 fit, global rank-1 control at pass 4, 1.9 h of the 12 h
# tranche used), pending the user's decision on its cost. The report records local_extensions as it stands (receipt moved aside).
"$PY" -m explanatory_axes.multilevel.certify_release --verify
echo "[$(date -Iseconds)] START report (rerun; local_extensions held)"
bash scripts/one_off/_gated_run.sh 64 "mlaxes-local2048-report" "$PY" -u scripts/one_off/mlaxes_local2048_stage_t24_20261007.py report
echo "[$(date -Iseconds)] COMPLETE report (rerun)"
