#!/usr/bin/bash
# Element-atlas lane (registration config/element_atlas_registration.yaml;
# design v2/ELEMENT_ATLAS_WORKFLOW.md; code graph_pipeline/element_atlas/).
# lint gate -> battery (sha-pinned marker; ea04+ REFUSE without it) ->
# run_atlas.py ea00..ea06 (checkpointed per step; re-runnable).
# CPU-only. RAM: ea02 holds the 7B SAE code CSR (~8.5G) + the selected-row
# slice + n_cells x 32768 x 3 float32 fields (~16G) -> need 48G; launched
# ONLY through the memory-gated queue:
#   systemd-run --user -p ManagedOOMPreference=avoid --unit element-atlas \
#     /home/jubooz/landscape_signatures/scripts/one_off/_gated_run.sh 48 element-atlas \
#     /home/jubooz/landscape_signatures/scripts/one_off/_run_element_atlas.sh
# Verdict steps (ea04+) also refuse while the registration is DRAFT unless
# ATLAS_ALLOW_DRAFT=1 (dry run — outputs are not deliverables).
set -u
R=/home/jubooz/landscape_signatures
EA=$R/graph_pipeline/element_atlas
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
PYFLAKES=/home/jubooz/anaconda3/envs/dinotxt/bin/pyflakes
L=$R/v2_data/logs/element_atlas.log
say() { echo "[element-atlas $(date '+%m-%d %H:%M:%S')] $*" >> "$L"; }
say "=== start: lint -> battery -> run_atlas (${ATLAS_ARGS:-all steps}) ==="
( cd "$EA" && "$PYFLAKES" ea_common.py ea00_registry.py ea01_elements.py ea02_fields.py \
    ea03_units.py ea04_membership.py ea05_language.py ea06_synthesis.py ea_battery.py run_atlas.py ) >> "$L" 2>&1
[ $? -ne 0 ] && { say "LINT FAILED"; exit 2; }
say "lint OK"
( cd "$EA" && env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} \
    nice "$PY" ea_battery.py >> "$L" 2>&1 )
[ $? -ne 0 ] && { say "BATTERY FAILED — atlas not run"; exit 3; }
say "battery PASS"
DRAFT=""
[ "${ATLAS_ALLOW_DRAFT:-0}" = "1" ] && DRAFT="--allow-draft"
( cd "$EA" && env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} \
    nice "$PY" run_atlas.py $DRAFT ${ATLAS_ARGS:-} >> "$L" 2>&1 )
rc=$?
[ $rc -ne 0 ] && { say "RUN_ATLAS FAILED rc=$rc (resume: run_atlas.py --start <step>)"; exit 4; }
say "ELEMENT ATLAS DONE — graph_pipeline/outputs_v2_7b/element_atlas/atlas_report.md"
exit 0
