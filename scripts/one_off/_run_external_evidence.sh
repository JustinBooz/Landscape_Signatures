#!/usr/bin/env bash
# External-evidence tests (v2/external_evidence_registration_20260927.md): per layer assign -> tests -> render; then index.
set -uo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 CUDA_VISIBLE_DEVICES="" SETTLE_S=30
exec >> v2_data/logs/external_evidence.log 2>&1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
O=graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/external_evidence
echo "external evidence start $(date -Is)"
$PY scripts/one_off/external_evidence_tests.py battery || exit 1
for L in stl_types stl_naturraum biogeo_6 biogeo_12 opal_main opal_sub agroscope_agri fribourg_types klek_be zug_poly zug_map; do
  [[ -s $O/$L/assign.json ]] || bash scripts/one_off/_gated_run.sh 20 ee-assign-$L "$PY" scripts/one_off/external_evidence_tests.py assign --layer $L || { echo "assign FAILED $L $(date -Is)"; continue; }
  [[ -s $O/$L/tests.json ]] || bash scripts/one_off/_gated_run.sh 20 ee-tests-$L "$PY" scripts/one_off/external_evidence_tests.py tests --layer $L || { echo "tests FAILED $L $(date -Is)"; continue; }
  [[ -s $O/$L/render_complete.json ]] || "$PY" scripts/one_off/external_evidence_tests.py render --layer $L || echo "render FAILED $L $(date -Is)"
  "$PY" scripts/one_off/external_evidence_tests.py index
  echo "layer $L done $(date -Is)"
done
"$PY" scripts/one_off/external_evidence_tests.py index
echo "external evidence layers complete $(date -Is)"
