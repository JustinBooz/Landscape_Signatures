#!/usr/bin/env bash
# Biel field fit on the RTX 4090 through the memory gate. Usage: _run_fit_4090_20261014.sh <variant> [extra biel_field.py fit args...]
# Bounded engineering fit (handoff 2026-10-14): add --max-train-rows N --val-limit M --epochs E. Production (NOT launched by the handoff): no bounds.
# A rerun with the same arguments resumes from latest.pt; SIGTERM / SIGUSR1 checkpoint and exit 75.
R=/home/jubooz/landscape_signatures; V=${1:?variant}; shift
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${CARD:-1} CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore
cd $R && exec bash scripts/one_off/_gated_run.sh 24 biel-field-fit-$V /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -u scripts/biel_field/biel_field.py fit --variant $V --device cuda --workers 6 --depth 8 "$@"
