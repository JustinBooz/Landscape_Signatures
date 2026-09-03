#!/usr/bin/bash
# s36/s37 plumbing dry-run on the PARTIAL_DRYRUN gather — CPU; labelled outputs, deleted after.
set -u
cd /home/jubooz/landscape_signatures/graph_pipeline
PY=/home/jubooz/anaconda3/envs/dinotxt/bin/python
export S36_ALLOW_PARTIAL=1 S37_ALLOW_PARTIAL=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 SAE_NULL_JOBS=4
L=../v2_data/logs/s36_dryrun.log
{
$PY s36_region_sae.py link --n-perm 20
$PY s37_region_terms.py vocab
$PY s37_region_terms.py channel-a --n-perm 20 --min-frames 5 --max-loc-atoms 50
echo "=== DRYRUN DONE rc=$? ==="
} >> "$L" 2>&1
