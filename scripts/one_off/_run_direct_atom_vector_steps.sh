#!/usr/bin/env bash
# Vector-space steps on the direct-token tag using the 2,048-d sketch as the ruled stand-in (DECISIONS 2026-09-26 05:03):
# 8 medoids, 9.5 FINCH, 10 UMAP, then the co-equal centroid (s07h) and soft-mixture (s09c) paradigms. Each independent.
set -uo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 MKL_NUM_THREADS=12 SETTLE_S=60
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
exec >> v2_data/logs/direct_atom_vector_steps.log 2>&1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
TAG=sketch2048_atomtoken_exact
OUT=graph_pipeline/outputs_v2_vitl_maskaware_regionmean_geometry
SRC=/media/jubooz/EXTERNAL_4/v2_direct_atom_sketch_w2048_reduced_20260926
while [[ ! -s $SRC/copy_done.txt ]]; do sleep 30; done
[[ -e $OUT/reduced_${TAG}.mmap ]] || ln -s $SRC/reduced_${TAG}.mmap $OUT/reduced_${TAG}.mmap
$PY - <<'PY'
import json,os,numpy as np,hashlib
OUT='graph_pipeline/outputs_v2_vitl_maskaware_regionmean_geometry';TAG='sketch2048_atomtoken_exact'
src=f'/media/jubooz/EXTERNAL_4/v2_direct_atom_sketch_w2048_reduced_20260926/reduced_{TAG}.mmap'
n=os.path.getsize(src)//(2048*2);assert n==15902406,n
m=np.memmap(src,dtype=np.float16,mode='r',shape=(n,2048))
a=np.asarray(m[:1000],np.float32);b=np.load('/media/jubooz/DISK_1/v2_direct_atom_spatial_sketch_w2048_20260925/sketch_f16.npy',mmap_mode='r')[:1000].astype(np.float32)
assert np.array_equal(a,b),'raw copy differs from the sketch'
json.dump(dict(shape=[n,2048],dtype='float16',source='2,048-width CountSketch of the exact token field (candidate proposer, audited); stand-in vector space by user ruling 2026-09-26 05:03; approximation of the exact kernel, not the exact geometry'),open(f'{OUT}/reduced_{TAG}_shape.json','w'),indent=2)
print('reduced vectors registered',n)
PY
export LANDSCAPE_VARIANT=vitl_maskaware_regionmean_v2 REDUCTION_TAG=$TAG REFERENCE_ONLY=1
cd graph_pipeline
for step in 8 10; do   # 9.5 FINCH skipped: it writes a >=130 GB float32 temp on the output filesystem (root, 31 GB free) — 2026-09-26 05:11 disk-full incident
  if bash ../scripts/one_off/_gated_run.sh 50 direct-atom-vec-$step "$PY" run_pipeline.py --only $step; then echo "step $step done $(date -Is)"; else echo "step $step FAILED rc=$? $(date -Is) (continues)"; fi
done
for mod in s07h_cross_paradigm s09c_soft_mixture; do
  if bash ../scripts/one_off/_gated_run.sh 50 direct-atom-$mod "$PY" -m $mod; then echo "$mod done $(date -Is)"; else echo "$mod FAILED rc=$? $(date -Is) (continues)"; fi
done
echo "vector steps chain done $(date -Is)"
