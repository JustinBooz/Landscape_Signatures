#!/bin/bash
export PYTHONPATH=/home/jubooz/landscape_signatures/tools/sonata:/home/jubooz/landscape_signatures/tools/Concerto:/home/jubooz/landscape_signatures/tools/Utonia
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=6
PY=/home/jubooz/anaconda3/envs/spatial3d/bin/python
cd /home/jubooz/landscape_signatures/v2/spatial
$PY encode_scenes.py --encoder utonia --cycle 2024 --radius 100 --scales 0.2 --limit 12 --tag _amptest --amp 2>&1 | /usr/bin/grep -E 'wrote|OOM'
mv -f embed/utonia_c2024_r100_s0.2_amptest_amp.npz embed/tests/ 2>/dev/null
$PY - <<'PYEOF'
import numpy as np, json
a=np.load('embed/tests/utonia_c2024_r100_s0.2_amptest.npz'); b=np.load('embed/tests/utonia_c2024_r100_s0.2_amptest_amp.npz')
ma=json.loads(str(a['meta'])); mb=json.loads(str(b['meta']))
common=np.intersect1d(a['scene_id'], b['scene_id']); ia={s:i for i,s in enumerate(a['scene_id'])}; ib={s:i for i,s in enumerate(b['scene_id'])}
A=a['upcast'][[ia[s] for s in common]]; B=b['upcast'][[ib[s] for s in common]]
cos=(A*B).sum(1)/np.linalg.norm(A,axis=1)/np.linalg.norm(B,axis=1); rel=np.linalg.norm(A-B,axis=1)/np.linalg.norm(A,axis=1)
print(f'AMP fp32: {ma["n_scenes"]} ok/{ma["n_failed"]} OOM, {ma["max_mem_gb"]:.1f} GB, {ma["enc_s_median"]:.2f} s | bf16: {mb["n_scenes"]} ok/{mb["n_failed"]} OOM, {mb["max_mem_gb"]:.1f} GB, {mb["enc_s_median"]:.2f} s')
print(f'AMP fp32 vs bf16, {len(common)} scenes: cosine min {cos.min():.5f} median {np.median(cos):.5f}; rel L2 median {np.median(rel):.4f} max {rel.max():.4f}')
D=np.linalg.norm(A[:,None]-A[None],axis=2); print(f'AMP scale: median scene-to-scene rel distance {np.median(D[np.triu_indices(len(A),1)])/np.median(np.linalg.norm(A,axis=1)):.3f}')
PYEOF
$PY spike_analysis.py 2>&1 | /usr/bin/grep -v Warning > spike_analysis.log
echo ALL_DONE
