#!/usr/bin/env python3
"""Exact-graph scale sweep: cuGraph Leiden over a dense resolution ladder x seeds (registration
v2/exact_graph_scale_sweep_prereg_20260926.md). Runs in the rapids_umap env; drives the pipeline's
own GPU worker (leiden_parallel._run_multi_leiden) so labels and meta land where s07 reads them.
Each (resolution, seed) has its own checkpoint; a killed run resumes at the next missing pair.
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'graph_pipeline'))
os.environ.setdefault('LANDSCAPE_VARIANT','vitl_maskaware_regionmean_v2')
os.environ.setdefault('REDUCTION_TAG','sketch2048_atomtoken_exact')
os.environ.setdefault('REFERENCE_ONLY','1')
import config
import leiden_parallel as LP

RESOLUTIONS=[0.02,0.05,0.1,0.2,0.35,0.5,0.7,1.0,1.4,2.0,3.0,4.0,6.0]
SEEDS=[0,1,2]
TAG=os.environ['REDUCTION_TAG'];K=50;GT='snn_jaccard'
OUT=ROOT/'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/scale_sweep'

def main():
    assert LP.HAS_GPU,'run in the rapids_umap env (cuGraph)'
    OUT.mkdir(parents=True,exist_ok=True)
    graph_path=config.graph_path_tag(GT,K,TAG);assert os.path.exists(graph_path),graph_path
    runs=[(r,s) for r in RESOLUTIONS for s in SEEDS]
    # the CPU crash-retry partition at res 1.0 seed 0 already exists under the same name: keep it and
    # run the cuGraph comparison at res 1.0 under seed 100 (implementation sensitivity, prereg).
    runs=[(r,s) for r,s in runs if not (r==1.0 and s==0)]+[(1.0,100)]
    pending=[(r,s) for r,s in runs if not os.path.exists(config.leiden_labels_path_tag(TAG,K,GT,r,s))]
    print('scale sweep: runs',len(runs),'pending',len(pending),flush=True)
    t0=time.time()
    # One fresh process per run: a cuGraph CUDA fault (illegal address at res 0.2, 05:28) poisons the
    # context for every later run in the same process. Failures are recorded, not fatal.
    import subprocess
    failed=json.loads((OUT/'failed.json').read_text()) if (OUT/'failed.json').exists() else []
    for r,s in pending:
        if [r,s] in failed:continue
        rc=subprocess.run([sys.executable,__file__,'--one',str(r),str(s)],timeout=7200).returncode
        ok=os.path.exists(config.leiden_labels_path_tag(TAG,K,GT,r,s))
        print('run',r,s,'rc',rc,'labels' if ok else 'NO LABELS',flush=True)
        if not ok:failed.append([r,s]);(OUT/'failed.json').write_text(json.dumps(failed))
    done=[(r,s) for r,s in runs if os.path.exists(config.leiden_labels_path_tag(TAG,K,GT,r,s))]
    (OUT/'runs.json').write_text(json.dumps(dict(complete=len(done)+len(failed)==len(runs),all_succeeded=len(done)==len(runs),runs=runs,done=done,failed_on_gpu=failed,
        graph=graph_path,seconds=time.time()-t0,note='cuGraph Leiden ladder, one process per run; res 1.0 seed 0 is the CPU crash-retry partition, seed 100 its cuGraph counterpart; GPU failures listed, not hidden'),indent=2))
    print('scale sweep done',len(done),'/',len(runs),'failed on GPU',len(failed),f'{time.time()-t0:.0f}s',flush=True)

def one(r,s):
    graph_path=config.graph_path_tag(GT,K,TAG)
    LP._run_multi_leiden([(r,s)],graph_path,TAG,K,GT,n_iterations=-1)

if __name__=='__main__':
    if len(sys.argv)==4 and sys.argv[1]=='--one':one(float(sys.argv[2]),int(sys.argv[3]))
    else:main()
