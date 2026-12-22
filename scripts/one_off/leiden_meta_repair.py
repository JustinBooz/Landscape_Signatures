"""Recompute the Leiden metadata (modularity etc.) for a saved partition whose worker died after saving labels (F39)."""
import json,os,sys,time
from pathlib import Path
import numpy as np
sys.path.insert(0,'graph_pipeline')
os.environ.setdefault('LANDSCAPE_VARIANT','vitl_maskaware_regionmean_v2');os.environ.setdefault('REDUCTION_TAG','sketch2048_atomtoken_exact');os.environ.setdefault('REFERENCE_ONLY','1')
import config
from scipy import sparse
tag=os.environ['REDUCTION_TAG'];k=50;gt='snn_jaccard';res=1.0;seed=0
label_path=config.leiden_labels_path_tag(tag,k,gt,res,seed);graph_path=config.graph_path_tag(gt,k,tag)
labels=np.load(label_path);assert labels.shape==(15902406,)
t0=time.time();G=sparse.load_npz(graph_path).tocsr();print('graph loaded',G.shape,G.nnz,f'{time.time()-t0:.0f}s',flush=True)
# same pruning rule as the worker (weights < 0.08 dropped); modularity at resolution 1 on the pruned weighted graph
G.data[G.data<0.08]=0;G.eliminate_zeros();U=sparse.triu(G,k=1).tocoo();print('pruned upper edges',U.nnz,flush=True)
w=U.data.astype(np.float64);m=w.sum()
same=labels[U.row]==labels[U.col];within=w[same].sum()
deg=np.bincount(U.row,weights=w,minlength=G.shape[0])+np.bincount(U.col,weights=w,minlength=G.shape[0])
comm_deg=np.bincount(labels,weights=deg)
modularity=within/m-float((comm_deg**2).sum())/(4*m*m)
sizes=np.bincount(labels);sorted_sizes=np.sort(sizes)[::-1]
meta=dict(reduction=tag,pca_dim=config.dim_from_tag(tag),k=k,graph_type=gt,resolution=res,seed=seed,variant=config.VARIANT,
    num_clusters=int(len(sizes)),singleton_count=int((sizes==1).sum()),largest_cluster_size=int(sizes.max()),
    percent_in_top10_clusters=float(sorted_sizes[:10].sum()/len(labels)*100),modularity=float(modularity),
    runtime_seconds=None,n_iterations=10,graph_used=graph_path,input_fingerprint=config.pt_set_fingerprint([graph_path]),
    repaired='2026-09-26 F39: metadata recomputed from the saved labels and the pruned graph; the worker died before writing it; partition = crash-retry at n_iterations=10 after a segfault at n_iterations=-1',
    pruned_edges=int(U.nnz),total_edge_weight=float(m))
meta_path=label_path.replace('.npy','.meta.json')
with open(meta_path+'.tmp','w') as f:json.dump(meta,f,indent=2)
os.rename(meta_path+'.tmp',meta_path);print('meta written',json.dumps({k_:v for k_,v in meta.items() if k_ not in('graph_used','input_fingerprint')}),flush=True)
