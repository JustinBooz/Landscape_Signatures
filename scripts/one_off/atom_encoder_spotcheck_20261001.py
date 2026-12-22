"""Bounded CPU diagnostic, not corpus certification or independent test performance.

Compare frozen SAE seeds and the exact-topk vs production-threshold rules on
512 token rows sampled uniformly from the existing spatial validation frame.
Those validation blocks informed stopping. No new fits, image extraction or GPUs.
Pairwise correlations use 4096 sampled pairs, never a dense all-pairs matrix.
"""
from pathlib import Path
import hashlib
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'graph_pipeline'))
from interrogation.sae import encode_csr, sae_encode, sae_decode

OUT = ROOT/'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/field_location_neighborhood_atlas_20261001/multilevel_design/atom_spotcheck'
GATHER = ROOT/'graph_pipeline/outputs_v2_vitl/region_axes/gather'
DICT = ROOT/'graph_pipeline/outputs_v2_vitl/region_sae'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(4 << 20), b''):
            h.update(b)
    return h.hexdigest()


def quantile(a):
    return dict(zip(['min','p10','median','p90','max'], map(float,np.quantile(a,[0,.1,.5,.9,1]))))


def run():
    torch.set_num_threads(4)
    t0 = time.time()
    OUT.mkdir(parents=True,exist_ok=True)
    frames = pd.read_parquet(GATHER/'frames.parquet',columns=['uid','source','block5km'])
    blocks = np.unique(frames.block5km)
    ev_blocks = np.random.default_rng(20260902).choice(blocks,size=max(1,int(len(blocks)*.05)),replace=False)
    ef = np.flatnonzero(np.isin(frames.block5km,ev_blocks))
    rng = np.random.default_rng(20261001)
    draw = rng.choice(len(ef)*64,512,replace=False)
    rows = ef[draw//64]*64 + draw%64
    selection = frames.iloc[rows//64].copy()
    selection['gather_row'] = rows
    selection['cell'] = rows%64
    x = np.asarray(np.load(GATHER/'fit8_aligned.npy',mmap_mode='r')[rows],np.float32)
    input_norm = np.linalg.norm(x,axis=1,keepdims=True)
    valid = np.isfinite(input_norm[:,0]) & (input_norm[:,0]>1e-6)
    selection['valid_input'] = valid
    selection.to_parquet(OUT/'selection.parquet',index=False)
    excluded = int((~valid).sum())
    x = x[valid]/input_norm[valid]
    rows = rows[valid]
    selection = selection.loc[valid]
    den = float(((x.astype(np.float64)-x.mean(axis=0,dtype=np.float64))**2).sum())
    left = rng.integers(0,len(x),4096)
    right = (left+rng.integers(1,len(x),4096))%len(x)
    np.savez(OUT/'sampled_pairs.npz',left=left,right=right)
    native_pair = (x[left]*x[right]).sum(1)
    comparisons = []
    code_pairs = []
    reconstruction_pairs = []
    for seed in range(3):
        pp = DICT/f'lattice8_vitl_m32768_k64_s{seed}_conv/params.pt'
        p = torch.load(pp,map_location='cpu',weights_only=False)
        with torch.no_grad():
            csr = encode_csr(p,(x[i:i+64] for i in range(0,len(x),64)),len(x))
            r = np.asarray(csr@p['W_dec'].numpy())+p['b_dec'].numpy()
            top = np.concatenate([sae_decode(p,sae_encode(p,torch.from_numpy(x[i:i+64]))).numpy() for i in range(0,len(x),64)])
        delta = (r-x).astype(np.float64)
        error = (delta*delta).sum(1)
        n = np.sqrt(csr.multiply(csr).sum(1)).A.ravel()
        zn = csr.multiply((1/np.maximum(n,1e-12))[:,None]).tocsr()
        cp = zn[left].multiply(zn[right]).sum(1).A.ravel()
        rn = r/np.maximum(np.linalg.norm(r,axis=1,keepdims=True),1e-12)
        rp = (rn[left]*rn[right]).sum(1)
        code_pairs.append(cp)
        reconstruction_pairs.append(rp)
        comparisons.append(dict(seed=seed,params_sha256=sha(pp),threshold=float(p['_meta']['thresh_ema']),
            topk_fvu_same_sample=float(((top-x).astype(np.float64)**2).sum()/den),
            production_rule_fvu_same_sample=float(error.sum()/den),
            production_rule_mse_per_token=quantile(error),production_rule_cosine=quantile((x*rn).sum(1)),
            production_l0=quantile(np.diff(csr.indptr)),production_mean_l0=float(np.diff(csr.indptr).mean()),
            sampled_pair_spearman_code_vs_aligned_input=float(spearmanr(cp,native_pair).statistic),
            sampled_pair_spearman_reconstruction_vs_aligned_input=float(spearmanr(rp,native_pair).statistic),
            sampled_pair_spearman_code_vs_reconstruction=float(spearmanr(cp,rp).statistic),
            decoder_norm=quantile(p['W_dec'].norm(dim=1).numpy())))
        print(json.dumps(comparisons[-1]),flush=True)
        del p,csr,r,top,zn
    result = dict(scope='exploratory matched encoder/geometry spotcheck on existing stopping-validation frame, not independent test or exterior-filtered corpus',
        drawn_tokens=512,invalid_or_zero_input_tokens=excluded,sample_tokens=len(rows),unique_frames=int(len(set(rows//64))),spatial_validation_frames=len(ef),
        source_counts=selection.source.value_counts().to_dict(),seed=20261001,pairs=len(left),denominator='correct mean of all valid sampled normalized aligned input tokens',
        source_feature='DINO.txt-aligned pooled 8x8 tokens from fit8_aligned.npy, not raw unaligned DINO',
        comparisons=comparisons,code_pair_correlation_across_seeds={f'{i}-{j}':float(spearmanr(code_pairs[i],code_pairs[j]).statistic) for i in range(3) for j in range(i+1,3)},
        reconstruction_pair_correlation_across_seeds={f'{i}-{j}':float(spearmanr(reconstruction_pairs[i],reconstruction_pairs[j]).statistic) for i in range(3) for j in range(i+1,3)},
        script_sha256=sha(Path(__file__)),selection_sha256=sha(OUT/'selection.parquet'),runtime_seconds=time.time()-t0,
        limitations=['validation data informed stopping','512 random rows, not all-source/exterior certification','no stored-corpus-code or original-image reencoding comparison','global sampled-pair correlations do not measure local neighbor preservation or semantic quality'])
    (OUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print('complete',OUT/'summary.json',flush=True)


if __name__=='__main__':
    run()
