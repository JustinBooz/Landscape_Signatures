"""Callable canonical national visual scorer from already captured aligned patches.

No image/model/asset loader, tower forward, or output writer lives here. The
caller binds the exact frozen weights, SAE, roles, state, axes, and view IDs.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys

import numpy as np

CELLS=64
WIDTH=1024
PATCHES=1089
COORDS=2112


def _canonical(*, need_encoder, need_solver):
    """Import the registered operators without loading their data assets."""
    root=Path(__file__).resolve().parents[3]
    for directory in (root/'graph_pipeline',root/'scripts/one_off',root/'scripts/archive_ingestion'):
        path=str(directory)
        if path not in sys.path:sys.path.insert(0,path)
    import extract_vitl_patch_stream as stream
    from score_study_temporal_images_20261009 import make_batch
    if need_encoder:
        from s36_region_sae import encode_rows
    else:encode_rows=None
    if need_solver:
        from explanatory_axes.multilevel import model as M
        view_solve=M.view_solve
    else:view_solve=None
    return stream,encode_rows,make_batch,view_solve


def score_from_aligned_patches(aligned_patches, *, view_ids, sae_params, roles,
                               visual_state, scene_mean, scene_V,
                               source_bindings=None, encode_rows_fn=None,
                               view_solve_fn=None):
    """Return canonical stage products and 2112 visual scores in input order.

    `aligned_patches` must be native FP32 (N,1089,1024), before any archive
    cast. `encode_rows_fn`/`view_solve_fn` are injectable only for generated
    contracts; omission selects the original frozen operators. No SAE or axis
    parameters are inferred from teacher-local/Biel products.
    """
    import torch
    patches=np.asarray(aligned_patches)
    if (patches.ndim!=3 or patches.shape[1:]!=(PATCHES,WIDTH)
            or not 1<=patches.shape[0]<=4 or patches.dtype!=np.float32
            or not np.isfinite(patches).all()):
        raise ValueError('native aligned patches must be finite FP32 (1..4,1089,1024)')
    n=patches.shape[0]
    ids=tuple(view_ids)
    if (len(ids)!=n or any(type(v) not in (int,str) or isinstance(v,str) and not v for v in ids)
            or len(set(ids))!=n):
        raise ValueError('exact unique view identities required')
    role=np.asarray(roles)
    if (role.shape!=(32768,) or role.dtype.kind not in 'iu'
            or np.any(role<0) or np.any(role>4)):
        raise ValueError('canonical 32768-atom role vector required')
    if not hasattr(visual_state,'device'):
        raise ValueError('caller-supplied visual state must declare its device')
    device=visual_state.device
    mean=torch.as_tensor(scene_mean,dtype=torch.float64,device=device)
    V=torch.as_tensor(scene_V,dtype=torch.float64,device=device)
    if (tuple(mean.shape)!=(COORDS,) or tuple(V.shape)!=(COORDS,COORDS)
            or not bool(torch.isfinite(mean).all()) or not bool(torch.isfinite(V).all())):
        raise ValueError('frozen scene mean/V shape or finiteness mismatch')
    if source_bindings is None:bindings={}
    elif (not isinstance(source_bindings,dict)
          or any(type(k) is not str or type(v) is not str for k,v in source_bindings.items())):
        raise ValueError('source bindings must be an exact string mapping')
    else:bindings=dict(source_bindings)

    stream,canonical_encode,make_batch,canonical_solve=_canonical(
        need_encoder=encode_rows_fn is None,need_solver=view_solve_fn is None)
    encoder=canonical_encode if encode_rows_fn is None else encode_rows_fn
    solve=canonical_solve if view_solve_fn is None else view_solve_fn
    input_hashes=tuple(hashlib.sha256(np.ascontiguousarray(p).tobytes()).hexdigest() for p in patches)
    # Tower(precision='tf32') performs the historical region pooling with TF32
    # enabled, then the scorer disables it for SAE and visual solve.
    prior_matmul=torch.backends.cuda.matmul.allow_tf32
    prior_cudnn=torch.backends.cudnn.allow_tf32
    prior_precision=torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision('high')
        torch.backends.cuda.matmul.allow_tf32=True
        torch.backends.cudnn.allow_tf32=True
        with torch.no_grad():
            P=torch.from_numpy(stream.pool_operator()).to(device)
            pooled=stream.pool_regions(torch.as_tensor(np.ascontiguousarray(patches),device=device),P).cpu().numpy()
        if pooled.shape!=(n,CELLS,WIDTH) or pooled.dtype!=np.float32:
            raise ValueError('canonical pooled region shape/dtype mismatch')
        q,scales=stream.quantize_int8_np(pooled)
        tokens=stream.dequantize_np(q,scales).reshape(-1,WIDTH)
        input_norm=np.linalg.norm(tokens,axis=1).astype(np.float16)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.set_float32_matmul_precision('highest')
        codes=encoder(sae_params,tokens,batch=256)
        batch,supported,bits,evidence=make_batch(codes,role,input_norm)
        supported=np.asarray(supported,dtype=np.int64)
        native=np.full((n,COORDS),np.nan,np.float64)
        scores=np.full((n,COORDS),np.nan,np.float32)
        if len(supported):
            with torch.no_grad():theta=solve(batch,visual_state)
            theta=torch.as_tensor(theta,dtype=torch.float64,device=device)
            if tuple(theta.shape)!=(len(supported),COORDS) or not bool(torch.isfinite(theta).all()):
                raise ValueError('visual solve returned invalid native coefficients')
            native[supported]=theta.cpu().numpy()
            scores[supported]=((theta-mean)@V).cpu().numpy().astype(np.float32)
    finally:
        torch.set_float32_matmul_precision(prior_precision)
        torch.backends.cuda.matmul.allow_tf32=prior_matmul
        torch.backends.cudnn.allow_tf32=prior_cudnn
    return dict(view_ids=ids,supported_view_ids=tuple(ids[int(i)] for i in supported),
                aligned_patch_sha256=input_hashes,source_bindings=bindings,
                pooled_regions_fp32=pooled,region_q_int8=q,region_scale_fp16=scales,
                dequantized_regions_fp32=tokens.reshape(n,CELLS,WIDTH),
                input_norm_fp16=input_norm.reshape(n,CELLS),sae_codes=codes,
                view_batch=batch,supported=supported,support_bits=bits,evidence=evidence,
                native_scores=native,scores=scores)
