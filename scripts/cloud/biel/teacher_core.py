"""Portable bounded numerical primitives; CUDA equivalence remains a startup check.

No repository paths, model downloads or GPU initialization at import. National
mask coding uses threshold inference; the current Biel student token contract
uses exact-k coding. They are deliberately not interchangeable.
"""
import numpy as np

MASK_ROLES = ('landscape-consistent', 'capture-consistent', 'mixed',
              'tunnel-associated', 'weak or uncertain')


def quantize(x, convention='stream'):
    x = np.asarray(x, np.float32)
    scale = np.abs(x).max(-1) / 127.
    if convention == 'stream': scale = np.maximum(scale,1e-8)
    elif convention == 'part': scale = np.where(scale > 0, scale, 1.)
    else: raise ValueError('unknown quantization convention')
    return np.clip(np.round(x / scale[..., None]), -127, 127).astype(np.int8), scale.astype(np.float16)


def dequantize(q, scale):
    return q.astype(np.float32) * scale.astype(np.float32)[..., None]


def mask_from_codes(ids, values, roles, valid):
    """Same float16 code → float32 CSR sums → float16 score → mask v1.

    ids/values: (B,64,cap), including all threshold-active national atoms, not
    the display top-16 or student top-32. roles use MASK_ROLES order above.
    """
    ids, values = np.asarray(ids), np.asarray(values, np.float16).astype(np.float32)
    if ids.shape != values.shape or ids.shape[-2] != 64:
        raise ValueError('mask code shape must end with (64, cap)')
    if np.any(~np.isfinite(values)) or np.any(values < 0):
        raise ValueError('nonfinite/negative atom activation')
    if np.any((ids < 0) & (values > 0)) or np.any(ids >= len(roles)):
        raise ValueError('invalid active atom identity')
    # Use the exact CSR reductions of the national evidence ledger. Keep the
    # original rank order; zero padding is harmless and does not become mass.
    from scipy import sparse
    cap = ids.shape[-1]
    vv = values.reshape(-1, cap)
    ii = np.maximum(ids, 0).reshape(-1, cap)
    csr = sparse.csr_matrix((vv.ravel(), ii.ravel(), np.arange(len(vv)+1)*cap),
                            shape=(len(vv), len(roles)))
    total = np.asarray(csr.sum(axis=1), np.float64).ravel().reshape(ids.shape[:-1])
    roles = np.asarray(roles)
    weights = np.column_stack(((roles == 1) | (roles == 3), roles == 0)).astype(np.float32)
    numerators = np.asarray(csr @ weights, np.float64).reshape(*ids.shape[:-1], 2)
    nuisance, exterior = numerators[..., 0], numerators[..., 1]
    scores = np.full((*total.shape, 2), np.nan, np.float32)
    good = np.asarray(valid, bool) & (total > 0)
    scores[..., 0][good] = nuisance[good] / total[good]
    scores[..., 1][good] = exterior[good] / total[good]
    scores = scores.astype(np.float16)
    n, l = scores[..., 0].astype(np.float32), scores[..., 1].astype(np.float32)
    fin = np.isfinite(n) & np.isfinite(l)
    E = fin & (l >= 2/3) & (n <= .10)
    C = fin & (n >= .20) & (l < 2/3)
    U = fin & ~(E | C)
    return dict(scores=scores, E=E, C=C, U=U, invalid=~fin,
                eligible=(E.sum(-1) >= 8) & (U.sum(-1) <= 8))


def support33(exterior):
    """Exact area overlap on the registered rounded 518-pixel patch boundaries."""
    exterior = np.asarray(exterior, bool)
    if exterior.shape[-1] != 64: raise ValueError('expected 64 exterior cells')
    edges = np.round(np.arange(34) * 518/33)
    cell_edges = np.arange(9)*518/8
    overlap = np.maximum(0, np.minimum(edges[1:, None], cell_edges[None, 1:]) -
                         np.maximum(edges[:-1, None], cell_edges[None, :-1]))
    area = np.outer(np.diff(edges), np.diff(edges)).reshape(-1)
    W = np.einsum('yi,xj->yxij', overlap, overlap).reshape(1089, 64) / area[:, None]
    shape = exterior.shape[:-1]
    # Preserve the reference's selected-column summation order too.
    return np.stack([W[:, row].sum(1) for row in exterior.reshape(-1,64)]).reshape(*shape,1089)


def encode_sparse(params, vectors, device='cpu', batch=512, mode='national_mask'):
    """Bound the dense preactivation by batch, retain all defined sparse codes.

    National: s36_region_sae.encode_csr, float32 L2 with 1e-6 floor,
    threshold > EMA and cap4k, then float16 archival activations.
    Biel: tokens_cells.encode_atoms uses sae_encode exact k and torch L2/1e-9.
    Return the full k code; top32 training view is separately derived.
    """
    import torch
    if mode not in ('national_mask', 'biel_native'): raise ValueError('unknown encoding contract')
    meta = params['_meta']; k = int(meta['k']); M = int(meta['dict_size'])
    threshold = (mode == 'national_mask' and meta.get('selector') == 'batchtopk' and meta.get('thresh_ema'))
    cap = 4*k if threshold else k
    if cap > M: raise ValueError('dictionary cap exceeds atom count')
    shape = vectors.shape[:-1]
    flat = np.asarray(vectors, np.float32).reshape(-1, vectors.shape[-1])
    ids = np.full((len(flat), cap), -1, np.int32)
    values = np.zeros((len(flat), cap), np.float16)
    for start in range(0, len(flat), batch):
        part = flat[start:start+batch]
        if not np.isfinite(part).all(): raise ValueError('nonfinite teacher vector')
        if mode == 'national_mask':
            part = part / np.maximum(np.linalg.norm(part, axis=-1, keepdims=True), 1e-6)
        with torch.no_grad():
            x = torch.from_numpy(np.ascontiguousarray(part)).to(device)
            if mode == 'biel_native': x = x / x.norm(dim=1, keepdim=True).clamp(min=1e-9)
            pre = torch.relu((x - params['b_dec']) @ params['W_enc'] + params['b_enc'])
            if threshold: pre = torch.where(pre > float(meta['thresh_ema']), pre, torch.zeros_like(pre))
            v, i = torch.topk(pre, cap, dim=1)
            ids[start:start+len(part)] = i.cpu().numpy()
            values[start:start+len(part)] = v.cpu().numpy().astype(np.float16)
    ids[values <= 0] = -1
    return ids.reshape(*shape, cap), values.reshape(*shape, cap)


def reduce_attention(q, k, scale, labels, query_chunk=128, prefix=5, parts=8):
    """Directed mean-query conditional patch attention, with all-key softmax.

    q/k: (heads, prefix+patches, d). labels: patch part IDs, -1 for non-E.
    Retains per-head direction, population head sd and removed prefix mass.
    Temporary logits are heads × query_chunk × tokens, never batch × N².
    """
    import torch
    if q.shape != k.shape or q.ndim != 3: raise ValueError('q/k shape mismatch')
    labels = torch.as_tensor(labels, device=q.device, dtype=torch.long)
    if len(labels) != q.shape[1]-prefix or torch.any((labels < -1) | (labels >= parts)):
        raise ValueError('part labels mismatch')
    H, T, _ = q.shape
    members = torch.zeros((len(labels), parts), dtype=torch.float32, device=q.device)
    selected = labels >= 0
    members[selected, labels[selected]] = 1
    counts = members.sum(0)
    denom = counts.clamp(min=1)
    pp = torch.zeros((H, parts, parts), device=q.device)
    nonE = torch.zeros((H, parts), device=q.device)
    removed = torch.zeros((H, parts, 2), device=q.device)
    cls = None
    cls_removed = None
    for start in range(0, T, query_chunk):
        end = min(start+query_chunk, T)
        a = torch.softmax((q[:, start:end].float() @ k.float().transpose(-1, -2))*scale, -1)
        patch = a[..., prefix:]
        conditional = patch / patch.sum(-1, keepdim=True).clamp(min=1e-12)
        if start == 0:
            cls = conditional[:, 0] @ members
            cls_removed = torch.stack((a[:,0,0],a[:,0,1:prefix].sum(-1)),-1)
        lo = max(start, prefix)
        if lo < end:
            select = members[lo-prefix:end-prefix]
            cp = conditional[:, lo-start:]
            pp += select.T @ (cp @ members)
            nonE += (cp[..., ~selected].sum(-1) @ select)
            rem = torch.stack((a[:,lo-start:,0],a[:,lo-start:,1:prefix].sum(-1)),-1)
            removed += torch.einsum('hpc,ps->hsc',rem,select)
    pp /= denom[None, :, None]
    nonE /= denom[None, :]
    removed /= denom[None, :, None]
    return dict(pp_heads=pp, pp=pp.mean(0), pp_sd=pp.std(0, unbiased=False),
                nonE_heads=nonE, removed_prefix_heads=removed,cls_removed_heads=cls_removed,
                cls_part_heads=cls, counts=counts)
