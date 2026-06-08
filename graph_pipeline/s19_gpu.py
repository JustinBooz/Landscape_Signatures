"""
GPU helpers for s19_unit_geometry (2026-06-08, user-directed: the CPU null loops
are INOPERABLY slow — s19 must run on the GPU, CPU is NOT an option).

These MIRROR the CPU helpers in s19_unit_geometry.py EXACTLY (same fp64 math,
same eigh/SVD conventions, same thresholds) — only the backend changes (torch on
CUDA). Drop-in: accept/return numpy. The CPU path in s19 stays the validation
reference (`validate_s19_gpu.py`); GPU is selected via `S19_DEVICE=cuda`.

VRAM-COEXISTENCE (2026-06-08 incident): s19 shares the GPU with the parity lane
(cuGraph Leiden / faiss, ~21–29 GB). The first deploy OOM'd because the per-child
gather `Z[P[:,off:off+sz]]` materialized (B=250, sz=4000, r=384) ≈ 3 GB at once
and parity's faiss peak left only ~2.5 GB free. Fix — stay on the GPU, never CPU:
  * the permutation dimension B is processed in sub-batches sized to the CURRENT
    free VRAM (peak ~0.5–3 GB), so it fits in whatever headroom parity leaves;
  * `expandable_segments` reduces fragmentation;
  * before GPU work we WAIT for a small headroom floor (parity steps free up);
  * on any CUDA OOM we empty_cache, HALVE the chunk ceiling, and retry ON THE GPU
    (down to a single permutation if necessary — ~12 MB, always fits).
There is NO automatic CPU fallback: s19 always computes on the GPU.
"""
from __future__ import annotations

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import time
import numpy as np

_TORCH = None
_DEV = None

B_CHUNK_MAX = int(os.environ.get("S19_BCHUNK_MAX", "96"))    # permutation sub-batch ceiling
TWONN_CHUNK_MAX = int(os.environ.get("S19_TWONN_CHUNK_MAX", "192"))
VRAM_FLOOR_MB = int(os.environ.get("S19_VRAM_FLOOR_MB", "700"))   # min headroom before a GPU op
VRAM_FRAC = float(os.environ.get("S19_VRAM_FRAC", "0.35"))        # fraction of free VRAM to use
VRAM_WAIT_S = int(os.environ.get("S19_VRAM_WAIT_S", "3600"))      # max wait for headroom (then retry anyway)


def device():
    """torch CUDA device for s19. s19 is GPU-ONLY: the *only* way to get CPU is to
    set S19_CPU=1 or S19_DEVICE=cpu DELIBERATELY (the validation battery does this).
    Every other path REQUIRES a real CUDA device — if CUDA is not truly available we
    RAISE loudly; we NEVER silently fall back to CPU (s19 on CPU at 7.2M is
    intractable and wrong, and a silent fallback hides a broken env). Cached."""
    global _TORCH, _DEV
    if _DEV is not None:
        return _DEV if _DEV != "none" else None
    # explicit, DELIBERATE CPU — validation/synthetic battery ONLY (cannot happen by
    # accident; someone must set S19_CPU=1 / S19_DEVICE=cpu on purpose).
    if os.environ.get("S19_CPU") == "1" or os.environ.get("S19_DEVICE", "").lower() == "cpu":
        _DEV = "none"; return None
    want = os.environ.get("S19_DEVICE", "cuda").lower()
    if want not in ("cuda", "gpu", "auto"):
        raise RuntimeError(
            f"s19 is GPU-only: S19_DEVICE={want!r} is invalid. Use S19_DEVICE=cuda "
            "(set S19_CPU=1 ONLY for the CPU validation battery).")
    try:
        import torch
    except Exception as e:
        raise RuntimeError(f"s19 is GPU-only but torch failed to import: {e!r}")
    if not torch.cuda.is_available():
        raise RuntimeError(
            "s19 is GPU-only and torch.cuda.is_available() is False — REFUSING to run "
            "on CPU. Run in baukultur_vpr with the GPU visible (S19_DEVICE=cuda); set "
            "S19_CPU=1 ONLY for the validation battery.")
    _TORCH = torch
    _DEV = torch.device("cuda")
    return _DEV


def _t():
    global _TORCH
    if _TORCH is None:
        import torch
        _TORCH = torch
    return _TORCH


def _cpu():
    return _t().device("cpu")


def _is_cuda(dev):
    return dev is not None and dev != "none" and getattr(dev, "type", str(dev)) == "cuda"


def _free_mb():
    try:
        free, _tot = _t().cuda.mem_get_info()
        return free / 1e6
    except Exception:
        return 0.0


def _wait_vram(min_mb=VRAM_FLOOR_MB, cap_s=VRAM_WAIT_S):
    """Wait until >= min_mb VRAM is free (a parity GPU step finishing), or cap.
    NEVER returns to a CPU path — the caller retries on the GPU regardless."""
    w = 0
    while _free_mb() < min_mb and w < cap_s:
        time.sleep(10); w += 10


def _oom(torch):
    return getattr(torch.cuda, "OutOfMemoryError", RuntimeError)


def _pick_chunk(unit_mb, ceiling, lo=1):
    """Largest sub-batch whose peak (~unit_mb each) fits VRAM_FRAC of free VRAM."""
    free = _free_mb()
    n = int(VRAM_FRAC * free / max(unit_mb, 1e-3))
    return max(lo, min(ceiling, n))


# ---------------------------------------------------------------------------
# TwoNN — GPU brute-force 2-NN distance search (matches rigor's fp64 dot-product
# trick + diagonal-inf + two smallest). Estimator stays on CPU (rigor), unchanged.
# ---------------------------------------------------------------------------
def nn2_dists_stack(Xs, dev):
    """Xs: (M, n, d). Returns (r1, r2) each (M, n): 1st/2nd NN Euclidean distances
    per point, excluding self. fp64; matches the CPU brute-force exactly."""
    torch = _t()
    X = torch.as_tensor(np.ascontiguousarray(Xs), dtype=torch.float64, device=dev)
    sq = (X * X).sum(-1)
    D2 = sq.unsqueeze(-1) + sq.unsqueeze(-2) - 2.0 * (X @ X.transpose(-1, -2))
    n = X.shape[-2]
    idx = torch.arange(n, device=dev)
    D2[:, idx, idx] = float("inf")
    D2.clamp_(min=0.0)
    two, _ = torch.topk(D2, 2, dim=-1, largest=False)
    two = two.sqrt()
    return two[..., 0].cpu().numpy(), two[..., 1].cpu().numpy()


def level_null_twonn(Zs, samples_idx, prefixes, dev=None):
    """Batched per-level adaptive-dim null TwoNNs. GPU 2-NN search -> CPU estimator
    (rigor, unchanged). GPU-only: sub-batch sized to free VRAM, shrink-on-OOM,
    never CPU. Returns {p: (M,) ids}."""
    import rigor
    dev = dev or device()
    M = samples_idx.shape[0]
    caps = {p: min(p, 1000) for p in prefixes}
    out = {p: np.empty(M, dtype=np.float64) for p in prefixes}
    if not _is_cuda(dev):
        for s in range(M):
            row = Zs[samples_idx[s]]
            for p in prefixes:
                r1, r2 = nn2_dists_stack(row[None, :caps[p]], dev=_cpu())
                out[p][s] = rigor.twonn_from_neighbor_distances(r1[0], r2[0], 0.1)
        return out
    torch = _t()
    d = Zs.shape[1]
    for p in prefixes:
        cap = caps[p]
        unit_mb = (cap * d + cap * cap) * 8 / 1e6            # block + dist matrix per unit
        s = 0
        ceiling = TWONN_CHUNK_MAX
        while s < M:
            _wait_vram()
            chunk = _pick_chunk(unit_mb, ceiling)
            e = min(s + chunk, M)
            Xs = Zs[samples_idx[s:e]][:, :cap, :]
            try:
                r1, r2 = nn2_dists_stack(Xs, dev=dev)
            except Exception as ex:
                if isinstance(ex, _oom(torch)):
                    torch.cuda.empty_cache(); ceiling = max(1, chunk // 2); time.sleep(3); continue
                raise
            for i in range(e - s):
                out[p][s + i] = rigor.twonn_from_neighbor_distances(r1[i], r2[i], 0.1)
            s = e; ceiling = TWONN_CHUNK_MAX
    return out


# ---------------------------------------------------------------------------
# CHAINS null — batched covariance + leading subspace + shared-subspace dim,
# mirroring s19.cov_of / leading_subspace / shared_subspace_dim (fp64). The
# permutation dim B is chunked to the free VRAM (peak ~unit_mb * bchunk).
# ---------------------------------------------------------------------------
def _chains_impl(pool_Z, sizes, perms, m_sub, tau, n_lead, dev, bchunk):
    torch = _t()
    B = perms.shape[0]
    r = pool_Z.shape[1]
    Z = torch.as_tensor(np.ascontiguousarray(pool_Z), dtype=torch.float64, device=dev)
    P = torch.as_tensor(np.ascontiguousarray(perms), dtype=torch.long, device=dev)
    null_dimR = np.empty(B, dtype=np.int32)
    null_shared = np.empty(B, dtype=np.float64)
    null_spec = np.empty((B, n_lead), dtype=np.float64)
    for bs in range(0, B, bchunk):
        be = min(bs + bchunk, B)
        Pc = P[bs:be]
        bc = be - bs
        Psum = torch.zeros(bc, r, r, dtype=torch.float64, device=dev)
        off = 0
        for sz in sizes:
            Zc = Z[Pc[:, off:off + sz]]                       # (bc, sz, r)
            off += sz
            Zc = Zc - Zc.mean(dim=1, keepdim=True)
            cov = (Zc.transpose(-1, -2) @ Zc) / max(sz - 1, 1)  # (bc, r, r) == cov_of
            _, V = torch.linalg.eigh(cov)
            F = V[..., -m_sub:]
            Psum += F @ F.transpose(-1, -2)
            del Zc, cov, V, F
        Psum /= len(sizes)
        w = torch.flip(torch.linalg.eigvalsh(Psum), dims=[-1])  # descending (== CPU)
        dR = (w >= tau).sum(dim=-1).to(torch.int64)
        nl = torch.clamp(dR, min=1)
        cs = torch.cumsum(w, dim=-1)
        sh = cs.gather(1, (nl - 1).unsqueeze(1)).squeeze(1)
        null_dimR[bs:be] = dR.cpu().numpy().astype(np.int32)
        null_shared[bs:be] = sh.cpu().numpy().astype(np.float64)
        null_spec[bs:be] = w[:, :n_lead].cpu().numpy().astype(np.float64)
        del Psum, w
    return null_dimR, null_shared, null_spec


def chains_null_batched(pool_Z, sizes, perms, m_sub, tau, n_lead, dev=None):
    """One parent's spatial-shuffle null over the B permutations. GPU-only:
    permutation sub-batch sized to free VRAM, wait-for-headroom, shrink-on-OOM
    (down to 1, ~12 MB — always fits); NEVER falls back to CPU. Returns
    (null_dimR (B,), null_shared (B,), null_spec (B, n_lead)), matching the CPU
    shared_subspace_dim(leading_subspace(cov_of(.))) per draw."""
    dev = dev or device()
    r = pool_Z.shape[1]
    if not _is_cuda(dev):                                     # explicit CPU (validation) only
        return _chains_impl(pool_Z, sizes, perms, m_sub, tau, n_lead, _cpu(), B_CHUNK_MAX)
    torch = _t()
    unit_mb = (max(sizes) * r * 8 * 3) / 1e6                  # gather + cov + Psum per draw
    ceiling = B_CHUNK_MAX
    while True:
        _wait_vram()
        bchunk = _pick_chunk(unit_mb, ceiling)
        try:
            return _chains_impl(pool_Z, sizes, perms, m_sub, tau, n_lead, dev, bchunk)
        except Exception as ex:
            if isinstance(ex, _oom(torch)):
                torch.cuda.empty_cache(); ceiling = max(1, bchunk // 2); time.sleep(3); continue
            raise


def grassmann_matrix(frames, dev=None):
    """Pairwise Grassmann distances among k frames (each (r, m)), mirroring
    s19.grassmann_dist (svdvals(Fa.T@Fb) -> sqrt(sum arccos^2)). (k,k) symmetric.
    Tiny (k*(k-1)/2 small SVDs); GPU-only with shrink-on-OOM over the pair axis."""
    torch = _t()
    k = len(frames)
    D = np.zeros((k, k), dtype=np.float64)
    if k < 2:
        return D
    dev = dev or device()
    use = dev if _is_cuda(dev) else _cpu()
    Fnp = np.stack(frames)
    ia, ib = np.triu_indices(k, 1)
    npair = len(ia)
    if not _is_cuda(use):
        F = torch.as_tensor(Fnp, dtype=torch.float64, device=use)
        M = F[ia].transpose(-1, -2) @ F[ib]
        s = torch.linalg.svdvals(M).clamp(-1, 1)
        d = torch.sqrt((torch.arccos(s) ** 2).sum(-1)).cpu().numpy()
        D[ia, ib] = d; D[ib, ia] = d
        return D
    F = torch.as_tensor(Fnp, dtype=torch.float64, device=use)
    step = npair
    s0 = 0
    while s0 < npair:
        _wait_vram()
        e0 = min(s0 + step, npair)
        try:
            M = F[ia[s0:e0]].transpose(-1, -2) @ F[ib[s0:e0]]
            sv = torch.linalg.svdvals(M).clamp(-1, 1)
            dd = torch.sqrt((torch.arccos(sv) ** 2).sum(-1)).cpu().numpy()
        except Exception as ex:
            if isinstance(ex, _oom(torch)):
                torch.cuda.empty_cache(); step = max(1, step // 2); time.sleep(2); continue
            raise
        D[ia[s0:e0], ib[s0:e0]] = dd
        D[ib[s0:e0], ia[s0:e0]] = dd
        s0 = e0
    return D
