"""s_archetypes.py — Archetypal analysis (WS3a) on the RAW native4096 (7B).

The continuum-native, fine-grained decomposition the 16 shared axes can't give:
K extreme "pure types" at the convex hull, with every image a CONVEX MIXTURE of
them (not a pole, not a hard bin). Archetypes are NOT promoted as clusters — an
interpretive coordinate system over the same continuum.

K=48 is a GRANULARITY CONVENTION, not a discovery. The 2026-07-08 K-sweep
(`s_archetypes_ksweep.py` -> outputs/archetypes/k_sweep/) refit K=8..128 on the
registered fit sample with a pre-stated kneedle rule on held-out varexp:
NO natural K exists (knee 0.027 <= 0.15; held-out varexp rises smoothly
0.149@K8 -> 0.246@K48 -> 0.310@K128); random anchors converge to fitted
corners at high K (within ~1% by K=128 — corners aren't special on a
continuum); mixtures never purify (median top-1 falls 0.58 -> 0.44); the
vocabulary is nested across K (median best-cos ~0.99). Change K only with a
reason of the same strength — and expect the downstream VLM naming/caption
caches to need a full refresh if you do.

Canonical = RAW native4096 (7B), zero DR. Checkpoint-driven, resumable, skippable,
NOT in run_pipeline.STEPS.

GPU: the matmul-bound fit + assignment run on the **GPU via torch in baukultur_vpr**
(native4096 sample fits in VRAM), matching s09c/s07h/s19. `--device cuda|cpu|auto`
(default auto→cuda if available); `ARCHETYPES_CPU=1` forces CPU. An explicit
`--device cuda` with no CUDA RAISES (no silent CPU fallback, per the s19 rule).

**No heavy auto-run**: full sample-fit only with real `--k/--n-fit`; full 7.2M
assignment only with `--assign-full`. `--smoke` = tiny fit + known-answer selftest.

Outputs -> graph_pipeline/outputs/archetypes/
  archetypes.npz, archetype_meta.json, archetype_mixture_sample.parquet
  (deferred) archetype_mixture_full.npy  (N,K) float16, only with --assign-full
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
import sys as _sys
_sys.path.insert(0, str(ROOT))
import interp_common  # noqa: E402

# Generation-scoped anchor routing (WSF B21): hardcoded N_ROWS/DIM would
# prefix-read a 13.8M v2 mmap silently and overwrite the registered v1
# archetypes. N/DIM come from the shape sidecar, lazily (--smoke needs no data).
interp_common.require_anchor_variant("s_archetypes")
OUT = Path(interp_common.anchor_dir())
EMB = OUT / "embeddings_normed.mmap"
MANIFEST = OUT / "manifest.parquet"
ADIR = OUT / "archetypes"
N_ROWS = DIM = None            # set by _resolve_shape() before any data access


def _resolve_shape():
    global N_ROWS, DIM
    if N_ROWS is None:
        N_ROWS, DIM, _dt = interp_common.n_rows_dim(str(OUT))
    return N_ROWS, DIM


def log(m):
    print(f"[archetypes] {m}", flush=True)


def resolve_device(req: str) -> torch.device:
    if os.environ.get("ARCHETYPES_CPU") == "1":
        return torch.device("cpu")
    if req == "cpu":
        return torch.device("cpu")
    if req == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda but CUDA unavailable (no silent CPU fallback)")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------- #
# Convex-geometry primitives (torch; CPU or CUDA)
# --------------------------------------------------------------------------- #
def simplex_proj_rows(V: torch.Tensor) -> torch.Tensor:
    """Euclidean projection of each row onto the probability simplex (Duchi 2008)."""
    n, k = V.shape
    U, _ = torch.sort(V, dim=1, descending=True)
    css = torch.cumsum(U, dim=1) - 1.0
    idx = torch.arange(1, k + 1, device=V.device, dtype=V.dtype)
    cond = (U - css / idx) > 0
    rho = cond.sum(dim=1).clamp(min=1)
    theta = css[torch.arange(n, device=V.device), rho - 1] / rho.to(V.dtype)
    return torch.clamp(V - theta.unsqueeze(1), min=0.0)


def spectral_norm(M: torch.Tensor, iters: int = 25) -> torch.Tensor:
    """Largest singular value via power iteration (cheap, GPU-friendly; avoids SVD)."""
    v = torch.randn(M.shape[1], device=M.device, dtype=M.dtype)
    v = v / (v.norm() + 1e-12)
    for _ in range(iters):
        u = M @ v
        u = u / (u.norm() + 1e-12)
        v = M.T @ u
        s = v.norm()
        v = v / (s + 1e-12)
    return s.clamp(min=1e-9)


def furthest_sum(X: torch.Tensor, k: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    start = int(rng.integers(n))
    chosen = [start]
    d = (X - X[start]).norm(dim=1)
    for _ in range(1, k):
        nxt = int(torch.argmax(d))
        chosen.append(nxt)
        d = torch.minimum(d, (X - X[nxt]).norm(dim=1))
    return chosen


def _solve_A(X, Z, A, inner):
    """Block solve A (X≈A Z), rows on simplex — accelerated (FISTA) proj-gradient."""
    lr = 1.0 / (spectral_norm(Z) ** 2 + 1e-9)
    Y, t, Aprev = A, 1.0, A
    for _ in range(inner):
        A = simplex_proj_rows(Y - lr * ((Y @ Z - X) @ Z.T))
        t2 = 0.5 * (1 + math.sqrt(1 + 4 * t * t))
        Y = A + ((t - 1) / t2) * (A - Aprev)
        Aprev, t = A, t2
    return A


def _solve_B(X, A, B, xnorm, inner):
    """Block solve B (Z=B X) so X≈A B X, rows on simplex."""
    lr = 1.0 / ((spectral_norm(A) ** 2) * (xnorm ** 2) + 1e-9)
    Y, t, Bprev = B, 1.0, B
    for _ in range(inner):
        gB = A.T @ (A @ (Y @ X) - X) @ X.T
        B = simplex_proj_rows(Y - lr * gB)
        t2 = 0.5 * (1 + math.sqrt(1 + 4 * t * t))
        Y = B + ((t - 1) / t2) * (B - Bprev)
        Bprev, t = B, t2
    return B


def assign_mixture(X, Z, iters=60):
    A = torch.full((X.shape[0], Z.shape[0]), 1.0 / Z.shape[0], device=X.device, dtype=X.dtype)
    return _solve_A(X, Z, A, iters)


def aa_fit(X, k, iters=80, seed=0, tol=1e-6):
    """Block-coordinate-descent AA. X ≈ A Z, Z = B X; rows of A,B on the simplex."""
    n, d = X.shape
    init = furthest_sum(X, k, seed)
    B = torch.zeros((k, n), device=X.device, dtype=X.dtype)
    B[torch.arange(k), torch.tensor(init, device=X.device)] = 1.0
    Z = B @ X
    xnorm = spectral_norm(X)
    A = assign_mixture(X, Z, iters=60)
    tss = float(((X - X.mean(0)) ** 2).sum())
    prev, it = math.inf, 0
    for it in range(iters):
        B = _solve_B(X, A, B, xnorm, inner=40)
        Z = B @ X
        A = _solve_A(X, Z, A, inner=40)
        rss = float(((A @ Z - X) ** 2).sum())
        if abs(prev - rss) / (prev + 1e-12) < tol and it > 8:
            break
        prev = rss
    rss = float(((A @ Z - X) ** 2).sum())
    return A, B, Z, rss, 1.0 - rss / (tss + 1e-12), it + 1


# --------------------------------------------------------------------------- #
def spatial_uniform_sample(n_fit, seed=0):
    import pyarrow.parquet as pq
    t = pq.read_table(MANIFEST, columns=["lv95_easting", "lv95_northing"])
    E = np.asarray(t.column(0), float); Nn = np.asarray(t.column(1), float)
    fin = np.isfinite(E) & np.isfinite(Nn)
    rng = np.random.default_rng(seed)
    cell = np.floor(E / 5000).astype(np.int64) * 100000 + np.floor(Nn / 5000).astype(np.int64)
    cell[~fin] = -1
    cap = max(1, n_fit // 6000 + 1)
    seen, keep = {}, []
    for i in rng.permutation(len(cell)):
        c = cell[i]
        if c < 0:
            continue
        if seen.get(c, 0) < cap:
            seen[c] = seen.get(c, 0) + 1
            keep.append(i)
            if len(keep) >= n_fit:
                break
    return np.sort(np.array(keep))


def _selftest(device):
    log(f"selftest: synthetic triangle K=3 on {device} ...")
    rng = np.random.default_rng(0)
    D = 32
    corners = rng.normal(size=(3, D)) * 5
    w = rng.dirichlet([0.4, 0.4, 0.4], size=1500)
    X = torch.tensor((w @ corners + rng.normal(scale=0.02, size=(1500, D))),
                     dtype=torch.float32, device=device)
    A, B, Z, rss, ve, its = aa_fit(X, 3, iters=120, seed=1)
    Cc = torch.tensor(corners, dtype=torch.float32, device=device)
    cost = ((Z[:, None, :] - Cc[None]) ** 2).sum(-1)
    err = float(cost.min(1).values.mean() / (Cc ** 2).sum(1).mean())
    log(f"selftest: varexp={ve:.3f} iters={its} corner-err(rel)={err:.4f}")
    assert ve > 0.95 and err < 0.02, f"AA selftest FAILED (ve={ve}, err={err})"
    log("selftest PASS — archetypes recover the convex hull")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=48,
                    help="granularity convention, not a discovery — the 2026-07-08 "
                         "K-sweep found no natural K (see module docstring + "
                         "outputs/archetypes/k_sweep/report.json)")
    ap.add_argument("--n-fit", type=int, default=40000)
    ap.add_argument("--iters", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-exemplars", type=int, default=12)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--assign-batch", type=int, default=100000)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--assign-full", action="store_true", help="HEAVY: assign all 7.2M")
    a = ap.parse_args()
    ADIR.mkdir(parents=True, exist_ok=True)
    device = resolve_device(a.device)
    log(f"device = {device}")

    if a.smoke:
        _selftest(device)
        a.k, a.n_fit, a.iters = 6, 1500, 50

    if not EMB.exists():
        log("embeddings mmap missing — selftest only."); return

    _resolve_shape()                        # N/DIM from the shape sidecar
    if interp_common.is_v2():
        interp_common.assert_v2_write_dir(str(ADIR), "archetypes")
    t0 = time.time()
    idx = spatial_uniform_sample(a.n_fit, a.seed)
    mm = interp_common.open_normed_mmap(str(OUT))
    X = torch.tensor(np.asarray(mm[np.sort(idx)], np.float32), device=device)
    log(f"fitting K={a.k} on {tuple(X.shape)} ({device}) ...")
    A, B, Z, rss, ve, its = aa_fit(X, a.k, a.iters, a.seed)
    if device.type == "cuda":
        torch.cuda.synchronize()
    log(f"fit done: varexp={ve:.3f} rss={rss:.1f} iters={its} in {time.time()-t0:.1f}s")

    A_np = A.detach().cpu().numpy()
    exemplars = {kk: [int(idx[t]) for t in np.argsort(-A_np[:, kk])[:a.n_exemplars]] for kk in range(a.k)}
    np.savez(ADIR / "archetypes.npz", Z=Z.detach().cpu().numpy().astype(np.float32),
             B=B.detach().cpu().numpy().astype(np.float32), fit_index=idx.astype(np.int64),
             A_sample=A_np.astype(np.float32))
    import pyarrow as pa, pyarrow.parquet as pq
    cols = {"global_index": idx.astype(np.int64)}
    for kk in range(a.k):
        cols[f"a{kk:02d}"] = A_np[:, kk].astype(np.float32)
    pq.write_table(pa.table(cols), ADIR / "archetype_mixture_sample.parquet")
    json.dump({"k": a.k, "n_fit": int(X.shape[0]), "iters": int(its), "device": str(device),
               "varexp": round(ve, 4), "rss": round(rss, 2), "seed": a.seed,
               "smoke": bool(a.smoke), "exemplars": exemplars},
              (ADIR / "archetype_meta.json").open("w"), indent=1)
    log(f"wrote -> {ADIR}/  (archetypes.npz, mixture_sample.parquet, meta.json)")

    if a.assign_full:
        log(f"ASSIGN-FULL on {device}: streaming 7.2M in batches of {a.assign_batch} ...")
        Zc = Z.detach()
        Afull = np.lib.format.open_memmap(ADIR / "archetype_mixture_full.npy", mode="w+",
                                          dtype=np.float16, shape=(N_ROWS, a.k))
        for s in range(0, N_ROWS, a.assign_batch):
            e = min(s + a.assign_batch, N_ROWS)
            xb = torch.tensor(np.asarray(mm[s:e], np.float32), device=device)
            Afull[s:e] = assign_mixture(xb, Zc).detach().cpu().numpy().astype(np.float16)
            if s % (a.assign_batch * 10) == 0:
                log(f"  assigned {e:,}/{N_ROWS:,}")
        Afull.flush()
        log("wrote archetype_mixture_full.npy")


if __name__ == "__main__":
    main()
