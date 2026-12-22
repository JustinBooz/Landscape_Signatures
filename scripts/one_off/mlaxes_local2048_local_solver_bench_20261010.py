#!/usr/bin/env python3
"""Passes to convergence for the local outside-W fit: the stage's subspace iteration vs. faster matrix-free solvers
(Claude, 2026-10-10; user "Can you speed it up somehow?"). Read-only on the workspace; outputs only to the log.

Context region_h5_K10 label 0, route content, rank 1, whose stage fit converged in 49 passes (release/local/.../rank1.npz).
Every variant uses local.residual_operator unchanged (one data pass per application, batch 1024) and stops on the stage's
own rule: max over the leading `rank` Ritz pairs of ||A v - theta v|| / ||A v|| <= 1e-6, A v directly evaluated.
  subspace-w : the stage's iteration (QR of P_perp A Q), block width w (stage: rank + 8)
  lobpcg-w   : block LOBPCG without preconditioner, span{X, R, P}, one operator application (on R) per pass
Reports passes, seconds, |cos| with the stage's converged vector, eigenvalue relative difference.
"""
import json, os, sys, time
from dataclasses import replace
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / 'graph_pipeline'), str(ROOT / 'scripts/one_off')]
OUT = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007'); COLD = Path('/media/jubooz/Data_1/mlaxes_local2048_release_20261007')
TOL = 1e-6; RANK = 1; MAXP = int(os.environ.get('BENCH_MAXP', '80'))
VARIANTS = os.environ.get('BENCH_VARIANTS', 'lobpcg-9,subspace-40,lobpcg-24').split(',')


def criterion(X, AX, theta, r):
    res = torch.linalg.vector_norm(AX[:, :r] - X[:, :r] * theta[:r], dim=0)
    return float((res / torch.clamp(torch.linalg.vector_norm(AX[:, :r], dim=0), min=torch.finfo(torch.float64).tiny)).max())


def rr(X, AX):
    T = X.T @ AX; T = (T + T.T) / 2; ev, U = torch.linalg.eigh(T); ev = ev.flip(0); U = U.flip(1)
    return X @ U, AX @ U, ev


def subspace(op, W, D, w, r, dev, log):
    g = torch.Generator(device=dev); g.manual_seed(0)
    from explanatory_axes.multilevel.local import project_out
    q = torch.linalg.qr(project_out(W, torch.randn((D, w), generator=g, device=dev, dtype=torch.float64)), mode='reduced')[0]
    for p in range(1, MAXP + 1):
        aq = op(q); X, AX, ev = rr(q, aq); c = criterion(X, AX, ev, r); log(p, c)
        if c <= TOL: return X[:, :r], ev[:r], p
        q = torch.linalg.qr(project_out(W, aq), mode='reduced')[0]
    return X[:, :r], ev[:r], None


def lobpcg(op, W, D, w, r, dev, log):
    from explanatory_axes.multilevel.local import project_out
    g = torch.Generator(device=dev); g.manual_seed(0)
    X = torch.linalg.qr(project_out(W, torch.randn((D, w), generator=g, device=dev, dtype=torch.float64)), mode='reduced')[0]
    AX = op(X); X, AX, ev = rr(X, AX); P = AP = None; p = 1
    c = criterion(X, AX, ev, r); log(p, c)
    while c > TOL and p < MAXP:
        R = project_out(W, AX - X * ev)                       # residuals of all w Ritz pairs
        R = R - X @ (X.T @ R)
        if P is not None: R = R - P @ (P.T @ R)
        Rq, Rr = torch.linalg.qr(R, mode='reduced'); d = torch.abs(torch.diagonal(Rr)); keep = d > 1e-12 * float(d.max())
        R = Rq[:, keep]; R = R - X @ (X.T @ R)
        if P is not None: R = R - P @ (P.T @ R)
        R = torch.linalg.qr(R, mode='reduced')[0]
        AR = op(R); p += 1
        S = [X, R] + ([P] if P is not None else []); AS = [AX, AR] + ([AP] if P is not None else [])
        S = torch.cat(S, 1); AS = torch.cat(AS, 1)
        G = S.T @ S; T = S.T @ AS; T = (T + T.T) / 2
        # S is orthonormal up to rounding; solve the generalized problem through G's Cholesky for safety
        Lc = torch.linalg.cholesky(G); Li = torch.linalg.inv(Lc)
        evs, U = torch.linalg.eigh(Li @ T @ Li.T); evs = evs.flip(0); U = (Li.T @ U).flip(1)
        Cx = U[:, :w]; Xn = S @ Cx; AXn = AS @ Cx
        k = X.shape[1]; Pn = S[:, k:] @ Cx[k:, :]; APn = AS[:, k:] @ Cx[k:, :]
        C0 = Xn.T @ Pn; Pn = Pn - Xn @ C0; APn = APn - AXn @ C0          # P orthogonal to the new X (same map on A P)
        Pq, Pr = torch.linalg.qr(Pn, mode='reduced'); dd = torch.abs(torch.diagonal(Pr))
        if bool((dd > 1e-10 * max(float(dd.max()), 1e-300)).all()):
            Pinv = torch.linalg.inv(Pr); P = Pn @ Pinv; AP = APn @ Pinv
        else:
            P = AP = None                                              # restart the conjugate direction
        X, AX, ev = rr(Xn, AXn)
        X = X; c = criterion(X, AX, ev, r); log(p, c)
    return X[:, :r], ev[:r], (p if c <= TOL else None)


def main():
    from explanatory_axes.multilevel import config as C, local as L
    from explanatory_axes.multilevel.store import Store
    from explanatory_axes.multilevel.release_utils import instrument
    torch.set_num_threads(16); dev = torch.device('cuda:0')
    gen = replace(C.generation('mlaxes_20261002'), out=OUT, cold=COLD / 'cold'); store = Store(gen)
    key = json.loads((OUT / 'release' / 'freeze.json').read_text())['primary']; state = instrument(store, key, dev)[0]
    root, contexts = L.registered_contexts(); labels = np.load(root / 'region_h5_K10.npy', mmap_mode='r')
    src = L.context_source(store, 'fit', labels, 0, batch_views=1024); print('context views', len(src.views), flush=True)
    d = OUT / 'release' / 'local' / (key[:12] + '-' + L.sha(Path(L.__file__))[:16]) / 'region_h5_K10-0-content'
    with np.load(d / 'rank1.npz') as a: ref = torch.as_tensor(a['vectors'], device=dev); ref_ev = float(a['eigenvalues'][0])
    stage_rec = json.loads((d / 'rank1.json').read_text()); print('stage fit: passes', len(stage_rec['trace']), 'eigenvalue', ref_ev, flush=True)
    calls = [0]
    def op(Y): calls[0] += 1; return L.residual_operator(src, state, Y)
    D = state.W.shape[0]; out = {}
    for v in VARIANTS:
        kind, w = v.split('-'); w = int(w); t = time.time(); calls[0] = 0
        log = lambda p, c: print(f'  {v} pass {p}: {c:.3e}', flush=True)
        X, ev, passes = (subspace if kind == 'subspace' else lobpcg)(op, state.W, D, w, RANK, dev, log)
        cos = float(torch.abs(X[:, 0] @ ref[:, 0]) / (torch.linalg.norm(X[:, 0]) * torch.linalg.norm(ref[:, 0])))
        out[v] = dict(passes=passes, operator_calls=calls[0], seconds=time.time() - t, abs_cos_vs_stage=cos, eig_rel_diff=abs(float(ev[0]) - ref_ev) / ref_ev)
        print(v, json.dumps(out[v]), flush=True)
    print(json.dumps(dict(context='region_h5_K10-0-content', rank=RANK, stage_passes=len(stage_rec['trace']), results=out)), flush=True)


if __name__ == '__main__':
    main()
