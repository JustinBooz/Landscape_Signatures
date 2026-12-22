"""Training-only dependence pilot and block freeze (amendment §4.2; block metadata of §4.3): stage `dependence`.

Amendment §4.2 (v2/multilevel_axis_amendment_20261002.md), implemented sentence by sentence:
  panel       "Use the existing uniform 65,536 fit-capture development panel, including all canonical views."
  half models "Score each panel capture with the Q=0 PCA model trained on the opposite existing half, using the smallest rank
              reaching .95 on that half's training spectrum (largest completed rank if not reached), lambda_a=.01 and the
              frozen 25% S query mask. Record that rank and completeness."
  losses      "Compute capture T and S losses and signed full-atom pooled query residuals. Express signed residuals in a
              common full-fit PCA coordinate system for diagnostics only; keep the residual norm outside it as a separate
              scalar. ... One-cell captures contribute T and the available residual diagnostics, not fabricated S."
  geography   "within each opposite-half donor panel predict a capture's fixed common-basis Q=0 visual score by the
              inverse-distance mean of its nearest 128 donor captures, excluding its entire dependence group. Use weights
              1/max(distance,1 metre), normalized over donors, and preserve coincident distinct captures. ... Repeat at 64
              and 256 donors using the same neighbor query ... Donor insufficiency is reported, never filled with query
              information."
  correlograms "For each scalar loss, the trace-normalized signed-residual vector and the trace-normalized geographic-
              residual vector, calculate training correlograms on pairs from different dependence groups. Pair panel:
              100,000 deterministic uniform ordered panel-capture pairs plus at most 100,000 hash-selected directed nearest-
              neighbor edges (up to 64 neighbors per anchor, expanded only to exclude own group). Keep the random and near-
              pair estimates separate ... Use octave distance annuli from the positive nearest-group-distance endpoint
              through the domain diameter, merging adjacent annuli until they contain 200 distinct groups at each endpoint or
              labelling them unresolved. Compute Pearson correlation for scalars and centered cross-dot-product correlation
              divided by the geometric mean endpoint residual energy for vectors. Do not standardize away source/season or
              mask effects. Zero-variance diagnostics are reported as such."
  range       "Define each diagnostic's range as the upper edge of the last resolved annulus with |correlation|>.1, provided
              at least three subsequent resolved annuli remain <=.1. If all resolved annuli are below .1, use the first
              resolved annulus's upper edge, not zero. If the sequence does not close within observed distances, range is
              unresolved. Use the largest closed range over the diagnostics, neighbor counts and two pair designs; publish
              all curves."
  freeze      "Freeze b as that largest range, and B=max(10 km,2b) before architecture/ridge/head selection. If any
              nonconstant diagnostic lacks a closed, adequately supported range, retain B=10 km only as a descriptive
              scaffold, mark dependence unresolved, and withhold independence-based promotion. This does not stop fitting,
              scoring or reporting continuous effects. Never revisit b to make a candidate pass."
Amendment §4.3 (block metadata): "At side lengths B/2, B and 2B (lower bound 5 km), use four LV95 grid origins: (0,0),
(B'/2,0), (0,B'/2), (B'/2,B'/2) for each B'. Assign each whole dependence group by its median coordinate. Report route
extents and cross-block mass; keep whole-group outcomes together. Missing-coordinate groups remain separate group-only
units and are disclosed; they do not acquire geographic independence from an invented coordinate."

Readings adopted where the text is under-determined (each is recorded in dependence.json under `readings`, with its
alternative; alternatives are kept computable from the saved arrays where that is cheap):
  rank        the smallest H with R(H) = 1 - (tr S_half - sum_{j<=H} lambda_j) / D_half >= .95; S_half the half's cell-centred
              second moment, D_half = A_half||x - mu_half||^2 (amendment §3's R_T on the half's own training data).
  common basis the cell-centred full-fit basis of moments.spectra at its largest stored rank.
  residual    per view the mean over its S query cells of (x_ic - mu_c - W a_i), a_i from the context cells only
              (kappa = 64/|context|, R52); capture = equal-weight mean over its task-eligible views.
  score       per view W_fit^T (p_i - mean_E mu_c,fit) / (1 + kappa_i lambda_a) with all usable cells; capture = equal-weight
              mean over its supported views.
  status      a diagnostic lacks a closed range when none of its curves (pair designs, donor counts) closes; the stricter
              alternative (every curve must close) is reported beside it and never used.

Units of work (resumable, each with its own record under out/dependence/): the two half eigendecompositions
(moments.eig_unit: eig_<half>_cell.json), the endpoint measurement (endpoints.json) and the two scoring passes
(score_<half>.json). The correlograms, ranges, blocks and tables are recomputed from them (seconds to minutes).
Nothing here reads selection, calibration or test tokens or losses: the panel is the development sample of the fit
partition; the block table uses ledger coordinates only.
"""
from __future__ import annotations
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from . import config as C
from . import schema as S
from .store import (StageRefused, require, log, atomic_json, atomic_npz, atomic_npy, digest, sha, fast_identity,
                    same_identity, rss_gb, stream as hstream, MODULE_DIR)

CELLS = C.CELLS
RULE = C.CONTRACT['dependence_pilot']['value']                 # amendment §4.2 numbers (bound by the stage receipt)
BLOCK = C.CONTRACT['block_rule']['value']                      # amendment §4.2-4.3
LAMBDA_A = float(RULE['lambda_a'])                             # .01
DONORS = sorted(int(k) for k in RULE['donors'])                # 64, 128, 256 (128 registered; 64 and 256 its repeats)
PAIRS_RANDOM = int(RULE['pairs_random'])                       # 100,000 uniform ordered panel-capture pairs
PAIRS_NEAR_MAX = int(RULE['pairs_near_max'])                   # at most 100,000 directed nearest-neighbour edges
NEAR_NEIGHBORS = int(RULE['near_neighbors'])                   # up to 64 other-group neighbours per anchor
ANNULUS_GROUPS = int(RULE['annulus_groups'])                   # 200 distinct groups at each endpoint
CORR_THRESHOLD = float(RULE['corr_threshold'])                 # .1
CLOSING_ANNULI = int(RULE['closing_annuli'])                   # three subsequent resolved annuli
TARGET = float(C.CONTRACT['fidelity_target']['value'])         # .95
LENGTH_PAIRS = int(C.CONTRACT['length_pairs']['value'])        # amendment §2.1: the existing 100,000 random fit-capture pairs
LOWER_PCT, UPPER_PCT = 10, 90                                  # amendment §2.1: endpoints bracket these percentiles
B_FLOOR_M = 10_000.0                                           # amendment §4.2: B = max(10 km, 2 b)
MIN_SIDE_M = float(BLOCK['min_side_m'])                        # amendment §4.3: lower bound 5 km
DONOR_MIN_DISTANCE_M = 1.0                                     # amendment §4.2: weights 1 / max(distance, 1 metre)
SIDES = ('half', 'B', 'double')                                # B/2, B, 2B
ORIGINS = 4
HALVES = (('fitA', 0), ('fitB', 1))                            # stream name, half code of its training captures (R14, R77)
PURPOSES = dict(random_first='dependence-pairs-first', random_second='dependence-pairs-second',
                near='dependence-near-edges', length_a='length-pairs-a', length_b='length-pairs-b',
                untrained='dependence-untrained', permuted='dependence-permuted')
# engineering (never estimands)
VIEW_BATCH = 2048              # views per batch: bounds the dense V x D float32 block (268 MB at D = 32,768)
ROW_CHUNK = 2048               # capture rows per float64 block of a vector diagnostic
PAIR_CHUNK = 4096              # pairs per gather of a vector diagnostic
CONTROL_VIEWS = 256            # views of the control sample: the first whole-capture batches holding at least this many
TOL = 1e-12                    # relative variance at or below this is zero variance (float64 sums)
BLOCK_OFFSET = 1 << 20         # block index offset of the packed id ((ix + offset) << 32 | (iy + offset))
UNTIL = 'MLAXES_DEPENDENCE_UNTIL'      # optional: 'bases' or 'scores' stops after those units, without a receipt
assert 'max(10 km' in BLOCK['side'], 'the block-side rule of CONTRACT block_rule changed: B_FLOOR_M implements max(10 km, 2 b)'


def code_sha():
    """sha256 of this file: bound by the endpoint and scoring unit records (an edit here recomputes them)."""
    return sha(Path(__file__))


def engine_sha():
    """sha256 of model.py: the scoring units take their losses and coefficients from it (token_T_losses, S_task_losses,
    view_solve), so a changed engine never reuses a stored scoring pass."""
    return sha(MODULE_DIR / 'model.py')


# ============================================================================================================ batches
def select_tokens(b, keep):
    """The schema.ViewBatch of the tokens `keep` (bool per token): |E_i| and the bits follow the kept tokens, views left
    without a token are dropped. Returns (batch, index of the kept views in b)."""
    keep = np.asarray(keep, bool)
    tv = np.asarray(b.tok_view, np.int64)[keep]
    cnt = np.bincount(tv, minlength=b.n_views)
    has = cnt > 0
    vid = np.flatnonzero(has)
    remap = np.cumsum(has) - 1
    lens = np.diff(np.asarray(b.indptr, np.int64))
    kz = np.repeat(keep, lens)
    tc = np.asarray(b.tok_cell)[keep]
    nv = remap[tv]
    bits = np.zeros(len(vid), np.uint64)
    np.bitwise_or.at(bits, nv, np.left_shift(np.uint64(1), tc.astype(np.uint64)))
    out = S.ViewBatch(rows=np.asarray(b.rows)[vid], capture=np.asarray(b.capture)[vid], omega=np.asarray(b.omega)[vid],
                      n_cells=cnt[vid].astype(np.int16), bits=bits, tok_view=nv.astype(np.int32), tok_cell=tc,
                      indptr=np.concatenate([[0], np.cumsum(lens[keep])]).astype(np.int64), idx=np.asarray(b.idx)[kz],
                      val=np.asarray(b.val)[kz], coords=None if b.coords is None else np.asarray(b.coords)[vid], dim=b.dim)
    return out, vid


def select_views(b, mask):
    """The views `mask` (bool per view) of a batch with all their tokens."""
    return select_tokens(b, np.asarray(mask, bool)[np.asarray(b.tok_view, np.int64)])[0]


def concat_batches(bs):
    """One ViewBatch from several (views and tokens in the given order)."""
    if len(bs) == 1:
        return bs[0]
    voff = np.cumsum([0] + [b.n_views for b in bs])
    zoff = np.cumsum([0] + [len(b.idx) for b in bs])
    cat = lambda f, dt=None: np.concatenate([np.asarray(getattr(b, f)) if dt is None else np.asarray(getattr(b, f), dt)
                                             for b in bs])
    return S.ViewBatch(rows=cat('rows'), capture=cat('capture'), omega=cat('omega'), n_cells=cat('n_cells'),
                       bits=cat('bits', np.uint64),
                       tok_view=np.concatenate([np.asarray(b.tok_view, np.int64) + voff[k] for k, b in enumerate(bs)]).astype(np.int32),
                       tok_cell=cat('tok_cell'),
                       indptr=np.concatenate([np.zeros(1, np.int64)] + [np.asarray(b.indptr, np.int64)[1:] + zoff[k]
                                                                         for k, b in enumerate(bs)]),
                       idx=cat('idx'), val=cat('val'),
                       coords=None if any(b.coords is None for b in bs) else cat('coords'), dim=bs[0].dim)


def whole_capture_batches(batches, caps, nviews, max_views=VIEW_BATCH, info=None):
    """Re-batch a view-major stream so that every delivered batch holds whole captures (the capture-level residual norm
    needs all task-eligible views of a capture together; a capture's views are not always adjacent in archive order).
    caps: sorted capture ids to deliver; nviews: their canonical supported view counts. Views of a capture cut by a batch
    boundary are held (sparse tokens, host memory) and delivered at the end. Refused unless the stream holds every view of
    every delivered capture exactly once."""
    caps, nviews = np.asarray(caps, np.int64), np.asarray(nviews, np.int64)
    seen = np.zeros(len(caps), np.int64)
    held = []
    info = {} if info is None else info
    info.update(source_batches=0, held_views=0, held_captures=0)
    for b in batches:
        info['source_batches'] += 1
        if not len(caps):
            continue
        cap = np.asarray(b.capture, np.int64)
        k = np.minimum(np.searchsorted(caps, cap), len(caps) - 1)
        want = caps[k] == cap
        if not want.any():
            continue
        cnt = np.bincount(k[want], minlength=len(caps))
        seen += cnt
        whole = want & (cnt[k] == nviews[k])
        part = want & ~whole
        if whole.all():
            yield b
        elif whole.any():
            yield select_views(b, whole)
        if part.any():
            held.append(select_views(b, part))
    if held:
        h = concat_batches(held)
        k = np.searchsorted(caps, np.asarray(h.capture, np.int64))
        cnt = np.bincount(k, minlength=len(caps))
        require(bool(np.all(cnt[k] == nviews[k])), 'dependence: a panel capture reaches the scoring pass without all its views')
        uk = np.unique(k)
        chunk = (np.cumsum(cnt[uk]) - cnt[uk]) // int(max_views)
        lut = np.zeros(len(caps), np.int64)
        lut[uk] = chunk
        info.update(held_views=int(h.n_views), held_captures=int(len(uk)))
        for c in range(int(chunk.max()) + 1):
            yield select_views(h, lut[k] == c)
    require(np.array_equal(seen, nviews), 'dependence: the batch stream does not hold every view of the panel captures '
                                          'exactly once')


def pooled_dense(b, device, dtype):
    """(V, D) p_i = mean over the batch's tokens of x_ic (no centring), densified; the division in float64, the block in
    `dtype` (the engine's pooled vector, solver 2.3, for an arbitrary token subset)."""
    import torch
    V, D = int(b.n_views), int(b.dim)
    v = np.repeat(np.asarray(b.tok_view, np.int64), np.diff(np.asarray(b.indptr, np.int64)))
    key = torch.as_tensor(v * D + np.asarray(b.idx, np.int64), device=device)
    val = torch.as_tensor(np.asarray(b.val, np.float64) / np.asarray(b.n_cells, np.float64)[v], device=device)
    return torch.zeros(V * D, dtype=dtype, device=device).index_add_(0, key, val.to(dtype)).view(V, D)


def reassign_positions(b, purpose=PURPOSES['permuted']):
    """Permuted-position control: the tokens of each view reassigned among the view's own usable positions by a hashed
    permutation (store.stream on 64 * global_index + cell); footprints and values unchanged."""
    tv = np.asarray(b.tok_view, np.int64)
    cell = np.asarray(b.tok_cell, np.int64)
    key = hstream(purpose, (np.asarray(b.rows, np.int64)[tv] * 64 + cell).astype(np.uint64))
    new = np.empty_like(cell)
    new[np.lexsort((key, tv))] = cell[np.lexsort((cell, tv))]      # the token with the j-th smallest hash takes the j-th cell
    return S.ViewBatch(rows=b.rows, capture=b.capture, omega=b.omega, n_cells=b.n_cells, bits=b.bits, tok_view=b.tok_view,
                       tok_cell=new.astype(np.int8), indptr=b.indptr, idx=b.idx, val=b.val, coords=b.coords, dim=b.dim)


# ============================================================================================================ half models
def half_rank(w, trace_s, d_half, k_vectors, target=TARGET, rungs=()):
    """Rank of a half model (amendment §4.2: "the smallest rank reaching .95 on that half's training spectrum (largest
    completed rank if not reached)"): the smallest H with R(H) = 1 - (tr S - sum_{j<=H} lambda_j) / D_half >= target, where
    S is the half's cell-centred second moment (eigenvalues w, descending) and D_half = A_half||x - mu_half||^2 its
    capture-weighted globally centred variance (amendment §3's R_T on the half's own training data). When that rank lies
    beyond the k_vectors computed eigenvectors, the largest completed rank k_vectors is used and the model is recorded as
    incomplete. A rank of 0 (the cell means alone reach the target) is raised to 1: a PCA model needs a direction; the
    needed rank stays recorded. `rungs`: the registered H rungs, for the alternative reading (smallest rung reaching it)."""
    w = np.asarray(w, np.float64)
    out = dict(target=float(target), trace_cell_centred=float(trace_s), D_half=float(d_half), k_vectors=int(k_vectors))
    if not (np.isfinite(d_half) and d_half > TOL):
        out.update(rank=int(k_vectors), needed=None, reached=False, defined=False,
                   note='D_half is zero within tolerance: the retention is undefined; the largest completed rank is used')
        return out
    ret = 1.0 - (float(trace_s) - np.concatenate([[0.0], np.cumsum(w)])) / float(d_half)      # R(H), H = 0..D
    hit = np.flatnonzero(ret >= target)
    needed = int(hit[0]) if hit.size else None
    reached = needed is not None and needed <= k_vectors
    rank = max(1, needed) if reached else int(k_vectors)
    rung = next((int(h) for h in sorted(rungs) if h <= k_vectors and h < len(ret) and ret[h] >= target), None)
    out.update(rank=int(rank), needed=needed, reached=bool(reached), defined=True, retention_at_rank=float(ret[rank]),
               framing_baseline=float(ret[0]), retention_at_k_vectors=float(ret[min(k_vectors, len(ret) - 1)]),
               alternative_smallest_registered_rung=rung,
               note=None if reached else 'the target is not reached within the computed eigenvectors: largest completed rank')
    return out


def penalties(model):
    """Q = 0 scoring penalties: lambda_a = .01 (amendment §4.2); the other terms do not exist at Q = 0 without heads."""
    return model.Penalties(alpha=0.0, lambda_a=LAMBDA_A, lambda_q=LAMBDA_A, lambda_B=0.0, lambda_f=0.0)


class Basis:
    """A Q = 0 PCA scoring model on a device: orthonormal W (D, H) with its training means (State of model.py) and the GEMM
    copy of W. Used for the two half models and for the fixed full-fit common basis."""

    def __init__(self, name, W, mom, device, gemm, info=None, ident_sha=None):
        import torch
        from . import model
        t = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float64, device=device)
        self.name, self.info, self.ident_sha = name, dict(info or {}), ident_sha
        self.W, self.mu_c, self.mu, self.pi = t(W), t(mom['mu_c']), t(mom['mu']), t(mom['pi'])
        self.H = int(self.W.shape[1])
        self.state = model.State(W=self.W, B=torch.zeros(CELLS, self.H, 0, dtype=torch.float64, device=device),
                                 mu_c=self.mu_c, mu=self.mu, pi=self.pi, pen=penalties(model), heads=None)
        self.Wg = self.W.to(gemm)
        self.unobserved = S.pack_bits((np.asarray(mom['pi'], np.float64) <= 0)[None])[0]     # cells never seen in training


def orthonormal(D, H, purpose, block=256):
    """Hashed random orthonormal D x H (untrained control): QR of counter-based Gaussian draws (store.stream), generated in
    column blocks."""
    from . import moments as MO
    Z = np.empty((D, H))
    for a in range(0, H, block):
        b = min(H, a + block)
        Z[:, a:b] = MO.gaussian(f'{purpose}|D={D}|H={H}|{a}', D * (b - a)).reshape(D, b - a)
    return np.linalg.qr(Z)[0]


def _capture_mean(x, ci, n, nc):
    import torch
    out = torch.zeros((nc,) + tuple(x.shape[1:]), dtype=torch.float64, device=x.device).index_add_(0, ci, x.to(torch.float64))
    return out / (n if x.dim() == 1 else n[:, None])


def score_batch(b, qbits, hm, fit, cross, gemm):
    """Per-capture results of one whole-capture batch scored by the half model `hm` (the opposite half's Q = 0 PCA model):
      t, d1, d0   capture T loss and the constant-model losses (mean_E||x - mu_c||^2, mean_E||x - mu||^2), equal-weight
                  means over the capture's supported views (model.token_T_losses);
      s, s0       capture S loss and its constant-model loss over the task-eligible views (model.S_task_losses on the
                  frozen 25 % query cells; NaN when the capture has no task: "not fabricated S");
      resid_sq    ||rbar_p||^2 of the signed full-atom pooled query residual rbar_p = mean over task-eligible views of
                  mean_{Q_i}(x_ic - mu_c - W a_i), a_i from the context cells only (model.view_solve, kappa = 64/|C_i|);
      coord       W_fit^T rbar_p, its coordinates in the common full-fit basis (diagnostics only), and resid_in_sq = ||coord||^2;
      score       the fixed common-basis Q = 0 visual score: equal-weight mean over the supported views of
                  W_fit^T (p_i - mean_E mu_c,fit) / (1 + kappa_i lambda_a) (model.view_solve on the full-fit state).
    The residual norm is that of the capture-level vector: rbar_p = Pbar_p - W abar_p with Pbar_p the mean pooled centred
    query vector and abar_p the mean coefficient, so ||rbar_p||^2 = ||Pbar_p||^2 - 2 (W^T Pbar_p).abar_p + ||abar_p||^2."""
    import torch
    from . import model
    F64 = torch.float64
    dev = hm.W.device
    D = int(b.dim)
    tb = model.as_torch(b, dev)
    cap = np.asarray(b.capture, np.int64)
    ucap, ci_np = np.unique(cap, return_inverse=True)
    nc = len(ucap)
    ci = torch.as_tensor(ci_np, device=dev)
    nv = torch.bincount(ci, minlength=nc).to(F64)
    T = model.token_T_losses(tb, hm.W, hm.mu_c, hm.mu, gemm=gemm)
    st = model.S_task_losses(tb, hm.state, qbits, 'kappa', gemm=gemm)
    el = st['eligible']
    ne = torch.zeros(nc, dtype=F64, device=dev).index_add_(0, ci, el.to(F64))
    nan = torch.full((nc,), float('nan'), dtype=F64, device=dev)
    task = lambda x: torch.where(ne > 0, torch.zeros(nc, dtype=F64, device=dev).index_add_(
        0, ci, torch.where(el, x, torch.zeros_like(x))) / ne.clamp(min=1), nan)
    K = int(fit.W.shape[1])
    out = dict(capture=ucap, n_views=nv.cpu().numpy().astype(np.int64), n_views_s=ne.cpu().numpy().astype(np.int64),
               t=_capture_mean(T['t'], ci, nv, nc).cpu().numpy(), d1=_capture_mean(T['d1'], ci, nv, nc).cpu().numpy(),
               d0=_capture_mean(T['d0'], ci, nv, nc).cpu().numpy(), s=task(st['s']).cpu().numpy(),
               s0=task(st['s0']).cpu().numpy())
    ext = (np.asarray(b.bits, np.uint64) & hm.unobserved) != 0
    out['n_extrapolated'] = np.bincount(ci_np, weights=ext, minlength=nc).astype(np.int64)
    resid_sq = torch.full((nc,), float('nan'), dtype=F64, device=dev)
    coord = torch.full((nc, K), float('nan'), dtype=F64, device=dev)
    el_np = el.cpu().numpy()
    if el_np.any():
        tv = np.asarray(b.tok_view, np.int64)
        inq = (np.right_shift(np.asarray(qbits, np.uint64)[tv], np.asarray(b.tok_cell).astype(np.uint64)) & np.uint64(1)).astype(bool)
        bq, vq = select_tokens(b, inq & el_np[tv])
        bc, vc = select_tokens(b, ~inq & el_np[tv])
        require(np.array_equal(vq, vc), 'dependence: context and query views differ')
        a = model.view_solve(bc, hm.state, 'kappa', gemm=gemm)                       # (Ve, H): context cells only, f = 0
        Pq = pooled_dense(bq, dev, gemm)
        mq = torch.as_tensor(S.unpack_bits(bq.bits), device=dev).to(gemm)
        Pq.addmm_(mq / mq.sum(1, keepdim=True), hm.mu_c.to(gemm), alpha=-1.0)        # p~_i^Q = mean_Q (x - mu_c)
        cq = ci[torch.as_tensor(vq, device=dev)]
        has = ne > 0
        me = ne.clamp(min=1)
        Pbar = torch.zeros(nc, D, dtype=gemm, device=dev).index_add_(0, cq, Pq)
        Pbar /= me.to(gemm)[:, None]
        abar = torch.zeros(nc, hm.H, dtype=F64, device=dev).index_add_(0, cq, a) / me[:, None]
        y = (Pbar @ hm.Wg).to(F64)
        psq = torch.cat([(Pbar[r0:r0 + 256].to(F64) ** 2).sum(1) for r0 in range(0, nc, 256)])
        full = psq - 2.0 * (y * abar).sum(1) + (abar * abar).sum(1)
        cd = (Pbar @ fit.Wg).to(F64) - abar @ cross
        resid_sq = torch.where(has, full, resid_sq)
        coord = torch.where(has[:, None], cd, coord)
        out['theta_context'] = a
        out['eligible_views'] = vq
    theta = model.view_solve(tb, fit.state, 'kappa', gemm=gemm)                      # (V, K): visual-only, all usable cells
    out.update(resid_sq=resid_sq.cpu().numpy(), coord=coord, resid_in_sq=(coord * coord).sum(1).cpu().numpy(),
               score=_capture_mean(theta, ci, nv, nc), s_view=st['s'], t_view=T['t'])
    return out


def control_batch(b, qbits, hm, gemm):
    """Evaluation guards on one whole-capture batch (hard rule: untrained, constant and permuted-position controls are
    scored before any metric is read): capture-weighted mean T and S of the half model, of the constant model (mu_c only:
    d1, s0), of an untrained model (hashed random orthonormal W of the same H) and of the half model with the positions
    of each view's tokens reassigned. The scoring code consumes the model iff the fitted T lies below the others."""
    import torch
    from . import model
    dev = hm.W.device
    cap = np.asarray(b.capture, np.int64)
    _, ci = np.unique(cap, return_inverse=True)
    nvc = np.bincount(ci)[ci].astype(np.float64)

    def means(batch, W, state):
        tb = model.as_torch(batch, dev)
        T = model.token_T_losses(tb, W, hm.mu_c, hm.mu, gemm=gemm)
        st = model.S_task_losses(tb, state, qbits, 'kappa', gemm=gemm)
        w = 1.0 / nvc
        el = st['eligible'].cpu().numpy()
        nec = np.bincount(ci, weights=el, minlength=ci.max() + 1)[ci]
        ws = np.where(el, 1.0 / np.maximum(nec, 1), 0.0)
        f = lambda x, ww: float(np.nansum(x.cpu().numpy() * ww) / max(ww.sum(), 1e-300)) if ww.sum() > 0 else None
        return dict(T=f(T['t'], w), T_constant=f(T['d1'], w), S=f(st['s'], ws), S_constant=f(st['s0'], ws))

    fitted = means(b, hm.W, hm.state)
    Wr = torch.as_tensor(orthonormal(int(b.dim), hm.H, PURPOSES['untrained']), dtype=torch.float64, device=dev)
    untrained = means(b, Wr, model.State(W=Wr, B=hm.state.B, mu_c=hm.mu_c, mu=hm.mu, pi=hm.pi, pen=penalties(model), heads=None))
    del Wr
    permuted = means(reassign_positions(b), hm.W, hm.state)
    out = dict(views=int(b.n_views), captures=int(ci.max() + 1), rank=hm.H,
               fitted=dict(T=fitted['T'], S=fitted['S']), constant=dict(T=fitted['T_constant'], S=fitted['S_constant']),
               untrained=dict(T=untrained['T'], S=untrained['S']), permuted_position=dict(T=permuted['T'], S=permuted['S']),
               purposes=dict(untrained=PURPOSES['untrained'], permuted=PURPOSES['permuted']),
               note=f'control sample: the first whole-capture batches of the scoring pass holding at least {CONTROL_VIEWS} '
                    'views (all of them when the pass is smaller), scored before any other metric; capture-weighted means; '
                    'the Q = 0 model has no configuration field, so positions enter through mu_c only')
    out['consumes_model'] = bool(fitted['T'] < untrained['T'] and fitted['T'] < fitted['T_constant'])
    return out


def score_panel(batches, views, hm, fit, caps, nviews, gemm, on_batch=None):
    """One pass over the panel archive for the half model `hm`: per-capture arrays (order of caps) and the controls.
    batches: iterable of schema.ViewBatch covering the panel views; views: the panel views table (global_index,
    s25_query_bits) for the frozen query cells."""
    import torch
    gi = views['global_index'].to_numpy(np.int64)
    qall = views['s25_query_bits'].to_numpy(np.uint64)
    n, K = len(caps), int(fit.W.shape[1])
    f = lambda: np.full(n, np.nan)
    out = dict(t=f(), d1=f(), d0=f(), s=f(), s0=f(), resid_sq=f(), resid_in_sq=f(), n_views=np.zeros(n, np.int64),
               n_views_s=np.zeros(n, np.int64), n_extrapolated=np.zeros(n, np.int64))
    coord = np.full((n, K), np.nan, np.float32)
    score = np.full((n, K), np.nan, np.float32)
    cross = hm.W.T @ fit.W                                             # (H, K) float64: W_half^T W_fit
    info = dict(batches=0, views=0, tokens=0, nnz=0)

    def query_bits(b):
        k = np.searchsorted(gi, np.asarray(b.rows, np.int64))
        require(bool(np.all(k < len(gi))) and np.array_equal(gi[np.minimum(k, len(gi) - 1)], np.asarray(b.rows, np.int64)),
                'dependence: batch rows missing from the panel views')
        return qall[k]

    def check(bs):
        cb = concat_batches(bs)
        c = control_batch(cb, query_bits(cb), hm, gemm)
        require(c['consumes_model'], f'dependence: the {hm.name} model does not beat the untrained and constant controls on '
                                     f'T ({c}); the scoring would not consume the model')
        return c

    def consume(b):
        r = score_batch(b, query_bits(b), hm, fit, cross, gemm)
        pos = np.searchsorted(caps, r['capture'])
        for key in out:
            out[key][pos] = r[key]
        coord[pos] = r['coord'].to(torch.float32).cpu().numpy()
        score[pos] = r['score'].to(torch.float32).cpu().numpy()
        info['batches'] += 1
        info['views'] += int(b.n_views); info['tokens'] += int(b.n_tokens); info['nnz'] += int(len(b.idx))
        if on_batch:
            on_batch(info)

    controls, pending = None, []
    for b in whole_capture_batches(batches, caps, nviews, VIEW_BATCH, info):
        if controls is not None:
            consume(b)
            continue
        pending.append(b)                                              # controls first: no metric is read before them
        if sum(x.n_views for x in pending) >= CONTROL_VIEWS:
            controls = check(pending)
            for x in pending:
                consume(x)
            pending = []
    if pending:
        controls = check(pending)
        for x in pending:
            consume(x)
    require(bool(np.all(out['n_views'] == nviews)), 'dependence: a panel capture was not scored on all its views')
    return out, coord, score, controls, info


# ============================================================================================================ geometry
def pct(x, q):
    """Percentile by the inverse CDF, lower value (the rule of the geo_facts diagnostic, unit weights); None when empty."""
    x = np.sort(np.asarray(x, np.float64), kind='stable')
    if not x.size:
        return None
    cw = np.cumsum(np.ones(len(x)))
    cw /= cw[-1]
    return float(x[min(len(x) - 1, int(np.searchsorted(cw, q / 100.0, side='left')))])


def power_of_two(x, up):
    """The power of two (metres) at or above (up) / at or below x."""
    k = math.ceil(math.log2(x)) if up else math.floor(math.log2(x))
    v = 2.0 ** k
    if up and v / 2 >= x:
        v /= 2
    if not up and v * 2 <= x:
        v *= 2
    return float(v)


def nearest_other_group(xy, group, workers=1, ks=(8, 64, 512, 4096)):
    """Distance from every point to the nearest point of another dependence group (amendment §2.1: "by an exact spatial
    index, expanding neighbor searches until another group is found"; zero distances are returned as zero): k-d tree
    with growing k, the last round k = largest remaining own-group size + 1, which always contains another group when one
    exists. Returns (d, rounds); d = inf when no other group exists."""
    from scipy.spatial import cKDTree
    xy = np.asarray(xy, np.float64)
    n = len(xy)
    d = np.full(n, np.inf)
    rounds = []
    if n < 2:
        return d, rounds
    tree = cKDTree(xy)
    gsize = np.bincount(group)[group]
    todo = np.arange(n)
    for k in list(ks) + [None]:
        if not len(todo):
            break
        if k is None:
            k = int(gsize[todo].max()) + 1
        k = int(min(k, n))
        step = int(min(400000, max(256, 64_000_000 // k)))                 # bounds a round's neighbour arrays to about 1 GB
        for a in range(0, len(todo), step):
            ix = todo[a:a + step]
            dist, nb = tree.query(xy[ix], k=k, workers=workers)
            if k == 1:
                dist, nb = dist[:, None], nb[:, None]
            d[ix] = np.where(group[nb] != group[ix][:, None], dist, np.inf).min(1)
        left = todo[~np.isfinite(d[todo])]
        rounds.append(dict(k=k, queried=int(len(todo)), unresolved=int(len(left))))
        if k >= n:
            break
        todo = left
    return d, rounds


def diameter(xy):
    """Largest pairwise distance of a point set, exactly: it is attained between vertices of the convex hull."""
    xy = np.unique(np.asarray(xy, np.float64), axis=0)
    if len(xy) < 2:
        return 0.0
    try:
        from scipy.spatial import ConvexHull
        v = xy[ConvexHull(xy).vertices]
    except Exception:                         # degenerate input (collinear or fewer than three points)
        v = xy if len(xy) <= 4096 else xy[[0, -1]]         # a collinear set: its lexicographic extremes
    best, step = 0.0, max(1, 20_000_000 // len(v))
    for a in range(0, len(v), step):
        best = max(best, float(np.hypot(v[a:a + step, None, 0] - v[None, :, 0], v[a:a + step, None, 1] - v[None, :, 1]).max()))
    return best


def measure_endpoints(xy, group, workers=1):
    """Amendment §2.1 endpoints and the domain diameter from the supported fit captures with known coordinates (xy in
    capture_id order, group = dense dependence-group index): the lower endpoint is the power of two at or below the 10th
    percentile of positive nearest-other-group distances, the upper endpoint the power of two at or above the 90th
    percentile of positive distances of the existing deterministic 100,000 random fit-capture pairs (purposes
    length-pairs-a / length-pairs-b, index into the fit captures in capture_id order). "If no positive distance exists,
    mark the corresponding endpoint unavailable." """
    xy = np.asarray(xy, np.float64)
    n = len(xy)
    d, rounds = nearest_other_group(xy, group, workers)
    pos = np.isfinite(d) & (d > 0)
    p_lo = pct(d[pos], LOWER_PCT)
    out = dict(captures=int(n), groups=int(group.max() + 1) if n else 0,
               nearest_other_group=dict(positive=int(pos.sum()), zero_distance=int((d == 0).sum()),
                                        no_other_group=int((~np.isfinite(d)).sum()),
                                        percentiles={str(q): pct(d[pos], q) for q in (1, 5, 10, 25, 50, 75, 90, 95, 99)},
                                        search_rounds=rounds),
               lower_percentile_m=p_lo, lower_endpoint_m=None if p_lo is None else power_of_two(p_lo, up=False))
    dp = np.zeros(0)
    if n >= 2:
        c = np.arange(LENGTH_PAIRS, dtype=np.uint64)
        ia = (hstream(PURPOSES['length_a'], c) % np.uint64(n)).astype(np.int64)
        ib = (hstream(PURPOSES['length_b'], c) % np.uint64(n)).astype(np.int64)
        keep = ia != ib
        dp = np.hypot(*(xy[ia[keep]] - xy[ib[keep]]).T)
        dp = dp[dp > 0]
    p_hi = pct(dp, UPPER_PCT)
    out.update(random_pairs=dict(pairs=int(len(dp)), percentiles={str(q): pct(dp, q) for q in (10, 50, 90)},
                                 purposes=[PURPOSES['length_a'], PURPOSES['length_b']]),
               upper_percentile_m=p_hi, upper_endpoint_m=None if p_hi is None else power_of_two(p_hi, up=True),
               domain_diameter_m=diameter(xy) if n else 0.0)
    return out


def octave_edges(lower, diam):
    """Octave annulus edges lower * 2^k from the lower endpoint through the domain diameter (the last edge is the first
    at or beyond it); annulus k is (edge_k, edge_k+1]."""
    n = 1
    while lower * 2.0 ** n < diam:
        n += 1
    return lower * 2.0 ** np.arange(n + 1)


def nearest_other(xy_q, g_q, xy_t, g_t, k, workers=1):
    """For each query point its up to k nearest tree points of other dependence groups, in order of (distance, tree index):
    exact k-d tree queries whose neighbour count grows only as far as needed to pass over own-group points ("expanded only
    to exclude own group") and to hold every point tied with the k-th one (so the cut among equidistant points is by tree
    index, never by the index's internals); coincident distinct points are kept. Returns (index (m, k), -1 = none;
    distance (m, k), inf = none; rounds)."""
    from scipy.spatial import cKDTree
    xy_q, xy_t = np.asarray(xy_q, np.float64), np.asarray(xy_t, np.float64)
    m, nt = len(xy_q), len(xy_t)
    nb = np.full((m, k), -1, np.int64)
    dd = np.full((m, k), np.inf)
    rounds = []
    if m == 0 or nt == 0:
        return nb, dd, rounds
    tree = cKDTree(xy_t)
    todo = np.arange(m)
    kk = int(min(nt, k + 2))                  # k others, the query point itself when it is a tree point, one witness beyond
    while len(todo):
        step = max(64, 32_000_000 // kk)
        left = []
        for a in range(0, len(todo), step):
            ix = todo[a:a + step]
            dist, idx = tree.query(xy_q[ix], k=kk, workers=workers)
            if kk == 1:
                dist, idx = dist[:, None], idx[:, None]
            o = np.lexsort((idx, dist), axis=1)
            dist, idx = np.take_along_axis(dist, o, 1), np.take_along_axis(idx, o, 1)
            other = g_t[idx] != g_q[ix][:, None]
            rank = np.cumsum(other, 1) - 1
            kth = np.where(other & (rank == k - 1), dist, np.inf).min(1)        # distance of the k-th other-group point
            done = (dist[:, -1] > kth) | (kk >= nt)                           # k found and its ties are all in hand
            r, c = np.nonzero(other & (rank < k) & done[:, None])
            nb[ix[r], rank[r, c]] = idx[r, c]
            dd[ix[r], rank[r, c]] = dist[r, c]
            left.append(ix[~done])
        todo = np.concatenate(left)
        rounds.append(dict(k=kk, unresolved=int(len(todo))))
        kk = int(min(nt, 2 * kk))
    return nb, dd, rounds


def random_pairs(n):
    """100,000 deterministic uniform ordered pairs of panel rows (with replacement; store.stream)."""
    c = np.arange(PAIRS_RANDOM, dtype=np.uint64)
    if n == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return ((hstream(PURPOSES['random_first'], c) % np.uint64(n)).astype(np.int64),
            (hstream(PURPOSES['random_second'], c) % np.uint64(n)).astype(np.int64))


def near_edges(xy, group, known, workers=1):
    """Directed nearest-neighbour edges anchor -> each of its up to 64 nearest panel captures of other dependence groups;
    when more than 100,000 exist, the 100,000 with the smallest store.stream draw of the edge counter 64 * anchor row +
    neighbour rank are kept. Returns (anchor rows, neighbour rows, distances, info)."""
    rows = np.flatnonzero(known)
    nb, dd, rounds = nearest_other(xy[rows], group[rows], xy[rows], group[rows], NEAR_NEIGHBORS, workers)
    a, r = np.nonzero(nb >= 0)
    i, j, dist = rows[a], rows[nb[a, r]], dd[a, r]
    counter = (i.astype(np.uint64) * np.uint64(NEAR_NEIGHBORS) + r.astype(np.uint64))
    total = len(i)
    if total > PAIRS_NEAR_MAX:
        keep = np.sort(np.lexsort((counter, hstream(PURPOSES['near'], counter)))[:PAIRS_NEAR_MAX])
        i, j, dist = i[keep], j[keep], dist[keep]
    return i, j, dist, dict(anchors=int(len(rows)), edges_total=int(total), edges_kept=int(len(i)),
                            anchors_with_fewer_neighbours=int((nb[:, -1] < 0).sum()) if len(rows) else 0,
                            search_rounds=rounds, purpose=PURPOSES['near'])


# ============================================================================================================ donors
def donor_residuals(Z, tgt, don, nb, dd, device, counts=DONORS, chunk=ROW_CHUNK):
    """Geographic residual z_p - zhat_p of the target panel rows `tgt`: zhat_p is the inverse-distance mean of the scores
    of the first min(k, available) donors (weights 1 / max(distance, 1 m), normalised over the donors used), for each k
    in counts, from ONE neighbour list (nb: indices into the donor rows `don`, nearest first, -1 = none). A target without
    any donor has no prediction (NaN): never filled with query information. Returns {k: (len(tgt), K) float32}."""
    import torch
    Zt = torch.as_tensor(Z, device=device)
    K = int(Zt.shape[1])
    counts = sorted(int(k) for k in counts)
    out = {k: np.full((len(tgt), K), np.nan, np.float32) for k in counts}
    if not len(tgt) or not len(don):
        return out
    Zd = Zt[torch.as_tensor(don, device=device)]                           # donor scores only (every row defined)
    w = np.where(nb >= 0, 1.0 / np.maximum(dd, DONOR_MIN_DISTANCE_M), 0.0)
    for a in range(0, len(tgt), chunk):
        e = min(len(tgt), a + chunk)
        acc = torch.zeros(e - a, K, dtype=torch.float32, device=device)    # running weighted sums: one sparse product per
        ws = np.zeros(e - a)                                               # donor-rank range (float32, as a batch GEMM)
        zt = Zt[torch.as_tensor(tgt[a:e], device=device)]
        prev = 0
        for k in counts:
            kk = min(k, nb.shape[1])
            sub = nb[a:e, prev:kk]
            r, c = np.nonzero(sub >= 0)
            if len(r):
                with torch.sparse.check_sparse_tensor_invariants(enable=True):
                    A = torch.sparse_coo_tensor(torch.as_tensor(np.stack([r, sub[r, c]]), device=device),
                                                torch.as_tensor(w[a:e, prev:kk][r, c], dtype=torch.float32, device=device),
                                                (e - a, len(don))).coalesce()
                acc += torch.sparse.mm(A, Zd)
                ws += w[a:e, prev:kk].sum(1)
            prev = kk
            wt = torch.as_tensor(ws, dtype=torch.float32, device=device)
            res = zt - acc / wt.clamp(min=1e-30)[:, None]
            out[k][a:e] = torch.where((wt > 0)[:, None], res, torch.full_like(res, float('nan'))).cpu().numpy()
    return out


# ============================================================================================================ correlograms
def octave_bins(dist, edges):
    """Bin of each pair distance: 0 = at or below the first edge (reported apart), k + 1 = octave annulus (edge_k, edge_k+1]."""
    return np.minimum(np.searchsorted(edges, dist, side='left'), len(edges) - 1)


def scalar_stats(x, i, j, bins, n_bins):
    """Per-bin sufficient statistics of a scalar over ordered pairs (first endpoint x[i], second x[j]), float64."""
    a, b = x[i], x[j]
    f = lambda w: np.bincount(bins, weights=w, minlength=n_bins)
    return dict(n=np.bincount(bins, minlength=n_bins).astype(np.float64), sx=f(a), sy=f(b), sxx=f(a * a), syy=f(b * b), sxy=f(a * b))


def vector_moments(U, valid, device, chunk=ROW_CHUNK):
    """Per-row squared norms (NaN where invalid), mean vector and total variance (trace of the covariance) of the valid
    rows of a (n, K) float32 diagnostic, in float64 blocks."""
    import torch
    Ut = torch.as_tensor(U, device=device)
    n, K = Ut.shape
    sq = np.full(n, np.nan)
    tot = torch.zeros(K, dtype=torch.float64, device=device)
    rows = np.flatnonzero(valid)
    for a in range(0, len(rows), chunk):
        x = Ut[torch.as_tensor(rows[a:a + chunk], device=device)].to(torch.float64)
        sq[rows[a:a + chunk]] = (x * x).sum(1).cpu().numpy()
        tot += x.sum(0)
    m = len(rows)
    mean_sq = float(np.nansum(sq) / m) if m else float('nan')
    var = mean_sq - float((tot / m) @ (tot / m)) if m else float('nan')
    return sq, mean_sq, var


def vector_stats(U, sq, i, j, bins, n_bins, device, pair_chunk=PAIR_CHUNK, row_chunk=ROW_CHUNK):
    """Per-bin sufficient statistics of a vector diagnostic over ordered pairs: n, e1 = sum||u_i||^2, e2 = sum||u_j||^2,
    dot = sum u_i.u_j, and the endpoint sums s1 = sum u_i, s2 = sum u_j ((n_bins, K) float64). Returns (stats, per-pair
    dots)."""
    import torch
    F64 = torch.float64
    Ut = torch.as_tensor(U, device=device)
    n, K = Ut.shape
    dots = np.zeros(len(i))
    for a in range(0, len(i), pair_chunk):
        x = Ut[torch.as_tensor(i[a:a + pair_chunk], device=device)].to(F64)
        y = Ut[torch.as_tensor(j[a:a + pair_chunk], device=device)].to(F64)
        dots[a:a + pair_chunk] = (x * y).sum(1).cpu().numpy()
    f = lambda w: np.bincount(bins, weights=w, minlength=n_bins)
    stats = dict(n=np.bincount(bins, minlength=n_bins).astype(np.float64), e1=f(sq[i]), e2=f(sq[j]), dot=f(dots))
    C1, C2 = np.zeros((n_bins, n)), np.zeros((n_bins, n))
    np.add.at(C1, (bins, i), 1.0)
    np.add.at(C2, (bins, j), 1.0)
    s1 = torch.zeros(n_bins, K, dtype=F64, device=device)
    s2 = torch.zeros(n_bins, K, dtype=F64, device=device)
    cols = np.flatnonzero(C1.any(0) | C2.any(0))
    for a in range(0, len(cols), row_chunk):
        c = cols[a:a + row_chunk]
        x = Ut[torch.as_tensor(c, device=device)].to(F64)
        s1 += torch.as_tensor(C1[:, c], device=device) @ x
        s2 += torch.as_tensor(C2[:, c], device=device) @ x
    stats.update(s1=s1.cpu().numpy(), s2=s2.cpu().numpy())
    return stats, dots


def merge_annuli(present1, present2, min_groups=ANNULUS_GROUPS):
    """"merging adjacent annuli until they contain 200 distinct groups at each endpoint or labelling them unresolved":
    octave annuli are merged in ascending order until the merged annulus holds min_groups distinct dependence groups among
    its first endpoints and among its second endpoints; what remains at the top without reaching them is one unresolved
    annulus. present1 / present2: (octaves, groups) bool, group present at the first / second endpoint of a pair of the
    octave. Returns [(first octave, last octave, groups at first endpoints, groups at second endpoints, resolved)]."""
    out, start = [], 0
    n = len(present1)
    a1 = np.zeros(present1.shape[1], bool)
    a2 = np.zeros(present2.shape[1], bool)
    for k in range(n):
        a1 |= present1[k]
        a2 |= present2[k]
        if a1.sum() >= min_groups and a2.sum() >= min_groups:
            out.append((start, k, int(a1.sum()), int(a2.sum()), True))
            start = k + 1
            a1[:] = False
            a2[:] = False
    if start < n:
        out.append((start, n - 1, int(a1.sum()), int(a2.sum()), False))
    return out


def correlation(kind, t, scale):
    """Correlation of one annulus from its summed statistics. Scalars: Pearson correlation of (x_first, x_second) over its
    pairs. Vectors: sum (u_i - m1).(u_j - m2) / sqrt(sum||u_i - m1||^2 sum||u_j - m2||^2) with m1, m2 the endpoint means
    over its pairs (centred cross-dot product over the geometric mean of the endpoint energies). None with a note when
    undefined (fewer than two pairs; an endpoint variance at or below TOL of the panel variance `scale`)."""
    n = float(t['n'])
    if n < 2:
        return None, 'fewer than two pairs'
    if kind == 'scalar':
        v1, v2 = t['sxx'] - t['sx'] ** 2 / n, t['syy'] - t['sy'] ** 2 / n
        cov = t['sxy'] - t['sx'] * t['sy'] / n
    else:
        v1, v2 = t['e1'] - float(t['s1'] @ t['s1']) / n, t['e2'] - float(t['s2'] @ t['s2']) / n
        cov = t['dot'] - float(t['s1'] @ t['s2']) / n
    floor = TOL * n * max(float(scale), 0.0)
    if not (v1 > floor and v2 > floor):
        return None, 'zero variance at an endpoint'
    return float(cov / math.sqrt(v1 * v2)), None


def range_of(annuli, threshold=CORR_THRESHOLD, closing=CLOSING_ANNULI):
    """Range of one correlogram (amendment §4.2): the upper edge of the last resolved annulus with |correlation| >
    threshold, provided at least `closing` subsequent resolved annuli remain <= threshold; when every resolved annulus is
    at or below the threshold, the first resolved annulus's upper edge; otherwise unresolved (not closed). Annuli without
    the group support, or whose correlation is undefined, are not resolved annuli."""
    res = [a for a in annuli if a['resolved'] and a['corr'] is not None]
    if not res:
        return dict(range_m=None, closed=False, resolved_annuli=0, reason='no resolved annulus')
    above = [k for k, a in enumerate(res) if abs(a['corr']) > threshold]
    if not above:
        return dict(range_m=float(res[0]['upper_m']), closed=True, resolved_annuli=len(res),
                    reason='every resolved annulus is at or below the threshold: the first resolved annulus\'s upper edge')
    last = above[-1]
    after = len(res) - 1 - last
    if after >= closing:
        return dict(range_m=float(res[last]['upper_m']), closed=True, resolved_annuli=len(res),
                    reason=f'last resolved annulus above the threshold, followed by {after} resolved annuli at or below it')
    return dict(range_m=None, closed=False, resolved_annuli=len(res), last_above_upper_m=float(res[last]['upper_m']),
                reason=f'does not close within observed distances: {after} resolved annuli after the last one above the '
                       f'threshold ({closing} needed)')


def curve(kind, stats, P1, P2, edges, scale):
    """One correlogram: the raw octave counts, the merged annuli with their correlations, the bin at or below the first
    edge (reported apart; no part of the octave sequence) and the range."""
    n_oct = len(edges) - 1
    octs = [dict(lower_m=float(edges[k]), upper_m=float(edges[k + 1]), pairs=int(stats['n'][k + 1]),
                 groups_first=int(P1[k + 1].sum()), groups_second=int(P2[k + 1].sum())) for k in range(n_oct)]
    annuli = []
    for a, b, g1, g2, ok in merge_annuli(P1[1:], P2[1:]):
        tot = {key: v[a + 1:b + 2].sum(0) for key, v in stats.items()}
        corr, note = correlation(kind, tot, scale)
        annuli.append(dict(lower_m=float(edges[a]), upper_m=float(edges[b + 1]), octaves=[int(a), int(b)], pairs=int(tot['n']),
                           groups_first=g1, groups_second=g2, resolved=bool(ok), corr=corr, note=note))
    tot = {key: v[0] for key, v in stats.items()}
    corr, note = correlation(kind, tot, scale)
    below = dict(lower_m=0.0, upper_m=float(edges[0]), pairs=int(tot['n']), groups_first=int(P1[0].sum()),
                 groups_second=int(P2[0].sum()), corr=corr, note=note)
    return dict(octaves=octs, annuli=annuli, at_or_below_first_edge=below, pairs=int(stats['n'].sum()), **range_of(annuli))


def correlograms(series, designs, group, edges, device, save=None):
    """Correlograms of one diagnostic series in every pair design. series: dict(kind, values (n,) float64 or (n, K)
    float32, valid (n,) bool). designs: {name: (i, j, bins)} with pairs of different dependence groups and known
    distances. group: dense dependence-group index of the panel rows. Returns the series record (availability, variance,
    curves per design); save (dict) receives the per-pair dots and per-octave endpoint sums of vector series."""
    kind, x, valid = series['kind'], series['values'], np.asarray(series['valid'], bool)
    n_bins, G = len(edges), int(group.max()) + 1 if len(group) else 0
    rec = dict(kind=kind, valid_captures=int(valid.sum()))
    if kind == 'scalar':
        xv = x[valid]
        mean_sq = float(np.mean(xv * xv)) if len(xv) else float('nan')
        var = float(np.var(xv)) if len(xv) else float('nan')
        sq = None
    else:
        sq, mean_sq, var = vector_moments(x, valid, device)
    rec.update(mean_square=mean_sq, variance=var, available=bool(valid.sum() >= 2))
    rec['constant'] = bool(rec['available'] and not (var > TOL * max(mean_sq, 1e-300)))
    rec['curves'] = {}
    if not rec['available'] or rec['constant']:
        rec['note'] = ('zero-variance diagnostic: no correlogram' if rec['constant']
                       else 'unavailable: fewer than two panel captures carry this diagnostic')
        return rec
    for name, (i, j, bins) in designs.items():
        ok = valid[i] & valid[j]
        ii, jj, bb = i[ok], j[ok], bins[ok]
        P1, P2 = np.zeros((n_bins, G), bool), np.zeros((n_bins, G), bool)
        P1[bb, group[ii]] = True
        P2[bb, group[jj]] = True
        if kind == 'scalar':
            stats = scalar_stats(x, ii, jj, bb, n_bins)
        else:
            stats, dots = vector_stats(x, sq, ii, jj, bb, n_bins, device)
            if save is not None:
                full = np.full(len(i), np.nan)
                full[ok] = dots
                save[f'{name}__dot'] = full
                save[f'{name}__sum_first'], save[f'{name}__sum_second'] = stats['s1'], stats['s2']
        rec['curves'][name] = dict(curve(kind, stats, P1, P2, edges, var), pairs_design=int(len(i)),
                                   pairs_valid=int(ok.sum()))
    return rec


def freeze(diagnostics):
    """Freeze the largest supported range; an unclosed diagnostic cannot be
    rescued by another curve that closes earlier. All contrary curves remain in
    the record. Unresolved inference does not prevent descriptive fitting."""
    used = {k: d for k, d in diagnostics.items() if d['enters_b']}
    closed, open_curves = [], []
    for k, d in used.items():
        ranges = []
        for sk, s in d['series'].items():
            for ck, c in s['curves'].items():
                if c['closed']:
                    ranges.append(c['range_m'])
                else:
                    open_curves.append(f'{k}|{sk}|{ck}')
        d['available'] = any(s['available'] for s in d['series'].values())
        d['constant'] = d['available'] and all(s['constant'] for s in d['series'].values() if s['available'])
        d['closed'] = bool(ranges) and all(any(c['closed'] for c in ss['curves'].values())
            for ss in d['series'].values() if ss['available'] and not ss['constant'])
        d['range_m'] = max(ranges) if ranges else None
        closed += ranges
    for k, d in diagnostics.items():
        if not d['enters_b']:
            rs = [c['range_m'] for s in d['series'].values() for c in s['curves'].values() if c['closed']]
            d.update(available=any(s['available'] for s in d['series'].values()),
                     constant=all(s['constant'] for s in d['series'].values() if s['available']) and
                     any(s['available'] for s in d['series'].values()), closed=bool(rs), range_m=max(rs) if rs else None)
    nonconstant = sorted(k for k, d in used.items() if d['available'] and not d['constant'])
    lacking = sorted(k for k in nonconstant if not used[k]['closed'])
    resolved = bool(nonconstant) and not lacking
    largest = max(closed) if closed else None
    b = float(largest) if resolved else None
    strict = bool(nonconstant) and not open_curves
    beyond = [dict(diagnostic=k, series=sk, design=ck, lower_m=a['lower_m'], upper_m=a['upper_m'], corr=a['corr'])
              for k, d in used.items() for sk, s in d['series'].items() for ck, c in s['curves'].items()
              for a in c.get('annuli', []) if largest is not None and a['resolved'] and a['corr'] is not None
              and abs(a['corr']) > CORR_THRESHOLD and a['lower_m'] >= largest]
    # A shorter closing curve cannot overrule observed longer-range dependence.
    if beyond:
        resolved, b = False, None
    # Each donor-count diagnostic needs its own closure. The near-pair design
    # may lack long-distance support; a closing random-pair curve can supply it,
    # but contrary supported correlations in either design veto resolution.
    out = dict(
        b=b, B=float(max(B_FLOOR_M, 2.0 * b)) if resolved else B_FLOOR_M, units='metres',
        status='resolved' if resolved else 'unresolved',
        B_role='registered block side B = max(10 km, 2 b)' if resolved else
               'descriptive scaffold only (amendment §4.2): B = 10 km; independence-based promotion withheld',
        independence_based_promotion='subject to the eligibility conditions of amendment §4.3' if resolved else 'withheld',
        nonconstant_diagnostics=nonconstant,
        zero_variance_diagnostics=sorted(k for k, d in used.items() if d['available'] and d['constant']),
        unavailable_diagnostics=sorted(k for k, d in used.items() if not d['available']),
        diagnostics_without_closed_range=lacking, largest_closed_range_m=largest, curves_not_closed=sorted(open_curves),
        resolved_annuli_above_threshold_beyond_largest_range=beyond,
        reason=('every nonconstant diagnostic has a closed, adequately supported range' if resolved else
                'no nonconstant diagnostic is available' if not nonconstant else
                ('contradictory supported correlations beyond the adopted range' if beyond else
                 'nonconstant diagnostic series without a closed range: ' + ', '.join(lacking))),
        alternative_every_curve_must_close=dict(
            status='resolved' if strict else 'unresolved', b=float(largest) if strict else None,
            B=float(max(B_FLOOR_M, 2.0 * largest)) if strict else B_FLOOR_M,
            note='stricter reading, reported only: unresolved when any curve of a nonconstant diagnostic does not close'))
    return out


# ============================================================================================================ blocks
def block_sides(B):
    """Side lengths B/2, B and 2B with the lower bound of 5 km (amendment §4.3)."""
    return dict(half=max(B / 2.0, MIN_SIDE_M), B=max(float(B), MIN_SIDE_M), double=max(2.0 * B, MIN_SIDE_M))


def block_origin(side, o):
    """The four LV95 grid origins of a side B': 0 (0, 0), 1 (B'/2, 0), 2 (0, B'/2), 3 (B'/2, B'/2)."""
    return (side / 2.0 if o & 1 else 0.0, side / 2.0 if o & 2 else 0.0)


def block_ids(e, n, side, o):
    """Packed block id ((ix + 2^20) << 32) | (iy + 2^20) of coordinates in the grid of `side` at origin o; ix = floor((E -
    ox) / side), iy = floor((N - oy) / side). Non-finite coordinates give -1 (the caller keeps such groups apart)."""
    e, n = np.asarray(e, np.float64), np.asarray(n, np.float64)
    ox, oy = block_origin(side, o)
    ok = np.isfinite(e) & np.isfinite(n)
    ix = np.floor((np.where(ok, e, 0.0) - ox) / side).astype(np.int64)
    iy = np.floor((np.where(ok, n, 0.0) - oy) / side).astype(np.int64)
    return np.where(ok, ((ix + BLOCK_OFFSET) << 32) | (iy + BLOCK_OFFSET), -1)


def unpack_block(bid):
    """(ix, iy) of packed block ids (negative ids: a missing-coordinate group, its own unit)."""
    bid = np.asarray(bid, np.int64)
    return (bid >> 32) - BLOCK_OFFSET, (bid & ((1 << 32) - 1)) - BLOCK_OFFSET


def block_table(groups, captures, B):
    """blocks table: one row per dependence group of the ledger with its block id at the sides B/2, B, 2B and the four
    origins, by the group median coordinate; a group without a median coordinate is its own unit (id -1 - group_id).
    Route extents (bounding box of the group's captures) and, per scheme, the number of its supported population captures
    whose own coordinate lies in another block (cross-block mass; whole-group outcomes stay together). Returns (DataFrame,
    summary)."""
    import pandas as pd
    gid = groups['group_id'].to_numpy(np.int64)
    me, mn = groups['median_e'].to_numpy(np.float64), groups['median_n'].to_numpy(np.float64)
    has = np.isfinite(me) & np.isfinite(mn)
    ext_e = (groups['max_e'] - groups['min_e']).to_numpy(np.float64)
    ext_n = (groups['max_n'] - groups['min_n']).to_numpy(np.float64)
    cols = dict(group_id=gid, median_e=me, median_n=mn, has_coordinate=has, extent_e_m=ext_e, extent_n_m=ext_n,
                extent_diag_m=np.hypot(ext_e, ext_n))
    if 'population' in groups.columns:
        cols['population'] = groups['population'].to_numpy(bool)
    c = captures[captures['population'].to_numpy(bool) & captures['capture_supported'].to_numpy(bool)]
    order = np.argsort(gid, kind='stable')
    pos = np.searchsorted(gid[order], c['group_id'].to_numpy(np.int64))
    require(bool(np.all(pos < len(gid))) and np.array_equal(gid[order][np.minimum(pos, len(gid) - 1)], c['group_id'].to_numpy(np.int64)),
            'dependence: a capture\'s dependence group is missing from the groups ledger')
    cg = order[pos]                                                        # row of each capture's group
    ce, cn = c['capture_e'].to_numpy(np.float64), c['capture_n'].to_numpy(np.float64)
    known = np.isfinite(ce) & np.isfinite(cn)
    mass = np.bincount(cg, minlength=len(gid)).astype(np.int64)
    cols['supported_captures'] = mass
    P = max(int(len(c)), 1)
    sides = block_sides(B)
    track = c['capture_track'].to_numpy(np.int64)
    schemes = {}
    for label in SIDES:
        side = sides[label]
        for o in range(ORIGINS):
            bid = block_ids(me, mn, side, o)
            bid = np.where(has, bid, -1 - gid)
            own = block_ids(ce, cn, side, o)
            cross = known & has[cg] & (own != bid[cg])
            cols[f'block_{label}_o{o}'] = bid
            cols[f'cross_{label}_o{o}'] = np.bincount(cg, weights=cross, minlength=len(gid)).astype(np.int32)
            nb = np.bincount(np.unique(bid[cg], return_inverse=True)[1]).astype(np.float64)
            by_track = {}
            for name, code in S.TRACK_CODE.items():
                m = track == code
                x = np.bincount(np.unique(bid[cg[m]], return_inverse=True)[1]).astype(np.float64) if m.any() else np.zeros(0)
                by_track[name] = dict(occupied=int(len(x)), K_eff=float(x.sum() ** 2 / (x ** 2).sum()) if len(x) else None,
                                      largest_block_share=float(x.max() / x.sum()) if len(x) else None)
            schemes[f'{label}_o{o}'] = dict(
                side_m=float(side), origin=list(block_origin(side, o)), occupied_blocks=int(len(nb)),
                K_eff=float(nb.sum() ** 2 / (nb ** 2).sum()) if len(nb) else None,
                largest_block_share=float(nb.max() / nb.sum()) if len(nb) else None,
                cross_block_captures=int(cross.sum()), cross_block_mass=float(cross.sum() / P),
                groups_with_cross_block_captures=int((cols[f'cross_{label}_o{o}'] > 0).sum()), by_capture_track=by_track)
    diag = cols['extent_diag_m']
    occ = mass > 0
    summary = dict(
        sides_m={k: float(v) for k, v in sides.items()}, origins='0 (0, 0), 1 (B\'/2, 0), 2 (0, B\'/2), 3 (B\'/2, B\'/2)',
        id='((ix + 2^20) << 32) | (iy + 2^20), ix = floor((E - ox) / side), iy = floor((N - oy) / side); a group without a '
           'median coordinate is its own unit, id = -1 - group_id',
        groups=int(len(gid)), groups_with_supported_captures=int(occ.sum()),
        groups_without_coordinate=int((~has).sum()), supported_captures=int(len(c)),
        supported_captures_in_groups_without_coordinate=int(mass[~has].sum()),
        supported_captures_without_coordinate=int((~known).sum()),
        route_extent_m=dict(what='diagonal of the bounding box of the group\'s captures (ledger min / max coordinates)',
                            percentiles_over_groups={str(q): pct(diag[occ & np.isfinite(diag)], q) for q in (50, 90, 99, 100)},
                            groups_longer_than_side={k: int((occ & (diag > v)).sum()) for k, v in sides.items()},
                            capture_mass_in_groups_longer_than_side={k: float(mass[occ & (diag > v)].sum() / P)
                                                                     for k, v in sides.items()}),
        schemes=schemes,
        note='occupied blocks, K_eff and block shares count every supported population capture (all capture tracks, ledger '
             'coordinates only); the eligibility of an interval is judged on its own evaluated captures')
    return pd.DataFrame(cols), summary


# ============================================================================================================ the pilot
def views_identity(views):
    """sha256 of the panel views a scoring pass depends on."""
    h = hashlib.sha256()
    for c, dt in (('global_index', np.int64), ('capture_id', np.int64), ('half', np.int64), ('usable_bits', np.uint64),
                  ('s25_query_bits', np.uint64), ('n_views_capture', np.int64)):
        h.update(np.ascontiguousarray(views[c].to_numpy(dt)).tobytes())
    return h.hexdigest()


def panel_frame(views):
    """One row per panel capture, in capture_id order: group, half, coordinate, canonical supported views."""
    cap = views['capture_id'].to_numpy(np.int64)
    u, first, inv, cnt = np.unique(cap, return_index=True, return_inverse=True, return_counts=True)
    require(np.array_equal(cnt, views['n_views_capture'].to_numpy(np.int64)[first]), 'dependence: the panel must hold whole captures')
    out = dict(capture_id=u, n_views=cnt)
    for c, k, dt in (('group_id', 'group_id', np.int64), ('half', 'half', np.int64), ('capture_e', 'e', np.float64),
                     ('capture_n', 'n', np.float64)):
        v = views[c].to_numpy(dt)
        require(bool(np.all((v == v[first][inv]) | (v != v))), f'dependence: {c} differs between the views of a capture')
        out[k] = v[first]
    return out


def _reuse(rp, isha, keys):
    """A unit record whose identity matches and whose products deep-verify, else None."""
    if not rp.exists():
        return None
    r = json.loads(rp.read_text())
    if r.get('ident_sha') == isha and all(k in r.get('products', {}) and same_identity(r['products'][k], deep=True) for k in keys):
        return r
    log('dependence', f'{rp.name}: existing unit not reusable; recomputing')
    rp.unlink()
    return None


def endpoints_unit(store, d, captures, workers, rebuild=False):
    """Resumable unit: amendment §2.1 endpoints and the domain diameter, recomputed from the ledger (the geo_facts
    diagnostic file is never an input)."""
    c = captures[captures['population'].to_numpy(bool) & captures['capture_supported'].to_numpy(bool)
                 & (captures['capture_track'].to_numpy(np.int64) == S.TRACK_CODE['fit'])]
    c = c.sort_values('capture_id', kind='stable')
    e, n = c['capture_e'].to_numpy(np.float64), c['capture_n'].to_numpy(np.float64)
    known = np.isfinite(e) & np.isfinite(n)
    xy = np.stack([e[known], n[known]], 1)
    gid = c['group_id'].to_numpy(np.int64)[known]
    h = hashlib.sha256()
    for a in (c['capture_id'].to_numpy(np.int64)[known], gid, xy):
        h.update(np.ascontiguousarray(a).tobytes())
    ident = dict(unit='endpoints', captures_sha256=h.hexdigest(), code=code_sha(), length_pairs=LENGTH_PAIRS,
                 percentiles=[LOWER_PCT, UPPER_PCT])
    isha = digest(ident)
    rp = d / 'endpoints.json'
    if rebuild:
        rp.unlink(missing_ok=True)
    if rp.exists():
        r = json.loads(rp.read_text())
        if r.get('ident_sha') == isha:
            log('dependence', 'endpoints: verified unit reused')
            return dict(r['result'], reused=True)
        log('dependence', 'endpoints: existing unit not reusable; recomputing')
    t = time.time()
    res = measure_endpoints(xy, np.unique(gid, return_inverse=True)[1], workers)
    res.update(fit_captures=int(len(c)), fit_captures_without_coordinate=int((~known).sum()), seconds=time.time() - t,
               population='supported capture-track fit captures with known coordinates, capture_id order')
    atomic_json(rp, dict(ident=ident, ident_sha=isha, result=res))
    return dict(res, reused=False)


def half_unit(store, d, name, k_vectors, rebuild=False):
    """Resumable unit: eigendecomposition of one half's cell-centred second moment by the eigensolver of moments.py
    (eig_unit: its own record eig_<name>_cell.json, accuracy check, deep-verified reuse) and the rank of the half model."""
    from . import moments as MO
    m = MO.load_moments(store, name)
    w, V, info = MO.eig_unit(store, d, f'{name}_cell', m, 'cell', k_vectors, rebuild=rebuild)
    rank = half_rank(w, info['trace'], m['trace'] - float(m['mu'] @ m['mu']), V.shape[1], rungs=store.gen.H_rungs)
    rec = json.loads((d / f'eig_{name}_cell.json').read_text())
    rank.update(stream=name, n_captures=int(m['n_captures']), n_views=int(m['n_views']), n_tokens=int(m['n_tokens']),
                eig_seconds=info['seconds'], eig_reused=bool(info['reused']), residual_rel=info['accuracy']['max_residual_rel'],
                orthonormality=info['orthonormality'], unit_ident_sha=rec['ident_sha'], complete=bool(rank['reached']))
    return m, np.ascontiguousarray(V[:, :rank['rank']]), rank, rec['ident_sha']


def score_unit(store, d, name, hm_factory, fit_factory, fit_prov, views, batches, caps, nviews, source, device, gemm,
               rebuild=False, on_batch=None):
    """Resumable unit: the scoring pass of one half model over its panel captures (those of the opposite half). Products:
    score_<name>.npz (per-capture scalars), resid_<name>.npy and score_<name>.npy ((captures, K) float32: the signed
    residual and the visual score in the common basis), score_<name>.json (identity, product identities, controls)."""
    hm_info = hm_factory(None)
    ident = dict(unit='score', model=name, basis=hm_info['ident_sha'], rank=hm_info['rank'], lambda_a=LAMBDA_A,
                 fit_basis=fit_prov, views_sha256=views_identity(views), captures=int(len(caps)), source=source,
                 batch_views=VIEW_BATCH, control_views=CONTROL_VIEWS, device=device.type, gemm=str(gemm), code=code_sha(),
                 engine=engine_sha())
    isha = digest(ident)
    rp, zp, cp, sp = d / f'score_{name}.json', d / f'score_{name}.npz', d / f'resid_{name}.npy', d / f'score_{name}.npy'
    if rebuild:
        rp.unlink(missing_ok=True)
    r = _reuse(rp, isha, ('scalars', 'resid', 'score'))
    if r is not None:
        with np.load(zp) as z:
            out = {k: z[k] for k in z.files}
        require(np.array_equal(out['capture_id'], caps), f'{rp}: stored captures differ from the panel')
        log('dependence', f'score {name}: verified unit reused')
        return out, np.load(cp, mmap_mode='r'), np.load(sp, mmap_mode='r'), dict(r['info'], reused=True)
    t = time.time()
    hm, fit = hm_factory(device), fit_factory(device)
    K = int(fit.W.shape[1])
    store.require_space('out', 2 * len(caps) * K * 4 + (1 << 20))
    out, coord, score, controls, info = score_panel(batches(), views, hm, fit, caps, nviews, gemm, on_batch)
    out['capture_id'] = np.asarray(caps, np.int64)
    atomic_npz(zp, **out)
    atomic_npy(cp, coord)
    atomic_npy(sp, score)
    info.update(seconds=time.time() - t, controls=controls, rank=hm.H, k_common=K, device=device.type, memory=rss_gb())
    atomic_json(rp, dict(ident=ident, ident_sha=isha, info=info,
                         products=dict(scalars=fast_identity(zp), resid=fast_identity(cp), score=fast_identity(sp))))
    log('dependence', f"score {name}: {info['views']} views of {len(caps)} captures in {info['seconds']:.1f} s; controls "
                      f"T fitted {controls['fitted']['T']:.4f} constant {controls['constant']['T']:.4f} untrained "
                      f"{controls['untrained']['T']:.4f}" if controls else f'score {name}: no capture')
    return out, coord, score, dict(info, reused=False)


READINGS = dict(
    rank=dict(text='using the smallest rank reaching .95 on that half\'s training spectrum (largest completed rank if not reached)',
              reading='smallest integer H with 1 - (tr S_half - sum_{j<=H} lambda_j) / D_half >= .95; S_half the half\'s '
                      'cell-centred second moment, D_half = A_half||x - mu_half||^2; beyond the computed eigenvectors the '
                      'largest computed rank, recorded incomplete',
              alternative='the smallest registered H rung reaching it (recorded per half as '
                          'alternative_smallest_registered_rung; not scored), or the cell-centred denominator tr S_half'),
    common_basis=dict(text='Express signed residuals in a common full-fit PCA coordinate system for diagnostics only',
                      reading='the cell-centred full-fit basis of moments.spectra (fit_cell) at its largest stored rank',
                      alternative='the globally centred full-fit basis (fit_global), or a lower rank of the same basis '
                                  '(leading coordinates of the saved arrays)'),
    signed_residual=dict(text='signed full-atom pooled query residuals',
                         reading='per view the mean over its S query cells of (x_ic - mu_c - W a_i), a_i from the context '
                                 'cells only; capture = equal-weight mean over its task-eligible views; the outside norm is '
                                 'that of the capture-level vector',
                         alternative='residuals pooled over all usable cells, or the mean of per-view outside norms'),
    visual_score=dict(text='a capture\'s fixed common-basis Q=0 visual score',
                      reading='equal-weight mean over its supported views of W_fit^T (p_i - mean_E mu_c,fit) / (1 + '
                              'kappa_i lambda_a), all usable cells, lambda_a = .01, the full-fit cell means',
                      alternative='the unshrunk projection W_fit^T (p_i - mean_E mu_c), or a lower rank'),
    donor_panel=dict(text='within each opposite-half donor panel predict ... by the inverse-distance mean of its nearest '
                          '128 donor captures, excluding its entire dependence group',
                     reading='donors of a capture are the panel captures of the opposite half (halves are group-disjoint, so '
                             'the own-group exclusion is a guard that never removes a donor)',
                     alternative='donors among the captures scored by the same half model (the capture\'s own half), with '
                                 'the own group removed'),
    donor_insufficiency=dict(text='Donor insufficiency is reported, never filled with query information.',
                             reading='with fewer than k donors the inverse-distance mean uses the available donors and the '
                                     'count is reported per capture; without any donor there is no prediction',
                             alternative='no prediction at a count k unless k donors exist (recomputable from the panel '
                                         'table\'s donor counts and the saved scores)'),
    random_pairs=dict(text='100,000 deterministic uniform ordered panel-capture pairs',
                      reading='100,000 draws with replacement; pairs of one dependence group (and identical captures) are '
                              'then left out, so slightly fewer enter',
                      alternative='draw until 100,000 different-group pairs are held'),
    near_edges=dict(text='at most 100,000 hash-selected directed nearest-neighbor edges (up to 64 neighbors per anchor, '
                         'expanded only to exclude own group)',
                    reading='every panel capture is an anchor; its 64 nearest panel captures of other groups; the 100,000 '
                            'edges with the smallest hash when more exist',
                    alternative='a hash-selected subset of anchors with all their edges'),
    annuli=dict(text='Use octave distance annuli from the positive nearest-group-distance endpoint through the domain '
                     'diameter, merging adjacent annuli until they contain 200 distinct groups at each endpoint or labelling '
                     'them unresolved.',
                reading='edges = lower endpoint (amendment §2.1: the power of two at or below the 10th percentile of '
                        'positive nearest-other-group distances of the fit captures) times 2^k up to the first edge at or '
                        'beyond the diameter of the fit captures\' coordinates; annulus (edge_k, edge_k+1]; ascending merge; '
                        'the top remainder is one unresolved annulus; pairs at or below the first edge are reported apart',
                alternative='the panel\'s own diameter; a descending merge or a backward merge of the top remainder '
                            '(recomputable from pairs.npz and octave_sums.npz)'),
    correlation=dict(text='Compute Pearson correlation for scalars and centered cross-dot-product correlation divided by '
                          'the geometric mean endpoint residual energy for vectors.',
                     reading='per annulus, endpoint means and energies over the pairs of that annulus (first and second '
                             'endpoints apart)',
                     alternative='centring and normalising by the whole panel\'s mean and variance'),
    closed_range=dict(text='If any nonconstant diagnostic lacks a closed, adequately supported range',
                      reading='a diagnostic lacks a closed range when none of its curves (pair designs, donor counts) '
                              'closes',
                      alternative='every curve of every nonconstant diagnostic must close (reported under '
                                  'alternative_every_curve_must_close)'),
    outside_norm=dict(text='keep the residual norm outside it as a separate scalar',
                      reading='kept per capture in the panel table; its correlogram is published as a companion that never '
                              'enters b',
                      alternative='treat it as a further scalar diagnostic of b'),
)


def pilot(store, views, batches, captures, groups, device, source=None, threads=1, rebuild=False, uncertified=False,
          gemm=None, k_half=None):
    """The dependence pilot (stage body, testable without the receipt chain). views: the panel views (identity.load_views
    'dev'); batches: callable returning an iterator of schema.ViewBatch over those views; captures / groups: the partition
    ledgers (captures_partition, groups_partition). The store supplies the moments of fitA, fitB and fit and the stored
    full-fit basis. Returns dict(products, counts, extra, result) or None when MLAXES_DEPENDENCE_UNTIL stopped it early."""
    import pandas as pd
    import torch
    from . import model, moments as MO
    gemm = gemm or model.GEMM
    gen = store.gen
    until = os.environ.get(UNTIL, '')
    require(until in ('', 'bases', 'scores'), f'{UNTIL} must be bases or scores')
    d = store.path('out', 'dependence', 'dependence.json').parent
    steps, t_all = {}, time.time()
    with store.progress('dependence', total=10, unit='steps', checkpoint=str(d), dependency='moments.spectra') as pg:
        def step(name, t):
            steps[name] = time.time() - t
            pg.update(add=1, force=True, step=name, seconds=steps[name], rss=rss_gb())
        # ---- endpoints and the domain (ledger only)
        t = time.time()
        ends = endpoints_unit(store, d, captures, int(threads), rebuild)
        step('endpoints', t)
        # ---- half models
        D = int(gen.atom_dim)
        K_half = int(k_half or MO.n_vectors(D, gen.H_rungs))
        halves = {}
        for name, code in HALVES:
            t = time.time()
            m, W, rank, isha = half_unit(store, d, name, K_half, rebuild)
            halves[name] = dict(m=m, W=W, rank=rank, ident_sha=isha, code=code)
            log('dependence', f"{name}: rank {rank['rank']} (needed {rank['needed']}, complete {rank['complete']}), "
                              f"retention {rank.get('retention_at_rank')}")
            step(f'eig {name}', t)
        if until == 'bases':
            log('dependence', f'{UNTIL}=bases: stopping after the half bases (no receipt)')
            return None
        # ---- scoring passes: each half model scores the panel captures of the opposite half
        fit_m = MO.load_moments(store, 'fit')
        prov = MO.basis_provenance(store, 'fit_cell')
        fit_prov = dict(unit_ident_sha=prov['unit_ident_sha'], vectors_sha256=prov['vectors'].get('sha256'), passes=prov['passes'])
        panel = panel_frame(views)
        n = len(panel['capture_id'])
        cache = {}

        def fit_factory(dev):
            if 'fit' not in cache:
                cache['fit'] = Basis('fit', MO.load_basis(store, 'fit_cell', None), fit_m, dev, gemm)
            return cache['fit']
        K = int(np.load(store.out / 'spectra' / 'eig_fit_cell_vectors.npy', mmap_mode='r').shape[1])
        Z = np.full((n, K), np.nan, np.float32)                       # visual scores in the common basis
        R = np.full((n, K), np.nan, np.float32)                       # signed residuals in the common basis
        cols = {k: np.full(n, np.nan) for k in ('t', 'd1', 'd0', 's', 's0', 'resid_sq', 'resid_in_sq')}
        cols.update(n_views_s=np.zeros(n, np.int64), n_extrapolated=np.zeros(n, np.int64))
        scored_by = np.full(n, -1, np.int8)
        products, unit_info = [], {}
        for k_model, (name, code) in enumerate(HALVES):
            t = time.time()
            rows = np.flatnonzero(panel['half'] == 1 - code)           # panel captures of the opposite half
            caps, nviews = panel['capture_id'][rows], panel['n_views'][rows]
            h = halves[name]

            def hm_factory(dev, name=name, h=h):
                if dev is None:
                    return dict(ident_sha=h['ident_sha'], rank=h['rank']['rank'])
                return Basis(name, h['W'], h['m'], dev, gemm, h['rank'], h['ident_sha'])
            out, coord, score, info = score_unit(store, d, name, hm_factory, fit_factory, fit_prov, views, batches, caps,
                                                 nviews, source, device, gemm, rebuild,
                                                 on_batch=lambda i: pg.update(batch=i['batches'], views=i['views']))
            for key in cols:
                cols[key][rows] = out[key]
            R[rows], Z[rows] = coord, score
            scored_by[rows] = k_model
            unit_info[name] = info
            products += [d / f'score_{name}.json', d / f'score_{name}.npz', d / f'resid_{name}.npy', d / f'score_{name}.npy',
                         d / f'eig_{name}_cell.json', d / f'eig_{name}_cell_values.npy', d / f'eig_{name}_cell_vectors.npy']
            del out, coord, score
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            step(f'score {name}', t)
        cache.clear()
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        if until == 'scores':
            log('dependence', f'{UNTIL}=scores: stopping after the scoring passes (no receipt)')
            return None
        # ---- panel geometry, pair designs
        t = time.time()
        xy = np.stack([panel['e'], panel['n']], 1)
        known = np.isfinite(xy).all(1)
        ugroup, group = np.unique(panel['group_id'], return_inverse=True)
        lower, diam = ends['lower_endpoint_m'], ends['domain_diameter_m']
        available = lower is not None and diam is not None and diam > lower
        edges = octave_edges(lower, diam) if available else None
        designs, design_info, pair_save = {}, {}, {}
        if available:
            i, j = random_pairs(n)
            ok = known[i] & known[j] & (group[i] != group[j])
            dist = np.hypot(*(xy[i[ok]] - xy[j[ok]]).T)
            require(not len(dist) or float(dist.max()) <= edges[-1], 'dependence: a panel pair is longer than the domain '
                                                                     'diameter (the panel must lie in the fit partition)')
            designs['random'] = (i[ok], j[ok], octave_bins(dist, edges))
            design_info['random'] = dict(drawn=int(len(i)), same_capture=int((i == j).sum()),
                                         same_group=int((group[i] == group[j]).sum()),
                                         unknown_coordinate=int((~(known[i] & known[j])).sum()), kept=int(ok.sum()),
                                         purposes=[PURPOSES['random_first'], PURPOSES['random_second']],
                                         index='panel rows in capture_id order')
            pair_save.update(random__first=i[ok], random__second=j[ok], random__distance_m=dist)
            i, j, dist, ninfo = near_edges(xy, group, known, int(threads))
            designs['near'] = (i, j, octave_bins(dist, edges))
            design_info['near'] = ninfo
            pair_save.update(near__first=i, near__second=j, near__distance_m=dist)
            for name_, (i_, j_, b_) in designs.items():
                pair_save[f'{name_}__bin'] = b_
        step('pairs', t)
        # ---- correlograms of the losses and of the signed residual
        t = time.time()
        k_complete = K >= D
        out_sq = np.where(np.isfinite(cols['resid_sq']), np.maximum(cols['resid_sq'] - cols['resid_in_sq'], 0.0), np.nan)
        resid_out = np.where(np.isfinite(out_sq), 0.0, np.nan) if k_complete else np.sqrt(out_sq)
        diagnostics, sums_save = {}, {}

        def run_series(key, s):
            sv = {} if s['kind'] == 'vector' else None
            rec = correlograms(s, designs, group, edges, device, sv)
            for kk, v in (sv or {}).items():
                (pair_save if kk.endswith('__dot') else sums_save)[f'{key}__{kk}'] = v
            return rec
        if available:
            diagnostics['T'] = dict(enters_b=True, what='capture T loss (scalar)', series={
                'T': run_series('T', dict(kind='scalar', values=cols['t'], valid=np.isfinite(cols['t']) & known))})
            diagnostics['S'] = dict(enters_b=True, what='capture S loss (scalar; captures without a task carry none)', series={
                'S': run_series('S', dict(kind='scalar', values=cols['s'], valid=np.isfinite(cols['s']) & known))})
            diagnostics['signed_residual'] = dict(
                enters_b=True, what='trace-normalised signed full-atom pooled query residual in the common basis (vector)',
                series={'signed_residual': run_series('signed_residual', dict(kind='vector', values=R,
                                                                              valid=np.isfinite(cols['resid_sq']) & known))})
            diagnostics['residual_norm_outside'] = dict(
                enters_b=False, what='norm of the signed residual outside the common basis (scalar companion; never enters b)',
                series={'residual_norm_outside': run_series('residual_norm_outside', dict(
                    kind='scalar', values=resid_out, valid=np.isfinite(resid_out) & known))})
        del R
        step('correlograms', t)
        # ---- geographic residual: opposite-half donors, one neighbour query, 64 / 128 / 256 donors; its correlograms
        t = time.time()
        scored = np.isfinite(Z[:, 0])
        kmax = max(DONORS)
        E = {k: np.full((n, K), np.nan, np.float32) for k in DONORS}
        donors_used = {k: np.zeros(n, np.int64) for k in DONORS}
        donor_first = np.full(n, np.nan)
        donor_last = np.full(n, np.nan)
        donor_info = {}
        for name, code in HALVES:                                      # targets of half `code`, donors of the other half
            tgt = np.flatnonzero((panel['half'] == code) & known & scored)
            don = np.flatnonzero((panel['half'] == 1 - code) & known & scored)
            nb, dd, rounds = nearest_other(xy[tgt], group[tgt], xy[don], group[don], kmax, int(threads))
            res = donor_residuals(Z, tgt, don, nb, dd, device)
            for k in DONORS:
                E[k][tgt] = res[k]
                donors_used[k][tgt] = (nb[:, :k] >= 0).sum(1)
            if len(tgt):
                donor_first[tgt] = np.where(nb[:, 0] >= 0, dd[:, 0], np.nan)
                last = np.maximum((nb >= 0).sum(1) - 1, 0)
                donor_last[tgt] = np.where(nb[:, 0] >= 0, dd[np.arange(len(tgt)), last], np.nan)
            donor_info[f'targets_half_{code}'] = dict(targets=int(len(tgt)), donor_panel=int(len(don)), search_rounds=rounds,
                                                      insufficient={str(k): int(((nb[:, :k] >= 0).sum(1) < k).sum()) for k in DONORS},
                                                      without_any_donor=int((nb[:, 0] < 0).sum()) if len(tgt) else 0)
            del res
        geo_sq = {}
        geo = {}
        for k in DONORS:
            geo_sq[k] = vector_moments(E[k], np.isfinite(E[k][:, 0]), device)[0]
            if available:
                geo[f'donors_{k}'] = run_series(f'geographic_residual_{k}', dict(kind='vector', values=E[k],
                                                                                 valid=np.isfinite(E[k][:, 0]) & known))
            del E[k]
        if available:
            diagnostics['geographic_residual'] = dict(
                enters_b=True, what='trace-normalised geographic residual of the fixed common-basis visual score (vector), '
                                    'at 64, 128 and 256 donors', series=geo)
        step('geographic residual', t)
        # ---- ranges, b, B
        t = time.time()
        if available:
            fz = freeze(diagnostics)
        else:
            fz = dict(b=None, B=B_FLOOR_M, units='metres', status='unresolved',
                      B_role='descriptive scaffold only (amendment §4.2): B = 10 km; independence-based promotion withheld',
                      independence_based_promotion='withheld',
                      reason='the lower distance endpoint is unavailable (no positive nearest-other-group distance) or the '
                             'domain has no extent: no annulus can be formed')
        # ---- blocks
        bt, bsum = block_table(groups, captures, fz['B'])
        step('ranges and blocks', t)
        # ---- tables and products
        t = time.time()
        score_sq = vector_moments(Z, scored, device)[0]
        tab = pd.DataFrame(dict(
            capture_id=panel['capture_id'], group_id=panel['group_id'], half=panel['half'].astype(np.int8),
            scored_by=scored_by, capture_e=panel['e'], capture_n=panel['n'], n_views=panel['n_views'],
            n_views_S=cols['n_views_s'], views_with_unseen_cells=cols['n_extrapolated'],
            T=cols['t'], T_constant=cols['d1'], T_global_mean=cols['d0'], S=cols['s'], S_constant=cols['s0'],
            resid_norm=np.sqrt(cols['resid_sq']), resid_norm_common=np.sqrt(cols['resid_in_sq']), resid_norm_outside=resid_out,
            score_norm=np.sqrt(score_sq), **{f'donors_{k}': donors_used[k] for k in DONORS},
            donor_nearest_m=donor_first, donor_farthest_m=donor_last,
            **{f'geo_resid_norm_{k}': np.sqrt(geo_sq[k]) for k in DONORS}))
        pp, bp, jp, prp, osp = d / 'panel.parquet', d / 'blocks.parquet', d / 'dependence.json', d / 'pairs.npz', d / 'octave_sums.npz'
        store.require_space('out', int(sum(v.nbytes for v in list(pair_save.values()) + list(sums_save.values())))
                            + (64 << 20))
        for path, frame in ((pp, tab), (bp, bt)):
            tmp = path.with_name(path.name + '.tmp')
            frame.to_parquet(tmp, index=False)
            os.replace(tmp, path)
        atomic_npz(prp, **pair_save)
        atomic_npz(osp, edges_m=np.zeros(0) if edges is None else edges, **sums_save)
        half_names = [nm for nm, _ in HALVES]
        mean = lambda x, m: float(np.mean(x[m])) if m.any() else None
        sc = scored_by >= 0

        def between_half(x):
            ok = np.isfinite(x) & sc
            if ok.sum() < 2 or not np.var(x[ok]) > 0:
                return None
            g = [x[ok & (panel['half'] == h)] for h in (0, 1)]
            mu_ = np.mean(x[ok])
            return float(sum(len(v) * (np.mean(v) - mu_) ** 2 for v in g if len(v)) / (ok.sum() * np.var(x[ok])))
        res = dict(
            generation=gen.name, smoke=bool(gen.smoke), uncertified=bool(uncertified), amendment_sha256=C.amendment_sha256(),
            amendment='§4.2 (pilot, range, b, B) and §4.3 (block metadata)', rule=RULE, block_rule=BLOCK,
            b=fz['b'], B=fz['B'], status=fz['status'], freeze=fz,
            half_models={nm: dict(halves[nm]['rank'], scores_half=1 - halves[nm]['code'],
                                  scoring={k: v for k, v in unit_info[nm].items() if k != 'memory'}) for nm in half_names},
            common_basis=dict(name='fit_cell', k=K, dim=D, complete=bool(k_complete), provenance=prov,
                              note='coordinates for diagnostics only; never a held-out prediction'
                                   + ('; the stored basis spans every atom coordinate, so the outside norm is exactly zero'
                                      if k_complete else '')),
            panel=dict(captures=int(n), views=int(len(views)), groups=int(len(ugroup)),
                       by_half={str(h): int((panel['half'] == h).sum()) for h in (-1, 0, 1)},
                       scored=int(sc.sum()), not_scored_no_half=int((panel['half'] < 0).sum()),
                       without_coordinate=int((~known).sum()), without_S_task=int((sc & ~np.isfinite(cols['s'])).sum()),
                       one_view_captures=int((panel['n_views'] == 1).sum()),
                       views_with_unseen_cells=int(cols['n_extrapolated'].sum()),
                       means=dict(T=mean(cols['t'], sc), T_constant=mean(cols['d1'], sc), T_global_mean=mean(cols['d0'], sc),
                                  S=mean(cols['s'], np.isfinite(cols['s'])), S_constant=mean(cols['s0'], np.isfinite(cols['s0'])),
                                  resid_norm_outside=mean(resid_out, np.isfinite(resid_out))),
                       between_half_variance_share=dict(
                           T=between_half(cols['t']), S=between_half(cols['s']),
                           note='share of the loss variance lying between the two halves: each half is scored by the other '
                                'half\'s model at that model\'s own rank, and halves are hashes of 10-km blocks, so this '
                                'share appears as dependence below about 10 km (nothing is standardised away)'),
                       scored_by_codes={str(k): nm for k, nm in enumerate(half_names)}),
            endpoints=ends, annuli=dict(edges_m=None if edges is None else [float(x) for x in edges],
                                        octaves=0 if edges is None else int(len(edges) - 1),
                                        convention='annulus k = (edge_k, edge_k+1]; pairs at or below the first edge are '
                                                   'reported apart and enter no range',
                                        min_groups_each_endpoint=ANNULUS_GROUPS, threshold=CORR_THRESHOLD,
                                        closing_annuli=CLOSING_ANNULI),
            designs=design_info, donors=dict(counts=DONORS, min_distance_m=DONOR_MIN_DISTANCE_M, **donor_info),
            diagnostics=diagnostics, blocks=bsum, readings=READINGS, purposes=PURPOSES,
            products=dict(panel='panel.parquet (one row per panel capture, capture_id order)',
                          blocks='blocks.parquet (one row per dependence group of the ledger)',
                          pairs='pairs.npz (<design>__first / __second panel rows, __distance_m, __bin (0 = at or below the '
                                'first edge, k + 1 = octave k); <series>__<design>__dot per-pair dot products of the vector series)',
                          octave_sums='octave_sums.npz (edges_m; <series>__<design>__sum_first / __sum_second: per-bin '
                                      'endpoint sums of the vector series)',
                          units='eig_<half>_cell*.{json,npy}, score_<half>.{json,npz,npy}, resid_<half>.npy, endpoints.json'),
            seconds=dict(steps, tables=time.time() - t, total=time.time() - t_all), threads=int(threads),
            device=device.type, memory=rss_gb())
        atomic_json(jp, res)
        step('products', t)
    products = [jp, pp, bp, prp, osp, d / 'endpoints.json'] + products
    hk = {nm: res['half_models'][nm] for nm in half_names}
    counts = dict(b=fz['b'], B=fz['B'], status=fz['status'], panel_captures=int(n), scored=int(sc.sum()),
                  ranks={nm: hk[nm]['rank'] for nm in half_names}, complete={nm: hk[nm]['complete'] for nm in half_names},
                  k_common=K, octaves=res['annuli']['octaves'], lower_endpoint_m=ends['lower_endpoint_m'],
                  upper_endpoint_m=ends['upper_endpoint_m'], domain_diameter_m=ends['domain_diameter_m'],
                  groups_in_blocks=int(len(bt)))
    extra = dict(freeze=fz, seconds=res['seconds'], uncertified=bool(uncertified))
    return dict(products=products, counts=counts, extra=extra, result=res)


def run(store, args):
    """Stage `dependence` (amendment §4.2; block metadata of §4.3); upstream moments.spectra. Frozen before any
    architecture / ridge / head selection and never revisited to make a candidate pass."""
    rule = C.require_amendment('geographic_holdout_dependence', store.gen)
    t0 = time.time()
    import pyarrow.parquet as pq
    from threadpoolctl import threadpool_limits
    from . import archive, identity, moments as MO
    store.verify('moments.spectra')
    threads = MO.set_threads(args)
    device, devname = MO.device_of(args)
    views = identity.load_views(store, 'dev')
    sub = archive.open_subset(store, 'dev')
    require(np.array_equal(sub.views['global_index'].to_numpy(np.int64), views['global_index'].to_numpy(np.int64)),
            'dependence: the dev subset archive views differ from the partition views')
    omega = views['omega'].to_numpy(np.float64)
    captures = pq.read_table(store.out / 'captures_partition.parquet',
                             columns=['capture_id', 'group_id', 'capture_supported', 'capture_e', 'capture_n',
                                      'capture_track', 'population']).to_pandas()
    groups = pq.read_table(store.out / 'groups_partition.parquet',
                           columns=['group_id', 'median_e', 'median_n', 'min_e', 'max_e', 'min_n', 'max_n',
                                    'population']).to_pandas()
    with threadpool_limits(threads):
        r = pilot(store, views, lambda: sub.batches(VIEW_BATCH, omega), captures, groups, device,
                  source=MO.subset_input_identity(sub), threads=threads, rebuild=bool(getattr(args, 'rebuild', False)),
                  uncertified=bool(rule.get('placeholder')))
    if r is None:
        return None
    store.write_receipt('dependence', r['products'], counts=r['counts'], started=t0,
                        split_sha256=(store.read_receipt('partitions') or {}).get('split_sha256'),
                        extra=dict(r['extra'], device=devname, threads=threads))
    fz = r['result']['freeze']
    log('dependence', f"status {fz['status']}: b {fz['b']}, B {fz['B']:.0f} m ({fz['B_role']}); {fz['reason']}")
    return r['result']


def load(store):
    """dependence.json of a verified `dependence` stage (b, B in metres, status)."""
    store.verify('dependence')
    return json.loads((store.out / 'dependence' / 'dependence.json').read_text())


def load_blocks(store):
    """blocks.parquet of a verified `dependence` stage (group_id -> block ids at B/2, B, 2B and the four origins)."""
    import pandas as pd
    store.verify('dependence')
    return pd.read_parquet(store.out / 'dependence' / 'blocks.parquet')
