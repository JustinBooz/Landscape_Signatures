"""Evaluation of frozen states (generation mlaxes_20261002; amendment §3, §4.3, §5 steps 2 and 5): per-view and per-capture
T and S losses of a stream, the controls scored before any metric is read, the fidelity table under the evaluated
population's own mean, the frozen block design with the capture-weighted paired block bootstrap, stratum splits and the
arrangement effect.

Sources: "amendment" v2/multilevel_axis_amendment_20261002.md (governs); "contract" v2/multilevel_axis_implementation_20261002.md
(readings R05, R06, R10, R15, R23, R52, R67, R74 of config.READINGS); "spec" v2/multilevel_axis_model_design_20261001.md §3,
§5, §6; "ids" design_notes_20261002/identity_partition_selection_design.md §3, §4.

Estimands (spec §3, §6; ids §3). For a stream with P supported captures, view mass omega_i = 1/(P |V_p|):
  T   t_i  = mean_E ||x - mu_c - W W^T (x - mu_c)||^2          every supported view is eligible
      d1_i = mean_E ||x - mu_c||^2,  d0_i = mean_E ||x - mu||^2,  xx_i = mean_E ||x||^2      (mu_c, mu: the fit stream's)
  S   s_i  = mean_Q ||x - mu_c - W A_c theta_i||^2, theta_i from the context cells only, f = 0, shrink 64/|C_i| (R52), on the
      frozen s25_query_bits (R10); s0_i = mean_Q ||x - mu_c||^2; views with fewer than two usable cells have no task (R06).
  capture loss = equal-view-weight mean over the capture's task-eligible views; population value = mean over the captures
  with a task (mass 1/P_task each); the mass without a task is disclosed (spec §3).
Fidelity (amendment §3): D_eval = A_eval||x - mu_eval||^2 = A_eval||x||^2 - ||mu_eval||^2 with the evaluated population's own
capture-weighted mean mu_eval, accumulated in float64 during the pass and never a scoring input; R_T = 1 - T_eval / D_eval.
Blocks and intervals (amendment §4.3): whole dependence groups by their median coordinate, sides B/2, B, 2B at four origins,
capture-weighted ratio block bootstrap with shared deterministic resample vectors.

Nothing here fits a model. Decisions (fidelity compatibility, the partial rule, inference eligibility) are functions over
saved numbers; each calls config.require_amendment for the amended item it applies. Saving per-view and per-capture losses
needs no amended item.
"""
from __future__ import annotations
import fcntl
import hashlib
import json
import os
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from . import config as C
from . import schema
from .store import StageRefused, require, log, atomic_json, atomic_npz, clean, digest, sha, fast_identity, stream as hstream

CELLS = C.CELLS
REASSIGN_PURPOSE = 'reassign-positions'         # R23: the hashed within-view reassignment of usable cells
GUARD_PURPOSE = 'reassign-positions-guard'      # inference guard of a control that was itself trained on reassigned cells
UNTRAINED_PURPOSE = 'untrained-basis'           # hashed random orthonormal W of the untrained control
BOOT_PURPOSE = 'paired-bootstrap'               # resample vectors (store.stream), shared by both models of a comparison
CONTROLS = ('untrained', 'constant', 'permuted')
DEN_TOL = 1e-12        # D_eval at or below this is "zero within the documented accumulation tolerance" (= fidelity.TOL)
REF_RTOL = float(C.NUMERICS['stream_rtol'])     # float64 stream sums of two passes over one stream agree to this
NZ_CHUNK = 1 << 22     # nonzeros per scatter chunk (memory bound only)
T_KEYS = ('t', 'd0', 'd1', 'xx', 't_perm', 'd1_perm')          # every supported view is eligible
S_KEYS = ('s', 's0', 's_perm', 's0_perm')                      # views with a context / query task
REF_VIEW_KEYS = ('n_cells', 'xx', 'd0', 'd1', 's0', 's_eligible', 'n_query', 'n_context', 'd1_perm', 's0_perm')
TRIAL_VIEW_KEYS = ('t', 's', 't_perm', 's_perm')
SIDES = ('B/2', 'B', '2B')
BLOCK_OFFSET = 1 << 20                                         # packed block id, as dependence.block_ids
DEPENDENCE_SIDES = {'B/2': 'half', 'B': 'B', '2B': 'double'}   # side labels of dependence.py's blocks.parquet
STATUS_ELIGIBLE = 'eligible'
STATUS_UNRESOLVED = 'unresolved'
STATUS_REGISTERED_SCALE = 'supported only at the registered block scale; broader-scale inference unresolved'


# ============================================================================================================ streams
@dataclass
class StreamSource:
    """One stream as the evaluation and fitting code reads it: its canonical supported views (identity.load_views order,
    with the stream's own omega) and a factory of schema.ViewBatch covering those views in order. `host` holds the batches
    in memory once cached (small streams; re-iterable either way)."""
    name: str
    views: object
    make: object
    dim: int
    info: dict = field(default_factory=dict)
    host: list | None = None

    def batches(self):
        return iter(self.host) if self.host is not None else self.make()

    def cache(self):
        if self.host is None:
            self.host = list(self.make())
        return self

    def views_sha(self):
        """sha256 of the view identities and task cells that define the stream (global_index, capture_id, usable_bits,
        s25_query_bits)."""
        h = hashlib.sha256()
        for c in ('global_index', 'capture_id', 'usable_bits', 's25_query_bits'):
            if c in self.views.columns:
                h.update(c.encode())
                h.update(np.ascontiguousarray(self.views[c].to_numpy()).tobytes())
        return h.hexdigest()

    def mapped(self, fn, name=None, info=None):
        """A source whose batches are fn(batch) (e.g. the R23 reassignment), cached when this one is."""
        out = StreamSource(name or self.name, self.views, (lambda: (fn(b) for b in self.batches())), self.dim,
                           dict(self.info, **(info or {})))
        return out.cache() if self.host is not None else out


def stream_source(store, stream, batch_views=None, stage=None, block=None, verify=True):
    """StreamSource of a registered stream: the subset archive for streams that have one (dev, selection), else
    archive.flat_batches over the flat archive (smoke: through its atom map). Test rows pass identity.load_views' guards
    (an explicit stage at or after final_test and an opened confirmation block; R16, R42)."""
    from . import archive, identity
    views = identity.load_views(store, stream, stage=stage, block=block, verify=verify)
    omega = views['omega'].to_numpy(np.float64)
    bv = int(batch_views or C.NUMERICS['eval_batch'])
    if stream in archive.SUBSET_STREAMS and (Path(store.gen.fast) / stream / 'manifest.json').exists():
        sub = archive.open_subset(store, stream)
        sv = sub.views
        require(np.array_equal(sv['global_index'].to_numpy(np.int64), views['global_index'].to_numpy(np.int64))
                and np.array_equal(sv['usable_bits'].to_numpy(np.uint64), views['usable_bits'].to_numpy(np.uint64)),
                f'{stream}: the subset archive views differ from the partition views')
        return StreamSource(stream, views, (lambda: sub.batches(bv, omega)), int(sub.dim),
                            dict(reader='subset', path=str(sub.path), content_sha256=sub.manifest.get('content_sha256'),
                                 batch_views=bv))
    flat = archive.open_flat()
    amap = archive.load_atom_map(store)
    return StreamSource(stream, views, (lambda: archive.flat_batches(flat, views, omega, bv, amap)), int(store.gen.atom_dim),
                        dict(reader='flat', path=str(flat.root), atom_map=amap is not None, batch_views=bv))


def reassign_positions(batch, purpose=REASSIGN_PURPOSE, query_bits=None):
    """R23 control transform: within every view the contents of its usable cells are reassigned among the view's own usable
    positions by a hashed permutation (the token whose hash stream(purpose, 64 * global_index + cell) ranks j-th moves to
    the j-th usable position, ties by cell). Footprint, cell counts and masses are unchanged; nothing leaves its view.
    `query_bits` (s25_query_bits of the views) follow the tokens, so the same token observations are withheld before and
    after (spec §6 "Compare the same eligible cells across models"). Returns (ViewBatch, mapped query bits or None)."""
    tv = np.asarray(batch.tok_view, np.int64)
    tc = np.asarray(batch.tok_cell, np.int64)
    T = len(tv)
    u = hstream(purpose, (np.asarray(batch.rows, np.uint64)[tv] << np.uint64(6)) | tc.astype(np.uint64))
    src = np.lexsort((tc, u, tv))                       # per view: its tokens in ascending hash order
    ip = np.asarray(batch.indptr, np.int64)
    lens = (ip[1:] - ip[:-1])[src]
    nip = np.zeros(T + 1, np.int64)
    np.cumsum(lens, out=nip[1:])
    gather = np.repeat(ip[:-1][src] - nip[:-1], lens) + np.arange(int(nip[-1]), dtype=np.int64)
    out = schema.ViewBatch(rows=batch.rows, capture=batch.capture, omega=batch.omega, n_cells=batch.n_cells, bits=batch.bits,
                           tok_view=batch.tok_view, tok_cell=batch.tok_cell, indptr=nip,
                           idx=np.asarray(batch.idx)[gather], val=np.asarray(batch.val)[gather], coords=batch.coords,
                           dim=batch.dim)
    if query_bits is None:
        return out, None
    qb = np.asarray(query_bits, np.uint64)
    require(len(qb) == len(batch.rows), 'query bits must be per view of the batch')
    moved = (((qb[tv] >> tc.astype(np.uint64)) & np.uint64(1)).astype(bool))[src]     # position j now holds a query token
    newq = np.zeros(len(qb), np.uint64)
    np.bitwise_or.at(newq, tv[moved], np.left_shift(np.uint64(1), tc[moved].astype(np.uint64)))
    return out, newq


def hashed_orthonormal(D, H, purpose):
    """Deterministic random orthonormal D x H (R51): QR of the columns moments.gaussian(purpose|col=j, D), R's diagonal made
    positive, so the leading columns of a wider draw equal the narrower draw to rounding (column j depends on the draws of
    columns 0..j only)."""
    from . import moments
    require(0 <= H <= D, f'cannot draw {H} orthonormal columns in dimension {D}')
    G = np.empty((D, H))
    for j in range(H):
        G[:, j] = moments.gaussian(f'{purpose}|col={j}', D)
    Q, R = np.linalg.qr(G)
    Q *= np.where(np.diag(R) < 0, -1.0, 1.0)
    return np.ascontiguousarray(Q)


def state_to(state, device):
    """The visual state (heads = None) on a device."""
    import torch
    dev = torch.device(device)
    if state.W.device == dev:
        return state
    require(state.heads is None, 'evaluate handles the visual state (heads=None)')
    return replace(state, W=state.W.to(dev), B=state.B.to(dev), mu_c=state.mu_c.to(dev), mu=state.mu.to(dev),
                   pi=state.pi.to(dev))


def _array_sha(a):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a), dtype='<f8').tobytes()).hexdigest()


# ============================================================================================================ strata
def stratum_levels(views, by):
    """(level per view, level names) of a registered stratum variable: 'source' (schema.SOURCES), 'identity_stratum'
    (schema.STRATA, R05) or 'support_band' (identity.BANDS of the usable-cell count, R06); None when the views lack it."""
    from . import identity
    if by == 'source' and 'source_code' in views.columns:
        return views['source_code'].to_numpy(np.int64), list(schema.SOURCES)
    if by == 'identity_stratum' and 'identity_stratum' in views.columns:
        return views['identity_stratum'].to_numpy(np.int64), list(schema.STRATA)
    if by == 'support_band' and 'n_usable' in views.columns:
        return identity.band_of(views['n_usable'].to_numpy(np.int64)).astype(np.int64), [b[0] for b in identity.BANDS]
    return None, None


def stratum_weights(capture_id, level, K):
    """View mass inside each level's own population (spec §3 renormalisation "within the evaluated ... views and
    captures"): omega_i = 1 / (P_k |V_p^k|) with P_k the captures holding a view of level k and V_p^k the capture's views
    of that level. Returns (omega per view, P_k per level, tokens are weighted by omega_i / n_i)."""
    cap = np.asarray(capture_id, np.int64)
    lev = np.asarray(level, np.int64)
    _, cinv = np.unique(cap, return_inverse=True)
    key = cinv.astype(np.int64) * int(K) + lev
    uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    P = np.bincount(uk % int(K), minlength=int(K))
    return 1.0 / (P[lev] * cnt[inv]).astype(np.float64), P


def _stratum_plan(views):
    """Per registered stratum variable: levels, renormalised view masses and names (inputs of the own-mean sums)."""
    plan = {}
    for by in ('source', 'identity_stratum', 'support_band'):
        lev, names = stratum_levels(views, by)
        if lev is None:
            continue
        w, P = stratum_weights(views['capture_id'].to_numpy(np.int64), lev, len(names))
        plan[by] = dict(level=lev, weight=w, K=len(names), names=names, captures=P)
    return plan


# ============================================================================================================ the pass
class Population:
    """Float64 sums of one evaluated stream that define its descriptive denominators (amendment §3; never scoring inputs):
    capture-weighted cell sums cs_c = sum_i w_ic x_ic (mu_eval = sum_c cs_c), cell mass pi_c, the same under token weights
    (unnormalised sums and token counts), and per stratum level the capture-weighted (renormalised inside the level) and
    token-weighted sums of x. add() returns the per-view xx_i = mean_E ||x||^2 (accumulated, not assumed 1)."""

    def __init__(self, D, device, strata=None):
        import torch
        self.torch, self.D, self.dev = torch, int(D), device
        z = lambda *s: torch.zeros(*s, dtype=torch.float64, device=device)
        self.cs, self.cs_tok, self.pi, self.tokens = z(CELLS, D), z(CELLS, D), z(CELLS), z(CELLS)
        self.strata = {k: dict(cap=z(K, D), tok=z(K, D)) for k, K in (strata or {}).items()}
        self.mass = self.sq = 0.0
        self.count = dict(views=0, tokens=0, nnz=0)

    def add(self, tb, strata=None):
        torch, D = self.torch, self.D
        f64 = torch.float64
        nz = tb.nz_tok()
        nnz = int(tb.idx.shape[0])
        tok_sq = torch.zeros(tb.T, dtype=f64, device=self.dev)
        wv = tb.omega / tb.n_cells
        for a in range(0, nnz, NZ_CHUNK):
            sl = slice(a, min(nnz, a + NZ_CHUNK))
            t = nz[sl]
            v = tb.tok_view[t]
            x = tb.val[sl].to(f64)
            tok_sq.index_add_(0, t, x * x)
            key = tb.tok_cell[t] * D + tb.idx[sl]
            self.cs.view(-1).index_add_(0, key, x * wv[v])
            self.cs_tok.view(-1).index_add_(0, key, x)
            for name, (lev, w) in (strata or {}).items():
                k2 = lev[v] * D + tb.idx[sl]
                self.strata[name]['cap'].view(-1).index_add_(0, k2, x * (w / tb.n_cells)[v])
                self.strata[name]['tok'].view(-1).index_add_(0, k2, x)
        self.pi.index_add_(0, tb.tok_cell, wv[tb.tok_view])
        self.tokens.index_add_(0, tb.tok_cell, torch.ones(tb.T, dtype=f64, device=self.dev))
        xx = torch.zeros(tb.V, dtype=f64, device=self.dev).index_add_(0, tb.tok_view, tok_sq) / tb.n_cells
        self.mass += float(tb.omega.sum())
        self.sq += float((tb.omega * xx).sum())
        self.count['views'] += tb.V
        self.count['tokens'] += tb.T
        self.count['nnz'] += nnz
        return xx

    def finalize(self, plan=None):
        n = lambda t: t.detach().cpu().numpy()
        out = dict(cs=n(self.cs), pi=n(self.pi), cs_tok=n(self.cs_tok), tokens=n(self.tokens), mass=self.mass,
                   A_xx=self.sq / self.mass if self.mass > 0 else float('nan'), counts=dict(self.count), strata={})
        for name, s in self.strata.items():
            out['strata'][name] = dict(cap=n(s['cap']), tok=n(s['tok']),
                                       names=list(plan[name]['names']) if plan else None,
                                       captures=np.asarray(plan[name]['captures']) if plan else None)
        return out


def view_losses(store, state, stream, device=None, *, cuts=None, shrink='kappa', reassign=False, permuted=True,
                strata=True, batch_views=None, stage=None, block=None, progress=None):
    """One pass over a stream at a frozen visual state: per-view T (model.token_T_losses; `cuts` gives t for the leading-k
    sub-bases in column order, so one pass serves every rung of an eigen-ordered basis) and S (model.S_task_losses on the
    frozen s25_query_bits, f = 0, shrink 64/|C_i|), the constant control (d1, s0: mu_c only), the per-view ||x||^2 and the
    population sums of the amended denominators; with `permuted`, the same state scored again with every view's cells
    reassigned at inference (reassign_positions; the query cells follow their tokens). `reassign` scores a control that was
    itself trained on reassigned cells in its own convention (its guard uses a second purpose).

    `stream`: a registered stream name (identity.load_views guards apply; test rows need `stage` and `block`) or a
    StreamSource. Returns dict(arrays (per view, in global_index order), cuts, population, meta). Nothing is fitted and the
    evaluated mean is never a scoring input."""
    import torch
    from . import model
    src = stream if isinstance(stream, StreamSource) else stream_source(store, stream, batch_views, stage, block)
    dev = torch.device(device) if device is not None else state.device
    state = state_to(state, dev)
    require(state.heads is None, 'view_losses scores the visual state (heads=None); f = 0 in every solve')
    views = src.views
    gi = views['global_index'].to_numpy(np.int64)
    require('s25_query_bits' in views.columns, f'{src.name}: the views carry no s25_query_bits')
    qall = views['s25_query_bits'].to_numpy(np.uint64)
    H, D = state.H, state.D
    cl = None if cuts is None else sorted({int(k) for k in cuts} | {H})
    plan = _stratum_plan(views) if strata else {}
    pop = Population(D, dev, {k: p['K'] for k, p in plan.items()})
    names = ['n_cells', 't', 'd0', 'd1', 'xx', 's', 's0', 's_eligible', 'n_query', 'n_context'] \
        + (['t_cuts'] if cl is not None else []) + (['t_perm', 'd1_perm', 's_perm', 's0_perm'] if permuted else [])
    acc = {k: [] for k in names}
    guard = GUARD_PURPOSE if reassign else REASSIGN_PURPOSE
    cpu = lambda x: x.detach().to('cpu', torch.float64).numpy()
    v0, t0 = 0, time.perf_counter()
    for b in src.batches():
        nb = int(b.n_views)
        require(np.array_equal(np.asarray(b.rows, np.int64), gi[v0:v0 + nb]),
                f'{src.name}: the batches do not follow the stream views')
        qb = np.array(qall[v0:v0 + nb])                     # a writable copy (pandas hands out read-only views)
        if reassign:
            b, qb = reassign_positions(b, REASSIGN_PURPOSE, qb)
        tb = model.as_torch(b, dev)
        Tl = model.token_T_losses(tb, state.W, state.mu_c, state.mu, cuts=cl)
        Sl = model.S_task_losses(tb, state, qb, shrink)
        sb = {k: (torch.as_tensor(p['level'][v0:v0 + nb], device=dev), torch.as_tensor(p['weight'][v0:v0 + nb], device=dev))
              for k, p in plan.items()}
        xx = pop.add(tb, sb)
        t = Tl['t']
        if cl is not None:
            acc['t_cuts'].append(cpu(t))
            t = t[:, cl.index(H)]
        for k, x in (('n_cells', tb.n_cells), ('t', t), ('d0', Tl['d0']), ('d1', Tl['d1']), ('xx', xx), ('s', Sl['s']),
                     ('s0', Sl['s0']), ('s_eligible', Sl['eligible']), ('n_query', Sl['n_query']),
                     ('n_context', Sl['n_context'])):
            acc[k].append(cpu(x))
        if permuted:
            pb, pq = reassign_positions(b, guard, qb)
            ptb = model.as_torch(pb, dev)
            Tp = model.token_T_losses(ptb, state.W, state.mu_c)
            Sp = model.S_task_losses(ptb, state, pq, shrink)
            for k, x in (('t_perm', Tp['t']), ('d1_perm', Tp['d1']), ('s_perm', Sp['s']), ('s0_perm', Sp['s0'])):
                acc[k].append(cpu(x))
        v0 += nb
        if progress is not None:
            progress.update(views=v0)
    require(v0 == len(gi), f'{src.name}: the batches cover {v0} of {len(gi)} views')
    if dev.type == 'cuda':
        torch.cuda.synchronize(dev)
    cat = lambda k: (np.concatenate(acc[k]) if acc[k] else np.zeros((0, len(cl)) if k == 't_cuts' else 0))
    arrays = dict(global_index=gi, **{k: cat(k) for k in names})
    arrays['n_cells'] = arrays['n_cells'].astype(np.int16)
    arrays['s_eligible'] = arrays['s_eligible'] > 0.5
    for k in ('n_query', 'n_context'):
        arrays[k] = arrays[k].astype(np.int16)
    if 's_eligible' in views.columns and len(gi):
        bad = int((views['s_eligible'].to_numpy(bool) != arrays['s_eligible']).sum())
        require(bad == 0, f'{src.name}: {bad} views whose S task differs from the partition\'s s_eligible (R10)')
    population = pop.finalize(plan)
    require(len(gi) == 0 or abs(population['mass'] - 1.0) <= 1e-9,
            f'{src.name}: the view masses sum to {population["mass"]!r}, not 1 (the evaluated population\'s own omega)')
    return dict(arrays=arrays, cuts=cl, population=population,
                meta=dict(stream=src.name, reassign=bool(reassign), permuted=bool(permuted), shrink=str(shrink),
                          purpose=REASSIGN_PURPOSE if reassign else None, guard_purpose=guard if permuted else None,
                          device=str(dev), H=H, Q=state.Q, seconds=time.perf_counter() - t0,
                          counts=dict(population['counts'])))


# ============================================================================================================ captures
def capture_losses(views, arrays, keys=None):
    """Per-capture table from per-view losses (spec §5 "Capture aggregation"; ids §3, §4.1 step 1): for every metric the
    equal-view-weight mean over the capture's task-eligible views (a view is eligible where its value is finite: every
    supported view for T-type metrics, the views with a context / query task for S-type ones), NaN for a capture without
    a task. Columns: capture_id (sorted), group_id, n_views, n_views_S, the metrics (2-D arrays as <key>_<column>).
    Returns (DataFrame, denominators) with the task denominators and the mass without a task (spec §3)."""
    import pandas as pd
    cap = views['capture_id'].to_numpy(np.int64)
    uc, inv, nv = np.unique(cap, return_inverse=True, return_counts=True)
    P = len(uc)
    out = {'capture_id': uc}
    if 'group_id' in views.columns:
        g = views['group_id'].to_numpy(np.int64)
        gc = np.zeros(P, np.int64)
        gc[inv] = g
        require(np.array_equal(gc[inv], g), 'a capture lies in two dependence groups')
        out['group_id'] = gc
    out['n_views'] = nv.astype(np.int32)
    elig = np.asarray(arrays['s_eligible'], bool) if 's_eligible' in arrays else None
    if elig is not None:
        out['n_views_S'] = np.bincount(inv, weights=elig, minlength=P).astype(np.int32)
    keys = [k for k in (T_KEYS + S_KEYS + ('t_cuts',)) if k in arrays] if keys is None else list(keys)

    def mean(x):
        ok = np.isfinite(x)
        n = np.bincount(inv, weights=ok, minlength=P)
        s = np.bincount(inv, weights=np.where(ok, x, 0.0), minlength=P)
        return np.where(n > 0, s / np.maximum(n, 1), np.nan)
    for k in keys:
        x = np.asarray(arrays[k], np.float64)
        require(x.shape[0] == len(cap), f'{k}: one row per view expected')
        if x.ndim == 1:
            out[k] = mean(x)
        else:
            for j in range(x.shape[1]):
                out[f'{k}_{j}'] = mean(x[:, j])
    den = dict(captures=int(P), views=int(len(cap)))
    if 'n_cells' in arrays:
        n = np.asarray(arrays['n_cells'], np.int64)
        den.update(tokens=int(n.sum()), one_cell_views=int((n == 1).sum()))
    if elig is not None:
        nS = out['n_views_S']
        PS = int((nS > 0).sum())
        den['S'] = dict(captures=PS, views=int(elig.sum()),
                        query_cells=int(np.asarray(arrays['n_query'], np.int64)[elig].sum()) if 'n_query' in arrays else None,
                        context_cells=int(np.asarray(arrays['n_context'], np.int64)[elig].sum()) if 'n_context' in arrays else None,
                        capture_mass_without_task=float((P - PS) / P) if P else None,
                        within_capture_view_mass_without_task=float((1.0 - nS[nS > 0] / nv[nS > 0]).sum() / P) if P else None)
    den['T'] = dict(captures=int(P), views=int(len(cap)), capture_mass_without_task=0.0)
    return pd.DataFrame(out), den


def population_value(cap_values):
    """Capture-weighted population value of a per-capture metric: the mean over the captures with a task (mass 1/P_task),
    and that count."""
    x = np.asarray(cap_values, np.float64)
    ok = np.isfinite(x)
    return (float(x[ok].mean()) if ok.any() else None), int(ok.sum())


# ============================================================================================================ fidelity
def population_moments(ref_views, ref_caps, population):
    """Model-independent moments of an evaluated population from its saved arrays (amendment §3): A_xx = A_eval||x||^2,
    ||mu_eval||^2, D_eval = A_xx - ||mu_eval||^2 (own capture-weighted global mean), A_d1 = A_eval||x - mu_c,train||^2 (the
    framing-baseline numerator), A_d0 = A_eval||x - mu_train||^2 (the pre-amendment denominator R12, for comparison),
    D_cell_own = A_eval||x - mu_c,eval||^2 (own cell means); the same under token weights with their own means (weight
    1/N per token); and A_s0 over the captures with an S task. Training means enter d0, d1 and s0 only."""
    pop = population
    mass = float(pop['mass'])
    cs, pi = np.asarray(pop['cs'], np.float64) / mass, np.asarray(pop['pi'], np.float64) / mass
    A_xx, _ = population_value(ref_caps['xx'])
    mu = cs.sum(0)
    ok = pi > 0
    out = dict(captures=int(len(ref_caps)), A_xx=A_xx, mu_eval_sq=float(mu @ mu), D_eval=float(A_xx - mu @ mu),
               A_d1=population_value(ref_caps['d1'])[0], A_d0=population_value(ref_caps['d0'])[0],
               D_cell_own=float(A_xx - np.sum(np.sum(cs[ok] ** 2, 1) / pi[ok])), pass_A_xx=float(pop['A_xx']))
    n = np.asarray(ref_views['n_cells'], np.float64)
    N = float(n.sum())
    tok = np.asarray(pop['tokens'], np.float64)
    cst = np.asarray(pop['cs_tok'], np.float64)
    mut = cst.sum(0) / N
    okt = tok > 0
    xx_tok = float(n @ np.asarray(ref_views['xx'], np.float64) / N)
    out['token'] = dict(tokens=int(N), A_xx=xx_tok, mu_eval_sq=float(mut @ mut), D_eval=float(xx_tok - mut @ mut),
                        A_d1=float(n @ np.asarray(ref_views['d1'], np.float64) / N),
                        A_d0=float(n @ np.asarray(ref_views['d0'], np.float64) / N),
                        D_cell_own=float(xx_tok - np.sum(np.sum(cst[okt] ** 2, 1) / tok[okt]) / N))
    if 's0' in ref_caps:
        out['A_s0'], out['captures_S'] = population_value(ref_caps['s0'])
    return out


def _ratio(num, den):
    """1 - num / den, or None when the denominator is zero within the accumulation tolerance (undefined, never fabricated)."""
    if num is None or den is None or not np.isfinite(den) or den <= DEN_TOL:
        return None
    return float(1.0 - num / den)


def fidelity_table(T, pm, T_tok=None):
    """Fidelity of one model on one evaluated population (amendment §3), from saved numbers: R_T = 1 - T_eval / D_eval with
    D_eval the population's own-mean variance; the framing baseline 1 - A_eval||x - mu_c,train||^2 / D_eval disclosed apart
    from the projection gain of W (R_T = baseline + gain); cell-centred retention under the population's own cell means and
    under the training cell means; token-weighted retention with its own mean and denominator (the same per-token errors
    of the same model, token weights). A zero denominator leaves the ratio undefined (None) and the absolute losses stand.
    The pre-amendment retention (R12 denominator A_eval||x - mu_train||^2) is listed for comparison only."""
    D = pm['D_eval']
    R = _ratio(T, D)
    base = _ratio(pm['A_d1'], D)
    out = dict(T=float(T), D_eval=float(D), defined=R is not None, R_T=R, framing_baseline=base,
               projection_gain=None if R is None else float(R - base), A_xx=pm['A_xx'], mu_eval_sq=pm['mu_eval_sq'],
               A_d1=pm['A_d1'],
               cell_centred=dict(own_cell_means=dict(denominator=pm['D_cell_own'], R=_ratio(T, pm['D_cell_own']),
                                                     what='A_eval||x - mu_c,eval||^2'),
                                 training_cell_means=dict(denominator=pm['A_d1'], R=_ratio(T, pm['A_d1']),
                                                          what='A_eval||x - mu_c,train||^2 (the projection alone)')),
               pre_amendment=dict(denominator=pm['A_d0'], R=_ratio(T, pm['A_d0']),
                                  what='A_eval||x - mu_train||^2 (R12; comparison only)'))
    if R is None:
        out['note'] = 'D_eval is zero within tolerance: the retention is undefined; absolute losses and zero variation reported'
    if T_tok is not None:
        tk = pm['token']
        Rt = _ratio(T_tok, tk['D_eval'])
        bt = _ratio(tk['A_d1'], tk['D_eval'])
        out['token_weighted'] = dict(T=float(T_tok), D_eval=tk['D_eval'], defined=Rt is not None, R_T=Rt, framing_baseline=bt,
                                     projection_gain=None if Rt is None else float(Rt - bt),
                                     cell_centred_own=_ratio(T_tok, tk['D_cell_own']),
                                     cell_centred_training=_ratio(T_tok, tk['A_d1']),
                                     what='token weights 1/N; the model\'s per-token errors (training mu_c, W); denominator '
                                          'centred on the evaluated population\'s own token-weighted mean')
    return out


def token_weighted(values, n_cells):
    """Token-weighted population value of a per-view mean over cells: sum_i n_i v_i / sum_i n_i."""
    n = np.asarray(n_cells, np.float64)
    return float(n @ np.asarray(values, np.float64) / n.sum())


def fidelity_rule(gen):
    """The amended fidelity rule (amendment §3; config PENDING 'fidelity_constraint'): refuses in production until its
    implementation is certified; the smoke runs it uncertified."""
    rule = C.require_amendment('fidelity_constraint', gen)
    part = C.CONTRACT['partial_fidelity']['value']
    return dict(target=float(C.CONTRACT['fidelity_target']['value']), sensitivity=float(C.CONTRACT['fidelity_sensitivity']['value']),
                partial_tolerance=float(part['tolerance']), partial_sensitivities=[float(x) for x in part['sensitivities']],
                uncertified=bool(rule.get('placeholder')), reading='R67')


def fidelity_compatible(R_T, gen):
    """Amendment §3: "A joint candidate is fidelity-compatible if it itself reaches .95, regardless of whether its tiny
    difference from PCA is statistically detectable." A pure function of the saved R_T (so it cannot change when identical
    evaluation observations are replicated); the .90 crossing is the separately labelled cheaper sensitivity; an undefined
    R_T (None) is neither compatible nor a failure of the candidate."""
    rule = fidelity_rule(gen)
    ok = None if R_T is None else bool(R_T >= rule['target'])
    return dict(compatible=ok, sensitivity_compatible=None if R_T is None else bool(R_T >= rule['sensitivity']),
                R_T=R_T, target=rule['target'], sensitivity=rule['sensitivity'], defined=R_T is not None,
                uncertified=rule['uncertified'])


def partial_winner_ok(T, T_best, D_eval, gen):
    """Amendment §3 partial instrument: "(T - T_best)/D_eval <= .01" at the largest completed comparable capacity when the
    .95 target is unmet, with the saved-results sensitivities at 0 and .005. A pure function of saved numbers; undefined
    when D_eval is zero within tolerance."""
    rule = fidelity_rule(gen)
    if D_eval is None or not np.isfinite(D_eval) or D_eval <= DEN_TOL:
        return dict(cost=None, ok=None, sensitivities={str(x): None for x in rule['partial_sensitivities']}, defined=False,
                    tolerance=rule['partial_tolerance'], uncertified=rule['uncertified'])
    cost = float((T - T_best) / D_eval)
    return dict(cost=cost, ok=bool(cost <= rule['partial_tolerance']), defined=True, tolerance=rule['partial_tolerance'],
                sensitivities={str(x): bool(cost <= x) for x in rule['partial_sensitivities']}, uncertified=rule['uncertified'])


# ============================================================================================================ products
def reference_identity(src, state, reassign):
    """What the model-independent arrays of an evaluation depend on: the stream's views and task cells, the training means
    of the state (d0, d1, s0), and the position convention."""
    return dict(stream=src.name, views_sha256=src.views_sha(), n_views=int(len(src.views)), dim=int(state.D),
                mu_c_sha256=_array_sha(state.mu_c.detach().cpu().numpy()), mu_sha256=_array_sha(state.mu.detach().cpu().numpy()),
                reassign=bool(reassign), purpose=REASSIGN_PURPOSE if reassign else None, query='s25_query_bits',
                guard_purpose=GUARD_PURPOSE if reassign else REASSIGN_PURPOSE)


def reference_dir(store, ident):
    return store.path('out', 'trials', '_reference', digest(ident)[:16], 'reference.json').parent


def _write_parquet(path, df):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)
    return path


def _flock(path):
    f = open(path, 'a')
    fcntl.flock(f, fcntl.LOCK_EX)
    return f


def _ensure_reference(store, ident, src, res):
    """Write the reference of (stream, training means, position convention) once: views.npz (float64: n_cells, xx, d0, d1,
    s0, task counts, and d1 / s0 under the inference guard), captures.parquet, population.npz (the own-mean sums) and
    reference.json (identity, denominators, population moments). An existing reference is checked against this pass (the
    population moments agree to REF_RTOL) and left untouched. Returns (dir, json dict, capture table)."""
    import pandas as pd
    d = reference_dir(store, ident)
    A = res['arrays']
    views = src.views
    ref_arrays = {k: A[k] for k in REF_VIEW_KEYS if k in A}
    caps, den = capture_losses(views, ref_arrays, [k for k in ('xx', 'd0', 'd1', 's0', 'd1_perm', 's0_perm') if k in ref_arrays])
    pm = population_moments(ref_arrays, caps, res['population'])
    rj = d / 'reference.json'
    lock = _flock(d / 'lock')
    try:
        if rj.exists():
            old = json.loads(rj.read_text())
            require(old['identity'] == clean(ident), f'{d}: reference of another identity')
            for k in ('A_xx', 'mu_eval_sq', 'A_d1', 'A_d0'):
                a, b = float(old['moments'][k]), float(pm[k])
                require(abs(a - b) <= REF_RTOL * max(abs(a), abs(b), 1e-300),
                        f'{d}: this pass disagrees with the stored reference on {k} ({b!r} vs {a!r})')
            require(old['denominators']['captures'] == den['captures'] and old['denominators']['views'] == den['views'],
                    f'{d}: this pass disagrees with the stored reference on its counts')
            if 'd1_perm' in ref_arrays and not old.get('has_guard'):
                pass            # the stored reference came from a pass without the guard; it is rewritten below
            else:
                return d, old, pd.read_parquet(d / 'captures.parquet')
        pop = res['population']
        nbytes = sum(np.asarray(v).nbytes for v in ref_arrays.values()) + pop['cs'].nbytes * 2 + caps.memory_usage().sum()
        store.require_space('out', int(nbytes))
        flat = dict(cs=pop['cs'], pi=pop['pi'], cs_tok=pop['cs_tok'], tokens=pop['tokens'],
                    mass=np.float64(pop['mass']), A_xx=np.float64(pop['A_xx']))
        for name, s in pop['strata'].items():
            flat[f'{name}__cap'], flat[f'{name}__tok'] = s['cap'], s['tok']
            flat[f'{name}__captures'] = np.asarray(s['captures'], np.int64)
        atomic_npz(d / 'population.npz', **flat)
        atomic_npz(d / 'views.npz', global_index=A['global_index'], **ref_arrays)
        _write_parquet(d / 'captures.parquet', caps)
        out = dict(identity=ident, key=digest(ident), denominators=den, moments=pm, has_guard='d1_perm' in ref_arrays,
                   strata={name: dict(names=s['names']) for name, s in pop['strata'].items()},
                   files={f: fast_identity(d / f) for f in ('views.npz', 'captures.parquet', 'population.npz')},
                   counts=res['meta']['counts'], device=res['meta']['device'], created=time.strftime('%Y-%m-%d %H:%M:%S'))
        atomic_json(rj, out)
        return d, json.loads(rj.read_text()), caps
    finally:
        lock.close()


def untrained_losses(store, state, src, ref_dir, device=None, reassign=False, shrink='kappa'):
    """Untrained control (contract "Evaluation guards"): a hashed random orthonormal W of the same H with B = 0 (so Q = 0),
    the state's means and lambda_a, scored like any state. Cached beside the reference per (H, lambda_a) with its record
    (it depends on nothing else). Returns (arrays t, s; record)."""
    import torch
    from . import model
    H, la = int(state.H), float(state.pen.lambda_a)
    p = Path(ref_dir) / f'untrained_H{H}_la{la!r}.npz'
    rp = p.with_suffix('.json')
    if p.exists() and rp.exists():
        rec = json.loads(rp.read_text())
        if rec.get('file', {}).get('bytes') == p.stat().st_size and rec.get('views_sha256') == src.views_sha():
            with np.load(p) as z:
                return {k: z[k] for k in z.files}, dict(rec, cached=True)
    dev = torch.device(device) if device is not None else state.device
    W = torch.as_tensor(hashed_orthonormal(state.D, H, UNTRAINED_PURPOSE), dtype=torch.float64, device=dev)
    st = model.State(W=W, B=torch.zeros(CELLS, H, 0, dtype=torch.float64, device=dev), mu_c=state.mu_c.to(dev),
                     mu=state.mu.to(dev), pi=state.pi.to(dev), pen=replace(state.pen), heads=None)
    r = view_losses(store, st, src, dev, shrink=shrink, reassign=reassign, permuted=False, strata=False)
    arrays = dict(global_index=r['arrays']['global_index'], t=r['arrays']['t'], s=r['arrays']['s'])
    atomic_npz(p, **arrays)
    rec = dict(purpose=UNTRAINED_PURPOSE, H=H, lambda_a=la, shrink=str(shrink), views_sha256=src.views_sha(),
               seconds=r['meta']['seconds'], file=fast_identity(p, full=False), cached=False)
    atomic_json(rp, rec)
    return arrays, rec


def evaluate_state(store, state, stream, out_dir, device=None, *, reassign=False, controls=CONTROLS, cuts=None,
                   decisive=False, stage=None, block=None, batch_views=None, shrink='kappa', label=None):
    """Score a frozen visual state on one stream and write its loss products (INTERFACE NOTES of the build report):
      <out_dir>/<stream>_views.npz        per view (sorted global_index): t, s and, with the guard, t_perm, s_perm; t_cuts
                                          and cuts when asked; float32, float64 for `decisive` models
      <out_dir>/<stream>_captures.parquet per capture: capture_id, group_id, n_views, n_views_S, the same metrics (float64)
      <out_dir>/<stream>_summary.json     denominators, the controls (scored first), T, S, the fidelity table, files
      <out>/trials/_reference/<key>/      once per (stream, training means, position convention): views.npz, captures.parquet,
                                          population.npz, reference.json, and the untrained control per (H, lambda_a)
    Order (contract "Evaluation guards"): the untrained control, then the pass that yields the constant control (mu_c
    only), the permuted-position guard and the state's own losses; the summary lists the controls before the metrics.
    Returns the summary."""
    import torch
    from . import model  # noqa: F401  (the engine must import before any pass)
    t_all = time.perf_counter()
    src = stream if isinstance(stream, StreamSource) else stream_source(store, stream, batch_views, stage, block)
    dev = torch.device(device) if device is not None else state.device
    state = state_to(state, dev)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ident = reference_identity(src, state, reassign)
    rdir = reference_dir(store, ident)
    seconds = {}
    unt = urec = None
    if 'untrained' in controls:
        unt, urec = untrained_losses(store, state, src, rdir, dev, reassign, shrink)
        seconds['untrained'] = 0.0 if urec.get('cached') else float(urec['seconds'])
    res = view_losses(store, state, src, dev, cuts=cuts, shrink=shrink, reassign=reassign, permuted='permuted' in controls)
    seconds['pass'] = float(res['meta']['seconds'])
    tw = time.perf_counter()
    A = res['arrays']
    rdir, ref, ref_caps = _ensure_reference(store, ident, src, res)
    pm = ref['moments']
    views = src.views
    trial_arrays = {k: A[k] for k in TRIAL_VIEW_KEYS if k in A}
    trial_arrays['s_eligible'] = A['s_eligible']
    if res['cuts'] is not None:
        trial_arrays['t_cuts'] = A['t_cuts']
    caps, _ = capture_losses(views, trial_arrays, [k for k in trial_arrays if k != 's_eligible'])
    require(np.array_equal(caps['capture_id'].to_numpy(), ref_caps['capture_id'].to_numpy()),
            'the reference captures differ from this pass')
    den = ref['denominators']                                # task denominators of the stream (spec §3), from the reference
    dt = np.float64 if decisive else np.float32
    vp, cp = out_dir / f'{src.name}_views.npz', out_dir / f'{src.name}_captures.parquet'
    store.require_space('out', int(sum(np.asarray(v).nbytes for v in trial_arrays.values()) + caps.memory_usage().sum()))
    save = {k: np.asarray(v, dt) for k, v in trial_arrays.items() if k != 's_eligible'}
    if res['cuts'] is not None:
        save['cuts'] = np.asarray(res['cuts'], np.int64)
        caps = caps.rename(columns={f't_cuts_{j}': f't_cut_{k}' for j, k in enumerate(res['cuts'])})
    atomic_npz(vp, global_index=A['global_index'], **save)
    _write_parquet(cp, caps)
    # ---- controls first (contract "Evaluation guards": scored before any metric is read)
    n = A['n_cells']
    ctl = dict(order=['untrained', 'constant', 'permuted', 'state'],
               constant=dict(what='mu_c only (no basis, no scene): T = A[d1], S = A[s0]', T=pm['A_d1'], S=pm.get('A_s0'),
                             R_T=_ratio(pm['A_d1'], pm['D_eval'])))
    guards = dict(t_le_constant=bool(np.all(A['t'] <= A['d1'] * (1 + 1e-12) + 1e-15)))
    if unt is not None:
        ucap, _ = capture_losses(views, dict(t=unt['t'], s=unt['s']), ['t', 's'])
        uT, uS = population_value(ucap['t'])[0], population_value(ucap['s'])[0]
        ctl['untrained'] = dict(what='hashed random orthonormal W of the same H, B = 0', purpose=UNTRAINED_PURPOSE, T=uT, S=uS,
                                R_T=_ratio(uT, pm['D_eval']), cached=bool(urec.get('cached')))
        guards['untrained_le_constant'] = bool(np.all(unt['t'] <= A['d1'] * (1 + 1e-12) + 1e-15))
    if 't_perm' in A:
        pT, pS = population_value(caps['t_perm'])[0], population_value(caps['s_perm'])[0]
        ctl['permuted'] = dict(what='the state with every view\'s cells reassigned at inference', purpose=res['meta']['guard_purpose'],
                               T=pT, S=pS, R_T=_ratio(pT, pm['D_eval']),
                               constant=dict(T=population_value(ref_caps['d1_perm'])[0] if 'd1_perm' in ref_caps else None,
                                             S=population_value(ref_caps['s0_perm'])[0] if 's0_perm' in ref_caps else None))
    # ---- the state's own metrics
    T, PT = population_value(caps['t'])
    S, PS = population_value(caps['s'])
    fid = fidelity_table(T, pm, token_weighted(A['t'], n) if len(n) else None)
    if unt is not None:
        guards.update(T_below_untrained=bool(T < ctl['untrained']['T']), S_below_untrained=None if S is None else bool(S < ctl['untrained']['S']))
    guards['S_below_constant'] = None if S is None or pm.get('A_s0') is None else bool(S < pm['A_s0'])
    if 't_perm' in A:
        guards.update(permuted_T_minus_T=float(ctl['permuted']['T'] - T),
                      permuted_S_minus_S=None if S is None else float(ctl['permuted']['S'] - S))
    guards['ok'] = bool(guards['t_le_constant'] and guards.get('untrained_le_constant', True))
    summary = dict(stream=src.name, label=label, reassign=bool(reassign),
                   state=dict(H=int(state.H), Q=int(state.Q), alpha=float(state.pen.alpha), lambda_a=float(state.pen.lambda_a),
                              lambda_q=float(state.pen.lambda_q), lambda_B=float(state.pen.lambda_B)),
                   reference=dict(key=ref['key'], dir=str(rdir), relative=os.path.relpath(rdir, store.out)),
                   denominators=den, controls=ctl, guards=guards, T=T, S=S, captures_T=PT, captures_S=PS, fidelity=fid,
                   cuts=(None if res['cuts'] is None else
                         {str(k): population_value(caps[f't_cut_{k}'])[0] for k in res['cuts']}),
                   dtype=np.dtype(dt).name, device=str(dev), source=src.info,
                   files=dict(views=fast_identity(vp), captures=fast_identity(cp)))
    seconds['write'] = time.perf_counter() - tw
    seconds['total'] = time.perf_counter() - t_all
    summary['seconds'] = seconds
    atomic_json(out_dir / f'{src.name}_summary.json', summary)
    return summary


def load_summary(losses_dir, stream):
    return json.loads((Path(losses_dir) / f'{stream}_summary.json').read_text())


def _reference_path(losses_dir, stream, out=None):
    s = load_summary(losses_dir, stream)
    p = Path(s['reference']['dir'])
    if not p.exists() and out is not None:
        p = Path(out) / s['reference']['relative']
    require(p.exists(), f'{losses_dir}: the reference directory {p} is absent')
    return p


def load_reference(ref_dir, population=False):
    """A stored reference: dict(json, views (dict of arrays), captures (DataFrame)[, population (dict of arrays)])."""
    import pandas as pd
    d = Path(ref_dir)
    out = dict(json=json.loads((d / 'reference.json').read_text()), captures=pd.read_parquet(d / 'captures.parquet'))
    with np.load(d / 'views.npz') as z:
        out['views'] = {k: z[k] for k in z.files}
    if population:
        with np.load(d / 'population.npz') as z:
            out['population'] = {k: z[k] for k in z.files}
    return out


def load_view_losses(losses_dir, stream, reference=True, out=None):
    """Per-view arrays of one evaluated trial (global_index order): its own (t, s, guard, cuts) and, with `reference`, the
    model-independent ones (n_cells, xx, d0, d1, s0, s_eligible, n_query, n_context, d1_perm, s0_perm)."""
    with np.load(Path(losses_dir) / f'{stream}_views.npz') as z:
        a = {k: z[k] for k in z.files}
    if reference:
        r = load_reference(_reference_path(losses_dir, stream, out))['views']
        require(np.array_equal(r['global_index'], a['global_index']), 'reference views differ from the trial views')
        a.update({k: v for k, v in r.items() if k != 'global_index'})
    return a


def load_capture_losses(losses_dir, stream, reference=True, out=None):
    """Per-capture table of one evaluated trial (capture_id order) and, with `reference`, the model-independent columns
    (xx, d0, d1, s0, d1_perm, s0_perm) beside it."""
    import pandas as pd
    df = pd.read_parquet(Path(losses_dir) / f'{stream}_captures.parquet')
    if reference:
        r = pd.read_parquet(_reference_path(losses_dir, stream, out) / 'captures.parquet')
        require(np.array_equal(r['capture_id'].to_numpy(), df['capture_id'].to_numpy()), 'reference captures differ')
        for k in r.columns:
            if k not in df.columns:
                df[k] = r[k].to_numpy()
    return df


def capture_meta(store, capture_ids, columns=('group_id', 'creator_id', 'source_code', 'identity_stratum')):
    """Ledger columns of captures (captures_partition.parquet, position == capture_id): the creator of the leverage
    diagnostic (-1 = not recorded; a diagnostic, never a population weight: R57), source and identity stratum."""
    import pyarrow.parquet as pq
    t = pq.read_table(store.out / 'captures_partition.parquet', columns=['capture_id', *columns]).to_pandas()
    require(np.array_equal(t['capture_id'].to_numpy(np.int64), np.arange(len(t))), 'captures ledger: position != capture_id')
    return t.iloc[np.asarray(capture_ids, np.int64)].reset_index(drop=True)


# ============================================================================================================ blocks
def block_keys(e, n, side, origin=(0.0, 0.0)):
    """Square LV95 blocks of side `side` (metres) on a grid through `origin`: packed id ((ix + 2^20) << 32) | (iy + 2^20)
    with ix = floor((E - ox)/side), iy = floor((N - oy)/side) (the id of dependence.block_ids, so blocks.parquet and this
    function agree column for column), -1 where a coordinate is missing (the caller keeps such groups as separate
    group-only units; amendment §4.3: "they do not acquire geographic independence from an invented coordinate")."""
    e, n = np.asarray(e, np.float64), np.asarray(n, np.float64)
    ok = np.isfinite(e) & np.isfinite(n)
    ix = np.floor((np.where(ok, e, 0.0) - origin[0]) / side).astype(np.int64)
    iy = np.floor((np.where(ok, n, 0.0) - origin[1]) / side).astype(np.int64)
    return np.where(ok, ((ix + BLOCK_OFFSET) << 32) | (iy + BLOCK_OFFSET), -1)


@dataclass
class BlockDesign:
    """The frozen block scheme (amendment §4.2-4.3): primary side B = max(10 km, 2 b) from the dependence receipt, or the
    10-km descriptive scaffold when the range is absent or unresolved; sides B/2, B, 2B (never below 5 km), each on four
    grid origins (0, 0), (B'/2, 0), (0, B'/2), (B'/2, B'/2); whole dependence groups assigned by their median coordinate."""
    gen: object
    B: float
    b: float | None
    range_status: str                  # 'resolved' | 'unresolved'
    inference_status: str              # 'unresolved' on the scaffold; else decided per comparison (paired_bootstrap)
    scaffold: bool
    sides: dict
    group_e: np.ndarray
    group_n: np.ndarray
    source: dict
    rule: dict
    uncertified: bool = False

    def origins(self, label):
        s = self.sides[label]
        return [(0.0, 0.0), (s / 2, 0.0), (0.0, s / 2), (s / 2, s / 2)]

    def keys(self, group_id, label='B', origin=0):
        """Block key of each group at a side and origin; a group without a median coordinate is its own unit (negative
        key -(group_id + 1))."""
        g = np.asarray(group_id, np.int64)
        k = block_keys(self.group_e[g], self.group_n[g], self.sides[label], self.origins(label)[origin])
        return np.where(k >= 0, k, -(g + 1))

    def table(self, group_id=None):
        """Block ids of groups at every side and origin (columns block_<side>_<origin>), for publication."""
        import pandas as pd
        g = np.arange(len(self.group_e)) if group_id is None else np.asarray(group_id, np.int64)
        out = {'group_id': g, 'has_coordinate': np.isfinite(self.group_e[g]) & np.isfinite(self.group_n[g])}
        for lab in SIDES:
            for o in range(4):
                out[f'block_{lab.replace("/", "_")}_{o}'] = self.keys(g, lab, o)
        return pd.DataFrame(out)

    def describe(self):
        return dict(B=self.B, b=self.b, range_status=self.range_status, inference_status=self.inference_status,
                    scaffold=self.scaffold, sides=dict(self.sides), source=self.source, uncertified=self.uncertified,
                    groups=int(len(self.group_e)),
                    groups_without_coordinate=int((~(np.isfinite(self.group_e) & np.isfinite(self.group_n))).sum()))


def block_design(store, dependence=None, groups=None, verify=True):
    """The block design of this generation (amendment §4.2-4.3) through require_amendment('geographic_holdout_dependence').

    Reads the frozen `b`, `B` and `status` of out/dependence/dependence.json when the dependence stage has a verifying
    receipt and its status is 'resolved' (then B must equal max(10 km, 2 b)); when the receipt is absent or the range is
    unresolved, B = 10 km "only as a descriptive scaffold" and inference_status = 'unresolved' (fitting, scoring and
    reporting continue; no independence-based promotion). `dependence` (dict with b, B, status) and `groups` (table with
    group_id, median_e, median_n) replace the stored products for known-answer checks. Groups are assigned by their median
    coordinate (groups_partition.parquet), never by a model outcome."""
    rule = C.require_amendment('geographic_holdout_dependence', store.gen)
    br = C.CONTRACT['block_rule']['value']
    floor_m, min_side = 10000.0, float(br['min_side_m'])
    src = dict(path=None, receipt=False)
    dep = dependence
    if dep is None:
        p = store.out / 'dependence' / 'dependence.json'
        if store.receipt_path('dependence').exists():
            if verify:
                store.verify('dependence')
            require(p.exists(), f'{p} absent although the dependence stage has a receipt')
            dep = json.loads(p.read_text())
            src = dict(path=str(p), receipt=True, sha256=sha(p))
        elif p.exists():
            src = dict(path=str(p), receipt=False, note='dependence.json without a stage receipt is not frozen: ignored')
    else:
        src = dict(path=None, receipt=False, note='dependence values supplied by the caller')
    status = str((dep or {}).get('status', 'absent')).lower()
    b = (dep or {}).get('b')
    resolved = dep is not None and status == 'resolved' and b is not None and np.isfinite(float(b))
    if resolved:
        b = float(b)
        B = float(dep['B'])
        require(abs(B - max(floor_m, 2.0 * b)) <= 1e-6 * B, f'dependence receipt: B = {B} is not max(10 km, 2 b) for b = {b}')
    else:
        b, B = None, floor_m
    src.update(status_read=status, B_read=(dep or {}).get('B'), b_read=(dep or {}).get('b'))
    if groups is None:
        import pyarrow.parquet as pq
        if verify:
            store.verify('partitions')
        groups = pq.read_table(store.out / 'groups_partition.parquet', columns=['group_id', 'median_e', 'median_n']).to_pandas()
    gid = groups['group_id'].to_numpy(np.int64)
    require(len(np.unique(gid)) == len(gid), 'group table with repeated group ids')
    n = int(gid.max()) + 1 if len(gid) else 0
    ge, gn = np.full(n, np.nan), np.full(n, np.nan)
    ge[gid], gn[gid] = groups['median_e'].to_numpy(np.float64), groups['median_n'].to_numpy(np.float64)
    sides = {'B/2': max(B / 2, min_side), 'B': max(B, min_side), '2B': max(2 * B, min_side)}
    design = BlockDesign(gen=store.gen, B=B, b=b, range_status='resolved' if resolved else 'unresolved',
                         inference_status='decided per comparison' if resolved else STATUS_UNRESOLVED, scaffold=not resolved,
                         sides=sides, group_e=ge, group_n=gn, source=src,
                         rule=dict(block=br, eligibility=C.CONTRACT['inference_eligibility']['value'],
                                   resamples=int(C.CONTRACT['bootstrap_resamples']['value']),
                                   level=float(C.CONTRACT['comparison_interval']['value'])),
                         uncertified=bool(rule.get('placeholder')))
    bp = store.out / 'dependence' / 'blocks.parquet'
    if src.get('receipt') and bp.exists():          # the frozen block table and this rule must be one assignment
        import pyarrow.parquet as pq
        bt = pq.read_table(bp).to_pandas()
        cols = {(lab, o): f'block_{DEPENDENCE_SIDES[lab]}_o{o}' for lab in SIDES for o in range(4)}
        if 'group_id' in bt.columns and all(c in bt.columns for c in cols.values()):
            g = bt['group_id'].to_numpy(np.int64)
            bad = [c for (lab, o), c in cols.items() if not np.array_equal(design.keys(g, lab, o), bt[c].to_numpy(np.int64))]
            require(not bad, f'{bp}: the frozen block ids differ from the assignment rule in {bad}')
            src['blocks_parquet'] = dict(path=str(bp), checked_columns=len(cols), groups=int(len(g)))
        else:
            src['blocks_parquet'] = dict(path=str(bp), checked_columns=0, note='columns not recognised; not compared')
    return design


# ============================================================================================================ bootstrap
def resample_counts(K, R, purpose):
    """R deterministic resample vectors of K blocks drawn with replacement (R51: draw k of replicate r is
    floor(K * u) with u from the top 53 bits of store.stream(purpose, r * K + k)); (R, K) int32 counts, each row summing to
    K. The same purpose and K give the same vectors for every model, metric and stratum."""
    if K <= 0:
        return np.zeros((R, 0), np.int32)
    u = hstream(purpose, np.arange(R * K, dtype=np.uint64)) >> np.uint64(11)
    idx = np.minimum((u.astype(np.float64) * (K / 2.0 ** 53)).astype(np.int64), K - 1)
    flat = np.repeat(np.arange(R, dtype=np.int64), K) * K + idx
    return np.bincount(flat, minlength=R * K).reshape(R, K).astype(np.int32)


def _origin_stats(S, N, G_N, R, purpose, level, elig):
    """One origin: the ratio estimate sum S_j / sum N_j over occupied blocks, its bootstrap replicates
    sum c_j S_j / sum c_j N_j, SE (ddof 1), percentile interval, effective counts and the eligibility conditions."""
    K = len(N)
    tot = float(N.sum())
    est = float(S.sum() / tot) if tot > 0 else float('nan')
    reasons = []
    reps = np.full(R, np.nan)
    if K >= 1 and tot > 0:
        Cm = resample_counts(K, R, purpose).astype(np.float64)
        den = Cm @ N
        if np.any(den <= 0):
            reasons.append('a resample with zero eligible mass')
        reps = np.where(den > 0, (Cm @ S) / np.where(den > 0, den, 1.0), np.nan)
    if K < 2:
        reasons.append('fewer than two occupied blocks')
    fin = reps[np.isfinite(reps)]
    if len(np.unique(fin)) < 2 and np.any(S != 0):
        reasons.append('fewer than two distinct replicate values')
    q = (1.0 - level) / 2.0
    ok = len(fin) >= 2
    keff = float(tot ** 2 / np.sum(N ** 2)) if tot > 0 else 0.0
    share = float(N.max() / tot) if tot > 0 else None
    cond = dict(min_blocks=bool(K >= elig['min_blocks']), min_keff=bool(keff >= elig['min_keff']),
                max_block_share=bool(share is not None and share <= elig['max_block_share']), nondegenerate=not reasons)
    return dict(estimate=est, se=float(np.std(fin, ddof=1)) if ok else None,
                lo=float(np.quantile(fin, q)) if ok else None, hi=float(np.quantile(fin, 1.0 - q)) if ok else None,
                n_blocks=int(K), K_eff=keff, max_block_share=share, n_groups=int(len(G_N)),
                G_eff=float(G_N.sum() ** 2 / np.sum(G_N ** 2)) if len(G_N) else 0.0,
                max_group_share=float(G_N.max() / G_N.sum()) if len(G_N) else None,
                degenerate=bool(reasons), degenerate_reasons=reasons, conditions=cond, admissible=bool(all(cond.values()))), reps


def ratio_bootstrap(num, den, group_id, design, *, R=None, purpose=BOOT_PURPOSE, level=None, sides=SIDES, _reps=None):
    """Capture-weighted ratio block bootstrap of sum_p num_p / sum_p den_p (amendment §4.3: "For block j store paired
    loss-difference sum S_j and eligible capture mass N_j. Each replicate is sum_j c_j S_j / sum_j c_j N_j, not the
    unweighted mean of block means"). Whole dependence groups are the indivisible units (a group's captures stay together
    wherever its route extends); blocks are those holding eligible mass (N_j > 0); resample vectors come from
    store.stream(purpose|side|origin) and are shared by every statistic of the same purpose and block count. Per side:
    the four origins with estimate, SE, percentile interval, K, K_eff, largest block share, group counts and the
    eligibility conditions; the envelope (minimum lower, maximum upper), the largest SE, and whether every origin meets the
    count conditions. Calls require_amendment('geographic_holdout_dependence')."""
    C.require_amendment('geographic_holdout_dependence', design.gen)
    R = int(design.rule['resamples'] if R is None else R)
    level = float(design.rule['level'] if level is None else level)
    elig = design.rule['eligibility']
    num, den = np.asarray(num, np.float64), np.asarray(den, np.float64)
    g = np.asarray(group_id, np.int64)
    require(len(num) == len(den) == len(g), 'one numerator, denominator and group per capture')
    ug, ginv = np.unique(g, return_inverse=True)
    Sg = np.bincount(ginv, weights=num, minlength=len(ug))
    Ng = np.bincount(ginv, weights=den, minlength=len(ug))
    occ = Ng > 0
    ug, Sg, Ng = ug[occ], Sg[occ], Ng[occ]
    out = {}
    for lab in sides:
        rows = []
        for o, org in enumerate(design.origins(lab)):
            key = design.keys(ug, lab, o)
            ub, binv = np.unique(key, return_inverse=True)
            S = np.bincount(binv, weights=Sg, minlength=len(ub))
            N = np.bincount(binv, weights=Ng, minlength=len(ub))
            st, reps = _origin_stats(S, N, Ng, R, f'{purpose}|{lab}|{o}', level, elig)
            st['origin'] = [float(org[0]), float(org[1])]
            rows.append(st)
            if _reps is not None:
                _reps[(lab, o)] = (reps, S, N, ub)
        los = [r['lo'] for r in rows if r['lo'] is not None]
        his = [r['hi'] for r in rows if r['hi'] is not None]
        ses = [r['se'] for r in rows if r['se'] is not None]
        full = len(los) == len(rows)
        out[lab] = dict(side_m=float(design.sides[lab]), estimate=rows[0]['estimate'], origins=rows,
                        lo=min(los) if full else None, hi=max(his) if full else None, se=max(ses) if full else None,
                        counts_eligible=bool(all(r['admissible'] for r in rows)),
                        crosses_zero=None if not full else bool(min(los) <= 0.0 <= max(his)))
    return out


def paired_bootstrap(cand, comp, group_id, design, *, creator=None, R=None, purpose=BOOT_PURPOSE, level=None):
    """Paired comparison of two models on saved per-capture losses (amendment §4.3; no model pass).

    delta = capture-weighted mean of (comparator - candidate) over the captures with a finite loss in both (positive = the
    candidate predicts better). Per origin of the three sides: the ratio block bootstrap with 1,000 shared deterministic
    resample vectors (ratio_bootstrap). PRIMARY interval = envelope (minimum lower, maximum upper) over the four B origins;
    SE for the S one-SE rule = the largest across the B origins; one-sided p = the centred bootstrap
    (1 + #{d*_r - d >= d}) / (R + 1), the largest across the primary origins, reported only when the primary rule may be
    invoked (never fabricated). The primary rule may be invoked only with a resolved range and, at each primary origin, at
    least 30 occupied blocks, K_eff >= 30, no block above 10 % of the eligible mass and a nondegenerate resampling
    distribution. inference_status: 'eligible'; 'unresolved' (effects, counts and descriptive intervals still published);
    or 'supported only at the registered block scale; broader-scale inference unresolved' when a B/2 or 2B sensitivity
    lacks blocks. An eligible sensitivity interval crossing zero prevents a scale-robust promotion. Leverage diagnostics:
    the estimate after omitting the largest block (each primary origin) and the largest recorded creator (`creator` per
    capture, negative = not recorded); a sign reversal prevents an unqualified national claim."""
    C.require_amendment('geographic_holdout_dependence', design.gen)
    cand, comp = np.asarray(cand, np.float64), np.asarray(comp, np.float64)
    g = np.asarray(group_id, np.int64)
    require(cand.shape == comp.shape == g.shape, 'candidate, comparator and groups must align on captures')
    ok = np.isfinite(cand) & np.isfinite(comp)
    diff = np.where(ok, comp - cand, 0.0)
    mass = ok.astype(np.float64)
    R = int(design.rule['resamples'] if R is None else R)
    reps = {}
    sides = ratio_bootstrap(diff, mass, g, design, R=R, purpose=purpose, level=level, _reps=reps)
    n = int(ok.sum())
    delta = float(diff.sum() / n) if n else float('nan')
    prim = sides['B']
    resolved = design.range_status == 'resolved'
    eligible = bool(resolved and prim['counts_eligible'])
    for o, row in enumerate(prim['origins']):
        r = reps[('B', o)][0]
        fin = r[np.isfinite(r)]
        row['p'] = float((1 + np.sum(fin - delta >= delta)) / (len(fin) + 1)) if (eligible and len(fin)) else None
    prim['p'] = max(r['p'] for r in prim['origins']) if eligible else None
    prim['eligible'] = eligible
    sens = {lab: sides[lab] for lab in ('B/2', '2B')}
    if not eligible:
        status = STATUS_UNRESOLVED
    elif all(s['counts_eligible'] for s in sens.values()):
        status = STATUS_ELIGIBLE
    else:
        status = STATUS_REGISTERED_SCALE
    crossing = [lab for lab, s in sens.items() if s['counts_eligible'] and s['crosses_zero']]
    # leverage: largest block per primary origin, largest recorded creator
    lev = dict(largest_block=[], largest_creator=None)
    sign = lambda x: 0 if (x is None or not np.isfinite(x) or x == 0) else (1 if x > 0 else -1)
    for o in range(4):
        _, S, N, ub = reps[('B', o)]
        if len(N) < 2:
            lev['largest_block'].append(dict(origin=o, delta=None, sign_reversal=None))
            continue
        j = int(np.lexsort((ub, -N))[0])
        d2 = float((S.sum() - S[j]) / (N.sum() - N[j]))
        lev['largest_block'].append(dict(origin=o, share=float(N[j] / N.sum()), delta=d2,
                                         sign_reversal=bool(sign(d2) * sign(delta) < 0)))
    if creator is not None:
        cr = np.asarray(creator, np.int64)
        rec = ok & (cr >= 0)
        if rec.any():
            uc, cinv, cnt = np.unique(cr[rec], return_inverse=True, return_counts=True)
            top = int(uc[np.lexsort((uc, -cnt))[0]])
            keep = ok & (cr != top)
            d2 = float(diff[keep].sum() / keep.sum()) if keep.any() else None
            lev['largest_creator'] = dict(creator_id=top, share=float(cnt.max() / n), recorded_share=float(rec.sum() / n),
                                          delta=d2, sign_reversal=bool(sign(d2) * sign(delta) < 0))
        else:
            lev['largest_creator'] = dict(creator_id=None, note='no recorded creator among the eligible captures')
    rev = [x['sign_reversal'] for x in lev['largest_block']] + [(lev['largest_creator'] or {}).get('sign_reversal')]
    lev['sign_reversal'] = bool(any(x is True for x in rev))
    return dict(estimand='capture-weighted mean of (comparator - candidate) over captures eligible in both',
                delta=delta, mean_candidate=float(cand[ok].mean()) if n else None,
                mean_comparator=float(comp[ok].mean()) if n else None, n_captures=n, n_groups=int(len(np.unique(g[ok]))),
                primary=prim, sensitivities=sens, lo=prim['lo'], hi=prim['hi'], se=prim['se'], p=prim['p'],
                interval_above_zero=None if prim['lo'] is None else bool(prim['lo'] > 0.0),
                inference_status=status, sensitivities_crossing_zero=crossing,
                prevents_scale_robust_promotion=bool(crossing), leverage=lev,
                unqualified_national_claim_prevented=lev['sign_reversal'],
                range_status=design.range_status, scaffold=design.scaffold, B=design.B, b=design.b, R=R,
                level=float(design.rule['level'] if level is None else level), purpose=purpose,
                uncertified=design.uncertified)


def arrangement_effect(model_caps, control_caps, design, *, metric='s', creator=None, purpose=BOOT_PURPOSE):
    """R23: "The arrangement effect is the predictive gain over the same-capacity model with cell positions reassigned":
    the paired comparison of the model (candidate) against its position-reassigned control (comparator) on saved
    per-capture losses of `metric`; delta > 0 means the true cell assignment predicts better. Both tables must list the
    same captures (the reassignment keeps every capture, view and withheld token)."""
    a, b = model_caps, control_caps
    require(np.array_equal(a['capture_id'].to_numpy(), b['capture_id'].to_numpy()), 'model and control captures differ')
    out = paired_bootstrap(a[metric].to_numpy(np.float64), b[metric].to_numpy(np.float64), a['group_id'].to_numpy(np.int64),
                           design, creator=creator, purpose=f'{purpose}|arrangement|{metric}')
    out['reading'] = 'R23'
    out['metric'] = metric
    return out


# ============================================================================================================ strata
def stratum_table(views, arrays, by, population=None):
    """Losses by stratum as a function of saved per-view arrays (R05: strata never redefine the population; they are
    columns). by: 'source' | 'identity_stratum' | 'support_band'. Per level: its captures P_k (captures holding a view of
    the level), view and capture-mass shares, T and S (capture-weighted inside the level: equal-view-weight means over the
    capture's views of the level, then the mean over its captures), the constant control, and, with `population` (the
    reference's population.npz), the level's own-mean denominator D_eval and R_T (amendment §3: each evaluated population
    uses its own mean). Sparse strata stay visible; an empty level has zero counts."""
    import pandas as pd
    lev, names = stratum_levels(views, by)
    require(lev is not None, f'the views carry no {by}')
    cap = views['capture_id'].to_numpy(np.int64)
    P = len(np.unique(cap))
    rows = []
    for k, name in enumerate(names):
        m = lev == k
        row = dict(level=name, code=k, views=int(m.sum()))
        if not m.any():
            rows.append(dict(row, captures=0))
            continue
        sub = {key: np.asarray(arrays[key])[m] for key in (*T_KEYS, *S_KEYS, 's_eligible', 'n_query', 'n_context', 'n_cells')
               if key in arrays}
        caps, den = capture_losses(views[m], sub)
        row.update(captures=int(len(caps)), capture_share=float(len(caps) / P),
                   captures_S=(den.get('S') or {}).get('captures'))
        for key in (*T_KEYS, *S_KEYS):
            if key in caps:
                row[key] = population_value(caps[key])[0]
        if population is not None and f'{by}__cap' in population and 'xx' in caps and 't' in row:
            mu = np.asarray(population[f'{by}__cap'][k], np.float64)
            D = float(row['xx'] - mu @ mu)
            row.update(D_eval=D, R_T=_ratio(row['t'], D), framing_baseline=_ratio(row.get('d1'), D))
        rows.append(row)
    return pd.DataFrame(rows)
