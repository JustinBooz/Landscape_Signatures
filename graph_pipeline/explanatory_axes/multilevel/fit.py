"""Trial driver of the visual path (generation mlaxes_20261002; amendment §5 steps 2 and 5, beta = 0): configuration and
hash, trial directory, initial states, the fit with a checkpoint per pass and exact resume, evaluation, and the
GPU-seconds meter.

Sources: "amendment" v2/multilevel_axis_amendment_20261002.md §1.1 (beta = 0 is no geography; alpha = 0 fits W by the matched
weighted PCA and F_visual with W frozen), §5; "contract" v2/multilevel_axis_implementation_20261002.md (readings R13, R15,
R23, R25, R26, R28, R52, R60, R61 of config.READINGS); "spec" v2/multilevel_axis_model_design_20261001.md §4.2, §7; "solver"
design_notes_20261002/solver_engine_review.md 2.0, 2.4, 2.5.

The engine is model.py with heads = None (its visual path is the amended visual core):
  alpha = 0          W = capture-weighted PCA of the trial stream's S and stays there; F_visual is fitted conditionally:
                     Q = 0 in closed form (no data pass), Q > 0 by model.init_B then model.run_passes(update_basis=False);
  alpha > 0, beta = 0  the joint visual fit of J = T + alpha F_visual: model.run_passes with S_b(lambda_a) from
                     model.accumulate_Sb (cached per stream and lambda_a with its record); Q = 0 also has the closed form
                     model.closed_form_q0 (init 'closed_form').
Every step is accepted on the directly evaluated objective (R25), convergence is the registered stall rule (R61) with the
stationarity residuals in every pass row (R26), all as the engine implements them. A trial with beta > 0 or heads needs
the two geographic amendments and is delegated to joint.run_joint_trial (another module).

Trial directory <out>/trials/<hash>/: config.json, checkpoint.pt (model.save_checkpoint after every pass), trace.json,
state.pt (the final state; a hard link of the last checkpoint), done.json, losses/ (evaluate.evaluate_state). Shared,
recorded caches under <out>/trials/_cache/ (S_b, eigenbases computed here, cell sums of a reassigned stream) and
<out>/trials/_reference/ (evaluate). Nothing here reads calibration or test rows.
"""
from __future__ import annotations
import contextlib
import fcntl
import hashlib
import json
import math
import os
import shutil
import time
from dataclasses import dataclass, asdict, replace, fields
from pathlib import Path

import numpy as np

from . import config as C
from . import evaluate as EV
from .store import (StageRefused, require, log, atomic_json, atomic_npy, atomic_npz, clean, digest, sha, fast_identity,
                    same_identity)

CELLS = C.CELLS
STREAMS = ('dev', 'fit', 'fitA', 'fitB')                  # fit streams of a trial (identity.load_views)
EVAL_STREAMS = ('selection', 'dev', 'fit', 'fitA', 'fitB')    # a trial never reads calibration or test rows
GEO_ITEMS = ('shrinkage_vs_geographic_weight', 'local_geographic_representation')   # amendment §1, §2
SHRINK = 'kappa'                                           # kappa_i = 64/|E_i| (spec §4.2; R52 on the S context)
PEN0 = C.CONTRACT['penalty_start']['value']
MAX_PASSES = int(C.CONTRACT['max_passes']['value'])
NUM = C.NUMERICS
ORTHO_TOL, CONS_TOL = float(NUM['orthonormality_tol']), float(NUM['constraint_tol'])
RISE_TOL = float(C.READINGS['R61_stall_alpha0']['value']['rise_tol'])
HOST_CACHE_BYTES = 6 << 30     # a stream whose host batches fit below this is kept in memory between passes (engineering)
TRIAL_MODULES = ('schema', 'hashing', 'archive', 'identity', 'model', 'moments', 'evaluate', 'fit', 'evidence')
REINIT_PURPOSE = 'trial-reinit'
FINAL = ('converged', 'unconverged', 'failed')


# ============================================================================================================ configuration
def parse_init(init):
    """('pca' | 'closed_form' | 'warm_r64' | 'extend' | 'reinit', argument)."""
    if init in ('pca', 'closed_form', 'warm_r64'):
        return init, None
    if isinstance(init, str) and init.startswith('extend:'):
        h = init[7:]
        if len(h) == 64 and all(c in '0123456789abcdef' for c in h):
            return 'extend', h
    if isinstance(init, str) and init.startswith('reinit:') and init[7:].lstrip('-').isdigit():
        return 'reinit', int(init[7:])
    raise ValueError(f"init must be 'pca', 'closed_form', 'warm_r64', 'extend:<trial hash>' or 'reinit:<seed>', got {init!r}")


def _tuple(x):
    return tuple(_tuple(v) for v in x) if isinstance(x, (list, tuple)) else x


@dataclass(frozen=True)
class TrialConfig:
    """One trial (INTERFACES_LATER "Shared formats"). stream: the fit stream; H, Q: separate capacities (spec §4.1); alpha,
    beta and the ridges: the criterion J = T + alpha (F_visual + beta F_geo) (amendment §1.1; beta = 0 and heads = () is the
    visual path); init: the start (init_state); reassign_positions: the R23 control; seed: the B-initialisation probe
    (model.init_B); max_passes: spec §7 (30). hash() = sha256 of the canonical JSON of these fields."""
    stream: str
    H: int
    Q: int = 0
    alpha: float = 0.0
    beta: float = 0.0
    lambda_a: float = float(PEN0['lambda_a'])
    lambda_q: float = float(PEN0['lambda_q'])
    lambda_B: float = float(PEN0['lambda_B'])
    lambda_f: float = 0.0
    heads: tuple = ()
    init: str = 'pca'
    reassign_positions: bool = False
    seed: int = 0
    max_passes: int = MAX_PASSES

    def __post_init__(self):
        s = object.__setattr__
        for k in ('H', 'Q', 'seed', 'max_passes'):
            s(self, k, int(getattr(self, k)))
        for k in ('alpha', 'beta', 'lambda_a', 'lambda_q', 'lambda_B', 'lambda_f'):
            s(self, k, float(getattr(self, k)))
        s(self, 'stream', str(self.stream))
        s(self, 'init', str(self.init))
        s(self, 'heads', _tuple(self.heads))
        s(self, 'reassign_positions', bool(self.reassign_positions))

    def as_dict(self):
        return clean(asdict(self))

    def json(self):
        return json.dumps(self.as_dict(), sort_keys=True, separators=(',', ':'))

    def hash(self):
        return hashlib.sha256(self.json().encode()).hexdigest()

    @classmethod
    def from_dict(cls, d):
        return cls(**{f.name: d[f.name] for f in fields(cls) if f.name in d})

    @property
    def visual(self):
        return self.beta == 0.0 and not self.heads

    def validate(self):
        ok = lambda x: math.isfinite(x) and x >= 0
        if self.stream not in STREAMS:
            raise ValueError(f'trial stream must be one of {STREAMS} (fit data only), got {self.stream!r}')
        if self.H < 1 or self.Q < 0 or self.max_passes < 1:
            raise ValueError('H >= 1, Q >= 0 and max_passes >= 1 are required')
        if not all(ok(getattr(self, k)) for k in ('alpha', 'beta', 'lambda_a', 'lambda_q', 'lambda_B', 'lambda_f')):
            raise ValueError('alpha, beta and the ridges must be finite and non-negative')
        kind, _ = parse_init(self.init)
        if self.visual:
            if kind == 'closed_form' and self.Q != 0:
                raise ValueError("init 'closed_form' is the Q = 0 optimum (model.closed_form_q0)")
            if self.alpha == 0.0 and kind in ('warm_r64', 'reinit'):
                raise ValueError(f"at alpha = 0 W is the capture-weighted PCA basis (amendment §1.1), so init {self.init!r} "
                                 'would be ignored; vary `seed` (the B-initialisation probe) for a second initialisation')
        return self

    def canonical(self):
        """The same model with the fields it does not use set to fixed values (spec §7 "At Q=0 omit q/lambda_q/lambda_B"):
        Q = 0 drops lambda_q, lambda_B and seed; the visual path drops lambda_f; alpha = 0 with Q = 0 is the closed form
        whatever the init label. hash() never applies this by itself."""
        d = self.as_dict()
        if self.Q == 0:
            d.update(lambda_q=0.0, lambda_B=0.0, seed=0)
            if self.alpha == 0.0 and self.visual and parse_init(self.init)[0] == 'pca':
                d.update(init='closed_form')
        if self.visual:
            d.update(lambda_f=0.0)
        return TrialConfig.from_dict(d)


def trials_root(store):
    return store.path('out', 'trials', '.x').parent


def trial_dir(store, cfg, root=None):
    """<out>/trials/<hash>/ (root replaces <out>/trials, e.g. for a resume check of the same configuration)."""
    h = cfg if isinstance(cfg, str) else cfg.hash()
    from .evidence import directory
    return directory(store,Path(root if root is not None else trials_root(store))/h,code_identity(store))


def is_closed_form(cfg):
    """Trials whose state is a deterministic function of the moments (no data pass): Q = 0 at alpha = 0, and Q = 0 with
    init 'closed_form' at any alpha (solver 2.4 K1, K3)."""
    return cfg.Q == 0 and (cfg.alpha == 0.0 or parse_init(cfg.init)[0] == 'closed_form')


# ============================================================================================================ providers
class StoreProvider:
    """Streams, moments and stored eigenbases of a generation (the production data path of a trial). A test passes any
    object with the same three methods."""

    def __init__(self, store, fit_batch=None, eval_batch=None, host_cache_bytes=HOST_CACHE_BYTES, verify=True):
        self.store, self.verify, self.host_cache_bytes = store, verify, int(host_cache_bytes)
        self.fit_batch = int(fit_batch or NUM['view_batch'])
        self.eval_batch = int(eval_batch or NUM['eval_batch'])
        self._src, self._mom = {}, {}

    def source(self, stream, role='fit'):
        """evaluate.StreamSource of a stream (role 'fit' or 'eval' sets the batch size); host batches are cached when
        their projected bytes fit host_cache_bytes."""
        from . import archive
        bv = self.fit_batch if role == 'fit' else self.eval_batch
        key = (stream, bv)
        if key not in self._src:
            src = EV.stream_source(self.store, stream, bv, verify=self.verify)
            tokens = float(src.views['n_usable'].to_numpy(np.int64).sum())
            if tokens * (21.0 + 8.0 * archive.MEAN_NNZ_PER_TOKEN) <= self.host_cache_bytes:
                src.cache()
            self._src[key] = src
        return self._src[key]

    def moments(self, stream):
        from . import moments
        if stream not in self._mom:
            self._mom[stream] = moments.load_moments(self.store, stream)
        return self._mom[stream]

    def stored_basis(self, stream):
        """The capture-weighted, cell-centred PCA basis of a stream already written by an eigen unit of moments.eig_unit:
        moments.spectra for dev and fit (<out>/spectra/eig_<stream>_cell), the dependence stage for the halves
        (<out>/dependence/eig_<stream>_cell); None when absent or changed since its unit record. The caller compares the
        unit's moments passes with the current ones before using it."""
        for where in ('spectra', 'dependence'):
            d = self.store.out / where
            up = d / f'eig_{stream}_cell.json'
            if not up.exists():
                continue
            unit = json.loads(up.read_text())
            idn, prod = unit.get('ident', {}), unit.get('products', {})
            if idn.get('stream') != stream or idn.get('centring') != 'cell' or idn.get('weighting') != 'capture':
                continue
            if not (same_identity(prod['vectors']) and same_identity(prod['values'])):
                log('fit', f'stored basis {where}/eig_{stream}_cell changed since its unit record; not used')
                continue
            return dict(name=f'{where}:{stream}_cell', vectors=str(d / f'eig_{stream}_cell_vectors.npy'),
                        values=str(d / f'eig_{stream}_cell_values.npy'), K=int(idn['K']), passes=list(idn['passes']),
                        record=dict(unit_ident_sha=unit.get('ident_sha'), vectors=prod['vectors'], values=prod['values'],
                                    where=where))
        return None

    def atom_map(self):
        from . import archive
        return archive.load_atom_map(self.store)


class Meter:
    """GPU-seconds meter of a trial (R15: "GPU-seconds of development fits and their evaluations, summed over cards"): wall
    seconds of named sections on the device, synchronised on both sides; a nested section's time is taken out of its
    parent, so the sections add up to the wall time inside them. State survives a resume through the checkpoint."""

    def __init__(self, device):
        self.dev, self.t, self._open = device, {}, []

    def load(self, t):
        self.t = {k: float(v) for k, v in (t or {}).items()}

    def _sync(self):
        if getattr(self.dev, 'type', 'cpu') == 'cuda':
            import torch
            torch.cuda.synchronize(self.dev)

    @contextlib.contextmanager
    def section(self, name):
        self._sync()
        frame = [name, time.perf_counter(), 0.0]
        self._open.append(frame)
        try:
            yield
        finally:
            self._sync()
            dur = time.perf_counter() - frame[1]
            self._open.pop()
            self.t[name] = self.t.get(name, 0.0) + dur - frame[2]
            if self._open:
                self._open[-1][2] += dur

    def snapshot(self):
        """Seconds per section, the running sections included up to now."""
        out, now, inner = dict(self.t), time.perf_counter(), 0.0
        for name, t0, child in reversed(self._open):
            span = now - t0                                        # the whole span of a frame lies inside its parent
            out[name] = out.get(name, 0.0) + span - child - inner
            inner = span
        return out

    def total(self):
        return float(sum(self.snapshot().values()))


def _tensor_sha(t):
    return hashlib.sha256(np.ascontiguousarray(t.detach().cpu().numpy(), dtype='<f8').tobytes()).hexdigest()


def _cache_dir(store, name):
    return store.path('out', 'trials', '_cache', name, '.x').parent


class _Context:
    """Fit data of one trial: the stream source (reassigned for the R23 control, which is "fitted exactly like the model it
    controls": its own cell means, PCA and S_b), the moments, the fixed statistics and the cached operands."""

    def __init__(self, store, cfg, dev, prov, meter, root=None):
        self.store, self.cfg, self.dev, self.prov, self.meter, self.root = store, cfg, dev, prov, meter, root
        src = prov.source(cfg.stream, 'fit')
        m = prov.moments(cfg.stream)
        require(int(m['n_views']) == len(src.views), f'{cfg.stream}: the moments describe {m["n_views"]} views, the stream '
                                                     f'has {len(src.views)}')
        self.ident = dict(stream=cfg.stream, views_sha256=src.views_sha(), passes=list(m.get('passes') or []),
                          dim=int(m['dim']), atom_map_sha=m.get('atom_map_sha'), reassign=None)
        if cfg.reassign_positions:
            src = src.mapped(lambda b: EV.reassign_positions(b, EV.REASSIGN_PURPOSE)[0], info=dict(reassign=EV.REASSIGN_PURPOSE))
            self.ident['reassign'] = EV.REASSIGN_PURPOSE
            m = self._reassigned(m, src)
        self.source, self.moments = src, m
        self._fixed = self._Sb = None

    def _reassigned(self, m, src):
        """Moments of the reassigned stream: the Gram, masses and global mean are position-free; the cell sums are
        accumulated once over the reassigned batches (float64) and cached with their key."""
        from . import model
        key = digest(dict(kind='reassigned cell sums', ident=self.ident))
        p = _cache_dir(self.store, 'reassigned') / f'{key[:16]}.npz'
        cs = pi = None
        if p.exists():
            with np.load(p) as z:
                if str(z['key']) == key:
                    cs, pi = z['cs'], z['pi']
        if cs is None:
            with self.meter.section('reassigned_moments'):
                pop = EV.Population(int(m['dim']), self.dev)
                for b in src.batches():
                    pop.add(model.as_torch(b, self.dev))
                r = pop.finalize()
            require(abs(r['mass'] - 1.0) <= 1e-9, 'reassigned stream: view masses do not sum to 1')
            cs, pi = r['cs'] / r['mass'], r['pi'] / r['mass']
            atomic_npz(p, cs=cs, pi=pi, key=np.array(key))
        mu = cs.sum(0)
        obs = pi > 0
        mu_c = np.where(obs[:, None], cs / np.where(obs, pi, 1.0)[:, None], mu[None, :])
        return dict(m, pi=pi, mu_c=mu_c, mu=mu, cs=cs, reassigned=True)

    def Sb(self):
        """S_b(lambda_a) = sum_i (omega_i / d_i) p~_i p~_i^T of the trial stream (model.accumulate_Sb), cached per (stream,
        lambda_a, shrink rule, GEMM dtype) under <out>/trials/_cache/Sb_<key>/ with its record; the engine's own identity
        of the accumulation (lambda_a, shrink, stream fingerprint) travels with it and is checked by every pass."""
        import torch
        from . import model
        if self._Sb is not None:
            return self._Sb
        cfg = self.cfg
        gemm = str(getattr(model, 'GEMM', NUM['token_dtype'])).replace('torch.', '')
        key = digest(dict(kind='S_b', ident=self.ident, lambda_a=float(cfg.lambda_a), shrink=SHRINK, gemm=gemm))
        d = _cache_dir(self.store, f'Sb_{key[:16]}')
        p, rp = d / 'Sb.npy', d / 'record.json'
        if rp.exists():
            r = json.loads(rp.read_text())
            if r.get('key') == key and same_identity(r['file']):
                with self.meter.section('Sb'):
                    Sb = torch.from_numpy(np.load(p)).to(self.dev)
                Sb.mlaxes_identity = r['identity']
                self._Sb = Sb
                return Sb
        mu_c = torch.as_tensor(np.ascontiguousarray(self.moments['mu_c']), dtype=torch.float64, device=self.dev)
        t0 = time.perf_counter()
        with self.meter.section('Sb'):
            Sb = model.accumulate_Sb(self.source.batches, mu_c, SHRINK, float(cfg.lambda_a))
        ident = clean(dict(Sb.mlaxes_identity))
        self.store.require_space('out', 8 * Sb.shape[0] * Sb.shape[1])
        atomic_npy(p, Sb.detach().cpu().numpy())
        atomic_json(rp, dict(key=key, identity=ident, stream=self.ident, lambda_a=float(cfg.lambda_a), shrink=SHRINK,
                             file=fast_identity(p, full=False), device=str(self.dev), seconds=time.perf_counter() - t0,
                             created=time.strftime('%Y-%m-%d %H:%M:%S')))
        self._Sb = Sb
        return Sb

    def fixed(self):
        """model.Fixed of the trial stream: S from the moments (and S_b when alpha > 0), checked by every pass."""
        from . import model
        if self._fixed is None:
            Sb = self.Sb() if self.cfg.alpha > 0.0 else None
            with self.meter.section('fixed'):
                self._fixed = model.data_stats(self.moments, self.dev, Sb=Sb)
        return self._fixed

    def basis(self, alpha, H):
        """Leading eigenvectors of T_alpha = (1 - alpha) S + alpha S_b(lambda_a) of the trial stream (alpha = 0: the
        capture-weighted PCA of S, spec §4.2; the basis written by moments.spectra when the stream has one and its moments
        are the current ones, else model.closed_form_q0 once, cached with enough columns for every rung)."""
        from . import model
        store, cfg = self.store, self.cfg
        D = int(self.moments['dim'])
        require(H <= D, f'H = {H} exceeds the atom dimension {D}')
        if alpha == 0.0 and not cfg.reassign_positions:
            sb = self.prov.stored_basis(cfg.stream)
            if sb is not None and sb['passes'] == self.ident['passes'] and sb['K'] >= H:
                vals = np.load(sb['values'])
                return dict(vectors=np.load(sb['vectors'], mmap_mode='r'), values=vals, trS=float(vals.sum()), name=sb['name'],
                            path=sb['vectors'], record=sb['record'])
        key = digest(dict(kind='T_alpha eigenbasis', ident=self.ident, alpha=float(alpha),
                          lambda_a=float(cfg.lambda_a) if alpha > 0 else None, shrink=SHRINK))
        d = _cache_dir(store, f'basis_{key[:16]}')
        vp, ep, rp = d / 'vectors.npy', d / 'values.npy', d / 'record.json'
        if rp.exists():
            r = json.loads(rp.read_text())
            if r.get('key') == key and r['K'] >= H and same_identity(r['files']['vectors']) and same_identity(r['files']['values']):
                return dict(vectors=np.load(vp, mmap_mode='r'), values=np.load(ep), trS=float(r['trS']), name=f'cache:{key[:16]}',
                            path=str(vp), record=r)
        K = min(D, max(H, max(int(h) for h in store.gen.H_rungs)))
        fx = self.fixed()
        t0 = time.perf_counter()
        with self.meter.section('eig'):
            W, J, ev = model.closed_form_q0(fx.S, fx.Sb if alpha > 0 else None, float(alpha), K)
        V, vals = W.detach().cpu().numpy(), ev.detach().cpu().numpy()[:K]
        store.require_space('out', V.nbytes)
        atomic_npy(vp, V)
        atomic_npy(ep, vals)
        r = dict(key=key, K=int(K), alpha=float(alpha), lambda_a=float(cfg.lambda_a) if alpha > 0 else None, stream=self.ident,
                 trS=float(fx.trS), J_at_K=float(J), orthonormality=float(np.abs(V.T @ V - np.eye(K)).max()),
                 files=dict(vectors=fast_identity(vp, full=False), values=fast_identity(ep)), seconds=time.perf_counter() - t0,
                 created=time.strftime('%Y-%m-%d %H:%M:%S'),
                 what='leading eigenvectors of (1 - alpha) S + alpha S_b(lambda_a), model.closed_form_q0 (signs by the registered rule)')
        atomic_json(rp, r)
        return dict(vectors=np.load(vp, mmap_mode='r'), values=vals, trS=float(fx.trS), name=f'cache:{key[:16]}', path=str(vp),
                    record=json.loads(rp.read_text()))


# ============================================================================================================ initial states
def _warm_r64(store, cfg, D, prov):
    """config.INPUTS['warm_start'] (the rank-64 content checkpoint, sha256-checked): V orthonormalised in column order
    (QR, column orientations kept), the start of alpha > 0 fits at H = 64. Smoke only: the atom map is applied and the
    leading min(H, 64) columns are used."""
    p = Path(C.INPUTS['warm_start'])
    require(p.exists(), f'warm start {p} absent')
    h = sha(p)
    require(h == C.INPUT_SHA256['warm_start'], f'warm start {p} has sha256 {h[:12]}, not the registered one')
    with np.load(p) as z:
        V = np.asarray(z['V'], np.float64)
    V = V.reshape(-1, V.shape[-1])
    rec = dict(path=str(p), sha256=h, shape=list(V.shape))
    if store.gen.smoke:
        require(cfg.H <= V.shape[1], f'warm_r64 supplies {V.shape[1]} columns; H = {cfg.H}')
        amap = prov.atom_map()
        if amap is not None:
            keep = np.flatnonzero(np.asarray(amap) >= 0)
            Vc = np.zeros((D, V.shape[1]))
            Vc[np.asarray(amap)[keep]] = V[keep]
            V = Vc
        V = V[:, :cfg.H]
        rec.update(smoke_only=True, atom_map=amap is not None, columns=int(cfg.H),
                   note='smoke-only: atom map applied, leading min(H, 64) columns')
    else:
        require(cfg.H == V.shape[1] and D == V.shape[0], f'warm_r64 is the start of alpha > 0 fits at H = {V.shape[1]}')
    Q, R = np.linalg.qr(V)
    Q *= np.where(np.diag(R) < 0, -1.0, 1.0)
    rec['orthonormality'] = float(np.abs(Q.T @ Q - np.eye(Q.shape[1])).max())
    return np.ascontiguousarray(Q), rec


def init_state(store, cfg, device='cpu', provider=None, ctx=None):
    """Initial state of a trial, before any pass. Means and cell masses are the trial stream's (the reassigned stream's for
    the R23 control). W by `cfg.init`:
      'pca'           the stream's capture-weighted PCA basis (W at alpha = 0, where it stays; the start of a joint fit);
      'closed_form'   the Q = 0 optimum at any alpha: top-H eigenvectors of (1 - alpha) S + alpha S_b(lambda_a)
                      (model.closed_form_q0; one eigendecomposition serves every H rung);
      'warm_r64'      the registered rank-64 content checkpoint, orthonormalised (alpha > 0, H = 64; smoke-only variant);
      'extend:<hash>' the finished trial <hash> of the same stream, W extended to H by the leading eigenvectors of
                      P_perp S P_perp (model.extend_rank, R60), its B kept (zero rows for the new directions);
      'reinit:<seed>' a hashed random orthonormal start (second initialisation of an alpha > 0 fit).
    Q columns still missing are initialised by model.init_B (residual position-field PCA inside W, spec §4.2) with probe
    seed cfg.seed. Returns (state, receipt, recipe): recipe is set when W is a prefix of a stored eigenbasis that the fit
    never changes (alpha = 0 from 'pca', or 'closed_form'), so checkpoints need not repeat W."""
    import torch
    from . import model
    cfg.validate()
    dev = torch.device(device)
    if ctx is None:
        ctx = _Context(store, cfg, dev, provider or StoreProvider(store), Meter(dev))
    m = ctx.moments
    D, H = int(m['dim']), cfg.H
    f64 = torch.float64
    t = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=f64, device=dev)
    pen = model.Penalties(alpha=cfg.alpha, lambda_a=cfg.lambda_a, lambda_q=cfg.lambda_q, lambda_B=cfg.lambda_B,
                          lambda_f=cfg.lambda_f)
    means = dict(mu_c=t(m['mu_c']), mu=t(m['mu']), pi=t(m['pi']))
    zeroB = lambda h: torch.zeros(CELLS, h, 0, dtype=f64, device=dev)
    kind, arg = parse_init(cfg.init)
    rec = dict(init=cfg.init, kind=kind, stream=ctx.ident, shrink=SHRINK)
    recipe = None
    if kind in ('pca', 'closed_form'):
        bs = ctx.basis(cfg.alpha if kind == 'closed_form' else 0.0, H)
        W = t(np.asarray(bs['vectors'][:, :H]))
        rec.update(basis=dict(name=bs['name'], path=str(bs['path']), record=bs['record']), trS=bs['trS'],
                   J_closed_form=float(bs['trS'] - np.sum(bs['values'][:H])))
        if kind == 'closed_form' or cfg.alpha == 0.0:
            recipe = dict(kind='basis_prefix', name=bs['name'], path=str(bs['path']), H=H, W_sha256=_tensor_sha(W))
        state = model.State(W=W, B=zeroB(H), pen=pen, heads=None, **means)
    elif kind == 'warm_r64':
        Wn, wrec = _warm_r64(store, cfg, D, ctx.prov)
        rec['warm_start'] = wrec
        state = model.State(W=t(Wn), B=zeroB(H), pen=pen, heads=None, **means)
    elif kind == 'reinit':
        purpose = f'{REINIT_PURPOSE}|seed={arg}'
        rec['purpose'] = purpose
        state = model.State(W=t(EV.hashed_orthonormal(D, H, purpose)), B=zeroB(H), pen=pen, heads=None, **means)
    else:
        pd_ = trial_dir(store, arg, ctx.root)
        prev = TrialConfig.from_dict(json.loads((pd_ / 'config.json').read_text())['config'])
        done = read_done(pd_)
        require(done is not None and done['status'] != 'failed', f'extend: trial {arg[:12]} is not a finished, valid trial')
        require(prev.stream == cfg.stream and prev.reassign_positions == cfg.reassign_positions,
                'extend: the previous trial was fitted on another stream or position convention')
        require(cfg.alpha > 0.0 or prev.alpha == 0.0, 'extend: at alpha = 0 W is the PCA basis; the previous trial has alpha > 0')
        ps, _ = load_state(store, arg, dev, root=ctx.root)
        require(H >= ps.H and cfg.Q >= ps.Q, f'extend: ({H}, {cfg.Q}) is below the previous trial\'s ({ps.H}, {ps.Q})')
        state = model.State(W=ps.W, B=ps.B, pen=pen, heads=None, **means)
        rec['extend'] = dict(trial=arg, H=int(ps.H), Q=int(ps.Q))
        if H > ps.H:
            state, erec = model.extend_rank(ctx.fixed().S, state.W, H - ps.H, alpha=cfg.alpha, state=state)
            rec['extend'].update(erec)
    if cfg.Q > state.Q:
        state, brec = model.init_B(ctx.source.batches, state, SHRINK, cfg.Q, seed=cfg.seed, iters=int(NUM['init_B_iters']),
                                   tol=float(NUM['init_B_tol']), oversample=int(NUM['init_B_oversample']))
        rec['init_B'] = brec
    rec.update(H=int(state.H), Q=int(state.Q), constraints=constraints(state))
    return state, rec, recipe


def constraints(state):
    """max |W^T W - I|, max |sum_c pi_c B_c|, max |sum_c pi_c B_c^T B_c - I_Q| (spec §4.1; NUMERICS tolerances)."""
    import torch
    W, B, pi = state.W, state.B, state.pi
    H, Q = W.shape[1], B.shape[2]
    eye = lambda n: torch.eye(n, dtype=W.dtype, device=W.device)
    out = dict(orthonormality=float((W.T @ W - eye(H)).abs().max()) if H else 0.0, centring=0.0, whitening=0.0)
    if Q:
        out['centring'] = float(torch.einsum('c,chq->hq', pi, B).abs().max())
        out['whitening'] = float((torch.einsum('c,chp,chq->pq', pi, B, B) - eye(Q)).abs().max())
    out['finite'] = bool(torch.isfinite(W).all() and torch.isfinite(B).all())
    return out


# ============================================================================================================ trial files
def code_identity(store):
    """sha256 of the modules a trial's numbers come from, as this process loaded them (store.code0)."""
    return {m: store.code0.get(m) for m in TRIAL_MODULES}


@contextlib.contextmanager
def _lock(d):
    with open(d / 'lock', 'a') as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise StageRefused(f'trial {d.name[:12]}: another process holds {d / "lock"}')
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def _reset(d):
    """A restart must already have a fresh evidence directory; never delete history."""
    require(not any((d/f).exists() for f in ('checkpoint.pt','state.pt','done.json','config.json','losses')),
            'Refusing to erase existing evidence; create an explicit new attempt')


def read_done(d):
    p = Path(d) / 'done.json'
    return json.loads(p.read_text()) if p.exists() else None


def trial_record(store, cfg, root=None):
    """done.json of a finished trial that is still reusable (same configuration hash, same code, its state present), else
    None; a stale record is reported, never reused."""
    d = trial_dir(store, cfg, root)
    done = read_done(d)
    if done is None:
        return None
    h = cfg if isinstance(cfg, str) else cfg.hash()
    if done.get('hash') != h:
        log('fit', f'trial {h[:12]}: done.json of another configuration; not reusable')
        return None
    from .evidence import compatible
    if not compatible(store,done.get('code'),code_identity(store)):
        log('fit', f'trial {h[:12]}: fitted by other code; not reusable')
        return None
    if done['status'] != 'failed' and not (d / 'state.pt').exists():
        log('fit', f'trial {h[:12]}: state.pt absent; not reusable')
        return None
    return done


def _save(path, state, extra):
    """model.save_checkpoint with W left out when a recipe reproduces it (a prefix of a stored eigenbasis)."""
    from . import model
    st = replace(state, W=state.W[:, :0]) if extra.get('recipe') else state
    return model.save_checkpoint(path, st, None, extra)


def _load(path, device):
    """(state, extra) of a checkpoint written by _save; W rebuilt from its recipe and checked against its sha256."""
    import torch
    from . import model
    state, _, extra = model.load_checkpoint(path, device)
    rc = extra.get('recipe')
    if rc:
        V = np.load(rc['path'], mmap_mode='r')
        W = torch.as_tensor(np.ascontiguousarray(V[:, :int(rc['H'])]), dtype=torch.float64, device=state.B.device)
        require(_tensor_sha(W) == rc['W_sha256'], f'{path}: the eigenbasis {rc["path"]} no longer reproduces this trial\'s W')
        state = replace(state, W=W)
    return state, extra


def load_state(store, cfg, device='cpu', root=None, file='state.pt'):
    """(model.State, record) of a finished trial (state.pt), on `device`."""
    p = trial_dir(store, cfg, root) / file
    require(p.exists(), f'{p} absent: the trial has no final state')
    return _load(p, device)


def _n_passes(rows):
    return sum(1 for r in rows if r.get('block') == 'pass')


def _write_trace(path, cfg, extra, status, final=None):
    atomic_json(path, dict(hash=cfg.hash(), config=cfg.as_dict(), status=status, passes=int(extra['passes']),
                           tracker=extra.get('tracker'), log=extra['log'], last_inner=extra.get('last_inner'),
                           init=extra.get('init'), final=final))


def _open_checkpoint(cfg, d, dev):
    """Exact resume: the checkpoint is counted and opened against the trace before anything continues. The trace must be
    this configuration's and a prefix of the checkpoint's own log, at most the one pass behind whose trace write a crash
    interrupted (the checkpoint is written first)."""
    ck, tp = d / 'checkpoint.pt', d / 'trace.json'
    state, extra = _load(ck, dev)
    require(extra.get('hash') == cfg.hash(), f'{ck}: checkpoint of another configuration')
    n = int(extra['passes'])
    require(_n_passes(extra['log']) == n and (extra.get('tracker') is None or len(extra['tracker']['trace']) == n),
            f'{ck}: the checkpoint log does not hold its {n} passes')
    tr = None
    if tp.exists():
        tr = json.loads(tp.read_text())
        tl, cl = tr['log'], clean(extra['log'])
        require(tr.get('hash') == cfg.hash() and len(tl) <= len(cl) and cl[:len(tl)] == tl and n - _n_passes(tl) in (0, 1),
                f'{tp}: the trace does not match the checkpoint ({_n_passes(tl)} passes against {n}); restart with resume=False')
    else:
        require(n == 0, f'{d}: a checkpoint with {n} passes but no trace.json; restart with resume=False')
    return state, extra, tr


class _Stop(Exception):
    pass


class _Failed(Exception):
    pass


def _link(src, dst):
    """dst becomes the same file as src (hard link; a copy where links are unavailable), atomically."""
    tmp = dst.with_name(dst.name + '.tmp')
    tmp.unlink(missing_ok=True)
    try:
        os.link(src, tmp)
    except OSError:
        shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _fit(store, cfg, dev, prov, d, meter, resume, stop_after, progress, root):
    """Fit one visual trial in its directory; returns (state, record). Writes checkpoint.pt and trace.json after the
    initialisation and after every pass, and state.pt when the fit ends valid."""
    import torch
    from . import model
    ck, tp, sp = d / 'checkpoint.pt', d / 'trace.json', d / 'state.pt'
    closed = is_closed_form(cfg)
    box = dict(ctx=None)

    def context():
        if box['ctx'] is None:
            box['ctx'] = _Context(store, cfg, dev, prov, meter, root)
        return box['ctx']

    if resume and ck.exists():
        state, extra, tr = _open_checkpoint(cfg, d, dev)
        meter.load(extra.get('seconds'))
        if tr is not None and tr.get('status') in FINAL:              # the fit had ended; only done.json was missing
            if tr['status'] != 'failed' and not sp.exists():
                _link(ck, sp)
            return state, dict(tr['final'], status=tr['status'], passes=int(extra['passes']), init=extra.get('init'),
                               recipe=extra.get('recipe'))
    else:
        with meter.section('init'):
            state, initrec, recipe = init_state(store, cfg, dev, prov, ctx=context())
        rows = []
        if closed:
            J = float(initrec['J_closed_form'])
            rows = [dict(pass_=0, block='closed_form', value=J, T=J if cfg.alpha == 0.0 else None, alpha=cfg.alpha,
                         H=int(state.H), trS=float(initrec['trS']),
                         note='J* = tr S - sum of the H leading eigenvalues of (1 - alpha) S + alpha S_b; no data pass')]
        extra = dict(hash=cfg.hash(), passes=0, tracker=None, log=rows, last_inner=None, init=initrec, recipe=recipe,
                     seconds=meter.snapshot())
        _save(ck, state, extra)
        _write_trace(tp, cfg, extra, 'running')
    failures, tracker = [], None
    if not closed:
        tracker = (model.Convergence.from_state_dict(extra['tracker']) if extra.get('tracker')
                   else model.Convergence(max_passes=cfg.max_passes))
        if tracker.status == 'running':
            ctx = context()
            fixed = ctx.fixed()
            chk = 'F_rest' if cfg.alpha == 0.0 else 'total'
            prev, saved_inner, resumed = list(extra['log']), extra.get('last_inner'), len(tracker.trace) > 0
            run = dict(first=True, state=state, extra=extra)

            def on_pass(st, stats, trk, rows):
                row = next(r for r in reversed(rows) if r['block'] == 'pass')
                row['chol_fail'] = int(stats.meta.get('chol_fail', 0))
                if run['first'] and resumed and row['prev_inner'] is None and saved_inner is not None:
                    row['prev_inner'] = saved_inner                # what an uninterrupted run records for this pass
                    row['rise'] = float(row['value'] if chk == 'total' else row[chk]) - saved_inner
                run['first'] = False
                ex = dict(hash=cfg.hash(), passes=len(trk.trace), tracker=trk.state_dict(), log=prev + rows,
                          last_inner=float(model.objective(stats, st)[chk]), init=extra.get('init'),
                          recipe=extra.get('recipe'), seconds=meter.snapshot())
                _save(ck, st, ex)
                _write_trace(tp, cfg, ex, 'running')
                run.update(state=st, extra=ex)
                if progress is not None:
                    progress.update(trial=cfg.hash()[:12], pass_=len(trk.trace), J=row['value'])
                bad = [k for k in ('value', 'T', 'F') if not math.isfinite(row[k])]
                if bad:
                    raise _Failed(f'non-finite objective ({", ".join(bad)}) at pass {row["pass_"]}')
                if stop_after is not None and len(trk.trace) >= int(stop_after) and trk.status == 'running':
                    raise _Stop()

            try:
                with meter.section('passes'):
                    state, _, tracker = model.run_passes(ctx.source.batches, state, SHRINK, fixed=fixed, inner=1,
                                                         b_iters=int(NUM['b_mm_iters']), update_basis=cfg.alpha > 0.0,
                                                         tracker=tracker, on_pass=on_pass)
            except _Stop:
                return run['state'], dict(status='interrupted', passes=int(run['extra']['passes']))
            except _Failed as e:
                failures.append(str(e))
                state = run['state']
            except torch.linalg.LinAlgError as e:
                failures.append(f'unrecovered linear-algebra failure: {str(e)[:200]}')
                state = run['state']
            extra = run['extra']
    # ---- the end of the fit: validity (design note §5.6 step 0), status, final products
    cons = constraints(state)
    if not cons['finite']:
        failures.append('non-finite state')
    elif cons['orthonormality'] > ORTHO_TOL or cons['centring'] > CONS_TOL or cons['whitening'] > CONS_TOL:
        failures.append(f'constraint violation (orthonormality {cons["orthonormality"]:.2e} > {ORTHO_TOL:.0e} or centring / '
                        f'whitening {max(cons["centring"], cons["whitening"]):.2e} > {CONS_TOL:.0e})')
    passes = [r for r in extra['log'] if r.get('block') == 'pass']
    rises = list(tracker.rises) if tracker is not None else []
    if tracker is not None and any(r['pass_'] == len(tracker.trace) - 1 for r in rises):
        failures.append(f'rising objective: the last pass rose by more than {RISE_TOL:.0e} (relative) over the pass before')
    status = 'failed' if failures else ('converged' if closed else tracker.status)
    pr = [r for r in passes if r.get('rise') is not None]
    last = passes[-1] if passes else (extra['log'][-1] if extra['log'] else {})
    final = dict(reason='; '.join(failures) or None, failures=failures, constraints=cons, closed_form=closed,
                 rises=rises, max_pass_rise=max([r['rise'] for r in pr], default=None),
                 max_pass_rise_rel=max([r['rise'] / max(abs(r['prev_inner']), 1e-300) for r in pr], default=None),
                 chol_fail=int(sum(r.get('chol_fail', 0) for r in passes)),
                 objective={k: last.get(k) for k in ('value', 'T', 'F', 'scene', 'ridge', 'field')},
                 stationarity=last.get('stationarity'), H=int(state.H), Q=int(state.Q),
                 rejected_steps=sum(1 for r in extra['log'] if r.get('accepted') is False and r.get('before') is not None))
    _write_trace(tp, cfg, extra, status, final)
    if status != 'failed':
        _link(ck, sp)
    return state, dict(final, status=status, passes=int(extra['passes']), init=extra.get('init'), recipe=extra.get('recipe'))


def _joint():
    """joint.py (the amended geographic engine's trial driver), imported lazily."""
    import importlib
    try:
        return importlib.import_module('.joint', __package__)
    except ModuleNotFoundError as e:
        if e.name and e.name.endswith('joint'):
            raise NotImplementedError('a trial with beta > 0 or geographic heads is fitted by joint.run_joint_trial; the '
                                      'module explanatory_axes/multilevel/joint.py is absent') from e
        raise


def run_trial(store, cfg, device='cpu', resume=True, *, eval_streams=('selection',), controls=EV.CONTROLS, decisive=False,
              provider=None, root=None, stop_after=None, progress=None):
    """Fit and evaluate one trial in <out>/trials/<hash>/ (or under `root`) and return its done.json record.

    Visual path (beta = 0, heads = ()): no amended item is needed. alpha = 0 keeps W = PCA and fits F_visual conditionally
    (Q = 0 closed form; Q > 0 model.init_B then model.run_passes(update_basis=False)); alpha > 0 is the joint visual fit
    T + alpha F_visual. A checkpoint follows every pass; `resume` continues from it after it is counted and opened against
    the trace (resume=False restarts the trial); a finished trial is returned without work, and a missing evaluation stream
    is added. status: 'converged' | 'unconverged' (max_passes reached) | 'failed' (NaN / Inf, constraint violation,
    unrecovered linear-algebra failure, or a last pass that rose); failed trials are kept with their reason and are not
    evaluated. `stop_after` interrupts after that many passes (status 'interrupted'; for resume checks).
    A trial with beta > 0 or heads calls require_amendment for the two geographic items (production refuses until they are
    certified) and is delegated to joint.run_joint_trial.
    Evaluation: evaluate.evaluate_state on each of `eval_streams` (selection by default; never calibration or test), the
    controls scored first. gpu_seconds (R15) = wall seconds of the fit and the evaluations on the device."""
    import torch
    cfg = TrialConfig.from_dict(cfg.as_dict()).validate()
    if not cfg.visual:
        for item in GEO_ITEMS:
            C.require_amendment(item, store.gen)
        return _joint().run_joint_trial(store, cfg, device, resume,provider=provider)
    for s in eval_streams:
        require(s in EVAL_STREAMS, f'a trial evaluates on {EVAL_STREAMS}; calibration and test rows are read by their own '
                                   f'stages (got {s!r})')
    dev = torch.device(device)
    d = trial_dir(store, cfg, root)
    if not resume:
        from .evidence import fresh_attempt
        d=fresh_attempt(store,Path(root if root is not None else trials_root(store))/cfg.hash(),code_identity(store))
    d.mkdir(parents=True, exist_ok=True)
    code = code_identity(store)
    t_start = time.time()
    with _lock(d):
        cp = d / 'config.json'
        if resume and cp.exists():
            old = json.loads(cp.read_text())
            require(old.get('hash') == cfg.hash(), f'{d}: directory of another configuration')
            from .evidence import compatible
            require(compatible(store,old.get('code'),code), 'Trial directory has incompatible code; preserve it and select a new version')
        if not resume:
            _reset(d)
        if not cp.exists():
            atomic_json(cp, dict(hash=cfg.hash(), config=cfg.as_dict(), generation=store.gen.name, smoke=store.gen.smoke,
                                 code=code, shrink=SHRINK, created=time.strftime('%Y-%m-%d %H:%M:%S'),
                                 numerics=dict(b_iters=NUM['b_mm_iters'], init_B_iters=NUM['init_B_iters'],
                                               init_B_tol=NUM['init_B_tol'], init_B_oversample=NUM['init_B_oversample'],
                                               view_batch=NUM['view_batch'], eval_batch=NUM['eval_batch'], inner=1),
                                 convergence=dict(rel=C.CONTRACT['convergence_rel']['value'],
                                                  passes=C.CONTRACT['convergence_passes']['value'], rise_tol=RISE_TOL)))
        prov = provider or StoreProvider(store)
        meter = Meter(dev)
        done = trial_record(store, cfg, root) if resume else None
        state, changed = None, done is None
        if done is None:
            state, rec = _fit(store, cfg, dev, prov, d, meter, resume, stop_after, progress, root)
            if rec['status'] == 'interrupted':
                return dict(hash=cfg.hash(), dir=str(d), **rec)
            done = dict(hash=cfg.hash(), config=cfg.as_dict(), generation=store.gen.name, status=rec['status'],
                        reason=rec['reason'], converged=rec['status'] == 'converged', passes=rec['passes'], fit=rec,
                        eval={}, code=code, device=str(dev), card=os.environ.get('MLAXES_CARD'), started=t_start,
                        seconds=meter.snapshot())
        else:
            meter.load(done.get('seconds'))
        if done['status'] != 'failed':
            for s in eval_streams:
                if s in done['eval'] and all(same_identity(f) for f in done['eval'][s]['files'].values()):
                    continue
                if state is None:
                    state, _ = load_state(store, cfg, dev, root)
                changed = True
                with meter.section(f'eval:{s}'):
                    summ = EV.evaluate_state(store, state, prov.source(s, 'eval'), d / 'losses', dev,
                                             reassign=cfg.reassign_positions, controls=controls, decisive=decisive,
                                             label=cfg.hash())
                done['eval'][s] = dict(T=summ['T'], S=summ['S'], captures_T=summ['captures_T'], captures_S=summ['captures_S'],
                                       R_T=summ['fidelity']['R_T'], D_eval=summ['fidelity']['D_eval'],
                                       framing_baseline=summ['fidelity']['framing_baseline'],
                                       projection_gain=summ['fidelity']['projection_gain'], controls=summ['controls'],
                                       guards=summ['guards'], reference=summ['reference'], files=summ['files'],
                                       summary=str(d / 'losses' / f'{s}_summary.json'), dtype=summ['dtype'])
        else:
            done['note'] = 'numerically failed: kept and reported, not evaluated'
        if not changed:                                   # a finished trial with nothing to add: returned as it is
            return dict(done, dir=str(d))
        done.update(seconds=meter.snapshot(), gpu_seconds=meter.total(), completed=time.time(),
                    completed_local=time.strftime('%Y-%m-%d %H:%M:%S'),
                    files={f: fast_identity(d / f, full=False) for f in ('state.pt', 'trace.json') if (d / f).exists()})
        atomic_json(d / 'done.json', done)
    return dict(read_done(d), dir=str(d))
