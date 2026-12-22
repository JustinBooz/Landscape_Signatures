"""Fast numerical engine and entry point of the local_extensions stage (Claude, 2026-10-10).

User 2026-10-10 15:10 "Finish it" (no hour cap: the 12 h had been resources.Tranche's default), 15:11 "Can you speed it up
somehow?", 15:56 "Edit + re-certify" and "Reformulate" (v2/DECISIONS.md). local.py defines the stage's estimands and is not
edited (the characterize receipt binds it too): the outside-W operator local.residual_operator, the configuration residual
and the configuration fit's algorithm, the losses, the paired comparisons, the registered family and its FDR, the context
sources and weights, the fit identities (code = sha256 of local.py) and the stage directory. This module is the stage's entry
point (cli.DISPATCH, store.STAGE_MODULES) and changes only how the numbers are computed; every fit record names it
(numerical_engine) with its sha256.

Content route
  * batches of BATCH_CONTENT views (1024) instead of 16: residual_operator output equal to 2.1e-15 relative on 65,536 fit
    views, 3.6x throughput (4090).
  * outside-W fits by block LOBPCG without preconditioner on local.residual_operator, block width rank + OVERSAMPLE (24),
    accepted on the stage's rule: max_j ||A v_j - theta_j v_j|| / ||A v_j|| <= tol over the leading `rank` Ritz pairs, with
    A v evaluated from the data. region_h5_K10-0, rank 1: 10 passes against the stage's 49; |cos| with the stage's
    converged vector 1 - 5e-12; eigenvalue 2.6e-12 relative.
  * the block (X, AX, P, AP) is checkpointed every pass (<fit>.lobpcg.npz) and resumed after an interruption, so a fault
    costs at most one pass (local.fit_outside restarts unconverged fits from zero); it is removed on convergence.
  * global controls (source 'fit', the whole fit stream, shared by all contexts) start from the leading eigenvectors of
    P_perp A P_perp built from the stored fit-stream Gram (moments fitA + fitB, capture weighting u = 1/(|V_p| n_i), the
    stage's token weight omega_i / n_i up to the common 1/P) and the frozen cell means m_c:
        A = (R - sum_c (s_c m_c' + m_c s_c') + sum_c pi_c m_c m_c') / P.
    Initialisation only: every data pass applies the stage's rule and the fit is accepted on it alone.
Configuration route (local.fit_configuration's estimand: the same pi, initialisation, fixed arrays, passes, stall rule,
checkpoint and record; fit_configuration_implicit)
  * every statistic model.PassAccumulator, model._residual_apply and model.token_moments take from the H-dimensional
    residual tokens r_t = y_t - a_i - B^g_c q_i is linear in r_t and is formed from the original sparse tokens through
    per-cell tables (W B_loc,c: D x Q_loc; W Om_c: D x k) and from cached per-view rows [a_i, q_i, mean_E r_t] (the global
    view solve, with the arguments model.view_solve uses, computed once per source and kept in RAM or as float64 files on
    THETA_DIR); no token is expanded to H dimensions in a pass. model.objective, update_B, stationarity, Convergence,
    constrain_fields and mask_mats are used unchanged. S = A[r r^T] comes from model.fixed_dense on the materialised
    residuals once per source (cached), S_b from the float64 pooled residual means. Certified against the stage's own
    functions on materialised residuals (tests/test_local_release.py: pass statistics, initialisation operator, whole fit
    with equal passes, status and initialisation iterations) and on real data before use.
  * the frozen global model's tables (model._tables) are built once per state, not once per batch (82 % of the stage
    route's GPU time in the 2026-10-10 profile); residuals that are materialised (S once per source, the held-out losses)
    take W^T x_t from a CSR x dense product (token_projection; 24x the gather path, 3.4e-16 relative) and B_c q_i from one
    (V, Q) x (Q, 64 H) product instead of a (T, H, Q) gather.
  * batches of BATCH_CONFIG views. fit_configuration (materialised residuals, cached global solves) is kept as the
    certified intermediate and reference.
Read-ahead (both routes; 2026-10-10 19:55, after the 19:45 measurement: decode 4 ms, cached-row read 8-9 ms and GPU work
8 ms per 256-view batch ran one after another, GPU 18-25 % busy): one background thread decodes the next PREFETCH batches
(_prefetch) and ROW_READERS threads read the next batches' cached rows by pread (ThetaCache.ahead), while the main thread runs
the GPU work. The batches, their order and every row are the same bytes, so no number changes.
Decoded-batch files (both routes; 2026-10-10 20:25): a context's flat-archive rows are scattered, so every pass re-read
~96 kB per view at disk latency (1.41 M-view context: ~240 s per content pass, GPU 10-20 % busy). The first pass over a
source writes its decoded batches (every ViewBatch array, as produced) to one file under BATCH_DIR (BatchCache); later passes
read them back by pread in parallel. Same arrays, same batch boundaries, same order: no number changes. Files are keyed by the
source's views, omega, batch size and archive; LRU-evicted under BATCH_CAP; a source too large for the room left is read
from the archive as before.
Archive read hints (2026-10-10 20:50): while a source is decoded from the flat archive, a thread computes the archive byte
ranges of the next WARM_LEAD batches (the decoder's own batch and span plan: archive part cuts, batch size, archive._spans) and
passes them to the kernel (posix_fadvise WILLNEED), so pages arrive at queue depth outside the interpreter lock before the
decoder touches them. A hint reads nothing into the program. Measured cold decode per batch: contexts 4.9-6.7 -> 0.8-1.5 ms,
global stream 8.9-10.4 -> 5.0-8.8 ms.
Content route, Gram route (user 2026-10-11 "Redesign it so it finishes"; from rank GRAM_MIN_RANK on): the registered ladder
(local.run's rungs, comparisons, replication and stopping rule) is unchanged, but a rung no longer costs a data-pass LOBPCG at
width rank + 24. local.residual_operator is P_perp G P_perp with G = sum_t w_t (x_t - m_c)(x_t - m_c)' over the source's
tokens (w_t = omega_i / n_i, frozen global cell means m_c). G is accumulated once per source by gram_add (every ordered
entry pair of a token, scattered on the GPU; it replaced moments.Accumulator, whose repeat_interleave returned out-of-range
indices on the 5090 on 2026-10-11), centred with the cell sums and masses, and kept in host memory (GRAM_KEEP sources); the global source's G is the stored fit-stream moments (fitA + fitB, / P), as for the Gram
start. Eigenvectors for any rank come from G in memory (block LOBPCG to 1e-10 relative, nested and extended as the ladder
climbs; a dense eigendecomposition above GRAM_EIGH_RANK), and each fit is then accepted by one iteration of local.fit_outside's
own procedure on the data: A V from local.residual_operator, Rayleigh-Ritz, max_j ||A v_j - theta_j v_j|| / ||A v_j|| <= tol.
A fit that fails that check falls back to the data-pass LOBPCG started from the Gram vectors. Global controls above
GLOBAL_DATA_CHECK_RANK are accepted by the same rule on the Gram operator instead (a data pass over the 11 M-view fit stream
at width 1,024 takes ~50 min and doubles per rung; the stored-moments operator reproduces the data-accepted controls of ranks
64 and 256 to 2e-14, v2_data/logs/mlaxes_local_gram_certify_20261011.log). A dense eigendecomposition keeps the top 4 x rank pairs,
so later rungs reuse it (moments.eig_top, scipy 'evr': LAPACK 'evd' overflows 32-bit workspace at n = 32,768); a context's Gram
is then dropped (its fits keep the data check).
The content route's data operator is residual_operator here: local.residual_operator's terms with X v and X' coef as
sparse products (CSR / COO) instead of gather + index_add (2026-10-11 17:20; certified equal in tests and on real data).
High ranks (2026-10-12 13:40, after three contexts ran out of GPU memory at rank 4,096): Gram-route fits keep their vectors
in host memory; the data check applies the operator to COLUMN_BLOCK columns at a time on the GPU and does the Rayleigh-Ritz
algebra on the host; content scoring takes the vectors COLUMN_BLOCK columns at a time. Same arithmetic, other grouping.
Restart and evaluation costs (2026-10-11, review of the running stage): every loss table (local, global, prior winner,
halves) is kept next to its fit file, keyed by the fit file's sha256 and the evaluation views (cached_losses), so a rung or a
restart never recomputes an evaluation; content losses take the stage's per-view base (model.token_T_losses) once per
evaluation source and the gain's projections from token_projection (CSR) instead of the gather; source Grams and spectra are
also kept on disk (GRAM_DIR, bounded, least recently used dropped) and reloaded after a restart; eigenvectors are
orthogonalised only for the requested prefix. The stage refuses to freeze claims while a performable test is unfinished.
Configuration fits take CONFIG_B_ITERS majorise-minimise field steps per data pass (user 2026-10-12 'Yes' to a faster
configuration solver): model.mm_fields' own note ("MM converges linearly ... so callers run many cheap iterations"); the stage
called it once per pass. Same objective, acceptance (no evaluated rise), stall rule and pass limit. Real contexts
(v2_data/logs/mlaxes_local_mmiters_bench_20261012.log): 6-9 passes instead of 25-54, and a lower final F every time (4e-5 to
1.7e-4 relative): the one-step solver meets the stall rule before the optimum. The step count is part of the fit identity, so
no configuration comparison mixes one-step and many-step fits.
Configuration setup (user 2026-10-12 "work on that too"): the stage's initialisation (residual position-field PCA:
leading eigenvectors of the configuration operator K from seeded probes, stopped when the leading Ritz values change by less
than 1e-6 relative) is solved by block LOBPCG instead of plain subspace iteration (one data scan per operator application,
same probes, same stopping rule, same centring / whitening by model.constrain_fields), and once per source for the ranks up
to CONFIG_INIT_SHARED_RANK (each fit starts from no fields, so ranks 1 and 2 share the operator); the solved subspace is kept
next to the row cache. The setup method is part of the fit identity.
Configuration fits take CONFIG_MAX_PASSES passes at most (the stage's 30 left every global control unconverged: F still
improving ~2e-4 per pass after 30, ratio ~0.93 per pass); fits that stopped at the old limit resume from their checkpoint.
Both routes take an exclusive claim per fit (<fit>.claim: pid, host), so the stage and the second-card worker
(scripts/one_off/mlaxes_local2048_local_worker_20261010.py) never fit the same model twice; a process meeting a live claim
waits for the claimant's converged record.
"""
from dataclasses import replace
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import contextlib, fcntl, hashlib, json, os, queue, re, shutil, socket, tempfile, threading, time
from pathlib import Path
import numpy as np
import torch
from . import model as M, evaluate as E, archive as A, config as C, local as L, schema as SC, moments as MO
from .store import require, atomic_json, atomic_npz, sha, StageRefused

BATCH_CONTENT = int(os.environ.get('MLAXES_LOCAL_BATCH', '1024'))
BATCH_CONFIG = int(os.environ.get('MLAXES_LOCAL_CONFIG_BATCH', '256'))
OVERSAMPLE = int(os.environ.get('MLAXES_LOCAL_OVERSAMPLE', '24'))
THETA_DIR = Path(os.environ.get('MLAXES_LOCAL_THETA_DIR', '/media/jubooz/DISK_4/mlaxes_local2048_release_20261007/local_theta'))
THETA_CAP = int(os.environ.get('MLAXES_LOCAL_THETA_CAP_GB', '400')) << 30
THETA_RAM = int(os.environ.get('MLAXES_LOCAL_THETA_RAM_GB', '8')) << 30
THETA_RESERVE = int(os.environ.get('MLAXES_LOCAL_THETA_RESERVE_GB', '40')) << 30
PREFETCH = int(os.environ.get('MLAXES_LOCAL_PREFETCH', '4'))          # batches decoded ahead by a background thread (0 = off)
ROW_READERS = int(os.environ.get('MLAXES_LOCAL_ROW_READERS', '3'))    # threads reading cached rows ahead of use (0 = off)
BATCH_DIR = Path(os.environ.get('MLAXES_LOCAL_BATCH_DIR', '/media/jubooz/DISK_4/mlaxes_local2048_release_20261007/local_batches'))
BATCH_CAP = int(os.environ.get('MLAXES_LOCAL_BATCH_CAP_GB', '220')) << 30      # decoded-batch files kept on BATCH_DIR (0 = off)
BATCH_RESERVE = int(os.environ.get('MLAXES_LOCAL_BATCH_RESERVE_GB', '40')) << 30
BATCH_BYTES_PER_VIEW = 36_000      # size estimate before writing (measured 32-36 kB per decoded view, 2026-10-10)
WARM_LEAD = int(os.environ.get('MLAXES_LOCAL_WARM_LEAD', '12'))   # batches whose archive byte ranges are pre-read (0 = off)
GRAM_MIN_RANK = int(os.environ.get('MLAXES_LOCAL_GRAM_MIN_RANK', '4'))      # content fits from this rank on take the Gram route (0 = off)
GRAM_EIGH_RANK = int(os.environ.get('MLAXES_LOCAL_GRAM_EIGH_RANK', '1536'))  # above this rank: dense eigendecomposition of the Gram
GRAM_KEEP = int(os.environ.get('MLAXES_LOCAL_GRAM_KEEP', '4'))               # source Grams kept in host memory (8.6 GB each at D = 32,768)
GRAM_DIR = Path(os.environ.get('MLAXES_LOCAL_GRAM_DIR', '/media/jubooz/DISK_4/mlaxes_local2048_release_20261007/local_grams'))
GRAM_DISK_CAP = int(os.environ.get('MLAXES_LOCAL_GRAM_DISK_CAP_GB', '100')) << 30   # Grams / spectra kept across restarts (0 = off)
GRAM_DISK_RESERVE = int(os.environ.get('MLAXES_LOCAL_GRAM_DISK_RESERVE_GB', '40')) << 30
GLOBAL_DATA_CHECK_RANK = int(os.environ.get('MLAXES_LOCAL_GLOBAL_CHECK_RANK', '512'))
COLUMN_BLOCK = int(os.environ.get('MLAXES_LOCAL_COLUMN_BLOCK', '1024'))   # vectors per GPU block in high-rank checks and scoring  # global controls above: accepted on the Gram operator
CONFIG_MAX_PASSES = int(os.environ.get('MLAXES_LOCAL_CONFIG_MAX_PASSES', '100'))  # configuration fits (user 2026-10-11: raise 30 -> 100)
CONFIG_B_ITERS = int(os.environ.get('MLAXES_LOCAL_CONFIG_B_ITERS', '50'))           # MM field steps per data pass (the stage: 1)
CONFIG_B_REL_STOP = float(os.environ.get('MLAXES_LOCAL_CONFIG_B_REL_STOP', '1e-10'))  # inner MM stop on a smaller relative gain
CONFIG_INIT = os.environ.get('MLAXES_LOCAL_CONFIG_INIT', 'lobpcg')                  # 'lobpcg' (shared across ranks) or 'stage'
CONFIG_INIT_SHARED_RANK = int(os.environ.get('MLAXES_LOCAL_CONFIG_INIT_RANK', '2'))  # the shared setup solves at least this rank
CONFIG_WARM_MIN_RANK = int(os.environ.get('MLAXES_LOCAL_CONFIG_WARM_RANK', '0'))     # warm start from the largest converged lower rank (0 = off)
GLOBAL_PREFIT = os.environ.get('MLAXES_LOCAL_GLOBAL_PREFIT', '1') == '1'   # coordinator fits national configuration controls ahead
SELF = Path(__file__)
# Identify the code loaded by this process, even if the source file is edited while it runs.
ENGINE_SHA256 = sha(SELF)


def _engine(**kw):
    return dict(module='explanatory_axes/multilevel/local_fast.py', sha256=ENGINE_SHA256, **kw)


def _log(m):
    print(f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] local_fast: {m}', flush=True)


# ============================================================================================================ claims
def _alive(pid):
    try:
        os.kill(int(pid), 0); return True
    except (OSError, ValueError):
        return False


def claim(path, done):
    """Own the fit at `path` (True), or wait for a live claimant to finish it (False once done() holds)."""
    c = Path(str(path) + '.claim'); me = dict(pid=os.getpid(), host=socket.gethostname(), since=time.time())
    while True:
        try:
            fd = os.open(c, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, json.dumps(me).encode()); os.close(fd)
            return True
        except FileExistsError:
            try:
                other = json.loads(c.read_text())
            except (OSError, ValueError):
                time.sleep(1); continue
            if other.get('pid') == me['pid'] and other.get('host') == me['host']:
                return True
            if other.get('host') != me['host'] or not _alive(other.get('pid', -1)):
                try: c.unlink()
                except FileNotFoundError: pass
                continue
            if done():
                return False
            time.sleep(20)


def release(path):
    c = Path(str(path) + '.claim')
    try:
        if json.loads(c.read_text()).get('pid') == os.getpid():
            c.unlink()
    except (OSError, ValueError):
        pass


# ============================================================================================================ read-ahead
def _prefetch(make, depth):
    """Iterate make() with up to `depth` items produced ahead by one background thread: the same items in the same order.
    An error in the producer re-raises in the consumer; closing the consumer stops the producer."""
    q = queue.Queue(depth); stop = threading.Event(); end = object()

    def put(x):
        while not stop.is_set():
            try:
                q.put(x, timeout=0.2); return True
            except queue.Full:
                pass
        return False

    def produce():
        try:
            for x in make():
                if not put((None, x)):
                    return
            put((None, end))
        except BaseException as e:
            put((e, None))

    t = threading.Thread(target=produce, name='local_fast-prefetch', daemon=True); t.start()
    try:
        while True:
            err, x = q.get()
            if err is not None:
                raise err
            if x is end:
                return
            yield x
    finally:
        stop.set(); t.join()


_BATCH_FIELDS = ('rows', 'capture', 'omega', 'n_cells', 'bits', 'tok_view', 'tok_cell', 'indptr', 'idx', 'val', 'coords')


def _ordered(fn, items, workers, depth):
    """fn(item) for items in order, `workers` threads computing up to `depth` results ahead."""
    with ThreadPoolExecutor(workers, thread_name_prefix='local_fast-read') as ex:
        pending = deque()
        for it in items:
            pending.append(ex.submit(fn, it))
            if len(pending) > depth:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


class BatchCache:
    """Decoded batches of one source in one file (<key>.bin) with an index (<key>.json, written last: present = complete).
    A writer holds an exclusive flock on <key>.lock, a reader a shared one; eviction takes it exclusively, so a file in use is
    never removed."""
    FORMAT = 1

    def __init__(self, source):
        bv = (getattr(source, 'info', None) or {}).get('batch_views'); self.ok = bool(BATCH_CAP > 0 and bv)
        if not self.ok:
            return
        v = source.views; h = hashlib.sha256()
        for c in ('omega', 'capture_e', 'capture_n'):
            if c in v.columns:
                h.update(c.encode()); h.update(np.ascontiguousarray(v[c].to_numpy(np.float64)).tobytes())
        self.key = hashlib.sha256(json.dumps(dict(format=self.FORMAT, name=str(source.name), views=source.views_sha(), weights=h.hexdigest(),
                                                  batch=int(bv), dim=int(source.dim), archive=str(C.INPUTS['archive'])),
                                             sort_keys=True).encode()).hexdigest()[:32]
        self.n = len(v); self.bin = BATCH_DIR / f'{self.key}.bin'; self.idx = BATCH_DIR / f'{self.key}.json'
        self.lockp = BATCH_DIR / f'{self.key}.lock'

    def complete(self):
        return self.ok and self.idx.exists() and self.bin.exists()

    def _lock(self, mode):
        BATCH_DIR.mkdir(parents=True, exist_ok=True); f = open(self.lockp, 'a')
        try:
            fcntl.flock(f, mode | fcntl.LOCK_NB); return f
        except OSError:
            f.close(); return None

    @staticmethod
    def _space_lock():
        # Shared with external cache eviction. Never unlink this persistent lock inode.
        BATCH_DIR.mkdir(parents=True, exist_ok=True); f = open(BATCH_DIR / '.space.lock', 'a')
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB); return f
        except BlockingIOError:
            f.close(); return None  # cache is optional; decode when another writer/evictor owns it

    @staticmethod
    def _room(need, keep):
        # Caller holds .space.lock. Keep it through commit/abort so uncommitted writers
        # cannot collectively exceed the cap or the reserve. Evictors use the same order:
        # .space.lock, then a nonblocking exclusive <key>.lock.
        # Refuse impossible requests before evicting useful caches. `need` is the same conservative
        # estimate the existing admission rule uses; a source larger than the cap can never be admitted.
        if need > BATCH_CAP:
            return False
        # An interrupted writer leaves no commit marker. Clear only such orphan binaries,
        # and only while their own key lock is available (a live writer holds it exclusively).
        for b in BATCH_DIR.glob('*.bin'):
            if b.is_symlink():
                continue  # remote relocated cache: unlinking it does not free DISK_4 bytes
            p = b.with_suffix('.json')
            if p.exists():
                continue
            lk = open(b.with_suffix('.lock'), 'a')
            try:
                fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                lk.close(); continue
            try:
                if not p.exists():
                    b.unlink(missing_ok=True)
            finally:
                lk.close()
        files = []
        for p in BATCH_DIR.glob('*.json'):
            try: files.append((p.stat().st_mtime, p))
            except FileNotFoundError: pass  # tolerate a pre-protocol/external remover
        files = [p for _, p in sorted(files)]

        def bin_size(p):
            b = p.with_suffix('.bin')
            if b.is_symlink():
                return 0  # count only local bytes against this disk's cap/reserve
            try: return b.stat().st_size
            except FileNotFoundError: return 0

        used = sum(bin_size(p) for p in files)
        reclaimable = sum(bin_size(p) for p in files if p.stem != keep)
        # Even assuming every other committed cache is unlocked, insufficient space cannot be repaired
        # by eviction. Locked entries make this upper bound optimistic, never a false infeasibility claim.
        if shutil.disk_usage(BATCH_DIR).free + reclaimable < need + BATCH_RESERVE:
            return False
        for p in files:
            if used + need <= BATCH_CAP and shutil.disk_usage(BATCH_DIR).free - need >= BATCH_RESERVE:
                break
            if p.stem == keep or p.with_suffix('.bin').is_symlink():
                continue
            lk = open(p.with_suffix('.lock'), 'a')
            try:
                fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                lk.close(); continue
            b = p.with_suffix('.bin'); size = bin_size(p)
            for q in (p, b):
                try: q.unlink()
                except FileNotFoundError: pass
            used -= size; lk.close()
        return used + need <= BATCH_CAP and shutil.disk_usage(BATCH_DIR).free - need >= BATCH_RESERVE

    def tee(self, make):
        """Yield the original batches and optionally cache them; an incomplete cache is never committed."""
        import errno
        space = lk = fd = None; index = []; pos = 0; opened = finished = False
        budget = self.n * BATCH_BYTES_PER_VIEW if self.ok else 0
        pressure = (errno.ENOSPC, errno.EDQUOT)

        def release():
            nonlocal lk, space
            if lk is not None:
                lk.close(); lk = None
            if space is not None:
                space.close(); space = None

        def abandon():
            nonlocal fd, opened
            if fd is not None:
                try: os.close(fd)
                except OSError: pass  # the optional cache may have failed during close/fsync
                fd = None
            # A stale marker must not make a partial new binary look complete.
            self.idx.unlink(missing_ok=True)
            self.bin.unlink(missing_ok=True)
            self.idx.with_name(self.idx.name + '.tmp').unlink(missing_ok=True)
            opened = False
            index.clear(); release()

        try:
            if self.ok and not self.complete():
                space = self._space_lock()
                if space is not None:
                    lk = self._lock(fcntl.LOCK_EX)
            if lk is not None and not self.complete() and not self.bin.is_symlink():
                if self.idx.exists() and not self.bin.exists():
                    self.idx.unlink()  # stale marker from an interrupted eviction
                if self._room(budget, self.key):
                    try:
                        fd = os.open(self.bin, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                        opened = True
                    except OSError as e:
                        if e.errno not in pressure:
                            raise
                        self.idx.unlink(missing_ok=True); self.bin.unlink(missing_ok=True)
            if fd is None:
                release()
            for b in make():
                if fd is not None:
                    batch_bytes = sum(getattr(b, f).nbytes for f in _BATCH_FIELDS if getattr(b, f) is not None)
                    if pos + batch_bytes > budget or shutil.disk_usage(BATCH_DIR).free - batch_bytes < BATCH_RESERVE:
                        # Actual bytes may exceed the estimate; cache writes never cross their
                        # admitted cap or the disk reserve. The source stream still continues.
                        abandon()
                if fd is not None:
                    try:
                        ent = dict(dim=int(b.dim), fields={})
                        for f in _BATCH_FIELDS:
                            a = getattr(b, f)
                            if a is None:
                                ent['fields'][f] = None; continue
                            a = np.ascontiguousarray(a); mv = memoryview(a).cast('B'); done = 0
                            while done < len(mv):
                                done += os.write(fd, mv[done:])
                            ent['fields'][f] = [pos, a.dtype.str, list(a.shape)]; pos += len(mv)
                        index.append(ent)
                    except OSError as e:
                        if e.errno not in pressure:
                            raise
                        abandon()
                yield b
            if fd is not None:
                try:
                    os.fsync(fd); os.close(fd); fd = None
                    atomic_json(self.idx, dict(key=self.key, views=self.n, bytes=pos, batches=index))
                    finished = True
                except OSError as e:
                    if e.errno not in pressure:
                        raise
                    abandon()
        finally:
            # Only this invocation's still-locked write may be cleaned up. An earlier
            # abandon released the locks, and another writer may have committed this key.
            if opened and not finished and lk is not None and space is not None:
                abandon()
            else:
                release()

    def read(self, workers=None, depth=None):
        """The stored batches in order (None when the file cannot be held against eviction: the caller decodes instead)."""
        lk = self._lock(fcntl.LOCK_SH)
        if lk is None or not self.complete():
            if lk is not None:
                lk.close()
            return None
        index = json.loads(self.idx.read_text())['batches']; os.utime(self.idx)
        workers = max(1, ROW_READERS if workers is None else int(workers)); depth = depth or max(2, PREFETCH)

        def load(ent):
            fd = os.open(self.bin, os.O_RDONLY); out = {}
            try:
                for f, spec in ent['fields'].items():
                    if spec is None:
                        out[f] = None; continue
                    off, dt, shape = spec; a = np.empty(shape, np.dtype(dt)); mv = memoryview(a).cast('B'); got = 0
                    while got < len(mv):
                        k = os.preadv(fd, [mv[got:]], off + got); require(k > 0, f'short read of the batch file {self.bin}'); got += k
                    out[f] = a
            finally:
                os.close(fd)
            return SC.ViewBatch(dim=ent['dim'], **out)

        def gen():
            try:
                yield from _ordered(load, index, workers, depth)
            finally:
                lk.close()
        return gen()


_FLAT = []


def _warm_rows(source):
    """Rows of each batch flat_part_batches will yield for this source (sorted global_index, part cuts, batch size), or None
    for a source not read from the flat archive."""
    name = str(getattr(source, 'name', '')); bv = (getattr(source, 'info', None) or {}).get('batch_views')
    if WARM_LEAD <= 0 or not bv or (name.split(':')[0] in A.SUBSET_STREAMS and ':context:' not in name):
        return None
    if not _FLAT:
        _FLAT.append(A.open_flat(check_pointers=False))
    flat = _FLAT[0]; rows = np.sort(source.views['global_index'].to_numpy(np.int64))
    if not len(rows) or rows[0] < 0 or rows[-1] >= flat.n_rows:
        return None
    part = flat.part_of(rows); cut = np.flatnonzero(part[1:] != part[:-1]) + 1
    return flat, [rows[v0:min(int(e), v0 + int(bv))] for s, e in zip(np.r_[0, cut], np.r_[cut, len(rows)]) for v0 in range(int(s), int(e), int(bv))]


def warmed(make, source, lead=None):
    """make() unchanged, with kernel read-ahead hints for the archive ranges of the next `lead` batches (module docstring)."""
    lead = WARM_LEAD if lead is None else int(lead); plan = _warm_rows(source) if lead > 0 else None
    if plan is None:
        return make
    flat, chunks = plan

    def gen():
        sem = threading.Semaphore(lead); stop = threading.Event(); root = flat.root
        fds = {k: os.open(root / f, os.O_RDONLY) for k, f in (('ip', 'indptr.npy'), ('l2', 'token_l2.npy'),
                                                               ('ix', 'indices_uint16.mmap'), ('va', 'values_uint16.mmap'))}
        hip, hl2 = int(flat.indptr.offset), int(flat.token_l2.offset); cells = A.CELLS

        def hint():
            try:
                for rows in chunks:
                    sem.acquire()
                    if stop.is_set():
                        return
                    for k0, k1 in flat._spans(rows):
                        t0, t1 = cells * int(rows[k0]), cells * (int(rows[k1 - 1]) + 1)
                        lo, hi = np.frombuffer(os.pread(fds['ip'], 8, hip + 8 * t0) + os.pread(fds['ip'], 8, hip + 8 * t1), np.int64)
                        for k, off, ln in (('ip', hip + 8 * t0, 8 * (t1 - t0 + 1)), ('l2', hl2 + 4 * t0, 4 * (t1 - t0)),
                                           ('ix', 2 * int(lo), 2 * int(hi - lo)), ('va', 2 * int(lo), 2 * int(hi - lo))):
                            os.posix_fadvise(fds[k], off, ln, os.POSIX_FADV_WILLNEED)
            except Exception:          # a hint never fails a pass
                return

        t = threading.Thread(target=hint, name='local_fast-warm', daemon=True); t.start()
        try:
            for b in make():
                sem.release()
                yield b
        finally:
            stop.set(); sem.release(); t.join()
            for fd in fds.values():
                os.close(fd)
    return gen


def prefetched(source, depth=None):
    """`source` with its batches decoded ahead (_prefetch) and, from its second pass on, read back from its decoded-batch file
    (BatchCache); name, views, info, batches and batch order unchanged."""
    depth = PREFETCH if depth is None else int(depth)
    if depth <= 0 or getattr(source, 'host', None) is not None or getattr(source, 'prefetch_depth', 0) or not hasattr(source, 'make'):
        return source
    make = warmed(source.make, source); bc = BatchCache(source)

    def batches():
        if bc.complete():
            stored = bc.read()
            if stored is not None:
                return stored
        return _prefetch((lambda: bc.tee(make)) if bc.ok else make, depth)
    out = replace(source, make=batches); out.prefetch_depth = depth
    return out


# ============================================================================================================ LOBPCG
def _rr(X, AX):
    T = X.T @ AX; T = (T + T.T) / 2
    ev, U = torch.linalg.eigh(T); ev = ev.flip(0); U = U.flip(1)
    return X @ U, AX @ U, ev


def _ratio(X, AX, ev, r):
    res = torch.linalg.vector_norm(AX[:, :r] - X[:, :r] * ev[:r], dim=0)
    return res / torch.clamp(torch.linalg.vector_norm(AX[:, :r], dim=0), min=torch.finfo(torch.float64).tiny)


def lobpcg(op, W, X, r, tol, max_passes, AX=None, P=None, AP=None, passes=0, on_pass=None):
    """Leading eigenpairs of the symmetric PSD operator op (= P_perp A P_perp) from the orthonormal block X in the range of
    P_perp; one operator application per pass. Returns X, AX, ev, passes, converged, trace (the stage's ratio per pass)."""
    trace = []
    if AX is None:
        AX = op(X); passes += 1
    X, AX, ev = _rr(X, AX); ratio = _ratio(X, AX, ev, r); trace.append(float(ratio.max()))
    if on_pass is not None:
        on_pass(X, AX, P, AP, ev, passes, trace)
    while float(ratio.max()) > tol and passes < max_passes:
        R = L.project_out(W, AX - X * ev)
        for _ in range(2):
            R = R - X @ (X.T @ R)
            if P is not None:
                R = R - P @ (P.T @ R)
        Rq, Rr = torch.linalg.qr(R, mode='reduced'); d = torch.abs(torch.diagonal(Rr))
        R = Rq[:, d > 1e-12 * max(float(d.max()), 1e-300)]
        AR = op(R); passes += 1
        S = torch.cat([X, R] + ([P] if P is not None else []), 1)
        AS = torch.cat([AX, AR] + ([AP] if P is not None else []), 1)
        G = S.T @ S; T = S.T @ AS; T = (T + T.T) / 2
        Li = torch.linalg.inv(torch.linalg.cholesky(G))
        _, U = torch.linalg.eigh(Li @ T @ Li.T); U = (Li.T @ U).flip(1)
        w = X.shape[1]; Cx = U[:, :w]
        Xn = S @ Cx; AXn = AS @ Cx; Pn = S[:, w:] @ Cx[w:, :]; APn = AS[:, w:] @ Cx[w:, :]
        Xq, Xr = torch.linalg.qr(Xn, mode='reduced'); Xi = torch.linalg.inv(Xr); Xn = Xq; AXn = AXn @ Xi
        C0 = Xn.T @ Pn; Pn = Pn - Xn @ C0; APn = APn - AXn @ C0
        Pq, Pr = torch.linalg.qr(Pn, mode='reduced'); dd = torch.abs(torch.diagonal(Pr))
        if bool((dd > 1e-10 * max(float(dd.max()), 1e-300)).all()):
            Pi = torch.linalg.inv(Pr); P = Pn @ Pi; AP = APn @ Pi
        else:
            P = AP = None
        X, AX, ev = _rr(Xn, AXn); ratio = _ratio(X, AX, ev, r); trace.append(float(ratio.max()))
        if on_pass is not None:
            on_pass(X, AX, P, AP, ev, passes, trace)
    return X, AX, ev, passes, float(ratio.max()) <= tol, trace


# ============================================================================================================ Gram start
def gram_block(state, width, directory):
    """Leading eigenvectors of P_perp A P_perp from the stored fit-stream Gram (initial block of the global controls);
    cached in <directory>/global/gram_init.npz with the Gram, basis, means and code identities."""
    root = C.generation('mlaxes_20261002').out / 'moments'
    passes = {h: json.loads((root / h / 'capture' / 'pass.json').read_text()) for h in ('fitA', 'fitB')}
    ident = dict(grams={h: p['products']['gram']['sha256'] for h, p in passes.items()}, W=L._tensor_sha(state.W),
                 mean=L._tensor_sha(state.mu_c))
    d = Path(directory) / 'global'; d.mkdir(parents=True, exist_ok=True); cache = d / 'gram_init.npz'; meta = d / 'gram_init.json'
    if cache.exists() and meta.exists():
        rec = json.loads(meta.read_text())
        if rec['identity'] == ident and rec['width'] >= width:
            with np.load(cache) as z:
                return torch.as_tensor(z['vectors'][:, :width], device=state.device), rec
    began = time.time()
    free = torch.cuda.mem_get_info(state.device)[0] if state.device.type == 'cuda' else 0
    dev = state.device if free > (14 << 30) else torch.device('cpu')
    R = torch.from_numpy(np.array(np.load(root / 'fitA' / 'capture' / 'gram.npy', mmap_mode='r'), dtype=np.float64)).to(dev)
    Rb = np.load(root / 'fitB' / 'capture' / 'gram.npy', mmap_mode='r')
    for a in range(0, R.shape[0], 2048):
        R[a:a + 2048] += torch.from_numpy(np.asarray(Rb[a:a + 2048], dtype=np.float64)).to(dev)
    del Rb
    sums = {h: np.load(root / h / 'capture' / 'sums.npz') for h in ('fitA', 'fitB')}
    cs = torch.from_numpy(sums['fitA']['cell_sums'] + sums['fitB']['cell_sums']).to(dev)
    mass = torch.from_numpy(sums['fitA']['mass'] + sums['fitB']['mass']).to(dev)
    P_total = float(passes['fitA']['counts']['n_captures'] + passes['fitB']['counts']['n_captures'])
    m = state.mu_c.detach().to(dev, torch.float64)
    R -= cs.T @ m; R -= m.T @ cs; R += (m.T * mass) @ m; R /= P_total
    W = state.W.detach().to(dev, torch.float64)
    k = max(width, 96); g = torch.Generator(device=dev); g.manual_seed(0)
    X = torch.linalg.qr(L.project_out(W, torch.randn((W.shape[0], k), generator=g, device=dev, dtype=torch.float64)), mode='reduced')[0]
    X, _, ev, iterations, ok, trace = lobpcg(lambda Y: L.project_out(W, R @ L.project_out(W, Y)), W, X, width, 1e-10, 600)
    del R
    atomic_npz(cache, vectors=X.cpu().numpy(), eigenvalues=ev.cpu().numpy())
    rec = dict(identity=ident, width=k, iterations=iterations, converged_1e10=ok, max_relative_residual=trace[-1],
               seconds=time.time() - began, device=str(dev), engine=_engine(),
               operator="(R_fitA + R_fitB - sum_c (s_c m_c' + m_c s_c') + sum_c pi_c m_c m_c') / P, projected outside W; m_c = frozen state.mu_c")
    atomic_json(meta, rec)
    _log(f'Gram start for the global controls: {k} vectors, {iterations} in-memory iterations, residual {trace[-1]:.1e}, '
         f'{time.time() - began:.0f} s on {dev}')
    return X[:, :width].to(state.device), rec


# ============================================================================================================ content route
def fit_outside(source, state, rank, path, check_budget=lambda: None, tol=1e-6, max_passes=100, seed=0, directory=None, start=None):
    """local.fit_outside's estimand, identity, files and rule; block LOBPCG with per-pass resume (module docstring). start: an
    optional starting block (the Gram route's vectors when its data check failed)."""
    path = Path(path); meta = path.with_suffix('.json'); ck = path.with_suffix('.lobpcg.npz')
    identity = dict(views=source.views_sha(), rank=rank, seed=seed, tolerance=tol, code=sha(Path(L.__file__)),
                    W=M.tensor_sha(state.W) if hasattr(M, 'tensor_sha') else L._tensor_sha(state.W),
                    mean=L._tensor_sha(state.mu_c))

    def cached():
        if path.exists() and meta.exists():
            record = json.loads(meta.read_text())
            if record['identity'] == identity and record.get('converged'):
                with np.load(path) as a:
                    return torch.as_tensor(a['vectors'], device=state.device), record
        return None

    hit = cached()
    if hit is not None:
        return hit
    if not claim(path, lambda: cached() is not None):
        hit = cached(); require(hit is not None, f'claimant finished {path} without a converged matching record'); return hit
    try:
        hit = cached()
        if hit is not None:
            return hit
        dimension = state.W.shape[0] - state.H
        require(0 < rank <= dimension, 'Local residual rank exceeds the actual outside-W space')
        width = min(dimension, rank + OVERSAMPLE)
        engine = _engine(solver='block LOBPCG, no preconditioner', block_width=width,
                         batch_views=(getattr(source, 'info', None) or {}).get('batch_views'),
                         criterion='stage rule: max_j ||A v_j - theta_j v_j|| / ||A v_j|| <= tolerance over j < rank')
        X = AX = P = AP = None; passes = 0; prior = []; init = 'random block (stage seed)'
        if ck.exists():
            with np.load(ck, allow_pickle=False) as z:
                if str(z['identity']) == json.dumps(identity, sort_keys=True) and int(z['width']) == width:
                    dev = state.device
                    X = torch.as_tensor(z['X'], device=dev); AX = torch.as_tensor(z['AX'], device=dev)
                    if z['P'].size:
                        P = torch.as_tensor(z['P'], device=dev); AP = torch.as_tensor(z['AP'], device=dev)
                    passes = int(z['passes']); prior = json.loads(str(z['trace'])); init = f'resumed after pass {passes}'
        if X is None and start is not None:
            g = torch.Generator(device=state.device); g.manual_seed(seed)
            extra = torch.randn((state.W.shape[0], max(0, width - start.shape[1])), generator=g, device=state.device, dtype=torch.float64)
            X = torch.linalg.qr(L.project_out(state.W, torch.cat([start.to(state.device, torch.float64), extra], 1)[:, :width]),
                                mode='reduced')[0]
            init = 'Gram-route vectors (data check failed)'
        if X is None:
            if getattr(source, 'name', None) == 'fit' and directory is not None:
                X0, grec = gram_block(state, width, directory)
                X = torch.linalg.qr(L.project_out(state.W, X0), mode='reduced')[0]
                init = dict(kind='fit-stream Gram eigenvectors', record=str(Path(directory) / 'global' / 'gram_init.json'),
                            in_memory_residual=grec.get('max_relative_residual'))
            else:
                g = torch.Generator(device=state.device); g.manual_seed(seed)
                X = torch.linalg.qr(L.project_out(state.W, torch.randn((state.W.shape[0], width), generator=g, device=state.device,
                                                                        dtype=torch.float64)), mode='reduced')[0]
        engine['initialisation'] = init

        ahead = prefetched(source)

        def op(Y):
            check_budget()
            return residual_operator(ahead, state, Y)

        def on_pass(Xc, AXc, Pc, APc, ev, p, tr):
            full = prior + tr
            record = dict(identity=identity, converged=bool(full[-1] <= tol),
                          trace=[dict(pass_number=i + 1, max_relative_residual=v) for i, v in enumerate(full)],
                          eigenvalues=ev[:rank].cpu().tolist(), numerical_max_passes=max_passes, numerical_oversample=width - rank,
                          centering='global training cell means only; no context mean', fit_weight='equal context capture mass',
                          numerical_engine=engine)
            atomic_npz(path, vectors=Xc[:, :rank].cpu().numpy(), eigenvalues=ev[:rank].cpu().numpy())
            atomic_json(meta, record)
            if not record['converged']:
                empty = np.zeros((0, 0))
                atomic_npz(ck, X=Xc.cpu().numpy(), AX=AXc.cpu().numpy(), P=Pc.cpu().numpy() if Pc is not None else empty,
                           AP=APc.cpu().numpy() if APc is not None else empty, passes=np.int64(p), width=np.int64(width),
                           trace=np.array(json.dumps(full)), identity=np.array(json.dumps(identity, sort_keys=True)))

        X, AX, ev, passes, ok, tr = lobpcg(op, state.W, X, rank, tol, max_passes, AX=AX, P=P, AP=AP, passes=passes, on_pass=on_pass)
        record = json.loads(meta.read_text())
        if ok and ck.exists():
            ck.unlink()
        return X[:, :rank].contiguous(), record
    finally:
        release(path)


# ============================================================================================================ content route: Gram route
_GRAMS = {}   # key -> dict(G = host float64 (D, D), eig = dict(V, ev, k) or None, how); insertion order = least recently used first


def _gram_key(source, state, glob):
    if glob:
        return 'global-' + L._tensor_sha(state.W)[:12] + L._tensor_sha(state.mu_c)[:12]
    h = hashlib.sha256(); v = source.views; h.update(source.views_sha().encode())
    if 'omega' in v.columns:
        h.update(np.ascontiguousarray(v['omega'].to_numpy(np.float64)).tobytes())
    h.update((L._tensor_sha(state.W) + L._tensor_sha(state.mu_c)).encode())
    return h.hexdigest()[:32]


def _centre_(G, cs, mass, m, block=2048):
    """G -= cs' m + m' cs - m' diag(mass) m, a block of rows at a time (no D x D temporary)."""
    mm = m.T * mass
    for a in range(0, G.shape[0], block):
        b = min(G.shape[0], a + block)
        G[a:b] -= cs[:, a:b].T @ m + m[:, a:b].T @ cs - mm[a:b] @ m


def _global_gram(state):
    """The fit stream's G from the stored moments (as gram_block): (R_fitA + R_fitB) centred, / P; host float64."""
    root = C.generation('mlaxes_20261002').out / 'moments'
    passes = {h: json.loads((root / h / 'capture' / 'pass.json').read_text()) for h in ('fitA', 'fitB')}
    G = torch.from_numpy(np.array(np.load(root / 'fitA' / 'capture' / 'gram.npy', mmap_mode='r'), dtype=np.float64))
    Rb = np.load(root / 'fitB' / 'capture' / 'gram.npy', mmap_mode='r')
    for a in range(0, G.shape[0], 2048):
        G[a:a + 2048] += torch.from_numpy(np.asarray(Rb[a:a + 2048], dtype=np.float64))
    del Rb
    sums = {h: np.load(root / h / 'capture' / 'sums.npz') for h in ('fitA', 'fitB')}
    cs = torch.from_numpy(sums['fitA']['cell_sums'] + sums['fitB']['cell_sums'])
    mass = torch.from_numpy(sums['fitA']['mass'] + sums['fitB']['mass'])
    _centre_(G, cs, mass, state.mu_c.detach().cpu().to(torch.float64))
    G /= float(passes['fitA']['counts']['n_captures'] + passes['fitB']['counts']['n_captures'])
    return G, dict(kind='stored fit-stream moments', grams={h: p['products']['gram']['sha256'] for h, p in passes.items()})


def gram_add(G, cs, mass, b, max_entries=1 << 25):
    """Add one ViewBatch to the source Gram: G += sum_t w_t x_t x_t' (every ordered entry pair of a token, so G is the full
    symmetric matrix), cs[c] += sum_t w_t x_t and mass[c] += sum_t w_t for the token's cell c; w_t = omega_i / n_i. Tokens are
    grouped by entry count and their outer products scattered by index_add_ (no repeat_interleave: on the 5090 it returned
    out-of-range token indices twice on 2026-10-11, inside sparse_atom_full_gram.accumulate)."""
    D = G.shape[0]; dev = G.device
    ptr = np.asarray(b.indptr, np.int64); T = len(ptr) - 1
    if T <= 0:
        return
    cnt = np.diff(ptr); nnz = int(ptr[-1])
    require(ptr[0] == 0 and np.all(cnt >= 0), 'ViewBatch.indptr malformed')
    idx = np.asarray(b.idx, np.int64)[:nnz]
    require(nnz == 0 or (int(idx.min()) >= 0 and int(idx.max()) < D), f'atom index outside [0, {D})')
    w = (np.asarray(b.omega, np.float64) / np.asarray(b.n_cells, np.float64))[np.asarray(b.tok_view, np.int64)]
    cell = np.asarray(b.tok_cell, np.int64)
    tok = np.repeat(np.arange(T), cnt)
    val = np.asarray(b.val, np.float64)[:nnz]
    np.add.at(mass, cell, w)
    key = torch.from_numpy(cell[tok] * D + idx).to(dev)
    cs.view(-1).index_add_(0, key, torch.from_numpy(val * w[tok]).to(dev))
    g = val * np.sqrt(w[tok])
    Gf = G.view(-1)
    for n in np.unique(cnt):
        n = int(n)
        if n == 0:
            continue
        sel = np.flatnonzero(cnt == n)
        step = max(1, max_entries // (n * n))
        for a in range(0, len(sel), step):
            rows = ptr[sel[a:a + step]][:, None] + np.arange(n)[None, :]
            I = torch.from_numpy(idx[rows]).to(dev); V = torch.from_numpy(g[rows]).to(dev)
            Gf.index_add_(0, (I[:, :, None] * D + I[:, None, :]).reshape(-1), (V[:, :, None] * V[:, None, :]).reshape(-1))


@contextlib.contextmanager
def _cache_lock(path, exclusive=True, blocking=True):
    """Persistent per-key flock. All readers, publishers and evictors use the same inode; never unlink lock files."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'a+b') as handle:
        mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        try:
            fcntl.flock(handle, mode | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _cache_publish(path, write):
    """Publish a complete cache file atomically under its caller's key lock; clean up a failed private temporary."""
    path = Path(path)
    fd, tmp = tempfile.mkstemp(prefix=path.name + '.tmp-', suffix=path.suffix, dir=path.parent)
    os.close(fd)
    try:
        write(tmp)
        with open(tmp, 'rb') as handle:
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def _gram_files(key):
    return GRAM_DIR / f'{key}.G.npy', GRAM_DIR / f'{key}.V.npy', GRAM_DIR / f'{key}.ev.npy', GRAM_DIR / f'{key}.json'


def _gram_room(need):
    """Drop least recently used unlocked Gram entries until cap/reserve admit `need` bytes.
    _gram_keep holds publication.lock across admission and publication, so concurrent writers cannot overbook the cap.
    Include orphan arrays from an interrupted publication; no reader accepts them without the committed metadata.
    """
    GRAM_DIR.mkdir(parents=True, exist_ok=True)
    keys = {p.name[:-len(suffix)] for suffix in ('.json', '.G.npy', '.V.npy', '.ev.npy') for p in GRAM_DIR.glob('*' + suffix)}
    size = lambda k: sum(f.stat().st_size for f in _gram_files(k)[:3] if f.exists())
    def touched(key):
        paths = [p for p in _gram_files(key) if p.exists()]
        return max((p.stat().st_mtime for p in paths), default=0)
    used = sum(size(key) for key in keys)
    for key in sorted(keys, key=touched):
        if used + need <= GRAM_DISK_CAP and shutil.disk_usage(GRAM_DIR).free - need >= GRAM_DISK_RESERVE:
            break
        if key in _GRAMS:
            continue
        with _cache_lock(GRAM_DIR / (key + '.lock'), blocking=False) as owned:
            if not owned:
                continue
            used -= size(key)
            files = _gram_files(key)
            files[3].unlink(missing_ok=True)       # invalidate the entry before removing any array
            for f in files[:3]:
                f.unlink(missing_ok=True)
    return used + need <= GRAM_DISK_CAP and shutil.disk_usage(GRAM_DIR).free - need >= GRAM_DISK_RESERVE


def _gram_keep(key, entry):
    """Publish one complete Gram/spectrum entry. Metadata is the commit marker; an interrupted write is only a cache miss."""
    if GRAM_DISK_CAP <= 0:
        return
    GRAM_DIR.mkdir(parents=True, exist_ok=True)
    with _cache_lock(GRAM_DIR / 'publication.lock'):
        with _cache_lock(GRAM_DIR / (key + '.lock')):
            G, Vp, evp, meta = _gram_files(key)
            arrays = []
            if entry['G'] is not None and not entry['global'] and not G.exists():
                arrays.append((G, entry['G']))
            eig = entry['eig']
            if eig is not None:
                arrays += [(Vp, eig['V']), (evp, eig['ev'])]
            if not arrays or not _gram_room(sum(int(a.numel()) * 8 for _, a in arrays)):
                return
            old = json.loads(meta.read_text()) if meta.exists() else {}
            meta.unlink(missing_ok=True)          # readers cannot accept a partly replaced multi-file entry after a crash
            for path, a in arrays:
                _cache_publish(path, lambda tmp, a=a: np.save(tmp, a.numpy()))
            atomic_json(meta, dict(key=key, how=entry['how'], global_source=entry['global'], has_gram=G.exists() or bool(old.get('has_gram')),
                                   eig=None if eig is None else dict(k=eig['k'], how=eig['how']), engine=_engine()))


def _gram_load(key, glob, state):
    """Read a coherent committed Gram/spectrum entry while publication and eviction are excluded."""
    if GRAM_DISK_CAP <= 0:
        return None
    with _cache_lock(GRAM_DIR / (key + '.lock'), exclusive=False):
        G, Vp, evp, meta = _gram_files(key)
        if not meta.exists():
            return None
        rec = json.loads(meta.read_text()); os.utime(meta)
        eig = None
        if rec.get('eig') and Vp.exists() and evp.exists():
            eig = dict(V=torch.from_numpy(np.load(Vp)), ev=torch.from_numpy(np.load(evp)), k=int(rec['eig']['k']), how=rec['eig']['how'])
        if glob:
            g, _ = _global_gram(state)
        else:
            g = torch.from_numpy(np.load(G)) if G.exists() else None
        if g is None and eig is None:
            return None
        _log(f'Gram {key[:12]} reloaded from {GRAM_DIR} (Gram {g is not None}, spectrum k {eig["k"] if eig else 0})')
        return {'G': g, 'eig': eig, 'how': dict(rec['how'], reloaded=True), 'global': bool(glob)}


def source_gram(source, state, glob=False):
    """Host G of a source (module docstring), cached in memory (GRAM_KEEP sources, least recently used dropped) and on disk."""
    key = _gram_key(source, state, glob)
    if key in _GRAMS:
        _GRAMS[key] = _GRAMS.pop(key); return _GRAMS[key]
    while len(_GRAMS) >= max(1, GRAM_KEEP):
        _GRAMS.pop(next(iter(_GRAMS)))
    kept = _gram_load(key, glob, state)
    if kept is not None:
        _GRAMS[key] = kept; return kept
    began = time.time()
    if glob:
        G, how = _global_gram(state)
    else:
        D = int(state.W.shape[0]); dev = state.device
        if dev.type == 'cuda':
            torch.cuda.empty_cache()
        free = torch.cuda.mem_get_info(dev)[0] if dev.type == 'cuda' else 0
        on = dev if free > D * D * 8 + (3 << 30) else torch.device('cpu')
        Gd = torch.zeros((D, D), dtype=torch.float64, device=on); cs = torch.zeros((M.CELLS, D), dtype=torch.float64, device=on)
        mass = np.zeros(M.CELLS); views = tokens = 0
        for b in prefetched(source).batches():
            gram_add(Gd, cs, mass, b); views += len(b.rows); tokens += len(b.tok_view)
        G = Gd.cpu() if on.type == 'cuda' else Gd; cs = cs.cpu(); del Gd
        if dev.type == 'cuda':
            torch.cuda.empty_cache()
        _centre_(G, cs, torch.from_numpy(mass), state.mu_c.detach().cpu().to(torch.float64))
        how = dict(kind='source accumulation (full outer products per token, index_add_ on ' + on.type + ')',
                   counts=dict(n_views=views, n_tokens=tokens))
    entry = {'G': G, 'eig': None, 'how': dict(how, seconds=time.time() - began), 'global': bool(glob)}; _GRAMS[key] = entry
    _gram_keep(key, entry)
    _log(f'Gram of {getattr(source, "name", "?")}: {how["kind"]}, {time.time() - began:.0f} s')
    return entry


def gram_apply(G, W, Y, block=4096):
    """P_perp G P_perp Y with G in host memory, streamed to Y's device a block of rows at a time."""
    Yp = L.project_out(W, Y); out = torch.empty_like(Yp)
    for a in range(0, G.shape[0], block):
        out[a:a + block] = G[a:a + block].to(Yp.device) @ Yp
    return L.project_out(W, out)


def _reduced_evd_headroom():
    """Conservative process/host headroom for one 30,720-dimensional CPU dsyevd."""
    available = int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines()
                         if x.startswith('MemAvailable:'))) * 1024
    try:
        relative = next(x.split('::', 1)[1] for x in Path('/proc/self/cgroup').read_text().splitlines()
                        if x.startswith('0::'))
        cg = Path('/sys/fs/cgroup') / relative.lstrip('/')
        limit = (cg / 'memory.max').read_text().strip()
        if limit != 'max':
            current = int((cg / 'memory.current').read_text())
            stats = dict(line.split() for line in (cg / 'memory.stat').read_text().splitlines())
            inactive_file = int(stats.get('inactive_file', '0'))
            available = min(available, int(limit) - current + inactive_file)
    except (OSError, ValueError, StopIteration):
        pass
    return available


def _reduced_evd(G, W, keep, tol):
    """Top complement eigenpairs of exactly P_perp G P_perp, with no dense 32768-square projector.

    Q from QR(W) spans W in its first H columns. Apply Q^T G Q by Householder reflectors,
    solve its (D-H)-square lower-right block with dsyevd, then lift N Z by the same reflectors.
    This only changes the numerical solver; the registered full-data acceptance remains in
    fit_outside_gram. All cached columns are independently checked against the original Gram.
    """
    import gc
    from scipy import linalg as sl
    D = int(G.shape[0]); H = int(W.shape[1]); n = D - H
    require(0 < keep <= n and G.shape == (D, D), 'reduced EVD shape/rank')
    lwork, _, info = sl.lapack.dsyevd_lwork(n, compute_v=1, lower=1)
    min_lwork = 1 + 6 * n + 2 * n * n
    require(info == 0 and min_lwork <= int(lwork) <= np.iinfo(np.int32).max,
            'reduced dsyevd LP64 workspace unavailable')
    # At the EVD peak: S and Z each n²*8; workspace lwork*8; reflectors D*H*8.
    # G and W are already resident in this process, and A is deleted before EVD.
    extra = int((2 * n * n + int(lwork) + D * H) * 8 + (4 << 30))
    require(_reduced_evd_headroom() >= extra,
            f'reduced EVD requires {extra / 2**30:.1f} GiB additional headroom; retry after memory frees')

    def symmetric_in_place(A, block=512):
        for i in range(0, len(A), block):
            for j in range(i, len(A), block):
                x = (A[i:i + block, j:j + block] + A[j:j + block, i:i + block].T) * 0.5
                A[i:i + block, j:j + block] = x
                if i != j:
                    A[j:j + block, i:i + block] = x.T

    def apply_q(raw, tau, A, side, trans):
        _, work, status = sl.lapack.dormqr(side, trans, raw, tau, A, -1, overwrite_c=True)
        require(status == 0, 'dormqr workspace query failed')
        out, _, status = sl.lapack.dormqr(side, trans, raw, tau, A, int(work[0]), overwrite_c=True)
        require(status == 0 and np.shares_memory(out, A), 'dormqr failed or copied its input')
        return out

    Wc = np.array(W.detach().cpu().numpy(), dtype=np.float64, order='F')
    require(float(np.max(np.abs(Wc.T @ Wc - np.eye(H)))) <= 1e-10, 'frozen W is not orthonormal')
    raw, tau, _, info = sl.lapack.dgeqrf(Wc, overwrite_a=True)
    require(info == 0, 'Householder QR failed')
    del Wc
    A = np.array(G.detach().cpu().numpy(), dtype=np.float64, order='F', copy=True)
    symmetric_in_place(A)
    A = apply_q(raw, tau, A, 'L', 'T')
    A = apply_q(raw, tau, A, 'R', 'N')
    S = np.array(A[H:, H:], dtype=np.float64, order='F', copy=True)
    del A; gc.collect()
    symmetric_in_place(S)
    values, Z = sl.eigh(S, driver='evd', overwrite_a=True, check_finite=False)
    require(np.shares_memory(S, Z), 'dsyevd unexpectedly copied the reduced matrix')
    del S
    ev = np.ascontiguousarray(values[-keep:][::-1]); del values
    V = np.zeros((D, keep), dtype=np.float64, order='F')
    V[H:] = Z[:, -keep:][:, ::-1]
    del Z; gc.collect()
    V = apply_q(raw, tau, V, 'L', 'N'); del raw, tau
    MO.canonical_signs(V)

    # Check every cached column, not just the current ladder rank. A defective tail must not
    # survive in the reusable spectrum. Work in small GPU blocks; the final data check below
    # remains the stage's registered acceptance and is not replaced by this Gram check.
    Vt = torch.from_numpy(V)
    val = torch.from_numpy(ev)
    worst = worst_w = worst_orth = 0.0
    for j in range(0, keep, 128):
        b = min(128, keep - j)
        v = Vt[:, j:j + b].to(W.device)
        av = gram_apply(G, W, v)
        ratio = torch.linalg.vector_norm(av - v * val[j:j + b].to(W.device), dim=0) / torch.clamp(
            torch.linalg.vector_norm(av, dim=0), min=torch.finfo(torch.float64).tiny)
        worst = max(worst, float(ratio.max()))
        w = W.T @ v
        worst_w = max(worst_w, float(w.abs().max()))
        # Read the full cached V from host in bounded column panels for orthogonality.
        for i in range(0, keep, 512):
            u = Vt[:, i:i + 512].to(W.device)
            cross = u.T @ v
            lo = max(i, j); hi = min(i + u.shape[1], j + b)
            if hi > lo:
                ix = torch.arange(lo, hi, device=W.device)
                cross[ix - i, ix - j] -= 1
            worst_orth = max(worst_orth, float(cross.abs().max()))
            del u, cross
        del v, av, ratio, w
    require(worst <= tol and worst_w <= 1e-10 and worst_orth <= 1e-10,
            f'reduced EVD cached vectors failed Gram checks: residual={worst:.3g}, W={worst_w:.3g}, orth={worst_orth:.3g}')
    return Vt, val, dict(method='Householder complement dsyevd (float64)', k=keep,
                         max_gram_relative_residual=worst, max_W_overlap=worst_w,
                         orthonormality=worst_orth, reduced_dimension=n, lp64_workspace_doubles=int(lwork))


def gram_eigs(entry, W, rank, seed=0):
    """Leading eigenpairs of P_perp G P_perp up to at least `rank`, nested and extended as needed (cached in the entry)."""
    have = entry['eig']
    if have is not None and have['k'] >= rank:
        # A pre-change EVR spectrum has only an orthogonality report; its far tail was
        # not all-column residual checked. Keep lower-rank use under the unchanged
        # final data test, but regenerate it on the first high-rank request.
        old_evr = 'evr' in str(have.get('how', {}).get('method', '')).lower()
        if rank > GRAM_EIGH_RANK and old_evr:
            require(entry['G'] is not None, 'old EVR spectrum has no saved Gram to regenerate')
            entry['eig'] = have = None
        else:
            return have
    dev = W.device; D = int(W.shape[0]); dim = D - int(W.shape[1])
    k = min(dim, max(rank, 2 * have['k'] if have is not None else rank))
    began = time.time()
    if k > GRAM_EIGH_RANK:
        require(entry['G'] is not None, 'high-rank Gram missing; regenerate this cache entry')
        # Only the current Gram is needed for this solve. Drop prior in-memory cache
        # entries before the bounded memory admission; their on-disk cache persists.
        # This process runs one context fit at a time. If some other live reference
        # retains an array, the headroom guard below still refuses safely.
        import gc
        for stale_key in tuple(_GRAMS):
            if _GRAMS[stale_key] is not entry:
                del _GRAMS[stale_key]
        gc.collect()
        # The registered rank ladder doubles. Keep the largest power of two <= dim once;
        # no ladder rung above it is reachable. Requested non-ladder ranks remain supported.
        k = min(dim, max(rank, 1 << (dim.bit_length() - 1)))
        # One host-level heavy solve at a time across the coordinator and worker.
        with _cache_lock(GRAM_DIR / 'reduced_evd_memory.lock'):
            V, ev, how = _reduced_evd(entry['G'], W, k, tol=1e-6)
        if not entry.get('global'):
            entry['G'] = None   # unchanged: final fit still checks every vector against the data operator
    else:
        op = lambda Y: gram_apply(entry['G'], W, Y)
        g = torch.Generator(device=dev); g.manual_seed(seed)
        width = min(dim, k + OVERSAMPLE)
        X = torch.randn((D, width), generator=g, device=dev, dtype=torch.float64)
        if have is not None:
            X[:, :have['k']] = have['V'].to(dev)
        X = torch.linalg.qr(L.project_out(W, X), mode='reduced')[0]
        X, _, ev, it, ok, tr = lobpcg(op, W, X, k, 1e-10, 3000)
        V = X[:, :k].cpu(); ev = ev[:k].cpu()
        how = dict(method='block LOBPCG on the Gram operator', k=k, width=width, iterations=it, converged_1e10=bool(ok),
                   max_relative_residual=tr[-1])
    entry['eig'] = dict(V=V, ev=ev, k=k, how=dict(how, seconds=time.time() - began))
    _log(f'Gram eigenpairs: {how["method"]}, k {k}, {time.time() - began:.0f} s')
    key = next((kk for kk, e in _GRAMS.items() if e is entry), None)
    if key is not None:
        _gram_keep(key, entry)
    return entry['eig']


def fit_outside_gram(source, state, rank, path, check_budget=lambda: None, tol=1e-6, max_passes=100, seed=0, directory=None):
    """local.fit_outside's estimand, identity, files and acceptance rule by the Gram route (module docstring). Returns None
    when the Gram vectors fail the data check (the caller then runs the data-pass LOBPCG from them)."""
    path = Path(path); meta = path.with_suffix('.json')
    identity = dict(views=source.views_sha(), rank=rank, seed=seed, tolerance=tol, code=sha(Path(L.__file__)),
                    W=M.tensor_sha(state.W) if hasattr(M, 'tensor_sha') else L._tensor_sha(state.W),
                    mean=L._tensor_sha(state.mu_c))

    def cached():
        if path.exists() and meta.exists():
            record = json.loads(meta.read_text())
            if record['identity'] == identity and record.get('converged'):
                with np.load(path) as a:
                    return torch.as_tensor(a['vectors']), record              # host memory (high ranks)
        return None

    hit = cached()
    if hit is not None:
        return hit
    if not claim(path, lambda: cached() is not None):
        hit = cached(); require(hit is not None, f'claimant finished {path} without a converged matching record'); return hit
    try:
        hit = cached()
        if hit is not None:
            return hit
        dimension = state.W.shape[0] - state.H
        require(0 < rank <= dimension, 'Local residual rank exceeds the actual outside-W space')
        glob = getattr(source, 'name', None) == 'fit' and directory is not None
        entry = source_gram(source, state, glob); check_budget()
        eig = gram_eigs(entry, state.W, rank, seed)
        Wc = state.W.detach().cpu().to(torch.float64)
        q = torch.linalg.qr(L.project_out(Wc, eig['V'][:, :rank].to(torch.float64)), mode='reduced')[0]   # host
        on_gram = glob and rank > GLOBAL_DATA_CHECK_RANK and entry['G'] is not None
        aq = torch.empty_like(q)
        for j in range(0, rank, max(1, COLUMN_BLOCK)):
            blk = q[:, j:j + COLUMN_BLOCK].to(state.device)
            aq[:, j:j + COLUMN_BLOCK] = (gram_apply(entry['G'], state.W, blk) if on_gram else
                                         residual_operator(prefetched(source), state, blk)).cpu()
            del blk
        small = q.T @ aq; small = (small + small.T) / 2
        ev, U = torch.linalg.eigh(small); ev = ev.flip(0); U = U.flip(1)
        vectors = q @ U; av = aq @ U; del aq
        ratio = torch.linalg.vector_norm(av - vectors * ev, dim=0) / torch.clamp(torch.linalg.vector_norm(av, dim=0),
                                                                                min=torch.finfo(torch.float64).tiny)
        del av
        if not bool(torch.all(ratio <= tol)):
            _log(f'{path.name}: Gram-route vectors failed the data check (max ratio {float(ratio.max()):.2e}); data-pass LOBPCG from them')
            return None
        engine = _engine(solver='Gram route: eigenvectors of P_perp G P_perp in memory, accepted by one data iteration of the stage rule',
                         gram=entry['how'], eigenpairs=eig['how'],
                         criterion=('stage rule on the Gram operator (global control above rank %d; operator certified equal to the data '
                                    'operator to 2e-14)' % GLOBAL_DATA_CHECK_RANK) if on_gram else
                                   'stage rule on the data: max_j ||A v_j - theta_j v_j|| / ||A v_j|| <= tolerance')
        record = dict(identity=identity, converged=True, trace=[dict(pass_number=1, max_relative_residual=float(ratio.max()))],
                      eigenvalues=ev.cpu().tolist(), numerical_max_passes=max_passes, numerical_oversample=0,
                      centering='global training cell means only; no context mean', fit_weight='equal context capture mass',
                      numerical_engine=engine)
        atomic_npz(path, vectors=vectors.cpu().numpy(), eigenvalues=ev.cpu().numpy())
        atomic_json(meta, record)
        return vectors.contiguous(), record
    finally:
        release(path)


def fit_content(source, state, rank, path, check_budget=lambda: None, directory=None):
    """The content route's fit: data-pass LOBPCG below GRAM_MIN_RANK, the Gram route from there on (with its fallback)."""
    if GRAM_MIN_RANK <= 0 or rank < GRAM_MIN_RANK:
        return fit_outside(source, state, rank, path, check_budget, directory=directory)
    out = fit_outside_gram(source, state, rank, path, check_budget, directory=directory)
    if out is not None:
        return out
    entry = source_gram(source, state, getattr(source, 'name', None) == 'fit' and directory is not None)
    return fit_outside(source, state, rank, path, check_budget, directory=directory, start=entry['eig']['V'][:, :rank])


# ============================================================================================================ configuration route
_TABLES = {}


def tables(state):
    """model._tables(state, model.GEMM) once per (frozen) state object, plus mu_c W and B as (Q, 64 H)."""
    key = id(state)
    hit = _TABLES.get(key)
    if hit is not None and hit[0] is state:
        return hit[1]
    with torch.no_grad():
        t = M._tables(state, M.GEMM)
        t['muW'] = state.mu_c @ state.W
        if state.Q:
            t['Bt'] = state.B.permute(2, 0, 1).reshape(state.Q, M.CELLS * state.H).contiguous()
    _TABLES[key] = (state, t)
    return t


def global_theta(tb, state):
    """model.view_solve(tb, state) with the state's tables built once (same function, same arguments)."""
    tb = M.as_torch(tb, state.device)
    r = M._solve_views(tb, state, M.shrink_of('kappa', tb), None, tables(state), M.GEMM, need_a=True, route='auto')
    return torch.cat([r['a'], r['q']], 1)


def residual_operator(source, state, columns):
    """local.residual_operator (P_perp A_context[(x - mu_c)(x - mu_c)'] P_perp times columns) with both token products by
    sparse matrices: dots = X v by CSR x dense, and X' coef by a sparse (D, T) COO x dense product, instead of the gather and
    the chunked index_add. Same terms, other summation order (certified in tests and on real data)."""
    import warnings
    W = state.W; v = L.project_out(W, columns); out = torch.zeros_like(v); means = state.mu_c @ v
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for batch in source.batches():
            tb = M.as_torch(batch, state.device)
            X = torch.sparse_csr_tensor(tb.indptr, tb.idx, tb.val.to(torch.float64), size=(tb.T, W.shape[0]))
            dots = X @ v - means[tb.tok_cell]
            coef = dots * (tb.omega / tb.n_cells)[tb.tok_view, None]
            Xt = torch.sparse_coo_tensor(torch.stack([tb.idx.to(torch.int64), tb.nz_tok().to(torch.int64)]), tb.val.to(torch.float64),
                                         size=(W.shape[0], tb.T))
            out += torch.sparse.mm(Xt, coef)
            by_cell = torch.zeros((M.CELLS, v.shape[1]), dtype=torch.float64, device=state.device)
            by_cell.index_add_(0, tb.tok_cell, coef)
            out -= state.mu_c.T @ by_cell
    return L.project_out(W, out)


def token_projection(tb, W):
    """W^T x_t for every token, (T, H) float64: the products of model._tok_dots(tb, W, float64, cell=False) summed by a CSR
    (T, D) x dense (D, H) product (cuSPARSE on the card) instead of a gather + index_add; 3.4e-16 relative on real batches,
    24x faster (2026-10-10)."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        X = torch.sparse_csr_tensor(tb.indptr, tb.idx, tb.val.to(torch.float64), size=(tb.T, W.shape[0]))
        return X @ W


def residual_configuration(tb, state, theta):
    """local.residual_configuration(tb, state, theta) with W^T x_t from token_projection and B_c q_i from one (V, Q) x
    (Q, 64 H) product."""
    t = tables(state)
    y = token_projection(tb, state.W) - t['muW'][tb.tok_cell]
    a = theta[:, :state.H]; q = theta[:, state.H:]
    predicted = a[tb.tok_view]
    if state.Q:
        per = (q @ t['Bt']).view(tb.V, M.CELLS, state.H)
        predicted = predicted + per[tb.tok_view, tb.tok_cell]
    residual = y - predicted
    return M.TB(idx=torch.arange(state.H, device=tb.device).repeat(tb.T), val=residual.to(torch.float32).reshape(-1),
                tok_view=tb.tok_view, tok_cell=tb.tok_cell, indptr=torch.arange(tb.T + 1, device=tb.device) * state.H,
                omega=tb.omega, n_cells=tb.n_cells, bits=tb.bits, coords=tb.coords)


_THETA_PINNED = set()   # canonical global row-cache keys for this worker's frozen instrument; no filename heuristics


def _theta_cache_key(source, state, kind):
    # Keep the existing format/identity exactly: row files remain reusable across this scheduling change.
    bv = (getattr(source, 'info', None) or {}).get('batch_views')
    return hashlib.sha256(json.dumps(dict(views=source.views_sha(), batch=bv, kind=kind, W=L._tensor_sha(state.W), B=L._tensor_sha(state.B),
                                          mean=L._tensor_sha(state.mu_c), pen=str(vars(state.pen)), local=sha(Path(L.__file__))),
                                     sort_keys=True).encode()).hexdigest()[:32]


class ThetaCache:
    """Per-view rows of one source, in its batch order, computed once: kind 'theta' = model.view_solve (H + Q), kind 'rows' =
    [a, q, mean_E r] (H + Q + H; theta_plus). Small sources in RAM; large ones in a float64 file under THETA_DIR (one writer
    by flock; a process that cannot take the lock computes what is missing for itself)."""

    def __init__(self, source, state, kind='theta'):
        self.state, self.kind = state, kind; self.n = len(source.views)
        self.K = state.H + state.Q + (state.H if kind == 'rows' else 0)
        self.fn = global_theta if kind == 'theta' else theta_plus
        h = _theta_cache_key(source, state, kind)
        self.ram = self.n * self.K * 8 <= THETA_RAM
        self.rows = {}; self.done = None; self.writer = False
        if not self.ram:
            THETA_DIR.mkdir(parents=True, exist_ok=True)
            self.path = THETA_DIR / f'{h}.f64'; self.dpath = THETA_DIR / f'{h}.done.npy'
            self.lock = open(THETA_DIR / f'{h}.lock', 'w')
            try:
                fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB); self.writer = True
            except OSError:
                self.writer = False
            if self.writer and not self.path.exists():
                if not self._make_room(self.n * self.K * 8):
                    # Keep the costly canonical global rows. A new local cache is optional and must fit both cap and reserve.
                    _log(f'row cache for {self.n} views cannot fit the cap/reserve while retaining global rows on {THETA_DIR}; computing per pass')
                    fcntl.flock(self.lock, fcntl.LOCK_UN); self.writer = False
            if self.writer:
                self.mm = np.memmap(self.path, dtype=np.float64, mode='r+' if self.path.exists() else 'w+', shape=(self.n, self.K))
            elif self.path.exists():
                self.mm = np.memmap(self.path, dtype=np.float64, mode='r', shape=(self.n, self.K))
            else:
                self.mm = None
            self.done = np.load(self.dpath) if self.dpath.exists() else np.zeros(0, bool)
            os.utime(self.lock.name)

    def _make_room(self, need):
        if need > THETA_CAP:
            return False
        files = sorted(THETA_DIR.glob('*.f64'), key=lambda p: p.stat().st_atime)
        used = sum(p.stat().st_size for p in files)
        reclaimable = sum(p.stat().st_size for p in files if p.stem not in _THETA_PINNED)
        if used + need - reclaimable > THETA_CAP or shutil.disk_usage(THETA_DIR).free + reclaimable < need + THETA_RESERVE:
            return False
        for p in files:
            if used + need <= THETA_CAP and shutil.disk_usage(THETA_DIR).free - need >= THETA_RESERVE:
                break
            if p.stem in _THETA_PINNED:
                continue
            lk = open(p.with_suffix('.lock'), 'w')
            try:
                fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                lk.close(); continue
            used -= p.stat().st_size
            for q in (p, p.with_suffix('.done.npy')):
                try: q.unlink()
                except FileNotFoundError: pass
            lk.close()
        return used + need <= THETA_CAP and shutil.disk_usage(THETA_DIR).free - need >= THETA_RESERVE

    def cached(self, k):
        return (not self.ram) and self.mm is not None and self.done is not None and k < len(self.done) and bool(self.done[k])

    def read(self, offset, V):
        """Rows [offset, offset + V) of the file by pread: the bytes the memmap holds (one page cache)."""
        out = np.empty((V, self.K), np.float64); mv = memoryview(out).cast('B'); pos = offset * self.K * 8; got = 0
        fd = os.open(self.path, os.O_RDONLY)
        try:
            while got < len(mv):
                n = os.preadv(fd, [mv[got:]], pos + got)
                require(n > 0, f'short read of the row cache {self.path}')
                got += n
        finally:
            os.close(fd)
        return out

    def ahead(self, batches, workers=None):
        """(batch, rows or None) in batch order; the cached rows of the next batches are read by `workers` threads."""
        workers = ROW_READERS if workers is None else int(workers)
        if workers <= 0 or self.ram or self.mm is None:
            for b in batches:
                yield b, None
            return
        with ThreadPoolExecutor(workers, thread_name_prefix='local_fast-rows') as ex:
            pending = deque(); offset = 0
            for k, b in enumerate(batches):
                V = len(b.rows)
                pending.append((b, ex.submit(self.read, offset, V) if self.cached(k) else None)); offset += V
                if len(pending) > 2 * workers:
                    b0, f0 = pending.popleft(); yield b0, (None if f0 is None else f0.result())
            while pending:
                b0, f0 = pending.popleft(); yield b0, (None if f0 is None else f0.result())

    def get(self, k, offset, tb, pre=None):
        if pre is not None:
            require(pre.shape == (tb.V, self.K), 'row cache read-ahead shape')
            return torch.from_numpy(pre).to(tb.device)
        if self.ram:
            th = self.rows.get(k)
            if th is None:
                th = self.fn(tb, self.state); self.rows[k] = th.cpu()
                return th
            require(th.shape[0] == tb.V, 'row cache batch size changed')
            return th.to(tb.device)
        if self.done is not None and k < len(self.done) and self.done[k] and self.mm is not None:
            return torch.from_numpy(np.array(self.mm[offset:offset + tb.V])).to(tb.device)
        th = self.fn(tb, self.state)
        if self.writer:
            self.mm[offset:offset + tb.V] = th.cpu().numpy()
            if len(self.done) <= k:
                self.done = np.concatenate([self.done, np.zeros(k + 1 - len(self.done), bool)])
            self.done[k] = True
            if k % 64 == 0:
                self.flush()
        return th

    def flush(self):
        if not self.ram and self.writer:
            self.mm.flush(); np.save(str(self.dpath) + '.tmp.npy', self.done); os.replace(str(self.dpath) + '.tmp.npy', self.dpath)


def fit_configuration(source, global_state, rank, path, check_budget=lambda: None, seed=0, max_passes=30):
    """local.fit_configuration (same identity, files, initialisation, fixed arrays and passes) on residuals built from
    cached global view solves and the state's tables computed once (module docstring)."""
    path = Path(path); metadata = path.with_suffix('.json')
    identity = dict(views=source.views_sha(), rank=rank, seed=seed, code=sha(Path(L.__file__)),
                    global_W=L._tensor_sha(global_state.W), global_B=L._tensor_sha(global_state.B),
                    global_mean=L._tensor_sha(global_state.mu_c), penalties=vars(global_state.pen))

    def converged():
        if path.exists() and metadata.exists():
            rec = json.loads(metadata.read_text())
            return rec['identity'] == identity and rec.get('converged')
        return False

    if converged():
        return M.load_checkpoint(path, global_state.device)[0], json.loads(metadata.read_text())
    if not claim(path, converged):
        require(converged(), f'claimant finished {path} without a converged matching record')
        return M.load_checkpoint(path, global_state.device)[0], json.loads(metadata.read_text())
    try:
        if converged():
            return M.load_checkpoint(path, global_state.device)[0], json.loads(metadata.read_text())
        cache = ThetaCache(source, global_state)

        def batches():
            offset = 0
            for k, b in enumerate(source.batches()):
                check_budget()
                with torch.no_grad():
                    tb = M.as_torch(b, global_state.device)
                    theta = cache.get(k, offset, tb); offset += tb.V
                    yield residual_configuration(tb, global_state, theta)
            cache.flush()

        pi, _, _ = M.token_moments(batches, global_state.H, global_state.device)
        H = global_state.H; dev = global_state.device
        require(rank <= H * max(0, int((pi > 0).sum()) - 1), 'Insufficient observed positions for local configuration rank')
        state = M.State(torch.eye(H, dtype=torch.float64, device=dev), torch.zeros((64, H, 0), dtype=torch.float64, device=dev),
                        torch.zeros((64, H), dtype=torch.float64, device=dev), torch.zeros(H, dtype=torch.float64, device=dev), pi,
                        replace(global_state.pen, alpha=0., beta=0., lambda_f=0.))
        tracker = None; init = None
        engine = _engine(batch_views=(getattr(source, 'info', None) or {}).get('batch_views'),
                         global_solve='cached per source (RAM or THETA_DIR float64)', residual='B_c q_i by one (V,Q)x(Q,64H) product')
        if path.exists() and metadata.exists() and json.loads(metadata.read_text())['identity'] == identity:
            state, _, saved = M.load_checkpoint(path, dev)
            tracker = M.Convergence.from_state_dict(saved['tracker']) if 'tracker' in saved else None
            init = json.loads(metadata.read_text()).get('init')
        else:
            state, init = M.init_B(batches, state, 'kappa', rank, seed=seed)
            require(state.Q == rank, 'Local residual initialization rank deficient; no padded columns')

        def save(current, stats, progress, log):
            M.save_checkpoint(path, current, extra=dict(identity=identity, tracker=progress.state_dict()))
            atomic_json(metadata, dict(identity=identity, converged=progress.status == 'converged', status=progress.status,
                                       passes=len(progress.trace), init=init, trace=progress.trace, numerical_engine=engine))
        fixed = M.fixed_dense(batches, state.mu_c, lambda_a=state.pen.lambda_a)
        state, log, tracker = M.run_passes(batches, state, max_passes=max_passes, update_basis=False, tracker=tracker, on_pass=save,
                                           fixed=fixed)
        return state, json.loads(metadata.read_text())
    finally:
        release(path)


# ============================================================================================================ implicit configuration
# The local configuration model is fitted to residual tokens r_t = y_t - a_i - B^g_c q_i (y_t = W^T (x_t - mu_c), the frozen
# global solve theta_i = (a_i, q_i)) with the local state W_loc = I_H, mu_loc = 0 (local.fit_configuration). Every quantity
# model.PassAccumulator, model._residual_apply and model.token_moments take from those H-dimensional tokens is linear in r_t
# and is formed here from the original sparse tokens through per-cell tables W B_loc,c (D x Q_loc) or W Om_c (D x k), from
# the cached per-view rows (a_i, q_i, mean_E r_t) and from GEMMs over views: no token is expanded to H dimensions in a pass.
# The data-only arrays (S = sum w r r^T from model.fixed_dense on the materialised residuals, once per source; S_b from the
# pooled residual means) are cached per source. model.objective, update_B, stationarity, Convergence, constrain_fields and
# mask_mats are used unchanged; the pass, initialisation and loop functions below follow model.PassAccumulator.add,
# model._residual_apply, model.init_B and model.run_passes line by line with the implicit data.

def theta_plus(tb, state):
    """[a_i, q_i, mean_E r_t] per view: the global view solve (as model.view_solve) and the float64 pooled residual."""
    tb = M.as_torch(tb, state.device); t = tables(state)
    r = M._solve_views(tb, state, M.shrink_of('kappa', tb), None, t, M.GEMM, need_a=True, route='auto')
    a, q = r['a'], r['q']
    ybar = M.pooled(tb, state.D, M.F64) @ state.W - r['mn'] @ t['muW']          # mean_E W^T (x_t - mu_c), float64
    pbar = ybar - a - (r['Bq'] if state.Q else 0.0)
    return torch.cat([a, q, pbar], 1)


def local_tables(gstate, B):
    """Per-pass tables of the local field B (64, H, Q): W B_c (64, D, Q), mu_c . W B_c, K_cc' = B_c^T B_c', and the
    cross table B_c^T B^g_c (64, Q, Q_global)."""
    H, D, Q = gstate.H, gstate.D, B.shape[2]
    Bcat = B.permute(1, 0, 2).reshape(H, M.CELLS * Q)
    WB = (gstate.W @ Bcat).view(D, M.CELLS, Q).permute(1, 0, 2).contiguous()
    K = torch.einsum('chp,dhq->cdpq', B, B)
    return dict(Bcat=Bcat, WB=WB, muWB=torch.einsum('cd,cdq->cq', gstate.mu_c, WB), K=K,
                Kd=torch.diagonal(K, dim1=0, dim2=1).permute(2, 0, 1).contiguous(),
                X=torch.einsum('chq,chg->cqg', B, gstate.B) if gstate.Q else None)


def _split(rows, gstate):
    H, Qg = gstate.H, gstate.Q
    return rows[:, :H], rows[:, H:H + Qg], rows[:, H + Qg:]


def implicit_solve(tb, gstate, lstate, rows, LT):
    """model._solve_views(rtb, lstate, kappa) for the residual batch of tb, from the implicit data."""
    pen = lstate.pen; V = tb.V; Q = lstate.Q
    a_g, q_g, P = _split(rows, gstate)
    mask = M.token_mask(tb); n = tb.n_cells; mn = mask / n[:, None]
    s = M.shrink_of('kappa', tb); d = 1.0 + s * pen.lambda_a
    r = dict(mask=mask, n=n, mn=mn, d=d, s=s, ybar=P, chol_fail=0)
    if Q == 0:
        r.update(q=P.new_zeros(V, 0), a=P / d[:, None])
        return r
    hx = M._vsum(tb, M._tok_dots(tb, LT['WB'], M.F64)) - mask @ LT['muWB']                    # sum_E (W B_c)^T (x_t - mu_c)
    ha = torch.einsum('vc,vcq->vq', mask, (a_g @ LT['Bcat']).view(V, M.CELLS, Q))              # sum_E B_c^T a_i
    hg = torch.einsum('vc,cqg,vg->vq', mask, LT['X'], q_g) if gstate.Q else 0.0               # sum_E B_c^T B^g_c q_i
    hq = (hx - ha - hg) / n[:, None]
    Pg = (P @ LT['Bcat']).view(V, M.CELLS, Q)
    rhs = hq - M._cellmean(mn, Pg) / d[:, None]
    mu_u, inv = M.unique_masks(mask)
    CB, Gam = M.mask_mats(mu_u, LT['K'], LT['Kd'])
    I = torch.eye(Q, dtype=M.F64, device=tb.device)
    Sm = CB[inv] + (s * pen.lambda_q)[:, None, None] * I - Gam[inv] / d[:, None, None]
    Lc, info = torch.linalg.cholesky_ex(Sm)
    q = torch.cholesky_solve(rhs[..., None], Lc)[..., 0]
    bad = info != 0
    if bool(bad.any()):
        q[bad] = (torch.linalg.pinv(Sm[bad], hermitian=True) @ rhs[bad][..., None])[..., 0]
        r['chol_fail'] = int(bad.sum())
    Bq = (mn[:, :, None] * q[:, None, :]).reshape(V, M.CELLS * Q) @ LT['Bcat'].T
    r.update(q=q, hq=hq, Sm=Sm, inv=inv, CB=CB, Gam=Gam, mu_u=mu_u, a=(P - Bq) / d[:, None], Bq=Bq)
    return r


def implicit_pi(pairs, device):
    """model.token_moments' pi on the residual stream: sum of w_t = omega_i / n_i per cell."""
    pi = torch.zeros(M.CELLS, dtype=M.F64, device=device)
    for tb, _ in pairs():
        pi.index_add_(0, tb.tok_cell, (tb.omega / tb.n_cells)[tb.tok_view])
    return pi


def implicit_pass_stats(pairs, gstate, lstate, fixed):
    """model.pass_stats(residual batches, lstate, 'kappa', fixed=fixed) from the implicit data (model.PassAccumulator)."""
    H, D, Qg, Q = gstate.H, gstate.D, gstate.Q, lstate.Q; pen = lstate.pen; dev = gstate.device
    LT = local_tables(gstate, lstate.B)
    z = lambda *s: torch.zeros(*s, dtype=M.F64, device=dev)
    a = dict(XD=z(M.CELLS, D, Q), Ra=z(M.CELLS, H, Q), Rg=z(M.CELLS, Qg, Q), PtZ=z(M.CELLS, H, Q), Qc=z(M.CELLS, Q, Q),
             Qt=z(M.CELLS, M.CELLS, Q, Q), sq=z(()), mass=z(()), th=z(()), thMth=z(()), ridge_a=z(()), ridge_q=z(()), trWSbW=z(()))
    count = dict(views=0, tokens=0, nnz=0, batches=0, chol_fail=0)
    for tb, rows in pairs():
        a_g, q_g, P = _split(rows, gstate)
        r = implicit_solve(tb, gstate, lstate, rows, LT)
        q, mask, n, mn, d, s = r['q'], r['mask'], r['n'], r['mn'], r['d'], r['s']
        om = tb.omega; V = tb.V; wv = om / n; mw = mask * wv[:, None]
        a['mass'] += om.sum()
        if Q:
            qq = q[:, :, None] * q[:, None, :]
            a['Qc'] += torch.einsum('vc,vpq->cpq', mw, qq)
            Zu = torch.zeros(r['mu_u'].shape[0], Q, Q, dtype=M.F64, device=dev).index_add_(0, r['inv'], (om / (d * n * n))[:, None, None] * qq)
            for u0, M2 in M._mask_outer_chunks(r['mu_u']):
                a['Qt'] += (M2.T @ Zu[u0:u0 + M2.shape[0]].reshape(-1, Q * Q)).view(M.CELLS, M.CELLS, Q, Q)
            a['sq'] += (om * s * (q * q).sum(1)).sum()
            M._tok_scatter(tb, (wv[:, None] * q)[tb.tok_view], a['XD'])                         # sum_c w x_t q_i^T (D space)
            a['XD'] -= gstate.mu_c[:, :, None] * (mw.T @ q)[:, None, :]
            Zw = (mw[:, :, None] * q[:, None, :]).reshape(V, M.CELLS * Q)
            a['Ra'] += (a_g.T @ Zw).view(H, M.CELLS, Q).permute(1, 0, 2)                         # sum_c w a_i q_i^T
            if Qg:
                a['Rg'] += (q_g.T @ Zw).view(Qg, M.CELLS, Q).permute(1, 0, 2)                    # sum_c w q^g_i q_i^T
            Z = ((mw / d[:, None])[:, :, None] * q[:, None, :]).reshape(V, M.CELLS * Q)
            a['PtZ'] += (P.T @ Z).view(H, M.CELLS, Q).permute(1, 0, 2)
        A_ = r['a']; ybar = r['ybar']
        th = (A_ * ybar).sum(1); AA = (A_ * A_).sum(1)
        if Q:
            th = th + (q * r['hq']).sum(1)
            AA = AA + 2.0 * (A_ * r['Bq']).sum(1) + torch.einsum('vp,vpq,vq->v', q, r['CB'][r['inv']], q)
        a['th'] += (om * th).sum(); a['thMth'] += (om * AA).sum()
        a['ridge_a'] += (om * s * pen.lambda_a * (A_ ** 2).sum(1)).sum()
        if Q:
            a['ridge_q'] += (om * s * pen.lambda_q * (q ** 2).sum(1)).sum()
        a['trWSbW'] += ((om / d) * (ybar ** 2).sum(1)).sum()
        count['views'] += V; count['tokens'] += tb.T; count['nnz'] += tb.T * H; count['batches'] += 1; count['chol_fail'] += r['chol_fail']
    dT = (torch.einsum('dh,cdq->chq', gstate.W, a['XD']) - a['Ra'] - a['PtZ']
          - (torch.einsum('chg,cgq->chq', gstate.B, a['Rg']) if Qg else 0.0))
    fp = dict(views=count['views'], tokens=count['tokens'], nnz=count['nnz'], mass=float(a['mass']))
    M.check_stream(fp, {k: (fixed.stream or {}).get(k) for k in ('views', 'tokens', 'nnz', 'mass')}, 'implicit pass vs fixed S')
    stats = M.Stats(S=fixed.S, trS=fixed.trS.to(dev, M.F64), Sb=fixed.Sb, dT=dT, Qc=a['Qc'], Qt=a['Qt'], sq=a['sq'],
                    lambda_a=float(pen.lambda_a), lambda_q=float(pen.lambda_q), W_pass=lstate.W, trWSbW_pass=a['trWSbW'],
                    terms=dict(th=a['th'], thMth=a['thMth'], ridge_a=a['ridge_a'], ridge_q=a['ridge_q'], trS_tokens=fixed.trS),
                    meta=dict(count, keys=list(range(count['batches'])), shrink=M.shrink_identity('kappa'), gemm='float64',
                              fingerprint=fp, checks={}, engine='local_fast implicit'), B_pass=lstate.B)
    ref, own = float(M._wterms(stats, lstate.W)['trWSbW']), float(a['trWSbW'])
    rel = abs(ref - own) / max(abs(own), 1e-300); tol = M.SB_RTOL['float64']
    stats.meta['checks'].update(Sb_rel=rel, Sb_tol=tol)
    require(rel <= tol, f'fixed S_b disagrees with the implicit pass: {ref:.12g} vs {own:.12g} ({rel:.2e} > {tol:.0e})')
    return stats


def implicit_residual_apply(pairs, gstate, lstate, Om):
    """model._residual_apply(residual batches, lstate, 'kappa', Om) from the implicit data: (K Om)_c = sum_c w rho_t t_i^T,
    rho_t = r_t - a^loc_i - B_loc,c q^loc_i, t_i = sum_E Om_c^T rho_t."""
    H, D, Qg = gstate.H, gstate.D, gstate.Q; dev = gstate.device; k = Om.shape[2]; Q = lstate.Q
    LT = local_tables(gstate, lstate.B) if Q else None
    WOm = torch.einsum('dh,chk->cdk', gstate.W, Om).contiguous()
    muWOm = torch.einsum('cd,cdk->ck', gstate.mu_c, WOm)
    Omcat = Om.permute(1, 0, 2).reshape(H, M.CELLS * k)
    XgOm = torch.einsum('chk,chg->gck', Om, gstate.B).reshape(Qg, M.CELLS * k) if Qg else None
    OmBl = torch.einsum('chk,chq->qck', Om, lstate.B).reshape(Q, M.CELLS * k) if Q else None
    XD = torch.zeros(M.CELLS, D, k, dtype=M.F64, device=dev); R = torch.zeros(M.CELLS, H, k, dtype=M.F64, device=dev)
    Rg = torch.zeros(M.CELLS, Qg, k, dtype=M.F64, device=dev); Rl = torch.zeros(M.CELLS, Q, k, dtype=M.F64, device=dev)
    for tb, rows in pairs():
        a_g, q_g, P = _split(rows, gstate)
        r = implicit_solve(tb, gstate, lstate, rows, LT)
        al, ql, mask = r['a'], r['q'], r['mask']; V = tb.V
        ag = a_g + al
        t = M._vsum(tb, M._tok_dots(tb, WOm, M.F64)) - mask @ muWOm
        t = t - torch.einsum('vc,vck->vk', mask, (ag @ Omcat).view(V, M.CELLS, k))
        if Qg:
            t = t - torch.einsum('vc,vck->vk', mask, (q_g @ XgOm).view(V, M.CELLS, k))
        if Q:
            t = t - torch.einsum('vc,vck->vk', mask, (ql @ OmBl).view(V, M.CELLS, k))
        wv = tb.omega / tb.n_cells; mw = mask * wv[:, None]
        M._tok_scatter(tb, (wv[:, None] * t)[tb.tok_view], XD)
        XD -= gstate.mu_c[:, :, None] * (mw.T @ t)[:, None, :]
        Z = (mw[:, :, None] * t[:, None, :]).reshape(V, M.CELLS * k)
        R += (ag.T @ Z).view(H, M.CELLS, k).permute(1, 0, 2)
        if Qg:
            Rg += (q_g.T @ Z).view(Qg, M.CELLS, k).permute(1, 0, 2)
        if Q:
            Rl += (ql.T @ Z).view(Q, M.CELLS, k).permute(1, 0, 2)
    out = torch.einsum('dh,cdk->chk', gstate.W, XD) - R
    if Qg:
        out = out - torch.einsum('chg,cgk->chk', gstate.B, Rg)
    if Q:
        out = out - torch.einsum('chq,cqk->chk', lstate.B, Rl)
    return out


def implicit_init_B(pairs, gstate, state, Q_new, seed=0, iters=50, tol=1e-6, oversample=8):
    """model.init_B(residual batches, state, 'kappa', Q_new, seed) with the implicit operator (same probes, seed, stopping)."""
    dev, H, Q = state.device, state.H, state.Q
    add = int(Q_new) - Q
    if add <= 0:
        return state, dict(added=0)
    k = add + int(oversample)
    gen = torch.Generator(device='cpu').manual_seed(int(seed))
    Om = torch.randn(M.CELLS, H, k, generator=gen, dtype=M.F64).to(dev)
    Om[state.pi <= 0] = 0.0
    Om = torch.linalg.qr(Om.reshape(M.CELLS * H, k))[0]
    prev, ritz, it, fields = None, None, 0, None
    for it in range(1, int(iters) + 1):
        Y = implicit_residual_apply(pairs, gstate, state, Om.reshape(M.CELLS, H, k)).reshape(M.CELLS * H, k)
        Tm = Om.T @ Y
        ev, Z = torch.linalg.eigh(0.5 * (Tm + Tm.T))
        order = torch.argsort(ev, descending=True)
        ritz, Z = ev[order], Z[:, order]
        fields = (Om @ Z).reshape(M.CELLS, H, k)
        lead = ritz[:add]
        if prev is not None and float(((lead - prev).abs() / lead.abs().clamp(min=1e-300)).max()) < tol:
            break
        prev = lead
        Om = torch.linalg.qr(Y @ Z)[0]
    Bnew, rec = M.constrain_fields(fields, state.pi, state.B, tol=1e-8)
    Bnew = Bnew[:, :, :add]
    return replace(state, B=torch.cat([state.B, Bnew], 2)), dict(added=int(Bnew.shape[2]), requested=add, seed=int(seed), iterations=it,
                                                             ritz=ritz.cpu().tolist(), dropped=rec['dropped'], oversample=int(oversample))


_INITS = {}   # setup key -> dict(X = Ritz fields (64 H, k) cpu, ev, k, scans)


def _init_key(source, gstate, seed, oversample):
    return hashlib.sha256(json.dumps(dict(views=source.views_sha(), W=L._tensor_sha(gstate.W), B=L._tensor_sha(gstate.B),
                                          mean=L._tensor_sha(gstate.mu_c), pen=str(vars(gstate.pen)), local=sha(Path(L.__file__)),
                                          seed=int(seed), oversample=int(oversample)), sort_keys=True).encode()).hexdigest()[:32]


def implicit_init_B_fast(pairs, gstate, state, Q_new, source, seed=0, iters=50, tol=1e-6, oversample=8):
    """implicit_init_B's estimand (leading Ritz fields of K from the stage's seeded probes, the stage's Ritz-value stopping
    rule, model.constrain_fields) by block LOBPCG on a subspace shared by the ranks up to CONFIG_INIT_SHARED_RANK."""
    dev, H, Q = state.device, state.H, state.Q
    add = int(Q_new) - Q
    if add <= 0:
        return state, dict(added=0)
    want = max(add, CONFIG_INIT_SHARED_RANK) if Q == 0 else add
    k = want + int(oversample); n = M.CELLS * H
    key = _init_key(source, gstate, seed, oversample) if Q == 0 else None
    path = THETA_DIR / f'{key}.init.pt' if key else None
    with (_cache_lock(Path(str(path) + '.lock')) if path is not None else contextlib.nullcontext(True)):
        have = _INITS.get(key) if key else None
        if have is None and path is not None and path.exists():
            z = torch.load(path, map_location='cpu', weights_only=False); have = _INITS[key] = z
        if have is None or have['k'] < k:
            live = (state.pi > 0).repeat_interleave(H).to(dev)                      # rows of cells with mass (64 x H, cell-major)
            op = lambda Y: implicit_residual_apply(pairs, gstate, state, Y.reshape(M.CELLS, H, -1)).reshape(n, -1) * live[:, None]
            gen = torch.Generator(device='cpu').manual_seed(int(seed))
            X = torch.randn(M.CELLS, H, k, generator=gen, dtype=M.F64).to(dev)
            X[state.pi <= 0] = 0.0
            X = X.reshape(n, k)
            if have is not None:
                X[:, :have['k']] = have['X'].to(dev)
            X = torch.linalg.qr(X)[0]
            AX = op(X); scans = 1
            X, AX, ev = _rr(X, AX); prev = ev[:want].clone(); P = AP = None; it = 0
            for it in range(1, int(iters) + 1):
                R = (AX - X * ev) * live[:, None]
                for _ in range(2):
                    R = R - X @ (X.T @ R)
                    if P is not None:
                        R = R - P @ (P.T @ R)
                Rq, Rr = torch.linalg.qr(R, mode='reduced'); d = torch.abs(torch.diagonal(Rr))
                R = Rq[:, d > 1e-12 * max(float(d.max()), 1e-300)]
                if R.shape[1] == 0:
                    break
                AR = op(R); scans += 1
                S = torch.cat([X, R] + ([P] if P is not None else []), 1)
                AS = torch.cat([AX, AR] + ([AP] if P is not None else []), 1)
                G = S.T @ S; T = S.T @ AS; T = (T + T.T) / 2
                Li = torch.linalg.inv(torch.linalg.cholesky(G))
                _, U = torch.linalg.eigh(Li @ T @ Li.T); U = (Li.T @ U).flip(1)
                Cx = U[:, :k]
                Xn = S @ Cx; AXn = AS @ Cx; Pn = S[:, k:] @ Cx[k:, :]; APn = AS[:, k:] @ Cx[k:, :]
                Xq, Xr = torch.linalg.qr(Xn, mode='reduced'); Xi = torch.linalg.inv(Xr); Xn = Xq; AXn = AXn @ Xi
                C0 = Xn.T @ Pn; Pn = Pn - Xn @ C0; APn = APn - AXn @ C0
                Pq, Pr = torch.linalg.qr(Pn, mode='reduced'); dd = torch.abs(torch.diagonal(Pr))
                if bool((dd > 1e-10 * max(float(dd.max()), 1e-300)).all()):
                    Pi = torch.linalg.inv(Pr); P = Pn @ Pi; AP = APn @ Pi
                else:
                    P = AP = None
                X, AX, ev = _rr(Xn, AXn)
                lead = ev[:want]
                if float(((lead - prev).abs() / lead.abs().clamp(min=1e-300)).max()) < tol:   # the stage's stopping rule
                    break
                prev = lead.clone()
            have = dict(X=X.cpu(), ev=ev.cpu(), k=k, scans=scans, iterations=it)
            if key:
                _INITS[key] = have
                THETA_DIR.mkdir(parents=True, exist_ok=True); _cache_publish(path, lambda tmp: torch.save(have, tmp))
            shared = False
        else:
            shared = True
    fields = have['X'][:, :add + int(oversample)].to(dev).reshape(M.CELLS, H, -1)
    Bnew, rec = M.constrain_fields(fields, state.pi, state.B, tol=1e-8)
    Bnew = Bnew[:, :, :add]
    return replace(state, B=torch.cat([state.B, Bnew], 2)), dict(
        added=int(Bnew.shape[2]), requested=add, seed=int(seed), iterations=have['iterations'], scans=have['scans'],
        ritz=have['ev'][:add + int(oversample)].tolist(), dropped=rec['dropped'], oversample=int(oversample),
        method='block LOBPCG (stage probes and Ritz-value rule)', shared_subspace=dict(k=have['k'], reused=shared))


def implicit_run_passes(pairs, gstate, state, fixed, max_passes=None, tracker=None, on_pass=None):
    """model.run_passes(residual batches, state, max_passes=, update_basis=False, tracker=, on_pass=, fixed=) with the
    implicit pass statistics (inner = 1, b_iters = 1, residuals on: the call local.fit_configuration makes)."""
    M._visual_only(state, 'run_passes')
    tracker = tracker or M.Convergence(max_passes=max_passes)
    log = []; al0 = float(state.pen.alpha) == 0.0; chk = 'F_rest' if al0 else 'total'; last_inner = None
    while tracker.status == 'running':
        stats = implicit_pass_stats(pairs, gstate, state, fixed)
        o = M.objective(stats, state)
        row = dict(pass_=len(tracker.trace), block='pass', value=float(o['total']), check=chk, prev_inner=last_inner,
                   rise=(None if last_inner is None else float(o[chk]) - last_inner), **{k: float(v) for k, v in o.items() if k != 'total'})
        row['stationarity'] = M.stationarity(state, stats, ('W', 'B') if (al0 or stats.Sb is not None) else ('B',))
        row['checks'] = dict(stats.meta.get('checks', {}))
        log.append(row)
        state, ok, j0, j1 = M.update_B(state, stats, CONFIG_B_ITERS, rel_stop=CONFIG_B_REL_STOP)
        log.append(dict(pass_=len(tracker.trace), block='B', accepted=ok, before=j0, after=j1, iters=CONFIG_B_ITERS))
        log.append(dict(pass_=len(tracker.trace), block='W', accepted=False, before=None, after=None))
        last_inner = float(M.objective(stats, state)[chk])
        tracker.update(dict(T=float(o['T']), F=float(o['F'])) if al0 else float(o['total']))
        if on_pass is not None:
            on_pass(state, stats, tracker, log)
    return state, log, tracker


def implicit_fixed(pairs, materialised, gstate, lstate, source, fresh_sb=False):
    """Fixed arrays of the residual stream: S and its fingerprint from model.fixed_dense on the materialised residual batches
    (one pass), S_b = sum_i (omega_i/d_i) pbar_i pbar_i^T from the cached pooled residuals (float64); cached per source.
    fresh_sb: the rows are recomputed by every process (RAM row cache), whose GPU sums differ from an earlier process's in
    the last bits, so S_b is rebuilt from this process's rows (one pass over them) to match its own passes within the
    stage's S_b tolerance (2026-10-12: 8.1e-9 > 1e-9 on source_x_region_h5_K10-55 stopped the worker three times)."""
    lam = float(lstate.pen.lambda_a)
    h = hashlib.sha256(json.dumps(dict(views=source.views_sha(), W=L._tensor_sha(gstate.W), B=L._tensor_sha(gstate.B),
                                       mean=L._tensor_sha(gstate.mu_c), pen=str(vars(gstate.pen)), local=sha(Path(L.__file__)), lam=lam),
                                  sort_keys=True).encode()).hexdigest()[:32]
    THETA_DIR.mkdir(parents=True, exist_ok=True); cp = THETA_DIR / f'{h}.fixed.pt'
    def sb_pass():
        H = gstate.H; Sb = torch.zeros(H, H, dtype=M.F64, device=gstate.device); fp = M.stream_fingerprint()
        for tb, rows in pairs():
            _, _, P = _split(rows, gstate)
            s = M.shrink_of('kappa', tb); d = 1.0 + s * lam
            Sb += P.T @ ((tb.omega / d)[:, None] * P)
            fp['views'] += tb.V; fp['tokens'] += tb.T; fp['nnz'] += tb.T * H; fp['mass'] += float(tb.omega.sum())
        return Sb, fp
    refresh_sb = False
    with _cache_lock(Path(str(cp) + '.lock')):
        if cp.exists():
            z = torch.load(cp, map_location=gstate.device, weights_only=False)
            refresh_sb = fresh_sb
        else:
            fx = M.fixed_dense(materialised, lstate.mu_c, lambda_a=None)
            Sb, fp = sb_pass()
            fp['sq'] = fx.stream['sq']
            z = dict(S=fx.S.dense, trS=fx.trS, stream=fx.stream, Sb=Sb, Sb_stream=fp)
            _cache_publish(cp, lambda tmp: torch.save({k: (v.cpu() if torch.is_tensor(v) else v) for k, v in z.items()}, tmp))
    if refresh_sb:
        Sb, fp = sb_pass(); fp['sq'] = z['Sb_stream'].get('sq'); z['Sb'], z['Sb_stream'] = Sb, fp
    ident = dict(kind='S_b', lambda_a=lam, shrink=M.shrink_identity('kappa'), stream=z['Sb_stream'], gemm='float64')
    dev = gstate.device
    return M.Fixed(S=M.SymOp(dense=z['S'].to(dev)), trS=z['trS'].to(dev), Sb=M.SymOp(dense=z['Sb'].to(dev), identity=ident),
                   lambda_a=lam, shrink=ident['shrink'], stream=z['stream'], Sb_stream=z['Sb_stream'], Sb_gemm='float64')


def _warm_source(path, rank, identity):
    """The converged fit of the largest lower rank of the same source next to `path` (rank<r>.pt, fitA-<r>.pt,
    configuration-<r>.pt naming), with an identity equal apart from rank; (path, record) or None."""
    m = re.match(r'^(.*?)(\d+)(\.pt)$', path.name)
    if not m:
        return None
    head, tail = m.group(1), m.group(3); r = int(rank) // 2
    while r >= 1:
        q = path.with_name(f'{head}{r}{tail}'); j = q.with_suffix('.json')
        if q.exists() and j.exists():
            try:
                rec = json.loads(j.read_text())
            except ValueError:
                rec = {}
            ident = dict(rec.get('identity') or {})
            same = {k: v for k, v in ident.items() if k not in ('rank', 'warm_start')} == {k: v for k, v in identity.items() if k not in ('rank', 'warm_start')}
            if rec.get('converged') and same and int(ident.get('rank', -1)) == r:
                return q, rec
        r //= 2
    return None


def fit_configuration_implicit(source, global_state, rank, path, check_budget=lambda: None, seed=0, max_passes=None):
    """local.fit_configuration (identity, files, pi, initialisation, fixed arrays, passes, checkpoint and record) with the
    implicit residual statistics (section comment above)."""
    path = Path(path); metadata = path.with_suffix('.json')
    identity = dict(views=source.views_sha(), rank=rank, seed=seed, code=sha(Path(L.__file__)),
                    global_W=L._tensor_sha(global_state.W), global_B=L._tensor_sha(global_state.B),
                    global_mean=L._tensor_sha(global_state.mu_c), penalties=vars(global_state.pen))
    if CONFIG_B_ITERS != 1:
        identity['field_steps_per_pass'] = dict(iters=CONFIG_B_ITERS, rel_stop=CONFIG_B_REL_STOP)
    if CONFIG_INIT != 'stage':
        identity['setup'] = dict(method=CONFIG_INIT, shared_rank=CONFIG_INIT_SHARED_RANK)

    def converged():
        if path.exists() and metadata.exists():
            rec = json.loads(metadata.read_text())
            return rec['identity'] == identity and rec.get('converged')
        return False

    if converged():
        return M.load_checkpoint(path, global_state.device)[0], json.loads(metadata.read_text())
    if not claim(path, converged):
        require(converged(), f'claimant finished {path} without a converged matching record')
        return M.load_checkpoint(path, global_state.device)[0], json.loads(metadata.read_text())
    try:
        if converged():
            return M.load_checkpoint(path, global_state.device)[0], json.loads(metadata.read_text())
        warm = _warm_source(path, rank, identity) if CONFIG_WARM_MIN_RANK and rank >= CONFIG_WARM_MIN_RANK else None
        max_passes = CONFIG_MAX_PASSES if max_passes is None else int(max_passes)
        cache = ThetaCache(source, global_state, kind='rows'); H, Qg = global_state.H, global_state.Q; dev = global_state.device
        ahead = prefetched(source)

        def pairs():
            offset = 0
            for k, (b, pre) in enumerate(cache.ahead(ahead.batches())):
                check_budget()
                with torch.no_grad():
                    tb = M.as_torch(b, dev); rows = cache.get(k, offset, tb, pre); offset += tb.V
                    yield tb, rows
            cache.flush()

        def materialised():
            for tb, rows in pairs():
                with torch.no_grad():
                    yield residual_configuration(tb, global_state, rows[:, :H + Qg])

        with torch.no_grad():
            pi = implicit_pi(pairs, dev)
        require(rank <= H * max(0, int((pi > 0).sum()) - 1), 'Insufficient observed positions for local configuration rank')
        state = M.State(torch.eye(H, dtype=torch.float64, device=dev), torch.zeros((64, H, 0), dtype=torch.float64, device=dev),
                        torch.zeros((64, H), dtype=torch.float64, device=dev), torch.zeros(H, dtype=torch.float64, device=dev), pi,
                        replace(global_state.pen, alpha=0., beta=0., lambda_f=0.))
        tracker = None; init = None
        engine = _engine(batch_views=(getattr(source, 'info', None) or {}).get('batch_views'),
                         configuration='implicit residual statistics (no H-dimensional token in a pass); S from model.fixed_dense once per source')
        if path.exists() and metadata.exists() and json.loads(metadata.read_text())['identity'] == identity:
            state, _, saved = M.load_checkpoint(path, dev)
            tracker = M.Convergence.from_state_dict(saved['tracker']) if 'tracker' in saved else None
            init = json.loads(metadata.read_text()).get('init')
            if tracker is not None and tracker.max_passes != max_passes:
                # a fit that stopped at an earlier pass limit continues to the current one (same rule, same state)
                tracker.max_passes = max_passes
                if tracker.status == 'unconverged' and len(tracker.trace) < max_passes:
                    tracker.status = 'running'
        elif warm is not None:
            # warm start: the converged fields of the largest lower rank of this source, then the stage's setup step adds the
            # remaining fields on the residual of the existing ones (init_B with Q > 0: centred and pi-whitened against them)
            prev, wrec = warm
            state = replace(state, B=M.load_checkpoint(prev, dev)[0].B.to(dev, torch.float64))
            with torch.no_grad():
                state, init = (implicit_init_B(pairs, global_state, state, rank, seed=seed) if CONFIG_INIT == 'stage'
                               else implicit_init_B_fast(pairs, global_state, state, rank, source, seed=seed))
            init = dict(init, warm_start=dict(from_path=str(prev), from_rank=int(wrec['identity']['rank']), from_passes=wrec.get('passes')))
            require(state.Q == rank, 'Local residual initialization rank deficient; no padded columns')
        else:
            with torch.no_grad():
                state, init = (implicit_init_B(pairs, global_state, state, rank, seed=seed) if CONFIG_INIT == 'stage'
                               else implicit_init_B_fast(pairs, global_state, state, rank, source, seed=seed))
            require(state.Q == rank, 'Local residual initialization rank deficient; no padded columns')

        def save(current, stats, progress, log):
            M.save_checkpoint(path, current, extra=dict(identity=identity, tracker=progress.state_dict()))
            atomic_json(metadata, dict(identity=identity, converged=progress.status == 'converged', status=progress.status,
                                       passes=len(progress.trace), init=init, trace=progress.trace, numerical_max_passes=max_passes,
                                       numerical_engine=engine))
        with torch.no_grad():
            fixed = implicit_fixed(pairs, materialised, global_state, state, source, fresh_sb=cache.ram)
        state, log, tracker = implicit_run_passes(pairs, global_state, state, fixed, max_passes=max_passes, tracker=tracker, on_pass=save)
        return state, json.loads(metadata.read_text())
    finally:
        release(path)


def view_pred_sqerr(tb, state, theta):
    """model.view_pred_sqerr(tb, state, theta) with the state's tables built once (same operations)."""
    gemm = M.GEMM
    tb = M.as_torch(tb, state.device)
    H, Q, D = state.H, state.Q, state.D
    tabs = tables(state)
    xt2 = M._tok_sq(tb) - 2.0 * M._tok_rowdot(tb, state.mu_c) + (state.mu_c ** 2).sum(1)[tb.tok_cell]
    d1 = M._vsum(tb, xt2)
    mask = M.token_mask(tb)
    n = tb.n_cells
    a, q = theta[:, :H], theta[:, H:]
    P = M.pooled(tb, D, gemm)
    xa = n * ((P @ tabs['Wg']).to(M.F64) * a).sum(1)
    nua = ((mask @ tabs['nu']) * a).sum(1)
    err = d1 - 2.0 * (xa - nua) + n * (a * a).sum(1)
    if Q:
        xq = (M._vsum(tb, M._tok_dots(tb, tabs['WB'], gemm).to(M.F64)) * q).sum(1)
        nuq = ((mask @ tabs['bnu']) * q).sum(1)
        aBq = torch.einsum('vc,vcq,vq->v', mask, (a @ tabs['Bcat']).view(tb.V, M.CELLS, Q), q)
        qKq = torch.einsum('vc,cpq,vp,vq->v', mask, tabs['Kd'], q, q)
        err = err - 2.0 * (xq - nuq) + 2.0 * aBq + qKq
    return dict(err=err, d1=d1, n=n)


def configuration_losses(source, global_state, local_state):
    """local.configuration_losses with the global solves and predictions through the tables built once."""
    values = []; offset = 0
    with torch.no_grad():
        for b in prefetched(source).batches():
            tb = M.as_torch(b, global_state.device)
            qb = source.views.s25_query_bits.to_numpy(np.uint64)[offset:offset + tb.V]; offset += tb.V
            qb = torch.as_tensor(qb.view(np.int64), device=tb.device)
            inq = ((qb[tb.tok_view] >> tb.tok_cell) & 1).bool()
            nq = torch.bincount(tb.tok_view[inq], minlength=tb.V); ok = (nq > 0) & (nq < tb.n_cells)
            result = torch.full((tb.V, 3), float('nan'), device=tb.device, dtype=torch.float64)
            if ok.any():
                context, vc = M.subset_tokens(tb, (~inq) & ok[tb.tok_view]); query, vq = M.subset_tokens(tb, inq & ok[tb.tok_view])
                require(torch.equal(vc, vq), 'Local task view mismatch')
                theta = global_theta(context, global_state)
                rc = residual_configuration(context, global_state, theta); rq = residual_configuration(query, global_state, theta)
                original = view_pred_sqerr(query, global_state, theta)
                outside = original['err'] - M._vsum(rq, M._tok_sq(rq))
                result[vq, 0] = original['err'] / original['n']
                baseline = replace(local_state, B=local_state.B[:, :, :0])
                for col, st in ((2, baseline), (1, local_state)):
                    z = M.view_solve(rc, st); loss = M.view_pred_sqerr(rq, st, z)
                    result[vq, col] = (loss['err'] + outside) / loss['n']
            values.append(result.cpu().numpy())
    require(bool(values), 'No local configuration evaluation support')
    a = np.concatenate(values)
    return E.capture_losses(source.views, dict(base=a[:, 0], loss=a[:, 1], mean_adjusted=a[:, 2]),
                            keys=['base', 'loss', 'mean_adjusted'])[0]


_BASES = {}   # evaluation source key -> per-view base (model.token_T_losses t), in batch order


def content_losses(source, state, vectors):
    """local.content_losses (same per-view base, loss = base - gain, same capture aggregation) with the base from the stage's
    model.token_T_losses once per evaluation source and the gain's projections by token_projection (CSR)."""
    key = _gram_key(source, state, False); base_all = _BASES.get(key)
    r = int(vectors.shape[1]); gain = None; step = max(1, COLUMN_BLOCK)
    with torch.no_grad():
        for j in range(0, max(r, 1), step):
            v = vectors[:, j:j + step].to(state.device, torch.float64); muv = state.mu_c @ v; bases = []; gains = []
            for b in prefetched(source).batches():
                tb = M.as_torch(b, state.device)
                if base_all is None:
                    bases.append(M.token_T_losses(tb, state.W, state.mu_c)['t'].cpu().numpy())
                dot = token_projection(tb, v) - muv[tb.tok_cell]
                gains.append((M._vsum(tb, (dot * dot).sum(1)) / tb.n_cells).cpu().numpy())
            require(bool(gains), 'No local evaluation support')
            if base_all is None:
                base_all = np.concatenate(bases)
                while len(_BASES) >= 8:
                    _BASES.pop(next(iter(_BASES)))
                _BASES[key] = base_all
            g = np.concatenate(gains); gain = g if gain is None else gain + g
            del v
    return E.capture_losses(source.views, dict(base=base_all, loss=base_all - gain), keys=['base', 'loss'])[0]


def _file_sha(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def cached_losses(loss_fn, source, state, fitted, fit_path):
    """loss_fn(source, state, fitted), kept next to the fit file and keyed by the fit file's sha256 and the evaluation views."""
    import pandas as pd
    fit_path = Path(fit_path); out = Path(f'{fit_path}.losses-{_gram_key(source, state, False)[:16]}.parquet')
    meta = out.with_suffix('.json')
    ident = dict(fit_sha256=_file_sha(fit_path), views=source.views_sha(), loss=getattr(loss_fn, '__name__', str(loss_fn)),
                 local=sha(Path(L.__file__)))
    if out.exists() and meta.exists():
        try:
            if json.loads(meta.read_text()).get('identity') == ident:
                return pd.read_parquet(out)
        except (OSError, ValueError):
            pass
    df = loss_fn(source, state, fitted)
    tmp = out.with_suffix('.tmp.parquet'); df.to_parquet(tmp); os.replace(tmp, out)
    atomic_json(meta, dict(identity=ident, engine=_engine()))
    return df


# Insert these helpers into local_fast.py, and call _install_local_evaluation_cache(store)
# immediately AFTER the initial store.verify('corpus_score') in run/worker startup.
# No bound evaluate.py or store.py source is changed.


def _local_file_version(path):
    p = Path(path)
    try:
        s = p.stat()
    except FileNotFoundError:
        return (str(p.absolute()), None)
    return (str(p.absolute()), str(p.resolve()), s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


class _LocalVerifyMemo:
    """A successful Store verification remains reusable only while every transitive dependency is unchanged.

    The first call, each deep/recursive mode, and every changed file or live binding use the original verifier.
    Hits stat all files and recompute live contract bindings; they do not resample unchanged multi-GB products.
    The cache belongs to one Store and one process, and no receipt, identity or scientific result is rewritten.
    """
    def __init__(self, store):
        self.store = store
        self.original = store.verify
        self.cache = {}

    def _settings(self, nodes):
        from . import store as S
        out = []
        for stage, r in nodes:
            _, binding = C.stage_binding(stage, self.store.gen, r.get('amendment_modes', {}))
            code = tuple(str(S.MODULE_DIR / f'{m}.py') for m in S.BASE_MODULES + S.STAGE_MODULES.get(stage, []))
            code += tuple(map(str, S.STAGE_FILES.get(stage, [])))
            out.append((stage, binding, code, tuple(S.UPSTREAM.get(stage, []))))
        return (str(self.store.out.absolute()), self.store.gen.name, self.store.gen.smoke, tuple(out))

    def _manifest(self, stage, recursive):
        from . import store as S
        paths, nodes, visited = set(), [], set()
        inputs = self.store.out / 'inputs.json'
        paths.add(inputs)
        input_doc = None

        def visit(name):
            nonlocal input_doc
            if name in visited:
                return
            visited.add(name)
            receipt = self.store.receipt_path(name)
            paths.add(receipt)
            r = self.store.read_receipt(name)
            if r is None:
                return
            nodes.append((name, r))
            paths.update(S.MODULE_DIR / f'{m}.py' for m in S.BASE_MODULES + S.STAGE_MODULES.get(name, []))
            paths.update(Path(p) for p in S.STAGE_FILES.get(name, []))
            for field in ('input_files', 'products', 'checkpoints'):
                # same_identity follows each identity's own path, not merely the dictionary key.
                paths.update(Path(ident['path']) for ident in r.get(field, {}).values())
            if r.get('inputs') is not None and inputs.exists():
                if input_doc is None:
                    input_doc = json.loads(inputs.read_text())
                paths.update(Path(v['path']) for v in input_doc.values()
                             if isinstance(v, dict) and 'path' in v and 'bytes' in v)
            for upstream in r.get('upstream', {}):
                paths.add(self.store.receipt_path(upstream))
                if recursive:
                    visit(upstream)

        visit(stage)
        paths = tuple(sorted(paths, key=str))
        return nodes, paths

    def _fingerprint(self, nodes, paths):
        return self._settings(nodes), tuple(_local_file_version(p) for p in paths)

    def __call__(self, stage, deep=False, recursive=True):
        from copy import deepcopy
        key = (stage, bool(deep), bool(recursive))
        cached = self.cache.get(key)
        if cached is not None:
            nodes, paths, fingerprint, receipt = cached
            if self._fingerprint(nodes, paths) == fingerprint:
                return deepcopy(receipt)
        # Read only the small dependency manifests before running the unchanged verification. If metadata itself
        # is malformed, let the original verifier raise its usual refusal/error rather than caching anything.
        try:
            nodes, paths = self._manifest(stage, recursive)
            before = self._fingerprint(nodes, paths)
        except (KeyError, ValueError, TypeError, OSError):
            return self.original(stage, deep=deep, recursive=recursive)
        receipt = self.original(stage, deep=deep, recursive=recursive)
        require(self._fingerprint(nodes, paths) == before, f'{stage}: verification inputs changed while checking')
        self.cache[key] = (nodes, paths, before, deepcopy(receipt))
        return receipt


class _LocalInputsMemo:
    """Per-Store inventory checks: reuse only an unchanged input manifest, file metadata and resolved directory targets."""
    def __init__(self, store, original):
        self.store, self.original, self.cache = store, original, {}

    def _paths(self):
        inventory = self.store.out / 'inputs.json'
        paths = {inventory}
        if inventory.exists():
            for value in json.loads(inventory.read_text()).values():
                if isinstance(value, dict) and 'path' in value:
                    paths.add(Path(value['path']))
                elif isinstance(value, dict) and 'resolved' in value:
                    paths.add(Path(value['configured']))
                    if 'codes_resolved' in value:
                        paths.add(Path(value['codes_configured']))
        return tuple(sorted(paths, key=str))

    def __call__(self, target, deep=False):
        from copy import deepcopy
        if target is not self.store:
            return self.original(target, deep=deep)
        key = bool(deep)
        cached = self.cache.get(key)
        if cached is not None:
            paths, before, seen = cached
            if tuple(_local_file_version(p) for p in paths) == before:
                return deepcopy(seen)
        try:
            paths = self._paths()
            before = tuple(_local_file_version(p) for p in paths)
        except (KeyError, ValueError, TypeError, OSError):
            return self.original(target, deep=deep)
        seen = self.original(target, deep=deep)
        require(tuple(_local_file_version(p) for p in paths) == before,
                'inventory inputs changed while checking')
        self.cache[key] = (paths, before, deepcopy(seen))
        return seen


def _install_local_evaluation_cache(store, memoize_verification=True):
    """Opt in this local worker's Store after initial upstream verification; other Stores keep their original behavior.

    Immutable Arrow capture tables and coordinate buffers replace repeated full-ledger decoding and block assignment.
    Amendment/receipt guards still run on every block-design call. The instance verification memo preserves their checks
    while avoiding repeated sampled hashing of unchanged inputs. All caller-visible tables/receipts/descriptors are fresh.
    """
    if getattr(store, '_local_evaluation_cache_installed', False):
        return
    from copy import deepcopy
    from .store import digest
    from . import identity as ID
    old_capture, old_blocks = E.capture_meta, E.block_design
    inventory_memo = _LocalInputsMemo(store, ID.inputs_unchanged)
    ID.inputs_unchanged = inventory_memo
    capture_cache, block_cache = {}, {}
    if memoize_verification:
        store.verify = _LocalVerifyMemo(store)

    def capture_meta(target, capture_ids, columns=('group_id', 'creator_id', 'source_code', 'identity_stratum')):
        if target is not store:
            return old_capture(target, capture_ids, columns=columns)
        import pyarrow as pa
        import pyarrow.parquet as pq
        p = store.out / 'captures_partition.parquet'
        version, cols = _local_file_version(p), tuple(columns)
        if capture_cache.get('version') != version:
            capture_cache.clear()
            capture_cache.update(version=version, tables={})
        tables = capture_cache['tables']
        if cols not in tables:
            t = pq.read_table(p, columns=['capture_id', *cols])
            require(np.array_equal(t['capture_id'].to_numpy().astype(np.int64, copy=False), np.arange(len(t))),
                    'captures ledger: position != capture_id')
            require(_local_file_version(p) == version, f'{p}: captures ledger changed while reading')
            if len(tables) >= 4:
                tables.pop(next(iter(tables)))
            tables[cols] = t
        t = tables[cols]
        ids = np.asarray(capture_ids, np.int64)
        if ids.ndim != 1:
            return t.to_pandas().iloc[ids].reset_index(drop=True)
        if np.any(ids < -len(t)) or np.any(ids >= len(t)):
            raise IndexError('positional indexers are out-of-bounds')
        ids = np.where(ids < 0, ids + len(t), ids)
        return t.take(pa.array(ids)).to_pandas().reset_index(drop=True).copy(deep=True)

    def copy_design(design):
        return replace(design, sides=deepcopy(design.sides), source=deepcopy(design.source), rule=deepcopy(design.rule),
                       group_e=design.group_e.view(), group_n=design.group_n.view())

    def block_design(target, dependence=None, groups=None, verify=True):
        if target is not store or dependence is not None or groups is not None:
            return old_blocks(target, dependence=dependence, groups=groups, verify=verify)
        rule = C.require_amendment('geographic_holdout_dependence', store.gen)
        if store.receipt_path('dependence').exists() and verify:
            store.verify('dependence')
        if verify:
            store.verify('partitions')
        paths = [store.out / 'groups_partition.parquet', store.out / 'dependence' / 'dependence.json',
                 store.out / 'dependence' / 'blocks.parquet', store.receipt_path('dependence'),
                 store.receipt_path('partitions')]
        versions = tuple(_local_file_version(p) for p in paths)
        key = (versions, digest(dict(amendment=rule, block=C.CONTRACT['block_rule']['value'],
                                    eligibility=C.CONTRACT['inference_eligibility']['value'],
                                    resamples=C.CONTRACT['bootstrap_resamples']['value'],
                                    level=C.CONTRACT['comparison_interval']['value'])))
        if block_cache.get('key') != key:
            design = old_blocks(target, verify=False)   # same guards have just run above
            require(tuple(_local_file_version(p) for p in paths) == versions,
                    'block design inputs changed while reading')
            design.group_e = np.frombuffer(design.group_e.tobytes(), dtype=design.group_e.dtype)
            design.group_n = np.frombuffer(design.group_n.tobytes(), dtype=design.group_n.dtype)
            block_cache.update(key=key, design=design)
        return copy_design(block_cache['design'])

    E.capture_meta, E.block_design = capture_meta, block_design
    store._local_evaluation_cache_installed = True
    # Small private handles allow bounded diagnostics, never serialized scientific identities.
    store._local_evaluation_cache = dict(captures=capture_cache, blocks=block_cache, inventory=inventory_memo.cache)


ROUTES = dict(content=dict(batch=BATCH_CONTENT, fit=fit_outside, loss=content_losses, ext='.npz'),
              configuration=dict(batch=BATCH_CONFIG, fit=fit_configuration_implicit, loss=configuration_losses, ext='.pt'))


def stage_directory(store, key):
    return store.out / 'release' / 'local' / (key[:12] + '-' + sha(Path(L.__file__))[:16])



# ============================================================================================================ ladders on two cards
def ladder_worker(store, state, directory, global_sources, fitter, root, contexts, supported, Boundary, engine):
    """Second-card role (MLAXES_LOCAL_ROLE=worker): claim and run complete context ladders, MLAXES_LADDER_ROUTES in order
    (default configuration, then content), the contexts from the last backwards; skip those done or held; write only the
    contexts' own records (never the stage ledger, the claims freeze or a receipt); stop when nothing is left or claims.json
    exists."""
    from . import fit as F
    from .resources import Tranche
    budget = Tranche(directory / 'resources_worker.json', F.trials_root(store), env='MLAXES_LOCAL_HOURS', scope='local residual fitting (worker)')
    routes = [r for r in os.environ.get('MLAXES_LADDER_ROUTES', 'configuration,content').split(',') if r]
    frozen = directory / 'claims.json'; ran = 0
    _log(f'ladder worker: routes {routes}, engine {ENGINE_SHA256[:12]}')
    for route in routes:
        for family, label, name in reversed(contexts):
            if frozen.exists():
                _log('claims frozen: worker stops'); return
            cid = f'{family}-{label}-{route}'
            try:
                main = {e['context'] for e in json.loads((directory / 'development.json').read_text())['ledger'] if e.get('status') == 'complete'}
            except (OSError, ValueError, KeyError):
                main = set()
            if cid in main or _ladder_done(directory, cid, engine) is not None:
                continue
            d = directory / cid; d.mkdir(exist_ok=True)
            if not _try_ladder(d):
                continue
            began = time.time()
            try:
                if _ladder_done(directory, cid, engine) is not None:
                    continue
                entry, b = _run_ladder(store, state, directory, budget, global_sources, fitter, root, family, label, name, route,
                                       supported, Boundary, engine)
            finally:
                _release_ladder(d)
            ran += 1
            _log(f'ladder {cid}: {entry.get("status")} rungs {[r["rank"] for r in entry.get("rungs", [])]} '
                 f'{time.time() - began:.0f} s {str(entry.get("reason", ""))[:120]}')
            if b:
                return
    _log(f'ladder worker: nothing left to claim ({ran} ladders run)')


def _claim_of(entry):
    won = [row for row in entry.get('rungs', []) if row.get('replicated')]
    return dict(context=entry['context'], family=entry['family'], label=entry['label'], route=entry['route'],
                rank=won[-1]['rank'], model=won[-1]['model'], comparator=won[-1]['comparator']) if won else None


def _ladder_done(directory, context_id, engine):
    """The context's complete ladder written by a process of this engine (local.py identity), or None."""
    try:
        e = json.loads((directory / context_id / 'development.json').read_text())
    except (OSError, ValueError):
        return None
    eng = e.get('engine') or {}
    ok = e.get('status') == 'complete' and eng.get('module') == engine['module'] and eng.get('local_sha256') == engine['local_sha256']
    return e if ok else None


def _try_ladder(d):
    """Non-blocking exclusive claim of a context's ladder (<context>/ladder.claim: pid, host); a dead holder's claim is taken."""
    c = d / 'ladder.claim'; me = dict(pid=os.getpid(), host=socket.gethostname(), since=time.time())
    for _ in range(3):
        try:
            fd = os.open(c, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, json.dumps(me).encode()); os.close(fd)
            return True
        except FileExistsError:
            try:
                other = json.loads(c.read_text())
            except (OSError, ValueError):
                time.sleep(1); continue
            if other.get('pid') == me['pid'] and other.get('host') == me['host']:
                return True
            if other.get('host') != me['host'] or not _alive(other.get('pid', -1)):
                c.unlink(missing_ok=True); continue
            return False
    return False


def _release_ladder(d):
    c = d / 'ladder.claim'
    try:
        if json.loads(c.read_text()).get('pid') == os.getpid():
            c.unlink()
    except (OSError, ValueError):
        pass


def _run_ladder(store, state, directory, budget, global_sources, fitter, root, family, label, name, route, supported, Boundary, engine):
    """One context's registered ladder (local.run's loop body, unchanged): fits, controls, held-out losses, paired comparisons,
    replication on the halves, the stopping rule. Written to <context>/development.json with its status and engine."""
    labels = np.load(root / f'{family}.npy', mmap_mode='r')
    R = ROUTES[route]; bv = R['batch']
    context_id = f'{family}-{label}-{route}'; d = directory / context_id; d.mkdir(exist_ok=True)
    boundary = None
    begin = time.time(); entry = dict(context=context_id, family=family, label=label, name=name, route=route, rungs=[])
    try:
        budget.check(); train = L.context_source(store, 'fit', labels, label, batch_views=bv)
        selection = L.context_source(store, 'selection', labels, label, batch_views=bv)
        require(len(train.views) > 0 and len(selection.views) > 0, 'No fit/selection support in this context')
        rank = 1; failures = 0; winner = None
        limit = state.D - state.H if route == 'content' else 63 * state.H
        fit_fn = fitter(route); loss_fn = R['loss']
        while rank <= limit and failures < 2:
            budget.check(); extension = R['ext']
            lp = d / f'rank{rank}{extension}'; gp = directory / 'global' / f'{route}-{rank}{extension}'; gp.parent.mkdir(exist_ok=True)
            fitted, fr = fit_fn(train, state, rank, lp, budget.check)
            control, gr = fit_fn(global_sources[route], state, rank, gp, budget.check)
            require(fr['converged'] and gr['converged'], 'Numerical fitting incomplete; not an unsupported scientific increment')
            local_loss = cached_losses(loss_fn, selection, state, fitted, lp)
            global_loss = cached_losses(loss_fn, selection, state, control, gp)
            base = local_loss.copy(); base['loss'] = base['base']
            a = L.paired(store, local_loss, base, context_id + '-base'); b = L.paired(store, local_loss, global_loss, context_id + '-global')
            arrangement = L.arrangement_comparison(store, local_loss, context_id)
            increment = None
            if winner is not None:
                prior = cached_losses(loss_fn, selection, state, winner['fitted'], winner['model'])
                increment = L.paired(store, local_loss, prior, context_id + '-increment')
            advance = supported(a) and supported(b) and (increment is None or supported(increment)) and (arrangement is None or supported(arrangement))
            row = dict(rank=rank, model=str(lp), comparator=str(gp), against_base=a, against_global=b,
                       incremental=increment, against_residual_mean=arrangement, selection_supported=advance, replication=[])
            if advance:
                for half in ('fitA', 'fitB'):
                    hs = L.context_source(store, half, labels, label, batch_views=bv)
                    hf, hr = fit_fn(hs, state, rank, d / f'{half}-{rank}{extension}', budget.check)
                    require(hr['converged'], 'Local half-fit incomplete')
                    hl = cached_losses(loss_fn, selection, state, hf, d / f'{half}-{rank}{extension}')
                    hb = hl.copy(); hb['loss'] = hb.base
                    row['replication'].append(dict(half=half,
                        against_base=L.paired(store, hl, hb, context_id + '-' + half + '-base'),
                        against_global=L.paired(store, hl, global_loss, context_id + '-' + half),
                        against_residual_mean=L.arrangement_comparison(store, hl, context_id + '-' + half)))
                advance = all(supported(x['against_global']) and supported(x['against_base']) and
                              (x['against_residual_mean'] is None or supported(x['against_residual_mean'])) for x in row['replication'])
            row['replicated'] = advance; entry['rungs'].append(row)
            atomic_json(d / 'development.json', entry)
            if advance:
                winner = dict(row, fitted=fitted); failures = 0
            else:
                failures += 1
            rank *= 2
        entry['status'] = 'complete' if failures >= 2 or rank > limit else 'incomplete'
    except (StageRefused, torch.cuda.OutOfMemoryError, torch.linalg.LinAlgError) as error:
        entry.update(status='incomplete', reason=str(error))
        if isinstance(error, Boundary):
            boundary = str(error)
    finally:
        budget.charge(context_id, time.time() - begin, entry.get('status', 'interrupted'))
        entry['engine'] = engine; atomic_json(d / 'development.json', entry)
    return entry, boundary

# ============================================================================================================ stage
def run(store, args):
    """local.run with the engine above: same registered family, ladder, comparisons, replication, freeze, single test read,
    FDR, products and receipt; the content fits receive the stage directory for the Gram start."""
    from . import fit as F, moments as MO
    from .release_utils import instrument, open_confirmation
    from .resources import Tranche, Boundary
    from .final_test import supported
    begun = time.time(); store.verify('corpus_score')
    _install_local_evaluation_cache(store)
    MO.set_threads(args); device, _ = MO.device_of(args)
    release_rec = json.loads((store.out / 'release' / 'freeze.json').read_text()); key = release_rec['primary']
    state, _, _, _, _ = instrument(store, key, device)
    directory = stage_directory(store, key); directory.mkdir(parents=True, exist_ok=True)
    budget = Tranche(directory / 'resources.json', F.trials_root(store), env='MLAXES_LOCAL_HOURS', scope='local residual fitting')
    root, contexts = L.registered_contexts(); require(len(contexts) * 2 == 966, 'Registered local context family changed')
    frozen = directory / 'claims.json'; ledger = []; claims = []; boundary = None
    global_sources = {route: E.stream_source(store, 'fit', R['batch']) for route, R in ROUTES.items()}
    _THETA_PINNED.add(_theta_cache_key(global_sources['configuration'], state, 'rows'))
    _log(f'engine {ENGINE_SHA256[:12]}: content batch {BATCH_CONTENT}, configuration batch {BATCH_CONFIG}, block oversample {OVERSAMPLE}, '
         f'read-ahead {PREFETCH} batches / {ROW_READERS} readers; decoded-batch files {BATCH_DIR} (cap {BATCH_CAP >> 30} GiB); '
         f'directory {directory}')

    def fitter(route):
        fn = ROUTES[route]['fit']
        if route == 'content':
            return lambda src, st, rank, p, chk: fit_content(src, st, rank, p, chk, directory=directory)
        return fn

    ledger_engine = _engine(local_sha256=sha(Path(L.__file__)))
    if os.environ.get('MLAXES_LOCAL_ROLE') == 'worker':
        return ladder_worker(store, state, directory, global_sources, fitter, root, contexts, supported, Boundary, ledger_engine)
    reuse = {}
    dev_path = directory / 'development.json'
    if not frozen.exists() and dev_path.exists():
        # Completed context entries written by this engine on an earlier attempt are reused after an interruption (their fits
        # are reused by identity and their comparisons are deterministic); entries of local.run or of another local.py are not.
        rec = json.loads(dev_path.read_text()); eng = rec.get('engine') or {}
        if eng.get('module') == ledger_engine['module'] and eng.get('local_sha256') == ledger_engine['local_sha256']:
            reuse = {e['context']: e for e in rec['ledger'] if e.get('status') == 'complete'}
            _log(f'{len(reuse)} completed context entries reused from the interrupted attempt')
    if frozen.exists():
        claims = json.loads(frozen.read_text())['claims']
        ledger = json.loads((directory / 'development.json').read_text())['ledger']
    else:
        # Two sweeps (all content contexts, then all configuration contexts) instead of local.run's per-context interleaving:
        # each context-route is an independent registered test, so the order changes no result; it lets the second card
        # compute the shared global configuration controls while this process runs the content sweep.
        # Two sweeps (all content contexts, then all configuration contexts); each context-route is an independent registered
        # test, so order changes no result. A context's whole ladder is claimed by one process (this coordinator or the
        # second-card ladder worker, MLAXES_LOCAL_ROLE=worker); the coordinator gathers every context's entry, waits for those
        # another live process holds (taking over a dead holder's), and alone freezes claims and reads the test block.
        order = [(route, family, label, name) for route in ('content', 'configuration') for family, label, name in contexts]
        ids = [f'{f}-{l}-{r}' for r, f, l, n in order]; pending = []
        results = {cid: e for cid, e in reuse.items() if cid in set(ids)}     # every save carries all known results
        # Recover completed worker/previous-process records before the first root-ledger save.
        # Their comparisons and claims are reused verbatim; this only consolidates already completed work.
        for cid in ids:
            if cid not in results:
                completed = _ladder_done(directory, cid, ledger_engine)
                if completed is not None:
                    results[cid] = completed

        def save():
            led = [results[i] for i in ids if i in results]
            atomic_json(directory / 'development.json', dict(ledger=led, resource_boundary=boundary, engine=ledger_engine))

        def attempt(route, family, label, name):
            nonlocal boundary
            cid = f'{family}-{label}-{route}'; d = directory / cid; d.mkdir(exist_ok=True)
            if not _try_ladder(d):
                return False
            try:
                entry = _ladder_done(directory, cid, ledger_engine); b = None
                if entry is None:
                    entry, b = _run_ladder(store, state, directory, budget, global_sources, fitter, root, family, label, name, route,
                                           supported, Boundary, ledger_engine)
            finally:
                _release_ladder(d)
            results[cid] = entry; save()
            if b:
                boundary = b
            return True

        def prefit_globals():
            # national configuration controls on this (faster) card, up to twice the highest rank any configuration ladder has
            # reached, so a ladder that advances finds its next control ready; a control another live process holds is left to it
            if not GLOBAL_PREFIT:
                return
            hi = 0
            for q in directory.glob('*-configuration/development.json'):
                try:
                    hi = max([hi] + [int(r['rank']) for r in json.loads(q.read_text()).get('rungs', [])])
                except (OSError, ValueError, KeyError):
                    pass
            r = 1
            while r <= 2 * hi:
                gp = directory / 'global' / f'configuration-{r}.pt'; gj = gp.with_suffix('.json'); gc = Path(str(gp) + '.claim')
                try:
                    done_ = json.loads(gj.read_text()).get('converged') if gj.exists() else False
                except ValueError:
                    done_ = False
                held = False
                if not done_ and gc.exists():
                    try:
                        held = _alive(json.loads(gc.read_text()).get('pid', -1))
                    except (OSError, ValueError):
                        held = True
                if not done_ and not held:
                    _log(f'national configuration control rank {r}: fitting ahead on this card (ladders have reached rank {hi})')
                    fitter('configuration')(global_sources['configuration'], state, r, gp, budget.check)
                r *= 2

        for route, family, label, name in order:
            cid = f'{family}-{label}-{route}'
            got = reuse.get(cid) or _ladder_done(directory, cid, ledger_engine)
            if got is not None:
                results[cid] = got; continue
            prefit_globals()
            if not attempt(route, family, label, name):
                pending.append((route, family, label, name))
            if boundary:
                break
        while boundary is None and pending:
            still = []
            for item in pending:
                route, family, label, name = item; cid = f'{family}-{label}-{route}'
                got = _ladder_done(directory, cid, ledger_engine)
                if got is not None:
                    results[cid] = got; continue
                prefit_globals()
                if not attempt(*item):
                    still.append(item)
                if boundary:
                    break
            pending = still
            if pending:
                save(); _log(f'waiting for {len(pending)} context ladders held by the other process'); time.sleep(60)
        ledger = [results[i] for i in ids if i in results]
        claims = [c for c in (_claim_of(e) for e in ledger) if c]
        save()
        if boundary is None:
            unfinished = [x for x in ledger if x.get('status') != 'complete'
                          and not str(x.get('reason', '')).startswith('No fit/selection support')]
            require(not unfinished, f'{len(unfinished)} performable context tests are unfinished (e.g. '
                    + '; '.join(f"{x['context']}: {str(x.get('reason', x.get('status')))[:80]}" for x in unfinished[:3])
                    + '); claims are not frozen and the stage does not complete until they are')
            atomic_json(frozen, dict(model=key, claims=claims, family_size=966,
                                     development_complete=len(ledger) == 966 and all(x['status'] == 'complete' for x in ledger),
                                     resource_boundary=boundary, readings='R43; conditional coverage, no national sum'))
    confirmation = []
    if claims and frozen.exists():
        open_confirmation(store, 'local_extensions', 'local_extensions')
        for claim_ in claims:
            cp = directory / claim_['context'] / 'confirmation.json'
            if cp.exists():
                existing = json.loads(cp.read_text()); require(existing['claims_sha256'] == sha(frozen), 'Local confirmation freeze changed')
                confirmation.append(existing); continue
            labels = np.load(root / f"{claim_['family']}.npy", mmap_mode='r')
            R = ROUTES[claim_['route']]
            source = L.context_source(store, 'test', labels, claim_['label'], block='local_extensions', batch_views=R['batch'])

            def load(path):
                return torch.as_tensor(np.load(path)['vectors'], device=device) if claim_['route'] == 'content' else M.load_checkpoint(path, device)[0]
            loss_fn = R['loss']
            local_loss = loss_fn(source, state, load(claim_['model'])); control = loss_fn(source, state, load(claim_['comparator']))
            base = local_loss.copy(); base['loss'] = base['base']
            a = L.paired(store, local_loss, base, claim_['context'] + '-test-base'); b = L.paired(store, local_loss, control, claim_['context'] + '-test-global')
            arrangement = L.arrangement_comparison(store, local_loss, claim_['context'] + '-test')
            comparisons = [a, b] + ([arrangement] if arrangement is not None else [])
            row = dict(claim_, claims_sha256=sha(frozen), against_base=a, against_global=b, against_residual_mean=arrangement,
                       p=max(c['p'] for c in comparisons) if all(c['p'] is not None for c in comparisons) else None,
                       individually_supported=all(supported(c) for c in comparisons))
            atomic_json(cp, row); confirmation.append(row)
    q = L.fdr([r['p'] if r['p'] is not None else 1 for r in confirmation])
    for row, adjusted in zip(confirmation, q):
        row.update(q=float(adjusted), confirmed=bool(row['individually_supported'] and adjusted <= .05))
    out = dict(model=key, registered_tests=966, development_tests=len(ledger), confirmation=confirmation,
               provisional_candidates=claims if not frozen.exists() else [],
               untested=966 - len(confirmation),
               status='complete' if len(ledger) == 966 and all(x['status'] == 'complete' for x in ledger) else 'partial; unfinished contexts remain unresolved',
               coverage='conditional within each context; overlapping gains are never added nationally',
               inherited_representation='conditional on frozen global model and previously registered contexts',
               numerical_engine=_engine(content_batch=BATCH_CONTENT, configuration_batch=BATCH_CONFIG, oversample=OVERSAMPLE))
    atomic_json(directory / 'local.json', out)
    atomic_json(store.out / 'release' / 'local.json', dict(path=str(directory / 'local.json'), status=out['status']))
    products = [p for p in [frozen, directory / 'development.json', directory / 'local.json', store.out / 'release' / 'local.json'] if p.exists()]
    products += list({Path(c[k]) for c in claims for k in ('model', 'comparator')})
    store.write_receipt('local_extensions', products, started=begun, input_files=[root / 'contexts.json'] + sorted(root.glob('*.npy')),
                        counts=dict(tested=len(confirmation), registered=966), extra=dict(partial=out['status'] != 'complete'))
    return out
