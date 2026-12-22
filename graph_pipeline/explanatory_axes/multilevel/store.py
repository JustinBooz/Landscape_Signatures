"""Receipts, verification, progress, locks, the test-access guard (and re-exported hashing) for the multilevel lane.

A receipt (out/receipts/<stage>.done.json) binds a stage's products to:
  binding     the contract values the stage depends on (config.stage_binding: its CONTRACT keys, READINGS ids, generation
              fields, and each amended item it used with its mode 'amended' (certified) or 'uncertified'); bound by value, never
              by config.py's file hash, so a recorded amendment re-opens only the stages whose estimands it touches;
  code        sha256 of schema.py, hashing.py and the modules the stage runs (store.STAGE_MODULES);
  inputs      sha256 of out/inputs.json (input identities written by the inventory);
  upstream    sha256 of the upstream receipts (verified recursively);
  products    full sha256, size and mtime of every product and checkpoint.
`verify(stage)` re-checks all of them. A plain verify checks product size, mtime and a hash of 64 sampled 1-MiB blocks;
`verify --deep` re-hashes every product completely against its recorded sha256. A marker is reusable only when every
binding matches (handoff: "A success marker is reusable only when its upstream bindings match").
"""
from __future__ import annotations
import contextlib
import fcntl
import hashlib
import json
import os
import platform
import resource
import socket
import sys
import time
from pathlib import Path

import numpy as np

from . import config as C
from .hashing import hkey, hkeys, hunit, splitmix64, stream  # noqa: F401  (re-exported: store.hkeys etc.)

if str(C.GP) not in sys.path:
    sys.path.insert(0, str(C.GP))
from explanatory_axes.cli import sha, clean, digest, atomic_json, atomic_npz, atomic_npy  # noqa: E402,F401  (import only)

STAGES = ['check', 'inventory', 'partitions', 'subsets', 'moments.accumulate', 'moments.spectra', 'benchmark',
          'territories', 'fidelity', 'dependence',          # amendment §4.4, §3, §4.2 (metadata / algebra on saved products)
          'development_fit', 'select', 'visual_fit', 'geographic_fit', 'production_fit', 'calibrate', 'final_test', 'freeze', 'corpus_score',
          'place_estimates', 'local_extensions', 'characterize', 'report']
BASE_MODULES = ['schema', 'hashing']
STAGE_MODULES = {
    'check': ['archive', 'identity', 'model', 'geo', 'moments', 'checks', 'synth_engine', 'synth_data'],
    'inventory': ['archive', 'identity'], 'partitions': ['archive', 'identity'], 'subsets': ['archive', 'identity'],
    'moments.accumulate': ['archive', 'identity', 'moments'], 'moments.spectra': ['moments'],
    'benchmark': ['archive', 'identity', 'model', 'geo', 'moments', 'benchmark'],
    # later stages (built against the smoke generation; unarmed in production until the amended specification)
    'territories': ['identity', 'territories'], 'fidelity': ['moments', 'fidelity'],
    'dependence': ['archive', 'identity', 'model', 'moments', 'evaluate', 'dependence'],
    'development_fit': ['archive', 'identity', 'model', 'geo', 'moments', 'evaluate', 'fit', 'search', 'execution'],
    'select': ['identity', 'evaluate', 'fidelity', 'dependence', 'search', 'selection'],
    'visual_fit': ['archive', 'identity', 'model', 'geo', 'moments', 'evaluate', 'fit', 'evidence', 'search', 'selection', 'execution', 'production'],
    'production_fit': ['model','fit','evidence','evaluate','production','finalize_production','geographic','geo_heads','joint','resources',
                       'geo_route','geo_cloud','geo_refinement','geo_large','geo_multi','geo_multi_fit','geo_local_full',
                       'geo_csr_compact','geo_result_compat','geo_rowkernel_fused'],
    'geographic_fit': ['archive', 'identity', 'model', 'geo', 'moments', 'evaluate', 'fit', 'evidence', 'search', 'selection', 'execution', 'geo_local', 'geo_heads', 'geographic', 'geo_route', 'geo_cloud', 'geo_refinement', 'geo_large', 'geo_multi', 'geo_multi_fit', 'geo_cholesky_bounded', 'geo_csr_compact', 'geo_local_full', 'geo_result_compat', 'geo_rowkernel_fused', 'joint', 'geographic_campaign', 'resources'],
    'calibrate': ['archive', 'identity', 'model', 'geo', 'evaluate', 'fit', 'calibrate', 'place_calibrate','place_support','occasions','geo_heads','release_utils'],
    'final_test': ['archive', 'identity', 'model', 'geo', 'evaluate', 'fit', 'calibrate', 'place_calibrate','place_support','occasions','final_test', 'release_utils','geographic','geo_heads'],
    'freeze': ['freeze','release_utils'],
    'corpus_score': ['archive', 'identity', 'model', 'geo', 'geo_heads','fit', 'score', 'calibrate','release_utils'],
    'place_estimates': ['identity', 'model', 'geo', 'geo_heads', 'evaluate', 'score', 'place','calibrate','place_support','occasions','release_utils'],
    'local_extensions': ['archive', 'identity', 'model', 'geo', 'evaluate', 'fit', 'local','local_fast','resources','release_utils','final_test'],
    'characterize': ['identity', 'evaluate', 'score', 'naming','resources','release_utils','final_test','local'],
    'report': ['report'],
}
# Reused files outside the package that write a stage's numbers (bound like code).
STAGE_FILES = {'moments.accumulate': [C.OO / 'sparse_atom_full_gram.py']}
UPSTREAM = {
    'inventory': [], 'partitions': ['inventory'], 'subsets': ['partitions'], 'moments.accumulate': ['subsets'],
    'moments.spectra': ['moments.accumulate'], 'benchmark': ['moments.accumulate'],
    'territories': ['partitions'], 'fidelity': ['moments.spectra'], 'dependence': ['moments.spectra'],
    'development_fit': ['moments.spectra', 'benchmark', 'fidelity', 'dependence'], 'select': ['development_fit', 'fidelity', 'dependence'],
    'visual_fit': ['select'],
    'geographic_fit': ['visual_fit', 'dependence'],
    'production_fit': ['visual_fit','geographic_fit'],
    'calibrate': ['production_fit'], 'final_test': ['calibrate'], 'freeze': ['final_test'], 'corpus_score': ['freeze'],
    'place_estimates': ['corpus_score'], 'local_extensions': ['corpus_score'], 'characterize': ['corpus_score'],
    'report': ['place_estimates', 'local_extensions', 'characterize'],
}
CONFIRMATION_BLOCKS = ['capture_track_test', 'geographic_challenge', 'source_transfer', 'language', 'local_extensions']
MODULE_DIR = Path(__file__).resolve().parent
SAMPLED_BLOCKS = 64


class StageRefused(RuntimeError):
    pass


def require(ok, msg):
    if not ok:
        raise StageRefused(msg)


def log(tag, msg):
    print(f'[mlaxes {tag} {time.strftime("%m-%d %H:%M:%S")}] {msg}', flush=True)

# ------------------------------------------------------------------------------------------------------------ identities
def _sampled_sha256(p, size):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for off in np.linspace(0, max(0, size - (1 << 20)), SAMPLED_BLOCKS).astype(np.int64):
            f.seek(int(off)); h.update(f.read(1 << 20))
    return h.hexdigest()


def fast_identity(path, full=True):
    """Identity of a product: size, mtime, sampled-block sha256 and (full=True, the default) the complete sha256."""
    p = Path(path).resolve()
    st = p.stat()
    x = dict(path=str(p), bytes=st.st_size, mtime_ns=st.st_mtime_ns, sampled_sha256=_sampled_sha256(p, st.st_size))
    if full:
        x['sha256'] = sha(p)
    return x


def same_identity(recorded, deep=False):
    """Plain: size, mtime and sampled blocks agree. Deep: the complete sha256 agrees (refused if none was recorded)."""
    p = Path(recorded['path'])
    if not p.exists():
        return False
    st = p.stat()
    if st.st_size != recorded['bytes']:
        return False
    if deep:
        return 'sha256' in recorded and sha(p) == recorded['sha256']
    if st.st_mtime_ns != recorded['mtime_ns']:
        return 'sha256' in recorded and sha(p) == recorded['sha256']
    return 'sampled_sha256' not in recorded or _sampled_sha256(p, st.st_size) == recorded['sampled_sha256']


def code_identity(stage):
    mods = BASE_MODULES + STAGE_MODULES.get(stage, [])
    out = {m: sha(MODULE_DIR / f'{m}.py') for m in mods if (MODULE_DIR / f'{m}.py').exists()}
    out.update({str(p): sha(p) for p in STAGE_FILES.get(stage, [])})
    return out


def upstream_order(stage):
    """Upstream stages of `stage` in dependency order (each after its own upstream), without the stage itself."""
    out = []

    def visit(s):
        for u in UPSTREAM.get(s, []):
            visit(u)
            if u not in out:
                out.append(u)
    visit(stage)
    return out


def code_snapshot():
    """sha256 of every module of the package and of the reused files, taken when a process starts."""
    out = {p.stem: sha(p) for p in MODULE_DIR.glob('*.py')}
    out.update({str(p): sha(p) for ps in STAGE_FILES.values() for p in ps})
    return out


def environment():
    from importlib.metadata import version
    env = dict(python=platform.python_version(), numpy=np.__version__, host=socket.gethostname(),
               cuda_visible=os.environ.get('CUDA_VISIBLE_DEVICES'), cuda_order=os.environ.get('CUDA_DEVICE_ORDER'),
               card=os.environ.get('MLAXES_CARD'), unit=os.environ.get('MLAXES_UNIT'),
               invocation=os.environ.get('INVOCATION_ID'),
               threads={v: os.environ.get(v) for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS')})
    for pkg in ('scipy', 'pandas', 'pyarrow', 'torch', 'numba'):
        try:
            env[pkg] = version(pkg)
        except Exception:
            env[pkg] = None
    if 'torch' in sys.modules:
        torch = sys.modules['torch']
        env['torch_cuda'] = torch.version.cuda
        if torch.cuda.is_available():
            env['gpu'] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return env


def rss_gb():
    """Current RSS and anonymous RSS (GB) from /proc, and peak RSS (GB) from getrusage."""
    cur = anon = 0.0
    try:
        with open('/proc/self/status') as fh:
            for line in fh:
                if line.startswith('VmRSS:'):
                    cur = int(line.split()[1]) / 2 ** 20
                elif line.startswith('RssAnon:'):
                    anon = int(line.split()[1]) / 2 ** 20
    except OSError:
        pass
    return dict(rss=round(cur, 3), anon=round(anon, 3),
                peak=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 3))

# ------------------------------------------------------------------------------------------------------------ the store
class Store:
    """All paths, receipts and guards of one generation."""

    def __init__(self, gen):
        self.gen = gen
        self.out = Path(gen.out)
        self.receipts = self.out / 'receipts'
        self.progress_dir = self.out / 'progress'
        self.rc_dir = self.out / 'rc'
        self.locks = self.out / 'locks'
        self.test_read = self.out / 'test_read'
        for d in (self.out, self.receipts, self.progress_dir, self.rc_dir, self.locks, self.test_read):
            d.mkdir(parents=True, exist_ok=True)
        self.cfg = C.resolved_config(gen)
        self.args = {}
        self.code0 = code_snapshot()          # the code this process runs (receipts bind it, not a later edit)

    # paths
    def path(self, kind, *parts):
        base = dict(out=self.out, fast=Path(self.gen.fast), cold=Path(self.gen.cold))[kind]
        p = base.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def log_path(self, stage):
        return C.LOGS / f'{self.gen.name}_{stage}.log'

    def receipt_path(self, stage):
        return self.receipts / f'{stage}.done.json'

    def write_config(self):
        """resolved_config.json (documentation of the whole resolved configuration). A changed configuration is written
        beside the previous one (resolved_config.<sha12>.json keeps the old); receipts bind their own stage values."""
        p = self.out / 'resolved_config.json'
        if p.exists():
            old = json.loads(p.read_text())
            if (old.get('contract_sha256'), old.get('numerics_sha256')) == (self.cfg['contract_sha256'],
                                                                            self.cfg['numerics_sha256']):
                return p
            keep = self.out / f'resolved_config.{old.get("contract_sha256", "x")[:12]}_{old.get("numerics_sha256", "x")[:12]}.json'
            if not keep.exists():
                os.replace(p, keep)
        atomic_json(p, self.cfg)
        return p

    # receipts
    def write_receipt(self, stage, products, counts=None, split_sha256=None, checkpoints=None, extra=None,
                      started=None, input_files=None):
        require(stage in STAGES, f'unknown stage {stage}')
        modes = C.amendments_used()
        code = code_identity(stage)
        moved = sorted(m for m in code if self.code0.get(m) != code[m])
        require(not moved, f'{stage}: code changed while the stage ran ({moved}); rerun the stage')
        values, bsha = C.stage_binding(stage, self.gen, modes)
        ups = {u: sha(self.receipt_path(u)) for u in UPSTREAM.get(stage, []) if self.receipt_path(u).exists()}
        inputs = self.out / 'inputs.json'
        r = dict(stage=stage, generation=self.gen.name, smoke=self.gen.smoke, amendment_modes=modes,
                 placeholder=any(m != 'amended' for m in modes.values()),
                 binding_sha256=bsha, binding=values, contract_sha256=self.cfg['contract_sha256'],
                 numerics_sha256=self.cfg['numerics_sha256'], code=code,
                 inputs=(sha(inputs) if inputs.exists() else None), split_sha256=split_sha256, upstream=ups,
                 products={str(Path(p).resolve()): fast_identity(p) for p in products},
                 checkpoints={str(Path(p).resolve()): fast_identity(p) for p in (checkpoints or [])},
                 input_files={str(Path(p).resolve()): fast_identity(p) for p in (input_files or [])},
                 counts=clean(counts or {}), extra=clean(extra or {}), args=clean(self.args), environment=environment(),
                 memory=rss_gb(), pid=os.getpid(), started=started, completed=time.time(),
                 completed_local=time.strftime('%Y-%m-%d %H:%M:%S'))
        atomic_json(self.receipt_path(stage), r)
        return r

    def read_receipt(self, stage):
        p = self.receipt_path(stage)
        return json.loads(p.read_text()) if p.exists() else None

    def verify(self, stage, deep=False, recursive=True):
        """Raise StageRefused unless the stage receipt and every binding still hold; return the receipt."""
        r = self.read_receipt(stage)
        require(r is not None, f'{stage}: no receipt')
        require(r['generation'] == self.gen.name, f'{stage}: receipt of another generation')
        modes = r.get('amendment_modes', {})
        require(self.gen.smoke or all(m == 'amended' for m in modes.values()),
                f'{stage}: uncertified amendments in a production receipt')
        _, bsha = C.stage_binding(stage, self.gen, modes)
        require(bsha == r.get('binding_sha256'), f'{stage}: contract values it binds changed since the receipt')
        now = code_identity(stage)
        changed = sorted(m for m in set(now) | set(r['code']) if now.get(m) != r['code'].get(m))
        require(not changed, f'{stage}: code changed since the receipt: {changed}')
        inputs = self.out / 'inputs.json'
        if r.get('inputs') is not None:
            require(inputs.exists() and sha(inputs) == r['inputs'], f'{stage}: input identities changed')
            for k, v in json.loads(inputs.read_text()).items():
                if isinstance(v, dict) and 'path' in v and 'bytes' in v:
                    require(same_identity(v, deep=deep), f'{stage}: input {k} changed since the inventory ({v["path"]})')
        for p, ident in r.get('input_files', {}).items():
            require(same_identity(ident, deep=deep), f'{stage}: input file changed since the receipt: {p}')
        for u in UPSTREAM.get(stage, []):
            require(u in r['upstream'], f'{stage}: receipt lacks upstream {u}')
        for u, h in r['upstream'].items():
            require(self.receipt_path(u).exists() and sha(self.receipt_path(u)) == h, f'{stage}: upstream {u} changed')
            if recursive:
                self.verify(u, deep=deep, recursive=True)
        for p, ident in {**r['products'], **r.get('checkpoints', {})}.items():
            require(same_identity(ident, deep=deep), f'{stage}: product changed or missing: {p}')
        return r

    def done(self, stage):
        """True if a valid receipt exists (stale receipts are reported, never silently reused)."""
        try:
            self.verify(stage)
            return True
        except StageRefused as e:
            if self.read_receipt(stage) is not None:
                log(stage, f'existing receipt not reusable: {e}')
            return False

    # progress
    def progress(self, stage, total=None, unit='items', checkpoint=None, dependency=None):
        return Progress(self, stage, total, unit, checkpoint, dependency)

    # locks
    @contextlib.contextmanager
    def lock(self, stage):
        p = self.locks / f'{stage}.lock'
        with open(p, 'a') as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise StageRefused(f'{stage}: another process holds {p}')
            try:
                yield
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    # space
    def require_space(self, kind, need_bytes):
        base = dict(out=self.out, fast=Path(self.gen.fast), cold=Path(self.gen.cold))[kind]
        base.mkdir(parents=True, exist_ok=True)
        st = os.statvfs(base)
        free = st.f_bavail * st.f_frsize
        reserve = C.NUMERICS['reserve_bytes'][kind] if not self.gen.smoke else 1 << 30
        require(free - reserve >= need_bytes,
                f'{kind}: {need_bytes / 2**30:.1f} GB needed, {free / 2**30:.1f} GB free with {reserve / 2**30:.0f} GB '
                f'reserve at {base}')
        if kind == 'out':
            used = sum(f.stat().st_size for f in self.out.rglob('*') if f.is_file())
            require(used + need_bytes <= self.gen.root_cap_bytes,
                    f'out cap: {(used + need_bytes) / 2**30:.1f} GB would exceed {self.gen.root_cap_bytes / 2**30:.0f} GB')
        return free

    # test-access guard (R16, R42)
    def open_test_block(self, block, stage):
        """Claim the single read of one confirmation block; refuses before the claims freeze or on a second read."""
        require(block in CONFIRMATION_BLOCKS, f'unknown confirmation block {block}')
        require(stage in ('final_test', 'place_estimates', 'local_extensions', 'characterize'),
                f'{stage} may not open test rows')
        freeze = self.read_receipt('production_fit')
        require(freeze is not None and freeze.get('extra', {}).get('claims_freeze_sha256'),
                'test rows are closed until the claims freeze (end of production_fit)')
        self.verify('production_fit')
        marker = self.test_read / f'{block}.json'
        try:
            fd = os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            raise StageRefused(f'confirmation block {block} was already read ({marker})')
        with os.fdopen(fd, 'w') as f:
            json.dump(dict(block=block, stage=stage, claims_freeze_sha256=freeze['extra']['claims_freeze_sha256'],
                           opened=time.time(), pid=os.getpid()), f)
            f.flush(); os.fsync(f.fileno())
        return marker


def assert_partition_access(partition, stage, store=None, block=None):
    """Every reader of per-capture outcomes calls this before touching rows of a partition. Test rows (R16, R42) need a
    stage at or after final_test, and a confirmation block opened under the claims freeze that verifies now."""
    if partition != 'test':
        return
    require(store is not None and block is not None, f'{stage}: test rows need an opened confirmation block')
    require(stage in STAGES and STAGES.index(stage) >= STAGES.index('final_test'),
            f'{stage}: test rows are readable only from final_test on')
    marker = store.test_read / f'{block}.json'
    require(marker.exists(), f'{stage}: confirmation block {block} not opened')
    freeze = store.verify('production_fit')
    require(json.loads(marker.read_text()).get('claims_freeze_sha256') == freeze.get('extra', {}).get('claims_freeze_sha256'),
            f'{stage}: block {block} was opened under another claims freeze')


class Progress:
    """progress/<stage>.json: state, done/total, unit, throughput, elapsed, ETA, PID, unit, log, checkpoint, dependency."""

    def __init__(self, store, stage, total, unit, checkpoint, dependency):
        self.s, self.stage, self.total, self.unit = store, stage, total, unit
        self.checkpoint, self.dependency = checkpoint, dependency
        self.t0 = time.time(); self.last = 0.0; self.done = 0; self.extra = {}
        self.path = store.progress_dir / f'{stage}.json'

    def __enter__(self):
        self.write('running', force=True)
        return self

    def update(self, done=None, add=None, force=False, **extra):
        if done is not None:
            self.done = done
        if add is not None:
            self.done += add
        self.extra.update(extra)
        self.write('running', force=force)

    def write(self, state, force=False):
        now = time.time()
        if not force and now - self.last < C.NUMERICS['progress_every_s']:
            return
        self.last = now
        el = now - self.t0
        rate = self.done / el if el > 0 else None
        eta = (self.total - self.done) / rate if (rate and self.total) else None
        atomic_json(self.path, dict(stage=self.stage, generation=self.s.gen.name, state=state, done=self.done,
                                    total=self.total, unit=self.unit, throughput_per_s=rate, elapsed_s=el,
                                    eta_s=eta, pid=os.getpid(), unit_name=os.environ.get('MLAXES_UNIT'),
                                    log=str(self.s.log_path(self.stage)), checkpoint=self.checkpoint,
                                    dependency=self.dependency, memory=rss_gb(), updated=now,
                                    updated_local=time.strftime('%Y-%m-%d %H:%M:%S'), extra=clean(self.extra)))

    def __exit__(self, exc_type, exc, tb):
        self.write('failed' if exc_type else 'done', force=True)
        return False
