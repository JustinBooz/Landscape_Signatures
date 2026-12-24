"""Input-bound run directories, resumable units and operation timing.

A run directory belongs to exactly one binding: the instrument source, the
contract digest, the source/catalogue identity and the roster. Reopening it
with any of these changed is refused; nothing is overwritten or upgraded.
Timing is kept beside the results, never inside the bound payloads, so an
interrupted and an uninterrupted run produce identical scientific bytes.
"""
from __future__ import annotations

import fcntl
import hashlib
import io
import json
import math
import os
import re
import resource
import stat
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .contract import canonical, digest

RUN_SCHEMA = 'landscape_qualification.city_run/1-provisional'


class ChangedInputError(RuntimeError):
    """The run directory was produced from different source or inputs, or they changed during the run."""


class WriterBusyError(RuntimeError):
    """Another process or object holds the exclusive writer lock of the run directory."""


def runtime():
    import platform
    import scipy
    return {'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__}


def code_hashes():
    """Digests of the city source. Under the supervised worker these are the digests of the bytes that were
    compiled (the loader verifies and executes the same bytes); otherwise the files on disk now."""
    executed = getattr(globals().get('__loader__'), 'executed_sha256', None)
    if executed is not None:
        return dict(sorted(executed.items()))
    here = Path(__file__).parent
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(here.glob('*.py')) if not p.name.startswith('test_')}


class ResourceBoundError(RuntimeError):
    """A declared row, byte, memory, volume, duration or replay bound would be exceeded."""


MAX_RUN_RECEIPT_BYTES = 1 << 20          # checked on the open file before any byte is read
MAX_UNIT_RECEIPT_BYTES = 4096
KINDS = ('features', 'units', 'summary', 'timing', 'invocations')
_KEY = re.compile(r'[A-Za-z0-9_]{1,200}\Z')
DEFAULT_LIMITS = {'max_checkpoint_bytes': 64 << 20, 'max_output_bytes': 1 << 30, 'min_free_bytes': 1 << 30,
                  'planned_output_bytes': 0, 'max_wall_s': 3600.0, 'max_invocations': 8,
                  'max_cumulative_wall_s': 4 * 3600.0}


_LIMIT_DOMAINS = {'max_checkpoint_bytes': (int, 1), 'max_output_bytes': (int, 1), 'min_free_bytes': (int, 0),
                  'planned_output_bytes': (int, 0), 'max_wall_s': (float, 0.0), 'max_invocations': (int, 1),
                  'max_cumulative_wall_s': (float, 0.0)}
INVOCATION_SCHEMA = 'landscape_qualification.city_invocation/1'
END_STATES = ('published', 'overrun')


def finite_duration(value, label, low=0.0, high=math.inf):
    """A real, finite number of seconds within [low, high]; anything else is malformed accounting."""
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ChangedInputError(f'Malformed retained accounting: {label} = {value!r}')
    return float(value)


def validate_limits(limits):
    """Exact names, exact types and finite admissible ranges, at the public directory boundary."""
    limits = dict(limits or {})
    unknown = set(limits) - set(DEFAULT_LIMITS)
    if unknown:
        raise ValueError(f'Unknown run limits: {sorted(unknown)}')
    out = {**DEFAULT_LIMITS, **limits}
    for name, (kind, low) in _LIMIT_DOMAINS.items():
        value = out[name]
        if kind is int:
            ok = type(value) is int and low <= value < 1 << 62
        else:
            ok = type(value) in (int, float) and math.isfinite(value) and value >= low and value < 1e9
            value = float(value) if ok else value
        if not ok:
            raise ValueError(f'Run limit {name} = {value!r} is outside its domain')
        out[name] = value
    if out['max_wall_s'] <= 0 or out['max_cumulative_wall_s'] <= 0:
        raise ValueError('Duration limits must be positive')
    return out


def host_available_bytes():
    """MemAvailable of the host (None where /proc/meminfo is unavailable)."""
    try:
        with open('/proc/meminfo') as handle:
            for line in handle:
                if line.startswith('MemAvailable:'):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def process_io():
    """Cumulative byte counters of this process, including everything nested readers do."""
    out = {}
    try:
        with open('/proc/self/io') as handle:
            for line in handle:
                name, value = line.split(':')
                out[name] = int(value)
    except OSError:
        pass
    return out


def _identity(status):
    return status.st_dev, status.st_ino


class RunDirectory:
    """One writer owns one directory *inode* from open to close.

    Ownership is an advisory lock on the directory itself, not on a file inside it, so renaming or replacing a
    lock file cannot admit a second writer. Every read and write goes through descriptors opened relative to the
    owned directory and first checks that the path still names that inode on the pinned device; a replaced
    directory is refused, never written into. Reads never create anything, and nothing works after ``close``.
    Receipt and checkpoint sizes are checked on the open descriptor before a byte is read. Writes are bounded by
    an output allocation and a free-space floor of the mounted volume, and are followed by a directory sync.

    These are checks for cooperative workers on one host. They are not a security boundary against a process
    that deliberately defeats them, and advisory locks do not bind programs that ignore them.
    """

    def __init__(self, path, binding, drift=None, *, limits=None):
        self.path = Path(path)
        self.binding = json.loads(canonical(binding))
        self.binding_sha256 = digest(self.binding)
        self.limits = validate_limits(limits)
        self.allowance_s, self._ended = None, False
        self._drift, self._fd, self._folders, self.drift_checks = drift, None, {}, 0
        self.io = {'ownership_checks': 0, 'receipt_reads': 0, 'receipt_bytes_read': 0, 'checkpoint_reads': 0,
                   'checkpoint_bytes_read': 0, 'writes': 0, 'bytes_written': 0, 'directory_syncs': 0}
        self._started, self.invocation = time.monotonic(), None
        expected = {'schema': RUN_SCHEMA, 'binding': self.binding, 'binding_sha256': self.binding_sha256}
        self.path.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            os.close(fd)
            raise WriterBusyError('Another writer owns this run directory') from error
        except BaseException:
            os.close(fd)
            raise
        self._fd, self._pinned = fd, _identity(os.fstat(fd))
        try:
            self._owned()
            names = os.listdir(fd)
            fresh = 'run_receipt.json' not in names
            if fresh and names:
                raise ChangedInputError('Refusing to adopt a non-empty directory that has no run receipt')
            self._space(self.limits['planned_output_bytes'])
            if fresh:
                self._write(fd, 'run_receipt.json', (json.dumps(expected, indent=1, sort_keys=True) + '\n').encode())
            recorded = json.loads(self._read(fd, 'run_receipt.json', MAX_RUN_RECEIPT_BYTES, 'receipt'))
            body = recorded.get('binding') if isinstance(recorded, dict) else None
            if not isinstance(body, dict) or digest(body) != recorded.get('binding_sha256'):
                raise ChangedInputError('Run receipt body does not match its own digest')
            if recorded != expected:
                changed = sorted(k for k in set(self.binding) | set(body) if self.binding.get(k) != body.get(k))
                raise ChangedInputError(f'Run directory is bound to different inputs ({", ".join(changed) or "schema"}); '
                                        'use a new directory')
            self._begin_invocation()
        except BaseException:
            self.close()
            raise

    # ------------------------------------------------------------------ ownership
    def _owned(self):
        """The open directory must still be what the path names. Checked on every read and write."""
        if self._fd is None:
            raise WriterBusyError('Run directory is closed')
        self.io['ownership_checks'] += 1
        try:
            current = _identity(os.stat(self.path, follow_symlinks=False))
        except FileNotFoundError:
            current = None
        if current != self._pinned or _identity(os.fstat(self._fd)) != self._pinned:
            raise ChangedInputError('Run directory was moved or replaced while it was owned; nothing was written')

    def _folder(self, kind, create):
        if kind not in KINDS:
            raise ValueError(f'Undeclared checkpoint kind: {kind}')
        self._owned()
        if kind not in self._folders:
            try:
                fd = os.open(kind, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=self._fd)
            except FileNotFoundError:
                if not create:
                    return None
                os.mkdir(kind, 0o700, dir_fd=self._fd)
                self._sync(self._fd)
                fd = os.open(kind, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=self._fd)
            self._folders[kind] = (fd, _identity(os.fstat(fd)))
        fd, pinned = self._folders[kind]
        try:
            current = _identity(os.stat(kind, dir_fd=self._fd, follow_symlinks=False))
        except FileNotFoundError:
            current = None
        if current != pinned or pinned[0] != self._pinned[0]:
            raise ChangedInputError(f'Checkpoint folder {kind} was replaced or lies on another volume')
        return fd

    def _sync(self, fd):
        os.fsync(fd)
        self.io['directory_syncs'] += 1

    def _space(self, size):
        if self.io['bytes_written'] + size > self.limits['max_output_bytes']:
            raise ResourceBoundError(f"Output allocation of {self.limits['max_output_bytes']} bytes would be exceeded")
        volume = os.fstatvfs(self._fd)
        if volume.f_bavail * volume.f_frsize - size < self.limits['min_free_bytes']:
            raise ResourceBoundError('Writing would leave the output volume below its declared free-space floor')

    def elapsed(self):
        return time.monotonic() - self._started

    def check_deadline(self):
        """This invocation may use the smaller of its own limit and what is left of the cumulative limit."""
        allowance = self.limits['max_wall_s'] if self.allowance_s is None else self.allowance_s
        if self.elapsed() > allowance:
            raise ResourceBoundError(f'Whole-operation duration limit reached ({allowance:.6f} s allowed for this invocation, the '
                                     'smaller of its own limit and the remaining cumulative allowance); completed '
                                     'checkpoints remain resumable')

    # ------------------------------------------------------------------ bounded file access
    def _read(self, folder, name, limit, counter):
        """Bytes of a regular file of at most ``limit`` bytes, or None if absent. Size is checked before reading."""
        try:
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=folder)
        except FileNotFoundError:
            return None
        try:
            status = os.fstat(fd)
            if not stat.S_ISREG(status.st_mode) or status.st_dev != self._pinned[0]:
                raise ChangedInputError(f'{name} is not a regular file of the run directory')
            if status.st_size > limit:
                raise ResourceBoundError(f'{name} holds {status.st_size} bytes, above its bound of {limit}')
            parts, remaining = [], status.st_size
            while remaining:
                part = os.read(fd, min(remaining, 8 << 20))
                if not part:
                    break
                parts.append(part)
                remaining -= len(part)
            if remaining or os.read(fd, 1):
                raise ChangedInputError(f'{name} changed size while it was read')
        finally:
            os.close(fd)
        data = b''.join(parts)
        self.io[f'{counter}_reads'] += 1
        self.io[f'{counter}_bytes_read'] += len(data)
        return data

    def _write(self, folder, name, data, exclusive=False):
        if len(data) > self.limits['max_checkpoint_bytes']:
            raise ResourceBoundError(f'{name} would hold {len(data)} bytes, above the checkpoint bound')
        self._space(len(data))
        temp = f'.{name}.{os.getpid()}.tmp'
        try:
            os.unlink(temp, dir_fd=folder)
        except FileNotFoundError:
            pass
        fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=folder)
        try:
            view = memoryview(data)
            while view:
                view = view[os.write(fd, view):]
            os.fsync(fd)
        finally:
            os.close(fd)
        if exclusive:
            os.link(temp, name, src_dir_fd=folder, dst_dir_fd=folder)        # fails if the name exists
            os.unlink(temp, dir_fd=folder)
        else:
            os.replace(temp, name, src_dir_fd=folder, dst_dir_fd=folder)
        self._sync(folder)
        self.io['writes'] += 1
        self.io['bytes_written'] += len(data)

    # ------------------------------------------------------------------ replay policy
    def _begin_invocation(self):
        """Every successful open is one invocation. Replays are finite and their wall time is cumulative.

        Retained records are validated completely: exact fields, schema, contiguous invocation numbers, a
        finite positive claim and a finite non-negative duration. An invocation without an end record
        (a crash) keeps the finite charge of its claim. This invocation is granted the smaller of the
        per-invocation limit and the remaining cumulative allowance, and that grant is enforced at every
        checkpoint and at publication.
        """
        folder = self._folder('invocations', create=True)
        # A process killed inside a write leaves only its own dot-prefixed temporary file; it is never read.
        names = sorted(n for n in os.listdir(folder) if not (n.startswith('.') and n.endswith('.tmp')))
        started = [n for n in names if n.startswith('started_')]
        ended = [n for n in names if n.startswith('finished_')]
        if (started != [f'started_{i:03d}.json' for i in range(len(started))]
                or set(names) - set(started) - set(ended)
                or not set(ended) <= {n.replace('started_', 'finished_') for n in started}):
            raise ChangedInputError('Malformed retained accounting: unexpected invocation records')
        spent = 0.0
        for index, name in enumerate(started):
            claim = self._record(folder, name, {'schema', 'invocation', 'pid', 'claim_wall_s'}, index)
            granted = finite_duration(claim['claim_wall_s'], 'claim_wall_s', low=0.0, high=1e9)
            if type(claim['pid']) is not int or claim['pid'] <= 0 or granted <= 0:
                raise ChangedInputError('Malformed retained accounting: invocation claim')
            end_name = name.replace('started_', 'finished_')
            if end_name in ended:
                end = self._record(folder, end_name, {'schema', 'invocation', 'wall_s', 'state'}, index)
                if end['state'] not in END_STATES:
                    raise ChangedInputError('Malformed retained accounting: invocation end state')
                spent += finite_duration(end['wall_s'], 'wall_s', low=0.0, high=1e9)
            else:
                spent += granted                          # crashed or killed: the finite charge of its claim
        if len(started) >= self.limits['max_invocations']:
            raise ResourceBoundError(f"Replay limit of {self.limits['max_invocations']} invocations is exhausted; "
                                     'a further attempt needs a newly reviewed run directory')
        remaining = self.limits['max_cumulative_wall_s'] - spent
        if remaining <= 0:
            raise ResourceBoundError('Cumulative duration limit over all invocations is exhausted')
        self.invocation, self.prior_invocations, self.prior_wall_s = len(started), len(started), spent
        self.allowance_s = min(self.limits['max_wall_s'], remaining)
        self._write(folder, f'started_{self.invocation:03d}.json',
                    (json.dumps({'schema': INVOCATION_SCHEMA, 'invocation': self.invocation, 'pid': os.getpid(),
                                 'claim_wall_s': self.allowance_s}, allow_nan=False) + '\n').encode(), exclusive=True)

    def _record(self, folder, name, fields, index):
        data = self._read(folder, name, MAX_UNIT_RECEIPT_BYTES, 'receipt')
        try:
            record = json.loads(data, parse_constant=lambda token: math.nan)
        except (ValueError, TypeError) as error:
            raise ChangedInputError(f'Malformed retained accounting: {name}') from error
        if (not isinstance(record, dict) or set(record) != fields or record['schema'] != INVOCATION_SCHEMA
                or type(record['invocation']) is not int or record['invocation'] != index):
            raise ChangedInputError(f'Malformed retained accounting: {name}')
        return record

    def _end(self, state):
        """Record the end of this invocation once, with its real duration."""
        if self._ended or self.invocation is None:
            return
        wall = finite_duration(self.elapsed(), 'elapsed', high=1e9)
        self._write(self._folder('invocations', create=True), f'finished_{self.invocation:03d}.json',
                    (json.dumps({'schema': INVOCATION_SCHEMA, 'invocation': self.invocation, 'wall_s': wall,
                                 'state': state}, allow_nan=False) + '\n').encode(), exclusive=True)
        self._ended = True

    def publish_timing(self, report):
        """Timing report of this invocation, then its end record. An invocation that outran its allowance
        is recorded as an overrun with its real duration and is not published as complete."""
        self._owned()
        if self.elapsed() > self.allowance_s:
            self._end('overrun')
            self.check_deadline()
        self.check_drift()
        data = (json.dumps(report, indent=1) + '\n').encode()
        self._write(self._folder('timing', create=True), f'invocation_{self.invocation:03d}.json', data)
        if self.elapsed() > self.allowance_s:
            self._end('overrun')
            self.check_deadline()
        self._end('published')

    def close(self):
        """Release ownership. An invocation that was not published has no end record and keeps the full
        charge of its claim, exactly like a crashed one; closing never writes."""
        for fd, _ in self._folders.values():
            os.close(fd)
        self._folders = {}
        if self._fd is not None:
            fcntl.flock(self._fd, fcntl.LOCK_UN)
            os.close(self._fd)
            self._fd = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def check_drift(self):
        """Ownership, duration, inputs, source and code must still hold. Called before every checkpoint write."""
        self._owned()
        self.check_deadline()
        self.drift_checks += 1
        if self._drift is not None:
            current = json.loads(canonical(self._drift()))
            if current != self.binding:
                changed = sorted(k for k in set(current) | set(self.binding) if current.get(k) != self.binding.get(k))
                raise ChangedInputError(f'Inputs drifted during the run ({", ".join(changed)}); stopping at the last '
                                        'completed checkpoint')

    @staticmethod
    def _names(key, suffix):
        if not isinstance(key, str) or not _KEY.match(key):
            raise ValueError(f'Unsafe checkpoint key: {key!r}')
        return f'{key}.{suffix}', f'{key}.receipt.json'

    def _load(self, kind, key, suffix, inputs):
        """Bytes of a completed unit, None if absent; a unit of other inputs or with changed bytes is an error."""
        name, receipt = self._names(key, suffix)
        folder = self._folder(kind, create=False)          # a read never creates state
        if folder is None:
            return None
        stored = self._read(folder, receipt, MAX_UNIT_RECEIPT_BYTES, 'receipt')
        if stored is None:
            return None                                   # an interrupted write leaves no receipt: recompute
        record = json.loads(stored)
        size = record.get('bytes') if isinstance(record, dict) else None
        if type(size) is not int or not 0 <= size <= self.limits['max_checkpoint_bytes']:
            raise ChangedInputError(f'Checkpoint {kind}/{key} has no admissible recorded size')
        try:
            data = self._read(folder, name, size, 'checkpoint')
        except ResourceBoundError as error:                # larger than its own receipt says: changed, not big
            raise ChangedInputError(f'Checkpoint {kind}/{key} does not match its receipt or inputs') from error
        if (data is None or len(data) != size or record.get('binding_sha256') != self.binding_sha256
                or record.get('inputs_sha256') != digest(inputs)
                or hashlib.sha256(data).hexdigest() != record.get('sha256')):
            raise ChangedInputError(f'Checkpoint {kind}/{key} does not match its receipt or inputs')
        return data

    def _store(self, kind, key, suffix, inputs, data):
        name, receipt = self._names(key, suffix)
        self.check_drift()
        folder = self._folder(kind, create=True)
        self._write(folder, name, data)
        self._write(folder, receipt, (json.dumps({'binding_sha256': self.binding_sha256, 'inputs_sha256': digest(inputs),
                                                  'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)},
                                                 sort_keys=True) + '\n').encode())

    def load_json(self, kind, key, inputs):
        data = self._load(kind, key, 'json', inputs)
        return None if data is None else json.loads(data)

    def store_json(self, kind, key, inputs, value):
        self._store(kind, key, 'json', inputs, (json.dumps(value, indent=1, sort_keys=True, allow_nan=False) + '\n').encode())

    def load_arrays(self, kind, key, inputs):
        data = self._load(kind, key, 'npz', inputs)
        if data is None:
            return None
        with np.load(io.BytesIO(data), allow_pickle=False) as archive:
            return {name: archive[name] for name in archive.files}

    def store_arrays(self, kind, key, inputs, arrays):
        buffer = io.BytesIO()
        np.savez(buffer, **arrays)
        self._store(kind, key, 'npz', inputs, buffer.getvalue())


class OperationTimer:
    """Wall, process CPU and peak RSS per named stage of a complete operation.

    ``scope`` states what was timed. Totals of a synthetic fixture describe the
    fixture only: ``forecast`` refuses to scale them to a production roster.
    """
    STAGES = ('preflight', 'open', 'metadata', 'read', 'features', 'checkpoint_write', 'read_back', 'donor_construction',
              'unit_read', 'transform_fit', 'readout_fit', 'evaluate', 'summary', 'publication', 'closure')

    def __init__(self, scope):
        self.scope, self.totals, self.events = scope, {}, []
        self._began = (time.perf_counter(), time.process_time(), process_io())

    @contextmanager
    def stage(self, name, rows=0, key=None):
        if name not in self.STAGES:
            raise ValueError(f'Undeclared timing stage: {name}')
        wall, cpu = time.perf_counter(), time.process_time()
        try:
            yield
        finally:
            entry = self.totals.setdefault(name, {'calls': 0, 'rows': 0, 'wall_s': 0.0, 'cpu_s': 0.0})
            dw, dc = time.perf_counter() - wall, time.process_time() - cpu
            entry['calls'] += 1
            entry['rows'] += rows
            entry['wall_s'] += dw
            entry['cpu_s'] += dc
            if key is not None:
                self.events.append({'stage': name, 'key': key, 'rows': rows, 'wall_s': dw, 'cpu_s': dc})

    def report(self):
        usage, now = resource.getrusage(resource.RUSAGE_SELF), process_io()
        staged = sum(v['wall_s'] for v in self.totals.values())
        wall = time.perf_counter() - self._began[0]
        return {'scope': self.scope, 'stages': self.totals, 'events': self.events,
                'peak_rss_kib': usage.ru_maxrss,
                # Whole interval since this timer was created: stages are a subset of it, never the total.
                'since_timer_start': {'wall_s': wall, 'cpu_s': time.process_time() - self._began[1],
                                      'wall_s_outside_named_stages': wall - staged,
                                      'process_io_bytes': {k: now[k] - self._began[2].get(k, 0) for k in now}},
                'process_lifetime': {'user_cpu_s': usage.ru_utime, 'system_cpu_s': usage.ru_stime,
                                     'block_input_ops': usage.ru_inblock, 'block_output_ops': usage.ru_oublock,
                                     'process_io_bytes': now},
                'gpu': 'not used',
                'note': 'Totals of one process for the stated scope. Interpreter start, imports, contract and '
                        'approval loading and source construction happen before this timer unless the caller '
                        'reports them; stage counters are not a complete cost and synthetic timings are not a '
                        'production cost.'}

    def forecast(self, operations):
        """Scale measured per-operation cost to a complete roster. Development measurements only."""
        if self.scope != 'development':
            raise ValueError(f'A {self.scope} timing cannot forecast production cost')
        per = {name: v['wall_s'] / v['calls'] for name, v in self.totals.items() if v['calls']}
        missing = sorted(set(operations) - set(per))
        if missing:
            raise ValueError(f'No measurement for stages: {missing}')
        seconds = {name: per[name] * count for name, count in operations.items()}
        return {'wall_s_by_stage': seconds, 'wall_s': sum(seconds.values()),
                'admission_wall_s': 1.30 * sum(seconds.values()),
                'note': 'Per-call means times declared operation counts; 1.30 is the campaign admission factor.'}
