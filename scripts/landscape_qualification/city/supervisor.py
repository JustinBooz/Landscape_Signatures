"""Hard external supervision of one bounded city operation, with a durable complete cost record.

The supervisor is a separate process from the worker that reads the source. It

* validates the job document, its digest and the resource profile before anything is opened;
* reads the city source once, and hands the worker exactly those bytes through a nameless read-only file. The
  worker's loader verifies the bundle digest and compiles the same bytes it verified, so there is no interval
  between hashing code and importing it (``python -I -B``, no path entries, no bytecode);
* launches the worker in its own session with kernel limits (address space, CPU seconds, file size, open
  files, no core) and a scrubbed single-thread environment;
* samples the worker and the host, and kills the whole process group on the first breach: wall deadline,
  resident memory, host available memory, volume free space. The deadline is the smaller of the per-attempt
  limit and what is left of the cumulative limit, less a reserve for closing the attempt;
* pins the supervision directory by descriptor: every read, write and listing goes through it, and a
  renamed, replaced or removed directory is refused before anything further is read, written or launched;
* counts attempts finitely. A claim is written before launch. Retained claim, end and closure records are
  validated exactly and against each other before a new claim (see ``ledger``). An attempt is charged its
  durable elapsed time from the closure record; without a closure, the larger of grant and recorded charge;
  without an end record, the grant;
* after the worker is reaped, writes the attempt record: kernel-reported CPU, peak memory and block I/O of the
  whole worker lifetime, the worker's own stage report (which includes its publication and closure stages),
  sampled extremes, output inventory and digests, and the supervisor's own phases. A final closure record
  holds the cost of writing the attempt record, the durable elapsed total and the final state: an attempt
  whose durable total exceeds its grant is an overrun. The one cost not on disk is the write of that last,
  fixed-size closure record.

Limits of this supervision, stated: memory and host floors are enforced at sample intervals, not by a cgroup;
between two samples only the address-space limit is hard. The supervisor's own code is the trust root and is
not verified by anything outside it.

Actual sources are closed here, independently of ``contract.REAL_ROWS_ENABLED``: see ``ACTUAL_ADMISSION``.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import resource
import signal
import subprocess
import sys
import time
from pathlib import Path

from .receipts import ChangedInputError, ResourceBoundError, finite_duration, host_available_bytes

JOB_SCHEMA = 'landscape_qualification.city_job/1-proposed'
ATTEMPT_SCHEMA = 'landscape_qualification.city_supervised_attempt/1'
PACKAGE = 'scripts.landscape_qualification.city'
GIB = 1 << 30
MAX_JOB_BYTES, MAX_RECORD_BYTES, MAX_DOCUMENT_BYTES = 1 << 16, 1 << 20, 64 << 20
SYNTHETIC_FIXTURE, ACTUAL = 'synthetic_fixture', 'actual'

#: Floors of an eventual actual admission. They are minima: a profile for actual data may raise, never lower them.
ACTUAL_FLOORS = {'min_volume_free_bytes': 40 * GIB, 'min_host_available_running_bytes': 24 * GIB,
                 'min_host_available_entry_bytes': 28 * GIB}
_COMMON = {'max_worker_rss_bytes': 8 * GIB, 'max_worker_address_space_bytes': 24 * GIB, 'max_file_bytes': 128 << 20,
           'max_open_files': 256, 'max_cpu_s': 3600, 'max_attempt_wall_s': 3600.0, 'max_attempts': 8,
           'max_cumulative_wall_s': 14400.0, 'closure_reserve_s': 5.0, 'sample_interval_s': 0.1}
PROFILES = {
    # Small numbers that let generated tests exercise every bound. NOT resource evidence for actual data.
    'generated_engineering': {**_COMMON, 'min_volume_free_bytes': 1 * GIB, 'min_host_available_running_bytes': 2 * GIB,
                              'min_host_available_entry_bytes': 3 * GIB, 'max_worker_rss_bytes': 2 * GIB,
                              'max_worker_address_space_bytes': 12 * GIB, 'max_cpu_s': 600,
                              'max_attempt_wall_s': 300.0, 'max_attempts': 4, 'max_cumulative_wall_s': 900.0,
                              'closure_reserve_s': 2.0, 'sample_interval_s': 0.05},
    # Declared for an eventual actual admission; never exercised, because actual jobs are refused.
    'actual_admission': {**_COMMON, **ACTUAL_FLOORS}}
_INT_FIELDS = ('min_volume_free_bytes', 'min_host_available_running_bytes', 'min_host_available_entry_bytes',
               'max_worker_rss_bytes', 'max_worker_address_space_bytes', 'max_file_bytes', 'max_open_files',
               'max_cpu_s', 'max_attempts')

#: What an actual job would have to carry, and why it is refused today. Nothing here is invented content:
#: each entry names a contract that another owner supplies.
ACTUAL_ADMISSION = {
    'open': False,
    'separate_from_fixture_classification': 'A synthetic job must not carry a purpose admission; an actual job '
                                            'must carry one. Neither implies the other.',
    'missing_contracts': [
        'root exposure projection: per-row purpose and exposure class for the city rows (the C0/purpose roster)',
        'place, capture and dependence identities for those rows (captures are not established visits)',
        'metadata-only footer admission of the actual shards: row-group sizes, global_index statistics, columns',
        'decision whether transient decode-and-discard of non-admitted rows in a shared row group is permitted',
        'independent source and resource admission by Codex against the actual_admission profile',
        'contract.REAL_ROWS_ENABLED, which this package does not change']}


def validate_profile(name, overrides=None):
    """A complete resource profile. Unknown names, wrong types and non-finite values are refused; the actual
    profile cannot go below the 40 GiB volume / 24 GiB running / 28 GiB entry floors."""
    if name not in PROFILES:
        raise ValueError(f'Unknown resource profile: {name!r}')
    overrides = dict(overrides or {})
    unknown = set(overrides) - set(_COMMON) - set(ACTUAL_FLOORS)
    if unknown:
        raise ValueError(f'Unknown profile fields: {sorted(unknown)}')
    profile = {**PROFILES[name], **overrides}
    for key, value in profile.items():
        if key in _INT_FIELDS:
            ok = type(value) is int and 1 <= value < 1 << 62
        else:
            ok = type(value) in (int, float) and math.isfinite(value) and 0 < value < 1e9
        if not ok:
            raise ValueError(f'Profile field {key} = {value!r} is outside its domain')
    if profile['min_host_available_entry_bytes'] < profile['min_host_available_running_bytes']:
        raise ValueError('The entry floor of host memory cannot be below the running floor')
    if profile['closure_reserve_s'] >= profile['max_attempt_wall_s']:
        raise ValueError('The closure reserve must be smaller than the attempt limit')
    if name == 'actual_admission':
        for key, floor in ACTUAL_FLOORS.items():
            if profile[key] < floor:
                raise ValueError(f'{key} cannot be below its actual-admission floor of {floor} bytes')
    return {'name': name, **profile,
            'resource_evidence': ('declared for an eventual actual admission; unexercised' if name == 'actual_admission'
                                  else 'generated test limits; not actual resource evidence')}


def entry_check(profile, host_available, volume_free):
    """Queue-entry floors, as a pure function of two measurements."""
    if host_available is None or host_available < profile['min_host_available_entry_bytes']:
        raise ResourceBoundError(f'Host available memory {host_available} is below the entry floor of '
                                 f"{profile['min_host_available_entry_bytes']} bytes")
    if volume_free < profile['min_volume_free_bytes']:
        raise ResourceBoundError(f'Output volume has {volume_free} free bytes, below the floor of '
                                 f"{profile['min_volume_free_bytes']}")


def running_breach(profile, elapsed, deadline, rss, host_available, volume_free):
    """First breached running bound, or None. Pure, so every branch is testable without a real breach."""
    if elapsed > deadline:
        return 'killed_wall'
    if rss is not None and rss > profile['max_worker_rss_bytes']:
        return 'killed_rss'
    if host_available is not None and host_available < profile['min_host_available_running_bytes']:
        return 'killed_host_memory'
    if volume_free < profile['min_volume_free_bytes']:
        return 'killed_volume'
    return None


def bounded_bytes(path, limit, expected_sha256=None):
    """Whole content of a small regular file through one descriptor, refused above ``limit`` before reading."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        size = os.fstat(fd).st_size
        if size > limit:
            raise ResourceBoundError(f'{Path(path).name} holds {size} bytes, above its bound of {limit}')
        data = b''
        while len(data) <= limit:
            part = os.read(fd, limit + 1 - len(data))
            if not part:
                break
            data += part
    finally:
        os.close(fd)
    if len(data) > limit:
        raise ResourceBoundError(f'{Path(path).name} grew past its bound while being read')
    if expected_sha256 is not None and hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ChangedInputError(f'{Path(path).name} differs from its expected digest')
    return data


_JOB_FIELDS = {'schema', 'kind', 'profile', 'graph_root', 'bank_root', 'roles', 'roster', 'run_root',
               'lineage_plan_sha256', 'approval_sha256', 'contract', 'lineage', 'approval'}
_ROSTER_FIELDS = {'content_rank', 'l2', 'max_iter', 'batch_rows', 'pair_batch', 'max_images', 'max_triplets',
                  'max_content_nnz', 'max_rss_gib', 'min_host_available_gib', 'max_payload_mib_per_image',
                  'max_checkpoint_mib', 'max_output_gib', 'min_volume_free_gib', 'max_wall_s', 'max_invocations',
                  'max_cumulative_wall_s', 'seed', 'min_train_triplets', 'min_test_triplets', 'min_test_units',
                  'transfer'}


def validate_job(job):
    """Exact shape of a job. An actual job is refused here, before any source path is touched."""
    if not isinstance(job, dict) or job.get('schema') != JOB_SCHEMA:
        raise ValueError('Not a city job document')
    kind = job.get('kind')
    if kind == ACTUAL or 'purpose_admission' in job:
        raise PermissionError('Actual city sources are closed in this package. Missing: '
                              + '; '.join(ACTUAL_ADMISSION['missing_contracts']))
    if kind != SYNTHETIC_FIXTURE or set(job) != _JOB_FIELDS:
        raise ValueError('Job fields differ from the generated-fixture job schema')
    if job['profile'] != 'generated_engineering':
        raise ValueError('A generated job runs under the generated_engineering profile only')
    for key in ('graph_root', 'bank_root', 'run_root'):
        if not isinstance(job[key], str) or not os.path.isabs(job[key]):
            raise ValueError(f'Job path {key} must be absolute')
    for key in ('contract', 'lineage', 'approval'):
        entry = job[key]
        if (not isinstance(entry, dict) or set(entry) != {'path', 'file_sha256', 'bytes'}
                or not os.path.isabs(str(entry['path'])) or type(entry['bytes']) is not int
                or not 0 < entry['bytes'] <= MAX_DOCUMENT_BYTES):
            raise ValueError(f'Job document entry {key} is malformed or above its size bound')
    if not isinstance(job['roles'], list) or job['roles'] != ['development']:
        raise PermissionError('Only development rows of a generated fixture can be supervised here')
    if not isinstance(job['roster'], dict) or set(job['roster']) - _ROSTER_FIELDS:
        raise ValueError('Job roster carries fields outside the engineering parameters')
    return job


def code_bundle():
    """(bundle bytes, bundle SHA-256, per-file SHA-256) of the city source, each file read once."""
    here = Path(__file__).parent
    files = {p.name: p.read_bytes().decode() for p in sorted(here.glob('*.py')) if not p.name.startswith('test_')}
    data = json.dumps(files, sort_keys=True).encode()
    return data, hashlib.sha256(data).hexdigest(), {n: hashlib.sha256(t.encode()).hexdigest() for n, t in files.items()}


#: Runs in the worker before anything of the package exists. It verifies the bundle and serves modules from the
#: verified bytes. Kept here so that it is part of the supervisor source that the attempt record identifies.
BOOTSTRAP = r'''
import hashlib, importlib.abc, importlib.util, json, os, sys
fd, expected = int(sys.argv[1]), sys.argv[2]
chunks = []
while True:
    part = os.read(fd, 1 << 20)
    if not part:
        break
    chunks.append(part)
os.close(fd)
data = b"".join(chunks)
if hashlib.sha256(data).hexdigest() != expected:
    raise SystemExit("city code bundle differs from its digest")
FILES = {name: text.encode() for name, text in json.loads(data).items()}
PKG, ROOT = "scripts.landscape_qualification.city", "<verified-city-bundle>/"
class Verified(importlib.abc.MetaPathFinder, importlib.abc.SourceLoader):
    executed_sha256 = {name: hashlib.sha256(body).hexdigest() for name, body in FILES.items()}
    bundle_sha256 = expected
    def find_spec(self, name, path=None, target=None):
        if name in ("scripts", "scripts.landscape_qualification", PKG):
            return importlib.util.spec_from_loader(name, self, is_package=True)
        if name.startswith(PKG + ".") and name[len(PKG) + 1:] + ".py" in FILES:
            return importlib.util.spec_from_loader(name, self)
        return None
    def get_filename(self, name):
        if name in ("scripts", "scripts.landscape_qualification"):
            return ROOT + name + "/__init__.py"
        return ROOT + ("__init__" if name == PKG else name[len(PKG) + 1:]) + ".py"
    def get_data(self, path):
        name = path[len(ROOT):]
        return b"" if "/" in name else FILES[name]
    def path_stats(self, path):
        raise OSError("no bytecode cache for verified source")
sys.meta_path.insert(0, Verified())
from scripts.landscape_qualification.city import worker
raise SystemExit(worker.main(sys.argv[3:]))
'''


CLAIM_FIELDS = frozenset({'schema', 'attempt', 'claim_wall_s', 'supervisor_pid', 'job_sha256', 'code_bundle_sha256',
                          'prior_charged_wall_s'})
ATTEMPT_FIELDS = frozenset({
    'schema', 'attempt', 'state', 'charged_wall_s', 'claim_wall_s', 'worker_deadline_s', 'prior_charged_wall_s',
    'cumulative_charged_wall_s', 'exit_code', 'job_sha256', 'kind', 'profile', 'lineage_plan_sha256',
    'approval_sha256', 'contract_file_sha256', 'code', 'worker_kernel_accounting', 'sampled', 'worker_report',
    'worker_report_sha256', 'summary_file_sha256', 'output_inventory', 'supervisor_phases_s', 'supervisor_cpu_s',
    'not_in_this_record'})
CLOSURE_FIELDS = frozenset({'schema', 'attempt', 'attempt_record_sha256', 'attempt_record_bytes',
                            'attempt_record_write_s', 'entry_to_attempt_record_durable_s', 'claim_wall_s',
                            'recorded_state', 'final_state', 'prior_charged_wall_s', 'cumulative_durable_wall_s',
                            'unmeasured_residual'})
STATES = ('completed', 'worker_failed', 'killed_wall', 'killed_rss', 'killed_host_memory', 'killed_volume', 'overrun')
_HEX = frozenset('0123456789abcdef')
#: Slack, in seconds, when a closure's durable total is compared with the sum of its two disjoint parts
#: (entry -> pre-write measurement, and the end-record write). All three are differences of the monotonic
#: clock held as doubles. At an uptime of a year (3e7 s) one double step is 3.7e-9 s, so three subtractions
#: and one addition can disagree by about 1.5e-8 s. One microsecond is some 60 times that and far below
#: any real durable write (two fsyncs; about 1e-2 s measured here), so it cannot hide a missing interval.
COMPONENT_TOLERANCE_S = 1e-6


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and set(value) <= _HEX


def _same(a, b):
    return math.isclose(a, b, rel_tol=0.0, abs_tol=1e-9)


class Supervision:
    """The supervision directory, pinned by descriptor for the whole operation.

    The directory is opened once and locked. Every later read, write and listing goes through that descriptor,
    and before each of them the path must still name the same directory (device and inode) and the directory
    must still be linked. A renamed, replaced or removed directory is refused; nothing is written to whatever
    now stands at the path. This is a consistency check against replacement, not protection against a writer
    that races between the check and the operation.
    """

    def __init__(self, path):
        self.path = Path(path)
        self.fd = os.open(self.path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            try:
                fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ResourceBoundError('Another supervisor owns this operation directory') from None
            status = os.fstat(self.fd)
            self.identity = (status.st_dev, status.st_ino)
            self.owned()
        except BaseException:
            os.close(self.fd)
            raise

    def owned(self):
        try:
            here, named = os.fstat(self.fd), os.stat(self.path, follow_symlinks=False)
            same = (here.st_nlink > 0 and (here.st_dev, here.st_ino) == self.identity
                    and (named.st_dev, named.st_ino) == self.identity)
        except OSError:
            same = False
        if not same:
            raise ChangedInputError('The supervision directory was renamed, replaced or removed during the '
                                    'operation; nothing further is read, written or launched')

    def names(self):
        self.owned()
        return sorted(n for n in os.listdir(self.fd) if not (n.startswith('.') and n.endswith('.tmp')))

    def read(self, name, limit=MAX_RECORD_BYTES):
        self.owned()
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=self.fd)
        try:
            if os.fstat(fd).st_size > limit:
                raise ResourceBoundError(f'{name} is above its bound of {limit} bytes')
            data = b''
            while len(data) <= limit:
                part = os.read(fd, limit + 1 - len(data))
                if not part:
                    break
                data += part
        finally:
            os.close(fd)
        if len(data) > limit:
            raise ResourceBoundError(f'{name} grew past its bound while being read')
        return data

    def write(self, name, data):
        self.owned()
        _write_exclusive(self.fd, name, data)
        self.owned()

    def close(self):
        os.close(self.fd)


def _write_exclusive(folder, name, data):
    """Durable create-only write relative to an open directory descriptor: temporary file, fsync, link
    (fails if the name exists), directory fsync."""
    temp = f'.{name}.{os.getpid()}.tmp'
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600, dir_fd=folder)
    try:
        view = memoryview(data)
        while view:
            view = view[os.write(fd, view):]
        os.fsync(fd)
    finally:
        os.close(fd)
    try:
        os.link(temp, name, src_dir_fd=folder, dst_dir_fd=folder)
    finally:
        os.unlink(temp, dir_fd=folder)
    os.fsync(folder)


def _record(data, name, fields, attempt):
    try:
        record = json.loads(data, parse_constant=lambda token: math.nan)
    except ValueError as error:
        raise ChangedInputError(f'Malformed supervision record: {name}') from error
    if (not isinstance(record, dict) or set(record) != fields or record['schema'] != ATTEMPT_SCHEMA
            or type(record['attempt']) is not int or record['attempt'] != attempt):
        raise ChangedInputError(f'Malformed supervision record: {name}')
    return record


def _bad(name, why):
    raise ChangedInputError(f'Malformed supervision record: {name}: {why}')


def ledger(folder, profile, job_sha256, code_bundle_sha256):
    """(next attempt number, seconds already charged) of a supervision directory.

    ``folder`` is a ``Supervision`` (or a path, which is pinned for the call). Before a new claim can be written
    every retained record is validated: exact field sets, value domains, and the links between the claim, the
    end and the closure of each attempt (same attempt number, job, code bundle, grant and prior charge; the
    closure names the digest and length of the end record it closes; charges add up; the durable total covers
    the pre-write measurement plus the separately recorded write, within ``COMPONENT_TOLERANCE_S``). All attempts
    must belong
    to the job and code bundle of the caller. The charge of an attempt is

    * its durable elapsed time from the closure record (entry until the end record was durable), or
    * without a closure record, the larger of its grant and its recorded charge, or
    * without an end record, its grant.

    This is local consistency of one directory. It is not a tamperproof counter.
    """
    own = not isinstance(folder, Supervision)
    folder = Supervision(folder) if own else folder
    try:
        names = folder.names()
        claims = [n for n in names if n.startswith('claim_')]
        known = {f'{kind}_{i:03d}.{suffix}' for i in range(len(claims))
                 for kind, suffix in (('claim', 'json'), ('attempt', 'json'), ('closure', 'json'), ('worker', 'json'),
                                      ('worker', 'log'))}
        if claims != [f'claim_{i:03d}.json' for i in range(len(claims))] or set(names) - known:
            raise ChangedInputError('Malformed supervision ledger: unexpected records')
        spent = 0.0
        for index in range(len(claims)):
            name = f'claim_{index:03d}.json'
            claim = _record(folder.read(name), name, CLAIM_FIELDS, index)
            granted = finite_duration(claim['claim_wall_s'], 'claim_wall_s', high=1e9)
            prior = finite_duration(claim['prior_charged_wall_s'], 'prior_charged_wall_s', high=1e9)
            if granted <= 0 or type(claim['supervisor_pid']) is not int or claim['supervisor_pid'] <= 0:
                _bad(name, 'grant or process')
            if claim['job_sha256'] != job_sha256 or claim['code_bundle_sha256'] != code_bundle_sha256:
                _bad(name, 'the attempt belongs to another job or another code bundle; a replay needs the same')
            if not _same(prior, spent):
                _bad(name, 'prior charge differs from the charge of the earlier attempts')
            end_name, closure_name = f'attempt_{index:03d}.json', f'closure_{index:03d}.json'
            if end_name not in names:
                if closure_name in names:
                    _bad(closure_name, 'closure without an end record')
                spent += granted                           # supervisor died before the end: the whole grant
                continue
            raw = folder.read(end_name)
            end = _record(raw, end_name, ATTEMPT_FIELDS, index)
            charged = finite_duration(end['charged_wall_s'], 'charged_wall_s', high=1e9)
            if end['state'] not in STATES:
                _bad(end_name, 'state')
            if (end['job_sha256'] != claim['job_sha256'] or not isinstance(end['code'], dict)
                    or end['code'].get('bundle_sha256') != claim['code_bundle_sha256']
                    or not _same(finite_duration(end['claim_wall_s'], 'claim_wall_s', high=1e9), granted)
                    or not _same(finite_duration(end['prior_charged_wall_s'], 'prior_charged_wall_s', high=1e9), prior)
                    or not _same(finite_duration(end['cumulative_charged_wall_s'], 'cumulative', high=2e9),
                                 prior + charged)
                    or (end['exit_code'] is not None and type(end['exit_code']) is not int)
                    or (end['state'] == 'completed' and (end['exit_code'] != 0 or not _sha(end['summary_file_sha256'])))
                    or (charged > granted and end['state'] != 'overrun')):
                _bad(end_name, 'does not agree with its claim or with itself')
            if closure_name not in names:
                spent += max(granted, charged)             # interrupted before closure: conservative
                continue
            closure = _record(folder.read(closure_name), closure_name, CLOSURE_FIELDS, index)
            durable = finite_duration(closure['entry_to_attempt_record_durable_s'], 'durable', high=1e9)
            written = finite_duration(closure['attempt_record_write_s'], 'attempt_record_write_s', high=1e9)
            if (closure['attempt_record_sha256'] != hashlib.sha256(raw).hexdigest()
                    or type(closure['attempt_record_bytes']) is not int or closure['attempt_record_bytes'] != len(raw)
                    or durable < charged or written > durable
                    # the two measured intervals do not overlap, so the total must cover their sum
                    or durable + COMPONENT_TOLERANCE_S < charged + written
                    or not _same(finite_duration(closure['claim_wall_s'], 'claim_wall_s', high=1e9), granted)
                    or not _same(finite_duration(closure['prior_charged_wall_s'], 'prior', high=1e9), prior)
                    or not _same(finite_duration(closure['cumulative_durable_wall_s'], 'cumulative', high=2e9),
                                 prior + durable)
                    or closure['recorded_state'] != end['state']
                    or closure['final_state'] != ('overrun' if durable > granted else end['state'])
                    or not isinstance(closure['unmeasured_residual'], str)):
                _bad(closure_name, 'does not agree with the end record it closes')
            spent += durable                               # the durable total, not the pre-write measurement
        if len(claims) >= profile['max_attempts']:
            raise ResourceBoundError(f"Attempt limit of {profile['max_attempts']} is exhausted; a further attempt "
                                     'needs a newly reviewed operation directory')
        if profile['max_cumulative_wall_s'] - spent <= profile['closure_reserve_s']:
            raise ResourceBoundError('Cumulative duration limit over all attempts is exhausted')
        return len(claims), spent
    finally:
        if own:
            folder.close()


def _proc(pid):
    """Resident and peak resident bytes and cumulative I/O counters of a live process; None once it is gone."""
    out = {}
    try:
        for line in Path(f'/proc/{pid}/status').read_text().splitlines():
            if line.startswith(('VmRSS:', 'VmHWM:')):
                out[line[:5]] = int(line.split()[1]) * 1024
        out['io'] = {k: int(v) for k, v in (line.split(': ') for line in
                                            Path(f'/proc/{pid}/io').read_text().splitlines())}
    except (OSError, ValueError):
        return None
    return out


def _inventory(folder, max_files=100000):
    files = size = 0
    for base, _, names in os.walk(folder):
        for name in names:
            files += 1
            if files > max_files:
                raise ResourceBoundError('Output inventory exceeds its file bound')
            size += os.lstat(os.path.join(base, name)).st_size
    return {'files': files, 'bytes': size}


def _limits(profile):
    def apply():
        for key, value in ((resource.RLIMIT_AS, profile['max_worker_address_space_bytes']),
                           (resource.RLIMIT_CPU, profile['max_cpu_s']), (resource.RLIMIT_FSIZE, profile['max_file_bytes']),
                           (resource.RLIMIT_NOFILE, profile['max_open_files']), (resource.RLIMIT_CORE, 0)):
            resource.setrlimit(key, (value, value))
    return apply


def supervise(job_path, job_sha256, *, overrides=None, python=None):
    """Run one supervised attempt of the job. Returns the attempt record with its closure and final state.

    Refusals that happen before a claim is written (malformed job, inconsistent or exhausted ledger, entry
    floors) raise and charge nothing. Once a claim exists, the attempt ends in an end record and a closure
    record; if the supervisor dies or the supervision directory is replaced first, the claim stays charged.

    The returned ``state`` is the final state decided after the end record was durable: an attempt whose
    durable elapsed time exceeds its grant is an ``overrun``, whatever the worker achieved. ``recorded_state``
    is the state inside the end record, written before that was known; the closure record holds both.
    """
    entered, own = time.monotonic(), resource.getrusage(resource.RUSAGE_SELF)
    phases = {}
    job = validate_job(json.loads(bounded_bytes(job_path, MAX_JOB_BYTES, job_sha256)))
    profile = validate_profile(job['profile'], overrides)
    phases['job_validation_s'] = time.monotonic() - entered
    mark = time.monotonic()
    bundle, bundle_sha, manifest = code_bundle()
    phases['code_bundle_s'] = time.monotonic() - mark
    mark = time.monotonic()
    run_root = Path(job['run_root'])
    (run_root / 'supervision').mkdir(parents=True, exist_ok=True)
    folder = Supervision(run_root / 'supervision')
    process = None
    try:
        attempt, spent = ledger(folder, profile, job_sha256, bundle_sha)
        grant = min(profile['max_attempt_wall_s'], profile['max_cumulative_wall_s'] - spent)
        volume = os.statvfs(run_root)
        entry = {'host_available_bytes': host_available_bytes(), 'volume_free_bytes': volume.f_bavail * volume.f_frsize}
        entry_check(profile, entry['host_available_bytes'], entry['volume_free_bytes'])
        phases['ledger_and_entry_checks_s'] = time.monotonic() - mark
        folder.write(f'claim_{attempt:03d}.json', (json.dumps({
            'schema': ATTEMPT_SCHEMA, 'attempt': attempt, 'claim_wall_s': grant, 'supervisor_pid': os.getpid(),
            'job_sha256': job_sha256, 'code_bundle_sha256': bundle_sha, 'prior_charged_wall_s': spent},
            allow_nan=False) + '\n').encode())
        deadline = grant - profile['closure_reserve_s']        # measured from entry into this function
        folder.owned()
        scratch = os.open('.', os.O_TMPFILE | os.O_RDWR, 0o600, dir_fd=folder.fd)     # an inode without a name
        memory = None
        log = os.open(f'worker_{attempt:03d}.log', os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600,
                      dir_fd=folder.fd)
        try:
            view = memoryview(bundle)
            while view:
                view = view[os.write(scratch, view):]
            memory = os.open(f'/proc/self/fd/{scratch}', os.O_RDONLY)  # the worker inherits a read-only descriptor
            os.close(scratch)
            environment = {'PATH': '/usr/bin:/bin', 'LC_ALL': 'C.UTF-8', 'OMP_NUM_THREADS': '1',
                           'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1',
                           'CUDA_VISIBLE_DEVICES': '', 'HOME': '/nonexistent', 'TMPDIR': '/nonexistent'}
            folder.owned()
            launched = time.monotonic()
            # The worker inherits the pinned directory descriptor and writes its report through it, so the
            # report cannot land in a replacement; the shared descriptor also keeps the lock while it lives.
            process = subprocess.Popen(
                [python or sys.executable, '-I', '-B', '-c', BOOTSTRAP, str(memory), bundle_sha, str(job_path),
                 job_sha256, str(folder.fd), str(attempt), repr(launched)],
                stdin=subprocess.DEVNULL, stdout=log, stderr=log, env=environment, cwd='/',
                pass_fds=(memory, folder.fd), start_new_session=True, preexec_fn=_limits(profile))
        finally:
            os.close(scratch if memory is None else memory)
            os.close(log)
        phases['launch_s'] = launched - mark - phases['ledger_and_entry_checks_s']
        state, samples, peak_rss, last_io = None, 0, 0, None
        lowest = dict(entry)
        while True:
            done, status, usage = os.wait4(process.pid, os.WNOHANG)
            if done:
                break
            folder.owned()                                    # a replaced directory stops the worker (see except)
            seen = _proc(process.pid)
            volume = os.statvfs(run_root)
            host, free = host_available_bytes(), volume.f_bavail * volume.f_frsize
            samples += 1
            if seen:
                peak_rss, last_io = max(peak_rss, seen.get('VmHWM', 0), seen.get('VmRSS', 0)), seen.get('io', last_io)
            lowest = {'host_available_bytes': min(lowest['host_available_bytes'], host),
                      'volume_free_bytes': min(lowest['volume_free_bytes'], free)}
            state = running_breach(profile, time.monotonic() - entered, deadline,
                                   seen.get('VmRSS') if seen else None, host, free)
            if state:
                try:
                    os.killpg(process.pid, signal.SIGKILL)     # the worker and anything it started
                except ProcessLookupError:
                    pass
                _, status, usage = os.wait4(process.pid, 0)
                break
            time.sleep(profile['sample_interval_s'])
        reaped = time.monotonic()
        process.returncode = os.waitstatus_to_exitcode(status)
        phases['launch_to_reaped_s'] = reaped - launched
        final = final_sha = summary_sha = None
        try:
            data = folder.read(f'worker_{attempt:03d}.json')
            final, final_sha = json.loads(data), hashlib.sha256(data).hexdigest()
        except (OSError, ValueError, ResourceBoundError):
            pass
        try:
            summary_sha = hashlib.sha256(bounded_bytes(run_root / 'run' / 'summary' / 'summary.json',
                                                       MAX_DOCUMENT_BYTES)).hexdigest()
        except (OSError, ResourceBoundError):
            pass
        if state is None:
            complete = (process.returncode == 0 and isinstance(final, dict) and final.get('state') == 'completed'
                        and final.get('attempt') == attempt and final.get('code_bundle_sha256') == bundle_sha
                        and summary_sha is not None and final.get('summary_file_sha256') == summary_sha)
            state = 'completed' if complete else 'worker_failed'
        inventory = _inventory(run_root)
        phases['post_exit_verification_s'] = time.monotonic() - reaped
        after = resource.getrusage(resource.RUSAGE_SELF)
        charged = time.monotonic() - entered                   # measured before the end record is written
        if charged > grant:
            state = 'overrun'                                  # never reported as completed
        record = {
            'schema': ATTEMPT_SCHEMA, 'attempt': attempt, 'state': state, 'charged_wall_s': charged,
            'claim_wall_s': grant, 'worker_deadline_s': deadline, 'prior_charged_wall_s': spent,
            'cumulative_charged_wall_s': spent + charged, 'exit_code': process.returncode,
            'job_sha256': job_sha256, 'kind': job['kind'], 'profile': profile,
            'lineage_plan_sha256': job['lineage_plan_sha256'], 'approval_sha256': job['approval_sha256'],
            'contract_file_sha256': job['contract']['file_sha256'],
            'code': {'bundle_sha256': bundle_sha, 'bundle_bytes': len(bundle), 'files': manifest,
                     'handoff': 'nameless read-only file; verified and compiled from the same bytes by the worker loader',
                     'supervisor_trust_root': 'supervisor.py as imported by the launching process; not verified'},
            'worker_kernel_accounting': {
                'user_cpu_s': usage.ru_utime, 'system_cpu_s': usage.ru_stime, 'peak_rss_bytes': usage.ru_maxrss * 1024,
                'block_input_512': usage.ru_inblock, 'block_output_512': usage.ru_oublock,
                'minor_faults': usage.ru_minflt, 'major_faults': usage.ru_majflt,
                'voluntary_switches': usage.ru_nvcsw, 'involuntary_switches': usage.ru_nivcsw,
                'scope': 'whole worker lifetime: interpreter start, imports, run, publication, closure, exit'},
            'sampled': {'samples': samples, 'peak_rss_bytes': peak_rss, 'last_proc_io': last_io,
                        'entry': entry, 'lowest': lowest, 'interval_s': profile['sample_interval_s']},
            'worker_report': final, 'worker_report_sha256': final_sha, 'summary_file_sha256': summary_sha,
            'output_inventory': inventory, 'supervisor_phases_s': phases,
            'supervisor_cpu_s': {'user': after.ru_utime - own.ru_utime, 'system': after.ru_stime - own.ru_stime},
            'not_in_this_record': 'writing this record: its duration, the durable total and the final state are '
                                  'in the closure record, which is what the ledger charges'}
        if set(record) != ATTEMPT_FIELDS:
            raise RuntimeError('End record fields differ from the registered schema')
        data = (json.dumps(record, indent=1, allow_nan=False, sort_keys=True) + '\n').encode()
        mark = time.monotonic()
        folder.write(f'attempt_{attempt:03d}.json', data)
        now = time.monotonic()
        durable = now - entered                                # entry until the end record is durable
        closure = {
            'schema': ATTEMPT_SCHEMA, 'attempt': attempt, 'attempt_record_sha256': hashlib.sha256(data).hexdigest(),
            'attempt_record_bytes': len(data), 'attempt_record_write_s': now - mark,
            'entry_to_attempt_record_durable_s': durable, 'claim_wall_s': grant, 'recorded_state': state,
            'final_state': 'overrun' if durable > grant else state, 'prior_charged_wall_s': spent,
            'cumulative_durable_wall_s': spent + durable,
            'unmeasured_residual': 'the write of this closure record only: one create-only write and two fsyncs of '
                                   'under 1 KiB. Until it is durable the attempt is charged max(grant, recorded '
                                   'charge)'}
        folder.write(f'closure_{attempt:03d}.json', (json.dumps(closure, allow_nan=False, sort_keys=True) + '\n').encode())
        return {**record, 'state': closure['final_state'], 'recorded_state': state, 'closure': closure}
    except BaseException:
        if process is not None and process.returncode is None:      # never leave a worker behind a refusal
            try:
                os.killpg(process.pid, signal.SIGKILL)
                os.wait4(process.pid, 0)
            except (ProcessLookupError, ChildProcessError):
                pass
            process.returncode = -signal.SIGKILL
        raise
    finally:
        folder.close()


__all__ = ['supervise', 'validate_job', 'validate_profile', 'entry_check', 'running_breach', 'ledger', 'code_bundle',
           'Supervision', 'CLAIM_FIELDS', 'ATTEMPT_FIELDS', 'CLOSURE_FIELDS', 'STATES', 'COMPONENT_TOLERANCE_S',
           'ACTUAL_FLOORS', 'ACTUAL_ADMISSION', 'PROFILES', 'JOB_SCHEMA', 'ATTEMPT_SCHEMA']
