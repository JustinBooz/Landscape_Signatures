"""Finite metadata/header census of a city scene-graph generation (A1r9). GENERATED FIXTURES ONLY.

The census answers one structural question per shard: do receipts, table footers, the store directory and the
flat-bank layout agree with each other and with the identity ledger, and what row-group, type, row-count and
byte facts would a finite reader have to accept?  It consumes no feature row:

* JSON receipts are read whole, below a bound, and only whitelisted scalar fields are kept;
* a Parquet file is read in exactly two ranges, its last 8 bytes and the footer they declare. No row group,
  page or dictionary is read. The footer necessarily contains min/max statistics of every column; they pass
  through memory when the footer is decoded and only the statistics of ``global_index`` are ever looked at;
* a store archive is read as ZIP end record, central directory and, for ``global_index`` and ``support``
  only, the local header and the NPY header. No array byte is read;
* the ledger is sealed by a full SHA-256 (charged) and queried for identity columns through covering indexes.

Every range read is counted and hashed, every file is pinned by descriptor relative to a pinned directory,
symbolic and hard links are refused, and each file's identity is checked again before publication. A pinned
descriptor is not taken as proof that the declared path still names that directory: before every shard, before
every checkpoint and before publication each source directory must still be the inode at its declared path,
with the same ancestors and the same mount (A1r10).

All source input is debited to one declared envelope (``max_read_bytes``) before it is read: explicit header
ranges, the ledger seal, and what the process reads while the ledger is queried. The three have separate
counters; hashed-byte and process counters that overlap them are reported but never added again (A1r10).

An actual generation is refused unconditionally (``ACTUAL_REQUIREMENTS``); nothing in this module can enable
it. Supervision reuses the reviewed primitives of ``supervisor`` unchanged (pinned directory, profile floors,
breach rules, verified code bundle). The attempt ledger follows the reviewed supervisor ledger: claim, closure
record, and a final record holding the measured time until the closure record was durable; that durable total
is what is charged, and an attempt whose durable total exceeds its grant is an overrun, never completed
(A1r10). The write of the final record itself is the one unmeasured tail; an external complete-process
timeout is required to cover it.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import resource
import signal
import stat
import struct
import subprocess
import sys
import time
from pathlib import Path

from .receipts import ChangedInputError, ResourceBoundError, finite_duration, host_available_bytes, process_io
from .supervisor import (BOOTSTRAP, MAX_JOB_BYTES, MAX_RECORD_BYTES, Supervision, _limits, _proc, _write_exclusive,
                         bounded_bytes, code_bundle, entry_check, running_breach, validate_profile)

SCHEMA = 'landscape_qualification.city_header_census/1-proposed'
JOB_SCHEMA = 'landscape_qualification.city_header_census_job/3-proposed'
FIXTURE_MARKER = 'GENERATED_FIXTURE.json'
FIXTURE_SCHEMA = 'landscape_qualification.generated_city_fixture/1'
GENERATED, ACTUAL = 'generated_fixture', 'actual'
GRAPH_SCHEMA = 'scene_graph_v2_20260928'
QUERY_CHECK_STEPS = 1000             # virtual-machine steps between two checks of the ledger query's reads
MAX_ATTEMPTS = 2                     # generated: the operation and at most one replay; actual: exactly one
#: The ONLY switch for an actual census: the SHA-256 of the one exact job document that root admitted. It is
#: None, so every actual job is refused. Changing it is a source change that needs its own review; the
#: supervised worker runs from the verified source bundle, so a value patched into a running parent does not
#: reach it.
ADMITTED_ACTUAL_JOB_SHA256 = '24fc2c5bfcc7c09eefb992ebbc7ef354740eeb6d07e1531135181ad5b3dcb949'
TABLES = ('scenes', 'nodes', 'edges', 'relations')
PER_OK_IMAGE = {'scenes': 1, 'nodes': 32, 'edges': 112, 'relations': 672}
#: Columns a later reader would project. The census records their Arrow types and presence, never a value.
PROJECTED = {
    'sidecar': ('global_index', 'image_uid', 'embedding_file', 'row_index_in_file', 'array_row', 'status',
                'support_patches', 'sample_key', 'image_type', 'pixel_sha256', 'atom_codes_sha256', 'E_bits_hex'),
    'scenes': ('global_index', 'image_uid', 'embedding_file', 'row_index_in_file', 'sample_key', 'image_type',
               'pixel_sha256', 'atom_codes_sha256', 'schema', 'status', 'support_patches'),
    'nodes': ('global_index', 'layer', 'heap_id', 'exists', 'area_share', 'patches', 'centroid_row', 'centroid_col',
              'row_min', 'row_max', 'col_min', 'col_max', 'pieces', 'largest_piece_share', 'boundary_share',
              'nonE_attention_share', 'cls_attention_heads'),
    'edges': ('global_index', 'layer', 'node_a', 'node_b', 'both_exist', 'touches', 'shared_boundary_4c',
              'contact_8c_only', 'semantic_cos', 'relative_depth', 'occludes', 'a_above_b_in_image', 'a_left_of_b',
              'attention_a_to_b', 'attention_b_to_a', 'attention_a_to_b_head_sd', 'attention_b_to_a_head_sd'),
    'relations': ('global_index', 'layer', 'node_middle', 'node_a', 'node_b', 'depth_between')}
STORE_MEMBERS = {'global_index': 1, 'support': 2}       # member -> number of dimensions
LAYOUT_KEYS = frozenset({'rows', 'tokens', 'nnz', 'parts', 'inventory_sha256', 'script_sha256', 'spec_sha256',
                         'index_dtype', 'value_dtype', 'pointer_dtype'})
CELLS = 64
DEFAULT_LIMITS = {'max_json_bytes': 1 << 20, 'max_layout_bytes': 4 << 20, 'max_footer_bytes': 8 << 20,
                  'max_directory_bytes': 1 << 20, 'max_npy_header_bytes': 4096, 'max_members': 4096,
                  'max_columns': 4096, 'max_row_groups': 4096, 'max_shards': 4096, 'max_rows': 1 << 22,
                  'max_ledger_bytes': 1 << 30, 'max_read_bytes': 3 << 30, 'max_output_bytes': 16 << 20,
                  'max_readback_bytes': 48 << 20, 'batch_shards': 100,
                  # whole-file size caps of containers that are only ever read by header ranges; checked on the
                  # pinned descriptor before the first range
                  'max_table_bytes': 1 << 32, 'max_store_bytes': 1 << 36,
                  # everything the operation leaves behind: checkpoints, census, records, reports and logs
                  'max_retained_bytes': 256 << 20,
                  # each of the worker log and the outer supervisor log; more is discarded and counted
                  'max_log_bytes': 64 << 10}
#: Fixed upper bounds of the small records. Each is enforced on the record itself before it is written.
CLAIM_MAX, REPORT_MAX, FINAL_MAX, EXTERNAL_MAX, OVERRUN_MAX, WATCHDOG_MAX = 1024, 32 << 10, 4096, 8192, 1024, 4096


def reservation(limits, attempts, shards=None):
    """Everything one complete operation may leave behind, reserved before the first write.

    Checkpoints and census get what remains of ``max_retained_bytes`` after every record and log of every
    permitted attempt and of the outer launcher and watchdog is set aside (never more than
    ``max_output_bytes``). A non-positive remainder refuses the operation before anything is created.
    """
    batches = -(-(shards or limits['max_shards']) // limits['batch_shards'])
    closure = 16384 + 256 * (batches + 8)
    inner = CLAIM_MAX + REPORT_MAX + limits['max_log_bytes'] + closure + FINAL_MAX
    outer = limits['max_log_bytes'] + EXTERNAL_MAX + OVERRUN_MAX + WATCHDOG_MAX
    return {'closure_record_bound': closure, 'inner_records_per_attempt': inner, 'attempts': attempts,
            'outer_records': outer, 'limit': limits['max_retained_bytes'],
            'checkpoints_and_census': min(limits['max_output_bytes'],
                                          limits['max_retained_bytes'] - attempts * inner - outer)}
#: What a separate root admission would have to supply before any actual census. None of it exists here.
ACTUAL_REQUIREMENTS = (
    'independent root review of this module and its generated evidence',
    'a root admission document naming the exact city root, bank root, ledger path, ledger SHA-256 and byte size, '
    'output volume and the 1,619 expected stems',
    'an actual_admission resource profile with the 40 GiB volume / 24 GiB running / 28 GiB entry floors and an '
    'external complete-process wall and memory bound',
    'root-measured or root-accepted bounds for what is unknown today: footer lengths, receipt and directory '
    'sizes, ledger index pages, storage latency on each mount',
    'explicit acceptance of the charged full ledger hash and of the transient footer statistics',
    'a code change, separately reviewed, that replaces the unconditional refusal; this module has none')
_STEM = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.\-]{0,200}\Z')
_SHA = re.compile(r'[0-9a-f]{64}\Z')
_MEMBER = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)\.npy\Z')
_DESCR = re.compile(r'[<>|=]?([biuf])([0-9]{1,2})\Z')
_JOB_FIELDS = frozenset({'schema', 'kind', 'profile', 'city_root', 'bank_root', 'ledger_path', 'ledger_sha256',
                         'ledger_bytes', 'run_root', 'limits', 'current_source_sha256', 'max_attempts', 'expected',
                         'external'})
#: The outer launch a job binds: where its records go and the limits of launcher and watchdog. An actual job
#: must bind it; a generated job may leave it None and pass the same values as arguments.
EXTERNAL_KEYS = frozenset({'record_folder', 'wall_s', 'rss_bytes', 'rchar_bytes', 'watchdog_s', 'cleanup_s',
                           'profile_overrides'})
#: What the job may bind in advance from reviewed receipts; None means "not bound". A bound value that the
#: sources contradict stops the census.
EXPECTED_FIELDS = frozenset({'shards', 'observations', 'verify_complete_sha256', 'bank_complete_sha256',
                             'bank_layout_sha256'})
CLAIM_FIELDS = frozenset({'schema', 'attempt', 'claim_wall_s', 'supervisor_pid', 'job_sha256', 'code_bundle_sha256',
                          'prior_charged_wall_s'})
CLOSURE_FIELDS = frozenset({'schema', 'attempt', 'state', 'charged_wall_s', 'claim_wall_s', 'prior_charged_wall_s',
                            'cumulative_charged_wall_s', 'exit_code', 'job_sha256', 'code_bundle_sha256',
                            'worker_report_sha256', 'census_sha256', 'worker_kernel_accounting', 'sampled',
                            'supervisor_phases_s', 'supervisor_cpu_s', 'supervisor_io', 'unmeasured_residual',
                            'artifacts', 'retained_bytes', 'expected_artifacts', 'retained_reservation'})
FINAL_FIELDS = frozenset({'schema', 'attempt', 'closure_record_sha256', 'closure_record_bytes',
                          'closure_record_write_s', 'entry_to_closure_record_durable_s', 'claim_wall_s',
                          'recorded_state', 'final_state', 'prior_charged_wall_s', 'cumulative_durable_wall_s',
                          'unmeasured_residual', 'artifact_verification_s', 'artifacts_verified',
                          'artifacts_changed', 'retained_inner_bytes_with_closure',
                          'retained_inner_bound_with_final'})
COMPONENT_TOLERANCE_S = 1e-6         # same rule and tolerance as the reviewed supervisor ledger (A1r7)
STATES = ('completed', 'worker_failed', 'killed_wall', 'killed_rss', 'killed_host_memory', 'killed_volume', 'overrun')
FINAL_STATES = (*STATES, 'publication_changed')     # an artifact was missing or altered after the closure record


class CensusRefused(PermissionError):
    """The operation is not permitted: actual sources, unprotected paths or a missing generated marker."""


class MalformedError(ValueError):
    """A source file does not have the structure the census can read by exact ranges."""


def refuse_actual():
    raise CensusRefused('An actual header census is not admitted and cannot be run by this module. Required first: '
                        + '; '.join(ACTUAL_REQUIREMENTS))


def census_actual(*_args, **_kwargs):
    """The actual entry. It refuses unconditionally; there is no argument that changes this."""
    refuse_actual()


# ---------------------------------------------------------------------------------------------- job and paths

def validate_job(job, job_sha256=None):
    if not isinstance(job, dict) or job.get('schema') != JOB_SCHEMA:
        raise ValueError('Not a header-census job')
    if job.get('kind') not in (GENERATED, ACTUAL):
        refuse_actual()
    if job['kind'] == ACTUAL and (ADMITTED_ACTUAL_JOB_SHA256 is None or job_sha256 is None
                                  or job_sha256 != ADMITTED_ACTUAL_JOB_SHA256):
        refuse_actual()                               # before any path of the job is looked at
    if set(job) != _JOB_FIELDS:
        raise ValueError('Job fields differ from the header-census job schema')
    if job['profile'] != {GENERATED: 'generated_engineering', ACTUAL: 'actual_admission'}[job['kind']]:
        refuse_actual()
    if job['max_attempts'] not in ((1,) if job['kind'] == ACTUAL else (1, 2)) or type(job['max_attempts']) is not int:
        raise ValueError('max_attempts must be 1 for an actual census and 1 or 2 for a generated one')
    expected = job['expected']
    if not isinstance(expected, dict) or set(expected) != EXPECTED_FIELDS or any(
            v is not None and not (type(v) is int and v > 0 if k in ('shards', 'observations')
                                   else isinstance(v, str) and _SHA.match(v)) for k, v in expected.items()):
        raise ValueError('expected must bind counts and receipt digests, or None for each')
    external = job['external']
    if external is None:
        if job['kind'] == ACTUAL:
            raise ValueError('An actual job must bind its outer record folder, launcher limits and watchdog')
    else:
        path = external.get('record_folder') if isinstance(external, dict) else None
        if (not isinstance(external, dict) or set(external) != EXTERNAL_KEYS or not isinstance(path, str)
                or not os.path.isabs(path) or os.path.normpath(path) != path or any(
                    type(external[k]) not in (int, float) or not 0 < external[k] < 1e15
                    for k in EXTERNAL_KEYS - {'record_folder', 'profile_overrides'})
                or external['watchdog_s'] <= external['wall_s']
                or not (external['profile_overrides'] is None or isinstance(external['profile_overrides'], dict))):
            raise ValueError('external must bind record_folder, wall_s, rss_bytes, rchar_bytes, a larger '
                             'watchdog_s, cleanup_s and profile_overrides (a mapping or None)')
        validate_profile(job['profile'], external['profile_overrides'])    # a wrong override is refused here
    for key in ('city_root', 'bank_root', 'ledger_path', 'run_root'):
        value = job[key]
        if not isinstance(value, str) or not os.path.isabs(value) or os.path.normpath(value) != value:
            raise ValueError(f'Job path {key} must be absolute and normalised')
    if not isinstance(job['ledger_sha256'], str) or not _SHA.match(job['ledger_sha256']) or type(
            job['ledger_bytes']) is not int or job['ledger_bytes'] < 1:
        raise ValueError('The job must bind the ledger by SHA-256 and byte size')
    limits = job['limits']
    if not isinstance(limits, dict) or set(limits) - set(DEFAULT_LIMITS):
        raise ValueError('Unknown census limits')
    merged = {**DEFAULT_LIMITS, **limits}
    for key, value in merged.items():
        if type(value) is not int or not 1 <= value < 1 << 62:
            raise ValueError(f'Census limit {key} = {value!r} is outside its domain')
    current = job['current_source_sha256']
    if not isinstance(current, dict) or len(current) > 64 or any(
            not isinstance(k, str) or len(k) > 200 or not isinstance(v, str) or not _SHA.match(v)
            for k, v in current.items()):
        raise ValueError('current_source_sha256 must map source names to SHA-256 digests')
    reserved = reservation(merged, job['max_attempts'], job['expected']['shards'])
    return {**job, 'limits': {**merged, 'output_budget_bytes': reserved['checkpoints_and_census']},
            'reservation': reserved}


def _ancestry(path):
    """(device, inode) of ``path`` and each existing ancestor, without following a final symbolic link."""
    out, here = [], Path(path)
    while True:
        try:
            status = os.lstat(here)
            out.append((status.st_dev, status.st_ino))
        except FileNotFoundError:
            pass
        if here.parent == here:
            return out
        here = here.parent


def protect(job, extra_output=None):
    """Path-level protection, before any source file is opened.

    Every source path must be its own real path (no symbolic link in any component), the output must be neither
    a source, nor inside one, nor an ancestor of one, by name and by directory identity, and the three sources
    must be distinct. Returns the devices seen, for the record.
    """
    sources = {'city_root': job['city_root'], 'bank_root': job['bank_root'],
               'ledger_parent': os.path.dirname(job['ledger_path'])}
    for key, path in {**sources, 'ledger_path': job['ledger_path']}.items():
        if os.path.realpath(path) != path:
            raise CensusRefused(f'{key} is reached through a symbolic link or is not canonical')
    outputs = {'run_root': job['run_root']}
    if extra_output is not None:
        outputs['record_folder'] = os.fspath(extra_output)
    devices = {}
    for name, run in outputs.items():
        if not os.path.isabs(run) or os.path.normpath(run) != run or os.path.realpath(run) != run:
            raise CensusRefused(f'{name} is reached through a symbolic link or is not canonical')
        run_line = _ancestry(run)
        for key, path in sources.items():
            status = os.lstat(path)
            if not stat.S_ISDIR(status.st_mode):
                raise CensusRefused(f'{key} is not a directory')
            identity = (status.st_dev, status.st_ino)
            devices[key] = status.st_dev
            inside = run == path or run.startswith(path.rstrip('/') + '/') or path.startswith(run.rstrip('/') + '/')
            if inside or identity in run_line or (os.path.exists(run) and (
                    os.lstat(run).st_dev, os.lstat(run).st_ino) in _ancestry(path)):
                raise CensusRefused(f'{name} and {key} are the same tree; a source is never written to')
    if extra_output is not None:
        a, b = outputs['run_root'].rstrip('/') + '/', outputs['record_folder'].rstrip('/') + '/'
        if a.startswith(b) or b.startswith(a) or (
                os.path.exists(outputs['run_root']) and (os.lstat(outputs['run_root']).st_dev, os.lstat(
                    outputs['run_root']).st_ino) in _ancestry(outputs['record_folder'])):
            raise CensusRefused('The outer record folder and the run root must be disjoint')
    if len({(os.lstat(p).st_dev, os.lstat(p).st_ino) for p in (job['city_root'], job['bank_root'])}) != 2:
        raise CensusRefused('city_root and bank_root are the same directory')
    return devices


# ------------------------------------------------------------------------------------- counted, pinned reading

class Tally(dict):
    """Exact byte and call counters of one attempt. Every byte read from a source is also hashed once."""
    KINDS = ('json', 'footer_tail', 'footer', 'zip_end', 'zip_directory', 'zip_local_header', 'npy_header')

    def __init__(self, limits):
        super().__init__({f'{k}_bytes': 0 for k in self.KINDS})
        self.update(source_bytes_read=0, range_reads=0, files_opened=0, files_stat_only=0, directories_opened=0,
                    directory_entries_listed=0, identity_checks=0, range_bytes_hashed=0, ledger_seal_hash_bytes=0,
                    ledger_query_process_read_chars=0, input_envelope_bytes=0, path_identity_checks=0,
                    final_restat_files=0, resume_restat_files=0, checkpoint_bytes_written=0,
                    checkpoint_bytes_read_back=0, checkpoint_files=0, output_bytes_written=0,
                    output_bytes_read_back=0)
        self.limits, self.chain, self.snapshot = limits, hashlib.sha256(), {}

    def allowance(self):
        """Bytes of the declared input envelope (``max_read_bytes``) that are still unspent."""
        return self.limits['max_read_bytes'] - self['input_envelope_bytes']

    def debit(self, counter, size, what):
        """Charge ``size`` input bytes to the one envelope and to their own counter, or refuse BEFORE the read.

        The envelope is the sum of three disjoint kinds of input, each with its own counter: explicit header
        ranges (``source_bytes_read``), the ledger seal (``ledger_seal_hash_bytes``) and what the process read
        while the ledger was queried (``ledger_query_process_read_chars``). ``range_bytes_hashed`` re-counts the
        explicit ranges as hashed bytes and is NOT added again.
        """
        if type(size) is not int or size < 0 or size > self.allowance():
            raise ResourceBoundError(f'{what}: {size} bytes would exceed the declared total input envelope of '
                                     f"{self.limits['max_read_bytes']} bytes ({self['input_envelope_bytes']} spent)")
        self[counter] += size
        self['input_envelope_bytes'] += size

    def charge(self, kind, size):
        self.debit('source_bytes_read', size, 'A header range')
        self[f'{kind}_bytes'] += size
        self['range_reads'] += 1

    def readback(self, counter, size):
        """Debit bytes of our own checkpoints and output BEFORE they are read back (size from the pinned file)."""
        spent = self['checkpoint_bytes_read_back'] + self['output_bytes_read_back']
        if spent + size > self.limits['max_readback_bytes']:
            raise ResourceBoundError('Reading back checkpoints and output would exceed max_readback_bytes')
        self[counter] += size

    def reserve_output(self, counter, size):
        """Debit checkpoint and census bytes to the one output reservation before they are written."""
        budget = min(self.limits['max_output_bytes'], self.limits.get('output_budget_bytes', 1 << 62))
        if self['checkpoint_bytes_written'] + self['output_bytes_written'] + size > budget:
            raise ResourceBoundError(
                f'Checkpoints and census together would exceed max_output_bytes or what max_retained_bytes '
                f'leaves after the reserved records ({budget} bytes)')
        self[counter] += size


def _identity(status):
    return [status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns, status.st_ctime_ns]


def _read_chars():
    with open('/proc/self/io') as handle:
        for line in handle:
            if line.startswith('rchar:'):
                return int(line.split()[1])
    raise ResourceBoundError('Process read counters are unavailable')


def _mount_of(path):
    """The mount that holds ``path``: (mount id, device, mount point, root inside the filesystem)."""
    best = None
    with open('/proc/self/mountinfo') as handle:
        for line in handle:
            fields = line.split()
            point = fields[4].replace('\\040', ' ')
            if (path == point or path.startswith(point.rstrip('/') + '/')) and (
                    best is None or len(point) >= len(best[2])):
                best = (int(fields[0]), fields[2], point, fields[3])
    if best is None:
        raise CensusRefused(f'No mount holds {path}')
    return best


def path_identity(path):
    """What the declared path means right now: canonical name, every ancestor's identity, and its mount."""
    if os.path.realpath(path) != path:
        raise ChangedInputError(f'{path} is no longer its own canonical path')
    line, here = [], Path(path)
    while True:
        status = os.lstat(here)
        line.append((status.st_dev, status.st_ino))
        if here.parent == here:
            break
        here = here.parent
    return {'ancestry': line, 'mount': _mount_of(path)}


class Folder:
    """A source directory pinned by descriptor. Nothing below it is reached by path again."""

    def __init__(self, path, tally, label, parent=None):
        self.tally, self.label, self.parent, self.name = tally, label, parent, path
        if parent is None:
            self.path, before = path, path_identity(path)
            self.fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        else:
            self.path = os.path.join(parent.path, path)
            self.fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent.fd)
        try:
            status = os.fstat(self.fd)
            self.device, self.identity = status.st_dev, (status.st_dev, status.st_ino)
            if parent is not None and status.st_dev != parent.device:
                raise CensusRefused(f'{label} is on another device than its parent (a mount point inside a source)')
            self.named = path_identity(self.path)
            if parent is None and self.named != before:
                raise ChangedInputError(f'{label} changed while it was being opened')
            self.owned()
        except BaseException:
            os.close(self.fd)
            raise
        tally['directories_opened'] += 1

    def owned(self):
        """The declared path must STILL name the pinned directory: same inode at the path, same ancestors, same
        mount, still linked, and (below a root) still the entry of that name in its pinned parent. A descriptor
        alone proves nothing about the path: a renamed directory keeps its inode and its link count."""
        try:
            here, at_path = os.fstat(self.fd), os.stat(self.path, follow_symlinks=False)
            same = (here.st_nlink > 0 and (here.st_dev, here.st_ino) == self.identity
                    and (at_path.st_dev, at_path.st_ino) == self.identity and path_identity(self.path) == self.named)
            if same and self.parent is not None:
                entry = os.stat(self.name, dir_fd=self.parent.fd, follow_symlinks=False)
                same = (entry.st_dev, entry.st_ino) == self.identity and entry.st_dev == self.parent.device
        except (OSError, ChangedInputError, CensusRefused):
            same = False
        self.tally['path_identity_checks'] += 1
        if not same:
            raise ChangedInputError(f'{self.label} is no longer the directory at its declared path (renamed, '
                                    'replaced, remounted or a parent changed); nothing further is read or published')

    def _regular(self, name, status):
        if not stat.S_ISREG(status.st_mode):
            raise CensusRefused(f'{self.label}/{name} is not a regular file')
        if status.st_nlink != 1:
            raise CensusRefused(f'{self.label}/{name} has {status.st_nlink} hard links; aliased files are refused')
        if status.st_dev != self.device:
            raise CensusRefused(f'{self.label}/{name} is on another device than its directory')

    def stat(self, name):
        """Identity of a file that is never opened."""
        status = os.stat(name, dir_fd=self.fd, follow_symlinks=False)
        self._regular(name, status)
        self.tally['files_stat_only'] += 1
        self.tally.snapshot[f'{self.label}/{name}'] = _identity(status)
        return status.st_size

    def restat(self, name):
        return _identity(os.stat(name, dir_fd=self.fd, follow_symlinks=False))

    def names(self, limit):
        names = os.listdir(self.fd)
        if len(names) > limit:
            raise ResourceBoundError(f'{self.label} holds more entries than its bound')
        self.tally['directory_entries_listed'] += len(names)
        return names

    def open(self, name, limit):
        return Held(self, name, limit)

    def close(self):
        os.close(self.fd)


class Held:
    """One read-only descriptor of one regular, unaliased file; every read is an exact counted, hashed range."""

    def __init__(self, folder, name, limit):
        self.folder, self.name, self.tally = folder, name, folder.tally
        self.fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=folder.fd)
        try:
            status = os.fstat(self.fd)
            folder._regular(name, status)
            self.identity, self.size = _identity(status), status.st_size
            if self.size > limit:
                raise ResourceBoundError(f'{name} holds {self.size} bytes, above its bound of {limit}')
        except BaseException:
            os.close(self.fd)
            raise
        self.tally['files_opened'] += 1

    def read(self, offset, size, kind):
        if (type(offset) is not int or type(size) is not int or offset < 0 or size < 0
                or offset + size > self.size):
            raise MalformedError(f'A declared range lies outside {self.name}')
        self.tally.charge(kind, size)
        data = b''
        while len(data) < size:
            part = os.pread(self.fd, size - len(data), offset + len(data))
            if not part:
                raise ChangedInputError(f'{self.name} is shorter than its pinned size')
            data += part
        self.tally.chain.update(struct.pack('<QQ', offset, size))
        self.tally.chain.update(data)
        self.tally['range_bytes_hashed'] += size
        return data

    def close(self):
        """Release the file after proving it is still the file that was opened, under the same name."""
        try:
            same = (_identity(os.fstat(self.fd)) == self.identity
                    and self.folder.restat(self.name) == self.identity)
        except OSError:
            same = False
        finally:
            os.close(self.fd)
        self.tally['identity_checks'] += 1
        if not same:
            raise ChangedInputError(f'{self.name} changed while it was being read')
        self.tally.snapshot[f'{self.folder.label}/{self.name}'] = self.identity


def read_json(folder, name, limit):
    held = folder.open(name, limit)
    try:
        data = held.read(0, held.size, 'json')
    finally:
        held.close()
    try:
        value = json.loads(data)
    except ValueError as error:
        raise MalformedError(f'{name} is not JSON') from error
    if not isinstance(value, dict):
        raise MalformedError(f'{name} is not a JSON object')
    return value, hashlib.sha256(data).hexdigest(), len(data)


# ------------------------------------------------------------------------------------------- exact-range parsers

def parquet_footer(held, limits):
    """Footer facts from exactly two ranges: the 8-byte tail and the footer it declares."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import pyarrow.types as kinds
    if held.size < 12:
        raise MalformedError(f'{held.name} is too short to be a Parquet file')
    tail = held.read(held.size - 8, 8, 'footer_tail')
    if tail[4:] != b'PAR1':
        raise MalformedError(f'{held.name} does not end in the plain Parquet magic')
    length = struct.unpack('<I', tail[:4])[0]
    if not 0 < length <= held.size - 12:
        raise MalformedError(f'{held.name} declares a footer outside the file')
    if length > limits['max_footer_bytes']:
        raise ResourceBoundError(f'Footer of {held.name} holds {length} bytes, above its bound')
    body = held.read(held.size - 8 - length, length, 'footer')
    try:
        # A buffer that holds the footer and nothing else: a parser reaching for a page finds no bytes.
        handle = pq.ParquetFile(pa.BufferReader(b'PAR1' + body + tail))
        meta, schema = handle.metadata, handle.schema_arrow
    except MalformedError:
        raise
    except Exception as error:
        raise MalformedError(f'{held.name} has an undecodable footer') from error
    if meta.num_row_groups > limits['max_row_groups'] or meta.num_columns > limits['max_columns']:
        raise ResourceBoundError(f'{held.name} exceeds the row-group or column bound')
    leaves = [meta.schema.column(i).path for i in range(meta.num_columns)]
    key = leaves.index('global_index') if 'global_index' in leaves else None
    integer = key is not None and 'global_index' in schema.names and kinds.is_integer(schema.field('global_index').type)
    groups, codecs = [], set()
    for index in range(meta.num_row_groups):
        group = meta.row_group(index)
        fact = {'rows': group.num_rows, 'encoded_bytes': group.total_byte_size, 'min': None, 'max': None,
                'nulls': None, 'statistics': False}
        if key is not None:
            column = group.column(key)             # the ONLY column whose statistics are looked at
            codecs.add(column.compression)
            stats = column.statistics
            if stats is not None and integer:
                fact.update(statistics=bool(stats.has_min_max), nulls=stats.null_count if stats.has_null_count else None)
                if stats.has_min_max:
                    fact.update(min=int(stats.min), max=int(stats.max))
        groups.append(fact)
    return {'bytes': held.size, 'footer_bytes': length, 'rows': meta.num_rows, 'row_groups': groups,
            'created_by': str(meta.created_by)[:100], 'global_index_codec': sorted(codecs),
            'columns': len(schema.names), 'types': {n: str(schema.field(n).type) for n in schema.names}}


def _npy_header(held, start, available, limits):
    """(header bytes, shape, kind, itemsize) of an NPY stream at ``start``; exactly the header is read."""
    if available < 10:
        raise MalformedError(f'{held.name}: array member too short for an NPY header')
    head = held.read(start, 10, 'npy_header')
    if head[:6] != b'\x93NUMPY' or head[6:8] not in (b'\x01\x00', b'\x02\x00', b'\x03\x00'):
        raise MalformedError(f'{held.name}: not an NPY stream of a known version')
    if head[6] == 1:
        length, prefix = struct.unpack('<H', head[8:10])[0], 10
    else:
        length, prefix = struct.unpack('<I', head[8:10] + held.read(start + 10, 2, 'npy_header'))[0], 12
    if length > limits['max_npy_header_bytes'] or prefix + length > available:
        raise MalformedError(f'{held.name}: NPY header length outside its member or bound')
    try:
        fields = ast.literal_eval(held.read(start + prefix, length, 'npy_header').decode('latin1'))
    except (ValueError, SyntaxError, MemoryError, RecursionError) as error:
        raise MalformedError(f'{held.name}: unreadable NPY header') from error
    if (not isinstance(fields, dict) or set(fields) != {'descr', 'fortran_order', 'shape'}
            or not isinstance(fields['descr'], str) or not _DESCR.match(fields['descr'])
            or fields['fortran_order'] is not False or not isinstance(fields['shape'], tuple)
            or len(fields['shape']) > 8 or any(type(n) is not int or n < 0 for n in fields['shape'])):
        raise MalformedError(f'{held.name}: unsupported NPY header')
    kind, itemsize = _DESCR.match(fields['descr']).groups()
    count = 1
    for n in fields['shape']:
        count *= n
    if count * int(itemsize) != available - prefix - length:
        raise MalformedError(f'{held.name}: NPY shape disagrees with the stored length')
    return prefix + length, list(fields['shape']), fields['descr'], int(itemsize)


def store_directory(held, limits):
    """Members of an ``np.savez`` archive from its end record and central directory; headers of two members."""
    size = held.size
    if size < 22:
        raise MalformedError(f'{held.name} is too short to be a ZIP archive')
    end = held.read(size - 22, 22, 'zip_end')
    if end[:4] != b'PK\x05\x06':
        raise MalformedError(f'{held.name}: no ZIP end record at the end (an archive comment is refused)')
    disk, first, here, entries, cd_size, cd_offset, comment = struct.unpack('<HHHHIIH', end[4:])
    cd_end = size - 22
    if comment or disk or first:
        raise MalformedError(f'{held.name}: multi-disk archive or archive comment')
    classic = (entries, cd_size, cd_offset)
    if 0xFFFF == entries or 0xFFFFFFFF in (cd_size, cd_offset) or cd_offset + cd_size == size - 98:
        # ZIP64 end records, exactly as Python's zipfile (the writer behind np.savez) lays them out: a 56-byte
        # ZIP64 end record without extensible data, a 20-byte locator, then the classic end record. zipfile
        # writes them once the directory starts beyond 2 GiB - 1 or holds more than 65,535 members, but puts
        # the 0xFFFFFFFF markers in the classic record only above 4 GiB - 1: between the two thresholds the
        # classic record holds true values and the only sign is the 76-byte gap after the directory.
        if size < 98:
            raise MalformedError(f'{held.name}: truncated ZIP64 end records')
        locator = held.read(size - 42, 20, 'zip_end')
        if locator[:4] != b'PK\x06\x07' or struct.unpack('<I', locator[4:8])[0] or struct.unpack(
                '<I', locator[16:20])[0] != 1:
            raise MalformedError(f'{held.name}: missing or multi-disk ZIP64 locator')
        position = struct.unpack('<Q', locator[8:16])[0]
        if position != size - 98:
            raise MalformedError(f'{held.name}: ZIP64 end record is not directly before its locator')
        record = held.read(position, 56, 'zip_end')
        length, _made, _need, disk64, first64, here, entries, cd_size, cd_offset = struct.unpack(
            '<QHHIIQQQQ', record[4:56])
        if record[:4] != b'PK\x06\x06' or length != 44 or disk64 or first64:
            raise MalformedError(f'{held.name}: unsupported ZIP64 end record')
        if any(old != limit and old != new for old, new, limit in zip(
                classic, (entries, cd_size, cd_offset), (0xFFFF, 0xFFFFFFFF, 0xFFFFFFFF))):
            raise MalformedError(f'{held.name}: classic and ZIP64 end records disagree')
        cd_end = position
    if here != entries:
        raise MalformedError(f'{held.name}: end record member counts disagree')
    if entries > limits['max_members'] or cd_size > limits['max_directory_bytes']:
        raise ResourceBoundError(f'{held.name}: directory above its member or byte bound')
    if cd_offset + cd_size != cd_end:
        raise MalformedError(f'{held.name}: central directory does not end at the end record')
    directory, cursor, members = held.read(cd_offset, cd_size, 'zip_directory'), 0, {}
    for _ in range(entries):
        if cursor + 46 > cd_size or directory[cursor:cursor + 4] != b'PK\x01\x02':
            raise MalformedError(f'{held.name}: malformed central directory')
        (flags, method, _t, _d, _crc, packed, plain, name_len, extra_len, note_len, disk_no, _ia, _ea,
         offset) = struct.unpack('<HHHHIIIHHHHHII', directory[cursor + 8:cursor + 46])
        stop = cursor + 46 + name_len + extra_len + note_len
        if stop > cd_size:
            raise MalformedError(f'{held.name}: central directory entry runs past the directory')
        name = directory[cursor + 46:cursor + 46 + name_len]
        extra, at = directory[cursor + 46 + name_len:cursor + 46 + name_len + extra_len], 0
        while at + 4 <= len(extra):
            tag, span = struct.unpack('<HH', extra[at:at + 4])
            if tag == 1:
                values = extra[at + 4:at + 4 + span]
                for which in ('plain', 'packed', 'offset'):
                    if {'plain': plain, 'packed': packed, 'offset': offset}[which] == 0xFFFFFFFF:
                        if len(values) < 8:
                            raise MalformedError(f'{held.name}: truncated ZIP64 extra field')
                        number, values = struct.unpack('<Q', values[:8])[0], values[8:]
                        if which == 'plain':
                            plain = number
                        elif which == 'packed':
                            packed = number
                        else:
                            offset = number
            at += 4 + span
        match = _MEMBER.match(name.decode('ascii', 'replace'))
        if not match or match[1] in members:
            raise MalformedError(f'{held.name}: unexpected or duplicate member')
        if method != 0 or flags & 1 or packed != plain or disk_no or 0xFFFFFFFF in (plain, offset):
            raise MalformedError(f'{held.name}: member {match[1]} is not a stored, unencrypted array')
        if offset + 30 + name_len + plain > cd_offset:
            raise MalformedError(f'{held.name}: member {match[1]} lies outside the data region')
        members[match[1]] = (offset, plain, name)
        cursor = stop
    if cursor != cd_size:
        raise MalformedError(f'{held.name}: central directory holds bytes beyond its entries')
    selected = {}
    for member in STORE_MEMBERS:
        if member not in members:
            selected[member] = None
            continue
        offset, plain, name = members[member]
        local = held.read(offset, 30, 'zip_local_header')
        name_len, extra_len = struct.unpack('<HH', local[26:30])
        if local[:4] != b'PK\x03\x04' or name_len != len(name) or held.read(
                offset + 30, name_len, 'zip_local_header') != name:
            raise MalformedError(f'{held.name}: local header of {member} disagrees with the directory')
        start = offset + 30 + name_len + extra_len
        if start + plain > cd_offset:
            raise MalformedError(f'{held.name}: member {member} lies outside the data region')
        header, shape, descr, itemsize = _npy_header(held, start, plain, limits)
        selected[member] = {'shape': shape, 'descr': descr, 'itemsize': itemsize, 'data_offset': start + header,
                            'data_bytes': plain - header}
    return {'bytes': size, 'members': len(members), 'member_names': sorted(members),
            'directory_bytes': cd_size, **selected}


# ---------------------------------------------------------------------------------------------- ledger (step Q)

def ledger_identity(job, tally):
    """Seal the ledger by a full, charged SHA-256, then read identity columns through covering indexes only."""
    import sqlite3
    path = job['ledger_path']
    for suffix in ('-wal', '-journal', '-shm'):
        if os.path.lexists(path + suffix):
            raise CensusRefused(f'The ledger has a {suffix} companion; an unsealed database is not read')
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        status = os.fstat(fd)
        if not stat.S_ISREG(status.st_mode) or status.st_nlink != 1:
            raise CensusRefused('The ledger is not a regular, unaliased file')
        if status.st_size != job['ledger_bytes'] or status.st_size > job['limits']['max_ledger_bytes']:
            raise ChangedInputError('The ledger size differs from its binding or exceeds its bound')
        # The whole seal and the whole worst-case query (every page once) must fit the envelope before the
        # first ledger byte is read. Nothing is read on the strength of an allowance that could run out.
        if 2 * status.st_size > tally.allowance():
            raise ResourceBoundError(
                f'Sealing and querying the ledger needs up to {2 * status.st_size} input bytes; '
                f'{tally.allowance()} remain of the declared total of {tally.limits["max_read_bytes"]}')
        identity, digest, done = _identity(status), hashlib.sha256(), 0
        while done < status.st_size:
            size = min(8 << 20, status.st_size - done)
            tally.debit('ledger_seal_hash_bytes', size, 'The ledger seal')          # before the read
            part = os.pread(fd, size, done)
            if len(part) != size:
                raise ChangedInputError('The ledger is shorter than its pinned size')
            digest.update(part)
            done += size
        if digest.hexdigest() != job['ledger_sha256']:
            raise ChangedInputError('The ledger differs from the digest the job binds')
    finally:
        os.close(fd)
    tally.snapshot['ledger'] = identity
    before, started = process_io(), time.monotonic()
    if 'rchar' not in before:
        raise ResourceBoundError('Process read counters are unavailable; the ledger query cannot be bounded')
    # The query may read at most one pass over the file, and never more than the envelope has left. SQLite's
    # reads cannot be intercepted one by one, so the process read counter is checked every 1,000 virtual
    # machine steps and the query is aborted once the reservation is exceeded; the measured total is debited.
    reservation, base, seen = min(job['ledger_bytes'], tally.allowance()), _read_chars(), [0]

    def within():
        seen[0] = _read_chars() - base
        return 1 if seen[0] > reservation else 0
    from urllib.parse import quote
    db = sqlite3.connect('file:' + quote(path) + '?mode=ro&immutable=1', uri=True)
    db.set_progress_handler(within, QUERY_CHECK_STEPS)
    try:
        for pragma in ('query_only=1', 'cache_size=-8192', 'temp_store=2', 'mmap_size=0'):
            db.execute('PRAGMA ' + pragma)
        marked = bool(db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='generated_fixture'").fetchone())
        if marked is not (job['kind'] == GENERATED):
            refuse_actual()                           # a generated ledger for an actual job, or the reverse
        queries = {'shards': 'SELECT stem,sidecar_sha,receipt_sha,row_count FROM shards ORDER BY stem',
                   'observations': 'SELECT embedding_file,array_row,global_index FROM observations '
                                   'ORDER BY embedding_file,array_row'}
        plans = {name: ' | '.join(row[3] for row in db.execute('EXPLAIN QUERY PLAN ' + sql))
                 for name, sql in queries.items()}
        if 'COVERING INDEX' not in plans['observations'] or 'TEMP B-TREE' in ' '.join(plans.values()):
            raise CensusRefused('The identity query is not answered from a covering index: ' + plans['observations'])
        limits, shards, rows = job['limits'], {}, {}
        for stem, sidecar, receipt, count in db.execute(queries['shards']):
            if (not isinstance(stem, str) or not _STEM.match(stem) or type(count) is not int or count < 1
                    or not all(isinstance(v, str) and _SHA.match(v) for v in (sidecar, receipt))):
                raise MalformedError('The ledger names an unsafe or empty shard')
            if len(shards) >= limits['max_shards']:
                raise ResourceBoundError('The ledger names more shards than the declared bound')
            shards[stem] = {'sidecar_sha256': sidecar, 'receipt_sha256': receipt, 'rows': count}
        total = 0
        for file, array_row, index in db.execute(queries['observations']):
            total += 1
            if total > limits['max_rows']:
                raise ResourceBoundError('The ledger holds more observations than the declared bound')
            stem = file[:-3] if isinstance(file, str) and file.endswith('.pt') else None
            listed = rows.setdefault(stem, [])
            if stem not in shards or type(index) is not int or index < 0 or array_row != len(listed):
                raise MalformedError('Ledger observations are not complete compact rows of the named shards')
            listed.append(index)
        if {s: len(v) for s, v in rows.items()} != {s: v['rows'] for s, v in shards.items()}:
            raise MalformedError('Ledger shard counts differ from its observations')
        for key, found in (('shards', len(shards)), ('observations', total)):
            if job['expected'][key] not in (None, found):
                raise ChangedInputError(f'The ledger holds {found} {key}; the job binds {job["expected"][key]}')
        page = {name: db.execute(f'PRAGMA {name}').fetchone()[0] for name in ('page_size', 'page_count')}
    except sqlite3.OperationalError as error:
        if within():
            raise ResourceBoundError(f'The ledger query read {seen[0]} bytes, above its reservation of '
                                     f'{reservation}; aborted') from error
        raise
    finally:
        db.close()
    after = process_io()
    measured = after['rchar'] - before['rchar']
    if measured > reservation:
        raise ResourceBoundError(f'The ledger query read {measured} bytes, above its reservation of {reservation}')
    tally.debit('ledger_query_process_read_chars', measured, 'The ledger query')
    if _identity(os.stat(path, follow_symlinks=False)) != identity:
        raise ChangedInputError('The ledger changed while it was being queried')
    return shards, {s: sorted(v) for s, v in rows.items()}, {
        'sha256': job['ledger_sha256'], 'bytes': job['ledger_bytes'], 'shards': len(shards), 'observations': total,
        'query_plans': plans, **page,
        'query_cost': {'wall_s': time.monotonic() - started,
                       'process_read_chars': measured, 'reservation_bytes': reservation,
                       'enforcement': 'reserved before the query; process counter checked every 1,000 VM steps '
                                      'and after the query; overshoot between two checks is not prevented. The '
                                      'counter includes the few hundred bytes of each /proc read that checks it',
                       'process_read_syscalls': after.get('syscr', 0) - before.get('syscr', 0),
                       'page_cache_bound_bytes': 8192 * 1024, 'temporary_storage': 'memory; no sort is planned',
                       'scope': 'process counters across open, plans, both queries and close'}}


# -------------------------------------------------------------------------------------------- facts per shard

def _scalar(value, kinds):
    return value if type(value) in kinds and (not isinstance(value, str) or len(value) <= 200) else None


def _hashes(value):
    """A flat name -> digest mapping from a receipt, or None. Nothing else of a nested value is kept."""
    if not isinstance(value, dict) or len(value) > 64:
        return None
    return {str(k)[:200]: v for k, v in sorted(value.items()) if isinstance(v, str) and _SHA.match(v)}


def _coverage(groups, indices):
    """Per row group: how many integers of [min, max] are not rows of this shard in the ledger."""
    import bisect
    out = []
    for group in groups:
        if group['min'] is None:
            out.append(None)
            continue
        inside = bisect.bisect_right(indices, group['max']) - bisect.bisect_left(indices, group['min'])
        out.append({'span': group['max'] - group['min'] + 1, 'ledger_rows_in_span': inside,
                    'not_rows_of_this_shard': group['max'] - group['min'] + 1 - inside})
    return out


def shard_facts(stem, ledger, indices, store, graphs, limits, current):
    """Receipt, footer and directory facts of one shard, and the structural checks between them."""
    record, problems = {'ledger_rows': ledger['rows'], 'global_index_min': indices[0],
                        'global_index_max': indices[-1],
                        'national_ids_contiguous': indices[-1] - indices[0] + 1 == len(indices)}, []

    def check(name, ok):
        if not ok:
            problems.append(name)

    receipt, sha, size = read_json(store, f'{stem}.receipt.json', limits['max_json_bytes'])
    counts = {k: _scalar(receipt.get(k), (int,)) for k in ('rows', 'ok', 'undecodable', 'failed', 'missing')}
    dependencies = receipt.get('dependencies') if isinstance(receipt.get('dependencies'), dict) else {}
    record['store_receipt'] = {
        'sha256': sha, 'bytes': size, 'complete': receipt.get('complete') is True,
        'schema': _scalar(receipt.get('schema'), (str,)), **counts,
        'npz_sha256': _scalar(receipt.get('npz_sha256'), (str,)),
        'sidecar_sha256': _scalar(receipt.get('sidecar_sha256'), (str,)),
        'code': _hashes(dependencies.get('code')), 'atom_inputs': _hashes(dependencies.get('atom_inputs'))}
    # Source identity, not a finding: the ledger binds these two digests. A difference stops the census.
    if sha != ledger['receipt_sha256']:
        raise ChangedInputError(f'{stem}: the store receipt is not the one the ledger binds; nothing is published')
    if receipt.get('sidecar_sha256') != ledger['sidecar_sha256']:
        raise ChangedInputError(f'{stem}: the store receipt commits another sidecar than the ledger binds; '
                                'nothing is published')
    check('store_receipt_incomplete_or_other_schema',
          receipt.get('complete') is True and receipt.get('schema') == GRAPH_SCHEMA)
    check('store_receipt_rows_differ_from_ledger', counts['rows'] == ledger['rows'])
    ok_rows = counts['ok']

    graph, sha, size = read_json(graphs, f'{stem}.receipt.json', limits['max_json_bytes'])
    dependencies = graph.get('dependencies') if isinstance(graph.get('dependencies'), dict) else {}
    record['graph_receipt'] = {
        'sha256': sha, 'bytes': size, 'complete': graph.get('complete') is True,
        'schema': _scalar(graph.get('schema'), (str,)), 'atoms_format': _scalar(graph.get('atoms_format'), (str,)),
        **{k: _scalar(graph.get(k), (int,)) for k in ('scenes', 'scenes_ok', 'nodes', 'nodes_existing', 'edges',
                                                       'relations')},
        **{f'{k}_sha256': _scalar(graph.get(f'{k}_sha256'), (str,)) for k in (*TABLES, 'part_atoms')},
        'store_sha256': _scalar(dependencies.get('store_sha256'), (str,)),
        'sidecar_sha256': _scalar(dependencies.get('sidecar_sha256'), (str,)),
        'fast_assembler': _scalar(dependencies.get('fast_assembler'), (str,)),
        'code': _hashes(dependencies.get('code'))}
    check('graph_receipt_incomplete_or_other_schema',
          graph.get('complete') is True and graph.get('schema') == GRAPH_SCHEMA)
    check('graph_receipt_binds_another_store',
          dependencies.get('store_sha256') == receipt.get('npz_sha256')
          and dependencies.get('sidecar_sha256') == receipt.get('sidecar_sha256'))
    # Provenance, not integrity: a historical code digest that differs from today's source says the source
    # file changed or another revision ran; it says nothing about the data being wrong.
    historical = {**(record['store_receipt']['code'] or {}), **(record['graph_receipt']['code'] or {})}
    if record['graph_receipt']['fast_assembler']:
        historical['scene_graph_assemble_fast.py'] = record['graph_receipt']['fast_assembler']
    record['source_identity'] = {
        'historical': historical,
        'differs_from_current': sorted(n for n, v in historical.items() if n in current and current[n] != v),
        'not_bound_today': sorted(n for n in historical if n not in current),
        'meaning': 'provenance uncertainty only; not evidence of corrupted data'}

    record['tables'] = {}
    for name, folder in (('sidecar', store), *((t, graphs) for t in TABLES)):
        held = folder.open(f'{stem}.{name}.parquet', limits['max_table_bytes'])
        try:
            fact = parquet_footer(held, limits)
        finally:
            held.close()
        types = fact.pop('types')
        fact['projected_types'] = {c: types.get(c) for c in PROJECTED[name]}
        fact['projected_missing'] = [c for c in PROJECTED[name] if c not in types]
        fact['projected_null_typed'] = [c for c in PROJECTED[name] if types.get(c) == 'null']
        fact['other_column_names'] = sorted(c for c in types if c not in PROJECTED[name])
        fact['coverage'] = _coverage(fact['row_groups'], indices)
        record['tables'][name] = fact
        for group in fact['row_groups']:
            if group['min'] is not None:
                check(f'{name}_statistics_outside_ledger_range',
                      indices[0] <= group['min'] <= group['max'] <= indices[-1])
    rows = {name: fact['rows'] for name, fact in record['tables'].items()}
    check('sidecar_rows_differ_from_ledger', rows['sidecar'] == ledger['rows'])
    check('scenes_rows_differ_from_ledger', rows['scenes'] == ledger['rows'])
    for name in TABLES:
        check(f'{name}_rows_differ_from_graph_receipt', record['graph_receipt'].get(name) == rows[name])
    if ok_rows is not None:
        check('nodes_not_32_per_ok_image', rows['nodes'] == 32 * ok_rows)
        check('edges_not_112_per_ok_image', rows['edges'] == 112 * ok_rows)
        check('relations_above_672_per_ok_image', rows['relations'] <= 672 * ok_rows)
        record['relation_rows_below_672_per_ok_image'] = 672 * ok_rows - rows['relations']
    else:
        record['relation_rows_below_672_per_ok_image'] = None

    held = store.open(f'{stem}.npz', limits['max_store_bytes'])
    try:
        record['store'] = store_directory(held, limits)
    finally:
        held.close()
    index, support = record['store']['global_index'], record['store']['support']
    check('store_global_index_not_one_integer_per_row',
          index is not None and index['shape'] == [ledger['rows']] and index['descr'][-2] in 'iu')
    check('store_support_not_137_bytes_per_row',
          support is not None and support['shape'] == [ledger['rows'], 137] and support['descr'][-2:] == 'u1')
    record['part_atoms_bytes_not_opened'] = graphs.stat(f'{stem}.part_atoms.npz')
    record['structural_discrepancies'] = sorted(problems)
    return record


def bank_facts(bank, shards, rows, limits):
    layout, sha, size = read_json(bank, 'layout.json', limits['max_layout_bytes'])
    done, done_sha, _ = read_json(bank, 'complete.json', limits['max_json_bytes'])
    problems = []
    tokens, nnz, total = (layout.get(k) if type(layout.get(k)) is int else None for k in ('tokens', 'nnz', 'rows'))
    parts = layout.get('parts') if isinstance(layout.get('parts'), list) else []
    named = {p.get('stem'): p for p in parts if isinstance(p, dict) and p.get('stem') in shards}
    for stem, indices in rows.items():
        part = named.get(stem)
        fine = (part is not None and type(part.get('row_start')) is int and type(part.get('row_end')) is int
                and part['row_start'] <= indices[0] and indices[-1] < part['row_end'])
        if not fine:
            problems.append(f'part_does_not_contain_ledger_rows:{stem}')
    held = bank.open('indptr.npy', 1 << 62)
    try:
        header, shape, descr, _ = _npy_header(held, 0, held.size, limits)
    finally:
        held.close()
    sizes = {name: bank.stat(name) for name in ('indices_uint16.mmap', 'values_uint16.mmap')}
    if set(layout) != LAYOUT_KEYS:
        problems.append('layout_keys_differ_from_producer_source')
    if None in (tokens, nnz, total) or tokens != CELLS * total or shape != [tokens + 1] or descr != '<i8':
        problems.append('pointer_array_or_token_count_inconsistent')
    if nnz is None or min(sizes.values()) < 2 * nnz:
        problems.append('flat_member_shorter_than_two_bytes_per_value')
    if done.get('layout_sha256') != sha:              # source identity: the completion receipt binds the layout
        raise ChangedInputError('layout.json is not the file its completion receipt binds; nothing is published')
    if done.get('complete') is not True or any(done.get(k) != layout.get(k) for k in ('rows', 'tokens', 'nnz')):
        problems.append('completion_receipt_counts_disagree_with_layout')
    products = done.get('products') if isinstance(done.get('products'), dict) else {}
    return {'layout_sha256': sha, 'layout_bytes': size, 'layout_keys': sorted(layout)[:64], 'rows': total,
            'tokens': tokens, 'nnz': nnz, 'parts_in_layout': len(parts), 'parts_of_this_generation': len(named),
            'complete_sha256': done_sha, 'pointer_header_bytes': header, 'pointer_shape': shape,
            'pointer_descr': descr, 'flat_member_bytes_not_opened': sizes,
            'committed_product_digests_not_recomputed': {os.path.basename(str(k))[:100]: v for k, v in sorted(
                products.items()) if isinstance(v, str) and _SHA.match(v)},
            'dictionary_binding': 'unavailable: the layout, completion receipt and store receipts commit no '
                                  'dictionary digest; cells and dictionary size are consumer constants',
            'structural_discrepancies': sorted(problems)}


# ------------------------------------------------------------------------------------------------ the operation

def _dump(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False, indent=1) + '\n').encode()


def _batch_name(index):
    return f'batch_{index:04d}.json'


def _load_batch(folder, index, stems, binding, tally, note=None):
    """A checkpoint read back and validated: self-digest, binding and the exact shard slice it must cover."""
    data = _read_fd(folder, _batch_name(index), tally, 'checkpoint_bytes_read_back')
    try:
        batch = json.loads(data)
        body = batch['body']
        fine = (set(batch) == {'body', 'body_sha256'} and hashlib.sha256(_dump(body)).hexdigest() == batch['body_sha256']
                and body['schema'] == SCHEMA and body['batch'] == index and body['binding'] == binding
                and sorted(body['shards']) == stems and isinstance(body['identities'], dict))
    except (ValueError, KeyError, TypeError):
        fine = False
    if not fine:
        raise ChangedInputError(f'Checkpoint {_batch_name(index)} is malformed or belongs to another operation; '
                                'nothing is overwritten and the census does not continue')
    if note is not None:
        note(_batch_name(index), data)
    return body


def _read_fd(folder, name, tally, counter):
    """Read back one of our own files: its pinned size is debited to the read-back allowance before any byte."""
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=folder)
    try:
        size = os.fstat(fd).st_size
        tally.readback(counter, size)                         # refused here, before the read, if it does not fit
        data = b''
        while len(data) < size:
            part = os.read(fd, size - len(data))
            if not part:
                break
            data += part
        if len(data) != size or os.read(fd, 1):
            raise ChangedInputError(f'{name} changed size while it was read back')
        return data
    finally:
        os.close(fd)


def census(job, job_sha256, folder, fault=None, phases=None, commit=None):
    """Run or resume the census inside the pinned output directory ``folder`` (a descriptor). Returns the
    accounting of this attempt. ``fault`` is a generated-test hook; it cannot skip a check."""
    phases = {} if phases is None else phases
    limits, mark = job['limits'], time.monotonic()
    devices = protect(job)
    tally = Tally(limits)
    opened, published = [], {}

    def note(name, data):
        """Commit one of our files the moment it has been read back: to the report and, live, to the supervisor."""
        published[name] = {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
        if commit is not None:
            commit(name, published[name])
    try:
        city = Folder(job['city_root'], tally, 'city')
        opened.append(city)
        bank = Folder(job['bank_root'], tally, 'bank')
        opened.append(bank)
        store, graphs = Folder('store', tally, 'city/store', city), Folder('graphs', tally, 'city/graphs', city)
        opened += [store, graphs]
        ledger_named = path_identity(job['ledger_path'])

        def sources_still_named():
            for directory in (city, bank, store, graphs):
                directory.owned()
            tally['path_identity_checks'] += 1
            if path_identity(job['ledger_path']) != ledger_named:
                raise ChangedInputError('The ledger is no longer the file at its declared path')
        for root in (city, bank):
            if job['kind'] == ACTUAL:                 # an admitted actual source must NOT look generated
                try:
                    os.stat(FIXTURE_MARKER, dir_fd=root.fd, follow_symlinks=False)
                except FileNotFoundError:
                    continue
                raise CensusRefused(f'{root.label} carries a generated-fixture marker but the job is actual')
            try:                                      # a generated source must carry the marker in both roots
                marker, _, _ = read_json(root, FIXTURE_MARKER, limits['max_json_bytes'])
            except FileNotFoundError:
                refuse_actual()
            if marker.get('schema') != FIXTURE_SCHEMA or marker.get('contains_measurements') is not False:
                refuse_actual()
        phases['protection_and_markers_s'] = time.monotonic() - mark
        mark = time.monotonic()
        shards, rows, ledger = ledger_identity(job, tally)
        sources_still_named()
        phases['ledger_seal_and_identity_query_s'] = time.monotonic() - mark
        mark = time.monotonic()
        binding = {'job_sha256': job_sha256, 'ledger_sha256': job['ledger_sha256']}
        for label, directory in (('store', store), ('graphs', graphs)):
            found = {n[:-len('.receipt.json')] for n in directory.names(16 * limits['max_shards'])
                     if n.endswith('.receipt.json')}
            if found != set(shards):
                raise ChangedInputError(f'The {label} receipts on disk differ from the shards the ledger names')
        verified, verified_sha, _ = read_json(city, 'verify_complete.json', limits['max_json_bytes'])
        if job['expected']['verify_complete_sha256'] not in (None, verified_sha):
            raise ChangedInputError('verify_complete.json differs from the digest the job binds')
        generation = {'verification_sha256': verified_sha,
                      **{k: _scalar(verified.get(k), (int, bool, str)) for k in (
                          'complete', 'schema', 'scope', 'production_complete', 'all_rows_covered', 'rows_expected',
                          'rows_covered', 'bad_count', 'uid_mismatches', 'duplicates', 'atoms_format',
                          'atom_join_sampled_images', 'sample_per_shard', 'verifier_sha256')},
                      'code': _hashes(verified.get('code'))}
        banked = bank_facts(bank, shards, rows, limits)
        for key, found in (('bank_complete_sha256', banked['complete_sha256']),
                           ('bank_layout_sha256', banked['layout_sha256'])):
            if job['expected'][key] not in (None, found):
                raise ChangedInputError(f'{key} differs from the digest the job binds')
        phases['inventory_generation_and_bank_s'] = time.monotonic() - mark
        mark = time.monotonic()
        stems, size = sorted(shards), limits['batch_shards']
        slices = [stems[i:i + size] for i in range(0, len(stems), size)]
        existing = sorted(n for n in os.listdir(folder) if n.startswith('batch_'))
        if existing != [_batch_name(i) for i in range(len(existing))] or len(existing) > len(slices):
            raise ChangedInputError('Checkpoints are not a contiguous prefix of this operation')
        bodies = []
        for index in range(len(existing)):            # resume: validate, then prove the sources are unchanged
            body = _load_batch(folder, index, slices[index], binding, tally, note)
            for key, identity in body['identities'].items():
                label, _, name = key.rpartition('/')
                where = {'city/store': store, 'city/graphs': graphs}[label]
                tally['resume_restat_files'] += 1
                if where.restat(name) != identity:
                    raise ChangedInputError(f'{key} changed after it was recorded; the census does not continue')
                tally.snapshot[key] = identity
            bodies.append(body)
        sources_still_named()
        phases['checkpoint_validation_and_resume_restat_s'] = time.monotonic() - mark
        mark = time.monotonic()
        for index in range(len(existing), len(slices)):
            before = set(tally.snapshot)
            records = {}
            for stem in slices[index]:
                sources_still_named()                 # before every shard: the paths still name the pinned sources
                records[stem] = shard_facts(stem, shards[stem], rows[stem], store, graphs, limits,
                                            job['current_source_sha256'])
            sources_still_named()                     # and before anything about them becomes durable
            body = {'schema': SCHEMA, 'batch': index, 'binding': binding, 'shards': records,
                    'identities': {k: tally.snapshot[k] for k in sorted(set(tally.snapshot) - before)}}
            data = _dump({'body': body, 'body_sha256': hashlib.sha256(_dump(body)).hexdigest()})
            tally.reserve_output('checkpoint_bytes_written', len(data))
            _write_exclusive(folder, _batch_name(index), data)
            tally['checkpoint_files'] += 1
            bodies.append(_load_batch(folder, index, slices[index], binding, tally, note))     # read back what is durable
            if fault == ('exit_after_batches', index + 1):
                os._exit(17)
        phases['shard_headers_and_checkpoints_s'] = time.monotonic() - mark
        mark = time.monotonic()
        for key, identity in sorted(tally.snapshot.items()):       # nothing read may have changed since
            if key == 'ledger':
                now = _identity(os.stat(job['ledger_path'], follow_symlinks=False))
            else:
                label, _, name = key.rpartition('/')
                now = {'city': city, 'bank': bank, 'city/store': store, 'city/graphs': graphs}[label].restat(name)
            tally['final_restat_files'] += 1
            if now != identity:
                raise ChangedInputError(f'{key} changed during the census; nothing is published')
        sources_still_named()
        phases['final_snapshot_check_s'] = time.monotonic() - mark
        mark = time.monotonic()
        records = {stem: record for body in bodies for stem, record in body['shards'].items()}
        tables = [t for r in records.values() for t in r['tables'].values()]
        document = {
            'schema': SCHEMA, 'kind': job['kind'], 'binding': binding,
            'source_qualification': 'none. This is a diagnostic census of metadata. It was published because the '
                                    'bound source identities held (ledger, shard and observation counts, '
                                    'verification and bank receipts, each store receipt and its committed '
                                    'sidecar digest, the layout its completion receipt binds). Structural '
                                    'findings, including tables with several row groups, are recorded and do '
                                    'not stop it; a census with findings qualifies no source and no row.',
            'ledger': {
                k: ledger[k] for k in ('sha256', 'bytes', 'shards', 'observations', 'page_size', 'page_count')},
            'generation': generation, 'bank': banked, 'shards': records,
            'summary': {
                'shards': len(records), 'ledger_rows': sum(r['ledger_rows'] for r in records.values()),
                'shards_with_gapped_national_ids': sum(not r['national_ids_contiguous'] for r in records.values()),
                'tables': len(tables), 'tables_with_one_row_group': sum(len(t['row_groups']) == 1 for t in tables),
                'tables_with_no_row_group': sum(not t['row_groups'] for t in tables),
                'tables_with_more_than_one_row_group': sum(len(t['row_groups']) > 1 for t in tables),
                'bank_structural_discrepancies': len(banked['structural_discrepancies']),
                'row_groups_spanning_ids_that_are_not_rows_of_the_shard': sum(
                    bool(c and c['not_rows_of_this_shard']) for t in tables for c in t['coverage']),
                'row_groups_without_global_index_statistics': sum(
                    not g['statistics'] for t in tables for g in t['row_groups']),
                'shards_with_relation_rows_below_672_per_ok_image': sum(
                    bool(r['relation_rows_below_672_per_ok_image']) for r in records.values()),
                'projected_type_counts': _histogram(t['projected_types'].values() for t in tables),
                'tables_missing_projected_columns': sum(bool(t['projected_missing']) for t in tables),
                'shards_with_structural_discrepancies': sum(bool(r['structural_discrepancies']) for r in records.values()),
                'shards_with_source_identity_differences': sum(
                    bool(r['source_identity']['differs_from_current']) for r in records.values())},
            'not_established': [
                'which images or primary layers (12, 18) are complete: row counts cover four stored layers',
                'equality of the support mask with the ledger mask: a digest over non-empty cells cannot show it',
                'content of any container: committed digests are reported, not recomputed',
                'independent visits, purposes, exposure, orientation/support, any feature value',
                'the scientific-interface questions (final-layer pooled semantic cosine, occludes "none")']}
        data = _dump(document)
        tally.reserve_output('output_bytes_written', len(data))
        if (tally['checkpoint_bytes_read_back'] + tally['output_bytes_read_back'] + len(data)
                > limits['max_readback_bytes']):
            raise ResourceBoundError('The census could not be read back within max_readback_bytes; not published')
        sources_still_named()                         # last check; what follows is the publication itself
        _write_exclusive(folder, 'census.json', data)
        back = _read_fd(folder, 'census.json', tally, 'output_bytes_read_back')
        if back != data:
            raise ChangedInputError('The published census differs from what was written')
        note('census.json', back)
        phases['assembly_publication_and_readback_s'] = time.monotonic() - mark
        return {'census_sha256': hashlib.sha256(data).hexdigest(), 'census_bytes': len(data),
                'accounting': dict(tally),
                'input_envelope': {
                    'declared_max_read_bytes': limits['max_read_bytes'], 'spent': tally['input_envelope_bytes'],
                    'parts': {k: tally[k] for k in ('source_bytes_read', 'ledger_seal_hash_bytes',
                                                    'ledger_query_process_read_chars')},
                    'not_added_again': 'range_bytes_hashed re-counts source_bytes_read as hashed bytes',
                    'outside_this_envelope': 'interpreter and library imports, the job file and code bundle, '
                                             'checkpoint/output read-back (max_readback_bytes); see process_io'},
                'range_chain_sha256': tally.chain.hexdigest(),
                'files_in_final_snapshot': len(tally.snapshot), 'ledger': ledger, 'devices': devices,
                'batches': len(slices), 'batches_resumed': len(existing), 'published': published,
                'planned_files': planned_files(len(stems))}
    finally:
        for directory in opened:
            directory.close()


def _histogram(groups):
    out = {}
    for group in groups:
        for value in group:
            out[str(value)] = out.get(str(value), 0) + 1
    return dict(sorted(out.items()))


def planned_files(shards):
    """Exact file arithmetic of one attempt without resume, as a function of the shard count alone."""
    return {'opened': {'markers': 2, 'verify_complete': 1, 'bank_layout_complete_pointer': 3,
                       'receipts': 2 * shards, 'parquet': 5 * shards, 'store_archives': shards,
                       'total': 6 + 8 * shards},
            'stat_only': {'part_atoms': shards, 'flat_members': 2, 'total': shards + 2},
            'ledger': {'hashed_whole': 1, 'queried': 1},
            'directories': {'opened': 4, 'listed': 2},
            'final_restat': 6 + 9 * shards + 2 + 1,
            'range_reads_per_parquet': 2, 'range_reads_per_store_archive_without_zip64': '2 + 3 per selected member',
            'one_replay_adds_at_most': 'the same again, plus one restat per file of each finished shard'}


def main(argv):
    """The supervised worker. ``argv``: job path, job digest, directory descriptor, attempt, launch time, fault."""
    job_path, job_sha256, folder, attempt, launched = argv[0], argv[1], int(argv[2]), int(argv[3]), float(argv[4])
    fault = tuple(json.loads(argv[5])) if len(argv) > 5 and argv[5] else None
    channel = int(argv[6]) if len(argv) > 6 and argv[6] else None
    entered = time.monotonic()

    def commit(name, entry):
        """One line per durable file on the supervisor's pipe: an inventory the output folder cannot rewrite."""
        if channel is not None:
            os.write(channel, (json.dumps({'name': name, **entry}, sort_keys=True) + '\n').encode())
    loader = globals().get('__loader__')
    report = {'schema': SCHEMA + '/worker', 'attempt': attempt, 'state': 'failed', 'pid': os.getpid(),
              'code_bundle_sha256': getattr(loader, 'bundle_sha256', None),
              'phases_s': {'launch_to_main': entered - launched}}
    code = 3
    try:
        if fault and fault[0] == 'chatter':            # generated-test hook: output beyond the log bound
            os.write(2, b'x' * fault[1])
        mark = time.monotonic()
        import pyarrow.parquet  # noqa: F401  (charged here, not hidden in the first footer)
        import sqlite3  # noqa: F401
        report['phases_s']['imports_pyarrow_sqlite'] = time.monotonic() - mark
        job = validate_job(json.loads(bounded_bytes(job_path, MAX_JOB_BYTES, job_sha256)), job_sha256)
        report.update(census(job, job_sha256, folder, fault, report['phases_s'], commit))
        report['state'], code = 'completed', 0
    except BaseException as error:
        report['error'] = {'type': type(error).__name__, 'message': str(error)[:2000]}
        code = 4 if isinstance(error, ResourceBoundError) else 5 if isinstance(error, CensusRefused) else 3
    finally:
        usage = resource.getrusage(resource.RUSAGE_SELF)
        report.update(process_io=process_io(), launch_to_report_s=time.monotonic() - launched,
                      rusage={'user_cpu_s': usage.ru_utime, 'system_cpu_s': usage.ru_stime,
                              'peak_rss_bytes': usage.ru_maxrss * 1024})
        data = _dump(report)
        if len(data) > REPORT_MAX:                    # the report has a fixed reservation; never write past it
            report = {k: report.get(k) for k in ('schema', 'attempt', 'pid', 'code_bundle_sha256')}
            report.update(state='failed', error={'type': 'ResourceBoundError', 'message': 'worker report above its bound'})
            data, code = _dump(report), 4
        _write_exclusive(folder, f'worker_{attempt:03d}.json', data)
        commit(f'worker_{attempt:03d}.json', {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()})
    return code


_TAIL = 'from scripts.landscape_qualification.city import worker\nraise SystemExit(worker.main(sys.argv[3:]))\n'
if not BOOTSTRAP.endswith(_TAIL):
    raise ImportError('The reviewed supervisor bootstrap changed; the census launcher must be re-reviewed')
CENSUS_BOOTSTRAP = BOOTSTRAP[:-len(_TAIL)] + ('from scripts.landscape_qualification.city import header_census\n'
                                              'raise SystemExit(header_census.main(sys.argv[3:]))\n')


def attempts(folder, profile, job_sha256, bundle_sha256, io=None, max_attempts=MAX_ATTEMPTS):
    """(next attempt index, wall seconds charged so far), from the durable records only.

    Three records per attempt, as in the reviewed supervisor ledger: the claim (grant), the closure record
    (state and time measured before it was written) and the final record (time until the closure record was
    durable, including its write). Charges: a valid final record -> its durable total; a closure record
    without a final record -> the larger of the grant and the time it states; a claim alone -> the grant. An
    attempt is ``completed`` only if its final record says so; a durable total above the grant is an overrun.
    """
    io = {} if io is None else io
    names = folder.names()

    def load(name):
        data = folder.read(name)
        io['ledger_record_bytes_read'] = io.get('ledger_record_bytes_read', 0) + len(data)
        io['ledger_records_read'] = io.get('ledger_records_read', 0) + 1
        return data
    claims = sorted(n for n in names if n.startswith('claim_'))
    if claims != [f'claim_{i:03d}.json' for i in range(len(claims))]:
        raise ChangedInputError('Census claims are not a contiguous sequence')
    for prefix, needs in (('closure_', 'claim_'), ('final_', 'closure_')):
        if any(n.startswith(prefix) and n.replace(prefix, needs) not in names for n in names):
            raise ChangedInputError(f'A {prefix[:-1]} record has no {needs[:-1]} record')
    spent = 0.0
    for index, name in enumerate(claims):
        try:
            claim = json.loads(load(name))
            fine = (set(claim) == CLAIM_FIELDS and claim['schema'] == SCHEMA and claim['attempt'] == index
                    and claim['job_sha256'] == job_sha256 and claim['code_bundle_sha256'] == bundle_sha256
                    and abs(claim['prior_charged_wall_s'] - spent) <= 1e-9)
            grant = finite_duration(claim['claim_wall_s'], 'claim', 0.0, profile['max_attempt_wall_s'])
        except (ValueError, KeyError, TypeError):
            fine = False
        if not fine:
            raise ChangedInputError(f'{name} is malformed or belongs to another job or code bundle')
        charge = grant
        closure_name, final_name = f'closure_{index:03d}.json', f'final_{index:03d}.json'
        if closure_name in names:
            try:
                data = load(closure_name)
                closure = json.loads(data)
                fine = (set(closure) == CLOSURE_FIELDS and closure['schema'] == SCHEMA and closure['attempt'] == index
                        and closure['state'] in STATES and closure['job_sha256'] == job_sha256
                        and closure['code_bundle_sha256'] == bundle_sha256 and closure['claim_wall_s'] == grant
                        and abs(closure['prior_charged_wall_s'] - spent) <= 1e-9)
                charged = finite_duration(closure['charged_wall_s'], 'closure', 0.0, 1e9)
                fine = fine and (closure['state'] == 'overrun') == (charged > grant) and abs(
                    closure['cumulative_charged_wall_s'] - spent - charged) <= 1e-6
                charge = max(grant, charged)                 # no final record: its write was never measured
                if fine and final_name in names:
                    final = json.loads(load(final_name))
                    durable = finite_duration(final['entry_to_closure_record_durable_s'], 'final', 0.0, 1e9)
                    written = finite_duration(final['closure_record_write_s'], 'final', 0.0, 1e9)
                    written += finite_duration(final['artifact_verification_s'], 'final', 0.0, 1e9)
                    expected_state = ('overrun' if durable > grant else closure['state']
                                      if final['artifacts_verified'] is True and final['artifacts_changed'] == []
                                      else 'publication_changed')
                    fine = (set(final) == FINAL_FIELDS and final['schema'] == SCHEMA and final['attempt'] == index
                            and final['closure_record_sha256'] == hashlib.sha256(data).hexdigest()
                            and final['closure_record_bytes'] == len(data) and final['claim_wall_s'] == grant
                            and final['recorded_state'] == closure['state']
                            and final['final_state'] == expected_state
                            and type(final['artifacts_verified']) is bool
                            and abs(final['prior_charged_wall_s'] - spent) <= 1e-9
                            and durable >= charged and written <= durable
                            # the two measured intervals do not overlap, so the total must cover their sum
                            and durable + COMPONENT_TOLERANCE_S >= charged + written
                            and abs(final['cumulative_durable_wall_s'] - spent - durable) <= 1e-6)
                    charge = durable
            except (ValueError, KeyError, TypeError):
                fine = False
            if not fine:
                raise ChangedInputError(f'{closure_name} or {final_name} is malformed or contradicts its attempt')
        spent += charge
    if len(claims) >= min(max_attempts, MAX_ATTEMPTS):
        raise ResourceBoundError(f'The census and its single replay are used up ({len(claims)} attempts; '
                                 f'{min(max_attempts, MAX_ATTEMPTS)} allowed, no automatic replay)')
    if profile['max_cumulative_wall_s'] - spent <= profile['closure_reserve_s']:
        raise ResourceBoundError('The cumulative wall budget of the census is exhausted')
    return len(claims), spent


def run_census(job_path, job_sha256, *, overrides=None, python=None, _fault=None):
    """One externally bounded attempt: claim, verified-bundle worker under kernel limits, closure.

    The whole worker process (interpreter start, imports, ledger hash, reads, checkpoints, publication, exit) is
    inside the wall grant and the memory limits; the parent kills it at the deadline. Refusals before the claim
    charge nothing.
    """
    entered, own, phases = time.monotonic(), resource.getrusage(resource.RUSAGE_SELF), {}
    io, io_before = {}, process_io()
    job = validate_job(json.loads(bounded_bytes(job_path, MAX_JOB_BYTES, job_sha256)), job_sha256)
    if job['external'] is not None:                   # a job that binds its launch binds its profile too
        if overrides is not None and overrides != job['external']['profile_overrides']:
            raise CensusRefused('The profile overrides differ from what the job binds')
        overrides = job['external']['profile_overrides']
    profile = validate_profile(job['profile'], overrides)
    protect(job)
    reserved = job['reservation']
    if reserved['checkpoints_and_census'] < 1:        # before anything is created
        raise ResourceBoundError(
            f"max_retained_bytes ({reserved['limit']}) cannot hold the reserved records of {reserved['attempts']} "
            f"attempt(s) ({reserved['inner_records_per_attempt']} bytes each) and of the outer launcher "
            f"({reserved['outer_records']} bytes); nothing was written")
    bundle, bundle_sha, _ = code_bundle()
    phases['validation_protection_and_bundle_s'] = time.monotonic() - entered
    run_root = Path(job['run_root'])
    (run_root / 'census').mkdir(parents=True, exist_ok=True)
    folder = Supervision(run_root / 'census')
    try:
        if 'census.json' in folder.names():
            raise ResourceBoundError('This census is already published; a published census is never rerun in place')
        attempt, spent = attempts(folder, profile, job_sha256, bundle_sha, io, job['max_attempts'])
        grant = min(profile['max_attempt_wall_s'], profile['max_cumulative_wall_s'] - spent)
        volume = os.statvfs(run_root)
        entry = {'host_available_bytes': host_available_bytes(), 'volume_free_bytes': volume.f_bavail * volume.f_frsize}
        entry_check(profile, entry['host_available_bytes'], entry['volume_free_bytes'])
        retained_limit = job['limits']['max_retained_bytes']
        if entry['volume_free_bytes'] < profile['min_volume_free_bytes'] + retained_limit + len(bundle):
            raise ResourceBoundError('The output volume cannot hold the reserved output and the temporary code '
                                     'bundle above its free-space floor')
        claim_data = _dump({
            'schema': SCHEMA, 'attempt': attempt, 'claim_wall_s': grant, 'supervisor_pid': os.getpid(),
            'job_sha256': job_sha256, 'code_bundle_sha256': bundle_sha, 'prior_charged_wall_s': spent})
        if len(claim_data) > CLAIM_MAX:
            raise RuntimeError('Claim record above its reserved size')
        folder.write(f'claim_{attempt:03d}.json', claim_data)
        names = {k: f'{k}_{attempt:03d}.{e}' for k, e in (('claim', 'json'), ('worker', 'json'), ('log', 'log'))}
        names['log'] = f'worker_{attempt:03d}.log'
        logged, committed, piped = bytearray(), bytearray(), {'log_discarded_bytes': 0, 'commit_overflow': False}
        log_r, log_w = os.pipe()
        com_r, com_w = os.pipe()
        os.set_blocking(log_r, False)
        os.set_blocking(com_r, False)

        def drain():
            """Take what the worker wrote: at most max_log_bytes of its output is kept, the rest is counted."""
            for fd, keep, limit in ((log_r, logged, job['limits']['max_log_bytes']),
                                    (com_r, committed, 256 * (reserved['closure_record_bound'] // 256))):
                while True:
                    try:
                        part = os.read(fd, 65536)
                    except BlockingIOError:
                        break
                    if not part:
                        break
                    room = max(0, limit - len(keep))
                    keep += part[:room]
                    if len(part) > room:
                        if keep is logged:
                            piped['log_discarded_bytes'] += len(part) - room
                        else:
                            piped['commit_overflow'] = True

        def seal_of(name):
            """File state of one of our files in the pinned directory: any rewrite, replacement or removal changes it."""
            st = os.stat(name, dir_fd=folder.fd, follow_symlinks=False)
            return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]

        def bound_kind(name):
            return name.startswith(('batch_', 'census.json')) or name in (
                f'claim_{attempt:03d}.json', f'worker_{attempt:03d}.json', f'worker_{attempt:03d}.log')

        def artifacts(seals=None):
            """Digest and size of everything this attempt must leave behind, read through the pinned directory.
            With ``seals``, the file state around each read is kept: the seal of exactly the bytes hashed here."""
            out = {}
            for name in folder.names():
                if bound_kind(name):
                    before = seal_of(name)
                    size = before[2]
                    if size > retained_limit:                  # above the whole reservation: sized, not read
                        out[name] = {'sha256': None, 'bytes': size}
                        continue
                    body = folder.read(name, retained_limit)
                    io['artifact_bytes_read'] = io.get('artifact_bytes_read', 0) + len(body)
                    out[name] = {'sha256': hashlib.sha256(body).hexdigest(), 'bytes': len(body)}
                    if seals is not None:
                        seals[name] = before if seal_of(name) == before else None
            return out
        deadline = grant - profile['closure_reserve_s']
        scratch = os.open('.', os.O_TMPFILE | os.O_RDWR, 0o600, dir_fd=folder.fd)
        memory = None
        try:
            view = memoryview(bundle)
            while view:
                view = view[os.write(scratch, view):]
            memory = os.open(f'/proc/self/fd/{scratch}', os.O_RDONLY)
            os.close(scratch)
            environment = {'PATH': '/usr/bin:/bin', 'LC_ALL': 'C.UTF-8', 'OMP_NUM_THREADS': '1',
                           'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1',
                           'ARROW_IO_THREADS': '1', 'CUDA_VISIBLE_DEVICES': '', 'HOME': '/nonexistent',
                           'TMPDIR': '/nonexistent'}
            folder.owned()
            launched = time.monotonic()
            process = subprocess.Popen(
                [python or sys.executable, '-I', '-B', '-c', CENSUS_BOOTSTRAP, str(memory), bundle_sha, str(job_path),
                 job_sha256, str(folder.fd), str(attempt), repr(launched), json.dumps(_fault) if _fault else '',
                 str(com_w)],
                stdin=subprocess.DEVNULL, stdout=log_w, stderr=log_w, env=environment, cwd='/',
                pass_fds=(memory, folder.fd, com_w), start_new_session=True, preexec_fn=_limits(profile))
        finally:
            os.close(scratch if memory is None else memory)
            os.close(log_w)
            os.close(com_w)
        phases['ledger_entry_claim_and_launch_s'] = launched - entered - phases['validation_protection_and_bundle_s']
        state, samples, peak, lowest = None, 0, 0, dict(entry)
        try:
            while True:
                done, status, usage = os.wait4(process.pid, os.WNOHANG)
                drain()
                if done:
                    break
                folder.owned()
                seen, volume = _proc(process.pid), os.statvfs(run_root)
                host, free = host_available_bytes(), volume.f_bavail * volume.f_frsize
                samples += 1
                if seen:
                    peak = max(peak, seen.get('VmHWM', 0), seen.get('VmRSS', 0))
                lowest = {'host_available_bytes': min(lowest['host_available_bytes'], host),
                          'volume_free_bytes': min(lowest['volume_free_bytes'], free)}
                state = running_breach(profile, time.monotonic() - entered, deadline,
                                       seen.get('VmRSS') if seen else None, host, free)
                if state:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    _, status, usage = os.wait4(process.pid, 0)
                    break
                time.sleep(profile['sample_interval_s'])
        except BaseException:
            try:
                os.killpg(process.pid, signal.SIGKILL)       # a replaced directory or a dying parent stops the worker
                os.wait4(process.pid, 0)
            except (ProcessLookupError, ChildProcessError):
                pass
            process.returncode = -signal.SIGKILL
            os.close(log_r)
            os.close(com_r)
            raise
        drain()
        os.close(log_r)
        os.close(com_r)
        folder.write(names['log'], bytes(logged))              # written here, so its digest is known, not adopted
        expected, commit_ok = {}, not piped['commit_overflow']
        for line in bytes(committed).split(b'\n'):
            if not line:
                continue
            try:
                entry = json.loads(line)
                fine = (set(entry) == {'name', 'bytes', 'sha256'} and isinstance(entry['name'], str)
                        and type(entry['bytes']) is int and isinstance(entry['sha256'], str)
                        and bool(_SHA.match(entry['sha256']))
                        and (entry['name'] in ('census.json', names['worker']) or bool(
                            re.fullmatch(r'batch_\d{4}\.json', entry['name'])))
                        and expected.get(entry['name'], entry) == entry)
            except (ValueError, TypeError):
                fine = False
            if not fine:
                commit_ok = False
                continue
            expected[entry['name']] = entry
        expected = {n: {'sha256': e['sha256'], 'bytes': e['bytes']} for n, e in expected.items()}
        expected[names['claim']] = {'sha256': hashlib.sha256(claim_data).hexdigest(), 'bytes': len(claim_data)}
        expected[names['log']] = {'sha256': hashlib.sha256(bytes(logged)).hexdigest(), 'bytes': len(logged)}
        reaped = time.monotonic()
        process.returncode = os.waitstatus_to_exitcode(status)
        phases['launch_to_reaped_s'] = reaped - launched
        report = report_sha = census_sha = None
        try:
            data = folder.read(f'worker_{attempt:03d}.json')
            io['worker_report_bytes_read'] = len(data)
            report, report_sha = json.loads(data), hashlib.sha256(data).hexdigest()
        except (OSError, ValueError, ResourceBoundError):
            pass
        try:
            data = folder.read('census.json', 64 << 20)
            io['census_bytes_read_for_verification'] = len(data)
            census_sha = hashlib.sha256(data).hexdigest()
        except (OSError, ResourceBoundError):
            pass
        if state is None:
            complete = (process.returncode == 0 and isinstance(report, dict) and report.get('state') == 'completed'
                        and report.get('attempt') == attempt and report.get('code_bundle_sha256') == bundle_sha
                        and census_sha is not None and report.get('census_sha256') == census_sha
                        # the inventory the worker committed over the pipe while each file became durable
                        and commit_ok and expected.get(names['worker'], {}).get('sha256') == report_sha
                        and expected.get('census.json', {}).get('sha256') == census_sha
                        and report.get('published') == {n: v for n, v in expected.items() if n not in names.values()}
                        and sum(n.startswith('batch_') for n in expected) == report.get('batches'))
            state = 'completed' if complete else 'worker_failed'
        try:
            kept = artifacts()
            retained = sum(v['bytes'] for v in kept.values()) + sum(
                os.stat(n, dir_fd=folder.fd, follow_symlinks=False).st_size for n in folder.names() if n not in kept)
        except (OSError, ResourceBoundError):
            kept, retained = {}, None
        # Every committed file must be present and exactly as committed, and nothing else of this kind may exist.
        consistent = kept == expected
        inner_limit = retained_limit - reserved['outer_records']
        fits = retained is not None and retained + reserved['closure_record_bound'] + FINAL_MAX <= inner_limit
        if state == 'completed' and not (fits and consistent):
            state = 'worker_failed'                            # above its reservation, or not what was committed
        phases['post_exit_verification_s'] = time.monotonic() - reaped
        after = resource.getrusage(resource.RUSAGE_SELF)
        charged = time.monotonic() - entered
        if charged > grant:
            state = 'overrun'
        closure = {
            'schema': SCHEMA, 'attempt': attempt, 'state': state, 'charged_wall_s': charged, 'claim_wall_s': grant,
            'prior_charged_wall_s': spent, 'cumulative_charged_wall_s': spent + charged,
            'exit_code': process.returncode, 'job_sha256': job_sha256, 'code_bundle_sha256': bundle_sha,
            'worker_report_sha256': report_sha, 'census_sha256': census_sha,
            'worker_kernel_accounting': {
                'user_cpu_s': usage.ru_utime, 'system_cpu_s': usage.ru_stime, 'peak_rss_bytes': usage.ru_maxrss * 1024,
                'block_input_512': usage.ru_inblock, 'block_output_512': usage.ru_oublock,
                'major_faults': usage.ru_majflt, 'minor_faults': usage.ru_minflt,
                'scope': 'whole worker lifetime: interpreter start, imports, census, publication, exit'},
            'sampled': {'samples': samples, 'peak_rss_bytes': peak, 'entry': entry, 'lowest': lowest},
            'supervisor_phases_s': phases,
            'supervisor_cpu_s': {'user': after.ru_utime - own.ru_utime, 'system': after.ru_stime - own.ru_stime},
            'supervisor_io': {**io, 'bundle_bytes': len(bundle), 'process_io_delta': {
                k: v - io_before.get(k, 0) for k, v in process_io().items()},
                'scope': 'this supervisor process from entry until just before this record is written'},
            'unmeasured_residual': 'writing this record: its duration, the durable total and the final state are '
                                   'in the final record, which is what the ledger charges',
            'artifacts': kept, 'retained_bytes': retained, 'expected_artifacts': expected,
            'retained_reservation': {
                **reserved, 'before_this_record': retained, 'final_record_bound': FINAL_MAX,
                'inner_limit': inner_limit, 'fits': fits, **piped,
                'meaning': 'retained_bytes is the run folder before this record. This record may take up to '
                           'closure_record_bound and the final record up to final_record_bound; both are checked '
                           'on the record before it is written. outer_records is set aside for the launcher '
                           'and watchdog folder.'}}
        if set(closure) != CLOSURE_FIELDS:
            raise RuntimeError('Closure fields differ from the registered schema')
        data = _dump(closure)
        if len(data) > reserved['closure_record_bound']:
            raise RuntimeError('Closure record above its reserved size; not written')
        mark = time.monotonic()
        folder.write(f'closure_{attempt:03d}.json', data)
        now = time.monotonic()
        # Every artifact the closure record binds, and the closure record itself, must still be present and
        # unchanged now that it is durable. The time this takes is measured and inside the durable total.
        seals, closure_name, final_name = {}, f'closure_{attempt:03d}.json', f'final_{attempt:03d}.json'
        try:
            again = artifacts(seals)                           # the seals are taken with this already-priced pass
            bound = expected if state == 'completed' else kept      # a failed attempt binds what it left
            changed = sorted(n for n in set(kept) | set(again) | set(bound)
                             if not kept.get(n) == again.get(n) == bound.get(n))
            before = seal_of(closure_name)
            if folder.read(closure_name) != data:
                changed.append(closure_name)
            seals[closure_name] = before if seal_of(closure_name) == before else None
        except (OSError, ResourceBoundError) as error:
            changed = [f'unreadable: {type(error).__name__}']
        verified = time.monotonic()
        durable = verified - entered                           # entry until closure durable and artifacts verified
        final = {
            'schema': SCHEMA, 'attempt': attempt, 'closure_record_sha256': hashlib.sha256(data).hexdigest(),
            'closure_record_bytes': len(data), 'closure_record_write_s': now - mark,
            'artifact_verification_s': verified - now, 'artifacts_verified': not changed,
            'artifacts_changed': changed[:16] + ([f'and {len(changed) - 16} more'] if len(changed) > 16 else []),
            'retained_inner_bytes_with_closure': None if retained is None else retained + len(data),
            'retained_inner_bound_with_final': None if retained is None else retained + len(data) + FINAL_MAX,
            'entry_to_closure_record_durable_s': durable, 'claim_wall_s': grant, 'recorded_state': state,
            'final_state': 'overrun' if durable > grant else state if not changed else 'publication_changed',
            'prior_charged_wall_s': spent, 'cumulative_durable_wall_s': spent + durable,
            'unmeasured_residual': 'the write of this final record only: one create-only write and two fsyncs of '
                                   'a record of a few hundred bytes. It is not measured and not bounded here; '
                                   'closure_reserve_s is a scheduling margin, not a limit on any fsync. Without '
                                   'this record the attempt is not completed and costs at least its grant. An '
                                   'external complete-process timeout must cover this tail.'}
        if set(final) != FINAL_FIELDS:
            raise RuntimeError('Final record fields differ from the registered schema')
        if len(_dump(final)) > FINAL_MAX:
            raise RuntimeError('Final record above its reserved size; not written')
        final_data = _dump(final)
        folder.write(final_name, final_data)
        # The last write is now behind us. Before any success is returned: the final record must be exactly what
        # was written, and every file sealed above (committed artifacts, closure record) must be in the state it
        # was hashed in, with no other file of these kinds. One small read and one stat per file; no third pass
        # over contents. Its time is inside the grant and inside the launcher's and the watchdog's wall.
        mark, late = time.monotonic(), []
        try:
            if folder.read(final_name, FINAL_MAX) != final_data:
                late.append(final_name)
        except (OSError, ResourceBoundError):
            late.append(final_name)
        try:
            names_now = folder.names()
        except OSError:
            names_now, late = [], late + ['unreadable: directory']
        for name in sorted(set(seals) | {n for n in names_now if bound_kind(n)}):
            try:
                current = seal_of(name)
            except OSError:
                current = None
            if seals.get(name) is None or current != seals[name]:
                late.append(name)
        returned = time.monotonic() - entered
        outcome = final['final_state']
        if outcome == 'completed':
            outcome = 'publication_changed' if late else 'overrun' if returned > grant else outcome
        check = {'verified': not late, 'changed': late[:16], 'files_restatted': len(seals), 'seconds': time.monotonic() - mark,
                 'final_record_sha256': hashlib.sha256(final_data).hexdigest(), 'final_record_bytes': len(final_data),
                 'meaning': 'state after the last write of this attempt. The final record on disk was written before '
                            'this check and cannot record it: the state returned here, and recorded by the launcher, '
                            'decides. Changes after this return are outside any check.'}
        return {**closure, 'state': outcome, 'recorded_state': state, 'final': final, 'last_write_check': check,
                'returned_after_s': returned, 'worker_report': report}
    finally:
        folder.close()


# ----------------------------------------------------------------------------- external whole-process bound

EXTERNAL_FIELDS = frozenset({'schema', 'state', 'wall_s', 'limits', 'exit_code', 'peak_aggregate_rss_bytes',
                             'peak_sampled_rchar_bytes', 'samples', 'processes_seen', 'supervisor_result',
                             'job_sha256', 'covers', 'not_covered', 'record_folder', 'log_discarded_bytes',
                             'retained'})
_SUPERVISOR = ('import json, sys\n'
               'sys.path.insert(0, sys.argv[1])\n'
               'from scripts.landscape_qualification.city import header_census as H\n'
               'fault = json.loads(sys.argv[4]) if sys.argv[4] else None\n'
               'overrides = json.loads(sys.argv[5]) if sys.argv[5] else None\n'
               'result = H.run_census(sys.argv[2], sys.argv[3], overrides=overrides, _fault=fault)\n'
               'print(json.dumps({**{k: result.get(k) for k in ("state", "recorded_state", "attempt", "census_sha256")},\n'
               '                  "last_write_verified": result["last_write_check"]["verified"],\n'
               '                  "final_record_sha256": result["last_write_check"]["final_record_sha256"]}))\n')


def _tree(pid):
    """``pid`` and its live descendants (the worker runs in its own session, so a process group is not enough)."""
    seen, queue = [], [pid]
    while queue:
        here = queue.pop()
        seen.append(here)
        try:
            for task in os.listdir(f'/proc/{here}/task'):
                queue += [int(c) for c in Path(f'/proc/{here}/task/{task}/children').read_text().split()]
        except (OSError, ValueError):
            pass
    return seen


def launch_bounded(job_path, job_sha256, record_folder=None, *, wall_s=None, rss_bytes=None, rchar_bytes=None,
                   python=None, overrides=None, _fault=None, interval_s=0.05, ownership_fd=None):
    """The launcher bound: run the supervisor as a child and kill its whole process tree at ``wall_s``, or when
    the summed resident memory or the summed read counters exceed their caps.

    Nothing is created before the job has been read under its digest and validated (an actual job that is not
    admitted is refused here), and before the record folder has been shown canonical, absent or empty, and
    disjoint from every source and from the run root. Where the job binds ``external``, the folder and limits
    are taken from it and any argument must repeat it.

    ``wall_s`` runs from entry into this function until the external record is durable. A record that became
    durable too late is followed by an overrun marker and the call returns ``overrun``. This function cannot
    bound its own last write or its caller's imports: ``census_watchdog.py`` does, and its verdict decides
    completion.
    """
    began = time.monotonic()
    job = validate_job(json.loads(bounded_bytes(job_path, MAX_JOB_BYTES, job_sha256)), job_sha256)
    given = {'record_folder': None if record_folder is None else os.fspath(record_folder), 'wall_s': wall_s,
             'rss_bytes': rss_bytes, 'rchar_bytes': rchar_bytes, 'profile_overrides': overrides}
    if job['external'] is not None:
        if any(v is not None and v != job['external'][k] for k, v in given.items()):
            raise CensusRefused('The outer record folder, limits or profile overrides differ from what the job binds')
        given = {k: job['external'][k] for k in given}
    overrides = given['profile_overrides']
    record_folder, wall_s, rss_bytes, rchar_bytes = (given[k] for k in ('record_folder', 'wall_s', 'rss_bytes',
                                                                        'rchar_bytes'))
    for value in (wall_s, rss_bytes, rchar_bytes):
        if type(value) not in (int, float) or not 0 < value < 1e15:
            raise ValueError('External limits must be positive finite numbers')
    if not isinstance(record_folder, str):
        raise ValueError('An outer record folder is required')
    protect(job, record_folder)                       # sources, run root and record folder: before any create
    reserved = job['reservation']
    if reserved['checkpoints_and_census'] < 1:
        raise ResourceBoundError('max_retained_bytes cannot hold the reserved records; nothing was written')
    if os.path.lexists(record_folder) and (not os.path.isdir(record_folder) or os.path.islink(record_folder)
                                           or os.listdir(record_folder)):
        raise ResourceBoundError('An external launch record already exists; one launch only, no automatic replay')
    if not os.path.isdir(os.path.dirname(record_folder)):
        raise CensusRefused('The parent of the outer record folder must already exist')
    os.mkdir(record_folder, 0o700) if not os.path.lexists(record_folder) else None
    record_folder = Path(record_folder)
    pinned = Supervision(record_folder)
    try:
        if pinned.names():
            raise ResourceBoundError('An external launch record already exists; one launch only, no automatic replay')
        if ownership_fd is not None:
            # The only handoff of the record folder to a caller (the watchdog): written here, after the job was
            # validated, every path protected, and the folder created or found empty and pinned. Without this
            # line the caller has no authority over the path the job declares.
            held = os.fstat(pinned.fd)
            os.write(ownership_fd, (json.dumps({'job_sha256': job_sha256, 'record_folder': str(record_folder),
                                                'st_dev': held.st_dev, 'st_ino': held.st_ino}) + '\n').encode())
        root = str(Path(__file__).resolve().parents[3])
        log_r, log_w = os.pipe()
        os.set_blocking(log_r, False)
        logged, discarded = bytearray(), 0

        def drain():
            nonlocal discarded
            while True:
                try:
                    part = os.read(log_r, 65536)
                except BlockingIOError:
                    return
                if not part:
                    return
                room = max(0, job['limits']['max_log_bytes'] - len(logged))
                logged.extend(part[:room])
                discarded += len(part) - min(room, len(part))
        started = time.monotonic()
        try:
            process = subprocess.Popen(
                [python or sys.executable, '-B', '-c', _SUPERVISOR, root, str(job_path), job_sha256,
                 json.dumps(_fault) if _fault else '', json.dumps(overrides) if overrides else ''],
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=log_w, cwd='/', start_new_session=True,
                env={'PATH': '/usr/bin:/bin', 'LC_ALL': 'C.UTF-8', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
                     'MKL_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1', 'CUDA_VISIBLE_DEVICES': '',
                     'HOME': '/nonexistent', 'TMPDIR': '/nonexistent'})
        finally:
            os.close(log_w)
        state, peak_rss, samples, read, everyone = None, 0, 0, {}, set()
        while process.poll() is None:
            drain()
            tree = _tree(process.pid)
            everyone.update(tree)
            rss = 0
            for pid in tree:
                seen = _proc(pid)
                if seen:
                    rss += seen.get('VmRSS', 0)
                    read[pid] = max(read.get(pid, 0), seen.get('io', {}).get('rchar', 0))
            samples += 1
            peak_rss = max(peak_rss, rss)
            elapsed = time.monotonic() - began
            state = ('killed_wall' if elapsed > wall_s else 'killed_rss' if rss > rss_bytes
                     else 'killed_rchar' if sum(read.values()) > rchar_bytes else None)
            if state:
                for pid in sorted(everyone, reverse=True):
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError):
                        pass
                break
            time.sleep(interval_s)
        output = process.stdout.read(EXTERNAL_MAX)    # one short line; never an unbounded read
        process.stdout.close()
        process.wait()
        drain()
        os.close(log_r)
        wall = time.monotonic() - began
        try:
            result = json.loads(output.decode().strip().splitlines()[-1])
        except (ValueError, IndexError):
            result = None
        if state is None:
            state = 'exited' if wall <= wall_s else 'overrun'
        pinned.write('supervisor.log', bytes(logged))
        inner = Path(job['run_root']) / 'census'
        try:
            inner_bytes = sum(os.lstat(inner / n).st_size for n in os.listdir(inner))
        except OSError:
            inner_bytes = 0
        outer_bound = len(logged) + EXTERNAL_MAX + OVERRUN_MAX + WATCHDOG_MAX
        retained = {'run_folder_bytes': inner_bytes, 'supervisor_log_bytes': len(logged),
                    'this_record_bound': EXTERNAL_MAX, 'overrun_marker_bound': OVERRUN_MAX,
                    'watchdog_record_bound': WATCHDOG_MAX, 'complete_operation_bound': inner_bytes + outer_bound,
                    'limit': reserved['limit'], 'within_limit': inner_bytes + outer_bound <= reserved['limit']}
        if state == 'exited' and not retained['within_limit']:
            state = 'retained_cap_exceeded'
        record = {'schema': SCHEMA + '/external', 'state': state, 'wall_s': wall,
                  'limits': {'wall_s': wall_s, 'aggregate_rss_bytes': rss_bytes, 'aggregate_rchar_bytes': rchar_bytes},
                  'exit_code': process.returncode, 'peak_aggregate_rss_bytes': peak_rss,
                  'peak_sampled_rchar_bytes': sum(read.values()), 'samples': samples, 'processes_seen': len(everyone),
                  'supervisor_result': result, 'job_sha256': job_sha256, 'record_folder': str(record_folder),
                  'log_discarded_bytes': discarded, 'retained': retained,
                  'covers': 'this launcher from entry: job validation and path protection, supervisor interpreter '
                            'start and imports, ledger and entry checks, the worker, publication, closure and '
                            'final-record writes, supervisor exit, the supervisor log write',
                  'not_covered': 'the caller\'s interpreter start and imports, and writing this record; the '
                                 'watchdog covers both. Memory and read counters are sampled every '
                                 f'{interval_s} s: peaks between samples and reads of a process that exits '
                                 'between samples are missed; this launcher\'s own use is not in them'}
        if set(record) != EXTERNAL_FIELDS:
            raise RuntimeError('External record fields differ from the registered schema')
        data = _dump(record)
        if len(data) > EXTERNAL_MAX:
            raise RuntimeError('External record above its reserved size; not written')
        pinned.write('external_000.json', data)
        total = time.monotonic() - began
        if total > wall_s and state == 'exited':      # durable, but too late: say so durably and to the caller
            pinned.write('external_overrun_000.json', _dump({
                'schema': SCHEMA + '/external-overrun', 'entry_to_record_durable_s': total, 'wall_s': wall_s,
                'external_record_sha256': hashlib.sha256(data).hexdigest()}))
            return {**record, 'state': 'overrun', 'recorded_state': state, 'entry_to_record_durable_s': total}
        return record
    finally:
        pinned.close()
