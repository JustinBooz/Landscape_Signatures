"""Finite, capture-table-only availability census. No repeat-place or feature inference.

The CLI is inert until given an exact source, expected SHA-256/row count, a new output
folder and explicit caps. It hashes the complete pinned file before decoding only the
19 named metadata columns. Counts describe recorded-field availability, not visits.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import resource
import stat
import time

from graph_pipeline.explanatory_axes.multilevel import schema as S

COLUMNS = ('capture_id', 'source_code', 'capture_track', 'development_only',
           'capture_supported', 'coord_basis', 'capture_e', 'capture_n',
           'date_resolution', 'date_basis', 'year', 'season',
           'census_captured_at', 'census_matched', 'sequence_id', 'creator_id',
           'identity_stratum', 'n_rows', 'n_supported_views')
TYPES = dict(capture_id='int64', source_code='int8', capture_track='int8',
             development_only='bool', capture_supported='bool', coord_basis='int8',
             capture_e='double', capture_n='double', date_resolution='int8',
             date_basis='int8', year='int16', season='int8',
             census_captured_at='int64', census_matched='bool', sequence_id='string',
             creator_id='int64', identity_stratum='int8', n_rows='int16',
             n_supported_views='int8')
ENUMS = dict(source_code=S.SOURCES, capture_track=S.CAPTURE_TRACK,
             coord_basis=S.COORD_BASIS, date_resolution=S.DATE_RESOLUTION,
             date_basis=S.DATE_BASIS, season=S.SEASONS,
             identity_stratum=S.STRATA)
HARD = dict(max_wall_seconds=600, max_cpu_seconds=120, max_rss_bytes=2 << 30,
            max_read_bytes=5 << 28, max_output_bytes=8 << 20,
            max_histogram_keys=50000, max_batch_bytes=64 << 20)
BATCH_ROWS = 16384
FOOTER_CAP = 1 << 20


class Refusal(RuntimeError):
    pass


@dataclass(frozen=True)
class Caps:
    max_wall_seconds: int = HARD['max_wall_seconds']
    max_cpu_seconds: int = HARD['max_cpu_seconds']
    max_rss_bytes: int = HARD['max_rss_bytes']
    max_read_bytes: int = HARD['max_read_bytes']
    max_output_bytes: int = HARD['max_output_bytes']
    max_histogram_keys: int = HARD['max_histogram_keys']
    max_batch_bytes: int = HARD['max_batch_bytes']

    def __post_init__(self):
        for key, ceiling in HARD.items():
            value = getattr(self, key)
            if type(value) is not int or not 0 < value <= ceiling:
                raise ValueError(f'{key} must be a positive integer no larger than {ceiling}')


def _identity(st):
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]


def _rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024  # Linux KiB


def _physical_read_bytes():
    with open('/proc/self/io', encoding='ascii') as handle:
        for line in handle:
            if line.startswith('read_bytes:'):
                return int(line.split(':', 1)[1])
    raise Refusal('/proc physical-read counter unavailable')


class Guard:
    def __init__(self, caps):
        self.caps = caps
        self.wall_start = time.monotonic()
        self.cpu_start = time.process_time()
        self.physical_start = _physical_read_bytes()
        self.hash_bytes = 0
        self.parquet_bytes = 0
        self.peak_batch_bytes = 0

    def check(self):
        if time.monotonic() - self.wall_start > self.caps.max_wall_seconds:
            raise Refusal('Wall-time cap exceeded')
        if time.process_time() - self.cpu_start > self.caps.max_cpu_seconds:
            raise Refusal('CPU-time cap exceeded')
        if _rss() > self.caps.max_rss_bytes:
            raise Refusal('Process peak RSS cap exceeded')

    def charge(self, size, kind):
        if self.hash_bytes + self.parquet_bytes + size > self.caps.max_read_bytes:
            raise Refusal('Combined full-hash and Parquet logical read cap exceeded')
        if kind == 'hash':
            self.hash_bytes += size
        else:
            self.parquet_bytes += size
        self.check()

    def cost(self):
        self.check()
        return dict(full_hash_bytes=self.hash_bytes,
                    parquet_logical_read_bytes=self.parquet_bytes,
                    combined_logical_read_bytes=self.hash_bytes + self.parquet_bytes,
                    physical_read_bytes_delta=_physical_read_bytes() - self.physical_start,
                    peak_decoded_batch_bytes=self.peak_batch_bytes,
                    peak_process_rss_bytes=_rss(),
                    wall_seconds=time.monotonic() - self.wall_start,
                    cpu_seconds=time.process_time() - self.cpu_start)


class _Reader(io.RawIOBase):
    def __init__(self, fd, size, guard):
        super().__init__()
        self.fd, self.size, self.guard = fd, size, guard
        self.pos = self.footer_bytes = 0
        self.phase = 'footer'

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, offset, whence=os.SEEK_SET):
        pos = offset if whence == os.SEEK_SET else self.pos + offset if whence == os.SEEK_CUR else self.size + offset
        if type(pos) is not int or not 0 <= pos <= self.size:
            raise Refusal('Parquet seek outside pinned file')
        self.pos = pos
        return pos

    def read(self, size=-1):
        if size is None or size < 0:
            size = self.size - self.pos
        size = min(size, self.size - self.pos)
        if self.phase == 'footer' and self.footer_bytes + size > FOOTER_CAP:
            raise Refusal('Parquet footer/header read cap exceeded')
        self.guard.charge(size, 'parquet')
        data = os.pread(self.fd, size, self.pos)
        if len(data) != size:
            raise Refusal('Pinned Parquet file shortened during read')
        self.pos += size
        if self.phase == 'footer':
            self.footer_bytes += size
        return data

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)


def _enum(value, labels):
    if value is None:
        return 'null'
    if type(value) is not int or not 0 <= value < len(labels):
        return 'invalid'
    return labels[value]


def _boolean(value):
    return 'null' if value is None else 'true' if value is True else 'false'


def _finite_pair(e, n):
    return type(e) is float and type(n) is float and math.isfinite(e) and math.isfinite(n)


def _year(value):
    return str(value) if type(value) is int and value > 0 else 'null' if value is None else 'nonpositive'


def _inc_hist(hist, key, cap, all_hists):
    if key not in hist and sum(len(h) for h in all_hists) >= cap:
        raise Refusal('Histogram cardinality cap exceeded')
    hist[key] += 1


def _rows(batch, state, guard, caps):
    if batch.schema.names != list(COLUMNS):
        raise Refusal('Projected batch columns differ from frozen projection')
    if batch.nbytes > caps.max_batch_bytes:
        raise Refusal('Decoded batch exceeds byte cap')
    guard.peak_batch_bytes = max(guard.peak_batch_bytes, batch.nbytes)
    columns = [batch.column(i).to_pylist() for i in range(len(COLUMNS))]
    h1, h2, h3 = state['hists']
    for values in zip(*columns):
        row = dict(zip(COLUMNS, values))
        if type(row['capture_id']) is not int or row['capture_id'] != state['rows']:
            raise Refusal('capture_id is not exactly contiguous from zero')
        state['rows'] += 1
        enum = {name: _enum(row[name], labels) for name, labels in ENUMS.items()}
        for name, label in enum.items():
            state['enum_buckets'][name][label] += 1
        for name in ('development_only', 'capture_supported', 'census_matched'):
            state['boolean_buckets'][name][_boolean(row[name])] += 1
        source, track = enum['source_code'], enum['capture_track']
        key = (source, track, _boolean(row['development_only']), _boolean(row['capture_supported']))
        if key not in state['strata'] and len(state['strata']) >= caps.max_histogram_keys:
            raise Refusal('Stratum cardinality cap exceeded')
        counts = state['strata'][key]
        counts['captures'] += 1
        for name in ('n_rows', 'n_supported_views'):
            value = row[name]
            if type(value) is not int:
                counts[name + '_null'] += 1
            else:
                counts['sum_' + name] += value
                if value < 0:
                    counts[name + '_negative'] += 1
        coords = _finite_pair(row['capture_e'], row['capture_n'])
        basis = enum['coord_basis']
        resolution = enum['date_resolution']
        year = type(row['year']) is int and row['year'] > 0
        seq = isinstance(row['sequence_id'], str) and bool(row['sequence_id'].strip())
        timestamp = type(row['census_captured_at']) is int and row['census_captured_at'] > 0
        creator = type(row['creator_id']) is int and row['creator_id'] > 0
        if coords:
            counts['finite_coords'] += 1
            counts['finite_coords_basis_' + basis] += 1
        else:
            counts['coords_null_or_nonfinite'] += 1
        if year: counts['positive_year'] += 1
        else: counts['year_null_or_nonpositive'] += 1
        counts['date_resolution_' + resolution] += 1
        if resolution in S.DATE_RESOLUTION[:4]: counts['date_resolution_day_or_finer'] += 1
        if row['census_matched'] is True: counts['census_matched'] += 1
        if timestamp: counts['positive_census_timestamp'] += 1
        if seq: counts['nonempty_sequence'] += 1
        if creator: counts['positive_creator'] += 1
        if (coords and basis in ('own_manifest', 'census') and year and
                resolution in S.DATE_RESOLUTION[:4] and seq and row['capture_supported'] is True):
            counts['joint_recorded_field_availability'] += 1
        _inc_hist(h1, (source, _year(row['year']), enum['date_basis']), caps.max_histogram_keys, state['hists'])
        _inc_hist(h2, (source, resolution, enum['date_basis']), caps.max_histogram_keys, state['hists'])
        _inc_hist(h3, (source, enum['identity_stratum'], basis), caps.max_histogram_keys, state['hists'])
    guard.check()


def _records(counter, names):
    return [dict(zip(names, key), captures=value) for key, value in sorted(counter.items())]


def census(source, expected_sha256, expected_rows, output_dir, caps=Caps()):
    """Run once against a caller-authorized exact source; never auto-launches."""
    import pyarrow.parquet as pq

    if not isinstance(caps, Caps): raise ValueError('Caps required')
    if not isinstance(expected_sha256, str) or len(expected_sha256) != 64 or any(c not in '0123456789abcdef' for c in expected_sha256):
        raise ValueError('Expected lowercase SHA-256 required')
    if type(expected_rows) is not int or expected_rows <= 0:
        raise ValueError('Positive exact expected row count required')
    source, output_dir = Path(source), Path(output_dir)
    if output_dir.exists() or not output_dir.parent.is_dir():
        raise Refusal('Output must be a new directory under an existing parent')
    guard = Guard(caps)
    fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        initial_stat = os.fstat(fd)
        if not stat.S_ISREG(initial_stat.st_mode): raise Refusal('Source is not a regular file')
        identity = _identity(initial_stat)
        def check_source():
            if _identity(os.fstat(fd)) != identity or _identity(os.stat(source, follow_symlinks=False)) != identity:
                raise Refusal('Source identity drift')
            guard.check()
        check_source()
        if initial_stat.st_size > caps.max_read_bytes:
            raise Refusal('Full source hash cannot fit read cap')
        reader = _Reader(fd, initial_stat.st_size, guard)
        parquet = pq.ParquetFile(reader, pre_buffer=False)
        check_source()
        if parquet.metadata.num_rows != expected_rows:
            raise Refusal('Parquet footer row count differs from expected total')
        if parquet.metadata.num_row_groups <= 0:
            raise Refusal('No Parquet row groups')
        names = parquet.schema_arrow.names
        if any(names.count(c) != 1 or str(parquet.schema_arrow.field(c).type) != TYPES[c] for c in COLUMNS):
            raise Refusal('Missing, duplicated or wrong-type projected metadata column')
        for c in COLUMNS:
            index = parquet.schema_arrow.get_field_index(c)
            if parquet.metadata.schema.column(index).path != c:
                raise Refusal('Projected field is not one primitive physical column')
        compressed = sum(parquet.metadata.row_group(i).column(parquet.schema_arrow.get_field_index(c)).total_compressed_size
                         for i in range(parquet.metadata.num_row_groups) for c in COLUMNS)
        if initial_stat.st_size + reader.footer_bytes + compressed > caps.max_read_bytes:
            raise Refusal('Full hash plus projected columns exceed read cap before body access')
        # Hash the same pinned descriptor before Arrow is permitted to decode any rows.
        h = hashlib.sha256()
        pos = 0
        while pos < initial_stat.st_size:
            size = min(1 << 20, initial_stat.st_size - pos)
            guard.charge(size, 'hash')
            block = os.pread(fd, size, pos)
            if len(block) != size: raise Refusal('Source shortened while hashing')
            h.update(block)
            pos += size
        check_source()
        if h.hexdigest() != expected_sha256:
            raise Refusal('Full-file SHA-256 differs from expected producer digest')
        reader.phase = 'projected'
        state = dict(rows=0, strata=defaultdict(Counter), enum_buckets=defaultdict(Counter),
                     boolean_buckets=defaultdict(Counter), hists=(Counter(), Counter(), Counter()))
        for batch in parquet.iter_batches(batch_size=BATCH_ROWS, columns=list(COLUMNS), use_threads=False):
            check_source()
            _rows(batch, state, guard, caps)
            check_source()
        check_source()
        if state['rows'] != expected_rows:
            raise Refusal('Decoded row count differs from exact expected total')
        h1, h2, h3 = state['hists']
        scan_cost = guard.cost()
        scan_cost['parquet_footer_logical_bytes'] = reader.footer_bytes
        scan_cost['parquet_projected_logical_bytes'] = guard.parquet_bytes - reader.footer_bytes
        result = dict(schema='national_capture_recorded_availability/1',
                      interpretation='Recorded-field availability only; no visit or repeat qualification',
                      campaign_verification_field='absent', source=str(source),
                      source_identity=identity, source_sha256=h.hexdigest(),
                      expected_rows=expected_rows, counted_rows=state['rows'],
                      projected_columns=list(COLUMNS), batch_rows=BATCH_ROWS,
                      projected_footer_compressed_bytes=compressed,
                      enum_buckets={k:dict(sorted(v.items())) for k,v in sorted(state['enum_buckets'].items())},
                      boolean_buckets={k:dict(sorted(v.items())) for k,v in sorted(state['boolean_buckets'].items())},
                      strata=[dict(source_code=k[0], capture_track=k[1], development_only=k[2],
                                   capture_supported=k[3], **dict(sorted(v.items())))
                              for k,v in sorted(state['strata'].items())],
                      histograms=dict(source_year_date_basis=_records(h1, ('source_code','year','date_basis')),
                                      source_date_resolution_date_basis=_records(h2, ('source_code','date_resolution','date_basis')),
                                      source_identity_stratum_coord_basis=_records(h3, ('source_code','identity_stratum','coord_basis'))),
                      caps=vars(caps), cost=scan_cost,
                      cost_scope='Source hash and full projected scan before result serialization; completion.json records the committed result cost')
        payload = (json.dumps(result, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
        if len(payload) + 8192 > caps.max_output_bytes:
            raise Refusal('Result exceeds output byte cap')
        check_source()
        output_dir.mkdir(mode=0o700)
        with (output_dir / 'result.json').open('xb') as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        check_source()
        complete_cost = guard.cost()
        complete_cost['parquet_footer_logical_bytes'] = reader.footer_bytes
        complete_cost['parquet_projected_logical_bytes'] = guard.parquet_bytes - reader.footer_bytes
        completion = dict(schema='national_capture_availability_completion/1',
                          result_sha256=hashlib.sha256(payload).hexdigest(),
                          result_bytes=len(payload), cost=complete_cost,
                          cost_scope='Through committed result.json; completion receipt publication follows')
        completion_bytes = (json.dumps(completion, sort_keys=True, separators=(',', ':')) + '\n').encode()
        if len(payload) + len(completion_bytes) > caps.max_output_bytes:
            raise Refusal('Combined output exceeds byte cap')
        with (output_dir / 'completion.json').open('xb') as handle:
            handle.write(completion_bytes)
            handle.flush()
            os.fsync(handle.fileno())
        return result
    finally:
        os.close(fd)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--expected-sha256', required=True)
    parser.add_argument('--expected-rows', required=True, type=int)
    parser.add_argument('--output-dir', required=True)
    for name, value in HARD.items():
        parser.add_argument('--' + name.replace('_', '-'), type=int, default=value)
    args = parser.parse_args(argv)
    caps = Caps(**{key:getattr(args,key) for key in HARD})
    result = census(args.source, args.expected_sha256, args.expected_rows, args.output_dir, caps)
    print(json.dumps(dict(output_dir=args.output_dir, rows=result['counted_rows'], cost=result['cost'])))


if __name__ == '__main__':
    main()
