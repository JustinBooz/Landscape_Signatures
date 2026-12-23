"""Bounded national metadata acquisition, generated-fixture qualification only.

No CLI or API admits real metadata rows, TARs, imagery or feature arrays. The
source-header forecast describes a future operation, separately reviewable.
"""
from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import hashlib
import heapq
import json
import os
from pathlib import Path
import resource
import stat
import time

import pyarrow as pa
import pyarrow.parquet as pq

from scripts.landscape_qualification.national import national_roster as R

A = R.A
VERSION = 'national_metadata_fixture_v1'
OUT = R.OUT.parent / 'national_metadata_v1'
HEADER_PLAN = R.OUT / 'successor_v3/preflight.json'
HEADER_SHA = 'f8407508e275e7e638e0fe0ec1647b81d996bb689099c013c130a438c028c432'
COLUMNS = {k: R.COLUMNS[k] for k in ('manifest', 'rows', 'captures', 'groups')}
KEYS = dict(manifest='global_index', rows='global_index', captures='capture_id', groups='group_id')
STAGES = ('denominator', 'canonical', 'captures', 'groups', 'summary')
LIMITS = dict(cap=4096, batch_rows=4096, own_rss_bytes=4 << 30,
              host_headroom_bytes=24 << 30, disk_floor_bytes=40 << 30,
              wall_seconds=1800, cpu_seconds=1500, output_bytes=64 << 20,
              attempts=2, fixture_source_bytes=64 << 20, fixture_rows=100000, fixture_projected_row_group_bytes=64 << 20)
ROLE_BYTES = dict(denominator=12 << 20, canonical=12 << 20, captures=8 << 20,
                  groups=8 << 20, summary=4 << 20)
SOURCES = (*R.SOURCES, 'unknown_closed')
CELLS = tuple(f'{s}/{u}' for s in SOURCES for u in R.SUPPORT)
CLOSED = dict(raw_image_access_authorized=False, feature_access_authorized=False,
              national_population_qualified=False, gate_B_complete=False)


def require(ok, message):
    R.require(ok, message)


def encoded(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def ident(path):
    p = Path(path)
    st = p.lstat()
    require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1, 'source/receipt must be a single-link regular file')
    return A.stamp(p)


def directory(path):
    st = Path(path).lstat()
    require(stat.S_ISDIR(st.st_mode), 'directory replaced or symlinked')
    return dict(device=st.st_dev, inode=st.st_ino)


def enum(value, values):
    return values[value] if R.integer(value, 0, len(values)-1) else 'unknown_closed'


def text_value(value, limit=1024):
    return isinstance(value, str) and 0 < len(value.encode()) <= limit


def native_labels(row):
    if row is None:
        return dict(source_code='missing', support_code='missing', support_status='unknown_closed', mask_status='missing')
    source = enum(row.get('source_code'), R.SOURCES)
    support = enum(row.get('support_status'), R.SUPPORT[:-1])
    bits, usable, n = (row.get(k) for k in ('retained_bits', 'usable_bits', 'n_usable'))
    valid = (R.integer(bits, 0, (1 << 64)-1) and R.integer(usable, 0, (1 << 64)-1)
             and R.integer(n, 0, 64) and usable.bit_count() == n and usable & ~bits == 0)
    valid = valid and not ((support == 'supported' and n == 0) or (support == 'fully_masked' and bits != 0)
                           or (support == 'all_zero_code' and n != 0))
    return dict(source_code=source, support_code=support,
                support_status=support if valid else 'unknown_closed', mask_status='consistent' if valid else 'unknown_closed')


def record(manifest, row):
    require(text_value(manifest.get('image_uid'), 512), 'missing/oversized native UID')
    require(text_value(manifest.get('embedding_file'), 256) and Path(manifest['embedding_file']).name == manifest['embedding_file'], 'invalid native shard')
    require(R.integer(manifest.get('row_index_in_file')), 'missing native row-in-shard identity')
    require(text_value(manifest.get('sample_key'), 512) and '/' not in manifest['sample_key'], 'invalid native sample key')
    require(manifest.get('image_type') in ('img', 'img1', 'img2'), 'unknown image type')
    source = manifest.get('source') if manifest.get('source') in R.SOURCES else 'unknown_closed'
    labels = native_labels(row)
    if source != 'unknown_closed' and labels['source_code'] not in ('missing', 'unknown_closed'):
        require(source == labels['source_code'], 'native/manifest source disagreement')
    # Native support is an R06 sparse-patch label, never proof of dense absence.
    result = dict(manifest=manifest, native=row, source=source, **labels,
                  archive_residence='unknown_closed', dense_family_availability='unknown_closed', **CLOSED)
    require(len(encoded(result)) <= 2800, 'candidate exceeds finite per-record allowance')
    return result


def rank(generation, gi, uid):
    return int(R.digest([generation, gi, uid]), 16)


def select_stream(manifest, native, generation, cap):
    """Strict explicit-key merge, constant cell counters and <=cap+45 candidates."""
    require(R.integer(cap, 1, LIMITS['cap']), 'invalid engineering cap')
    counts = Counter({cell: 0 for cell in CELLS}); raw = Counter(); best = {}; heap = []
    native_counts = Counter({cell: 0 for cell in CELLS}); native_raw = Counter()
    def account_native(value):
        labels = native_labels(value)
        native_counts[labels['source_code'] + '/' + labels['support_status']] += 1
        for field, label in labels.items(): native_raw[field + ':' + label] += 1
    n = next(native, None); extras = matched = total = missing = 0
    for m in manifest:
        gi = m['global_index']
        while n is not None and n['global_index'] < gi:
            extras += 1; account_native(n); n = next(native, None)
        r = n if n is not None and n['global_index'] == gi else None
        if r is not None: matched += 1; account_native(n); n = next(native, None)
        else: missing += 1
        value = record(m, r); total += 1
        cell = value['source'] + '/' + value['support_status']; counts[cell] += 1
        raw['manifest_source:' + value['source']] += 1
        for k in ('source_code', 'support_code', 'mask_status'): raw[k + ':' + value[k]] += 1
        priority = rank(generation, gi, m['image_uid'])
        item = (-priority, -gi, value)
        if len(heap) < cap: heapq.heappush(heap, item)
        elif item[:2] > heap[0][:2]: heapq.heapreplace(heap, item)
        if cell not in best or (priority, gi) < best[cell][:2]: best[cell] = (priority, gi, value)
    while n is not None: extras += 1; account_native(n); n = next(native, None)
    # One representative per observed cell first. If cap is tighter than occupied
    # cells, hash-order cells; report unrepresented cells rather than overpromise.
    seeds = sorted(best, key=lambda c: (R.digest([generation, 'cell', c]), c))[:cap]
    chosen = {best[c][1]: best[c][2] for c in seeds}
    for _, _, value in sorted(heap, key=lambda t: (-t[0], -t[1])):
        if len(chosen) >= cap: break
        chosen.setdefault(value['manifest']['global_index'], value)
    selected = [chosen[k] for k in sorted(chosen)]
    require(len({r['manifest']['image_uid'] for r in selected}) == len(selected), 'duplicate selected UID')
    selected_counts = Counter(r['source'] + '/' + r['support_status'] for r in selected)
    return dict(manifest_rows=total, native_rows=matched+extras, matched_rows=matched,
                missing_native_rows=missing, extra_native_rows=extras, selected=selected,
                coverage=[dict(cell=c, denominator=counts[c], selected=selected_counts[c],
                               missing_from_panel=counts[c] > 0 and selected_counts[c] == 0) for c in CELLS],
                raw_label_denominators=dict(sorted(raw.items())),
                native_source_support_denominator=[dict(cell=c, denominator=native_counts[c]) for c in CELLS],
                native_raw_label_denominators=dict(sorted(native_raw.items())), unselected_manifest_rows=total-len(selected),
                selection='one hash-minimum per occupied source/support cell, then global hash minima; tight caps hash-order cells',
                maximum_retained_candidates=cap+len(CELLS), cap_is_scientific_coverage=False,
                global_uid_uniqueness='not_checked; explicit global-index uniqueness checked; selected/canonical UIDs checked',
                logistical_denominator=dict(unknown_closed=total), **CLOSED)


def closure(selected, canonical_rows, canonical_manifest):
    result = []; uids = {}
    for value in selected:
        m = value['manifest']; uids[m['image_uid']] = m['global_index']
    for gi in sorted(set(canonical_rows) | set(canonical_manifest)):
        m = canonical_manifest.get(gi); r = canonical_rows.get(gi)
        if m is not None:
            require(m['image_uid'] not in uids or uids[m['image_uid']] == gi, 'duplicate selected/canonical UID')
            uids[m['image_uid']] = gi
        canonical = record(m, r) if m is not None else None
        result.append(dict(global_index=gi, record=canonical, native_without_manifest=r if m is None else None))
    by_id = {r['global_index']: r for r in result}; links = []
    for value in selected:
        n = value['native']; gi = value['manifest']['global_index']; target = n.get('canonical_row') if n else None
        status = 'unknown_closed'
        if R.integer(target) and target in by_id:
            node = by_id[target]; c = node['record']; cr = c['native'] if c else None
            if cr is not None and n is not None:
                require(cr.get('canonical_row') == target and cr.get('row_role') == 0, 'canonical target is not a self-canonical row')
                if R.integer(n.get('capture_id')) and R.integer(cr.get('capture_id')):
                    require(n['capture_id'] == cr['capture_id'], 'canonical capture mismatch')
                    if text_value(n.get('view_slot')) and text_value(cr.get('view_slot')):
                        require(n['view_slot'] == cr['view_slot'], 'canonical view mismatch')
                        if enum(n.get('row_role'), A.ROW_ROLES) != 'unknown_closed':
                            require((n['row_role'] == 0) == (gi == target), 'row-role/canonical link mismatch')
                            status = 'metadata_linked_no_access_grant'
        links.append(dict(global_index=gi, canonical_row=target if R.integer(target) else None, status=status))
    return dict(nodes=result, links=links, **CLOSED)


class Budget:
    """Process-local measured caps; checks occur between bounded batches/chunks."""
    def __init__(self, out):
        self.out = Path(out); self.started = time.monotonic(); self.cpu0 = time.process_time()
        self.hash_bytes = 0; self.projected_bytes = 0; self.passes = Counter()
        self.io0 = A.Audit.io_counters(); self.owner = None

    def guard(self):
        if self.owner: self.owner.check()
        require(time.monotonic()-self.started <= LIMITS['wall_seconds'], 'wall allowance exceeded')
        require(time.process_time()-self.cpu0 <= LIMITS['cpu_seconds'], 'CPU allowance exceeded')
        require(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 <= LIMITS['own_rss_bytes'], 'RSS allowance exceeded')
        available = next(int(l.split()[1])*1024 for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:'))
        require(available >= LIMITS['host_headroom_bytes'], 'host memory headroom below 24 GiB')
        fs = os.statvfs(self.out if self.out.exists() else self.out.parent)
        require(fs.f_bavail*fs.f_frsize >= LIMITS['disk_floor_bytes'], 'mount headroom below 40 GiB')

    def costs(self):
        io = A.Audit.io_counters()
        return dict(wall_seconds=time.monotonic()-self.started, cpu_seconds=time.process_time()-self.cpu0,
                    peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                    hash_bytes=self.hash_bytes, projected_compressed_bytes=self.projected_bytes,
                    projected_passes=dict(self.passes), io_delta={k: io[k]-self.io0.get(k, 0) for k in io})


class Output:
    """Fresh or explicitly resumed generation; immutable linked stage receipts.

Pinned directory flock is the ownership anchor. Boundary checks detect path
replacement; this is not atomic protection against arbitrary external races.
Interrupted pending files require review and are never overwritten on resume.
"""
    def __init__(self, path, resume=False):
        self.path = Path(path).absolute(); self.parent = self.path.parent
        self.parent_identity = directory(self.parent)
        if not resume: self.path.mkdir(exist_ok=False)
        self.identity = directory(self.path)
        require(self.identity['device'] == self.parent_identity['device'], 'unexpected output mount')
        self.fd = os.open(self.path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try: fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException: os.close(self.fd); raise
        try:
            self.check()
            require(not any(p.name.endswith('.pending') for p in self.path.iterdir()), 'interrupted pending write needs review')
            if not resume: require(not any(self.path.iterdir()), 'fresh output is not empty')
        except BaseException: self.close(); raise

    def check(self):
        require(directory(self.parent) == self.parent_identity and directory(self.path) == self.identity, 'output directory/mount drift')
        st = os.fstat(self.fd)
        require((st.st_dev, st.st_ino) == (self.identity['device'], self.identity['inode']), 'output anchor drift')
        total = 0
        allowed = {'generation.json':1 << 20, 'preflight_failure.json':64 << 10}
        allowed.update({s+'.json':ROLE_BYTES[s] for s in STAGES})
        allowed.update({s+'.commit.json':16 << 10 for s in STAGES})
        allowed.update({f'attempt_{i}{suffix}.json':(64 if suffix else 16) << 10 for i in range(1, LIMITS['attempts']+1) for suffix in ('', '_end')})
        pending_count = 0
        for p in self.path.iterdir():
            pending_count += p.name.endswith('.pending')
            role = p.name.removesuffix('.pending')
            require(role in allowed, 'unexpected output artifact')
            st = p.lstat(); require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1, 'replaced output artifact')
            require(st.st_size <= allowed[role], 'persisted receipt exceeds role allowance')
            total += st.st_size
        require(pending_count <= 1, 'multiple pending receipts require review')
        require(total <= LIMITS['output_bytes'], 'output byte allowance exceeded')
        return total

    def write(self, name, value, limit=1 << 20):
        self.check(); data = encoded(value)
        require(len(data) <= limit, 'receipt exceeds role allowance')
        require(self.check()+len(data) <= LIMITS['output_bytes'], 'output byte allowance exceeded')
        require(not any(p.name.endswith('.pending') for p in self.path.iterdir()), 'prior pending write requires review')
        pending = name+'.pending'
        fd = os.open(pending, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600, dir_fd=self.fd)
        with os.fdopen(fd, 'wb') as f:
            f.write(data); f.flush(); os.fsync(f.fileno()); inode = os.fstat(f.fileno()).st_ino
        self.check()
        os.link(pending, name, src_dir_fd=self.fd, dst_dir_fd=self.fd, follow_symlinks=False)
        require(os.stat(name, dir_fd=self.fd, follow_symlinks=False).st_ino == inode, 'published receipt replacement')
        os.unlink(pending, dir_fd=self.fd); os.fsync(self.fd); self.check()
        return dict(stat=ident(self.path/name), sha256=sha(data))

    def read(self, name, limit):
        self.check(); p = self.path/name; before = ident(p)
        require(before['bytes'] <= limit, 'checkpoint exceeds role allowance')
        data = p.read_bytes(); require(ident(p) == before, 'checkpoint changed during read')
        return json.loads(data), dict(stat=before, sha256=sha(data))

    def close(self):
        if self.fd is not None: os.close(self.fd); self.fd = None


def hash_file(path, budget, max_bytes):
    before = ident(path); require(before['bytes'] <= max_bytes, 'source exceeds finite input allowance')
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        st = os.fstat(f.fileno()); require((st.st_dev, st.st_ino) == (before['device'], before['inode']), 'source open identity drift')
        for chunk in iter(lambda: f.read(1 << 20), b''):
            budget.guard(); h.update(chunk); budget.hash_bytes += len(chunk)
    require(ident(path) == before, 'source changed while hashing')
    return dict(stat=before, sha256=h.hexdigest())


def fixture_preflight(fixture, budget):
    """Only generated-marked Parquet files under the bound fixture directory."""
    fixture = Path(fixture).absolute(); root = fixture.parent; root_identity = directory(root)
    manifest_binding = hash_file(fixture, budget, 1 << 20); data = json.loads(fixture.read_text())
    require(ident(fixture) == manifest_binding['stat'], 'fixture receipt changed')
    require(data.get('kind') == 'generated_fixture' and text_value(data.get('generation')) and data['generation'].startswith('generated:'), 'real metadata acquisition is not admitted')
    require(set(data.get('sources', {})) == set(COLUMNS), 'fixture requires exactly four projected metadata sources')
    sources = {}
    for name, columns in COLUMNS.items():
        entry = data['sources'][name]; filename = entry.get('file')
        require(isinstance(filename, str) and Path(filename).name == filename, 'fixture path escapes bound root')
        path = root/filename; before = ident(path)
        with pq.ParquetFile(path) as pf:
            marker = pf.schema_arrow.metadata or {}
            require(marker.get(b'qualification_kind') == b'generated_fixture' and marker.get(b'qualification_generation') == data['generation'].encode(), 'unmarked or wrong-generation metadata is closed')
            require(pf.metadata.num_rows <= LIMITS['fixture_rows'], 'fixture row bound exceeded')
            require(KEYS[name] in pf.schema_arrow.names, 'missing explicit join key')
            present = [c for c in columns if c in pf.schema_arrow.names]
            require(all(pa.types.is_integer(pf.schema_arrow.field(c).type) or pa.types.is_floating(pf.schema_arrow.field(c).type) or pa.types.is_string(pf.schema_arrow.field(c).type) or pa.types.is_boolean(pf.schema_arrow.field(c).type) or pa.types.is_null(pf.schema_arrow.field(c).type) for c in present), 'nested/nonprimitive metadata type is not admitted')
            peak_rg = max((sum(pf.metadata.row_group(i).column(pf.schema_arrow.get_field_index(c)).total_uncompressed_size for c in present) for i in range(pf.metadata.num_row_groups)), default=0)
            require(peak_rg <= LIMITS['fixture_projected_row_group_bytes'], 'projected row group exceeds decode-memory allowance')
            projected = sum(pf.metadata.row_group(i).column(pf.schema_arrow.get_field_index(c)).total_compressed_size for i in range(pf.metadata.num_row_groups) for c in present)
            header = dict(rows=pf.metadata.num_rows, maximum_projected_row_group_uncompressed_bytes=peak_rg, columns=present, missing_columns=sorted(set(columns)-set(present)),
                          projected_compressed_bytes=projected, footer_bytes=pf.metadata.serialized_size,
                          schema={c:str(pf.schema_arrow.field(c).type) for c in present})
        require(ident(path) == before, 'source header drift')
        bound = hash_file(path, budget, LIMITS['fixture_source_bytes'])
        require(bound['sha256'] == entry.get('sha256'), 'fixture body differs from receipt')
        sources[name] = dict(**bound, **header)
    require(directory(root) == root_identity, 'fixture mount/directory drift')
    code = {str(p): R.small_binding(p) for p in (Path(__file__), Path(R.__file__), Path(A.__file__))}
    return dict(version=VERSION, generation=data['generation'], fixture=manifest_binding,
                root=str(root), root_identity=root_identity, sources=sources, code=code,
                schema_marker_is_engineering_scope_not_real_authorization=True)


def rows(binding, name, budget):
    budget.guard(); source = binding['sources'][name]; path = Path(source['stat']['path'])
    require(directory(binding['root']) == binding['root_identity'] and ident(path) == source['stat'], 'input path/mount drift')
    previous = -1; budget.passes[name] += 1
    with open(path, 'rb') as f:
        st = os.fstat(f.fileno()); require((st.st_dev, st.st_ino) == (source['stat']['device'], source['stat']['inode']), 'source open drift')
        with pq.ParquetFile(f) as pf:
            for rg in range(pf.metadata.num_row_groups):
                budget.guard()
                budget.projected_bytes += sum(pf.metadata.row_group(rg).column(pf.schema_arrow.get_field_index(c)).total_compressed_size for c in source['columns'])
                for batch in pf.iter_batches(row_groups=[rg], columns=source['columns'], batch_size=LIMITS['batch_rows'], use_threads=False):
                    budget.guard()
                    for r in batch.to_pylist():
                        key = r[KEYS[name]]
                        require(R.integer(key) and key > previous, 'duplicate/nonmonotonic/invalid explicit '+name+' key')
                        previous = key
                        yield r
    require(ident(path) == source['stat'] and directory(binding['root']) == binding['root_identity'], 'input changed during projected pass')


def targeted(binding, name, wanted, budget):
    require(len(wanted) <= LIMITS['cap'], 'closure key bound exceeded')
    found = {}
    # Full projected pass charged, including validation of keys outside targets.
    for r in rows(binding, name, budget):
        if r[KEYS[name]] in wanted:
            require(len(encoded(r)) <= 2000, 'selected closure row exceeds width allowance')
            found[r[KEYS[name]]] = r
    return found


def compute(stage, completed, binding, budget, cap):
    if stage == 'denominator':
        return select_stream(rows(binding, 'manifest', budget), rows(binding, 'rows', budget), binding['generation'], cap)
    selected = completed['denominator']['selected']
    if stage == 'canonical':
        wanted = {r['native']['canonical_row'] for r in selected if r['native'] and R.integer(r['native'].get('canonical_row'))}
        return closure(selected, targeted(binding, 'rows', wanted, budget), targeted(binding, 'manifest', wanted, budget))
    if stage == 'captures':
        wanted = {r['native']['capture_id'] for r in selected if r['native'] and R.integer(r['native'].get('capture_id'))}
        wanted |= {n['record']['native']['capture_id'] for n in completed['canonical']['nodes'] if n['record'] and n['record']['native'] and R.integer(n['record']['native'].get('capture_id'))}
        found = targeted(binding, 'captures', wanted, budget)
        for node in completed['canonical']['nodes']:
            value = node['record']; row = value['native'] if value else None
            if row and value['support_status'] == 'supported' and row.get('capture_id') in found:
                supported = found[row['capture_id']].get('capture_supported')
                require(supported is not False, 'supported canonical view in explicitly unsupported capture')
        return dict(records=[found[k] for k in sorted(found)], missing_ids=sorted(wanted-set(found)), **CLOSED)
    if stage == 'groups':
        caps = completed['captures']['records']; wanted = {r['group_id'] for r in caps if R.integer(r.get('group_id'))}
        found = targeted(binding, 'groups', wanted, budget)
        for c in caps:
            g = found.get(c.get('group_id')); ct = enum(c.get('capture_track'), A.TRACKS)
            gt = enum(g.get('capture_track'), A.TRACKS) if g else 'unknown_closed'
            require(ct == 'unknown_closed' or gt == 'unknown_closed' or ct == gt, 'capture/group track disagreement')
        return dict(records=[found[k] for k in sorted(found)], missing_ids=sorted(wanted-set(found)), **CLOSED)
    caps = {c['capture_id']:c for c in completed['captures']['records']}; groups = {g['group_id']:g for g in completed['groups']['records']}
    links = {l['global_index']:l for l in completed['canonical']['links']}; result = []
    for value in selected:
        n = value['native'] or {}; c = caps.get(n.get('capture_id'), {}); g = groups.get(c.get('group_id'), {})
        track = enum(c.get('capture_track'), A.TRACKS); protection = 'member_closed' if track == 'test' else 'not_member_no_access_grant' if track != 'unknown_closed' else 'unknown_closed'
        status = links[value['manifest']['global_index']]['status']
        if not c or not g or type(c.get('capture_supported')) is not bool: status = 'unknown_closed'
        result.append(dict(global_index=value['manifest']['global_index'], capture_id=n.get('capture_id') if R.integer(n.get('capture_id')) else None, group_id=c.get('group_id') if R.integer(c.get('group_id')) else None,
                           identity_closure=status, capture_track=track, capture_supported=c.get('capture_supported'),
                           identity_stratum=enum(c.get('identity_stratum'), A.STRATA),
                           development_only=c.get('development_only') if type(c.get('development_only')) is bool else 'unknown_closed',
                           protections={p:protection if p == 'capture_track_test' else 'unknown_closed' for p in R.PURPOSES},
                           place_exposure='unknown_closed', dependence_independence='unqualified_closed', **CLOSED))
    return dict(selected_count=len(result), metadata_proposals=result, source_support_interpretation='native sparse-patch support only; no_patch_data/invalid never prove absent dense data',
                canonical_missing_count=sum(x['status']=='unknown_closed' for x in links.values()),
                missing_contracts=R.MISSING, actual_metadata_acquired=False, actual_tar_reads=0,
                result_tables={k:k+'.json' for k in STAGES[:-1]}, **CLOSED)


def run_fixture(fixture, out, cap=4096, resume=False, stop_after=None):
    require(R.integer(cap, 1, LIMITS['cap']), 'invalid engineering cap')
    require(stop_after is None or stop_after in STAGES, 'invalid safe checkpoint')
    owner = Output(out, resume); budget = Budget(out); budget.owner = owner; attempt = None; completed = {}
    try:
        binding = fixture_preflight(fixture, budget); signature = R.digest(dict(binding=binding, cap=cap, limits=LIMITS))
        if resume:
            generation, _ = owner.read('generation.json', 1 << 20)
            require(generation['signature'] == signature and generation['output_identity'] == owner.identity, 'generation/source/code/config binding changed')
        else:
            owner.write('generation.json', dict(version=VERSION, signature=signature, binding=binding, cap=cap, limits=LIMITS,
                                               output_identity=owner.identity, parent_identity=owner.parent_identity, **CLOSED))
        require(generation['parent_identity'] == owner.parent_identity if resume else True, 'parent mount identity changed')
        for i in range(1, LIMITS['attempts']+1):
            if not (owner.path/f'attempt_{i}.json').exists(): attempt = i; break
        require(attempt is not None, 'bounded resume allowance exhausted')
        previous = signature
        for stage in STAGES:
            path = owner.path/(stage+'.json'); cp = owner.path/(stage+'.commit.json')
            if path.exists() or cp.exists():
                require(path.exists() and cp.exists(), 'uncommitted stage requires review')
                commit, _ = owner.read(cp.name, 16 << 10); value, observed = owner.read(path.name, ROLE_BYTES[stage])
                require(commit == dict(previous=previous, payload=observed, signature=signature), 'checkpoint content/identity integrity failed')
                completed[stage] = value; previous = R.digest(commit)
            else: break
        remaining = STAGES[len(completed):]
        require(all(not (owner.path/(s+'.json')).exists() and not (owner.path/(s+'.commit.json')).exists() for s in remaining), 'noncontiguous checkpoints')
        owner.write(f'attempt_{attempt}.json', dict(signature=signature, resumed=resume, prior_stages=list(completed), **CLOSED), 16 << 10)
        for stage in remaining:
            budget.guard(); value = compute(stage, completed, binding, budget, cap)
            budget.guard(); payload = owner.write(stage+'.json', value, ROLE_BYTES[stage])
            commit = dict(previous=previous, payload=payload, signature=signature)
            owner.write(stage+'.commit.json', commit, 16 << 10); completed[stage] = value; previous = R.digest(commit)
            if stage == stop_after: break
        budget.guard()
        require(directory(binding['root']) == binding['root_identity'], 'input root drift at closure')
        for bound in [binding['fixture'], *binding['sources'].values(), *binding['code'].values()]:
            require(A.stamp(bound['stat']['path']) == bound['stat'], 'source/code drift at closure')
        owner.write(f'attempt_{attempt}_end.json', dict(status='complete' if len(completed)==len(STAGES) else 'safe_checkpoint',
                                                      completed_stages=list(completed), costs=budget.costs(), **CLOSED), 64 << 10)
        return dict(status='complete' if len(completed)==len(STAGES) else 'safe_checkpoint', completed_stages=list(completed), costs=budget.costs(), **CLOSED)
    except BaseException as error:
        try:
            if attempt is not None:
                owner.write(f'attempt_{attempt}_end.json', dict(status='failed_closed', error_type=type(error).__name__, error=str(error)[:2048],
                            completed_stages=list(completed), costs=budget.costs(), **CLOSED), 64 << 10)
            else:
                owner.write('preflight_failure.json', dict(status='failed_before_attempt_closed', error_type=type(error).__name__,
                    error=str(error)[:2048], completed_stages=list(completed), costs=budget.costs(), **CLOSED), 64 << 10)
        except BaseException: pass  # Reporting never masks original failure or writes to a drifted mount.
        raise
    finally: owner.close()


def source_preflight():
    """Reuse previously reviewed footer evidence; do not reopen actual metadata."""
    receipt = R.small_binding(HEADER_PLAN); require(receipt['sha256'] == HEADER_SHA, 'reviewed header plan changed')
    old = json.loads(HEADER_PLAN.read_text()); require(A.stamp(HEADER_PLAN) == receipt['stat'], 'header plan changed during read')
    bound = {str(p):R.small_binding(p) for p in (*R.PRODUCERS, Path(__file__))}
    for path, expected in old['source_bindings'].items():
        if path in bound: require(bound[path]['sha256'] == expected['sha256'], 'header-plan producer changed')
    headers = {k:old['sources'][k] for k in COLUMNS}
    passes = dict(manifest=2, rows=2, captures=1, groups=1)
    fullhash = sum(h['stat']['bytes'] for h in headers.values())
    projected = sum(headers[k]['projected_compressed_bytes']*n for k,n in passes.items())
    # One complete restart worst case: fresh source hashes, validation of all
    # persisted checkpoints, and replay of a partially read last stage. Charge a
    # full duplicate projected schedule, not only presumed remaining work.
    validation = 64 << 20
    publication = LIMITS['output_bytes']
    small_reads = sum(v['stat']['bytes'] for v in bound.values()) + receipt['stat']['bytes'] + sum(h['serialized_footer_bytes'] for h in headers.values())
    io = fullhash+projected+validation+publication+small_reads
    forecast = io/(20 << 20)+900
    return dict(version=VERSION, status='source_design_and_generated_fixture_only', reviewed_header_plan=receipt,
        code_bindings=bound, header_evidence=headers, columns=COLUMNS, limits=LIMITS, projected_passes_per_attempt=passes,
        costs=dict(full_source_hash_bytes_per_attempt=fullhash, projected_compressed_bytes_per_attempt=projected,
                   checkpoint_validation_bytes_per_attempt=validation, publication_write_bytes_per_attempt=publication,
                   source_text_receipt_footer_bytes_per_attempt=small_reads, metadata_io_bytes_per_attempt=io,
                   per_attempt_cpu_wall_allowance_seconds=900, per_attempt_forecast_seconds=forecast,
                   per_attempt_with_1_30_seconds=1.30*forecast, per_attempt_cap_seconds=1800,
                   fits_per_attempt_cap=1.30*forecast<=1800, allowed_attempts=2,
                   campaign_reservation_with_one_resume_seconds=3600,
                   two_attempt_hash_and_projected_bytes=2*(fullhash+projected), two_attempt_total_io_allowance_bytes=2*io,
                   candidate_encoded_byte_limit=2800, closure_source_row_encoded_byte_limit=2000,
                   output_role_bytes=ROLE_BYTES, maximum_stage_payload_bytes=sum(ROLE_BYTES.values()),
                   generation_and_commit_attempt_receipts_allowance_bytes=6<<20,
                   single_pending_allowance_bytes=12<<20, total_output_cap_bytes=64<<20,
                   archive_or_mask_ledger_passes=0, tar_bytes=0, image_decode_or_features=0),
        additions_to_prior_plan=['Canonical target closure consumes the already declared second manifest/native passes; captures/groups each consume one projected pass.',
            'One bounded resume is separately reserved as a full second attempt: source rehash, up to all projected passes, checkpoint revalidation and its own CPU/wall allowance.',
            'Archive index and mask ledger are not acquired: their generation contract remains unresolved. Residence/eligibility denominators are explicitly unknown; no extra pass is implied covered.',
            'Strict ordered explicit keys are required; unsorted national sources need a separately priced adapter. Fixture success does not establish actual ordering. National projected uncompressed row-group widths and missing-field/type rules require header admission; the existing compressed-only forecast does not prove decode memory.',
            'Four selected-key tables only; no national dictionaries or full national SQLite. Maximum proposals 4096, candidate retention <=4141, canonical/capture/group target sets each <=4096.',
            'A process killed during pending publication leaves a closed incomplete generation requiring review; only committed safe checkpoints resume automatically, for at most two attempts.'],
        current_operation='small source text and previously bound header receipt only; zero new actual metadata body/row reads',
        actual_metadata_acquired=False, all_purpose_admission='unresolved_closed', **CLOSED)


def main():
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest='command', required=True)
    f = sub.add_parser('fixture'); f.add_argument('--fixture', required=True, type=Path); f.add_argument('--out', required=True, type=Path)
    f.add_argument('--cap', type=int, default=4096); f.add_argument('--resume', action='store_true'); f.add_argument('--stop-after', choices=STAGES)
    h = sub.add_parser('preflight'); h.add_argument('--out', required=True, type=Path)
    args = p.parse_args()
    if args.command == 'fixture': result = run_fixture(args.fixture,args.out,args.cap,args.resume,args.stop_after)
    else:
        owner = Output(args.out)
        try: result = source_preflight(); owner.write('generation.json', result)
        finally: owner.close()
    print(json.dumps({k:result[k] for k in ('status','feature_access_authorized','raw_image_access_authorized')}))


if __name__ == '__main__': main()
