"""Pure validators for the proposed actual C1 metadata discovery boundary.

This is a design-support module, not an actual worker or access token. It does
not stat/open inputs, execute SQLite, read headers, or grant ranges. The future
worker must verify the sealed C0/core join and bind current source identities
before using these derived names. Actual execution is unconditionally disabled.
"""
from __future__ import annotations

from collections import Counter
import hashlib
from pathlib import PurePosixPath

from . import reconstruction_preflight as P

VERSION = 'c1_actual_metadata_design_v1'
V = P.V
require = V.require
CLOSED = dict(P.CLOSED, actual_worker_implemented=False,
              actual_header_or_metadata_access_authorized=False)
ROOTS = ('/media/jubooz/DISK_1/v2_patch_vitl',
         '/media/jubooz/EXTERNAL_4/v2_patch_vitl')
STAT_FIELDS = {'path', 'resolved', 'device', 'inode', 'bytes', 'mtime_ns', 'ctime_ns'}


def path_text(value):
    require(type(value) is str and value.startswith('/') and
            str(PurePosixPath(value)) == value and '..' not in PurePosixPath(value).parts,
            'noncanonical absolute path')
    return value


def discovery_paths(candidates, layout, complete, index, layout_sha256, *, roots=ROOTS):
    """Validate already-derived candidate metadata; return stat-only names.

    This does not attest that candidates came from the query. The planned worker
    must run P.CANDIDATES after the entire C0/core reconciliation in its held
    snapshot; accepting arbitrary caller-provided candidates is not proposed.
    """
    require(type(candidates) is list and 0 < len(candidates) <= 128,
            'finite nonempty candidate list required')
    require(type(roots) is tuple and 0 < len(roots) <= 2 and len(set(roots)) == len(roots),
            'bounded distinct patch roots required')
    roots = tuple(path_text(p) for p in roots)
    parts = P.validate_layout(layout, complete, layout_sha256)
    require(type(index) is dict and set(index) == set(parts) and
            set(index.values()) <= set(roots), 'complete layout/index/root binding differs')
    seen = set(); paths = {}; order = []; strata = Counter()
    for r in candidates:
        require(type(r) is dict, 'candidate record required')
        for k in ('global_index', 'row_index_in_file', 'compact_array_row',
                  'capture_id', 'group_id', 'canonical_global_index'):
            require(V.integer(r.get(k)), 'candidate integer domain: ' + k)
        require(r['global_index'] not in seen, 'duplicate candidate global identity')
        seen.add(r['global_index'])
        for k in ('image_uid', 'sample_key', 'view_slot', 'capture_key', 'group_key'):
            require(type(r.get(k)) is str and 0 < len(r[k].encode()) <= 512,
                    'candidate text identity: ' + k)
        require(r.get('city') in ('biel', 'zurich') and r.get('source') in P.A.SOURCE_NAMES,
                'candidate city/source domain')
        require(r.get('image_type') in ('img', 'img1', 'img2'), 'candidate image type')
        for k in ('row_role', 'capture_track', 'support_status'):
            require(type(r.get(k)) is int and r[k] == 0, 'candidate fit/support/role domain')
        require(r['canonical_global_index'] == r['global_index'], 'candidate not self canonical')
        require(V.integer(r.get('n_usable'), 1, 64), 'supported candidate needs usable cells')
        retained, usable = V.bits(r.get('retained_bits')), V.bits(r.get('usable_bits'))
        require(usable.bit_count() == r['n_usable'] and usable & ~retained == 0,
                'candidate support masks differ')
        name = r.get('embedding_file')
        require(type(name) is str and name.endswith('.pt') and PurePosixPath(name).name == name,
                'unsafe candidate shard name')
        stem = name[:-3]
        require(stem in parts and r.get('root_path') == index[stem],
                'candidate root or shard absent from complete index')
        part = parts[stem]
        require(part['row_start'] <= r['global_index'] < part['row_end'] and
                r['row_index_in_file'] == r['global_index'] - part['row_start'],
                'candidate native/global/local identity differs')
        require(V.integer(r.get('shard_rank'), 1, 2) and V.integer(r.get('image_rank'), 1, 2),
                'candidate finite rank domain')
        key = (r['city'], r['source'], r['root_path'], r['shard_rank'], r['image_rank'])
        require(key not in order, 'duplicate stratum/rank slot'); order.append(key)
        strata[(r['city'], r['source'], r['root_path'])] += 1
        paths[name] = str(PurePosixPath(index[stem]) / (stem + '.vitl.patch8x8_1024.pt'))
    require(order == sorted(order) and max(strata.values()) <= 4,
            'candidate query order or stratum bound differs')
    require(len(paths) <= 64, 'candidate stat path ceiling')
    return dict(paths=dict(sorted(paths.items())), candidates=len(candidates),
                candidate_query_sha256=hashlib.sha256(P.CANDIDATES.encode()).hexdigest(),
                candidate_metadata_sha256=P.digest(candidates),
                candidate_origin_verified=False, permitted_action='proposed_stat_only', **CLOSED)


def nominate_bound(candidates, discovery, records):
    """Check supplied stat records then reuse the unchanged greedy nomination.

    Records must be produced by N.ident (single-link regular-file lstat) and
    mount checks in the future worker. This pure function does not verify the
    live filesystem or convert these ordinary records into an admission.
    """
    require(discovery.get('candidate_query_sha256') == hashlib.sha256(P.CANDIDATES.encode()).hexdigest()
            and all(discovery.get(k) == v for k, v in CLOSED.items()), 'discovery version/scope differs')
    require(discovery.get('candidate_metadata_sha256') == P.digest(candidates),
            'candidate metadata changed after path derivation')
    paths = discovery['paths']
    require(type(records) is dict and set(records) == set(paths) and len(records) <= 64,
            'exact candidate stat inventory required')
    identities = set(); sizes = {}
    for name, rec in records.items():
        require(type(rec) is dict and set(rec) == {'stat', 'parent_mount', 'regular_single_link'},
                'candidate stat record schema differs')
        s = rec['stat']; mount = rec['parent_mount']
        require(type(s) is dict and set(s) == STAT_FIELDS and s['path'] == s['resolved'] == paths[name],
                'candidate path substitution or alias')
        require(rec['regular_single_link'] is True and
                all(V.integer(s[k], 0 if k in ('mtime_ns', 'ctime_ns') else 1)
                    for k in ('device', 'inode', 'bytes', 'mtime_ns', 'ctime_ns')),
                'regular candidate file or stat domain differs')
        require(type(mount) is dict and set(mount) == {'device', 'inode', 'mount_id'} and
                all(V.integer(mount[k], 1) for k in mount) and mount['device'] == s['device'],
                'candidate parent mount domain differs')
        ident = (s['device'], s['inode']); require(ident not in identities, 'aliased candidate file identities')
        identities.add(ident); sizes[name] = s['bytes']
    rows, selection = P.nominate(candidates, sizes)
    missing = {name: str(PurePosixPath(paths[name]).with_name(name[:-3] + '.vitl.rows.json'))
               for name in selection['files']}
    return dict(rows=rows, selection=selection, selected_missing_ledger_paths=missing,
                selected_dense_records={name: records[name] for name in selection['files']},
                missing_ledger_content_hashes='not_observed', live_identities_verified=False,
                candidate_origin_verified=False, support_census_complete=False, **CLOSED)


def range_design(nomination):
    """Finite range classes, not a read allowlist; offsets require verified headers."""
    require(all(nomination.get(k) == v for k, v in CLOSED.items()), 'nomination scope differs')
    rows = nomination['rows']; names = nomination['selection']['files']
    require(0 < len(rows) <= 8 and 0 < len(names) <= 4 and
            len({r['global_index'] for r in rows}) == len(rows), 'nomination finite identity bound')
    return dict(version=VERSION, global_indices=[r['global_index'] for r in rows],
                mask_entry_bytes=16*len(rows),
                csr_image_span_bytes=520*len(rows),
                csr_boundary_bytes_upper=8*(2+2*len(names)),
                missing_json_bytes_upper=(1 << 20)*len(names),
                npy_header_bytes_upper=3*(10+4+65536),
                zip_container_count=1+len(names), zip_total_raw_header_bytes_cap=16 << 20,
                zip_per_container_member_cap=64, zip_per_directory_bytes_cap=1 << 20,
                raw_footer_may_overlap_tensor_storage=True,
                coefficients_q_scale_decoder_pickle_or_norm_reads=False,
                static_mask_and_pointer_paths_required=True,
                offsets='derive only after exact NPY dtype/shape/extent validation',
                zip_offsets='derive sequentially from checked footer/directory/local-header fields',
                reads_authorized=False, **CLOSED)


def cost_design(c0_bytes, core_bytes, *, full_reconciliations=1):
    """Forecast repeated full operations explicitly; no actual timing claim."""
    require(V.integer(c0_bytes, 1, V.LIMITS['source_bytes']) and
            V.integer(core_bytes, 1, V.LIMITS['table_bytes']), 'bounded source sizes required')
    require(type(full_reconciliations) is int and full_reconciliations in (1, 2),
            'only stated one- or two-reconciliation design')
    io = full_reconciliations*(5*c0_bytes + 3*core_bytes + (256 << 20))
    cpu_allowance = full_reconciliations*240
    estimate = 1.3*(io/(20 << 20)+cpu_allowance)
    return dict(full_reconciliations=full_reconciliations, full_c0_hash_bytes=full_reconciliations*c0_bytes,
                c0_query_read_allowance_bytes=full_reconciliations*4*c0_bytes,
                core_hash_decode_allowance_bytes=full_reconciliations*3*core_bytes,
                other_source_receipt_output_allowance_bytes=full_reconciliations*(256 << 20),
                io_allowance_bytes=io, cpu_stream_allowance_seconds=cpu_allowance,
                forecast_with_1_30_seconds=estimate, forecast_fits_600s=estimate <= 600,
                forecast_fits_6gib_rchar=io <= 6 << 30,
                full_operation_limits=dict(wall_seconds=600, cpu_seconds=450, own_rss_bytes=4 << 30,
                    process_rchar=6 << 30, output_bytes=32 << 20, attempts=1,
                    entry_headroom_bytes=28 << 30, host_headroom_bytes=24 << 30,
                    writable_mount_floor_bytes=40 << 30),
                external_deadline_required=True, whole_process_imports_cleanup_and_interruption_included=True,
                complete_cost_measured=False, sqlite_temp_decoder_amplification_measured=False, **CLOSED)


def run_actual(*args, **kwargs):
    raise ValueError('Actual C1 metadata preflight is disabled: this package defines a staged binding proposal only')
