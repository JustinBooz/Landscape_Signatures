"""Identity ledgers and capture-track partitions (stages 'inventory', 'partitions'; generation mlaxes_20261002).

inventory   one pass over the manifest (position == global_index), the census, the exterior mask bits, the flat archive's
            stored token norms and the 512-photograph panel -> rows.parquet, captures.parquet (position == capture_id),
            groups.parquet (position == group_id), inputs.json (input identities, the dictionary included),
            inventory_summary.json.
partitions  capture track by group hash (spec §6, R08) with the panel groups forced to fit (R58), development-sample
            ranks (R09), provisional halves (R14), S query cells (R10), the footprint inventory and the R50 listing of
            the other inspected photographs -> captures_partition.parquet, groups_partition.parquet, views.parquet,
            footprints.parquet, other_panels.parquet, partitions_summary.json.
load_views  canonical supported views of a stream with omega = 1/(P |V_p|) (spec §3 operator C; INTERFACES); the
            streams holding test rows only through guard_test_rows (R16, R42).

Readings: config.READINGS R01-R10, R14, R49-R51, R53-R58 (the contract's reading ledger states each sentence, reading and
alternative); design note design_notes_20261002/identity_partition_selection_design.md §1-§2 where the contract is silent.
check_readings refuses to run when one of them (or a contract parameter written out here) changes in config.
The geographic track and every block scheme wait for the dependence protocol (config.PENDING
['geographic_holdout_dependence']): nothing here creates them; the 5/10/20-km blocks of group medians are metadata only.
Smoke generations restrict rows to gen.row_parts (groups and some captures are truncated; the summary says by how much)
and partitions to gen.population_captures hash-drawn supported captures.
"""
from __future__ import annotations
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import config as C
from . import schema as S
from . import store as ST
from .store import require, log

M64 = np.uint64(0xFFFFFFFFFFFFFFFF)
NO_DAY = np.iinfo(np.int64).min
DAY_MS = 86_400_000
EARLIEST_MS = 946_684_800_000            # 2000-01-01T00:00:00Z (plausibility floor of prepare_landscape_capture_metadata)
AS_OF_MS = 1_790_985_599_999             # 2026-10-02T23:59:59.999Z (inventory as-of bound)
DATE_RESOLUTION, DATE_BASIS, LEGACY_SPLIT = S.DATE_RESOLUTION, S.DATE_BASIS, S.LEGACY_SPLIT   # int8 ledger codes (schema)
DRES = {s: i for i, s in enumerate(DATE_RESOLUTION)}
TEST_BEARING = ('test', 'all')                                       # streams that hold capture-track test rows
# params.pt sha256 is registered as decoder_sha256 here (design note data_contracts.md §D)
DICTIONARY_REFERENCE = C.INPUTS['dictionary_reference']
# R50: atlas photograph sets with exact original rows (paths under config.BASE; an absolute path is used as is)
ATLAS_PHOTOS = {k: (p, f) for k, (p, f) in C.OTHER_PANEL_SETS.items()}   # registered in config (bound by value)
BANDS =[('0', 0, 0), ('1', 1, 1), ('2-7', 2, 7), ('8-15', 8, 15), ('16-31', 16, 31), ('32-47', 32, 47),
         ('48-63', 48, 63), ('64', 64, 64)]
BAND_LO = np.array([b[1] for b in BANDS])
FOOTPRINT_STRATA = BANDS[1:-1]                                       # footprints of views with 1..63 usable cells
STREAMS = ('fit', 'fitA', 'fitB', 'dev', 'selection', 'calibration', 'test', 'all')
BLOCK_KM = (5, 10, 20)
MAN_COLS = ['global_index', 'source', 'pano_id', 'suffix', 'image_type', 'sample_key', 'mapillary_image_id',
            'capture_date', 'camera_make', 'camera_model', 'lv95_easting', 'lv95_northing', 'dup_group_size',
            'spatial_split']
CEN_COLS = ['id', 'sequence_id', 'creator_id', 'captured_at', 'lv95_e', 'lv95_n']
SEQ = S.SOURCE_CODE['mapillary_sequence']
PANO_CODES = np.array([S.SOURCE_CODE[s] for s in S.PANORAMA_SOURCES])
FIT, SEL, CAL, TEST = (S.TRACK_CODE[t] for t in S.CAPTURE_TRACK)
SUPPORTED = S.SUPPORT_CODE['supported']

# ------------------------------------------------------------------------------------------------------------ helpers
def _np(a):
    return a.to_numpy(zero_copy_only=False)


def _arr(t, name):
    c = t.column(name)
    return c.chunk(0) if c.num_chunks == 1 else pa.concat_arrays(c.chunks)


def _str(a):
    return pc.cast(a, pa.large_string())


def _join(*parts, sep=''):
    """Element-wise string join of large_string arrays / Python strings (null if any part is null)."""
    ps = [pa.scalar(p, pa.large_string()) if isinstance(p, str) else _str(p) for p in parts]
    return pc.binary_join_element_wise(*ps, pa.scalar(sep, pa.large_string()))


def popcount(bits):
    """Population count of uint64 words (SWAR; equal to schema.popcount64 without its (n, 64) intermediate)."""
    x = np.array(bits, dtype=np.uint64, copy=True)
    with np.errstate(over='ignore'):
        x -= (x >> np.uint64(1)) & np.uint64(0x5555555555555555)
        x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
        x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
        return ((x * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.int8)


def band_of(n):
    """Index into BANDS of usable-cell counts (0 / 1 / 2-7 / 8-15 / 16-31 / 32-47 / 48-63 / 64)."""
    return np.searchsorted(BAND_LO, np.asarray(n, np.int64), side='right') - 1


def _isin_sorted(x, sorted_values):
    pos = np.searchsorted(sorted_values, x)
    ok = pos < len(sorted_values)
    ok[ok] = sorted_values[pos[ok]] == x[ok]
    return ok


def _dist(x):
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    if not len(x):
        return dict(n=0)
    q = np.percentile(x, [50, 90, 99])
    return dict(n=int(len(x)), mean=float(x.mean()), min=float(x.min()), p50=float(q[0]), p90=float(q[1]),
                p99=float(q[2]), max=float(x.max()))


def _by_source(code, mask=None, weights=None):
    c = np.asarray(code, np.int64) if mask is None else np.asarray(code, np.int64)[mask]
    w = None if weights is None else (weights if mask is None else weights[mask])
    b = np.bincount(c, weights=w, minlength=len(S.SOURCES))
    return {s: (float(b[i]) if weights is not None else int(b[i])) for i, s in enumerate(S.SOURCES)}


def _hash_strings(purpose, arr, chunk=1 << 20):
    """store.hkeys over a pyarrow string array in chunks (R51)."""
    out = np.empty(len(arr), np.uint64)
    for a in range(0, len(arr), chunk):
        out[a:a + chunk] = ST.hkeys(purpose, arr.slice(a, chunk).to_pylist())
    return out


def _runs(sorted_keys):
    """Start flags of runs of equal values in an already sorted 1-D array."""
    new = np.ones(len(sorted_keys), bool)
    if len(sorted_keys) > 1:
        new[1:] = sorted_keys[1:] != sorted_keys[:-1]
    return new


def _parse_ids():
    """Exact decimal id parser reused from scripts/one_off/prepare_landscape_capture_metadata.py (R01: never via float)."""
    if str(C.OO) not in sys.path:
        sys.path.insert(0, str(C.OO))
    from prepare_landscape_capture_metadata import parse_ids
    return parse_ids


def key_parts():
    """(prefix, id field) per source from the R01 templates '<prefix>:{<field>}'."""
    out = {}
    for src, tpl in C.READINGS['R01_capture_key']['value'].items():
        m = re.fullmatch(r'(\w+):\{(\w+)\}', tpl)
        require(m is not None and m.group(2) in ('pano_id', 'mapillary_image_id'), f'R01 template {tpl}')
        out[src] = m.groups()
    require(set(out) == set(S.SOURCES), 'R01 must name every source')
    return out


def basis_of_source():
    """schema.IDENTITY_BASIS code per source: panorama parent, Mapillary frame (R01 id field mapillary_image_id) or
    image-level fallback (design note §1.1)."""
    kp = key_parts()
    return np.array([0 if s in S.PANORAMA_SOURCES else 1 if kp[s][1] == 'mapillary_image_id' else 2 for s in S.SOURCES],
                    np.int8)


def _write_parquet(path, table):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    pq.write_table(table, tmp, compression='zstd')
    with open(tmp, 'rb') as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return path


_PA = dict(int8=pa.int8(), int16=pa.int16(), int32=pa.int32(), int64=pa.int64(), uint64=pa.uint64(), bool=pa.bool_(),
           float64=pa.float64(), string=pa.string())


def _table(cols, declared):
    """pyarrow table with the declared ledger columns first (schema dtypes), then diagnostic extras."""
    require(not (set(declared) - set(cols)), f'ledger columns missing: {sorted(set(declared) - set(cols))}')
    names = list(declared) + [k for k in cols if k not in declared]
    arrays = []
    for k in names:
        v = cols[k]
        typ = _PA[declared[k]] if k in declared else None
        if isinstance(v, (pa.Array, pa.ChunkedArray)):
            arrays.append(v.cast(typ) if typ is not None else v)
        else:
            arrays.append(pa.array(np.asarray(v), type=typ))
    return pa.table(arrays, names=names)


IMPLEMENTED = dict(R01_capture_key={'google': 'google:{pano_id}', 'apple': 'apple:{pano_id}',
                                    'mapillary_pano': 'mapillary:{pano_id}', 'mapillary_pano_ch': 'mapillary:{pano_id}',
                                    'mapillary_sequence': 'mapillary:{mapillary_image_id}',
                                    'mapillary_expansion': 'mapillary:{mapillary_image_id}', 'flickr': 'flickr:{pano_id}',
                                    'commons': 'commons:{pano_id}'},
                   R02_canonical_export='lowest_global_index_among_supported_else_lowest',
                   R03_view_slot={'panorama': '{suffix}|{image_type}', 'mapillary_sequence': 'frame',
                                  'mapillary_expansion': 'frame', 'flickr': 'image', 'commons': 'image'},
                   R04_dependence_group=['parent', 'duplicate', 'census_sequence', 'sample_pair'],
                   R05_identity_strata=['verified_sequence', 'pair_only', 'parent_only', 'image_fallback'],
                   R06_support=dict(usable='retained & nonzero code', s_min_cells=2,
                                    low_support_views='ordinary supported views'),
                   R07_coordinate=dict(order=['own_manifest', 'census', 'pair_anchor'], repair_version='coordfix_v1'),
                   R08_capture_track=dict(purpose='capture-track', key='group_key',
                                          panel='whole groups development-only, forced to fit'),
                   R09_dev_sample=dict(purpose='dev-sample', key='capture_key', population='supported fit captures',
                                       nested=True),
                   R10_S_task=dict(withheld='max(1,(n+2)//4)', keep_at_least=1, min_cells=2,
                                   order='splitmix64 hash rank per view',
                                   robustness='nested prefix of the same order, 50%, capped at n-1'),
                   R14_halves=dict(purpose='half', key='10-km block of the group coordinate median'),
                   R49_legacy_split='manifest spatial_split carried as a diagnostic',
                   R50_other_panels='80-photo audit and atlas photographs not forced to development; listed',
                   R51_hashing=dict(H='uint64_be(sha256(f"{NS}|{purpose}|{key}")[:8])', u='H/2**64',
                                    stream='splitmix64(salt ^ counter), salt=H(purpose,"")'),
                   R53_group_key='"g:" + min(capture_key in component)',
                   R54_zero_code='excluded from usable cells; counted with original magnitude',
                   R56_sample_pair_edge='counts as a verified sequence relation',
                   R57_badge_creator='diagnostics only',
                   R58_panel_groups='whole dependence groups of the 512 panel photographs: development-only, forced to fit')
# contract parameters whose rule is written out here (S query sizes, equal capture mass, zero-code exclusion)
IMPLEMENTED_CONTRACT = dict(population_weight='equal_capture', token_normalisation='l2',
                            zero_code_tokens='excluded_from_E_recorded', S_withheld_fraction=0.25, S_robustness_fraction=0.5)
S_MIN_CELLS = IMPLEMENTED['R10_S_task']['min_cells']                  # = R06 s_min_cells: views below have no S task
assert S_MIN_CELLS == IMPLEMENTED['R06_support']['s_min_cells']


def check_readings(gen=None):
    """Refuse when a reading or contract parameter this module implements has changed in config (an amendment must be
    implemented here, never run on the old rule); production also needs the contract's development-sample size."""
    for k, v in IMPLEMENTED.items():
        require(C.READINGS[k]['value'] == v, f'{k} changed in config.READINGS: identity.py implements {v!r}')
    for k, v in IMPLEMENTED_CONTRACT.items():
        require(C.CONTRACT[k]['value'] == v, f'{k} changed in config.CONTRACT: identity.py implements {v!r}')
    if gen is not None:
        require(gen.smoke or gen.dev_sample_captures == C.CONTRACT['dev_sample_captures']['value'],
                f'production development sample {gen.dev_sample_captures} != CONTRACT dev_sample_captures')


def check_halves_status():
    """R14 is provisional on config.PENDING['geographic_holdout_dependence']: once that amendment is recorded, partitions
    refuse until R14 has been decided against it (a changed value implemented here, or a status other than provisional),
    so a re-run never keeps the provisional halves by default (contract, "When Codex records an amendment")."""
    require(C.PENDING['geographic_holdout_dependence']['value'] is None or C.READINGS['R14_halves']['status'] != 'provisional',
            'R14 halves are provisional on geographic_holdout_dependence, which is now recorded: decide R14 against the '
            'amendment (value implemented in identity.py, or status adopted) before partitions run again')


def _step(pg, name, t0, add=None):
    m = ST.rss_gb()
    pg.update(add=add, force=True, step=name, rss_gb=m)
    log(pg.stage, f'{name}: {time.time() - t0:.1f} s, RSS {m["rss"]:.2f} GB, peak {m["peak"]:.2f} GB')

# ------------------------------------------------------------------------------------------------------------ dates
_SP = r'[ \x{00A0}]'
_MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November',
           'December']
DATE_FORMATS = [
    ('epoch_ms', r'^(?P<ms>[0-9]{12,13})$'),
    ('iso', r'^(?P<y>[0-9]{4})-(?P<m>[0-9]{2})-(?P<d>[0-9]{2})[T ](?P<H>[0-9]{2}):(?P<M>[0-9]{2})'
            r'(?::(?P<S>[0-9]{2})(?P<f>\.[0-9]+)?)?(?P<tz>Z|[+-][0-9]{2}:?[0-9]{2})?$'),
    ('ymd', r'^(?P<y>[0-9]{4})-(?P<m>[0-9]{2})-(?P<d>[0-9]{2})$'),
    ('ym', r'^(?P<y>[0-9]{4})-(?P<m>[0-9]{2})$'),
    ('y', r'^(?P<y>[0-9]{4})$'),
    ('dmy_dot', r'^(?P<d>[0-9]{1,2})\.(?P<m>[0-9]{1,2})\.(?P<y>[0-9]{4})$'),
    ('wiki_dmy', r'^(?:Taken on' + _SP + r')?(?P<d>[0-9]{1,2})' + _SP + '(?P<mon>' + '|'.join(_MONTHS) + ')' + _SP
                 + r'(?P<y>[0-9]{4})(?:,?' + _SP + r'(?P<H>[0-9]{2}):(?P<M>[0-9]{2})(?::(?P<S>[0-9]{2}))?)?(?P<rest>.*)$'),
]


def _ints(sub, field):
    x = sub.field(field)
    return _np(pc.fill_null(pc.cast(pc.if_else(pc.equal(x, ''), pa.scalar(None, x.type), x), pa.int64()), -1))


def _civil(days):
    """(year, month, day) of days since 1970-01-01."""
    D = np.asarray(days, np.int64).astype('datetime64[D]')
    mo = D.astype('datetime64[M]')
    return (mo.astype('datetime64[Y]').astype(np.int64) + 1970, mo.astype(np.int64) % 12 + 1,
            (D - mo.astype('datetime64[D]')).astype(np.int64) + 1)


def _month_start(y, m):
    return ((np.asarray(y, np.int64) - 1970) * 12 + (np.asarray(m, np.int64) - 1)).astype('datetime64[M]')


def parse_dates(text):
    """Capture dates parsed one explicit format at a time, never by a mixed-format parser (which yields NaT; F19):
    epoch milliseconds (12-13 digits within [2000-01-01, AS_OF]), ISO 8601 date-time with or without fraction and offset
    (also 'YYYY-MM-DD HH:MM[:SS]'), 'YYYY-MM-DD', 'YYYY-MM', 'YYYY', 'D.M.YYYY' and the Commons forms
    '[Taken on] D Month YYYY[, HH:MM[:SS]][ ...]' (upload dates excluded: not capture dates). The calendar date is the one
    written (epoch values in UTC). Returns year (-1 unknown), month (0 unknown), day (0 unknown), res (DATE_RESOLUTION
    index), days since 1970-01-01 where res <= 'day' (NO_DAY otherwise), fmt (DATE_FORMATS index; -1 null or empty,
    -2 unparsed or invalid)."""
    if not isinstance(text, (pa.Array, pa.ChunkedArray)):
        text = pa.array(text, pa.large_string())
    if isinstance(text, pa.ChunkedArray):
        text = pa.concat_arrays(text.chunks) if text.num_chunks != 1 else text.chunk(0)
    text = _str(text)
    n = len(text)
    y = np.full(n, -1, np.int64); m = np.zeros(n, np.int64); d = np.zeros(n, np.int64)
    res = np.full(n, DRES['missing'], np.int8); fmt = np.full(n, -2, np.int8); days = np.full(n, NO_DAY, np.int64)
    empty = _np(pc.fill_null(pc.equal(pc.utf8_trim_whitespace(text), ''), True))
    fmt[empty] = -1
    done = empty.copy()
    for k, (name, rx) in enumerate(DATE_FORMATS):
        r = pc.extract_regex(text, rx)
        hit = _np(r.is_valid()) & ~done
        if not hit.any():
            continue
        idx = np.flatnonzero(hit)
        sub = r.filter(pa.array(hit))
        done[idx] = True
        if name == 'epoch_ms':
            ms = _ints(sub, 'ms')
            ok = (ms >= EARLIEST_MS) & (ms <= AS_OF_MS)
            dd_ = np.where(ok, ms // DAY_MS, 0)
            yy, mm, dd = _civil(dd_)
            rr = np.full(len(idx), DRES['ms'])
        else:
            yy = _ints(sub, 'y')
            mm = (_np(pc.fill_null(pc.index_in(sub.field('mon'), value_set=pa.array(_MONTHS, sub.field('mon').type)), -1))
                  + 1) if name == 'wiki_dmy' else (_ints(sub, 'm') if name not in ('y',) else np.zeros(len(idx), np.int64))
            dd = _ints(sub, 'd') if name not in ('ym', 'y') else np.zeros(len(idx), np.int64)
            ok = (yy >= 1800) & (yy <= 2100)
            if name in ('iso', 'wiki_dmy'):
                H, Mi, Sx = _ints(sub, 'H'), _ints(sub, 'M'), _ints(sub, 'S')
                ok &= (H < 24) & (Mi < 60) & (Sx <= 60)
                rr = np.where(Sx >= 0, DRES['s'], np.where(H >= 0, DRES['min'], DRES['day']))
                if name == 'iso':
                    rr = np.where(_np(pc.not_equal(sub.field('f'), '')), DRES['ms'], rr)
                else:
                    ok &= ~_np(pc.fill_null(pc.match_substring(sub.field('rest'), 'upload', ignore_case=True), False))
            else:
                rr = np.full(len(idx), dict(ymd=DRES['day'], ym=DRES['month'], y=DRES['year'], dmy_dot=DRES['day'])[name])
            needm = rr <= DRES['month']
            ok &= ~needm | ((mm >= 1) & (mm <= 12))
            needd = rr <= DRES['day']
            safe = ok & needd
            dim = np.zeros(len(idx), np.int64)
            if safe.any():
                ms0 = _month_start(yy[safe], mm[safe])
                dim[safe] = ((ms0 + 1).astype('datetime64[D]') - ms0.astype('datetime64[D]')).astype(np.int64)
            ok &= ~needd | ((dd >= 1) & (dd <= dim))
            dd_ = np.full(len(idx), NO_DAY, np.int64)
            sd = ok & needd
            if sd.any():
                dd_[sd] = _month_start(yy[sd], mm[sd]).astype('datetime64[D]').astype(np.int64) + dd[sd] - 1
        good = idx[ok]
        y[good] = yy[ok]; m[good] = np.where(rr[ok] <= DRES['month'], mm[ok], 0)
        d[good] = np.where(rr[ok] <= DRES['day'], dd[ok], 0); res[good] = rr[ok]; fmt[good] = k
        days[good] = np.where(rr[ok] <= DRES['day'], dd_[ok], NO_DAY)
    return dict(year=y, month=m, day=d, res=res, days=days, fmt=fmt)


def day_strings(days):
    """'YYYY-MM-DD' for known days (null elsewhere)."""
    ok = days != NO_DAY
    yy, mm, dd = _civil(np.where(ok, days, 0))
    pad = lambda v: pc.utf8_lpad(pc.cast(pa.array(v), pa.large_string()), 2, '0')
    s = _join(pc.cast(pa.array(yy), pa.large_string()), pad(mm), pad(dd), sep='-')
    return pc.if_else(pa.array(ok), s, pa.scalar(None, pa.large_string()))

# ------------------------------------------------------------------------------------------------------------ inputs
def row_ranges(gen, layout):
    """Sorted, merged half-open global row ranges of the generation: every row, or the archive parts gen.row_parts
    (indices into layout['parts'] as listed; the listing need not be in row order)."""
    parts = layout['parts']
    allp = sorted((int(p['row_start']), int(p['row_end'])) for p in parts)
    require(allp[0][0] == 0 and allp[-1][1] == layout['rows'] and all(a[1] == b[0] for a, b in zip(allp, allp[1:])),
            'archive parts must tile the rows contiguously')
    sel = allp if gen.row_parts is None else sorted((int(parts[i]['row_start']), int(parts[i]['row_end']))
                                                    for i in gen.row_parts)
    out = []
    for a, b in sel:
        if out and out[-1][1] == a:
            out[-1] = (out[-1][0], b)
        elif b > a:
            out.append((a, b))
    return out


def input_identities(gen):
    """Identities of every inventory input (store.fast_identity); the flat archive is identified by the sha256 of its
    complete.json and layout.json (whose product hashes it records), not by hashing its 274 GB of mmaps."""
    I = C.INPUTS
    arch, mask = Path(I['archive']), Path(I['mask_dir'])
    ids = dict(manifest=ST.fast_identity(I['manifest']), census=ST.fast_identity(I['census']),
               primary_bits=ST.fast_identity(mask / 'primary_bits.npy'),
               invalid_bits=ST.fast_identity(mask / 'invalid_bits.npy'),
               archive_complete=ST.fast_identity(arch / 'complete.json', full=True),
               archive_layout=ST.fast_identity(arch / 'layout.json', full=True),
               archive_token_l2=ST.fast_identity(arch / 'token_l2.npy'),
               parse_ids_module=ST.fast_identity(C.OO / 'prepare_landscape_capture_metadata.py', full=True))
    for name in ('complete.json', 'contract.json', 'eligible.npy'):
        if (mask / name).exists():
            ids[f'mask_{name.split(".")[0]}'] = ST.fast_identity(mask / name)
    if Path(I['panel_frames']).exists():
        ids['panel_frames'] = ST.fast_identity(I['panel_frames'])
    else:
        require(gen.smoke, f'panel frames absent: {I["panel_frames"]} (R58 needs them in production)')
    comp = json.loads((arch / 'complete.json').read_text())
    if 'layout_sha256' in comp:
        require(comp['layout_sha256'] == ids['archive_layout']['sha256'], 'archive layout.json differs from complete.json')
    ids['archive_recorded_products'] = comp.get('products')
    if (mask / 'complete.json').exists():
        prod = json.loads((mask / 'complete.json').read_text()).get('products') or {}
        for k in ('primary_bits', 'invalid_bits'):
            if k in prod and 'sha256' in ids[k]:
                require(prod[k] == ids[k]['sha256'], f'mask {k}.npy differs from its complete.json')
    ids.update(dictionary_identity(gen))
    return ids


def dictionary_identity(gen):
    """The dictionary binding (contract 'Stages', inventory: "receipts of archive, mask, dictionary bound"): params.pt
    with its complete sha256, summary.json and score_meta.json, the configured and resolved locations of the dictionary
    and of its codes directory (a retargeted symlink is caught), and the cross-check sha256(params.pt) == decoder_sha256
    of the registered exterior-v1 contract (DICTIONARY_REFERENCE). Production refuses an absent dictionary, an absent
    reference or a mismatch; a smoke records them."""
    d = Path(C.INPUTS['dictionary'])
    loc = dict(configured=str(d), resolved=os.path.realpath(d), codes_configured=str(d / 'codes'),
               codes_resolved=os.path.realpath(d / 'codes'))
    params = d / 'params.pt'
    if not params.exists():
        require(gen.smoke, f'dictionary params absent: {params}')
        return dict(dictionary_location=dict(loc, params='absent'))
    ids = dict(dictionary_params=ST.fast_identity(params), dictionary_location=loc)
    for name in ('summary.json', 'score_meta.json'):
        if (d / name).exists():
            ids[f'dictionary_{name.split(".")[0]}'] = ST.fast_identity(d / name)
    ref = Path(DICTIONARY_REFERENCE)
    want = json.loads(ref.read_text()).get('decoder_sha256') if ref.exists() else None
    have = ids['dictionary_params']['sha256']
    ids['dictionary_reference'] = dict(contract=str(ref), contract_sha256=ST.sha(ref) if ref.exists() else None,
                                       decoder_sha256=want, params_sha256=have, match=bool(want == have))
    require(gen.smoke or want == have, f'dictionary params.pt sha256 {have[:12]} != registered decoder_sha256 '
                                       f'{str(want)[:12]} ({ref})')
    if want != have:
        log('inventory', f'SMOKE: dictionary params.pt sha256 {have[:12]} != registered decoder_sha256 {str(want)[:12]}')
    return ids


def inputs_unchanged(store, deep=False):
    """Every input identity recorded in out/inputs.json still holds: store.same_identity (size, mtime and 64 sampled
    blocks; a moved mtime re-hashes completely; deep: complete sha256) and the resolved dictionary locations (handoff: "A
    success marker is reusable only when its upstream bindings match"). Without inputs.json nothing was recorded and
    store.verify governs. Returns the names checked; refuses on any change."""
    p = store.out / 'inputs.json'
    if not p.exists():
        return []
    seen, bad = [], []
    for k, v in json.loads(p.read_text()).items():
        if isinstance(v, dict) and 'path' in v:
            seen.append(k)
            if not ST.same_identity(v, deep=deep):
                bad.append(k)
        elif isinstance(v, dict) and 'resolved' in v:
            seen.append(k)
            if os.path.realpath(v['configured']) != v['resolved'] or (
                    'codes_resolved' in v and os.path.realpath(v['codes_configured']) != v['codes_resolved']):
                bad.append(k)
    require(not bad, f'inputs changed since the inventory: {bad} (the inventory must be rebuilt)')
    return seen


def _unchanged(ids):
    for k, v in ids.items():
        if isinstance(v, dict) and 'path' in v:
            st = Path(v['path']).stat()
            require(st.st_size == v['bytes'] and st.st_mtime_ns == v['mtime_ns'], f'input {k} changed during the run')

# ------------------------------------------------------------------------------------------------------------ support
def row_support(ranges, layout):
    """R06 per row: retained = primary mask bit 1; zero_code = retained cell whose stored code L2 (flat archive
    token_l2.npy, read part-wise) is 0; usable = retained & nonzero code; status no_patch_data (all 64 invalid bits),
    fully_masked (nothing retained), all_zero_code (retained cells all zero-code) or supported. A retained cell whose
    stored L2 is not finite has no defined unit token (spec §3 divides by it) and no reading covers it: refused."""
    mask, arch = Path(C.INPUTS['mask_dir']), Path(C.INPUTS['archive'])
    prim = np.load(mask / 'primary_bits.npy', mmap_mode='r')
    inval = np.load(mask / 'invalid_bits.npy', mmap_mode='r')
    l2 = np.load(arch / 'token_l2.npy', mmap_mode='r')
    require(len(prim) == len(inval) == layout['rows'] and len(l2) == 64 * layout['rows'], 'mask / archive row counts')
    retained = np.concatenate([np.asarray(prim[a:b], np.uint64) for a, b in ranges])
    invalid = np.concatenate([np.asarray(inval[a:b], np.uint64) for a, b in ranges])
    zero = np.zeros(len(retained), np.uint64)
    parts = sorted(layout['parts'], key=lambda p: p['row_start'])
    starts = np.array([p['row_start'] for p in parts])
    nonfinite, nonfinite_retained, bad_rows, pos, touched = 0, 0, [], 0, []
    for a, b in ranges:
        k = int(np.searchsorted(starts, a, side='right')) - 1
        while k < len(parts) and parts[k]['row_start'] < b:
            p = parts[k]
            lo, hi = max(a, p['row_start']), min(b, p['row_end'])
            require(p['token_start'] == 64 * p['row_start'] and p['token_end'] == 64 * p['row_end'],
                    f'part {p["stem"]}: tokens must be 64 per row')
            x = np.asarray(l2[64 * lo:64 * hi], np.float32).reshape(hi - lo, 64)
            fin = np.isfinite(x)
            if not fin.all():
                nonfinite += int((~fin).sum())
                badr = S.pack_bits(~fin) & retained[pos + lo - a:pos + hi - a]
                nonfinite_retained += int(popcount(badr).astype(np.int64).sum())
                bad_rows += (lo + np.flatnonzero(badr != 0)[:5]).tolist()
            zero[pos + lo - a:pos + hi - a] = S.pack_bits(x == 0)
            touched.append(p['stem'])
            k += 1
        pos += b - a
    require(nonfinite_retained == 0, f'{nonfinite_retained} retained cells have a non-finite stored token L2 '
                                     f'(rows {bad_rows[:5]}): their unit token is undefined')
    zero_code = retained & zero
    usable = retained & ~zero_code
    status = np.full(len(retained), SUPPORTED, np.int8)
    status[usable == 0] = S.SUPPORT_CODE['all_zero_code']
    status[retained == 0] = S.SUPPORT_CODE['fully_masked']
    status[invalid == M64] = S.SUPPORT_CODE['no_patch_data']
    n_inv = popcount(invalid)
    return dict(retained=retained, invalid=invalid, zero_code=zero_code, usable=usable, n_usable=popcount(usable),
                n_retained=popcount(retained), status=status, l2_zero_any=zero,
                checks=dict(token_l2_nonfinite=nonfinite, token_l2_nonfinite_retained=nonfinite_retained,
                            parts_read=len(touched),
                            partially_invalid_rows=int(((n_inv > 0) & (n_inv < 64)).sum()),
                            retained_and_invalid_rows=int(((retained & invalid) != 0).sum())))


def zero_code_magnitudes(rows, zero_code, layout, limit=10000):
    """R54: retained zero-code cells with their original (raw ViT-L) token norm from {dictionary}/codes/{stem}.norms.npy
    where readable; their code L2 is 0 by definition."""
    j = np.flatnonzero(zero_code)
    if not len(j):
        return []
    parts = sorted(layout['parts'], key=lambda p: p['row_start'])
    starts = np.array([p['row_start'] for p in parts])
    codes = Path(C.INPUTS['dictionary']) / 'codes'
    out, cache = [], {}
    for r in j[:limit]:
        g = int(rows[r]); p = parts[int(np.searchsorted(starts, g, side='right')) - 1]
        f = codes / f'{p["stem"]}.norms.npy'
        if p['stem'] not in cache:
            try:
                cache[p['stem']] = np.load(f, mmap_mode='r')
            except OSError:
                cache[p['stem']] = None
        nm = cache[p['stem']]
        for c in range(64):
            if (int(zero_code[r]) >> c) & 1:
                v = None if nm is None else float(nm[64 * (g - p['row_start']) + c])
                out.append(dict(global_index=g, cell=c, code_l2=0.0, raw_token_norm=v))
    return out

# ------------------------------------------------------------------------------------------------------------ manifest
def manifest_batches(ranges, columns):
    """Manifest tables of the rows in `ranges`, in global order; position == global_index is asserted per batch."""
    f = pq.ParquetFile(C.INPUTS['manifest'])
    sizes = [f.metadata.row_group(g).num_rows for g in range(f.num_row_groups)]
    off = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    for g in range(f.num_row_groups):
        a, b = int(off[g]), int(off[g + 1])
        segs = [(max(lo, a), min(hi, b)) for lo, hi in ranges if lo < b and hi > a]
        if not segs:
            continue
        t = f.read_row_group(g, columns=columns)
        for lo, hi in segs:
            s = t.slice(lo - a, hi - lo)
            gi = _np(_arr(s, 'global_index')).astype(np.int64)
            require(np.array_equal(gi, np.arange(lo, hi)), f'manifest position != global_index in rows {lo}..{hi}')
            yield s


def capture_keys(t, parse_ids, kp):
    """R01 capture key per manifest row: '<prefix>:<id>' with the id parsed exactly as an unsigned integer where it is
    numeric (canonical decimal, never through float) and the raw provider id otherwise; a row without an id falls back
    to '<source>:row:<global_index>'. Returns (keys, source codes, exact uint64 id or 0, id valid, missing id)."""
    gi = _np(_arr(t, 'global_index')).astype(np.int64)
    src = _str(_arr(t, 'source'))
    code = _np(pc.fill_null(pc.index_in(src, value_set=pa.array(S.SOURCES, pa.large_string())), -1)).astype(np.int64)
    require((code >= 0).all(), f'unknown manifest source near row {gi[0]}')
    use_mid = np.array([kp[s][1] == 'mapillary_image_id' for s in S.SOURCES])[code]
    text = pc.if_else(pa.array(use_mid), _str(_arr(t, 'mapillary_image_id')), _str(_arr(t, 'pano_id')))
    ids, valid = parse_ids(text)
    valid = _np(pc.fill_null(valid, False)).astype(bool)
    canon = pc.if_else(pa.array(valid), pc.cast(ids, pa.large_string()), text)
    prefix = pa.array([kp[s][0] for s in S.SOURCES], pa.large_string()).take(pa.array(code))
    key = _join(prefix, canon, sep=':')
    missing = _np(pc.fill_null(pc.equal(pc.utf8_trim_whitespace(text), ''), True)).astype(bool)
    if missing.any():
        fb = pa.array([f'{S.SOURCES[c]}:row:{g}' for c, g in zip(code[missing], gi[missing])], pa.large_string())
        key = pc.replace_with_mask(key, pa.array(missing), fb)
    num = np.where(valid, _np(pc.fill_null(ids, 0)).astype(np.uint64), np.uint64(0))
    return key, code.astype(np.int8), num, valid, missing


def row_identity(t, parse_ids, kp, badge_cache):
    """Per-row fields of one manifest batch: capture key (R01), view slot (R03), pair role and pair frame ids of
    mapillary_sequence rows ('<A>_<B>' pano ids; R56), dates, badge (source x capture day x camera make/model; R57,
    diagnostic only), coordinates, dup_group_size and the legacy split (R49)."""
    n = t.num_rows
    key, code, num, valid, missing = capture_keys(t, parse_ids, kp)
    mly = np.array([kp[s][0] == kp['mapillary_sequence'][0] for s in S.SOURCES])[code]
    r03 = C.READINGS['R03_view_slot']['value']
    require(r03['panorama'] == '{suffix}|{image_type}', 'R03 panorama slot template')
    suf, it = pc.fill_null(_str(_arr(t, 'suffix')), ''), pc.fill_null(_str(_arr(t, 'image_type')), '')
    lit = pa.array([r03.get(s, '') for s in S.SOURCES], pa.large_string()).take(pa.array(code.astype(np.int64)))
    slot = pc.if_else(pa.array(np.isin(code, PANO_CODES)), _join(suf, it, sep='|'), lit)
    seq = code == SEQ
    img1, img2 = _np(pc.equal(it, 'img1')), _np(pc.equal(it, 'img2'))
    role = np.zeros(n, np.int8)
    role[seq & img1] = 1
    role[seq & img2] = 2
    checks = Counter(pair_role_unknown=int((seq & ~img1 & ~img2).sum()), missing_id_rows=int(missing.sum()),
                     mapillary_id_unparsed=int((mly & ~valid & ~missing).sum()))
    pairs = np.zeros((0, 2), np.uint64)
    j = np.flatnonzero(seq)
    if len(j):
        pano = _str(_arr(t, 'pano_id')).take(pa.array(j))
        parts = pc.split_pattern(pc.fill_null(pano, ''), '_')
        two = _np(pc.list_value_length(parts)) == 2
        checks['pair_pano_malformed'] += int((~two).sum())
        ab = np.zeros((len(j), 2), np.uint64); okab = np.zeros(len(j), bool)
        if two.any():
            p2 = parts.filter(pa.array(two))
            A, va = parse_ids(pc.list_element(p2, 0))
            B, vb = parse_ids(pc.list_element(p2, 1))
            ok2 = _np(pc.fill_null(va, False)).astype(bool) & _np(pc.fill_null(vb, False)).astype(bool)
            ab[two, 0] = _np(pc.fill_null(A, 0)).astype(np.uint64)
            ab[two, 1] = _np(pc.fill_null(B, 0)).astype(np.uint64)
            okab[np.flatnonzero(two)[ok2]] = True
        checks['pair_ids_unparsed'] += int((two & ~okab).sum())
        own = np.where(role[j] == 1, ab[:, 0], np.where(role[j] == 2, ab[:, 1], np.uint64(0)))
        checks['pair_frame_id_mismatch'] += int((okab & (role[j] > 0) & (own != num[j])).sum())
        sk = pc.fill_null(_str(_arr(t, 'sample_key')).take(pa.array(j)), '')
        exp1 = _join('unified_', pc.fill_null(pano, ''), '_seq')
        exp2 = _join('fill_', pc.fill_null(pano, ''), '_seq')
        checks['sample_key_mismatch'] += int((~(_np(pc.equal(sk, exp1)) | _np(pc.equal(sk, exp2)))).sum())
        pairs = ab[okab]
    dt = parse_dates(_arr(t, 'capture_date'))
    make = pc.fill_null(_str(_arr(t, 'camera_make')), '')
    model = pc.fill_null(_str(_arr(t, 'camera_model')), '')
    dstr = day_strings(dt['days'])
    badge_s = _join(_arr(t, 'source'), dstr, make, model, sep='|')
    badge = np.full(n, -1, np.int64)
    okb = _np(pc.is_valid(badge_s)).astype(bool)
    if okb.any():
        bs = badge_s.filter(pa.array(okb))
        uniq = pc.unique(bs)
        new = [s for s in uniq.to_pylist() if s not in badge_cache]
        if new:
            for s, h in zip(new, ST.hkeys('badge', new).view(np.int64)):
                badge_cache[s] = int(h)
        ul = uniq.to_pylist()
        vals = np.array([badge_cache[s] for s in ul], np.int64)
        badge[okb] = vals[_np(pc.index_in(bs, value_set=uniq)).astype(np.int64)]
    split = _np(pc.fill_null(pc.index_in(_str(_arr(t, 'spatial_split')),
                                         value_set=pa.array(LEGACY_SPLIT[:3], pa.large_string())), 3)).astype(np.int8)
    dup = _np(pc.fill_null(pc.cast(_arr(t, 'dup_group_size'), pa.int64()), -1)).astype(np.int64)
    unparsed = dt['fmt'] == -2
    examples = defaultdict(list)
    if unparsed.any():
        cd = _arr(t, 'capture_date')
        for i in np.flatnonzero(unparsed)[:200]:
            s = S.SOURCES[code[i]]
            if len(examples[s]) < 5:
                examples[s].append(str(cd[int(i)].as_py())[:100])
    return dict(key=key, code=code, num=np.where(mly, num, np.uint64(0)), slot=slot, role=role,
                e=_np(pc.cast(_arr(t, 'lv95_easting'), pa.float64())).astype(np.float64),
                n=_np(pc.cast(_arr(t, 'lv95_northing'), pa.float64())).astype(np.float64),
                dup=dup, split=split, year=dt['year'], month=dt['month'], res=dt['res'], days=dt['days'],
                fmt=dt['fmt'], badge=badge, pairs=pairs, checks=checks, examples=examples)


def read_manifest(ranges, pg=None, t0=None):
    """row_identity over every manifest batch of the ranges; slot strings coded in byte order."""
    parse_ids, kp = _parse_ids(), key_parts()
    keep = ('code', 'num', 'role', 'e', 'n', 'dup', 'split', 'year', 'month', 'res', 'days', 'fmt', 'badge')
    acc = {k: [] for k in keep}
    keys, slots, pairs, checks, examples, cache, done = [], [], [], Counter(), defaultdict(list), {}, 0
    for t in manifest_batches(ranges, MAN_COLS):
        x = row_identity(t, parse_ids, kp, cache)
        for k in keep:
            acc[k].append(x[k])
        keys.append(x['key']); slots.append(x['slot']); pairs.append(x['pairs']); checks.update(x['checks'])
        for s, v in x['examples'].items():
            examples[s] = (examples[s] + v)[:5]
        done += t.num_rows
        if pg is not None:
            pg.update(done=done)
    out = {k: np.concatenate(v) for k, v in acc.items()}
    out['key'] = pa.concat_arrays(keys)
    slot = pa.concat_arrays(slots)
    names = sorted(pc.unique(slot).to_pylist(), key=lambda s: s.encode())
    out['slot_names'] = names
    out['slot_code'] = _np(pc.index_in(slot, value_set=pa.array(names, pa.large_string()))).astype(np.int16)
    out['pairs'] = np.unique(np.concatenate(pairs), axis=0) if sum(len(p) for p in pairs) else np.zeros((0, 2), np.uint64)
    out['checks'], out['date_examples'], out['badges'] = dict(checks), dict(examples), len(cache)
    return out

# ------------------------------------------------------------------------------------------------------------ census
def read_census(ids):
    """Census rows whose exact integer id is in `ids` (sorted unique uint64), sorted by id; census ids must be unique
    positive integers (read row group by row group, so memory follows the matched set)."""
    f = pq.ParquetFile(C.INPUTS['census'])
    tabs = []
    for g in range(f.num_row_groups):
        col = f.read_row_group(g, columns=['id']).column('id')
        require(col.null_count == 0, 'census ids must be non-null')
        cid = _np(col).astype(np.int64)
        require(bool(np.all(cid > 0)), 'census ids must be positive integers')
        hit = _isin_sorted(cid.astype(np.uint64), ids)
        if hit.any():
            tabs.append(f.read_row_group(g, columns=CEN_COLS).filter(pa.array(hit)))
    if not tabs:
        return dict(id=np.zeros(0, np.uint64), seq=pa.array([], pa.large_string()), creator=np.zeros(0, np.int64),
                    t=np.zeros(0, np.int64), e=np.zeros(0), n=np.zeros(0), rows=int(f.metadata.num_rows))
    t = pa.concat_tables(tabs)
    o = np.argsort(_np(t.column('id')).astype(np.int64), kind='stable')
    t = t.take(pa.array(o))
    cid = _np(t.column('id')).astype(np.uint64)
    require(bool(np.all(cid[1:] > cid[:-1])), 'census ids must be unique')
    num = lambda c, fill, dt: _np(pc.fill_null(pc.cast(t.column(c), dt), fill))
    return dict(id=cid, seq=_str(pa.concat_arrays(t.column('sequence_id').chunks)),
                creator=num('creator_id', -1, pa.int64()).astype(np.int64),
                t=num('captured_at', -1, pa.int64()).astype(np.int64),
                e=num('lv95_e', np.nan, pa.float64()).astype(np.float64),
                n=num('lv95_n', np.nan, pa.float64()).astype(np.float64), rows=int(f.metadata.num_rows))

# ------------------------------------------------------------------------------------------------------------ identity
def capture_index(key):
    """capture_id per row = rank of its capture key in byte order (R53); also the (key, row)-sorted row order, the
    sorted unique keys and the run starts (first, i.e. lowest-index, row of each capture)."""
    N = len(key)
    order = _np(pc.sort_indices(pa.table({'k': key, 'r': pa.array(np.arange(N, dtype=np.int64))}),
                                sort_keys=[('k', 'ascending'), ('r', 'ascending')])).astype(np.int64)
    ks = key.take(pa.array(order))
    new = np.ones(N, bool)
    if N > 1:
        new[1:] = _np(pc.not_equal(ks.slice(1), ks.slice(0, N - 1))).astype(bool)
    cid = np.empty(N, np.int64)
    cid[order] = np.cumsum(new) - 1
    return cid, ks.filter(pa.array(new)), order, np.flatnonzero(new)


def view_slots(capture_id, slot_code, supported, retained):
    """R02/R03: one canonical row per (capture, view slot) = the lowest global index among the slot's supported exports,
    else the lowest; every other row of the slot is a duplicate export (no mass). Alternate renderings = slots whose
    exports carry differing retained bits."""
    N = len(capture_id)
    ar = np.arange(N, dtype=np.int64)
    o = np.lexsort((ar, slot_code, capture_id))
    run = np.ones(N, bool)
    run[1:] = (capture_id[o][1:] != capture_id[o][:-1]) | (slot_code[o][1:] != slot_code[o][:-1])
    slot = np.empty(N, np.int64)
    slot[o] = np.cumsum(run) - 1
    starts = np.flatnonzero(run)
    nslot = len(starts)
    n_exports = np.diff(np.append(starts, N))
    rank = np.empty(N, np.int64)
    rank[o] = ar - np.repeat(starts, n_exports)
    lowest = o[starts]
    o2 = np.lexsort((ar, ~supported, slot))
    canon = o2[_runs(slot[o2])]
    multi = n_exports[slot] > 1
    jm = np.flatnonzero(multi)
    alt = np.zeros(nslot, bool)
    if len(jm):
        o3 = jm[np.lexsort((retained[jm], slot[jm]))]
        chg = (slot[o3][1:] == slot[o3][:-1]) & (retained[o3][1:] != retained[o3][:-1])
        alt[slot[o3][1:][chg]] = True
    return dict(slot=slot, nslot=nslot, n_exports=n_exports, export_rank=rank, lowest=lowest, canon=canon,
                choice_matters=canon != lowest, alt=alt)


def dependence_groups(ncap, cap_key, cap_num, seq_code, nseq, pairs):
    """R04/R53/R56: union-find (connected components) over captures, virtual sequence nodes (census-matched Mapillary
    capture -> its sequence_id) and sample-pair edges (frame A <-> frame B of every mapillary_sequence pair; frames with
    no manifest row become virtual frame nodes). Parent and duplicate relations are the rows of a capture. Badge and
    creator never enter (R57). group_key = 'g:' + min capture key of the component; group_id = rank of group_key in byte
    order = rank of the component's minimum capture_id (capture_id is the byte-order rank of capture_key)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    mcap = np.flatnonzero(cap_num > 0)
    so = mcap[np.argsort(cap_num[mcap], kind='stable')]
    sid = cap_num[so]
    require(len(sid) == 0 or bool(np.all(sid[1:] > sid[:-1])), 'one capture per Mapillary id')
    nodes = []
    for col in (0, 1):
        x = pairs[:, col]
        pos = np.searchsorted(sid, x)
        ok = pos < len(sid)
        ok[ok] = sid[pos[ok]] == x[ok]
        nd = np.full(len(x), -1, np.int64)
        nd[ok] = so[pos[ok]]
        nodes.append((nd, x))
    miss = np.unique(np.concatenate([x[nd < 0] for nd, x in nodes])) if len(pairs) else np.zeros(0, np.uint64)
    base = ncap + nseq
    for nd, x in nodes:
        nd[nd < 0] = base + np.searchsorted(miss, x[nd < 0])
    nn = base + len(miss)
    js = np.flatnonzero(seq_code >= 0)
    u = np.concatenate([js, nodes[0][0]]).astype(np.int64)
    v = np.concatenate([ncap + seq_code[js], nodes[1][0]]).astype(np.int64)
    G = coo_matrix((np.ones(len(u), np.int32), (u, v)), shape=(nn, nn)).tocsr()
    _, lab = connected_components(G, directed=False)
    comp = lab[:ncap]
    oc = np.argsort(comp, kind='stable')
    first = _runs(comp[oc])
    gmin = oc[first]
    rank = np.argsort(gmin, kind='stable')
    gof = np.full(lab.max() + 1 if len(lab) else 0, -1, np.int64)
    gof[comp[gmin[rank]]] = np.arange(len(gmin))
    group_id = gof[comp]
    gmin_sorted = gmin[rank]
    group_key = _join('g:', cap_key.take(pa.array(gmin_sorted)))
    return dict(group_id=group_id, ngroup=len(gmin), group_key=group_key, group_min_capture=gmin_sorted,
                edges=dict(census_sequence=int(len(js)), sample_pair=int(len(pairs)), virtual_frame_nodes=int(len(miss)),
                           sample_pair_both_frames_present=int(((nodes[0][0] < ncap) & (nodes[1][0] < ncap)).sum())
                           if len(pairs) else 0))


def group_coordinate_stats(gid, e, n, ngroup):
    """Component-wise median, min and max of capture coordinates per group (finite coordinates only) and the number of
    distinct 10-km LV95 tiles they touch."""
    out = {}
    for name, x in (('e', e), ('n', n)):
        ok = np.isfinite(x)
        g, xs = gid[ok], x[ok]
        o = np.lexsort((xs, g)); g, xs = g[o], xs[o]
        cnt = np.bincount(g, minlength=ngroup)
        st = np.concatenate([[0], np.cumsum(cnt)[:-1]]).astype(np.int64)
        has = cnt > 0
        med, mn, mx = (np.full(ngroup, np.nan) for _ in range(3))
        lo, hi = st + (cnt - 1) // 2, st + cnt // 2
        med[has] = (xs[lo[has]] + xs[hi[has]]) / 2
        mn[has], mx[has] = xs[st[has]], xs[st[has] + cnt[has] - 1]
        out[f'median_{name}'], out[f'min_{name}'], out[f'max_{name}'] = med, mn, mx
    ok = np.isfinite(e) & np.isfinite(n)
    tile = np.floor(e[ok] / 10000).astype(np.int64) * 1_000_000 + np.floor(n[ok] / 10000).astype(np.int64)
    gt = np.unique(np.stack([gid[ok], tile], 1), axis=0) if ok.any() else np.zeros((0, 2), np.int64)
    out['n_tiles10'] = np.bincount(gt[:, 0], minlength=ngroup) if len(gt) else np.zeros(ngroup, np.int64)
    return out


def weight_shares(n_usable, vp, P):
    """Support-band shares of the supported canonical views (review §3; contract 'Engineering facts'): capture mass
    omega_i = 1/(P |V_p|), kappa-weight omega_i kappa_i with kappa_i = 64/|E_i| (spec §4.2; CONTRACT kappa_numerator),
    and the profiled weight in the geographic term at Q = 0, omega_i g_i with g_i = kappa_i lam/(1 + kappa_i lam) (review
    §3), for every lam of CONTRACT lambda_a_grid. The '1-7' entry aggregates the 1 and 2-7 bands."""
    n = np.asarray(n_usable, np.float64)
    kn = float(C.CONTRACT['kappa_numerator']['value'])
    om, kap, b = 1.0 / (P * np.asarray(vp, np.float64)), kn / n, band_of(n_usable)

    def share(w):
        s = np.bincount(b, weights=w, minlength=len(BANDS))
        s = s / s.sum()
        return dict({BANDS[i][0]: float(s[i]) for i in range(len(BANDS))}, **{'1-7': float(s[1] + s[2])})

    out = dict(views=dict({BANDS[i][0]: int(c) for i, c in enumerate(np.bincount(b, minlength=len(BANDS)))}),
               capture_mass=share(om), kappa_weight=share(om * kap), profiled={}, g_ratio_1_vs_64={})
    for lam in C.CONTRACT['lambda_a_grid']['value']:
        g = kap * lam / (1 + kap * lam)
        out['profiled'][repr(lam)] = share(om * g)
        k1, k64 = kn, kn / C.CELLS                                     # kappa of a 1-cell and of a 64-cell view
        out['g_ratio_1_vs_64'][repr(lam)] = (k1 * lam / (1 + k1 * lam)) / (k64 * lam / (1 + k64 * lam))
    return out


def _archive():
    from . import archive
    return archive


def _spot_check(gen):
    """archive.spot_check_identity: dictionary .global_index.npy == arange(row_start, row_end) and the archive part
    receipts re-hashed, on the smoke parts (smoke) or on archive.spot_check_parts (production: first and last part of
    each source cohort plus 16 hashed parts). The contract's inventory includes the "identity spot-check": production
    refuses when it cannot run; a smoke records why it was skipped."""
    try:
        archive = _archive()
        fn, opener = archive.spot_check_identity, archive.open_flat
    except Exception as e:                       # module absent or not importable
        require(gen.smoke, f'identity spot-check is required in production; archive.spot_check_identity unavailable: '
                           f'{type(e).__name__}: {e}')
        return dict(status='skipped', note=f'archive.spot_check_identity unavailable: {type(e).__name__}: {e}'[:300])
    parts = list(gen.row_parts) if gen.row_parts is not None else None
    try:
        res = fn(opener(), parts)
    except Exception as e:
        require(gen.smoke, f'identity spot-check failed: {e!r}')
        log('inventory', f'IDENTITY SPOT-CHECK ERROR (smoke, recorded): {e!r}')
        return dict(status='error', parts=parts, note=repr(e)[:500])
    bad = isinstance(res, dict) and (res.get('ok') is False or res.get('passed') is False
                                     or str(res.get('status', '')).lower() in ('fail', 'failed'))
    require(not bad or gen.smoke, f'identity spot-check reports a mismatch: {str(res)[:300]}')
    return dict(status='failed' if bad else 'ran', parts=parts, result=res)


def _truncation(ranges, cap_key):
    """Smoke only: captures of the restricted rows that also have manifest rows outside them (truncated captures)."""
    parse_ids, kp = _parse_ids(), key_parts()
    f = pq.ParquetFile(C.INPUTS['manifest'])
    hit_keys, rows_out = [], 0
    off = 0
    for g in range(f.num_row_groups):
        t = f.read_row_group(g, columns=['global_index', 'source', 'pano_id', 'mapillary_image_id'])
        gi = np.arange(off, off + t.num_rows)
        off += t.num_rows
        inside = np.zeros(len(gi), bool)
        for a, b in ranges:
            inside |= (gi >= a) & (gi < b)
        if inside.all():
            continue
        key = capture_keys(t.filter(pa.array(~inside)), parse_ids, kp)[0]
        h = _np(pc.is_in(key, value_set=cap_key)).astype(bool)
        rows_out += int(h.sum())
        if h.any():
            hit_keys.append(pc.unique(key.filter(pa.array(h))))
    n = len(pc.unique(pa.concat_arrays(hit_keys))) if hit_keys else 0
    return dict(captures_with_rows_outside=int(n), rows_outside=int(rows_out), captures=int(len(cap_key)),
                share=float(n / max(1, len(cap_key))))

# ------------------------------------------------------------------------------------------------------------ inventory
def run_inventory(store, args):
    """Stage 'inventory' (contract 'Stages'; R01-R07, R49, R53-R58; design note §1): row, capture and group ledgers,
    inputs.json and the receipts-grade counts of inventory_summary.json."""
    t0, gen, out = time.time(), store.gen, store.out
    check_readings(gen)
    spot = getattr(args, 'spot_check', True)
    require(gen.smoke or spot, 'the identity spot-check may be disabled only in smoke generations and tests')
    store.require_space('out', (256 << 20) if gen.smoke else (6 << 30))
    idents = input_identities(gen)
    layout = json.loads((Path(C.INPUTS['archive']) / 'layout.json').read_text())
    require(pq.ParquetFile(C.INPUTS['manifest']).metadata.num_rows == layout['rows'], 'manifest rows != archive rows')
    ranges = row_ranges(gen, layout)
    rows = np.concatenate([np.arange(a, b, dtype=np.int64) for a, b in ranges])
    N = len(rows)
    log('inventory', f'{gen.name}: {N:,} rows in {len(ranges)} range(s)')
    with store.progress('inventory', total=N, unit='rows', dependency='manifest, census, mask bits, archive') as pg:
        # ---- support (R06)
        sup = row_support(ranges, layout)
        supported = sup['status'] == SUPPORTED
        _step(pg, 'support', t0)
        # ---- manifest pass (R01, R03, pairs, dates, badges)
        man = read_manifest(ranges, pg, t0)
        code = man['code']
        _step(pg, 'manifest', t0)
        # ---- captures (R53)
        capture_id, cap_key, order, starts = capture_index(man['key'])
        ncap = len(cap_key)
        first = order[starts]                                        # lowest row of each capture
        cap_src = code[first].astype(np.int8)
        cap_num = man['num'][first]
        basis = basis_of_source()[cap_src]
        n_rows = np.bincount(capture_id, minlength=ncap)
        src_pairs = np.unique(capture_id * 16 + code.astype(np.int64))
        n_src = np.bincount(src_pairs // 16, minlength=ncap)
        has_seq_row = np.bincount(capture_id, weights=(code == SEQ), minlength=ncap) > 0
        del man['key']
        _step(pg, 'captures', t0)
        # ---- view slots and canonical exports (R02, R03)
        vs = view_slots(capture_id, man['slot_code'], supported, sup['retained'])
        canon = vs['canon']
        slot_cap = capture_id[canon]
        slot_sup = supported[canon]
        is_canon = np.zeros(N, bool)
        is_canon[canon] = True
        n_canon_views = np.bincount(slot_cap, minlength=ncap)
        n_sup_views = np.bincount(slot_cap, weights=slot_sup, minlength=ncap).astype(np.int64)
        cap_supported = n_sup_views > 0
        n_exports_row = vs['n_exports'][vs['slot']]
        dup_mismatch = (man['dup'] >= 0) & (man['dup'] != n_exports_row)
        _step(pg, 'view slots', t0)
        # ---- census join (exact integer ids)
        need = np.unique(cap_num[cap_num > 0])
        cen = read_census(need)
        pos = np.searchsorted(cen['id'], cap_num)
        matched = (cap_num > 0) & (pos < len(cen['id']))
        matched[matched] = cen['id'][pos[matched]] == cap_num[matched]
        cp = np.where(matched, pos, 0)
        seq_str = cen['seq'].take(pa.array(cp)) if len(cen['id']) else pa.nulls(ncap, pa.large_string())
        seq_valid = matched & _np(pc.fill_null(pc.not_equal(pc.utf8_trim_whitespace(seq_str), ''), False)).astype(bool)
        seq_names = pc.unique(seq_str.filter(pa.array(seq_valid))) if seq_valid.any() else pa.array([], pa.large_string())
        seq_names = pa.array(sorted(seq_names.to_pylist(), key=lambda s: s.encode()), pa.large_string())
        seq_code = np.full(ncap, -1, np.int64)
        if seq_valid.any():
            seq_code[seq_valid] = _np(pc.index_in(seq_str.filter(pa.array(seq_valid)), value_set=seq_names))
        creator = np.where(matched, cen['creator'][cp] if len(cen['id']) else -1, -1).astype(np.int64)
        creator[creator <= 0] = -1
        cen_t = np.where(matched, cen['t'][cp] if len(cen['id']) else -1, -1).astype(np.int64)
        cen_e = np.where(matched, cen['e'][cp] if len(cen['id']) else np.nan, np.nan)
        cen_n = np.where(matched, cen['n'][cp] if len(cen['id']) else np.nan, np.nan)
        _step(pg, 'census', t0)
        # ---- dependence groups (R04, R53, R56, R57)
        dg = dependence_groups(ncap, cap_key, cap_num, seq_code, len(seq_names), man['pairs'])
        gid, ngroup = dg['group_id'], dg['ngroup']
        _step(pg, 'groups', t0)
        # ---- capture coordinate (R07, coordfix_v1)
        e, nn_, role = man['e'], man['n'], man['role']
        ownrow = ((code != SEQ) | (role == 1)) & np.isfinite(e) & np.isfinite(nn_)
        so = order[ownrow[order]]
        own = np.full(ncap, -1, np.int64)
        if len(so):
            cs = capture_id[so]
            f1 = _runs(cs)
            own[cs[f1]] = so[f1]
        raw_e, raw_n = e[first], nn_[first]
        has_own = own >= 0
        cen_ok = matched & np.isfinite(cen_e) & np.isfinite(cen_n)
        raw_ok = np.isfinite(raw_e) & np.isfinite(raw_n)
        cb = np.where(has_own, 0, np.where(cen_ok, 1, np.where(raw_ok, 2, 3))).astype(np.int8)
        oi = np.where(has_own, own, 0)
        cap_e = np.select([cb == 0, cb == 1, cb == 2], [e[oi], cen_e, raw_e], np.nan)
        cap_n = np.select([cb == 0, cb == 1, cb == 2], [nn_[oi], cen_n, raw_n], np.nan)
        disc = np.where(matched, np.hypot(raw_e - cen_e, raw_n - cen_n), np.nan)
        _step(pg, 'coordinates', t0)
        # ---- dates and season: census time for matched captures within the plausibility bound, else the manifest
        cplaus = matched & (cen_t >= EARLIEST_MS) & (cen_t <= AS_OF_MS)
        cy, cm, _ = _civil(np.where(cplaus, cen_t // DAY_MS, 0))
        m_first, y_first, r_first = man['month'][first], man['year'][first], man['res'][first]
        cap_month = np.where(cplaus, cm, m_first)
        cap_year = np.where(cplaus, cy, y_first).astype(np.int16)
        cap_res = np.where(cplaus, DRES['ms'], r_first).astype(np.int8)
        cap_season = S.season_of_month(np.where(cap_res <= DRES['month'], cap_month, 0))
        day_agree = matched & cplaus & (man['days'][first] != NO_DAY)
        same_day = day_agree & (man['days'][first] == cen_t // DAY_MS)
        _step(pg, 'dates', t0)
        # ---- panel (R58)
        panel_photo = np.zeros(ncap, bool)
        pinfo = dict(path=str(C.INPUTS['panel_frames']))
        if Path(C.INPUTS['panel_frames']).exists():
            fr = pq.read_table(C.INPUTS['panel_frames']).to_pandas()
            rs = {p['stem']: int(p['row_start']) for p in layout['parts']}
            g_rows = np.array([rs[s] + int(r) for s, r in zip(fr['stem'], fr['row'])], np.int64)
            if 'global_row' in fr:
                require(np.array_equal(g_rows, fr['global_row'].to_numpy(np.int64)),
                        'panel global_row != part row_start + row')
            pres = _isin_sorted(g_rows, rows)
            pc_ = capture_id[np.searchsorted(rows, g_rows[pres])]
            panel_photo[pc_] = True
            pinfo.update(frames=int(len(g_rows)), frames_present=int(pres.sum()), photo_captures=int(panel_photo.sum()))
        else:
            pinfo.update(frames=0, note='panel frames file absent (smoke/test only)')
        gpanel = np.bincount(gid, weights=panel_photo, minlength=ngroup) > 0
        panel = gpanel[gid]
        pinfo.update(panel_groups=int(gpanel.sum()), captures_in_panel_groups=int(panel.sum()),
                     supported_captures_in_panel_groups=int((panel & cap_supported).sum()))
        _step(pg, 'panel', t0)
        # ---- groups (R05 strata)
        n_cap_g = np.bincount(gid, minlength=ngroup)
        n_match_g = np.bincount(gid, weights=matched, minlength=ngroup).astype(np.int64)
        seqrow_g = np.bincount(gid, weights=has_seq_row, minlength=ngroup) > 0
        fb_g = np.bincount(gid, weights=(basis == 2), minlength=ngroup).astype(np.int64) == n_cap_g
        stratum_g = np.where(n_match_g == n_cap_g, 0, np.where(seqrow_g, 1, np.where(fb_g, 3, 2))).astype(np.int8)
        mixed_g = (n_match_g > 0) & (n_match_g < n_cap_g)
        gs = np.unique(gid[capture_id] * 16 + code.astype(np.int64))
        n_sources_g = np.bincount(gs // 16, minlength=ngroup)
        gq = np.unique(np.stack([gid[seq_code >= 0], seq_code[seq_code >= 0]], 1), axis=0) if (seq_code >= 0).any() \
            else np.zeros((0, 2), np.int64)
        n_seq_g = np.bincount(gq[:, 0], minlength=ngroup) if len(gq) else np.zeros(ngroup, np.int64)
        gst = group_coordinate_stats(gid, cap_e, cap_n, ngroup)
        _step(pg, 'group table', t0)
        # ---- ledgers
        ROLE = np.where(is_canon, 0, 1).astype(np.int8)
        canonical_row = rows[canon[vs['slot']]]
        n_usable = sup['n_usable']
        slot_names = pa.array(man['slot_names'], pa.string())
        row_cols = dict(
            global_index=rows, source_code=code, capture_id=capture_id,
            view_slot=slot_names.take(pa.array(man['slot_code'].astype(np.int64))), row_role=ROLE,
            export_rank=vs['export_rank'].astype(np.int16), n_exports=n_exports_row.astype(np.int16),
            canonical_row=canonical_row, manifest_dup_group_size=man['dup'], dup_mismatch=dup_mismatch,
            census_matched=matched[capture_id], pair_role=role, retained_bits=sup['retained'],
            zero_code_bits=sup['zero_code'], usable_bits=sup['usable'], n_usable=n_usable, support_status=sup['status'],
            intact=sup['usable'] == M64, legacy_ineligible=sup['n_retained'] < 8, row_e=e, row_n=nn_,
            season=S.season_of_month(man['month']), year=man['year'].astype(np.int16), date_resolution=man['res'],
            badge_key=man['badge'], n_retained=sup['n_retained'], legacy_split=man['split'])
        cap_cols = dict(
            capture_id=np.arange(ncap, dtype=np.int64), capture_key=cap_key, source_code=cap_src, identity_basis=basis,
            group_id=gid, identity_stratum=stratum_g[gid], mixed=mixed_g[gid],
            sequence_id=pc.if_else(pa.array(seq_valid), seq_str, pa.scalar(None, pa.large_string())),
            creator_id=creator, census_matched=matched, n_rows=n_rows.astype(np.int16),
            n_canonical_views=n_canon_views.astype(np.int8), n_supported_views=n_sup_views.astype(np.int8),
            capture_supported=cap_supported, capture_e=cap_e, capture_n=cap_n, coord_basis=cb,
            coord_version=pa.array(np.full(ncap, C.READINGS['R07_coordinate']['value']['repair_version'], object),
                                   pa.string()),
            raw_e=raw_e, raw_n=raw_n, census_e=cen_e, census_n=cen_n, coord_discrepancy_m=disc, season=cap_season,
            year=cap_year, badge_key=man['badge'][first], panel=panel,
            capture_track=np.full(ncap, -1, np.int8), development_only=panel.copy(),
            dev_sample_rank=np.full(ncap, -1, np.int64), half=np.full(ncap, S.NO_HALF, np.int8),
            panel_photo=panel_photo, n_sources=n_src.astype(np.int8), date_resolution=cap_res,
            date_basis=cplaus.astype(np.int8), census_captured_at=cen_t)
        grp_cols = dict(
            group_id=np.arange(ngroup, dtype=np.int64), group_key=dg['group_key'], n_captures=n_cap_g,
            n_supported_captures=np.bincount(gid, weights=cap_supported, minlength=ngroup).astype(np.int64),
            identity_stratum=stratum_g, mixed=mixed_g, n_sources=n_sources_g.astype(np.int8),
            n_sequences=n_seq_g.astype(np.int32), panel=gpanel, median_e=gst['median_e'], median_n=gst['median_n'],
            min_e=gst['min_e'], max_e=gst['max_e'], min_n=gst['min_n'], max_n=gst['max_n'],
            n_tiles10=gst['n_tiles10'].astype(np.int16), capture_track=np.full(ngroup, -1, np.int8),
            u_track=np.full(ngroup, np.nan), half=np.full(ngroup, S.NO_HALF, np.int8),
            n_matched_captures=n_match_g, min_capture_id=dg['group_min_capture'])
        # ---- summary
        P = int(cap_supported.sum())
        vsup = np.flatnonzero(slot_sup)
        zc_cells = zero_code_magnitudes(rows, sup['zero_code'], layout) if sup['zero_code'].any() else []
        nm = matched & (creator > 0) & (stratum_g[gid] == 0)
        top = np.sort(np.unique(creator[nm], return_counts=True)[1])[::-1] if nm.any() else np.zeros(0)
        seq_sizes = np.bincount(seq_code[seq_code >= 0], minlength=len(seq_names)) if len(seq_names) else np.zeros(0)
        sq = np.unique(seq_code[seq_code >= 0] * 16 + cap_src[seq_code >= 0].astype(np.int64))
        seq_multi_src = int((np.bincount(sq // 16, minlength=len(seq_names)) > 1).sum()) if len(seq_names) else 0
        mly_cap = cap_num > 0
        canon_src = code[canon]
        summ = dict(
            generation=gen.name, smoke=gen.smoke, as_of_ms=AS_OF_MS, row_ranges=ranges, elapsed_s=None,
            scope=('smoke: rows of archive parts ' + str(gen.row_parts) + '; the census join and union-find ran on those '
                   'rows only, so dependence groups (and captures with views outside these parts) are truncated')
            if gen.row_parts is not None else 'all rows',
            rows=dict(total=N, by_source=_by_source(code), canonical=int(is_canon.sum()),
                      duplicate_exports=int((~is_canon).sum()), duplicate_exports_by_source=_by_source(code, ~is_canon)),
            captures=dict(total=ncap, by_source=_by_source(cap_src), by_identity_basis={
                b: int((basis == i).sum()) for i, b in enumerate(S.IDENTITY_BASIS)}, supported_P=P,
                zero_support=int((~cap_supported).sum()), zero_support_by_source=_by_source(cap_src, ~cap_supported),
                supported_by_source=_by_source(cap_src, cap_supported),
                V_p_distribution={int(k): int(v) for k, v in
                                  zip(*np.unique(n_sup_views[cap_supported], return_counts=True))},
                rows_per_capture=_dist(n_rows), with_rows_of_several_sources=int((n_src > 1).sum())),
            views=dict(canonical=int(vs['nslot']), canonical_by_source=_by_source(canon_src),
                       supported=int(slot_sup.sum()), supported_by_source=_by_source(canon_src, slot_sup),
                       supported_with_two_or_more_cells=int((slot_sup & (n_usable[canon] >= 2)).sum()),
                       intact_supported=int((slot_sup & (sup['usable'][canon] == M64)).sum()),
                       intact_by_source=_by_source(canon_src, slot_sup & (sup['usable'][canon] == M64))),
            duplicate_exports=dict(
                slots_with_several_exports=int((vs['n_exports'] > 1).sum()),
                slots_with_several_exports_by_source=_by_source(canon_src, vs['n_exports'] > 1),
                surplus_rows=int((vs['n_exports'] - 1).sum()), max_exports=int(vs['n_exports'].max()) if N else 0,
                alternate_renderings_retained_bits_differ=int(vs['alt'].sum()),
                alternate_renderings_by_source=_by_source(canon_src, vs['alt']),
                R02_canonical_choice_matters=int(vs['choice_matters'].sum()),
                R02_choice_matters_by_source=_by_source(canon_src, vs['choice_matters']),
                R02_captures_where_choice_matters=int(len(np.unique(slot_cap[vs['choice_matters']])))),
            dup_group_size=dict(rows_with_value=int((man['dup'] >= 0).sum()), mismatches=int(dup_mismatch.sum()),
                                manifest_above_measured=int((dup_mismatch & (man['dup'] > n_exports_row)).sum()),
                                manifest_below_measured=int((dup_mismatch & (man['dup'] < n_exports_row)).sum()),
                                note=('smoke: exports outside the restricted rows are not counted, so the manifest '
                                      'value exceeds the measured one; not comparable with production')
                                if gen.row_parts is not None else 'measured = exports of the capture view slot',
                                mismatch_share=float(dup_mismatch.sum() / max(1, (man['dup'] >= 0).sum())),
                                mismatches_by_source=_by_source(code, dup_mismatch)),
            census=dict(census_rows=cen['rows'], mapillary_captures=int(mly_cap.sum()), matched=int(matched.sum()),
                        match_rate=float(matched.sum() / max(1, mly_cap.sum())),
                        mapillary_captures_by_source=_by_source(cap_src, mly_cap),
                        matched_by_source=_by_source(cap_src, matched),
                        matched_rows_by_source=_by_source(code, matched[capture_id]),
                        matched_without_valid_sequence=int((matched & ~seq_valid).sum()),
                        matched_without_valid_creator=int((matched & (creator <= 0)).sum())),
            pairs=dict(dg['edges'], **{k: int(v) for k, v in man['checks'].items()}),
            groups=dict(total=ngroup, by_stratum={s: int((stratum_g == i).sum()) for i, s in enumerate(S.STRATA)},
                        mixed=int(mixed_g.sum()), size=_dist(n_cap_g), largest=int(n_cap_g.max()) if ngroup else 0,
                        with_several_sources=int((n_sources_g > 1).sum()),
                        with_several_sequences=int((n_seq_g > 1).sum()),
                        touching_several_10km_tiles=int((gst['n_tiles10'] > 1).sum()),
                        captures_in_groups_touching_several_10km_tiles=int(
                            n_cap_g[gst['n_tiles10'] > 1].sum()),
                        capture_share_in_groups_touching_several_10km_tiles=float(
                            n_cap_g[gst['n_tiles10'] > 1].sum() / max(1, ncap)),
                        max_10km_tiles=int(gst['n_tiles10'].max()) if ngroup else 0),
            strata={s: dict(captures=int((stratum_g[gid] == i).sum()),
                            supported_captures=int(((stratum_g[gid] == i) & cap_supported).sum()),
                            by_source=_by_source(cap_src, stratum_g[gid] == i), groups=int((stratum_g == i).sum()))
                    for i, s in enumerate(S.STRATA)},
            sequences=dict(count=int(len(seq_names)), captures_per_sequence=_dist(seq_sizes),
                           spanning_several_sources=seq_multi_src),
            creators=dict(verified_captures_with_creator=int(nm.sum()), distinct=int(len(top)),
                          top_shares=[float(x / max(1, nm.sum())) for x in top[:5]]),
            support=dict(
                status_rows={s: _by_source(code, sup['status'] == i) for i, s in enumerate(S.SUPPORT_STATUS)},
                status_canonical_views={s: _by_source(canon_src, sup['status'][canon] == i)
                                        for i, s in enumerate(S.SUPPORT_STATUS)},
                bands=[b[0] for b in BANDS],
                rows_by_band={s: np.bincount(band_of(n_usable[code == i]), minlength=len(BANDS)).tolist()
                              for i, s in enumerate(S.SOURCES)},
                canonical_views_by_band={s: np.bincount(band_of(n_usable[canon][canon_src == i]),
                                                        minlength=len(BANDS)).tolist() for i, s in enumerate(S.SOURCES)},
                zero_code_cells=int(popcount(sup['zero_code']).astype(np.int64).sum()),
                zero_code_rows=int((sup['zero_code'] != 0).sum()),
                zero_l2_cells_not_retained=int(popcount(sup['l2_zero_any'] & ~sup['retained']).astype(np.int64).sum()),
                zero_code_cell_list=zc_cells[:1000], intact_rows=int((sup['usable'] == M64).sum()),
                mask_intact_rows=int((sup['retained'] == M64).sum()),
                legacy_ineligible_rows=int((sup['n_retained'] < 8).sum()), **sup['checks']),
            coordinates=dict(
                version=C.READINGS['R07_coordinate']['value']['repair_version'],
                by_basis={b: _by_source(cap_src, cb == i) for i, b in enumerate(S.COORD_BASIS)},
                repaired=int((np.isfinite(cap_e) & ((cap_e != raw_e) | (cap_n != raw_n))).sum()),
                repair_distance_m=_dist(np.hypot(cap_e - raw_e, cap_n - raw_n)[(cap_e != raw_e) | (cap_n != raw_n)]),
                raw_vs_census_m_by_basis={b: _dist(disc[cb == i]) for i, b in enumerate(S.COORD_BASIS)},
                capture_vs_census_m_by_basis={b: _dist(np.hypot(cap_e - cen_e, cap_n - cen_n)[matched & (cb == i)])
                                              for i, b in enumerate(S.COORD_BASIS)},
                sequence_own_within_0_5m_of_census=float(np.mean(
                    np.hypot(cap_e - cen_e, cap_n - cen_n)[(cb == 0) & has_seq_row & matched] <= 0.5))
                if ((cb == 0) & has_seq_row & matched).any() else None,
                note='coord_discrepancy_m = |raw (lowest-index row) - census|; capture_vs_census uses the chosen '
                     'coordinate',
                nonfinite_row_coordinates=int((~(np.isfinite(e) & np.isfinite(nn_))).sum())),
            dates=dict(resolution=DATE_RESOLUTION, formats=[f[0] for f in DATE_FORMATS],
                       row_resolution_by_source={s: np.bincount(man['res'][code == i], minlength=len(DATE_RESOLUTION))
                                                 .tolist() for i, s in enumerate(S.SOURCES)},
                       row_format_by_source={s: {('null_or_empty' if k == -1 else 'unparsed' if k == -2 else
                                                  DATE_FORMATS[k][0]): int(v) for k, v in
                                                 zip(*np.unique(man['fmt'][code == i], return_counts=True))}
                                             for i, s in enumerate(S.SOURCES)},
                       unparsed_examples=man['date_examples'],
                       capture_basis={b: int((cplaus.astype(np.int8) == i).sum()) for i, b in enumerate(DATE_BASIS)},
                       matched_manifest_day_equals_census_day=float(same_day.sum() / max(1, day_agree.sum())),
                       matched_manifest_day_compared=int(day_agree.sum()),
                       capture_season={s: int((cap_season == i).sum()) for i, s in enumerate(S.SEASONS)},
                       badges=man['badges']),
            weight_shares=weight_shares(n_usable[canon][vsup], n_sup_views[slot_cap[vsup]], P) if P else None,
            panel=pinfo,
            legacy_split_rows={s: _by_source(code, man['split'] == i) for i, s in enumerate(LEGACY_SPLIT)},
            other_panels=dict(note='R50: the 80-photo mask audit and the atlas photographs are not forced to '
                                   'development; each listed photograph with its capture, group and capture track is in '
                                   'the partitions product other_panels.parquet',
                              sources={k: dict(path=str(p), field=f, present=Path(p).exists())
                                       for k, (p, f) in other_panel_sources().items()}),
            dictionary={k: v for k, v in idents.items() if k.startswith('dictionary')})
        if gen.row_parts is not None:
            summ['truncation'] = _truncation(ranges, cap_key)
        summ['spot_check'] = _spot_check(gen) if spot else dict(status='disabled')
        if gen.row_parts is None and (Path(C.INPUTS['mask_dir']) / 'complete.json').exists():
            mc = json.loads((Path(C.INPUTS['mask_dir']) / 'complete.json').read_text())
            summ['mask_crosscheck'] = dict(mask_intact=mc.get('intact'),
                                           ledger_mask_intact=summ['support']['mask_intact_rows'],
                                           mask_eligible=mc.get('eligible'),
                                           ledger_eligible=int(N - summ['support']['legacy_ineligible_rows']))
        _step(pg, 'summary', t0)
        # ---- write
        _unchanged(idents)
        prod = [_write_parquet(out / 'rows.parquet', _table(row_cols, S.ROW_COLUMNS)),
                _write_parquet(out / 'captures.parquet', _table(cap_cols, S.CAPTURE_COLUMNS)),
                _write_parquet(out / 'groups.parquet', _table(grp_cols, S.GROUP_COLUMNS))]
        ST.atomic_json(out / 'inputs.json', idents)
        summ['elapsed_s'] = time.time() - t0
        summ['memory'] = ST.rss_gb()
        ST.atomic_json(out / 'inventory_summary.json', summ)
        prod += [out / 'inventory_summary.json', out / 'inputs.json']
        pg.update(done=N, force=True)
        counts = dict(rows=N, captures=ncap, supported_captures=P, groups=ngroup, canonical_views=int(vs['nslot']),
                      supported_views=int(slot_sup.sum()), matched=int(matched.sum()), sequences=int(len(seq_names)),
                      panel_groups=int(gpanel.sum()), peak_rss_gb=ST.rss_gb()['peak'])
        store.write_receipt('inventory', prod, counts=counts, started=t0,
                            extra=dict(scope=summ['scope'], spot_check=summ['spot_check'].get('status'),
                                       dictionary_reference_match=(idents.get('dictionary_reference') or {}).get('match')))
    log('inventory', f'done: {counts}')
    return summ

# ------------------------------------------------------------------------------------------------------------ partitions
def track_thresholds():
    """Exact uint64 thresholds of the capture track (spec §6, R08): u = H/2**64; fit u < 0.70 <= selection < 0.80 <=
    calibration < 0.90 <= test, i.e. track = #{thresholds <= H} with threshold = ceil(cumulative share * 2**64)."""
    sh = C.CONTRACT['capture_track_shares']['value']
    fr = [Fraction(str(sh[t])) for t in S.CAPTURE_TRACK]
    require(sum(fr) == 1, 'capture-track shares must sum to 1')
    cum, out = Fraction(0), []
    for f in fr[:-1]:
        cum += f
        out.append(math.ceil(cum * 2 ** 64))
    return np.array(out, np.uint64)


def track_of(H):
    return np.searchsorted(track_thresholds(), np.asarray(H, np.uint64), side='right').astype(np.int8)


def s_query_bits(gi, usable, chunk=1 << 18):
    """R10 S task per view: usable cells ranked by store.stream('s-task', 64*global_index + cell) ascending (ties by cell);
    s25 = first max(1, (n+2)//4) cells (the withheld query), s50 = first min(n-1, max(1, (n+1)//2)) cells (nested
    robustness set); views with n < S_MIN_CELLS (R06/R10: 2) have no task (s_eligible False, empty bits)."""
    gi = np.asarray(gi, np.int64); usable = np.asarray(usable, np.uint64)
    n = popcount(usable).astype(np.int64)
    elig = n >= S_MIN_CELLS
    q25 = np.maximum(1, (n + 2) // 4)
    q50 = np.minimum(n - 1, np.maximum(1, (n + 1) // 2))
    s25, s50 = np.zeros(len(gi), np.uint64), np.zeros(len(gi), np.uint64)
    cells = np.arange(64, dtype=np.uint64)
    idx = np.flatnonzero(elig)
    for a in range(0, len(idx), chunk):
        j = idx[a:a + chunk]
        h = ST.stream('s-task', gi[j].astype(np.uint64)[:, None] * np.uint64(64) + cells[None, :])
        U = S.unpack_bits(usable[j])
        h[~U] = M64
        o = np.argsort(h, axis=1, kind='stable')
        Us = np.take_along_axis(U, o, 1)
        r = np.cumsum(Us, 1)
        for q, dst in ((q25, s25), (q50, s50)):
            sel = Us & (r <= q[j][:, None])
            mk = np.zeros_like(U)
            np.put_along_axis(mk, o, sel, 1)
            dst[j] = S.pack_bits(mk)
    return elig, s25, s50


def other_panel_sources():
    """R50 photograph sets (contract ledger R50; design note §11.38: "The 80-photo audit and the atlas photographs are not
    named in the spec."): name -> (path, field holding the original global row). The 80-photo mask audit and every atlas
    photograph set with exact original rows (ATLAS_PHOTOS), resolved at call time."""
    out = {'mask_audit_80': (Path(C.INPUTS['mask_dir']) / 'validation/selected.parquet', 'global_index')}
    out.update({k: (Path(p), f) for k, (p, f) in ATLAS_PHOTOS.items()})
    return out


def panel_rows(path, field):
    """Original global rows listed by a photograph-set file: a parquet column, or every `field` value anywhere inside a
    JSON document (receipt lists and nested selections alike). Returns (entries, sorted unique rows)."""
    path = Path(path)
    if path.suffix == '.parquet':
        x = pc.drop_null(pq.read_table(path, columns=[field]).column(field)).to_numpy().astype(np.int64)
    else:
        vals, stack = [], [json.loads(path.read_text())]
        while stack:
            o = stack.pop()
            if isinstance(o, dict):
                if o.get(field) is not None:
                    vals.append(int(o[field]))
                stack.extend(v for v in o.values() if isinstance(v, (dict, list)))
            elif isinstance(o, list):
                stack.extend(v for v in o if isinstance(v, (dict, list)))
        x = np.array(vals, np.int64)
    return int(len(x)), np.unique(x)


def list_other_panels(out, gid, ctrack, pop, gpanel):
    """R50 listing: every photograph of other_panel_sources() mapped through rows.parquet to its capture, group and
    capture track. Nothing is reassigned: a listed photograph is development-only only when its group holds a 512-panel
    photograph (R58). Rows outside this generation's rows are listed as absent (smoke truncation); an absent source file
    is reported. Returns (table, summary)."""
    rt = pq.read_table(out / 'rows.parquet', columns=['global_index', 'capture_id'])
    rgi, rcap = _np(rt.column('global_index')).astype(np.int64), _np(rt.column('capture_id')).astype(np.int64)
    require(len(rgi) < 2 or bool(np.all(rgi[1:] > rgi[:-1])), 'rows.parquet must be sorted by global_index')
    T = S.CAPTURE_TRACK
    parts, summ = [], {}
    for name, (path, field) in other_panel_sources().items():
        path = Path(path)
        if not path.exists():
            summ[name] = dict(source=str(path), status='absent')
            continue
        n_entries, g = panel_rows(path, field)
        pos, present = np.zeros(len(g), np.int64), np.zeros(len(g), bool)
        if len(rgi) and len(g):
            pos = np.minimum(np.searchsorted(rgi, g), len(rgi) - 1)
            present = rgi[pos] == g
        cap, grp = np.full(len(g), -1, np.int64), np.full(len(g), -1, np.int64)
        trk, inpop, devo = np.full(len(g), -1, np.int8), np.zeros(len(g), bool), np.zeros(len(g), bool)
        cap[present] = rcap[pos[present]]
        grp[present] = gid[cap[present]]
        trk[present] = ctrack[cap[present]]
        inpop[present] = pop[cap[present]]
        devo[present] = gpanel[grp[present]]
        parts.append(dict(panel=np.full(len(g), name, object), global_index=g, present=present, capture_id=cap,
                          group_id=grp, capture_track=trk, in_population=inpop, development_only=devo))
        summ[name] = dict(status='listed', source=ST.fast_identity(path), field=field, entries=n_entries,
                          photographs=int(len(g)), present=int(present.sum()), absent=int((~present).sum()),
                          captures=int(len(np.unique(cap[present]))), groups=int(len(np.unique(grp[present]))),
                          in_population=int(inpop.sum()), development_only=int(devo.sum()),
                          photographs_by_track={t: int((inpop & (trk == i)).sum()) for i, t in enumerate(T)},
                          captures_by_track={t: int(len(np.unique(cap[inpop & (trk == i)]))) for i, t in enumerate(T)})
    types = dict(panel=pa.string(), global_index=pa.int64(), present=pa.bool_(), capture_id=pa.int64(),
                 group_id=pa.int64(), capture_track=pa.int8(), in_population=pa.bool_(), development_only=pa.bool_())
    tab = pa.table({k: pa.array(np.concatenate([p[k] for p in parts]) if parts else [], t) for k, t in types.items()})
    summ['rule'] = 'R50: listed, not forced to development; development_only only through a 512-panel group (R58)'
    return tab, summ


def run_partitions(store, args):
    """Stage 'partitions' (spec §6/§7; R08-R10, R14, R50, R51, R58): capture track by group hash with the panel groups
    forced to fit, development-sample ranks, provisional halves, S query cells, footprints, metadata blocks of group
    medians, the R50 listing of the other inspected photographs. split_sha256 = sha256 over the bytes of views.parquet
    then captures_partition.parquet."""
    t0, gen, out = time.time(), store.gen, store.out
    check_readings(gen)
    check_halves_status()
    inv = store.verify('inventory')
    require(gen.smoke or (inv.get('extra') or {}).get('spot_check') == 'ran',
            'production partitions need an inventory whose identity spot-check ran')
    inputs_unchanged(store)
    store.require_space('out', (256 << 20) if gen.smoke else (6 << 30))
    with store.progress('partitions', total=6, unit='steps', dependency='inventory') as pg:
        cap = pq.read_table(out / 'captures.parquet')
        grp = pq.read_table(out / 'groups.parquet')
        ncap, ngroup = cap.num_rows, grp.num_rows
        ckey = _str(pa.concat_arrays(cap.column('capture_key').chunks))
        csup = _np(cap.column('capture_supported')).astype(bool)
        gid = _np(cap.column('group_id')).astype(np.int64)
        csrc = _np(cap.column('source_code')).astype(np.int64)
        cstrat = _np(cap.column('identity_stratum')).astype(np.int64)
        nviews = _np(cap.column('n_supported_views')).astype(np.int64)
        # ---- population (smoke: the hash-drawn supported captures)
        if gen.population_captures is None:
            pop = np.ones(ncap, bool)
        else:
            cand = np.flatnonzero(csup)
            h = _hash_strings('smoke-population', ckey.take(pa.array(cand)))
            pop = np.zeros(ncap, bool)
            pop[cand[np.lexsort((cand, h))[:gen.population_captures]]] = True
        gpop = np.bincount(gid, weights=pop, minlength=ngroup) > 0
        # ---- capture track (R08) and panel override (R58)
        gkey = _str(pa.concat_arrays(grp.column('group_key').chunks))
        Hg = _hash_strings('capture-track', gkey)
        track_hash = track_of(Hg)
        gpanel = _np(grp.column('panel')).astype(bool)
        gtrack = np.where(gpanel, FIT, track_hash).astype(np.int8)
        gtrack[~gpop] = -1
        ctrack = gtrack[gid].copy()
        ctrack[~pop] = -1
        require(bool(np.all(gtrack[gid][pop] == ctrack[pop])), 'every capture follows its group')
        _step(pg, 'tracks', t0, add=1)
        # ---- halves (R14, provisional: the dependence protocol is pending) from the group median's 10-km block
        med_e, med_n = _np(grp.column('median_e')).astype(np.float64), _np(grp.column('median_n')).astype(np.float64)
        okm = np.isfinite(med_e) & np.isfinite(med_n)
        blk = {}
        for L in BLOCK_KM:
            bx = np.where(okm, np.floor(med_e / (1000 * L)), -1).astype(np.int64)
            by = np.where(okm, np.floor(med_n / (1000 * L)), -1).astype(np.int64)
            blk[L] = (bx, by)
        bx, by = blk[10]
        fitg = (gtrack == FIT) & okm
        ghalf = np.full(ngroup, S.NO_HALF, np.int8)
        if fitg.any():
            ub = np.unique(np.stack([bx[fitg], by[fitg]], 1), axis=0)
            hb = np.array([ST.hkey('half', f'{x}_{y}') & 1 for x, y in ub], np.int8)
            ghalf[fitg] = hb[np.searchsorted(ub[:, 0] * (1 << 32) + ub[:, 1], bx[fitg] * (1 << 32) + by[fitg])]
        chalf = np.where(pop, ghalf[gid], S.NO_HALF).astype(np.int8)
        # ---- development sample (R09): supported fit captures by H('dev-sample', capture_key), ties by capture_key
        dcand = np.flatnonzero(pop & csup & (ctrack == FIT))
        hd = _hash_strings('dev-sample', ckey.take(pa.array(dcand)))
        dorder = dcand[np.lexsort((dcand, hd))]
        dev_rank = np.full(ncap, -1, np.int64)
        dev_rank[dorder] = np.arange(len(dorder))
        dev = (dev_rank >= 0) & (dev_rank < gen.dev_sample_captures)
        _step(pg, 'halves and development sample', t0, add=1)
        # ---- views: canonical supported rows of population captures, sorted by global_index
        rt = pq.read_table(out / 'rows.parquet', columns=['global_index', 'capture_id', 'row_role', 'support_status',
                                                          'usable_bits', 'n_usable'],
                           filters=[('row_role', '=', 0), ('support_status', '=', SUPPORTED)])
        vgi = _np(rt.column('global_index')).astype(np.int64)
        vcap = _np(rt.column('capture_id')).astype(np.int64)
        keepv = pop[vcap]
        vgi, vcap = vgi[keepv], vcap[keepv]
        vbits = _np(rt.column('usable_bits')).astype(np.uint64)[keepv]
        vn = _np(rt.column('n_usable')).astype(np.int8)[keepv]
        o = np.argsort(vgi, kind='stable')
        vgi, vcap, vbits, vn = vgi[o], vcap[o], vbits[o], vn[o]
        require(np.array_equal(np.bincount(vcap, minlength=ncap)[pop], nviews[pop]), 'views per capture != |V_p|')
        oc = np.lexsort((vgi, vcap))
        vin = np.empty(len(vgi), np.int64)
        st = np.flatnonzero(_runs(vcap[oc]))
        vin[oc] = np.arange(len(vgi)) - np.repeat(st, np.diff(np.append(st, len(vgi))))
        elig, s25, s50 = s_query_bits(vgi, vbits)
        vtrack = ctrack[vcap]
        cap_e, cap_n = _np(cap.column('capture_e')).astype(np.float64), _np(cap.column('capture_n')).astype(np.float64)
        devonly = _np(cap.column('panel')).astype(bool)
        view_cols = dict(global_index=vgi, capture_id=vcap, group_id=gid[vcap], capture_track=vtrack, n_usable=vn,
                         usable_bits=vbits, view_in_capture=vin.astype(np.int8),
                         n_views_capture=nviews[vcap].astype(np.int8),
                         s_eligible=elig, s25_query_bits=s25, s50_query_bits=s50, dev_sample=dev[vcap],
                         half=chalf[vcap], capture_e=cap_e[vcap], capture_n=cap_n[vcap],
                         source_code=csrc[vcap].astype(np.int8), identity_stratum=cstrat[vcap].astype(np.int8),
                         development_only=devonly[vcap])
        _step(pg, 'views and S query cells', t0, add=1)
        # ---- footprints: distinct usable-bit patterns of fit canonical views with n < 64 (fit-stream capture mass)
        fv = np.flatnonzero(vtrack == FIT)
        Pfit = len(np.unique(vcap[fv]))
        om_fit = 1.0 / (max(1, Pfit) * nviews[vcap[fv]])
        fp = fv[vn[fv] < 64]
        fom = om_fit[vn[fv] < 64]
        fdf = pd.DataFrame(dict(source_code=csrc[vcap[fp]].astype(np.int8), usable_bits=vbits[fp], n_cells=vn[fp],
                                capture_id=vcap[fp], fit_mass=fom))
        agg = fdf.groupby(['source_code', 'usable_bits'], sort=True).agg(
            n_cells=('n_cells', 'first'), n_views=('n_cells', 'size'), fit_mass=('fit_mass', 'sum')).reset_index()
        ncf = fdf.drop_duplicates(['source_code', 'usable_bits', 'capture_id']).groupby(
            ['source_code', 'usable_bits'], sort=True).size().to_numpy()
        agg['n_captures'] = ncf
        agg['cell_stratum'] = (band_of(agg['n_cells'].to_numpy()) - 1).astype(np.int8)
        ftab = pa.table(dict(usable_bits=pa.array(agg['usable_bits'].to_numpy(np.uint64), pa.uint64()),
                             n_cells=pa.array(agg['n_cells'].to_numpy(np.int8), pa.int8()),
                             cell_stratum=pa.array(agg['cell_stratum'].to_numpy(np.int8), pa.int8()),
                             source_code=pa.array(agg['source_code'].to_numpy(np.int8), pa.int8()),
                             n_views=pa.array(agg['n_views'].to_numpy(np.int64), pa.int64()),
                             n_captures=pa.array(agg['n_captures'].to_numpy(np.int64), pa.int64()),
                             fit_mass=pa.array(agg['fit_mass'].to_numpy(np.float64), pa.float64())))
        _step(pg, 'footprints', t0, add=1)
        # ---- R50: the other inspected photographs, listed with their capture, group and track (assignments unchanged)
        otab, osumm = list_other_panels(out, gid, ctrack, pop, gpanel)
        _step(pg, 'other panels', t0)
        # ---- ledgers
        cap = (cap.set_column(cap.schema.get_field_index('capture_track'), 'capture_track', pa.array(ctrack, pa.int8()))
               .set_column(cap.schema.get_field_index('dev_sample_rank'), 'dev_sample_rank', pa.array(dev_rank, pa.int64()))
               .set_column(cap.schema.get_field_index('half'), 'half', pa.array(chalf, pa.int8()))
               .set_column(cap.schema.get_field_index('development_only'), 'development_only',
                           pa.array(devonly, pa.bool_()))
               .append_column('population', pa.array(pop, pa.bool_()))
               .append_column('dev_sample', pa.array(dev, pa.bool_()))
               .append_column('track_hash', pa.array(np.where(pop, track_hash[gid], -1).astype(np.int8), pa.int8())))
        u_track = Hg.astype(np.float64) / 2.0 ** 64
        grp = (grp.set_column(grp.schema.get_field_index('capture_track'), 'capture_track', pa.array(gtrack, pa.int8()))
               .set_column(grp.schema.get_field_index('u_track'), 'u_track', pa.array(u_track, pa.float64()))
               .set_column(grp.schema.get_field_index('half'), 'half', pa.array(ghalf, pa.int8()))
               .append_column('track_hash', pa.array(track_hash, pa.int8()))
               .append_column('development_only', pa.array(gpanel & gpop, pa.bool_()))
               .append_column('population', pa.array(gpop, pa.bool_())))
        for L in BLOCK_KM:
            grp = (grp.append_column(f'block{L}_x', pa.array(blk[L][0].astype(np.int32), pa.int32()))
                   .append_column(f'block{L}_y', pa.array(blk[L][1].astype(np.int32), pa.int32())))
        p_views = _write_parquet(out / 'views.parquet', _table(view_cols, S.VIEW_COLUMNS))
        p_caps = _write_parquet(out / 'captures_partition.parquet', cap)
        p_grps = _write_parquet(out / 'groups_partition.parquet', grp)
        p_fp = _write_parquet(out / 'footprints.parquet', ftab)
        p_op = _write_parquet(out / 'other_panels.parquet', otab)
        h = hashlib.sha256()
        for p in (p_views, p_caps):
            with open(p, 'rb') as f:
                for b in iter(lambda: f.read(8 << 20), b''):
                    h.update(b)
        split = h.hexdigest()
        # ---- summary
        summ = partitions_summary(gen, pop, csup, ctrack, track_hash[gid], gpanel, gpop, gtrack, track_hash, gid, csrc,
                                  cstrat, nviews, chalf, ghalf, dev_rank, dev, vcap, vtrack, vn, elig, s25, s50,
                                  blk[10], ftab)
        summ.update(other_panels=osumm, split_sha256=split, elapsed_s=time.time() - t0, memory=ST.rss_gb())
        ST.atomic_json(out / 'partitions_summary.json', summ)
        _step(pg, 'written', t0, add=2)
        counts = dict(population_captures=int(pop.sum()), views=int(len(vgi)), groups=int(gpop.sum()),
                      fit_captures=int((ctrack == FIT).sum()), dev_sample=int(dev.sum()), s_eligible=int(elig.sum()),
                      footprints=int(ftab.num_rows), other_panel_photographs=int(otab.num_rows),
                      peak_rss_gb=ST.rss_gb()['peak'])
        store.write_receipt('partitions', [p_caps, p_grps, p_views, out / 'partitions_summary.json', p_fp, p_op],
                            counts=counts, split_sha256=split, started=t0,
                            extra=dict(halves_status=C.READINGS['R14_halves']['status'],
                                       geographic_track='pending (config.PENDING geographic_holdout_dependence)'))
    log('partitions', f'done: {counts}')
    return summ


def partitions_summary(gen, pop, csup, ctrack, chash, gpanel, gpop, gtrack, ghash, gid, csrc, cstrat, nviews, chalf,
                       ghalf, dev_rank, dev, vcap, vtrack, vn, elig, s25, s50, blk10, ftab):
    """Realised shares by captures, supported captures, views, source, stratum and view support band; the panel
    override's departure from the hashed shares; development-sample composition; S-task eligibility and the mass with no
    task; halves mass split; footprint counts."""
    T = S.CAPTURE_TRACK
    ps = pop & csup
    P = max(1, int(ps.sum()))

    def shares(tr, mask, w=None):
        c = np.bincount(tr[mask].astype(np.int64), weights=None if w is None else w[mask], minlength=len(T))[:len(T)]
        tot = c.sum()
        return {t: dict(count=float(c[i]) if w is not None else int(c[i]), share=float(c[i] / tot) if tot else None)
                for i, t in enumerate(T)}

    vb = band_of(vn)
    om_all = 1.0 / (P * nviews[vcap])
    no_task_cap = np.bincount(vcap, weights=elig, minlength=len(pop)) == 0
    elig_share_cap = np.bincount(vcap, weights=elig, minlength=len(pop)) / np.maximum(1, nviews)
    out = dict(
        generation=gen.name, smoke=gen.smoke,
        population=dict(captures=int(pop.sum()), supported=int(ps.sum()), groups=int(gpop.sum()),
                        rule='all captures' if gen.population_captures is None else
                        f'{gen.population_captures} supported captures with the smallest H("smoke-population", '
                        'capture_key) among the restricted rows'),
        thresholds_uint64=[int(x) for x in track_thresholds()],
        tracks=dict(captures=shares(ctrack, pop), supported_captures=shares(ctrack, ps), groups=shares(gtrack, gpop),
                    views=shares(vtrack, np.ones(len(vtrack), bool)),
                    views_capture_mass=shares(vtrack, np.ones(len(vtrack), bool), om_all),
                    by_source={s: shares(ctrack, ps & (csrc == i)) for i, s in enumerate(S.SOURCES)},
                    by_stratum={s: shares(ctrack, ps & (cstrat == i)) for i, s in enumerate(S.STRATA)},
                    views_by_support_band={BANDS[b][0]: shares(vtrack, vb == b) for b in range(1, len(BANDS))}),
        panel_override=dict(panel_groups=int((gpanel & gpop).sum()), panel_captures=int((gpanel[gid] & pop).sum()),
                            hashed_shares_captures=shares(chash, pop), hashed_shares_supported=shares(chash, ps),
                            moved_groups_from={t: int(((ghash == i) & gpanel & gpop).sum()) for i, t in enumerate(T)},
                            moved_captures_from={t: int(((chash == i) & gpanel[gid] & pop).sum()) for i, t in enumerate(T)},
                            fit_share_departure_supported=float(((ctrack == FIT) & ps).sum() / P
                                                                - ((chash == FIT) & ps).sum() / P)),
        dev_sample=dict(requested=int(gen.dev_sample_captures), size=int(dev.sum()),
                        ranked_supported_fit=int((dev_rank >= 0).sum()),
                        by_source=_by_source(csrc, dev), by_stratum={s: int((dev & (cstrat == i)).sum())
                                                                     for i, s in enumerate(S.STRATA)},
                        panel_captures=int((dev & gpanel[gid]).sum()),
                        views=int(dev[vcap].sum()), views_by_band={BANDS[b][0]: int((dev[vcap] & (vb == b)).sum())
                                                                    for b in range(1, len(BANDS))},
                        nested='prefixes of one hash order: the sample of size k is contained in the sample of size k+1'),
        s_task=dict(rule=C.READINGS['R10_S_task']['value'], eligible_views=int(elig.sum()),
                    one_cell_views=int((vn == 1).sum()),
                    eligible_views_by_track={t: int((elig & (vtrack == i)).sum()) for i, t in enumerate(T)},
                    query_cells_s25=int(popcount(s25).astype(np.int64).sum()),
                    query_cells_s50=int(popcount(s50).astype(np.int64).sum()),
                    captures_without_task=int((no_task_cap & ps).sum()),
                    capture_mass_without_task=float((no_task_cap & ps).sum() / P),
                    view_mass_without_task=float(om_all[~elig].sum()),
                    within_capture_view_mass_without_task=float(((1 - elig_share_cap) * ps)[ps & ~no_task_cap].sum() / P),
                    by_track={t: dict(captures_without_task=int((no_task_cap & ps & (ctrack == i)).sum()),
                                      capture_share_without_task=float((no_task_cap & ps & (ctrack == i)).sum()
                                                                       / max(1, (ps & (ctrack == i)).sum())))
                              for i, t in enumerate(T)}),
        halves=dict(status=C.READINGS['R14_halves']['status'], rule=C.READINGS['R14_halves']['value'],
                    groups={h: int(((ghalf == h) & (gtrack == FIT)).sum()) for h in (0, 1)},
                    captures={h: int(((chalf == h) & ps).sum()) for h in (0, 1)},
                    capture_share={h: float(((chalf == h) & ps).sum() / max(1, ((ctrack == FIT) & ps).sum()))
                                   for h in (0, 1)},
                    views={h: int((chalf[vcap] == h).sum()) for h in (0, 1)},
                    blocks={h: int(len(np.unique(np.stack([blk10[0][(ghalf == h)], blk10[1][(ghalf == h)]], 1), axis=0)))
                            for h in (0, 1)},
                    fit_groups_without_half=int(((gtrack == FIT) & (ghalf == S.NO_HALF)).sum())),
        footprints=dict(distinct=int(ftab.num_rows), note='per (source, usable bits); fit canonical views with n < 64'),
        pending=dict(geographic_track='not created: waits for config.PENDING geographic_holdout_dependence',
                     block_scheme='not created; group-median blocks at 5/10/20 km stored as metadata only'))
    fs = ftab.to_pandas()
    out['footprints']['by_source_and_stratum'] = {
        S.SOURCES[s]: {FOOTPRINT_STRATA[k][0]: dict(footprints=int(len(d)), views=int(d['n_views'].sum()),
                                                    fit_mass=float(d['fit_mass'].sum()))
                       for k, d in g.groupby('cell_stratum')} for s, g in fs.groupby('source_code')}
    out['footprints']['distinct_bit_patterns'] = int(fs['usable_bits'].nunique()) if len(fs) else 0
    return out

# ------------------------------------------------------------------------------------------------------------ readers
def guard_test_rows(store, stream, stage, block):
    """Access rule for the streams that hold capture-track test rows ('test', and 'all', which contains every one of
    them). Contract, Verification: "only `final_test` and the later confirmation blocks may open test rows, each once,
    after the claims freeze"; R16/R42: "confirmation blocks under the claims-freeze hash, each read once"; INTERFACES:
    "The test partition is returned only through `store.assert_partition_access`." So: an explicit stage at or after
    final_test in store.STAGES; store.assert_partition_access with an opened confirmation block ('test': the caller's
    block; 'all': capture_track_test, the block of every capture-track test row, plus the caller's block if given); and
    each block opened under the claims freeze that the verified production_fit receipt carries now."""
    require(stage is not None, f'load_views({stream!r}): test rows need an explicit stage')
    first = ST.STAGES.index('final_test')
    require(stage in ST.STAGES and ST.STAGES.index(stage) >= first,
            f'{stage} may not read test rows: only final_test and the later stages, after the claims freeze')
    blocks = [block] if stream == 'test' else sorted({'capture_track_test'} | ({block} if block else set()))
    for b in blocks:
        ST.assert_partition_access('test', stage, store=store, block=b)
    freeze = ((store.verify('production_fit').get('extra')) or {}).get('claims_freeze_sha256')
    require(bool(freeze), 'test rows are closed until the claims freeze (end of production_fit)')
    for b in blocks:
        m = json.loads((store.test_read / f'{b}.json').read_text())
        require(m.get('claims_freeze_sha256') == freeze,
                f'confirmation block {b} was opened under another claims freeze ({str(m.get("claims_freeze_sha256"))[:12]})')
    return blocks


def load_views(store, stream, stage=None, block=None, columns=None, verify=True):
    """Canonical supported views of one stream with omega_i = 1/(P |V_p|) for that stream (spec §3 operator C; INTERFACES
    'Streams and weights'): P = captures of the stream, |V_p| = n_views_capture (a stream holds whole captures), so
    sum(omega) = 1. Streams: fit, fitA / fitB (fit halves 0 / 1; R14 provisional), dev (development sample, R09),
    selection, calibration, test, all. 'test' and 'all' (which holds every test row) pass guard_test_rows: an explicit
    stage at or after final_test and opened confirmation blocks under the current claims freeze (R16, R42). With verify
    (the default) the partitions receipt, its bindings and the recorded input identities are checked first."""
    require(stream in STREAMS, f'unknown stream {stream}; streams: {STREAMS}')
    require(C.CONTRACT['population_weight']['value'] == IMPLEMENTED_CONTRACT['population_weight'],
            'population_weight changed in config.CONTRACT: load_views implements equal capture mass')
    if verify:
        store.verify('partitions')
        inputs_unchanged(store)
    if stream in TEST_BEARING:
        guard_test_rows(store, stream, stage, block)
    filt = {'fit': [('capture_track', '=', FIT)], 'fitA': [('capture_track', '=', FIT), ('half', '=', 0)],
            'fitB': [('capture_track', '=', FIT), ('half', '=', 1)], 'dev': [('dev_sample', '=', True)],
            'selection': [('capture_track', '=', SEL)], 'calibration': [('capture_track', '=', CAL)],
            'test': [('capture_track', '=', TEST)], 'all': None}[stream]
    cols = None if columns is None else sorted(set(columns) | {'global_index', 'capture_id', 'n_views_capture'})
    df = pq.read_table(store.out / 'views.parquet', columns=cols, filters=filt).to_pandas()
    if len(df):
        cnt = np.bincount(df['capture_id'].to_numpy(np.int64))
        require(np.array_equal(cnt[df['capture_id'].to_numpy(np.int64)], df['n_views_capture'].to_numpy(np.int64)),
                f'stream {stream} must hold whole captures')
    P = int(df['capture_id'].nunique()) if len(df) else 0
    df['omega'] = 1.0 / (P * df['n_views_capture'].to_numpy(np.float64)) if P else np.zeros(0)
    return df.sort_values('global_index', kind='stable').reset_index(drop=True)
