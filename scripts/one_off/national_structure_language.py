#!/usr/bin/env python3
"""Bounded, descriptive caption evidence for frozen national reference captures.

Only association-eligible measured terms from the immutable language snapshots are
read. The language test track (3) remains unopened. Discovery selects displayed
terms; the spatial check split is reported using those same terms without selection.
This does not produce names, p-values, or semantic validation.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import hashlib
import json
import os
from pathlib import Path
from typing import Iterable

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy import sparse


LANGUAGE_DIR = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007/release/language/9cccd25cb955-200ad3de7422f5a0-vocab50-newton')
DEFAULT_INDEX = LANGUAGE_DIR / 'caption_index.parquet'
DEFAULT_INVENTORY = LANGUAGE_DIR / 'inventory.json'
SCHEMA = 'national-structure-caption-bank-v1'
MIN_DISCOVERY_JOINT_SUPPORT = 5
INDEX_COLUMNS = ['capture_id', 'group_id', 'source_code', 'association_eligible',
                 'capture_track', 'image_uid', 'model', 'lang', 'cache', 'global_index']


def _sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(4 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _sha_json(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def _ids(values: Iterable[int]) -> np.ndarray:
    raw = np.asarray(list(values))
    if raw.ndim != 1 or raw.dtype.kind not in 'iu' or raw.dtype.kind == 'b':
        raise ValueError('bank_ids must be a one-dimensional sequence of integer capture IDs')
    result = raw.astype(np.int64)
    if len(np.unique(result)) != len(result):
        raise ValueError('bank_ids contain duplicate captures')
    return result


def _aligned(values, n: int, name: str) -> np.ndarray | None:
    if values is None:
        return None
    a = np.asarray(values)
    if a.shape != (n,) or a.dtype.kind not in 'iu':
        raise ValueError(f'{name} must be an aligned integer array')
    return a.astype(np.int64)


def _matrix(rows, cols, shape) -> sparse.csr_matrix:
    matrix = sparse.coo_matrix((np.ones(len(rows), np.uint8), (rows, cols)),
                               shape=shape).tocsr()
    matrix.data[:] = 1
    matrix.sort_indices()
    return matrix


def _read_index(index_path: Path, bank_ids: np.ndarray, allowed: set[str]):
    """Filter Arrow batches before creating Python rows; never materialize the full index."""
    import pandas as pd

    wanted = pa.array(bank_ids)
    frames = []
    parquet = pq.ParquetFile(index_path)
    missing = set(INDEX_COLUMNS) - set(parquet.schema_arrow.names)
    if missing:
        raise ValueError(f'Frozen caption index lacks {sorted(missing)}')
    for batch in parquet.iter_batches(batch_size=32768, columns=INDEX_COLUMNS):
        mask = pc.and_(pc.is_in(batch.column('capture_id'), value_set=wanted),
                       pc.and_(batch.column('association_eligible'),
                               pc.not_equal(batch.column('capture_track'), 3)))
        selected = pa.Table.from_batches([batch]).filter(mask)
        if selected.num_rows:
            frames.append(selected.to_pandas())
    if not frames:
        return pd.DataFrame(columns=INDEX_COLUMNS)
    index = pd.concat(frames, ignore_index=True)
    if index[INDEX_COLUMNS].isna().any().any():
        raise ValueError('Selected caption identities contain null metadata')
    index['cache'] = index.cache.map(lambda p: str(Path(p).resolve()))
    if not set(index.cache).issubset(allowed):
        raise ValueError('Caption index refers to a snapshot outside the frozen inventory')
    if (index.capture_track == 3).any() or not index.association_eligible.all():
        raise AssertionError('Language test or ineligible caption passed the filter')
    return index


def _snapshot_rows(path: Path, image_uids: list[str]):
    """Request only bank-linked UID terms, as the frozen language reader does."""
    parquet = pq.ParquetFile(path)
    needed = {'image_uid', 'model', 'terms'}
    if not needed.issubset(parquet.schema_arrow.names):
        raise ValueError(f'Frozen caption snapshot lacks {sorted(needed)}: {path}')
    table = pq.read_table(path, columns=['image_uid', 'model', 'terms'],
                          filters=[('image_uid', 'in', image_uids)], use_threads=False)
    return table.to_pandas().drop_duplicates(['image_uid', 'model'], keep='last')


def _write_npz(path: Path, values: dict):
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temporary.open('wb') as handle:
        np.savez_compressed(handle, **values)
        handle.flush(); os.fsync(handle.fileno())
    temporary.replace(path)


def _write_json(path: Path, value: dict):
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temporary.open('w') as handle:
        json.dump(value, handle, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        handle.write('\n'); handle.flush(); os.fsync(handle.fileno())
    temporary.replace(path)


@dataclass
class CaptionBank:
    """Capture-aligned sparse incidence and measured-term provenance."""

    ids: np.ndarray
    terms: tuple[str, ...]
    models: tuple[str, ...]
    presence: sparse.csr_matrix          # capture x verbatim term, deduplicated across models
    model_presence: sparse.csr_matrix    # capture x caption model
    term_model: sparse.csr_matrix        # capture x (term * model_count + model)
    record_counts: np.ndarray
    view_counts: np.ndarray
    group_ids: np.ndarray
    source_codes: np.ndarray
    provenance: dict
    cache_path: Path

    @property
    def captioned(self) -> np.ndarray:
        return self.record_counts > 0

    @cached_property
    def presence_csc(self) -> sparse.csc_matrix:
        """One sparse column index shared by all candidate summaries."""
        return self.presence.tocsc()

    @cached_property
    def model_presence_csc(self) -> sparse.csc_matrix:
        return self.model_presence.tocsc()

    @cached_property
    def term_model_csc(self) -> sparse.csc_matrix:
        return self.term_model.tocsc()


def _load_bank(npz_path: Path, meta_path: Path, binding: dict) -> CaptionBank:
    metadata = json.loads(meta_path.read_text())
    if metadata.get('schema') != SCHEMA or metadata.get('binding') != binding:
        raise ValueError('Caption bank cache binding changed')
    if _sha_file(npz_path) != metadata['npz_sha256']:
        raise ValueError('Caption bank cache bytes changed')
    with np.load(npz_path, allow_pickle=False) as data:
        n, v, m = len(data['ids']), len(metadata['terms']), len(metadata['models'])
        def csr(name, shape):
            return sparse.csr_matrix((data[name+'_data'], data[name+'_indices'],
                                      data[name+'_indptr']), shape=shape)
        return CaptionBank(data['ids'], tuple(metadata['terms']), tuple(metadata['models']),
            csr('presence', (n, v)), csr('model_presence', (n, m)),
            csr('term_model', (n, v*m)), data['record_counts'], data['view_counts'],
            data['group_ids'], data['source_codes'], metadata['provenance'], npz_path)


def prepare_caption_bank(bank_ids: Iterable[int], output_dir: str | Path, *,
                         group_ids=None, source_codes=None,
                         index_path: str | Path = DEFAULT_INDEX,
                         inventory_path: str | Path = DEFAULT_INVENTORY) -> CaptionBank:
    """Cache eligible frozen caption terms for exactly the provided reference bank.

    `bank_ids` order is the order of all later masks. Optional group/source arrays
    must be aligned to that order; otherwise known values come from captioned rows
    in the frozen index, and uncaptioned values remain -1. The language test track
    is never read. A cache hit does not rescan caption snapshots.
    """
    ids = _ids(bank_ids)
    groups = _aligned(group_ids, len(ids), 'group_ids')
    sources = _aligned(source_codes, len(ids), 'source_codes')
    index_path, inventory_path = Path(index_path).resolve(), Path(inventory_path).resolve()
    inventory = json.loads(inventory_path.read_text())
    stores = inventory.get('stores', [])
    if not stores or not all('snapshot' in s and 'sha256' in s for s in stores):
        raise ValueError('Frozen language inventory is incomplete')
    snapshots = {str(Path(s['snapshot']).resolve()): s['sha256'] for s in stores}
    if len(snapshots) != len(stores):
        raise ValueError('Duplicate frozen caption snapshot in inventory')
    binding = dict(schema=SCHEMA, bank_ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
        bank_count=len(ids), group_ids_sha256=None if groups is None else hashlib.sha256(groups.tobytes()).hexdigest(),
        source_codes_sha256=None if sources is None else hashlib.sha256(sources.tobytes()).hexdigest(),
        index_path=str(index_path), index_sha256=_sha_file(index_path),
        inventory_path=str(inventory_path), inventory_sha256=_sha_file(inventory_path),
        adapter_sha256=_sha_file(Path(__file__)), language_test_track='unread (capture_track=3)')
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    key = _sha_json(binding)[:24]
    npz_path, meta_path = output/f'caption_bank_{key}.npz', output/f'caption_bank_{key}.json'
    if npz_path.exists() and meta_path.exists():
        result = _load_bank(npz_path, meta_path, binding)
        if not np.array_equal(result.ids, ids):
            raise ValueError('Caption bank identities changed')
        return result

    # The frozen inventory carries the original content hashes. Do not scan
    # whole snapshot bytes here: the sealed language-test term rows stay unread.
    for path, expected in snapshots.items():
        if Path(path).stem != expected or not Path(path).is_file():
            raise ValueError(f'Frozen caption snapshot identity is invalid: {path}')
    index = _read_index(index_path, ids, set(snapshots))
    id_to_row = {int(cid): i for i, cid in enumerate(ids)}
    if groups is None: groups = np.full(len(ids), -1, np.int64)
    if sources is None: sources = np.full(len(ids), -1, np.int64)
    records = []
    if len(index):
        for cache, subset in index.groupby('cache', sort=True):
            terms = _snapshot_rows(Path(cache), subset.image_uid.astype(str).unique().tolist())
            if len(terms):
                found = subset.merge(terms, on=['image_uid', 'model'], how='inner',
                                     validate='many_to_one')
                records.append(found)
    if records:
        import pandas as pd
        matched = pd.concat(records, ignore_index=True)
    else:
        matched = index.iloc[:0].copy()
        matched['terms'] = []

    record_counts = np.zeros(len(ids), np.int32)
    views = [set() for _ in ids]
    capture_terms = [set() for _ in ids]
    capture_models = [set() for _ in ids]
    capture_term_models = [set() for _ in ids]
    term_languages: dict[str, set[str]] = {}
    for row in matched.itertuples(index=False):
        i = id_to_row[int(row.capture_id)]
        group, source = int(row.group_id), int(row.source_code)
        if groups[i] not in (-1, group) or sources[i] not in (-1, source):
            raise ValueError('Frozen caption group/source disagrees with bank metadata')
        groups[i], sources[i] = group, source
        record_counts[i] += 1
        views[i].add(int(row.global_index))
        model = str(row.model)
        capture_models[i].add(model)
        if row.terms is None:
            continue
        for term in set(row.terms):
            if not isinstance(term, str) or not term:
                continue
            capture_terms[i].add(term)
            capture_term_models[i].add((term, model))
            term_languages.setdefault(term, set()).add(str(row.lang))
    vocab = tuple(sorted(term_languages))
    models = tuple(sorted({m for row in capture_models for m in row}))
    term_index = {term: j for j, term in enumerate(vocab)}
    model_index = {model: j for j, model in enumerate(models)}
    rows, cols = [], []
    mr, mc = [], []
    tr, tc = [], []
    for i in range(len(ids)):
        for term in capture_terms[i]:
            rows.append(i); cols.append(term_index[term])
        for model in capture_models[i]:
            mr.append(i); mc.append(model_index[model])
        for term, model in capture_term_models[i]:
            tr.append(i); tc.append(term_index[term]*len(models)+model_index[model])
    presence = _matrix(rows, cols, (len(ids), len(vocab)))
    model_presence = _matrix(mr, mc, (len(ids), len(models)))
    term_model = _matrix(tr, tc, (len(ids), len(vocab)*len(models)))
    arrays = dict(ids=ids, record_counts=record_counts,
                  view_counts=np.array([len(v) for v in views], np.int16),
                  group_ids=groups, source_codes=sources)
    for name, matrix in [('presence', presence), ('model_presence', model_presence),
                         ('term_model', term_model)]:
        arrays.update({name+'_data': matrix.data, name+'_indices': matrix.indices,
                       name+'_indptr': matrix.indptr})
    _write_npz(npz_path, arrays)
    provenance = dict(binding=binding, inventory_declared_snapshot_sha256=snapshots,
        association_rule='caption footprint lies wholly within retained model-crop cells',
        language_test='capture_track=3 excluded before any term snapshot reads',
        matched_caption_records=int(record_counts.sum()), captioned_bank_captures=int((record_counts>0).sum()),
        vocabulary_terms=len(vocab), caption_models=list(models),
        meaning='Verbatim measured caption terms on a nonrandom captioned subset; descriptive only, not validated names or national prevalence.')
    _write_json(meta_path, dict(schema=SCHEMA, binding=binding, provenance=provenance,
        terms=list(vocab), term_languages={t: sorted(term_languages[t]) for t in vocab},
        models=list(models), npz_sha256=_sha_file(npz_path)))
    return CaptionBank(ids, vocab, models, presence, model_presence, term_model,
        record_counts, arrays['view_counts'], groups, sources, provenance, npz_path)


def _mask(selection, ids: np.ndarray, name: str) -> np.ndarray:
    a = np.asarray(selection)
    if a.ndim != 1:
        raise ValueError(f'{name} must be one-dimensional')
    if len(a) == 0:
        return np.zeros(len(ids), bool)
    if a.dtype.kind == 'b':
        if len(a) != len(ids):
            raise ValueError(f'{name} mask is not aligned with the caption bank')
        return a.astype(bool)
    if a.dtype.kind not in 'iu':
        raise ValueError(f'{name} must contain capture IDs or boolean mask values')
    if len(a) and not np.isin(a, ids).all():
        raise ValueError(f'{name} includes captures outside the reference bank')
    return np.isin(ids, a)


def _split(split, n: int) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(split)
    if a.shape != (n,):
        raise ValueError('split must be aligned with the caption bank')
    if a.dtype.kind in 'iu':
        valid = np.isin(a, [0, 1, 2])
        if not valid.all():
            raise ValueError('Numeric split values must be 0=discovery, 1=check, 2=excluded')
        return a == 0, a == 1
    if not np.isin(a, ['discovery', 'check', 'excluded']).all():
        raise ValueError('split labels must be discovery, check, or excluded')
    return a == 'discovery', a == 'check'


def _groups(values: np.ndarray) -> dict:
    known = values[values >= 0]
    return dict(known_distinct_groups=int(np.unique(known).size),
                unknown_group_captures=int((values < 0).sum()))


def _column_rows(matrix: sparse.csc_matrix, column: int) -> np.ndarray:
    """Zero-copy row-index view; never densify a full-bank term column."""
    return matrix.indices[matrix.indptr[column]:matrix.indptr[column + 1]]


@dataclass
class _Selection:
    captioned_mask: np.ndarray
    captioned_rows: np.ndarray
    source_denominators: dict[int, int]
    model_denominators: tuple[int, ...]
    coverage: dict


def _selection(bank: CaptionBank, selected: np.ndarray) -> _Selection:
    selected_rows = np.flatnonzero(selected)
    captioned_rows = selected_rows[bank.record_counts[selected_rows] > 0]
    captioned_mask = np.zeros(len(bank.ids), bool)
    captioned_mask[captioned_rows] = True
    source_counts = {int(code): int(count) for code, count in
                     zip(*np.unique(bank.source_codes[selected_rows], return_counts=True))}
    source_denominators = {int(code): int(count) for code, count in
                           zip(*np.unique(bank.source_codes[captioned_rows], return_counts=True))}
    sources = [dict(source_code=code, captures=count,
                    captioned_captures=source_denominators.get(code, 0))
               for code, count in sorted(source_counts.items())]
    model_denominators = tuple(int(np.count_nonzero(captioned_mask[
        _column_rows(bank.model_presence_csc, j)])) for j in range(len(bank.models)))
    models = [dict(model=model, captioned_captures=model_denominators[j])
              for j, model in enumerate(bank.models)]
    coverage = dict(captures=len(selected_rows), captioned_captures=len(captioned_rows),
        caption_records=int(bank.record_counts[captioned_rows].sum()),
        captioned_views=int(bank.view_counts[captioned_rows].sum()),
        groups=_groups(bank.group_ids[selected_rows]),
        captioned_groups=_groups(bank.group_ids[captioned_rows]),
        sources=sources, caption_models=models)
    return _Selection(captioned_mask, captioned_rows, source_denominators,
                      model_denominators, coverage)


def _term_evidence(bank: CaptionBank, term_index: int, selection: _Selection) -> dict:
    term_rows = _column_rows(bank.presence_csc, term_index)
    found_rows = term_rows[selection.captioned_mask[term_rows]]
    found_sources = {int(code): int(count) for code, count in
                     zip(*np.unique(bank.source_codes[found_rows], return_counts=True))}
    by_source = [dict(source_code=code, captures_with_term=found_sources.get(code, 0),
                      captioned_captures=denominator)
                 for code, denominator in sorted(selection.source_denominators.items())]
    by_model = []
    for j, model in enumerate(bank.models):
        model_term_rows = _column_rows(bank.term_model_csc, term_index*len(bank.models)+j)
        by_model.append(dict(model=model,
            captures_with_term=int(np.count_nonzero(selection.captioned_mask[model_term_rows])),
            captioned_captures=selection.model_denominators[j]))
    return dict(captures_with_term=len(found_rows), captioned_captures=len(selection.captioned_rows),
        groups_with_term=_groups(bank.group_ids[found_rows]), by_source=by_source,
        by_caption_model=by_model)


def summarize_candidate(caption_bank: CaptionBank, joint, a_only, b_only, split, *,
                        top: int = 10) -> dict:
    """Select descriptive terms on discovery and show their frozen check counts.

    `joint`, `a_only`, `b_only` may each be an aligned boolean mask or capture-ID
    collection. `split` is aligned 0/1/2 or discovery/check/excluded. Terms are
    ordered by Jeffreys-smoothed log odds of capture-level presence in joint vs
    union(A-only,B-only), provided >=5 discovery joint captures contain the term.
    No candidate-specific p-value, corrected inference, or label is implied.
    """
    bank = caption_bank
    if isinstance(top, bool) or not isinstance(top, int) or not 1 <= top <= 50:
        raise ValueError('top must be an integer between 1 and 50')
    masks = {name: _mask(value, bank.ids, name) for name, value in
             [('joint', joint), ('a_only', a_only), ('b_only', b_only)]}
    if np.any((masks['joint'].astype(np.uint8) + masks['a_only'] + masks['b_only']) > 1):
        raise ValueError('Joint and exclusive control roles must be disjoint')
    masks['controls'] = masks['a_only'] | masks['b_only']
    discovery, check = _split(split, len(bank.ids))
    selections = {label: {role: part & mask for role, mask in masks.items()}
                  for label, part in [('discovery', discovery), ('check', check)]}
    profiles = {label: {role: _selection(bank, chosen) for role, chosen in roles.items()}
                for label, roles in selections.items()}
    coverage = {label: {role: profile.coverage for role, profile in roles.items()}
                for label, roles in profiles.items()}
    j = profiles['discovery']['joint'].captioned_rows
    c = profiles['discovery']['controls'].captioned_rows
    n_j, n_c = len(j), len(c)
    result = dict(schema='national-structure-caption-summary-v1',
        coverage=coverage, terms=[], minimum_discovery_joint_capture_support=MIN_DISCOVERY_JOINT_SUPPORT,
        ranking='Jeffreys-smoothed log odds of capture-level term presence: joint minus union(A-only,B-only), discovery only; positive and >=5 joint-capture support',
        provenance=bank.provenance,
        meaning='Verbatim caption terms describe only eligible captioned bank captures. Check counts are descriptive transfer, not sealed confirmation, national prevalence, or validated landscape names.')
    if n_j == 0 or n_c == 0:
        result['status'] = 'insufficient_joint_captioned' if n_j == 0 else 'insufficient_control_captioned'
        return result
    y_j = np.asarray(bank.presence[j].sum(axis=0)).ravel().astype(np.int64)
    y_c = np.asarray(bank.presence[c].sum(axis=0)).ravel().astype(np.int64)
    log_odds = (np.log((y_j + .5)/(n_j - y_j + .5))
                - np.log((y_c + .5)/(n_c - y_c + .5)))
    eligible = np.flatnonzero((y_j >= MIN_DISCOVERY_JOINT_SUPPORT) & (log_odds > 0))
    ordered = sorted(eligible, key=lambda k: (-float(log_odds[k]), -int(y_j[k]), bank.terms[k]))[:top]
    for k in ordered:
        term = dict(term=bank.terms[k],
            discovery_smoothed_log_odds_vs_union_controls=float(log_odds[k]),
            support={label: {role: _term_evidence(bank, k, profile)
                             for role, profile in roles.items()}
                     for label, roles in profiles.items()})
        result['terms'].append(term)
    result['status'] = 'ok' if ordered else 'no_term_reaches_support_and_enrichment'
    return result
