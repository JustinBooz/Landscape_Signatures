"""One bounded national A depth retry using the frozen first-pass exact truth.

This driver never calls exact_full_reference. The original qualification remains
at its versioned path; a completed retry is promoted only after all 576 records
and four recall gates have been assembled.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np

try:
    from . import national_a_retrieval as r
except ImportError:
    import national_a_retrieval as r


FIRST = (256, 1024, 4096)
FIRST_NAME = 'qualification_depths_256_1024_4096.json'
SOURCE_SHA = 'a68a47f8609d3f1809d8636899c7688ad3681ad07ea0f9c717219e11e56ac563'
CHANNELS = ('local', 'context500')


def depths_checked(values) -> tuple[int, int, int]:
    values = tuple(values)
    if len(values) != 3 or any(type(x) is not int or not 1 <= x <= 16384 for x in values) or \
            tuple(sorted(values)) != values or any(a >= b for a, b in zip(values, values[1:])) or \
            any(new < old for new, old in zip(values, FIRST)) or values == FIRST:
        raise ValueError('One explicit, increasing global depth escalation is required')
    return values


def expected_keys(data, panel_rows: np.ndarray) -> set[tuple[str, int, str]]:
    if len(panel_rows) != 96 or not np.all(data.support[panel_rows]):
        raise ValueError('Original 96-query supported panel differs')
    return {(channel, int(data.ids[row]), family)
            for channel in CHANNELS for row in panel_rows for family in r.FAMILIES}


def ids_to_rows(data, ids: list[int], query: int, channel: str, family: int) -> np.ndarray:
    if not isinstance(ids, list) or any(type(x) is not int for x in ids) or len(ids) > r.K or \
            len(set(ids)) != len(ids):
        raise ValueError('Frozen exact IDs are malformed or duplicated')
    given = np.asarray(ids, np.int64)
    pos = np.searchsorted(data.ids, given)
    if np.any(pos >= data.n) or not np.array_equal(data.ids[pos], given):
        raise ValueError('Frozen exact ID absent from anchor roster')
    if np.any(data.family[pos] != family) or \
            (channel == 'context500' and not np.all(data.support[pos])) or \
            not np.all(r.eligible(data, query, pos)):
        raise ValueError('Frozen exact ID fails provider/support/group/geographic gate')
    return pos


def validated_truth(data, panel: dict, panel_rows: np.ndarray, first: dict) -> dict:
    """Validate one immutable 576-record truth table using metadata only."""
    keys = expected_keys(data, panel_rows)
    if first.get('schema') != 'national_a_recall/1' or \
            first.get('binding_sha256') != data.binding_sha or \
            first.get('panel_ids_sha256') != panel['panel_ids_sha256'] or \
            first.get('depths') != list(FIRST) or \
            len(first.get('records', [])) != 576 or \
            set(first.get('gates', {})) != {f'{ch}_{kind}' for ch in CHANNELS for kind in ('raw', 'diversity')}:
        raise ValueError('First-pass qualification schema/binding/record count differs')
    refs = {(ch, f): data.reference_rows(ch, f) for ch in CHANNELS for f in range(3)}
    seen = {}
    for record in first['records']:
        key = (record.get('channel'), record.get('query_id'), record.get('target_family'))
        if key not in keys or key in seen:
            raise ValueError('First-pass query/channel/provider set is missing or duplicated')
        channel, query_id, target = key
        query = int(np.searchsorted(data.ids, query_id))
        family = r.FAMILIES.index(target)
        source = int(data.meta['source_code'][query])
        median = panel['support_medians'][r.FAMILIES[data.family[query]]]['median_donors']
        stratum = 'high' if data.donors[query] >= median else 'low'
        if record.get('query_source') != source or record.get('query_support') != stratum:
            raise ValueError('First-pass source/support stratum differs')
        raw = ids_to_rows(data, record.get('exact_raw_ids'), query, channel, family)
        diverse = ids_to_rows(data, record.get('exact_diversity_ids'), query, channel, family)
        available = int(r.eligible(data, query, refs[channel, family]).sum())
        if type(record.get('reference_eligible')) is not int or record['reference_eligible'] != available or \
                record.get('exact_raw_count') != len(raw) or len(raw) != min(r.K, available) or \
                record.get('exact_diversity_count') != len(diverse) or \
                (available > 0 and len(diverse) == 0) or len(diverse) > min(r.K, available):
            raise ValueError('First-pass exact availability/list counts differ')
        groups = data.meta['group_id'][diverse]
        cells = data.cell[diverse]
        if len(np.unique(groups)) != len(diverse) or len(np.unique(cells, axis=0)) != len(diverse):
            raise ValueError('Frozen diversity truth repeats group or 1 km cell')
        seen[key] = (record, query, family, raw, diverse)
    if set(seen) != keys:
        raise ValueError('First-pass query/channel/provider coverage differs')
    return seen


def retry_guard(out: Path, first: dict, depths: tuple[int, ...]) -> tuple[Path, Path]:
    """Allow the first pass plus at most one unchanged versioned retry."""
    first_path = out / FIRST_NAME
    active = out / 'qualification.json'
    versioned = out / ('qualification_depths_' + '_'.join(map(str, depths)) + '.json')
    if any(p.name not in (FIRST_NAME, versioned.name)
           for p in out.glob('qualification_depths_*.json')):
        raise ValueError('A different global depth retry already exists')
    selected_dir = 'depths_' + '_'.join(map(str, depths))
    if any(p.name != selected_dir for p in (out / 'cached_retry_parts').glob('depths_*')):
        raise ValueError('A different partial global depth retry already exists')
    allowed = [first_path.read_bytes()]
    if versioned.exists():
        allowed.append(versioned.read_bytes())
    if active.exists() and active.read_bytes() not in allowed:
        raise ValueError('Active qualification is neither first pass nor this retry')
    if first.get('index_hashes') != r.index_hashes(out):
        raise ValueError('Original index receipts changed')
    return active, versioned


def source_guard(data, root: Path) -> tuple[str, dict]:
    path = root / 'bank_receipt.json'
    bank = json.loads(path.read_text())
    digest = r.sha256(path)
    identity = r.file_identity(root / 'bank.npy')
    if bank.get('status') != 'complete' or bank.get('binding_sha256') != data.binding_sha or \
            bank.get('bank_identity') != identity:
        raise ValueError('Original source bank receipt/physical identity changed')
    return digest, identity


def checked_part(record: dict, old: dict, data, query: int, family: int,
                 channel: str, raw: np.ndarray, diverse: np.ndarray, depths: tuple[int, ...]) -> None:
    for name in ('query_id', 'channel', 'target_family', 'query_source', 'query_support',
                 'reference_eligible', 'exact_raw_count', 'exact_diversity_count',
                 'exact_raw_ids', 'exact_diversity_ids'):
        if record.get(name) != old.get(name):
            raise ValueError('Cached retry part changed frozen exact truth')
    approx_raw = ids_to_rows(data, record.get('approx_raw_ids'), query, channel, family)
    approx_diverse = ids_to_rows(data, record.get('approx_diversity_ids'), query, channel, family)
    if record.get('approx_raw_count') != len(approx_raw) or \
            record.get('approx_diversity_count') != len(approx_diverse) or \
            record.get('raw_recall') != r.recall(approx_raw, raw) or \
            record.get('diversity_recall') != r.recall(approx_diverse, diverse) or \
            record.get('search_depth') not in depths:
        raise ValueError('Cached retry part recall/count/depth differs')


def compute_gates(records: list[dict]) -> dict:
    """Exactly the original four pooled/source-support-provider recall gates."""
    gates = {}
    for channel in CHANNELS:
        for kind in ('raw', 'diversity'):
            relevant = [x for x in records if x['channel'] == channel and x[f'{kind}_recall'] is not None]
            pooled = float(np.mean([x[f'{kind}_recall'] for x in relevant])) if relevant else None
            strata = {}
            for source in range(4):
                for support in ('low', 'high'):
                    for target in r.FAMILIES:
                        subset = [x[f'{kind}_recall'] for x in relevant if x['query_source'] == source and
                                  x['query_support'] == support and x['target_family'] == target]
                        strata[f'source{source}_{support}_{target}'] = \
                            {'count': len(subset), 'mean': float(np.mean(subset)) if subset else None,
                             'minimum': float(min(subset)) if subset else None}
            gates[f'{channel}_{kind}'] = {'pooled_mean': pooled, 'strata': strata,
                                          'pass': pooled is not None and pooled >= .95 and
                                          all(v['mean'] is None or v['mean'] >= .90 for v in strata.values())}
    return gates


def validate_completed_retry(existing: dict, truth: dict, data, depths: tuple[int, ...]) -> None:
    """Never promote a bound-looking but incomplete or altered versioned retry."""
    records = existing.get('records')
    if existing.get('schema') != 'national_a_recall/1' or not isinstance(records, list) or \
            len(records) != len(truth) or len(truth) != 576:
        raise ValueError('Versioned retry lacks the complete 576-record result')
    seen = set()
    for record in records:
        if not isinstance(record, dict):
            raise ValueError('Versioned retry record schema differs')
        key = (record.get('channel'), record.get('query_id'), record.get('target_family'))
        if key not in truth or key in seen:
            raise ValueError('Versioned retry query/channel/provider coverage differs')
        seen.add(key)
        old, query, family, raw, diverse = truth[key]
        checked_part(record, old, data, query, family, key[0], raw, diverse, depths)
    if seen != set(truth):
        raise ValueError('Versioned retry query/channel/provider coverage differs')
    gates = compute_gates(records)
    if existing.get('gates') != gates or type(existing.get('admitted')) is not bool or \
            existing['admitted'] != all(x['pass'] for x in gates.values()):
        raise ValueError('Versioned retry recall gates/admission differ')


def summarize(data, panel: dict, first: dict, truth: dict, indexes: dict, depths: tuple[int, ...],
              out: Path, original_sha: str, bank_sha: str, bank_identity: dict) -> dict:
    """Resume bound approximate-only parts, then assemble original gate schema."""
    key = 'depths_' + '_'.join(map(str, depths))
    parts = out / 'cached_retry_parts' / key
    parts.mkdir(parents=True, exist_ok=True)
    records = []
    started, io0 = time.monotonic(), r.process_io()
    for channel in CHANNELS:
        for query_id in panel['panel_ids']:
            for family_name in r.FAMILIES:
                old, query, family, exact_raw, exact_diverse = truth[channel, query_id, family_name]
                path = parts / f'{channel}_{query_id}_{family_name.lower()}.json'
                binding = {'schema': 'national_a_cached_retry_part/1',
                           'original_sha256': original_sha, 'bank_receipt_sha256': bank_sha,
                           'bank_identity': bank_identity, 'depths': list(depths),
                           'index_hashes': first['index_hashes'], 'query_id': query_id,
                           'channel': channel, 'target_family': family_name}
                if path.exists():
                    packet = json.loads(path.read_text())
                    if any(packet.get(k) != v for k, v in binding.items()):
                        raise ValueError(f'Stale cached retry part: {path}')
                    record = packet['record']
                    checked_part(record, old, data, query, family, channel,
                                 exact_raw, exact_diverse, depths)
                else:
                    t0 = time.monotonic()
                    approx = r.approximate(data, query, channel, family, indexes[channel, family], depths=depths)
                    record = {**old, 'approx_raw_ids': data.ids[approx['raw']].astype(int).tolist(),
                              'approx_diversity_ids': data.ids[approx['diverse']].astype(int).tolist(),
                              'raw_recall': r.recall(approx['raw'], exact_raw),
                              'diversity_recall': r.recall(approx['diverse'], exact_diverse),
                              'approx_raw_count': len(approx['raw']),
                              'approx_diversity_count': len(approx['diverse']),
                              'search_depth': approx['search_depth'],
                              'elapsed_seconds': time.monotonic() - t0}
                    r.atomic_json(path, {**binding, 'record': record})
                records.append(record)
    summary = {'schema': 'national_a_recall/1', 'binding_sha256': data.binding_sha,
               'panel_ids_sha256': panel['panel_ids_sha256'], 'depths': list(depths),
               'index_hashes': first['index_hashes'], 'records': records,
               'elapsed_seconds_this_attempt': time.monotonic() - started,
               'cached_truth_provenance': {'first_pass_path': FIRST_NAME,
                                           'first_pass_sha256': original_sha,
                                           'retrieval_source_sha256': SOURCE_SHA,
                                           'bank_receipt_sha256': bank_sha,
                                           'bank_identity': bank_identity,
                                           'exact_reference_vector_scans_this_attempt': 0},
               'process_io_start': io0, 'process_io_end': r.process_io(),
               'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    gates = compute_gates(records)
    summary['gates'] = gates
    summary['admitted'] = all(v['pass'] for v in gates.values())
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--materialized', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--depths', type=int, nargs=3, required=True)
    parser.add_argument('--threads', type=int, default=8)
    args = parser.parse_args()
    depths = depths_checked(args.depths)
    if not 1 <= args.threads <= 8:
        parser.error('Threads must be 1..8')
    run_started, run_io0 = time.monotonic(), r.process_io()
    if r.sha256(Path(r.__file__)) != SOURCE_SHA:
        raise ValueError('Original retrieval source changed')
    data = r.Materialized(args.materialized, vectors=False)
    panel, panel_rows = r.checked_panel(data, args.out / 'panel.json')
    first_path = args.out / FIRST_NAME
    first = json.loads(first_path.read_text())
    original_sha = r.sha256(first_path)
    active_path, versioned = retry_guard(args.out, first, depths)
    current_hashes = first['index_hashes']
    bank_sha, bank_identity = source_guard(data, args.materialized)
    truth = validated_truth(data, panel, panel_rows, first)
    if versioned.exists():
        existing = json.loads(versioned.read_text())
        provenance = existing.get('cached_truth_provenance', {})
        if existing.get('binding_sha256') != data.binding_sha or \
                existing.get('panel_ids_sha256') != panel['panel_ids_sha256'] or \
                existing.get('depths') != list(depths) or \
                existing.get('index_hashes') != current_hashes or \
                provenance.get('first_pass_sha256') != original_sha or \
                provenance.get('bank_receipt_sha256') != bank_sha or \
                provenance.get('bank_identity') != bank_identity:
            raise ValueError('Existing cached retry receipt differs')
        validate_completed_retry(existing, truth, data, depths)
        r.atomic_json(active_path, existing)
        return
    data.open_vectors()
    indexes = r.load_indexes(data, args.out, panel, threads=args.threads)
    result = summarize(data, panel, first, truth, indexes, depths, args.out,
                       original_sha, bank_sha, bank_identity)
    result['run_resources'] = {'elapsed_seconds': time.monotonic() - run_started,
                               'process_io_start': run_io0, 'process_io_end': r.process_io(),
                               'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                               'reused_exact_comparison_count': len(truth),
                               'new_exact_reference_vector_scans': 0}
    r.atomic_json(versioned, result)
    r.atomic_json(active_path, result)
    print(json.dumps({'admitted': result['admitted'], 'gates': result['gates'],
                      'cached_truth_provenance': result['cached_truth_provenance']}, indent=2))


if __name__ == '__main__':
    main()
