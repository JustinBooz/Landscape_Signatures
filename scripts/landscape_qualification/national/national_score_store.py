"""Read-only, exact-ID access to frozen national visual-only capture means.

The October release stores float16 view scores, then an equal-canonical-view
float64 reduction rounded once to float32 capture means. This accessor returns
the retained float32 means; it never opens geographic ``*.place.npz`` arrays.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np


ROOT = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007/release')
SCORES = ROOT / 'scores.json'
PLACES = ROOT / 'places/places.json'
EVIDENCE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/'
                'national_network_conditioning_20261230/score_store')
OVERLAP = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/'
               'spatial_panorama_graph_20261230/comprehensive_relationships/national_identity_overlap.parquet')
CATALOG = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/'
               'national_network_conditioning_20261230/catalog/catalog.parquet')


def _sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


class NationalScoreStore:
    """Fetch observed 2112-axis capture means by numeric release capture ID.

    No construction scan is needed: release ``score.capture_scores`` partitions
    by capture_id mod 256 and writes sorted IDs inside each shard. ID metadata
    and each float32 mean memmap are opened lazily for requested buckets only.
    ``get`` preserves source float32 precision and input order. It does not
    infer image split, panorama status or network identity from the ID.
    """

    def __init__(self, scores_manifest=SCORES, places_manifest=PLACES, *, eligible_capture_ids,
                 expected_axes=2112, shard_count=256, expected_model='9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'):
        allowed = np.asarray(eligible_capture_ids)
        if allowed.ndim != 1 or not np.issubdtype(allowed.dtype, np.integer):
            raise ValueError('eligible_capture_ids must be an explicit one-dimensional integer roster')
        if np.any(allowed < 0):
            raise ValueError('eligible_capture_ids contains a negative ID')
        self.eligible_ids = np.unique(allowed.astype(np.int64, copy=False))
        self.scores_path = Path(scores_manifest)
        self.places_path = Path(places_manifest)
        self.scores_meta = json.loads(self.scores_path.read_text())
        self.places_meta = json.loads(self.places_path.read_text())
        sm, pm = self.scores_meta, self.places_meta
        if expected_model is not None and sm['model'] != expected_model:
            raise ValueError('National model differs from bound October model')
        if sm['model'] != pm['model'] or sm['axes'] != pm['axes'] or sm['axes'] != expected_axes:
            raise ValueError('National score/place manifest identity or axis count differs')
        if sm['view_scores']['score'] != 'visual-only; no coordinates/captions/neighbors at inference':
            raise ValueError('View score manifest is not the visual-only release')
        if sm['view_scores']['dtype'] != 'float16':
            raise ValueError('Unexpected stored view-score precision')
        if sm['score_population'] != 'every supported canonical corpus view':
            raise ValueError('Unexpected national score population')
        a = [str(Path(p)) for p in sm['capture_shards']]
        b = [str(Path(p)) for p in pm['observed_shards']]
        if a != b or len(a) != shard_count or len(set(a)) != shard_count:
            raise ValueError('Observed capture shard manifests disagree')
        self.shard_paths = [Path(p) for p in a]
        self.axes = expected_axes
        self.model = sm['model']
        self.capture_count = int(sm['captures'])
        self.shard_count = shard_count
        self._cache = {}
        for bucket, path in enumerate(self.shard_paths):
            if path.name != f'captures_{bucket:03d}.npz' or '.place.' in path.name:
                raise ValueError('Shard list is not the observed capture-mean route')

    def _open(self, bucket):
        if bucket in self._cache:
            return self._cache[bucket]
        path = self.shard_paths[bucket]
        with np.load(path, allow_pickle=False) as packet:
            if set(packet.files) != {'capture_id', 'n_views', 'mean_path', 'variance_path'}:
                raise ValueError('Observed capture shard schema differs: ' + str(path))
            ids = np.asarray(packet['capture_id'])
            n_views = np.asarray(packet['n_views'])
            mean_path = Path(str(packet['mean_path'].tolist()))
        if ids.dtype != np.int64 or n_views.dtype != np.int64 or ids.ndim != 1 or n_views.shape != ids.shape:
            raise ValueError('Invalid capture ID/count fields: ' + str(path))
        if len(ids) and (np.any(ids < 0) or np.any(np.diff(ids) <= 0) or
                         np.any(ids % self.shard_count != bucket) or np.any(n_views < 1)):
            raise ValueError('Capture IDs/counts violate sorted bucket source rule: ' + str(path))
        if mean_path != path.with_suffix('.mean.npy') or '.place.' in mean_path.name:
            raise ValueError('Mean path is not the matching observed capture-mean array')
        mean = np.load(mean_path, mmap_mode='r', allow_pickle=False)
        if mean.dtype != np.float32 or mean.shape != (len(ids), self.axes):
            raise ValueError('Observed mean array has wrong shape or precision: ' + str(mean_path))
        self._cache[bucket] = (ids, n_views, mean)
        return self._cache[bucket]

    def get(self, capture_ids, *, missing='raise'):
        """Return scores [query,2112], source n_views and found mask in query order.

        ``missing='nan'`` leaves absent IDs as NaN and n_views=0. Otherwise a
        missing, negative or unsupported ID raises KeyError. Duplicates are
        returned twice, preserving the caller's requested order.
        """
        ids = np.asarray(capture_ids)
        if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer):
            raise ValueError('capture_ids must be a one-dimensional integer vector')
        if missing not in ('raise', 'nan'):
            raise ValueError('missing must be raise or nan')
        ids = ids.astype(np.int64, copy=False)
        # Check the entire request before opening even one source score shard.
        pos = np.searchsorted(self.eligible_ids, ids)
        permitted = pos < len(self.eligible_ids)
        permitted[permitted] = self.eligible_ids[pos[permitted]] == ids[permitted]
        if not permitted.all():
            raise PermissionError('Capture ID outside supplied score-access roster: '
                                  + repr(ids[~permitted][:8].tolist()))
        found = np.zeros(len(ids), bool)
        scores = np.full((len(ids), self.axes), np.nan, np.float32)
        counts = np.zeros(len(ids), np.int64)
        nonnegative = ids >= 0
        for bucket in np.unique(ids[nonnegative] % self.shard_count):
            target = np.flatnonzero(nonnegative & (ids % self.shard_count == bucket))
            source_ids, source_n, source_mean = self._open(int(bucket))
            if not len(source_ids):
                continue
            positions = np.searchsorted(source_ids, ids[target])
            valid = positions < len(source_ids)
            valid[valid] = source_ids[positions[valid]] == ids[target[valid]]
            dest = target[valid]
            scores[dest] = source_mean[positions[valid]]
            counts[dest] = source_n[positions[valid]]
            found[dest] = True
        if missing == 'raise' and not found.all():
            raise KeyError('Unknown or unsupported capture IDs: ' + repr(ids[~found][:8].tolist()))
        return dict(capture_id=ids, scores=scores, n_views=counts, found=found)

    def scores(self, capture_ids, *, missing='raise'):
        """Alias returning only the source-precision visual score matrix."""
        return self.get(capture_ids, missing=missing)['scores']

    def verify_id_metadata(self):
        """Explicit bounded scan of ID/count shards and mean array headers only."""
        counts = []
        for bucket in range(self.shard_count):
            ids, n_views, mean = self._open(bucket)
            counts.append(len(ids))
        if sum(counts) != self.capture_count:
            raise ValueError('Capture count differs from release manifest')
        return dict(model=self.model, axes=self.axes, captures=sum(counts),
                    shard_count=self.shard_count, shard_sizes=counts,
                    source_mean_dtype='float32', visual_only=True)


def load_eligible_catalog(catalog=CATALOG):
    """Read the explicit spatial-roster access decision, never score values."""
    import pyarrow.parquet as pq

    table = pq.read_table(catalog, columns=['capture_id', 'capture_track', 'score_access',
                                             'fit_context_access', 'source_code', 'capture_supported'])
    columns = {name: table[name].to_numpy() for name in table.column_names}
    ids = columns['capture_id']
    track = columns['capture_track']
    access = columns['score_access']
    if ids.dtype != np.int64 or len(np.unique(ids)) != len(ids):
        raise ValueError('Catalog IDs are not unique int64')
    if not np.all(np.isin(track, [0, 1, 2, 3])):
        raise ValueError('Unknown national capture track')
    if not np.array_equal(access, track != 3):
        raise ValueError('Catalog score-access decision differs from protected-track rule')
    if not np.array_equal(columns['fit_context_access'], track == 0):
        raise ValueError('Catalog fit-context decision differs from fit-track rule')
    return columns


def direct_sample_check(store, catalog, overlap=OVERLAP):
    """Compare protected-safe bound IDs to independent direct source-row reads.

    The supplied catalog is the sole source of score-access decisions. This
    function never selects arbitrary national IDs from the release shards.
    """
    import pyarrow.parquet as pq

    overlap = Path(overlap)
    first_biel = pq.read_table(overlap, columns=['capture_id']).column(0).to_numpy()[:5].astype(np.int64)
    catalog_lookup = {int(cid): i for i, cid in enumerate(catalog['capture_id'])}
    pre_gate = [{"capture_id": int(cid),
                 "capture_track": int(catalog['capture_track'][catalog_lookup[int(cid)]])
                 if int(cid) in catalog_lookup else None,
                 "score_access": bool(catalog['score_access'][catalog_lookup[int(cid)]])
                 if int(cid) in catalog_lookup else False}
                for cid in first_biel]
    biel = np.asarray([cid for cid in first_biel if int(cid) in catalog_lookup and
                       catalog['score_access'][catalog_lookup[int(cid)]]], np.int64)
    broad = []
    for cid, track, access, source, supported in zip(*(catalog[k] for k in
                ('capture_id', 'capture_track', 'score_access', 'source_code', 'capture_supported'))):
        if track == 0 and access and source in (0, 1, 2, 3) and supported and int(cid) not in biel:
            broad.append(int(cid))
            if len(broad) == 5:
                break
    selected = np.concatenate([biel, np.asarray(broad, np.int64)])
    got = store.get(selected)
    maximum_error = 0.0
    for i, cid in enumerate(selected):
        shard = store.shard_paths[int(cid % store.shard_count)]
        with np.load(shard, allow_pickle=False) as packet:
            ids = packet['capture_id']
            count = packet['n_views']
            mean_path = str(packet['mean_path'].tolist())
        row = int(np.flatnonzero(ids == cid)[0])
        direct = np.load(mean_path, mmap_mode='r', allow_pickle=False)[row]
        if got['n_views'][i] != count[row] or got['scores'][i].dtype != np.float32:
            raise AssertionError('Source count or precision changed')
        error = float(np.max(abs(got['scores'][i].astype(np.float64)-direct.astype(np.float64))))
        maximum_error = max(maximum_error, error)
        if error != 0:
            raise AssertionError('Fetched score differs from direct source row')
    return dict(pre_gate_biel_access_audit=pre_gate, biel_capture_ids=biel.tolist(),
                broad_national_capture_ids=broad,
                checked_rows=len(selected), axes=store.axes, score_dtype='float32',
                maximum_absolute_error=maximum_error, observed_visual_only=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify-ids', action='store_true')
    parser.add_argument('--sample-check', action='store_true')
    parser.add_argument('--evidence-dir', type=Path, default=EVIDENCE)
    parser.add_argument('--eligibility-catalog', type=Path, default=CATALOG)
    args = parser.parse_args()
    if not (args.verify_ids or args.sample_check):
        parser.error('Choose an explicit verification command')
    catalog = load_eligible_catalog(args.eligibility_catalog)
    store = NationalScoreStore(eligible_capture_ids=catalog['capture_id'][catalog['score_access']])
    result = dict(schema='national_visual_score_store_check/1',
                  scores_manifest=str(store.scores_path), places_manifest=str(store.places_path),
                  scores_manifest_sha256=_sha(store.scores_path), places_manifest_sha256=_sha(store.places_path),
                  model=store.model, no_geographic_predictions=True,
                  eligibility_catalog=str(args.eligibility_catalog),
                  eligibility_catalog_sha256=_sha(args.eligibility_catalog),
                  eligible_capture_count=len(store.eligible_ids))
    if args.verify_ids:
        result['id_metadata'] = store.verify_id_metadata()
    if args.sample_check:
        result['sample_check'] = direct_sample_check(store, catalog)
    args.evidence_dir.mkdir(parents=True, exist_ok=True)
    target = args.evidence_dir / 'verification.json'
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
    os.replace(temporary, target)
    print(json.dumps({k: v for k, v in result.items() if k not in ('id_metadata', 'sample_check')}))


if __name__ == '__main__':
    main()
