"""Metadata-only routing and score-gather planning for spatial Package A.

The module never opens a national score shard or mean array. Cohort selection,
score reads, and scientific thresholds belong to the registered Package A run.
Distances are outbound along the existing directed pedestrian graph between
projected panorama positions; offsets are retained separately.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

try:
    from .national_network_conditioning import ROOT, DTYPE, STATUS, distances_from_search
    from .national_network_graph import CompactNetwork
except ImportError:
    from national_network_conditioning import ROOT, DTYPE, STATUS, distances_from_search
    from national_network_graph import CompactNetwork


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _columns(path: Path, names: list[str]) -> dict[str, np.ndarray]:
    table = pq.read_table(path, columns=names)
    return {name: table[name].to_numpy() for name in names}


class PackageAContexts:
    """Reuse bound catalog, identity gate, attachments, and graph without scores.

    Construction reads only selected Parquet metadata columns, JSON receipts,
    and memory-mapped attachment indexes. The large graph is opened lazily on
    the first routed query. A caller should retain one instance across anchors.
    """

    CATALOG_COLUMNS = [
        'capture_id', 'capture_e', 'capture_n', 'source_code', 'group_id',
        'capture_track', 'year', 'season', 'n_canonical_views',
        'n_supported_views', 'complete_four_supported', 'score_access',
        'fit_context_access', 'identity_stratum', 'coord_basis',
    ]
    IDENTITY_COLUMNS = [
        'capture_id', 'capture_track', 'group_id',
        'identity_representative_capture_id', 'donor_fit_eligible',
        'identity_has_protected_test', 'group_has_protected_test',
    ]

    def __init__(self, root=ROOT, *, modes=('public', 'strict')):
        self.root = Path(root)
        self.binding = {
            'catalog_manifest_sha256': _sha256(self.root / 'catalog/manifest.json'),
            'graph_manifest_sha256': _sha256(self.root / 'graph/manifest.json'),
            'identity_receipt_sha256': _sha256(self.root / 'identity/receipt.json'),
        }
        catalog_path = self.root / 'catalog/catalog.parquet'
        identity_path = self.root / 'identity/national_identity.parquet'
        identity_receipt = json.loads((self.root / 'identity/receipt.json').read_text())
        if identity_receipt['catalog_sha256'] != _sha256(catalog_path):
            raise ValueError('Identity receipt is not bound to this catalog')
        if identity_receipt['output_size_bytes'] != identity_path.stat().st_size or \
                identity_receipt['output_sha256'] != _sha256(identity_path):
            raise ValueError('Identity sidecar differs from audited receipt')
        self.catalog = _columns(catalog_path, self.CATALOG_COLUMNS)
        identity = _columns(identity_path, self.IDENTITY_COLUMNS)
        self.ids = self.catalog['capture_id']
        if self.ids.dtype != np.int64 or np.any(np.diff(self.ids) <= 0):
            raise ValueError('Catalog IDs must be unique, sorted int64')
        for name in ('capture_id', 'capture_track', 'group_id'):
            if not np.array_equal(self.catalog[name], identity[name]):
                raise ValueError(f'Identity/catalog {name} mismatch')
        track = self.catalog['capture_track']
        if not np.isin(track, (0, 1, 2, 3)).all():
            raise ValueError('Unknown protected track')
        if not np.array_equal(self.catalog['score_access'], track != 3):
            raise ValueError('Score access differs from protected-track rule')
        if not np.array_equal(self.catalog['fit_context_access'], track == 0):
            raise ValueError('Fit access differs from partition rule')
        self.identity_representative = identity['identity_representative_capture_id']
        self.donor_eligible = identity['donor_fit_eligible']
        self.identity_has_protected_test = identity['identity_has_protected_test']
        self.group_has_protected_test = identity['group_has_protected_test']
        if np.any(self.donor_eligible & ~self.catalog['fit_context_access']):
            raise ValueError('Identity gate promotes non-fit observations')
        self.attachments: dict[str, np.ndarray] = {}
        self.edge_rows: dict[str, np.ndarray] = {}
        self.edge_ptr: dict[str, np.ndarray] = {}
        for mode in modes:
            if mode not in ('public', 'strict'):
                raise ValueError('Only audited public/strict attachments are available')
            manifest = json.loads((self.root / f'attachments/{mode}.json').read_text())
            binding = manifest['binding']
            if manifest['status'] != 'complete' or manifest['mode'] != mode:
                raise ValueError(f'{mode} attachments are incomplete')
            for name in ('catalog_manifest_sha256', 'graph_manifest_sha256'):
                if binding[name] != self.binding[name]:
                    raise ValueError(f'{mode} attachment {name} mismatch')
            if binding['catalog_rows'] != len(self.ids) or binding['status_codes'] != STATUS:
                raise ValueError(f'{mode} attachment schema/rows mismatch')
            a = np.load(self.root / f'attachments/{mode}.npy', mmap_mode='r', allow_pickle=False)
            rows = np.load(self.root / f'attachments/{mode}.rows.npy', mmap_mode='r', allow_pickle=False)
            ptr = np.load(self.root / f'attachments/{mode}.ptr.npy', mmap_mode='r', allow_pickle=False)
            if a.dtype != DTYPE or a.shape != (len(self.ids),):
                raise ValueError(f'{mode} attachment array schema mismatch')
            if rows.dtype != np.int32 or rows.ndim != 1 or ptr.dtype != np.int64 or ptr.ndim != 1:
                raise ValueError(f'{mode} attachment index schema mismatch')
            if ptr[0] != 0 or ptr[-1] != len(rows):
                raise ValueError(f'{mode} attachment index boundaries differ')
            self.attachments[mode] = a
            self.edge_rows[mode] = rows
            self.edge_ptr[mode] = ptr
        self._graph = None

    @property
    def graph(self) -> CompactNetwork:
        if self._graph is None:
            self._graph = CompactNetwork(self.root / 'graph')
        return self._graph

    def anchor_mask(self, *, mode='public', complete_four_only=False,
                    fit_only=False) -> np.ndarray:
        """Return explicit score-access/matched metadata eligibility.

        The caller supplies any registered sampling and support rules. `fit_only`
        prevents selecting a calibration/selection anchor when required.
        """
        if mode not in self.attachments:
            raise ValueError('Unknown attachment mode')
        mask = self.catalog['score_access'] & (self.attachments[mode]['status'] == STATUS['matched'])
        if fit_only:
            mask &= self.catalog['fit_context_access']
        if complete_four_only:
            mask &= self.catalog['complete_four_supported']
        return mask

    def capture_row(self, capture_id: int) -> int:
        row = int(np.searchsorted(self.ids, capture_id))
        if row == len(self.ids) or self.ids[row] != capture_id:
            raise KeyError('Capture is not in national panorama catalog')
        if not self.catalog['score_access'][row]:
            raise PermissionError('Protected test capture has no score access')
        return row

    def route(self, capture_id: int, *, radii=(100., 250., 500., 1000.),
              mode='public', complete_four_only=False,
              exclude_same_group=False) -> dict:
        """Return gated donor IDs and exact network distances, without scores.

        The returned arrays are parallel. All donors satisfy the identity
        sidecar's fit gate; same identity/self are always excluded. Cumulative
        and shell counts are metadata counts, before any downstream sampling.
        """
        if mode not in self.attachments:
            raise ValueError('Unknown attachment mode')
        radii = np.asarray(radii, dtype=np.float64)
        if radii.ndim != 1 or not len(radii) or not np.isfinite(radii).all() or \
                np.any(radii <= 0) or np.any(np.diff(radii) <= 0):
            raise ValueError('Radii must be finite, positive, increasing')
        row = self.capture_row(capture_id)
        source = self.attachments[mode][row]
        result = dict(capture_id=int(capture_id), catalog_row=row, mode=mode,
                      radii_m=radii.copy(), attachment_status=int(source['status']),
                      source_edge_index=int(source['edge_index']),
                      source_measure_m=float(source['measure_m']),
                      source_offset_m=float(source['offset_m']),
                      donor_capture_ids=np.empty(0, np.int64),
                      donor_catalog_rows=np.empty(0, np.int32),
                      donor_distance_m=np.empty(0, np.float64),
                      donor_offset_m=np.empty(0, np.float64),
                      cumulative_counts=np.zeros(len(radii), np.int64),
                      shell_counts=np.zeros(len(radii), np.int64),
                      cumulative_counts_before_group_exclusion=np.zeros(len(radii), np.int64),
                      same_group_candidate_counts=np.zeros(len(radii), np.int64),
                      candidate_count_before_group_exclusion=0,
                      same_group_excluded_count=0,
                      traversal_status=None, settled_nodes=0)
        if source['status'] != STATUS['matched']:
            return result
        search = self.graph.neighbors(int(source['edge_index']), float(source['measure_m']),
                                      float(radii[-1]), mode=mode)
        ptr, rows = self.edge_ptr[mode], self.edge_rows[mode]
        pieces = [rows[ptr[e]:ptr[e+1]] for e in search['edge_index'] if ptr[e+1] > ptr[e]]
        donors = np.concatenate(pieces) if pieces else np.empty(0, np.int32)
        keep = self.donor_eligible[donors].copy()
        keep &= self.identity_representative[donors] != self.identity_representative[row]
        if complete_four_only:
            keep &= self.catalog['complete_four_supported'][donors]
        donors = donors[keep]
        # Identity representatives may have multiple capture rows in future
        # releases. Their first catalog row deterministically represents them.
        if len(donors):
            _, first = np.unique(self.identity_representative[donors], return_index=True)
            donors = donors[np.sort(first)]
        a = self.attachments[mode][donors]
        distance = distances_from_search(self.graph, search, a['edge_index'], a['measure_m'])
        within = distance <= radii[-1]
        donors, distance, a = donors[within], distance[within], a[within]
        result['candidate_count_before_group_exclusion'] = int(len(donors))
        same_group = self.catalog['group_id'][donors] == self.catalog['group_id'][row]
        result['cumulative_counts_before_group_exclusion'] = np.array(
            [(distance <= r).sum() for r in radii], np.int64)
        result['same_group_candidate_counts'] = np.array(
            [((distance <= r) & same_group).sum() for r in radii], np.int64)
        result['same_group_excluded_count'] = int(same_group.sum()) if exclude_same_group else 0
        if exclude_same_group:
            donors, distance, a = donors[~same_group], distance[~same_group], a[~same_group]
        result['donor_capture_ids'] = self.ids[donors]
        result['donor_catalog_rows'] = donors
        result['donor_distance_m'] = distance
        result['donor_offset_m'] = a['offset_m']
        cumulative = np.array([(distance <= r).sum() for r in radii], np.int64)
        result['cumulative_counts'] = cumulative
        result['shell_counts'] = np.diff(np.r_[0, cumulative])
        result['traversal_status'] = search['status']
        result['settled_nodes'] = search['settled_nodes']
        return result


def score_gather_plan(routes, *, shard_count=256) -> dict[int, np.ndarray]:
    """Deduplicate routed IDs and group them for one source-precision gather.

    The result is only an ID plan. Pass it to NationalScoreStore with the
    explicit score-access roster after the experiment protocol is registered.
    """
    if shard_count <= 0:
        raise ValueError('shard_count must be positive')
    vectors = [np.asarray(route['donor_capture_ids'], dtype=np.int64) for route in routes]
    if not vectors:
        return {}
    ids = np.unique(np.concatenate(vectors))
    if np.any(ids < 0):
        raise ValueError('Negative donor ID')
    return {int(bucket): ids[ids % shard_count == bucket]
            for bucket in np.unique(ids % shard_count)}
