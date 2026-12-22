"""Shared data structures: ledger columns and codes, the view-batch layout, file names of every stage product.

Ledgers (parquet, written by identity.py):
  rows.parquet      one row per archive row, position == global_index (16,576,564 in production)
  captures.parquet  one row per recorded capture, position == capture_id (rank of capture_key in byte order)
  groups.parquet    one row per dependence group, position == group_id (rank of group_key in byte order)
Partition products (partitions stage): captures carry capture_track, dev_sample_rank, half; views carry S query bits.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np

# ---------------------------------------------------------------------------------------------------------- codes
SOURCES = ['google', 'mapillary_pano', 'mapillary_pano_ch', 'apple', 'commons', 'flickr', 'mapillary_sequence',
           'mapillary_expansion']
SOURCE_CODE = {s: i for i, s in enumerate(SOURCES)}
FAMILY = {'google': 'google', 'apple': 'apple', 'mapillary_pano': 'mapillary', 'mapillary_pano_ch': 'mapillary',
          'mapillary_sequence': 'mapillary', 'mapillary_expansion': 'mapillary', 'flickr': 'flickr', 'commons': 'commons'}
PANORAMA_SOURCES = ['google', 'apple', 'mapillary_pano', 'mapillary_pano_ch']
IDENTITY_BASIS = ['pano_parent', 'mapillary_frame', 'image_fallback']
STRATA = ['verified_sequence', 'pair_only', 'parent_only', 'image_fallback']        # R05
STRATUM_CODE = {s: i for i, s in enumerate(STRATA)}
SUPPORT_STATUS = ['supported', 'fully_masked', 'no_patch_data', 'all_zero_code']     # R06
SUPPORT_CODE = {s: i for i, s in enumerate(SUPPORT_STATUS)}
ROW_ROLE = ['canonical', 'duplicate_export']
COORD_BASIS = ['own_manifest', 'census', 'pair_anchor', 'missing']                   # R07
COORD_CODE = {s: i for i, s in enumerate(COORD_BASIS)}
CAPTURE_TRACK = ['fit', 'selection', 'calibration', 'test']                          # spec §6, R08
TRACK_CODE = {s: i for i, s in enumerate(CAPTURE_TRACK)}
SEASONS = ['winter', 'spring', 'summer', 'autumn', 'unknown']                        # DJF / MAM / JJA / SON
NO_HALF = -1
DATE_RESOLUTION = ['ms', 's', 'min', 'day', 'month', 'year', 'missing']           # rows/captures.date_resolution
DATE_BASIS = ['manifest', 'census']                                               # captures.date_basis
LEGACY_SPLIT = ['dev', 'buffer', 'holdout', 'other']                              # manifest spatial_split (R49)

# ---------------------------------------------------------------------------------------------------------- ledgers
ROW_COLUMNS = {
    # identity
    'global_index': 'int64', 'source_code': 'int8', 'capture_id': 'int64', 'view_slot': 'string',
    'row_role': 'int8', 'export_rank': 'int16', 'n_exports': 'int16', 'canonical_row': 'int64',
    'manifest_dup_group_size': 'int64', 'dup_mismatch': 'bool', 'census_matched': 'bool',
    'pair_role': 'int8',                     # 0 none, 1 img1 (own coordinate), 2 img2 (pair-second frame)
    # support (R06)
    'retained_bits': 'uint64', 'zero_code_bits': 'uint64', 'usable_bits': 'uint64', 'n_usable': 'int8',
    'support_status': 'int8', 'intact': 'bool', 'legacy_ineligible': 'bool',
    # raw location of the row (manifest); the capture coordinate is in captures.parquet
    'row_e': 'float64', 'row_n': 'float64',
    # time / camera diagnostics
    'season': 'int8', 'year': 'int16', 'date_resolution': 'int8', 'badge_key': 'int64',
    # tasks (partitions stage adds these to views.parquet, not here)
}
CAPTURE_COLUMNS = {
    'capture_id': 'int64', 'capture_key': 'string', 'source_code': 'int8', 'identity_basis': 'int8',
    'group_id': 'int64', 'identity_stratum': 'int8', 'mixed': 'bool',
    'sequence_id': 'string', 'creator_id': 'int64', 'census_matched': 'bool',
    'n_rows': 'int16', 'n_canonical_views': 'int8', 'n_supported_views': 'int8',          # |V_p| = n_supported_views
    'capture_supported': 'bool',
    'capture_e': 'float64', 'capture_n': 'float64', 'coord_basis': 'int8', 'coord_version': 'string',
    'raw_e': 'float64', 'raw_n': 'float64', 'census_e': 'float64', 'census_n': 'float64', 'coord_discrepancy_m': 'float64',
    'season': 'int8', 'year': 'int16', 'badge_key': 'int64', 'panel': 'bool',
    # partitions stage
    'capture_track': 'int8', 'development_only': 'bool', 'dev_sample_rank': 'int64', 'half': 'int8',
}
GROUP_COLUMNS = {
    'group_id': 'int64', 'group_key': 'string', 'n_captures': 'int64', 'n_supported_captures': 'int64',
    'identity_stratum': 'int8', 'mixed': 'bool', 'n_sources': 'int8', 'n_sequences': 'int32', 'panel': 'bool',
    'median_e': 'float64', 'median_n': 'float64', 'min_e': 'float64', 'max_e': 'float64', 'min_n': 'float64',
    'max_n': 'float64', 'n_tiles10': 'int16', 'capture_track': 'int8', 'u_track': 'float64', 'half': 'int8',
}
# views.parquet (partitions): one row per canonical supported view, sorted by global_index
VIEW_COLUMNS = {
    'global_index': 'int64', 'capture_id': 'int64', 'group_id': 'int64', 'capture_track': 'int8',
    'n_usable': 'int8', 'usable_bits': 'uint64', 'view_in_capture': 'int8', 'n_views_capture': 'int8',
    's_eligible': 'bool', 's25_query_bits': 'uint64', 's50_query_bits': 'uint64', 'dev_sample': 'bool',
}

# ---------------------------------------------------------------------------------------------------------- products
PRODUCTS = {
    'inventory': ['rows.parquet', 'captures.parquet', 'groups.parquet', 'inventory_summary.json', 'inputs.json'],
    'partitions': ['captures_partition.parquet', 'groups_partition.parquet', 'views.parquet', 'partitions_summary.json',
                   'footprints.parquet', 'other_panels.parquet'],
    'subsets': ['dev/', 'selection/'],                 # compact subset archives under gen.fast
}

# ---------------------------------------------------------------------------------------------------------- view batches
@dataclass
class ViewBatch:
    """Tokens of a set of canonical supported views, view-major, cells ascending within a view.

    Token values are float32, already divided by the token's stored L2 norm (unit tokens); atom indices are int32 and
    unsorted within a token (torch sparse/embedding_bag/index_add_ accept that). Only usable cells are present.
    Weights: omega[v] is the view mass in its stream (sums to 1 over the stream's views); token weight w = omega/n.
    """
    rows: np.ndarray            # (V,) int64 global_index
    capture: np.ndarray         # (V,) int64 capture_id
    omega: np.ndarray           # (V,) float64 view mass  1/(P |V_p|)
    n_cells: np.ndarray         # (V,) int16 |E_i|
    bits: np.ndarray            # (V,) uint64 usable bits
    tok_view: np.ndarray        # (T,) int32 index into views
    tok_cell: np.ndarray        # (T,) int8 cell 0..63
    indptr: np.ndarray          # (T+1,) int64 into idx/val
    idx: np.ndarray             # (nnz,) int32 atom index
    val: np.ndarray             # (nnz,) float32 normalised value
    coords: np.ndarray | None = None     # (V,2) float64 capture coordinate per view (EPSG:2056), NaN when missing
    dim: int = 32768

    @property
    def n_views(self):
        return len(self.rows)

    @property
    def n_tokens(self):
        return len(self.tok_view)

    def token_weight(self):
        return (self.omega / self.n_cells)[self.tok_view]

    def check(self):
        assert len(self.indptr) == self.n_tokens + 1 and self.indptr[0] == 0 and self.indptr[-1] == len(self.idx)
        assert len(self.val) == len(self.idx)
        assert np.all(np.diff(self.tok_view) >= 0), 'tokens must be view-major'
        counts = np.bincount(self.tok_view, minlength=self.n_views)
        assert np.array_equal(counts, self.n_cells), 'token count per view must equal |E_i|'
        if len(self.idx):
            assert self.idx.min() >= 0 and self.idx.max() < self.dim
        pop = np.array([int(b).bit_count() for b in self.bits])
        assert np.array_equal(pop, self.n_cells), 'usable bits must match |E_i|'
        occ = np.zeros(self.n_views, np.uint64)
        np.bitwise_or.at(occ, self.tok_view.astype(np.int64), np.left_shift(np.uint64(1), self.tok_cell.astype(np.uint64)))
        assert np.array_equal(occ, np.asarray(self.bits, np.uint64)), 'every token must sit at a usable cell, one per cell'
        return True


def popcount64(bits):
    """Vectorised popcount of uint64 array."""
    b = np.asarray(bits, dtype=np.uint64)
    return np.unpackbits(b.view(np.uint8).reshape(-1, 8), axis=1).sum(1).astype(np.int8)


def unpack_bits(bits):
    """(n,) uint64 -> (n, 64) bool, bit c = cell c (little-endian), 1 = retained."""
    b = np.asarray(bits, dtype='<u8')
    return np.unpackbits(b.view(np.uint8).reshape(-1, 8), axis=1, bitorder='little').astype(bool)


def pack_bits(mask):
    """(n, 64) bool -> (n,) uint64 (inverse of unpack_bits)."""
    return np.packbits(np.asarray(mask, bool), axis=1, bitorder='little').copy().view('<u8').ravel()


def season_of_month(month):
    m = np.asarray(month)
    out = np.full(m.shape, 4, np.int8)
    out[np.isin(m, [12, 1, 2])] = 0
    out[np.isin(m, [3, 4, 5])] = 1
    out[np.isin(m, [6, 7, 8])] = 2
    out[np.isin(m, [9, 10, 11])] = 3
    return out
