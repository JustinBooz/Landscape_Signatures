"""The finite comparison roster, training-only transforms and stratum reassignment.

PROVISIONAL SCHEMA. Every number in ``Roster`` is an engineering default chosen
before any outcome exists so that the instrument can be exercised end to end.
None is a frozen scientific parameter. Freezing is a Gate B act by the
programme owner; this module cannot produce a frozen roster and refuses to
evaluate authorised held-out rows with a provisional one.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import svds

from .contract import digest
from .receipts import ResourceBoundError
from .features import BLOCKS, NULLABLE, PRIMARY_LAYERS, STRUCTURE

BASELINE = 'content_position'
BASE_ARMS = {'content': ('content',), 'position': ('position',), BASELINE: ('content', 'position'),
             'attention_addition': ('content', 'position', 'attention'),
             'relation_addition': ('content', 'position', 'relation'),
             'joint_addition': ('content', 'position', 'attention', 'relation')}
ADDITIONS = ('attention_addition', 'relation_addition', 'joint_addition')
FAMILIES = ('attention', 'relation')
#: structure: the family's inputs are reassigned inside each image (features.py).
#: stratum:   the image's whole family block is exchanged with another image of the same
#:            ledger stratum, city, role and fold.
CONTROL_KINDS = ('structure', 'stratum')
#: Required by R3 and NOT built. They appear in every summary as ``unimplemented`` so that their absence
#: can never be read as a completed, unavailable or zero result.
UNIMPLEMENTED_CONTROLS = {
    'position_grid_control': 'fixed content-free grid partition control (R3); not implemented',
    'depth_availability_control': 'depth-availability-only control (R3); not implemented'}
#: PROPOSED primary estimand; needs scientific review before any freeze. See evaluate.standardised_margins.
ESTIMAND = {
    'id': 'training_standardised_repeat_margin/proposed',
    'status': 'proposed for scientific amendment review; not registered, not frozen',
    'definition': 'd_t = [s(anchor, repeat) - s(anchor, control)] / tau for each held-out triplet t, where s is the '
                  'fitted readout log-odds that a pair is the same place and tau is the root mean of the population '
                  'variances of s over the training anchor-repeat pairs and over the training anchor-control pairs '
                  'of the same fit. Arm value: mean of d_t over held-out triplets. Contrast: mean over the same '
                  'triplets of d_t(arm) - d_t(reference).',
    'rationale': 'Raw log-odds margins grow with readout width and penalty, so arms are not on one scale; the '
                 'training-fold score spread is a label-free-at-test, fit-specific unit that uses no held-out row.',
    'secondary_diagnostics': ['win_rate (share of held-out triplets with positive margin, ties one half)',
                              'raw_logit_margin_mean']}


class RosterError(ValueError):
    pass


class Unsupported(Exception):
    """An outcome that cannot be computed on the available support. Reported, never imputed."""


@dataclass(frozen=True)
class Roster:
    state: str = 'provisional'
    layers: tuple = PRIMARY_LAYERS
    control_kinds: tuple = CONTROL_KINDS
    transfer: bool = True
    content_rank: int = 32             # one fixed rank; the historical 4..64 ladder is not searched
    l2: float = 1.0                    # one fixed penalty; no inner selection
    max_iter: int = 100
    batch_rows: int = 64               # catalogue images held at once
    pair_batch: int = 256              # triplets scored at once
    max_images: int = 8192             # preflight bounds: exceeding any of them fails before work starts,
    max_triplets: int = 65536          # it never samples rows or reduces precision
    max_content_nnz: int = 8_000_000
    max_rss_gib: float = 8.0
    min_host_available_gib: float = 2.0   # host MemAvailable that must remain beyond the planned peak
    max_payload_mib_per_image: float = 16.0
    max_checkpoint_mib: float = 64.0   # one checkpoint file; also the most a reader will load
    max_output_gib: float = 1.0        # all bytes one invocation may write
    min_volume_free_gib: float = 1.0   # floor of the mounted output volume
    max_wall_s: float = 3600.0         # one invocation
    max_invocations: int = 8           # every open of the run directory counts; no silent retry inside one
    max_cumulative_wall_s: float = 14400.0
    seed: int = 20261223
    min_train_triplets: int = 20       # support floors for attempting a fit, not effect thresholds
    min_test_triplets: int = 10
    min_test_units: int = 5

    def __post_init__(self):
        if self.state != 'provisional':
            raise RosterError('Only a provisional roster exists before the Gate B freeze')
        if tuple(self.layers) != PRIMARY_LAYERS:
            raise RosterError('Primary layers are 12 and 18; a change needs a pre-outcome amendment')
        if not self.control_kinds or not set(self.control_kinds) <= set(CONTROL_KINDS):
            raise RosterError('Every addition needs at least one declared reassigned control')
        if min(self.content_rank, self.max_iter, self.batch_rows, self.pair_batch, self.max_images,
               self.max_triplets, self.max_content_nnz, self.max_invocations) < 1 or self.l2 <= 0 or min(
                   self.max_rss_gib, self.max_payload_mib_per_image, self.max_checkpoint_mib, self.max_output_gib,
                   self.max_wall_s, self.max_cumulative_wall_s) <= 0 or min(
                   self.min_host_available_gib, self.min_volume_free_gib) < 0:
            raise RosterError('Roster sizes must be positive')
        if not all(math.isfinite(v) for v in (self.max_wall_s, self.max_cumulative_wall_s, self.max_output_gib,
                                              self.max_rss_gib, self.max_checkpoint_mib)):
            raise RosterError('Duration, output and memory limits must be finite')

    def as_dict(self):
        return {**asdict(self), 'layers': list(self.layers), 'control_kinds': list(self.control_kinds),
                'arms': self.arms(), 'contrasts': self.contrasts(), 'estimand': ESTIMAND,
                'unimplemented_controls': UNIMPLEMENTED_CONTROLS,
                'uncertainty': 'withheld: no reviewed dependence design'}

    @property
    def digest(self):
        return digest(self.as_dict())

    def arms(self):
        """name -> ordered [block, variant] components. Controls reuse the addition's blocks exactly."""
        arms = {name: [[block, 'true'] for block in blocks] for name, blocks in BASE_ARMS.items()}
        for addition in ADDITIONS:
            for kind in self.control_kinds:
                arms[f'{addition}__{kind}_reassigned'] = [
                    [block, kind if block in FAMILIES else 'true'] for block in BASE_ARMS[addition]]
        return arms

    def contrasts(self):
        out = []
        for addition in ADDITIONS:
            out.append({'arm': addition, 'reference': BASELINE, 'kind': 'increment_over_content_position'})
            out += [{'arm': addition, 'reference': f'{addition}__{kind}_reassigned',
                     'kind': f'over_{kind}_reassigned_control'} for kind in self.control_kinds]
        return out

    def capacity(self, arm):
        """Readout input width. Depends only on the roster, never on data."""
        return sum(self.content_rank if block == 'content' else len(BLOCKS[block]) + len(NULLABLE[block])
                   for block, _ in self.arms()[arm])

    def transform_blocks(self):
        """Distinct (block, variant) transforms one split needs."""
        return sorted({(block, variant) for components in self.arms().values() for block, variant in components})

    def operations(self, contract, roles=('development',), replay=False):
        """Every operation one invocation performs inside ``evaluate.run``, by timing stage, known before launch.

        ``replay=False``: a first complete invocation. ``replay=True``: an invocation that finds every checkpoint
        complete; it still reads and decodes all of them and rebuilds donors and summaries, which is not zero work.
        Counts are exact when every unit is supported; an unsupported unit performs no fit, so executed
        ``transform_fit``, ``readout_fit`` and ``evaluate`` calls equal the declared number minus the reported
        unsupported ones. Uncertainty is withheld: it declares and performs zero operations.

        NOT in these counts, because they happen outside ``run`` or inside a source: interpreter start and
        imports, contract and approval loading, source construction and its container hashing, and whatever a
        source does per call (see the ``source_operations`` a source declares, and its ``accounting``).
        """
        triplets = [t for t in contract.usable if contract.images[t['anchor']]['role'] in roles]
        images = len({t[m] for t in triplets for m in ('anchor', 'repeat', 'control')})
        batches = -(-images // self.batch_rows)
        cities, arms = len(contract.cities), len(self.arms())
        splits = contract.n_folds + (cities - 1 if self.transfer else 0)
        groups = cities * len(self.layers) * splits
        units = groups * arms
        fresh = 0 if replay else 1
        writes = fresh * (batches + units) + 1            # the summary is rewritten by every invocation
        # boundary: stream construction, one authorisation over all rows is not made; each read batch checks once
        return {'images': images, 'triplets': len(triplets), 'splits_per_city_layer': splits, 'units': units,
                'replay': replay,
                'stages': {'preflight': 1, 'open': 1, 'metadata': fresh * images, 'read': fresh * images,
                           'features': fresh * batches, 'read_back': batches,
                           'donor_construction': len(self.layers) * ('stratum' in self.control_kinds),
                           'unit_read': units, 'checkpoint_write': writes,
                           'transform_fit': fresh * groups * len(self.transform_blocks()),
                           'readout_fit': fresh * units, 'evaluate': fresh * units,
                           'summary': cities * len(self.layers), 'publication': 1, 'closure': 1},
                'payload_reads': {'region_sparse': fresh * images, 'graph': fresh * images},
                'stream_boundary_checks': 1 + fresh * batches,
                'drift_checks': writes + 1,               # every checkpoint write and the timing publication
                # the run receipt (first invocation only), the invocation record, then data + receipt per write;
                # the timing report and the end record follow at publication
                'run_directory': {'checkpoint_reads': batches + units if replay else 0,
                                  'files_written_before_publication': fresh + 1 + 2 * writes,
                                  'files_written_at_publication': 2},
                'hyperparameter_settings_per_fit': 1, 'refits': 0, 'retries': 0,
                'calibrations': 0, 'uncertainty_operations': 0,
                'uncertainty_status': 'withheld; a reviewed design must be priced before Gate B',
                'unimplemented_controls': sorted(UNIMPLEMENTED_CONTROLS)}

    def limits(self, planned_output_bytes=0):
        """Run-directory limits in bytes and seconds."""
        return {'max_checkpoint_bytes': int(self.max_checkpoint_mib * (1 << 20)),
                'max_output_bytes': int(self.max_output_gib * (1 << 30)),
                'min_free_bytes': int(self.min_volume_free_gib * (1 << 30)),
                'planned_output_bytes': int(planned_output_bytes), 'max_wall_s': self.max_wall_s,
                'max_invocations': self.max_invocations, 'max_cumulative_wall_s': self.max_cumulative_wall_s}

    def preflight(self, images, triplets, *, current_rss_bytes=0, host_available_bytes=None, units=0):
        """Fail before any read if the declared bounds cannot hold together.

        Returns the planned components in bytes. ``planned_peak_bytes`` is the sum of everything this
        instrument can hold at once at these bounds, on top of the resident memory already in use; it must fit
        the RSS allowance and leave the host floor. Reader-internal buffers are represented only by the declared
        per-image payload bound, which is checked after each read and is NOT enforced inside an actual reader.
        """
        if images > self.max_images or triplets > self.max_triplets:
            raise ResourceBoundError(f'{images} images / {triplets} triplets exceed the declared bounds '
                                     f'{self.max_images} / {self.max_triplets}; repartition, do not sample')
        width = sum(len(BLOCKS[b]) for b in ('position', 'attention', 'relation', 'attention', 'relation'))
        capacity = max(self.capacity(arm) for arm in self.arms())
        variants = len(self.transform_blocks())
        checkpoint = int(self.max_checkpoint_mib * (1 << 20))
        parts = {
            'dense_feature_bytes': images * len(self.layers) * width * 8,
            # CSR arrays, the per-image array pairs they are assembled from, and the concatenation buffers
            'content_bytes_max': 3 * (self.max_content_nnz * 16) + (images + 1) * 8 + images * 200,
            # transforms of one split are cached together: every (block, variant) for all rows of the split
            'transformed_cache_bytes_max': images * 8 * (self.content_rank + sum(
                len(BLOCKS[b]) + len(NULLABLE[b]) for b, _ in self.transform_blocks() if b != 'content')),
            'arm_matrix_bytes_max': images * capacity * 8,
            'pair_feature_bytes_max': 3 * 2 * triplets * (capacity + 1) * 8,     # same, other, stacked copy
            'svd_work_bytes_max': images * (self.content_rank + 2) * 8 * 4 + self.max_content_nnz * 16,
            'score_list_bytes_max': 2 * triplets * 64,
            'reader_batch_bytes_declared': int(self.batch_rows * self.max_payload_mib_per_image * (1 << 20)),
            # stored bytes, the decoded arrays and (on write) the encoding buffer
            'checkpoint_bytes_max': 3 * checkpoint,
            'donor_and_ledger_bytes_max': images * 600 + triplets * 400,
            'tie_resolution_bytes_max': 1 << 20}
        planned = sum(parts.values())
        allowance = int(self.max_rss_gib * (1 << 30))
        output = (-(-images // self.batch_rows) * min(checkpoint, 2 * (parts['dense_feature_bytes']
                                                                         + self.max_content_nnz * 16) + (1 << 16))
                  + units * min(checkpoint, 4096 + 2 * 26 * triplets) + (4 << 20))
        out = {**parts, 'variants': variants, 'planned_peak_bytes': planned, 'current_rss_bytes': int(current_rss_bytes),
               'rss_allowance_bytes': allowance, 'planned_output_bytes': output,
               'host_available_bytes': host_available_bytes, 'max_rss_gib': self.max_rss_gib}
        if current_rss_bytes + planned > allowance:
            raise ResourceBoundError(f'Planned peak of {current_rss_bytes + planned} bytes exceeds the resident-memory '
                                     f'allowance of {allowance}; lower the declared bounds or repartition')
        if host_available_bytes is not None and (host_available_bytes - planned
                                                 < self.min_host_available_gib * (1 << 30)):
            raise ResourceBoundError('The planned peak would leave the host below its declared available-memory floor')
        if output > self.max_output_gib * (1 << 30):
            raise ResourceBoundError(f'Planned output of {output} bytes exceeds the declared output allocation')
        return out


# --------------------------------------------------------------------------- transforms
class DenseTransform:
    """Standardise one block with statistics of the training rows only.

    An undefined (NaN) nullable statistic becomes the training mean, i.e. 0, and
    its permanent indicator column becomes 1. A column without training
    variance carries no information and is set to 0. NaN in a non-nullable
    column is an error, never a value.
    """

    def __init__(self, block):
        names = BLOCKS[block]
        self.block, self.nullable = block, np.array([names.index(n) for n in NULLABLE[block]], dtype=int)
        self.required = np.setdiff1d(np.arange(len(names)), self.nullable)

    def _check(self, X):
        if np.isnan(X[:, self.required]).any():
            raise ValueError(f'Missing required {self.block} input reached a transform')

    def fit(self, X):
        self._check(X)
        if len(X) < 2:
            raise Unsupported('too_few_training_rows_for_transform')
        seen = np.isfinite(X)
        count = seen.sum(0)
        total = np.where(seen, X, 0.0).sum(0)
        self.mean = np.divide(total, count, out=np.zeros(X.shape[1]), where=count > 0)
        spread = np.where(seen, (X - self.mean) ** 2, 0.0).sum(0)
        self.sd = np.sqrt(np.divide(spread, count, out=np.zeros(X.shape[1]), where=count > 0))
        self.fit_rows = int(len(X))
        return self

    def apply(self, X):
        self._check(X)
        missing = ~np.isfinite(X)
        Z = np.divide(X - self.mean, self.sd, out=np.zeros(X.shape), where=(self.sd > 0) & ~missing)
        return np.hstack([Z, missing[:, self.nullable].astype(float)])


class ContentTransform:
    """Row-normalised sparse composition -> one fixed-rank projection fitted on training rows."""

    def __init__(self, rank):
        self.rank = rank

    @staticmethod
    def _unit(M):
        norm = np.sqrt(np.asarray(M.multiply(M).sum(1)).ravel())
        return sparse.diags(np.divide(1.0, norm, out=np.zeros(len(norm)), where=norm > 0)) @ M

    def fit(self, M):
        if min(M.shape) <= self.rank:
            raise Unsupported('content_rank_exceeds_training_support')
        M = self._unit(M.tocsr().astype(np.float64))
        _, s, vt = svds(M, k=self.rank, v0=np.full(min(M.shape), 1.0 / np.sqrt(min(M.shape))), tol=1e-10)
        order = np.argsort(-s)
        vt = vt[order]
        vt *= np.sign(vt[np.arange(len(vt)), np.abs(vt).argmax(1)])[:, None]
        self.components = vt
        P = M @ vt.T
        self.mean, self.sd = P.mean(0), P.std(0)
        self.fit_rows = int(M.shape[0])
        return self

    def apply(self, M):
        P = self._unit(M.tocsr().astype(np.float64)) @ self.components.T
        return np.divide(P - self.mean, self.sd, out=np.zeros(P.shape), where=self.sd > 0)


# --------------------------------------------------------------------------- stratum reassignment
DONOR_ATTEMPTS = 64


def stratum_donors(contract, uids, qualified, seed, tag):
    """A donor image for each qualified image, exchanged inside ledger strata between independent places.

    Null target: the family block carries nothing that links two captures of a place beyond their stratum.
    Images exchange only inside one city x role x fold x ledger stratum, as a bijection, so no block crosses a
    fold and the stratum's block multiset is exact. Two constraints make the donors independent:

    * a donor lies in a different dependence unit, hence a different place (the contract guarantees each
      place lies in one unit), so two captures of one place or unit never exchange;
    * the captures of one place receive donors from pairwise different dependence units, so a repeat pair
      is never handed two captures of another single place or of two neighbouring places (a whole-place
      exchange would keep the very signal the null is meant to remove).

    The exchange is found by a seeded, bounded randomised construction and verified. A group for which none is
    found in ``DONOR_ATTEMPTS`` attempts is reported infeasible as a whole: a partial exchange would change the
    stratum marginals. The bound makes this conservative, not exact, for hard groups.

    Returns ``(donor, reasons)``: index of the donor in ``uids`` or -1, and a reason per image.
    """
    groups, donor, reasons = {}, np.full(len(uids), -1), [None] * len(uids)
    unit = [contract.images[uid]['dependence_unit'] for uid in uids]
    place = [contract.images[uid]['place_id'] for uid in uids]
    for i, uid in enumerate(uids):
        row = contract.images[uid]
        if not qualified[i]:
            reasons[i] = 'block_unavailable'
        elif row['stratum'] is None:
            reasons[i] = 'no_ledger_stratum'
        else:
            groups.setdefault((row['city'], row['role'], row['fold'], row['stratum']), []).append(i)
    for key, members in groups.items():
        members.sort(key=lambda i: uids[i])                  # independent of stream order
        text = f'{seed}|{tag}|{"|".join(map(str, key))}'.encode()
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(text).digest()[:8], 'little'))
        found = None
        for _ in range(DONOR_ATTEMPTS if len({unit[i] for i in members}) > 1 else 0):
            free = {}
            for i in rng.permutation(members):
                free.setdefault(unit[i], []).append(int(i))
            given, found = {}, {}
            # places with most captures first: they are the hardest to serve
            for i in sorted(rng.permutation(members), key=lambda i: -sum(place[j] == place[i] for j in members)):
                allowed = [u for u, rest in free.items() if rest and u != unit[i] and u not in given.get(place[i], ())]
                if not allowed:
                    found = None
                    break
                # prefer the unit with most blocks left, so no unit is stranded with only itself to serve
                most = max(len(free[u]) for u in allowed)
                chosen = [u for u in allowed if len(free[u]) == most][int(rng.integers(sum(len(free[u]) == most for u in allowed)))]
                found[int(i)] = free[chosen].pop()
                given.setdefault(place[i], set()).add(chosen)
            if found is not None:
                break
        if found is None:
            why = 'singleton_stratum' if len(members) == 1 else 'infeasible_stratum:no_independent_exchange'
            for i in members:
                reasons[i] = why
            continue
        for i, d in found.items():
            donor[i] = d
    return donor, reasons


def structure_name(block):
    return block + STRUCTURE
