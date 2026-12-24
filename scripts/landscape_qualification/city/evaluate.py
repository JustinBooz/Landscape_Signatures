"""Bounded pair-margin evaluation over ledger triplets, with resumable units.

For a triplet (anchor, true repeat, matched other place) a fixed readout scores
how alike two images are. The PROPOSED primary quantity is the held-out
training-standardised repeat margin (design.ESTIMAND); win rate and the raw
log-odds margin are labelled secondary diagnostics. Only ledger pairs are ever
scored: there is no city-wide pair matrix.

NO INFERENTIAL INTERVAL IS PRODUCED. Triplets share repeats, controls, donors
and training fits, and no reviewed design covers that dependence. Summaries
carry point values, an audit of the dependence structure and
``uncertainty: withheld``. ``component_interval`` is a proposal for review; it
is not called by ``run``. Nothing here supports a positive, null or
resolvability claim.

Every arm of one city x layer is fitted and evaluated on identical triplets.
A fit that does not converge, or whose score scale is degenerate, yields an
unsupported unit with a counted reason and no number. Cities are never pooled.
"""
from __future__ import annotations

import hashlib
import json
import resource
import time

import numpy as np
from scipy import sparse

from .adapter import AVAILABLE, CityStream
from .contract import EVALUATION, Admission, digest
from .design import (ESTIMAND, UNIMPLEMENTED_CONTROLS, ContentTransform, DenseTransform, ResourceBoundError,
                     Unsupported, stratum_donors, structure_name)
from .features import BLOCKS, STRUCTURE, image_blocks
from .receipts import OperationTimer, RunDirectory, code_hashes, host_available_bytes, runtime

DENSE = ('position', 'attention', 'relation', 'attention' + STRUCTURE, 'relation' + STRUCTURE)
MEMBERS = ('anchor', 'repeat', 'control')
WITHHELD = {'status': 'withheld',
            'reason': 'no reviewed design for shared repeats, controls, donors and overlapping training fits'}


def fit_readout(X, y, l2, max_iter, tol=1e-9):
    """L2-penalised logistic regression by Newton steps; the intercept is not penalised."""
    n, d = X.shape
    Xb = np.hstack([X, np.ones((n, 1))])
    penalty = np.diag(np.r_[np.full(d, l2), 1e-10])
    w, converged, iterations = np.zeros(d + 1), False, 0
    for iterations in range(1, max_iter + 1):
        p = 1.0 / (1.0 + np.exp(-np.clip(Xb @ w, -35, 35)))
        step = np.linalg.solve((Xb.T * (p * (1 - p))) @ Xb / n + penalty, Xb.T @ (p - y) / n + penalty @ w)
        w -= step
        if np.abs(step).max() < tol:
            converged = True
            break
    return w, {'converged': bool(converged and np.isfinite(w).all()), 'iterations': iterations}


def standardised_margins(train_same, train_other, test_same, test_other):
    """The proposed estimand (design.ESTIMAND): held-out score margins in units of the training score spread.

    tau = sqrt((var(train_same) + var(train_other)) / 2) with population variances; margin = (test_same -
    test_other) / tau. Uses no held-out value in the scale. Raises Unsupported if the scale is degenerate.
    """
    tau = float(np.sqrt((np.var(train_same) + np.var(train_other)) / 2))
    if not np.isfinite(tau) or tau <= 0:
        raise Unsupported('degenerate_training_score_scale')
    return (np.asarray(test_same, float) - np.asarray(test_other, float)) / tau, tau


def dependence_components(unit_sets):
    """Component label per triplet when triplets sharing any dependence unit are joined."""
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for units in unit_sets:
        units = list(units)
        for other in units[1:]:
            parent[find(other)] = find(units[0])
    roots = [find(next(iter(units))) for units in unit_sets]
    names = {root: i for i, root in enumerate(dict.fromkeys(roots))}
    return np.array([names[root] for root in roots], dtype=int)


def component_interval(values, components, n_boot, seed, min_components=20):
    """PROPOSAL FOR REVIEW, not used by ``run``: percentile interval resampling whole dependence components.

    Components must come from ``dependence_components`` over every unit a triplet touches (anchor, repeat,
    control and any donor). It is conditional on the fitted readouts, so it does not cover overlap of training
    fits; that needs a priced refit design. With fewer than ``min_components`` components it declines.
    """
    values, components = np.asarray(values, float), np.asarray(components)
    names, index = np.unique(components, return_inverse=True)
    if len(names) < min_components:
        return {'status': 'unresolved', 'reason': 'too_few_independent_components', 'components': int(len(names))}
    total, count = np.bincount(index, values), np.bincount(index).astype(float)
    rng, boot = np.random.default_rng(seed), np.empty(n_boot)
    for start in range(0, n_boot, 64):                       # bounded batches of resampling indices
        draws = rng.integers(0, len(names), (min(64, n_boot - start), len(names)))
        boot[start:start + len(draws)] = total[draws].sum(1) / count[draws].sum(1)
    low, high = np.percentile(boot, [2.5, 97.5])
    return {'status': 'proposal_only', 'estimate': float(values.mean()), 'low': float(low), 'high': float(high),
            'components': int(len(names)), 'conditional_on': 'fitted readouts'}


def _win(margins):
    margins = np.asarray(margins, float)
    return (margins > 0) + 0.5 * (margins == 0)


def _guard_memory(roster):
    """Observed after each batch and unit: process peak against its allowance, host against its floor."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 20)
    if peak > roster.max_rss_gib:
        raise ResourceBoundError(f'Peak resident memory {peak:.2f} GiB exceeds the declared {roster.max_rss_gib} GiB')
    available = host_available_bytes()
    if available is not None and available < roster.min_host_available_gib * (1 << 30):
        raise ResourceBoundError('Host available memory fell below the declared floor; stopping at a checkpoint')


# --------------------------------------------------------------------------- features
def extract_features(stream, run, uids, roster, n_atoms, timer):
    """Stream the images once in bounded, checkpointed batches into compact block matrices."""
    n = len(uids)
    dense = {(layer, name): np.full((n, len(BLOCKS[name.replace(STRUCTURE, '')])), np.nan)
             for layer in roster.layers for name in DENSE}
    status, content, nnz = [None] * n, [None] * n, 0
    for start in range(0, n, roster.batch_rows):
        chunk = uids[start:start + roster.batch_rows]
        key, inputs = f'batch_{start // roster.batch_rows:06d}', {'uids': chunk, 'seed': roster.seed}
        with timer.stage('read_back', rows=len(chunk)):
            saved = run.load_arrays('features', key, inputs)
        if saved is None:
            images = stream.read(chunk)
            with timer.stage('features', rows=len(chunk)):
                blocks = [image_blocks(image, layers=roster.layers, seed=roster.seed) for image in images]
            del images
            saved = {'status': np.array(json.dumps([b['status'] for b in blocks]))}
            pointers, atoms, values = [0], [], []
            for block in blocks:
                if block['content'] is not None:
                    atoms.append(block['content'][0])
                    values.append(block['content'][1])
                pointers.append(pointers[-1] + (0 if block['content'] is None else len(block['content'][0])))
            saved.update(content_indptr=np.array(pointers), content_atoms=np.concatenate(atoms or [np.zeros(0, int)]),
                         content_values=np.concatenate(values or [np.zeros(0)]))
            for (layer, name), matrix in dense.items():
                saved[f'L{layer}/{name}'] = np.array([
                    np.full(matrix.shape[1], np.nan) if b['layers'][layer][name] is None else b['layers'][layer][name]
                    for b in blocks])
            with timer.stage('checkpoint_write', rows=len(chunk)):
                run.store_arrays('features', key, inputs, saved)
        chunk_status = json.loads(str(saved['status']))
        pointers = saved['content_indptr']
        nnz += int(pointers[-1])
        if nnz > roster.max_content_nnz:
            raise ResourceBoundError(f'Content nonzeros exceed the declared bound {roster.max_content_nnz}')
        for i, row_status in enumerate(chunk_status):
            status[start + i] = row_status
            if row_status['content'] == AVAILABLE:
                content[start + i] = (saved['content_atoms'][pointers[i]:pointers[i + 1]],
                                      saved['content_values'][pointers[i]:pointers[i + 1]])
        for (layer, name), matrix in dense.items():
            matrix[start:start + len(chunk)] = saved[f'L{layer}/{name}']
        _guard_memory(roster)
    lengths = [0 if c is None else len(c[0]) for c in content]
    indptr = np.r_[0, np.cumsum(lengths)]
    if any(c is not None and len(c[0]) and c[0].max() >= n_atoms for c in content):
        raise ValueError('Content atom id outside the bound dictionary')
    matrix = sparse.csr_matrix((np.concatenate([c[1] for c in content if c is not None] or [np.zeros(0)]),
                                np.concatenate([c[0] for c in content if c is not None] or [np.zeros(0, int)]),
                                indptr), shape=(n, n_atoms))
    return dense, matrix, status


# --------------------------------------------------------------------------- one city x layer
class LayerDesign:
    """Blocks, common support and stratum donors of one layer; transforms cached per split."""

    def __init__(self, contract, roster, uids, dense, content, status, layer, timer=None):
        self.contract, self.roster, self.uids, self.layer = contract, roster, uids, layer
        self.dense, self.content = dense, content
        self.reasons = []
        for row in status:
            bad = [f'{name}:{row[name]}' for name in ['content'] + [f'L{layer}/{b}' for b in DENSE]
                   if row[name] != AVAILABLE]
            self.reasons.append(bad[0].replace(f'L{layer}/', '') if bad else None)
        base = np.array([r is None for r in self.reasons])
        self.donor, self.infeasible_strata = np.full(len(uids), -1), 0
        if 'stratum' in roster.control_kinds:
            if timer is None:
                self.donor, why = stratum_donors(contract, uids, base, roster.seed, f'L{layer}')
            else:
                with timer.stage('donor_construction', rows=len(uids)):
                    self.donor, why = stratum_donors(contract, uids, base, roster.seed, f'L{layer}')
            strata = set()
            for i, reason in enumerate(why):
                if base[i] and reason:
                    self.reasons[i] = 'stratum_control:' + reason
                    row = contract.images[uids[i]]
                    strata.add((row['city'], row['role'], row['fold'], row['stratum']))
            self.infeasible_strata = len(strata)
        self.supported = np.array([r is None for r in self.reasons])
        self._cache = {}

    def _rows(self, block, variant, rows):
        if block == 'content':
            return self.content[rows]
        if variant == 'stratum':
            return self.dense[(self.layer, block)][self.donor[rows]]
        return self.dense[(self.layer, structure_name(block) if variant == 'structure' else block)][rows]

    def transformed(self, split, block, variant, train_rows, rows, timer):
        """Fit on the training rows of this split only; identical fits are reused across arms."""
        key = (split, block, variant)
        if key not in self._cache:
            with timer.stage('transform_fit', rows=len(train_rows)):
                try:
                    transform = (ContentTransform(self.roster.content_rank) if block == 'content' else
                                 DenseTransform(block)).fit(self._rows(block, variant, train_rows))
                    self._cache[key] = transform.apply(self._rows(block, variant, rows))
                except Unsupported as error:
                    self._cache[key] = error
        if isinstance(self._cache[key], Unsupported):
            raise self._cache[key]
        return self._cache[key]

    def release(self, split):
        self._cache = {k: v for k, v in self._cache.items() if k[0] != split}


def _evaluate_arm(design, split, arm, components, train, test, timer):
    """Held-out margins of the test triplets under one arm. ``train``/``test`` hold member row indices (n, 3)."""
    roster = design.roster
    rows = np.unique(np.concatenate([train.ravel(), test.ravel()]))
    train_rows = np.unique(train.ravel())
    Z = np.hstack([design.transformed(split, block, variant, train_rows, rows, timer)
                   for block, variant in components])
    if Z.shape[1] != roster.capacity(arm):
        raise AssertionError('Arm width differs from its declared capacity')
    where = np.searchsorted(rows, train)
    with timer.stage('readout_fit', rows=len(train)):
        same = np.abs(Z[where[:, 0]] - Z[where[:, 1]])
        other = np.abs(Z[where[:, 0]] - Z[where[:, 2]])
        w, convergence = fit_readout(np.vstack([same, other]), np.r_[np.ones(len(train)), np.zeros(len(train))],
                                     roster.l2, roster.max_iter)
    if not convergence['converged']:
        raise Unsupported('readout_not_converged')
    with timer.stage('evaluate', rows=len(test)):
        test_same, test_other, where = [], [], np.searchsorted(rows, test)
        for start in range(0, len(test), roster.pair_batch):
            part = where[start:start + roster.pair_batch]
            test_same += (np.abs(Z[part[:, 0]] - Z[part[:, 1]]) @ w[:-1]).tolist()
            test_other += (np.abs(Z[part[:, 0]] - Z[part[:, 2]]) @ w[:-1]).tolist()
        margins, tau = standardised_margins(same @ w[:-1], other @ w[:-1], test_same, test_other)
    if not np.isfinite(margins).all():
        raise Unsupported('nonfinite_margin')
    return {'status': 'completed', 'capacity': int(Z.shape[1]), 'convergence': convergence,
            'train_triplets': int(len(train)), 'test_triplets': int(len(test)),
            'transform_fit_images': int(len(train_rows)), 'training_score_scale': tau,
            'standardised_margins': margins.tolist(),
            'raw_logit_margins': (np.asarray(test_same) - np.asarray(test_other)).tolist(),
            # Identity of the fitted readout (training rows only); lets a reviewer detect any test-row influence.
            'readout_sha256': hashlib.sha256(np.round(w, 9).tobytes()).hexdigest()}


#: Runtime observations kept out of the bound summary so that a resumed run reproduces it byte for byte.
_VOLATILE = ('current_rss_bytes', 'host_available_bytes')


def run(source, admission, roster, out_dir, *, timer=None):
    """Execute or resume the complete roster for one admission. Unsupported outcomes are explicit.

    One call is one invocation: no step is retried inside it. Interrupted work is continued by a later call on
    the same directory, which the run directory counts against the declared replay and cumulative-time limits.
    """
    if not isinstance(admission, Admission):
        raise PermissionError('run needs an Admission produced by Approval.admit')
    admission.verify()
    if EVALUATION in admission.roles:
        raise PermissionError('Held-out evaluation rows need a frozen roster; this instrument is provisional')
    contract = admission.contract
    timer = timer or OperationTimer('synthetic' if source.binding().get('synthetic') is True else 'unqualified')
    with timer.stage('preflight'):
        stream = CityStream(source, admission, batch_rows=roster.batch_rows, timer=timer,
                            max_payload_bytes=int(roster.max_payload_mib_per_image * (1 << 20)))
        n_atoms = stream.bound['dictionary_size']
        triplets = [t for t in contract.usable if contract.images[t['anchor']]['role'] in admission.roles]
        # Shard order keeps one verified shard open at a time in the real reader; results are indexed by image_uid.
        uids = sorted(stream.triplet_images(triplets),
                      key=lambda u: (contract.images[u]['embedding_file'], contract.images[u]['array_row']))
        declared = roster.operations(contract, admission.roles)
        allocation = roster.preflight(
            len(uids), len(triplets), units=declared['units'], host_available_bytes=host_available_bytes(),
            current_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)

    def bound():
        return {'code': code_hashes(), 'runtime': runtime(), 'admission': admission.binding(),
                'source': source.binding(), 'roster': roster.as_dict()}
    with timer.stage('open'):
        run_dir = RunDirectory(out_dir, bound(), drift=bound, limits=roster.limits(allocation['planned_output_bytes']))
    try:
        summary = _run(stream, run_dir, admission, roster, triplets, uids, n_atoms, timer)
        summary['allocation_ceiling'] = {k: v for k, v in allocation.items() if k not in _VOLATILE}
        with timer.stage('checkpoint_write', key='summary'):
            run_dir.store_json('summary', 'summary', {'roster': roster.digest}, summary)
        with timer.stage('publication'):
            source_declares = getattr(source, 'source_operations', None)
            report = {**timer.report(), 'invocation': run_dir.invocation,
                      'prior_invocations': run_dir.prior_invocations, 'prior_wall_s_charged': run_dir.prior_wall_s,
                      'stages_still_open_when_written': ['publication', 'closure'],
                      'max_catalogue_images_held': stream.max_held, 'batch_rows': roster.batch_rows,
                      'max_payload_bytes_seen': stream.max_payload_seen, 'access': stream.access,
                      'drift_checks': run_dir.drift_checks + 1, 'run_directory_io_before_publication': dict(run_dir.io),
                      'allocation': allocation, 'host_available_bytes_at_end': host_available_bytes(),
                      'source_accounting': dict(getattr(source, 'accounting', {})),
                      'source_operations_declared': None if source_declares is None else source_declares(len(uids)),
                      'outside_this_report': ['interpreter start and imports', 'contract and approval loading',
                                              'source construction unless the source accounts for it',
                                              'the publication and closure stages themselves']}
            run_dir.publish_timing(report)
    finally:
        with timer.stage('closure'):
            run_dir.close()
    return summary


def _run(stream, run_dir, admission, roster, triplets, uids, n_atoms, timer):
    contract = admission.contract
    position = {uid: i for i, uid in enumerate(uids)}
    dense, content, status = extract_features(stream, run_dir, uids, roster, n_atoms, timer)
    unit_of = [contract.images[uid]['dependence_unit'] for uid in uids]
    arms, summary = roster.arms(), {
        'schema': 'landscape_qualification.city_summary/1-provisional', 'roster_state': roster.state,
        'roster_sha256': roster.digest, 'admission': admission.binding(), 'binding_sha256': run_dir.binding_sha256,
        'estimand': ESTIMAND, 'uncertainty': WITHHELD,
        'operations_declared': roster.operations(contract, admission.roles), 'population': contract.population(),
        'pair_balance': contract.balance, 'cities': {},
        'scope': 'Engineering qualification output on a synthetic stand-in or development rows. Point values of a '
                 'proposed estimand, no interval, no effect threshold, no scientific claim.'}
    for layer in roster.layers:
        design = LayerDesign(contract, roster, uids, dense, content, status, layer, timer)
        members = np.array([[position[t[m]] for m in MEMBERS] for t in triplets]).reshape(-1, 3)
        usable = design.supported[members].all(1) if len(members) else np.zeros(0, bool)
        for city in contract.cities:
            entry = summary['cities'].setdefault(city, {'layers': {}})
            mine = np.array([t['city'] == city for t in triplets], dtype=bool)
            excluded = {}
            for i in np.flatnonzero(mine & ~usable):
                reason = next(design.reasons[j] for j in members[i] if design.reasons[j])
                excluded[reason] = excluded.get(reason, 0) + 1
            folds = np.array([t['fold'] for t in triplets])
            splits = {f'fold_{k}': (mine & usable & (folds != k), mine & usable & (folds == k))
                      for k in range(contract.n_folds)}
            if roster.transfer:
                for other in contract.cities:
                    if other != city:        # trained here, described there; never a city-level replicate
                        theirs = np.array([t['city'] == other for t in triplets], dtype=bool)
                        splits[f'transfer_to_{other}'] = (mine & usable, theirs & usable)
            results = {}
            for split, (train_mask, test_mask) in splits.items():
                tested = np.flatnonzero(test_mask)
                train_ids = [triplets[i]['triplet_id'] for i in np.flatnonzero(train_mask)]
                test_ids = [triplets[i]['triplet_id'] for i in tested]
                anchors = {unit_of[members[i, 0]] for i in tested}
                reason = ('too_few_training_triplets' if len(train_ids) < roster.min_train_triplets else
                          'too_few_test_triplets' if len(test_ids) < roster.min_test_triplets else
                          'too_few_test_dependence_units' if len(anchors) < roster.min_test_units else None)
                for arm, components in arms.items():
                    key = f'{city}__L{layer}__{split}__{arm}'
                    inputs = {'train': digest(train_ids), 'test': digest(test_ids), 'components': components}
                    with timer.stage('unit_read'):         # probe, bounded read, digest check and JSON decode
                        result = run_dir.load_json('units', key, inputs)
                    if result is None:
                        counts = {'train_triplets': len(train_ids), 'test_triplets': len(test_ids)}
                        if reason:
                            result = {'status': 'unsupported', 'reason': reason, **counts}
                        else:
                            try:
                                result = _evaluate_arm(design, split, arm, components, members[train_mask],
                                                       members[test_mask], timer)
                            except Unsupported as error:
                                result = {'status': 'unsupported', 'reason': str(error), **counts}
                        with timer.stage('checkpoint_write', key=key):
                            run_dir.store_json('units', key, inputs, result)
                        _guard_memory(roster)
                    stratum = any(variant == 'stratum' for _, variant in components)
                    touched = [{unit_of[j] for j in members[i]} | ({unit_of[design.donor[j]] for j in members[i]}
                                                                    if stratum else set()) for i in tested]
                    results[(split, arm)] = (result, test_ids, touched)
                design.release(split)
            with timer.stage('summary'):
                entry['layers'][f'L{layer}'] = _summarise(results, roster, contract, {
                    'triplets': int(mine.sum()), 'triplets_on_common_support': int((mine & usable).sum()),
                    'triplets_excluded': excluded, 'infeasible_or_unqualified_strata': design.infeasible_strata})
    return summary


def _audit(touched):
    """How far the held-out triplets are from independent observations."""
    if not touched:
        return {'triplets': 0}
    components = dependence_components(touched)
    sizes = np.bincount(components)
    return {'triplets': len(touched), 'dependence_units_touched': len(set().union(*touched)),
            'independent_components': int(len(sizes)), 'largest_component_triplets': int(sizes.max())}


def _summarise(results, roster, contract, support):
    """Out-of-fold and transfer point summaries per arm and contrast. Unsupported stays unsupported."""
    groups = {'out_of_fold': [f'fold_{k}' for k in range(contract.n_folds)]}
    groups.update({s: [s] for s, _ in results if s.startswith('transfer_to_')})
    out = {'support': support, 'summaries': {}}
    for name, splits in groups.items():
        collected, failed = {}, {}
        for arm in roster.arms():
            parts = [results[(s, arm)] for s in splits]
            bad = sorted({f"{s}:{p[0]['reason']}" for s, p in zip(splits, parts) if p[0]['status'] != 'completed'})
            if bad:
                failed[arm] = bad
            else:
                collected[arm] = {'d': np.concatenate([p[0]['standardised_margins'] for p in parts]),
                                  'raw': np.concatenate([p[0]['raw_logit_margins'] for p in parts]),
                                  'ids': [t for p in parts for t in p[1]], 'touched': [u for p in parts for u in p[2]]}
        block = {'arms': {}, 'contrasts': [], 'uncertainty': WITHHELD}
        for arm in roster.arms():
            if arm in failed:
                block['arms'][arm] = {'status': 'unsupported', 'reasons': failed[arm]}
                continue
            got = collected[arm]
            block['arms'][arm] = {
                'status': 'completed', 'capacity': roster.capacity(arm), 'triplets': len(got['ids']),
                'standardised_margin_mean': float(got['d'].mean()),
                'secondary_diagnostics': {'win_rate': float(_win(got['raw']).mean()),
                                          'raw_logit_margin_mean': float(got['raw'].mean())},
                'dependence_audit': _audit(got['touched'])}
        for control, why in UNIMPLEMENTED_CONTROLS.items():
            block['arms'][control] = {'status': 'unimplemented', 'reason': why}
        for contrast in roster.contrasts():
            arm, reference = contrast['arm'], contrast['reference']
            if arm in failed or reference in failed:
                block['contrasts'].append({**contrast, 'status': 'unsupported',
                                           'reasons': failed.get(arm, []) + failed.get(reference, [])})
                continue
            if collected[arm]['ids'] != collected[reference]['ids']:
                raise AssertionError('Paired arms were evaluated on different triplets')
            joint = [a | b for a, b in zip(collected[arm]['touched'], collected[reference]['touched'])]
            block['contrasts'].append({
                **contrast, 'status': 'completed', 'triplets': len(joint),
                'identical_capacity': roster.capacity(arm) == roster.capacity(reference),
                'standardised_margin_difference': float((collected[arm]['d'] - collected[reference]['d']).mean()),
                'secondary_diagnostics': {'win_rate_difference': float(
                    (_win(collected[arm]['raw']) - _win(collected[reference]['raw'])).mean())},
                'dependence_audit': _audit(joint), 'uncertainty': WITHHELD})
        out['summaries'][name] = block
    return out
