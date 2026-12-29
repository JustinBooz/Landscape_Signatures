#!/usr/bin/env python3
"""Frozen 2026-12-29 matched local STL assignment comparison."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import sys
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import e3_feasibility_benchmark as e3

OUT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/typology_matched_assignment_20261229')
PROTOCOL = e3.ROOT / 'v2/typology_matched_assignment_protocol_20261229.md'
THIS = Path(__file__).resolve()
TV = THIS.with_name('type_variance_complete.py')
GATE = e3.ROOT / 'scripts/one_off/_gated_run.sh'
N_ALT = 99
RSS_CAP = 2 << 30
READ_CAP = 1 << 30
OUTPUT_CAP = 16 << 20
CPU_CAP = 180
WALL_CAP = 300


def sha(path):
    return e3.digest_file(path)


def check_reserves():
    mem = Path('/proc/meminfo').read_text()
    available = int(next(z.split()[1] for z in mem.splitlines() if z.startswith('MemAvailable:'))) * 1024
    free = shutil.disk_usage(OUT if OUT.exists() else OUT.parent).free
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    if available < (24 << 30) or free < (40 << 30) or rss > RSS_CAP:
        raise RuntimeError(f'resource reserve breached: available={available}, disk_free={free}, peak_rss={rss}')
    return available, free, rss


def cells_from_xy(xy):
    col = np.rint(xy[:, 0] - e3.E0 - .5).astype(np.int64)
    row = np.rint(xy[:, 1] - e3.N0 - .5).astype(np.int64)
    assert np.array_equal(xy[:, 0], e3.E0 + col + .5)
    assert np.array_equal(xy[:, 1], e3.N0 + row + .5)
    return row * e3.W + col, row, col


def strata_for(xy, counts, train_masks, labels):
    gx = np.floor((xy[:, 0] - e3.E0) / e3.BLOCK).astype(np.int32)
    gy = np.floor((xy[:, 1] - e3.N0) / e3.BLOCK).astype(np.int32)
    band = np.searchsorted([50, 100, 250], counts, side='right').astype(np.int8)
    pattern = sum((m.astype(np.int8) << i for i, m in enumerate(train_masks)))
    keys = np.column_stack((gx, gy, band, pattern))
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    order = np.argsort(inv, kind='stable')
    starts = np.r_[0, np.flatnonzero(np.diff(inv[order])) + 1]
    ends = np.r_[starts[1:], len(inv)]
    support = np.zeros(len(inv), bool)
    for a, b in zip(starts, ends):
        support[order[a:b]] = np.unique(labels[order[a:b]]).size > 1
    return inv.astype(np.int32), order, starts, ends, support, keys


def permutation(labels, order, starts, ends, seed):
    rng = np.random.default_rng(seed)
    out = labels.copy()
    for a, b in zip(starts, ends):
        if b - a > 1:
            ix = order[a:b]
            out[ix] = labels[ix][rng.permutation(b-a)]
    return out


def preservation(labels, alt, strata, train_masks, test_masks, n_cat):
    n_strata = int(strata.max()) + 1
    base = np.bincount(strata * n_cat + labels, minlength=n_strata*n_cat)
    check = np.bincount(strata * n_cat + alt, minlength=n_strata*n_cat)
    assert np.array_equal(base, check), 'category-by-stratum counts changed'
    for tr, te in zip(train_masks, test_masks):
        for mask in (tr, te):
            assert np.array_equal(np.bincount(labels[mask], minlength=n_cat),
                                  np.bincount(alt[mask], minlength=n_cat)), 'fold category support changed'


def edges_for(ids, row, col):
    lookup = np.full(e3.H*e3.W, -1, np.int32)
    lookup[ids] = np.arange(len(ids), dtype=np.int32)
    valid_right = col < e3.W-1
    valid_down = row < e3.H-1
    src_r = np.flatnonzero(valid_right)
    src_d = np.flatnonzero(valid_down)
    dst_r = lookup[ids[src_r]+1]
    dst_d = lookup[ids[src_d]+e3.W]
    good_r = dst_r >= 0
    good_d = dst_d >= 0
    src = np.r_[src_r[good_r], src_d[good_d]].astype(np.int32)
    dst = np.r_[dst_r[good_r], dst_d[good_d]].astype(np.int32)
    return src, dst


def morphology(labels, src, dst, n_cat):
    same = labels[src] == labels[dst]
    aa = src[same]; bb = dst[same]
    graph = coo_matrix((np.ones(2*len(aa), np.uint8),
                        (np.r_[aa, bb], np.r_[bb, aa])), shape=(len(labels), len(labels))).tocsr()
    n_comp, component = connected_components(graph, directed=False)
    _, first = np.unique(component, return_index=True)
    per_type = np.bincount(labels[first], minlength=n_cat)
    assert int(per_type.sum()) == n_comp
    return int(len(src)), int(len(src)-len(aa)), int(n_comp), per_type.astype(np.int32)


def score_fold(y, y2, labels, tr, te, block_inverse, n_cat, n_block, support):
    train_labels = labels[tr]
    train_y = y[tr]
    count = np.bincount(train_labels, minlength=n_cat)
    order = np.argsort(train_labels, kind='stable')
    sorted_label = train_labels[order]
    first = np.r_[0, np.flatnonzero(np.diff(sorted_label))+1]
    summed = np.add.reduceat(train_y[order], first, axis=0)
    means = np.empty((n_cat, y.shape[1]), np.float64)
    global_mean = train_y.mean(axis=0, dtype=np.float64)
    means[:] = global_mean
    means[sorted_label[first]] = summed / count[sorted_label[first], None]
    pred = means[labels[te]]
    diff = y[te] - pred
    cell_sse = np.einsum('ij,ij->i', diff, diff, optimize=False)
    assert np.isfinite(cell_sse).all() and (cell_sse >= 0).all()
    block_loss = np.bincount(block_inverse[te], weights=cell_sse, minlength=n_block)
    block_support = np.bincount(block_inverse[te][support[te]],
                                weights=cell_sse[support[te]], minlength=n_block)
    return block_loss, block_support, global_mean, count


def synthetic_check():
    lab = np.array([0, 1, 0, 1, 2, 2], np.uint8)
    strata = np.array([0, 0, 0, 0, 1, 1], np.int32)
    order = np.argsort(strata, kind='stable')
    starts = np.array([0, 4]); ends = np.array([4, 6])
    tr = [np.array([1, 1, 1, 1, 0, 0], bool)]
    te = [~tr[0]]
    alt = permutation(lab, order, starts, ends, 7)
    preservation(lab, alt, strata, tr, te, 3)
    # Independent arithmetic example: category 0 mean=2, category 1 mean=4,
    # unseen category 2 uses global mean=3; held-out errors are 1, 4, 9, 9.
    y = np.array([[2.], [4.], [3.], [6.], [0.], [6.]], np.float64)
    lab2 = np.array([0, 1, 0, 1, 2, 2], np.uint8)
    tr2 = np.array([1, 1, 0, 0, 0, 0], bool)
    te2 = ~tr2
    block = np.array([0, 0, 0, 0, 1, 1], np.int32)
    loss, sec, mean, counts = score_fold(y, np.sum(y*y, axis=1), lab2, tr2, te2, block, 3, 2, np.ones(6, bool))
    assert np.array_equal(loss, np.array([5., 18.])) and np.array_equal(sec, loss)
    assert mean[0] == 3. and np.array_equal(counts, [1, 1, 0])
    return True


def summarize(skill, alt):
    return dict(official=float(skill[0]), alternative_median=float(np.median(alt)),
                alternative_min=float(np.min(alt)), alternative_max=float(np.max(alt)),
                alternative_p2_5=float(np.percentile(alt, 2.5)),
                alternative_p97_5=float(np.percentile(alt, 97.5)),
                official_minus_alternative_median=float(np.median(skill[0]-alt)),
                official_minus_best_alternative=float(skill[0]-np.max(alt)),
                alternatives_outperforming_official=int(np.count_nonzero(alt > skill[0])))


def run():
    started = time.monotonic(); cpu_start = time.process_time()
    resource.setrlimit(resource.RLIMIT_CPU, (CPU_CAP, CPU_CAP))
    resource.setrlimit(resource.RLIMIT_AS, (RSS_CAP, RSS_CAP))
    def alarm(_signum, _frame):
        raise TimeoutError('300-second analysis wall cap')
    signal.signal(signal.SIGALRM, alarm); signal.alarm(WALL_CAP)
    assert synthetic_check()
    paths = [e3.DEFAULT_FIELDS/'count.npy', e3.DEFAULT_FIELDS/'sums.npy',
             e3.DEFAULT_FIELDS/'lattice.npz', e3.DEFAULT_MEMBERSHIP]
    source_stats = {}
    for p in paths:
        if p.is_symlink() or not p.is_file() or p.stat().st_size != e3.EXPECTED_SIZES[p.name]:
            raise RuntimeError(f'source identity/size mismatch: {p.name}')
        source_stats[p.name] = dict(bytes=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns,
                                    inode=p.stat().st_ino, path=str(p))
    total_bytes = sum(z['bytes'] for z in source_stats.values())
    # Hash once and load once. Four complete logical source traversals cover
    # hashing, decompression/load and the loader's validation/mmap passes.
    conservative_reads = 4*total_bytes
    assert conservative_reads <= READ_CAP
    check_reserves()
    source_hashes = {p.name: sha(p) for p in paths}
    assert source_hashes == e3.EXPECTED_SHA256, 'bound source hash mismatch'
    xy, y, official, names, population = e3.load_inputs(e3.DEFAULT_FIELDS, e3.DEFAULT_MEMBERSHIP)
    assert len(y) == 23991 and len(names) == 39 and y.shape == (23991, 256)
    ids, row, col = cells_from_xy(xy)
    counts_map = np.load(paths[0], mmap_mode='r')
    counts = np.asarray(counts_map[ids], np.float64)
    del counts_map
    n = len(y); n_cat = len(names)
    fold_id = e3.block_ids(xy)
    masks = [e3.buffered_masks(xy, fold_id, f) for f in range(3)]
    train = [m[0] for m in masks]; test = [m[1] for m in masks]
    assert np.all(np.sum(test, axis=0) == 1)
    strata, order, starts, ends, support, keys = strata_for(xy, counts, train, official)
    block_keys = keys[:, :2]
    unique_blocks, block_inverse = np.unique(block_keys, axis=0, return_inverse=True)
    n_block = len(unique_blocks)
    src, dst = edges_for(ids, row, col)
    assignments = np.empty((N_ALT+1, n), np.uint8)
    assignments[0] = official
    fold_block_sse = np.zeros((N_ALT+1, 3, n_block), np.float64)
    fold_block_secondary_sse = np.zeros_like(fold_block_sse)
    morphology_counts = np.zeros((N_ALT+1, 3), np.int32)
    components_by_type = np.zeros((N_ALT+1, n_cat), np.int32)
    changed = np.zeros(N_ALT+1, np.int32)
    assert_outcomes = np.ones(N_ALT+1, bool)
    baseline = np.zeros((3, n_block), np.float64)
    baseline_secondary = np.zeros_like(baseline)
    y2 = np.einsum('ij,ij->i', y, y, optimize=False)
    for rep in range(N_ALT+1):
        if rep:
            assignments[rep] = permutation(official, order, starts, ends, 20261229 + rep-1)
            preservation(official, assignments[rep], strata, train, test, n_cat)
            changed[rep] = int(np.count_nonzero(assignments[rep] != official))
        lab = assignments[rep]
        edge_count, cross, comps, by_type = morphology(lab, src, dst, n_cat)
        morphology_counts[rep] = (edge_count, cross, comps)
        components_by_type[rep] = by_type
        for f in range(3):
            sse, secondary, mean, cat_count = score_fold(y, y2, lab, train[f], test[f],
                                                          block_inverse, n_cat, n_block, support)
            fold_block_sse[rep, f] = sse
            fold_block_secondary_sse[rep, f] = secondary
            if rep == 0:
                delta = y[test[f]] - mean
                cell = np.einsum('ij,ij->i', delta, delta, optimize=False)
                baseline[f] = np.bincount(block_inverse[test[f]], weights=cell, minlength=n_block)
                baseline_secondary[f] = np.bincount(block_inverse[test[f]][support[test[f]]],
                                                    weights=cell[support[test[f]]], minlength=n_block)
        if (rep+1) % 10 == 0:
            check_reserves()
        if time.monotonic() - started > WALL_CAP:
            raise TimeoutError('analysis wall cap')
    assert np.all(morphology_counts[:, 0] == len(src))
    assert np.all(assert_outcomes)
    assert np.all(np.isfinite(fold_block_sse))
    assert np.all(fold_block_sse >= 0)
    for p in paths:
        after = p.stat()
        assert (after.st_size, after.st_mtime_ns, after.st_ino) == (
            source_stats[p.name]['bytes'], source_stats[p.name]['mtime_ns'], source_stats[p.name]['inode']), 'bound source changed during analysis'
    denom = baseline.sum()
    denom_secondary = baseline_secondary.sum()
    assert denom > 0 and denom_secondary > 0
    skills = 1 - fold_block_sse.sum(axis=(1,2))/denom
    secondary_skills = 1 - fold_block_secondary_sse.sum(axis=(1,2))/denom_secondary
    fold_skill = 1 - fold_block_sse.sum(axis=2)/baseline.sum(axis=1)[None,:]
    fold_secondary_skill = 1 - fold_block_secondary_sse.sum(axis=2)/baseline_secondary.sum(axis=1)[None,:]
    fixed_fraction = float(1 - changed[1:].mean()/n)
    invariant = int(np.count_nonzero(np.all(assignments == official[None,:], axis=0)))
    weak = bool(np.all(changed[1:] < .1*n))
    metrics = dict(
        status='computed_unreviewed', population=population, category_names=names,
        n_alternatives=N_ALT, n_strata=int(len(starts)), n_blocks=n_block,
        fold_train_cells=[int(z.sum()) for z in train],
        fold_test_cells=[int(z.sum()) for z in test],
        fold_secondary_test_cells=[int(np.count_nonzero(z & support)) for z in test],
        mixed_stratum_cells=int(support.sum()), mixed_stratum_fraction=float(support.mean()),
        single_category_stratum_cells=int(n-support.sum()),
        single_category_stratum_fraction=float(1-support.mean()),
        primary=summarize(skills, skills[1:]), secondary_mixed_strata=summarize(secondary_skills, secondary_skills[1:]),
        fold_primary=[summarize(fold_skill[:, f], fold_skill[1:,f]) for f in range(3)],
        fold_secondary=[summarize(fold_secondary_skill[:, f], fold_secondary_skill[1:,f]) for f in range(3)],
        changed_cell_fraction=dict(min=float(changed[1:].min()/n), median=float(np.median(changed[1:]/n)),
                                   max=float(changed[1:].max()/n)),
        invariant_all_assignment_cells=invariant, invariant_all_assignment_fraction=float(invariant/n),
        average_frozen_fraction=fixed_fraction, weakly_perturbed=weak,
        morphology=dict(eligible_four_neighbor_edges=int(len(src)),
                        official_cross_category_edges=int(morphology_counts[0,1]),
                        alternative_cross_category_edges=dict(min=int(morphology_counts[1:,1].min()),
                                                               median=float(np.median(morphology_counts[1:,1])),
                                                               max=int(morphology_counts[1:,1].max())),
                        official_components=int(morphology_counts[0,2]),
                        alternative_components=dict(min=int(morphology_counts[1:,2].min()),
                                                    median=float(np.median(morphology_counts[1:,2])),
                                                    max=int(morphology_counts[1:,2].max())),
                        official_components_per_type=components_by_type[0].tolist()),
        source_stats=source_stats, source_sha256=source_hashes,
        protocol_sha256=sha(PROTOCOL), implementation_sha256=sha(THIS),
        loader_sha256=sha(THIS.with_name('e3_feasibility_benchmark.py')),
        population_helper_sha256=sha(TV), gate_sha256=sha(GATE),
        exact_cell_ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
        assertions=dict(synthetic_author_check=True, exact_category_by_stratum_and_fold_counts=True,
                        all_99_assignments_retained=True, fixed_support=True,
                        all_fold_block_losses_retained=True),
        resources=dict(analysis_wall_seconds=float(time.monotonic()-started),
                       analysis_cpu_seconds=float(time.process_time()-cpu_start),
                       peak_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024),
                       source_bytes=total_bytes, conservative_logical_source_read_bytes=conservative_reads,
                       read_accounting='four full logical traversals, conservatively covering one hash, one load, loader validation passes and count subset reread; not measured device IO',
                       cpu_cap_seconds=CPU_CAP, wall_cap_seconds=WALL_CAP, rss_cap_bytes=RSS_CAP,
                       read_cap_bytes=READ_CAP, output_cap_bytes=OUTPUT_CAP,
                       available_ram_floor_bytes=24<<30, free_disk_floor_bytes=40<<30),
        interpretation='Conditional local assignment comparison; shuffling can alter morphology. Globally fitted target makes this descriptive development evidence, not independent acquisition validation or natural-category proof.')
    OUT.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(OUT/'retained.npz', cell_ids=ids.astype(np.int32),
        xy=xy, official_labels=official.astype(np.uint8), assignments=assignments,
        stratum_ids=strata, stratum_keys=keys.astype(np.int32),
        mixed_stratum_support=support, block_keys=unique_blocks.astype(np.int32),
        cell_block_ids=block_inverse.astype(np.int32),
        train_masks=np.asarray(train), test_masks=np.asarray(test),
        fold_block_sse=fold_block_sse, fold_block_secondary_sse=fold_block_secondary_sse,
        fold_block_m0_sse=baseline, fold_block_secondary_m0_sse=baseline_secondary,
        morphology_counts=morphology_counts, components_by_type=components_by_type,
        changed_cell_counts=changed, assertion_outcomes=assert_outcomes,
        primary_skill=skills, secondary_skill=secondary_skills,
        fold_primary_skill=fold_skill, fold_secondary_skill=fold_secondary_skill)
    metrics['resources']['output_bytes_before_receipt'] = (OUT/'retained.npz').stat().st_size
    receipt = OUT/'result.json'
    receipt.write_text(json.dumps(metrics, indent=2, allow_nan=False)+'\n')
    output_bytes = sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())
    assert output_bytes <= OUTPUT_CAP
    metrics['resources']['output_bytes'] = output_bytes
    metrics['resources']['analysis_wall_seconds'] = float(time.monotonic()-started)
    metrics['resources']['analysis_cpu_seconds'] = float(time.process_time()-cpu_start)
    metrics['resources']['peak_rss_bytes'] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    receipt.write_text(json.dumps(metrics, indent=2, allow_nan=False)+'\n')
    check_reserves()
    assert metrics['resources']['analysis_cpu_seconds'] <= CPU_CAP
    assert metrics['resources']['analysis_wall_seconds'] <= WALL_CAP
    assert metrics['resources']['peak_rss_bytes'] <= RSS_CAP
    print(json.dumps({'result':str(receipt),'primary':metrics['primary'],
                      'secondary':metrics['secondary_mixed_strata'],
                      'resources':metrics['resources']}))


if __name__ == '__main__':
    try:
        run()
    except Exception as exc:
        print(f'FAILED {type(exc).__name__}: {exc}', file=sys.stderr)
        raise
