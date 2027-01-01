"""Fixed 8–24 worker scaling probe for the unchanged national A tiled search.

All 192 fresh audit queries are searched once at each worker count. Run under
the existing memory gate, before catalogue production.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import multiprocessing as mp
import os
import resource
import threading
import time
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from threadpoolctl import threadpool_limits

import benchmark_national_a_tiled_parallel as baseline
import national_a_tiled_retrieval as tiled

COUNTS = (16, 24, 8, 20, 12)
BATCHES = 4
SEARCHES = 1152
FLOOR_BYTES = 16 * (1 << 30)
PROTOCOL = Path(__file__).resolve().parents[3] / "v2/package_a_catalogue_protocol_20270101.md"
_LIMIT = None


def _mem_available():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("MemAvailable unavailable")


def _cgroup_path():
    rows = Path("/proc/self/cgroup").read_text().splitlines()
    relative = next((row.split("::", 1)[1] for row in rows if row.startswith("0::")), None)
    if relative is None:
        raise RuntimeError("Own cgroup v2 path unavailable")
    return Path("/sys/fs/cgroup") / relative.lstrip("/")


def _cgroup_snapshot(root):
    fields = ("memory.current", "memory.peak", "memory.max", "memory.events",
              "cpu.stat", "cpu.pressure", "io.pressure")
    result = {"path": str(root)}
    for field in fields:
        path = root / field
        result[field] = path.read_text().strip() if path.exists() else None
    return result


def _counter_lines(value):
    if not value:
        return {}
    result = {}
    for line in value.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].isdigit():
            result[parts[0]] = int(parts[1])
    return result


def _pressure_totals(value):
    result = {}
    if value:
        for line in value.splitlines():
            parts = line.split()
            for token in parts[1:]:
                if token.startswith("total="):
                    result[parts[0]] = int(token.split("=", 1)[1])
    return result


def _deltas(before, after):
    result = {}
    for field, parser in (("memory.events", _counter_lines), ("cpu.stat", _counter_lines),
                          ("cpu.pressure", _pressure_totals), ("io.pressure", _pressure_totals)):
        a, b = parser(before.get(field)), parser(after.get(field))
        result[field] = {key: b[key] - a.get(key, 0) for key in b}
    return result


def _monitor(stop, state, cgroup):
    memory_path = cgroup / "memory.current"
    io_path = cgroup / "io.pressure"
    while not stop.is_set():
        try:
            current = int(memory_path.read_text().strip())
            available = _mem_available()
            if io_path.exists():
                pressure = io_path.read_text()
                full_line = next((line for line in pressure.splitlines() if line.startswith("full ")), "")
                avg10 = next((token.split("=", 1)[1] for token in full_line.split() if token.startswith("avg10=")), None)
                if avg10 is not None:
                    state["sampled_io_full_avg10_max_percent"] = max(
                        state["sampled_io_full_avg10_max_percent"], float(avg10))
        except (OSError, ValueError) as exc:
            state["error"] = f"{type(exc).__name__}: {exc}"
            return
        state["samples"] += 1
        state["sampled_cgroup_current_max_bytes"] = max(state["sampled_cgroup_current_max_bytes"], current)
        state["sampled_system_available_min_bytes"] = min(state["sampled_system_available_min_bytes"], available)
        if available < FLOOR_BYTES:
            state["below_16gib_floor"] = True
            return
        stop.wait(.25)


def _fresh_tasks(data, out):
    """Metadata-interleaved 192-query task order, each saved audit part bound."""
    panels = tiled.checked_panels(data, out)
    fresh = tiled._rows_from_ids(data, panels["fresh_ids"])
    labels, _ = tiled.old.support_strata(data)
    strata = []
    for source in range(4):
        for support in (0, 1):
            rows = fresh[(data.meta["source_code"][fresh] == source) & (labels[fresh] == support)]
            rows = rows[data.ids[rows].argsort()]
            if len(rows) != 24:
                raise ValueError(f"Fresh source/support stratum has {len(rows)} rather than 24 queries")
            strata.append(rows)
    ordered = [int(strata[s][i]) for i in range(24) for s in range(8)]
    ordered_ids = data.ids[ordered].astype(int).tolist()
    if len(set(ordered_ids)) != 192:
        raise ValueError("Interleaved fresh query order duplicates an ID")
    selection = {"schema": "national_a_tiled_scaling_selection/1",
                 "rule": "all_192_fresh_ids_sorted_within_source_support_then_round_robin_eight_strata",
                 "binding_sha256": data.binding_sha,
                 "panels_sha256": tiled.old.sha256(out / "panels.json"),
                 "ordered_query_ids": ordered_ids,
                 "ordered_query_ids_sha256": tiled.digest_ids(ordered_ids),
                 "source_support_stratum_sizes": [len(rows) for rows in strata]}
    selection_path = out / "scaling_selection.json"
    if selection_path.exists():
        if json.loads(selection_path.read_text()) != selection:
            raise ValueError("Existing scaling query order differs")
    else:
        tiled.old.atomic_json(selection_path, selection)
    index_sha = tiled.old.sha256(out / "indexes.json")
    audit_path = out / "audit.json"
    audit_summary = json.loads(audit_path.read_text())
    if audit_summary.get("binding_sha256") != data.binding_sha or \
            audit_summary.get("index_manifest_sha256") != index_sha or \
            audit_summary.get("panel_sha256") != selection["panels_sha256"]:
        raise ValueError("Fresh audit summary binding differs")
    tasks, part_hashes = [], {}
    for row in ordered:
        source = int(data.meta["source_code"][row])
        support = "high" if labels[row] == 1 else "low"
        if not data.support[row]:
            raise ValueError("Fresh query lacks descriptive context")
        for channel in tiled.CHANNELS:
            for family in range(3):
                path = out / "audit_parts" / "fresh" / f"{channel}_{int(data.ids[row])}_{tiled.FAMILIES[family].lower()}.json"
                part = tiled._checked_json(path, {"binding_sha256": data.binding_sha,
                    "panel_sha256": selection["panels_sha256"],
                    "index_manifest_sha256": index_sha,
                    "protocol_sha256": data.protocol_sha})
                record = part["record"]
                if record.get("panel") != "fresh" or record.get("channel") != channel or \
                        record.get("query_id") != int(data.ids[row]) or \
                        record.get("target_family") != tiled.FAMILIES[family]:
                    raise ValueError(f"Fresh audit part identity differs: {path}")
                tasks.append({"task_index": len(tasks), "query_row": int(row),
                              "query_id": int(data.ids[row]), "query_source": source,
                              "query_support": support, "channel": channel,
                              "target_family": family,
                              "expected_raw_ids": record["approx_raw_ids"],
                              "expected_diversity_ids": record["approx_diversity_ids"]})
                part_hashes[path.relative_to(out).as_posix()] = tiled.old.sha256(path)
    if len(tasks) != SEARCHES:
        raise ValueError("Expected 1,152 saved-audit search tasks")
    return tasks, part_hashes, index_sha, tiled.old.sha256(audit_path), selection_path


def _preflight(root, out):
    """Bind all fresh expected matches before vector or index payload access."""
    data = tiled.Data(root, vectors=False)
    tasks, part_hashes, index_sha, audit_sha, selection_path = _fresh_tasks(data, out)
    previous_path = out / "parallel_benchmark.json"
    previous = json.loads(previous_path.read_text())
    if previous.get("selection_sha256") != tiled.old.sha256(out / "parallel_benchmark_selection.json") or \
            previous.get("index_manifest_sha256") != index_sha or \
            previous.get("audit_sha256") != audit_sha or \
            len(previous.get("searches", [])) != 96:
        raise ValueError("Previous 96-search benchmark binding differs")
    if not PROTOCOL.exists():
        raise FileNotFoundError(f"Registered catalogue protocol absent: {PROTOCOL}")
    protocol_sha = tiled.old.sha256(PROTOCOL)
    task_digest = hashlib.sha256(json.dumps(tasks, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    plan = {"schema": "national_a_tiled_scaling_plan/1",
            "binding_sha256": data.binding_sha, "retrieval_protocol_sha256": data.protocol_sha,
            "catalogue_protocol_sha256": protocol_sha,
            "selection_sha256": tiled.old.sha256(selection_path),
            "previous_parallel_sha256": tiled.old.sha256(previous_path),
            "index_manifest_sha256": index_sha, "audit_sha256": audit_sha,
            "audit_part_hashes_sha256": hashlib.sha256(json.dumps(part_hashes, sort_keys=True).encode()).hexdigest(),
            "task_digest": task_digest, "task_count": len(tasks),
            "worker_counts_test_order": list(COUNTS), "fixed_batch_count": BATCHES,
            "searches_per_count": SEARCHES,
            "threads_per_worker": 1, "system_available_floor_bytes": FLOOR_BYTES,
            "source_sha256": tiled.old.sha256(Path(__file__)),
            "baseline_source_sha256": tiled.old.sha256(Path(baseline.__file__)),
            "retrieval_source_sha256": tiled.old.sha256(Path(tiled.__file__))}
    path = out / "scaling_plan.json"
    if path.exists():
        if json.loads(path.read_text()) != plan:
            raise ValueError("Scaling plan binding differs")
    else:
        tiled.old.atomic_json(path, plan)
    return data, tasks, plan


def _validate_existing(path, plan_sha, worker_count):
    receipt = json.loads(path.read_text())
    if receipt.get("schema") != "national_a_tiled_scaling_count/1" or \
            receipt.get("plan_sha256") != plan_sha or receipt.get("worker_count") != worker_count or \
            receipt.get("fixed_batch_count") != BATCHES or receipt.get("verified_searches") != SEARCHES:
        raise ValueError(f"Saved scaling count differs: {path}")
    return receipt


def _next_attempt(out, count):
    directory = out / "scaling_attempts"
    directory.mkdir(parents=True, exist_ok=True)
    previous = sorted(directory.glob(f"worker_{count:02d}_attempt_*.json"))
    return len(previous), directory


def _planning_projection(data, records):
    labels, _ = tiled.old.support_strata(data)
    strata, total = [], 0.0
    for source in range(4):
        for support in (0, 1):
            population = int(((data.meta["source_code"] == source) & (labels == support)).sum())
            name = "high" if support else "low"
            for channel in tiled.CHANNELS:
                for family in tiled.FAMILIES:
                    sample = [row["method_seconds"] for row in records if row["query_source"] == source and
                              row["query_support"] == name and row["channel"] == channel and
                              row["target_family"] == family]
                    if len(sample) != 24:
                        raise ValueError("Scaling planning stratum lacks 24 searches")
                    mean = sum(sample) / len(sample)
                    total += mean * population
                    strata.append({"query_source": source, "query_support": name, "channel": channel,
                                   "target_family": family, "population_queries": population,
                                   "sample_searches": 24, "mean_method_seconds": mean,
                                   "projected_worker_seconds": mean * population})
    zero = int((~data.support).sum())
    return {"strata": strata, "supported_worker_seconds": total,
            "supported_searches": 6 * int(data.support.sum()),
            "unprojected_zero_context_local_searches": 3 * zero,
            "interpretation": "Source/support/provider reweighting for planning only; sustained production gives updated ETA"}


def _run_count(count, tasks, data, indexes, out, plan_sha):
    """One worker count, four interleaved 288-search batches in a single pool."""
    global _LIMIT
    cgroup = _cgroup_path()
    before = _cgroup_snapshot(cgroup)
    available_before = _mem_available()
    attempt, attempt_dir = _next_attempt(out, count)
    if available_before < FLOOR_BYTES:
        tiled.old.atomic_json(attempt_dir / f"worker_{count:02d}_attempt_{attempt:02d}.json", {
            "schema": "national_a_tiled_scaling_attempt/1", "status": "failed",
            "plan_sha256": plan_sha, "worker_count": count, "attempt": attempt,
            "error_type": "MemoryError", "error": "MemAvailable below 16 GiB before fork",
            "system_available_before_bytes": available_before, "cgroup_before": before})
        raise MemoryError("System available memory below registered 16 GiB floor")
    baseline._SHARED = (data, indexes)
    ctx = mp.get_context("fork")
    baseline._START_BARRIER = ctx.Barrier(count)
    pool = cf.ProcessPoolExecutor(max_workers=count, mp_context=ctx, initializer=baseline._worker_init)
    results, batch_walls, startup_seconds = [], [], None
    monitor_state = {"samples": 0, "sampled_cgroup_current_max_bytes": 0,
                     "sampled_system_available_min_bytes": available_before,
                     "sampled_io_full_avg10_max_percent": 0.0,
                     "below_16gib_floor": False, "error": None}
    try:
        start = time.monotonic()
        pids = [f.result() for f in [pool.submit(baseline._ping, i) for i in range(count)]]
        startup_seconds = time.monotonic() - start
        if len(set(pids)) != count:
            raise RuntimeError("Worker startup did not produce distinct processes")
        if _mem_available() < FLOOR_BYTES:
            raise MemoryError("System available memory fell below 16 GiB after fork")
        stop = threading.Event()
        watcher = threading.Thread(target=_monitor, args=(stop, monitor_state, cgroup), daemon=True)
        watcher.start()
        try:
            for batch in range(BATCHES):
                begin = time.monotonic()
                batch_tasks = tasks[batch * (SEARCHES // BATCHES):(batch + 1) * (SEARCHES // BATCHES)]
                futures = {pool.submit(baseline._search_task, task): task["task_index"] for task in batch_tasks}
                current = []
                for future in cf.as_completed(futures):
                    record = future.result()  # immutable audit IDs checked inside worker
                    if record["task_index"] != futures[future]:
                        raise ValueError("Parallel task index differs")
                    record["batch"] = batch
                    current.append(record)
                    if monitor_state["error"] or monitor_state["below_16gib_floor"]:
                        raise MemoryError(f"Scaling resource monitor stopped: {monitor_state}")
                current.sort(key=lambda row: row["task_index"])
                expected_indexes = list(range(batch * (SEARCHES // BATCHES),
                                              (batch + 1) * (SEARCHES // BATCHES)))
                if len(current) != SEARCHES // BATCHES or \
                        [r["task_index"] for r in current] != expected_indexes:
                    raise ValueError("Incomplete or duplicated fixed workload")
                results.extend(current)
                batch_walls.append(time.monotonic() - begin)
        finally:
            stop.set()
            watcher.join(timeout=2)
        if monitor_state["error"] or monitor_state["below_16gib_floor"]:
            raise MemoryError(f"Scaling resource monitor stopped: {monitor_state}")
    except BaseException as exc:
        for future in locals().get("futures", {}):
            future.cancel()
        pool.shutdown(wait=True, cancel_futures=True)
        failure = {"schema": "national_a_tiled_scaling_attempt/1", "status": "failed",
                   "plan_sha256": plan_sha, "worker_count": count, "attempt": attempt,
                   "completed_batches": len(batch_walls), "startup_wall_seconds": startup_seconds,
                   "batch_walls": batch_walls, "monitor": monitor_state,
                   "error_type": type(exc).__name__, "error": str(exc),
                   "system_available_before_bytes": available_before,
                   "system_available_after_bytes": _mem_available(),
                   "cgroup_before": before, "cgroup_after": _cgroup_snapshot(cgroup),
                   "peak_parent_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
        tiled.old.atomic_json(attempt_dir / f"worker_{count:02d}_attempt_{attempt:02d}.json", failure)
        raise
    else:
        pool.shutdown(wait=True)
    after = _cgroup_snapshot(cgroup)
    deltas = _deltas(before, after)
    breached = {key: deltas["memory.events"].get(key, 0) for key in ("high", "max", "oom", "oom_kill")}
    if any(breached.values()) or len(results) != SEARCHES:
        reason = "Cgroup memory event during scaling count" if any(breached.values()) else \
                 "Scaling count lacks all 1,152 verified searches"
        failure = {"schema": "national_a_tiled_scaling_attempt/1", "status": "failed",
                   "plan_sha256": plan_sha, "worker_count": count, "attempt": attempt,
                   "completed_batches": len(batch_walls), "startup_wall_seconds": startup_seconds,
                   "batch_walls": batch_walls, "monitor": monitor_state,
                   "error_type": "ResourceOrParityFailure", "error": reason,
                   "memory_event_deltas": breached,
                   "system_available_before_bytes": available_before,
                   "system_available_after_bytes": _mem_available(),
                   "cgroup_before": before, "cgroup_after": after,
                   "peak_parent_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
        tiled.old.atomic_json(attempt_dir / f"worker_{count:02d}_attempt_{attempt:02d}.json", failure)
        raise RuntimeError(reason)
    composition = {}
    for name in ("boundary_exact_refs", "small_exact_refs", "fallback_exact_refs", "ann_candidates",
                 "boundary_exact_seconds", "small_exact_seconds", "fallback_exact_seconds",
                 "ann_and_rerank_seconds", "global_rerank_seconds", "method_seconds"):
        composition[name] = sum(row[name] for row in results)
    receipt = {"schema": "national_a_tiled_scaling_count/1", "status": "complete",
               "plan_sha256": plan_sha, "worker_count": count, "attempt": attempt,
               "fixed_batch_count": BATCHES, "searches_per_batch": SEARCHES // BATCHES,
               "verified_searches": len(results), "worker_pids": sorted(set(pids)),
               "startup_wall_seconds": startup_seconds, "batch_walls": batch_walls,
               "warm_search_wall_seconds": sum(batch_walls),
               "phase_composition_totals": composition,
               "per_search": results, "monitor": monitor_state,
               "planning_projection": _planning_projection(data, results),
               "system_available_before_bytes": available_before,
               "system_available_after_bytes": _mem_available(),
               "cgroup_before": before, "cgroup_after": after, "cgroup_deltas": deltas,
               "peak_parent_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               "timing_scope": "all 192 fresh queries × two channels × three providers, four interleaved batches; warm wall excludes startup and parent index load"}
    tiled.old.atomic_json(out / f"scaling_count_{count:02d}.json", receipt)
    return receipt


def run(root, out):
    global _LIMIT
    root, out = Path(root), Path(out)
    data, tasks, plan = _preflight(root, out)
    plan_sha = tiled.old.sha256(out / "scaling_plan.json")
    completed = {}
    missing = []
    for count in COUNTS:
        path = out / f"scaling_count_{count:02d}.json"
        if path.exists():
            completed[count] = _validate_existing(path, plan_sha, count)
        else:
            missing.append(count)
    if missing:
        _LIMIT = threadpool_limits(limits=1)
        tiled.old.require_faiss().omp_set_num_threads(1)
        data.open_vectors()
        indexes = tiled.load_indexes(data, out, threads=1)
        for channel in tiled.CHANNELS:
            for family in range(3):
                tiled.tile_groups(data, channel, family)
        for count in missing:
            completed[count] = _run_count(count, tasks, data, indexes, out, plan_sha)
            print(json.dumps({"worker_count": count,
                              "warm_search_wall_seconds": completed[count]["warm_search_wall_seconds"],
                              "verified_searches": completed[count]["verified_searches"]}), flush=True)
    ordered = sorted(completed, key=lambda count: (completed[count]["warm_search_wall_seconds"], count))
    summary = {"schema": "national_a_tiled_scaling/1", "plan_sha256": plan_sha,
               "worker_counts_test_order": list(COUNTS), "fixed_batch_count": BATCHES,
               "searches_per_count": SEARCHES,
               "count_receipts_sha256": {str(c): tiled.old.sha256(out / f"scaling_count_{c:02d}.json") for c in COUNTS},
               "warm_search_wall_seconds": {str(c): completed[c]["warm_search_wall_seconds"] for c in COUNTS},
               "ranked_counts_fastest_first": ordered, "selected_worker_count": ordered[0],
               "selection_rule": "minimum measured warm wall for identical 1152-search workload; ties choose fewer workers",
               "interpretation": "Observed warm fixed-panel scaling only; not a national completion ETA"}
    path = out / "scaling.json"
    if path.exists() and json.loads(path.read_text()) != summary:
        raise ValueError("Existing scaling summary differs")
    if not path.exists():
        tiled.old.atomic_json(path, summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Package A national directory")
    parser.add_argument("--out", type=Path, required=True, help="Tiled evidence directory")
    args = parser.parse_args(argv)
    print(json.dumps(run(args.root, args.out), indent=2))


if __name__ == "__main__":
    main()
