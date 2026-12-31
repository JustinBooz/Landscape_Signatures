"""Frozen 16-query, eight-process warm throughput probe for national A tiles.

Run only after the fresh exact audit has completed, under the workstation's
existing memory gate. This does not perform exact-truth replay or production
catalogue search.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import multiprocessing as mp
import os
import resource
import threading
import time
from pathlib import Path

# Numeric libraries are imported below; workers also receive runtime limits.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from threadpoolctl import threadpool_limits

import national_a_tiled_retrieval as tiled

WORKERS = 8
_SHARED = None
_START_BARRIER = None
_THREAD_LIMIT = None


def _cgroup_root():
    rows = Path("/proc/self/cgroup").read_text().splitlines()
    relative = next((row.split("::", 1)[1] for row in rows if row.startswith("0::")), None)
    if relative is None:
        return None
    return Path("/sys/fs/cgroup") / relative.lstrip("/")


def _cgroup_memory():
    result = {}
    root = _cgroup_root()
    if root is None:
        return {"available": False}
    result["path"] = str(root)
    for name in ("memory.current", "memory.peak"):
        path = root / name
        if path.exists():
            value = path.read_text().strip()
            result[name.replace(".", "_")] = int(value) if value.isdigit() else value
    return result


def _resources():
    return {"pid": os.getpid(), "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "process_io": tiled.old.process_io(), "cgroup_memory": _cgroup_memory()}


def _worker_init():
    global _THREAD_LIMIT
    _THREAD_LIMIT = threadpool_limits(limits=1)
    tiled.old.require_faiss().omp_set_num_threads(1)


def _ping(_):
    # The fork-inherited barrier makes the startup observation cover eight
    # distinct workers, instead of a fast task being served by one process.
    _START_BARRIER.wait(timeout=60)
    return os.getpid()


def _search_task(task):
    data, indexes = _SHARED
    io_before = tiled.old.process_io()
    started = time.monotonic()
    found = tiled.search_one(data, task["query_row"], task["channel"], task["target_family"], indexes)
    elapsed = time.monotonic() - started
    io_after = tiled.old.process_io()
    io_delta = {key: io_after[key] - io_before.get(key, 0) for key in io_after}
    raw_ids = data.ids[found["raw"]].astype(int).tolist()
    diverse_ids = data.ids[found["diverse"]].astype(int).tolist()
    if raw_ids != task["expected_raw_ids"] or diverse_ids != task["expected_diversity_ids"]:
        raise ValueError(f"Saved audit IDs differ for task {task['task_index']}")
    return {"task_index": task["task_index"], "query_id": task["query_id"],
            "query_source": task["query_source"], "query_support": task["query_support"],
            "channel": task["channel"], "target_family": tiled.FAMILIES[task["target_family"]],
            "method_seconds": elapsed, "raw_ids": raw_ids, "diversity_ids": diverse_ids,
            "candidate_count": found["candidate_count"],
            "boundary_exact_refs": found["boundary_exact_refs"],
            "small_exact_refs": found["small_exact_refs"],
            "fallback_exact_refs": found["fallback_exact_refs"],
            "ann_candidates": found["ann_candidates"],
            "boundary_exact_seconds": found["boundary_exact_seconds"],
            "small_exact_seconds": found["small_exact_seconds"],
            "fallback_exact_seconds": found["fallback_exact_seconds"],
            "ann_and_rerank_seconds": found["ann_and_rerank_seconds"],
            "global_rerank_seconds": found["global_rerank_seconds"],
            "worker_pid": os.getpid(), "worker_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "worker_task_io_delta": io_delta}


def _sample_memory(stop, state):
    root = _cgroup_root()
    if root is None:
        state["unavailable"] = True
        return
    state["cgroup_path"] = str(root)
    path = root / "memory.current"
    while not stop.is_set():
        try:
            current = int(path.read_text().strip())
        except (OSError, ValueError):
            state["unavailable"] = True
            return
        state["samples"] += 1
        state["maximum_bytes"] = max(state["maximum_bytes"], current)
        stop.wait(.25)


def freeze_selection(data, out):
    """Fix 2 lowest IDs per fresh source × low/high stratum before vectors."""
    out = Path(out)
    panels = tiled.checked_panels(data, out)
    fresh_ids = np.asarray(panels["fresh_ids"], np.int64)
    fresh_rows = tiled._rows_from_ids(data, fresh_ids)
    labels, _ = tiled.old.support_strata(data)
    selected = []
    strata = {}
    for source in range(4):
        for support in (0, 1):
            rows = fresh_rows[(data.meta["source_code"][fresh_rows] == source) &
                              (labels[fresh_rows] == support)]
            chosen = rows[np.argsort(data.ids[rows])][:2]
            if len(chosen) != 2:
                raise ValueError(f"Insufficient fresh panel rows: source {source} support {support}")
            ids = data.ids[chosen].astype(int).tolist()
            selected.extend(ids)
            strata[f"source{source}_{'low' if support == 0 else 'high'}"] = ids
    if len(selected) != 16 or len(set(selected)) != 16:
        raise ValueError("Benchmark selection must contain 16 distinct IDs")
    receipt = {"schema": "national_a_tiled_parallel_selection/1", "seed": panels["seed"],
               "rule": "lowest_two_fresh_capture_ids_per_source_descriptive_support",
               "binding_sha256": data.binding_sha, "protocol_sha256": data.protocol_sha,
               "panels_sha256": tiled.old.sha256(out / "panels.json"),
               "source_sha256": tiled.old.sha256(Path(__file__)),
               "selected_ids": selected, "selected_ids_sha256": tiled.digest_ids(selected),
               "strata": strata, "expected_queries": 16, "expected_searches": 96}
    path = out / "parallel_benchmark_selection.json"
    if path.exists():
        if json.loads(path.read_text()) != receipt:
            raise ValueError("Frozen parallel benchmark selection differs")
    else:
        tiled.old.atomic_json(path, receipt)
    return receipt


def _tasks(data, out, selection):
    out = Path(out)
    index_sha = tiled.old.sha256(out / "indexes.json")
    audit_path = out / "audit.json"
    audit_summary = json.loads(audit_path.read_text())
    if audit_summary.get("binding_sha256") != data.binding_sha or \
            audit_summary.get("index_manifest_sha256") != index_sha or \
            audit_summary.get("panel_sha256") != selection["panels_sha256"]:
        raise ValueError("Completed audit source/index binding differs")
    rows = tiled._rows_from_ids(data, selection["selected_ids"])
    labels, _ = tiled.old.support_strata(data)
    tasks = []
    part_hashes = {}
    for row in rows:
        source = int(data.meta["source_code"][row])
        support = "high" if labels[row] == 1 else "low"
        if not data.support[row]:
            raise ValueError("Selected primary panel query lacks context")
        for channel in tiled.CHANNELS:
            for family in range(3):
                path = out / "audit_parts" / "fresh" / f"{channel}_{int(data.ids[row])}_{tiled.FAMILIES[family].lower()}.json"
                part = tiled._checked_json(path, {"binding_sha256": data.binding_sha,
                    "panel_sha256": selection["panels_sha256"],
                    "index_manifest_sha256": index_sha,
                    "protocol_sha256": data.protocol_sha})
                record = part["record"]
                if record.get("channel") != channel or record.get("query_id") != int(data.ids[row]) or \
                        record.get("target_family") != tiled.FAMILIES[family] or \
                        record.get("panel") != "fresh":
                    raise ValueError(f"Audit part identity differs: {path}")
                task = {"task_index": len(tasks), "query_row": int(row),
                        "query_id": int(data.ids[row]), "query_source": source,
                        "query_support": support, "channel": channel,
                        "target_family": family,
                        "expected_raw_ids": record["approx_raw_ids"],
                        "expected_diversity_ids": record["approx_diversity_ids"]}
                tasks.append(task)
                part_hashes[path.relative_to(out).as_posix()] = tiled.old.sha256(path)
    if len(tasks) != 96:
        raise ValueError("Expected 96 saved-audit search tasks")
    return tasks, part_hashes, index_sha, tiled.old.sha256(audit_path)


def _projection(data, results):
    labels, medians = tiled.old.support_strata(data)
    projection = []
    total_work = 0.0
    for source in range(4):
        for support in (0, 1):
            population = int(np.count_nonzero((data.meta["source_code"] == source) & (labels == support)))
            support_name = "high" if support else "low"
            for channel in tiled.CHANNELS:
                for family in tiled.FAMILIES:
                    sample = [r["method_seconds"] for r in results if
                              r["query_source"] == source and r["query_support"] == support_name and
                              r["channel"] == channel and r["target_family"] == family]
                    if len(sample) != 2:
                        raise ValueError("Missing or duplicate benchmark stratum observations")
                    mean = float(np.mean(sample))
                    work = mean * population
                    total_work += work
                    projection.append({"query_source": source, "query_support": support_name,
                                       "channel": channel, "target_family": family,
                                       "population_queries": population, "sample_queries": len(sample),
                                       "mean_method_seconds": mean, "projected_worker_seconds": work})
    zero = int(np.count_nonzero(~data.support))
    return {"strata": projection, "support_medians": medians,
            "supported_population_queries": int(data.support.sum()),
            "projected_supported_searches": 6 * int(data.support.sum()),
            "projected_supported_worker_seconds": total_work,
            "unprojected_zero_context_local_queries": zero,
            "unprojected_zero_context_local_provider_searches": 3 * zero,
            "context_searches_for_zero_context_queries": 0,
            "interpretation": "Warm-cache method work projection from two metadata-fixed queries per source/support stratum; not a definitive national ETA"}


def run(root, out):
    global _SHARED, _START_BARRIER, _THREAD_LIMIT
    root, out = Path(root), Path(out)
    data = tiled.Data(root, vectors=False)
    selection = freeze_selection(data, out)
    tasks, part_hashes, index_sha, audit_sha = _tasks(data, out, selection)
    output_path = out / "parallel_benchmark.json"
    if output_path.exists():
        previous = json.loads(output_path.read_text())
        expected = {"selection_sha256": tiled.old.sha256(out / "parallel_benchmark_selection.json"),
                    "index_manifest_sha256": index_sha, "audit_sha256": audit_sha,
                    "source_sha256": tiled.old.sha256(Path(__file__))}
        if any(previous.get(k) != v for k, v in expected.items()):
            raise ValueError("Existing parallel benchmark receipt differs")
        return previous
    _THREAD_LIMIT = threadpool_limits(limits=1)
    faiss = tiled.old.require_faiss()
    faiss.omp_set_num_threads(1)
    data.open_vectors()
    indexes = tiled.load_indexes(data, out, threads=1)
    for channel in tiled.CHANNELS:
        for family in range(3):
            tiled.tile_groups(data, channel, family)
    _SHARED = (data, indexes)
    ctx = mp.get_context("fork")
    _START_BARRIER = ctx.Barrier(WORKERS)
    before = _resources()
    pool = cf.ProcessPoolExecutor(max_workers=WORKERS, mp_context=ctx, initializer=_worker_init)
    try:
        startup_started = time.monotonic()
        pids = [future.result() for future in [pool.submit(_ping, i) for i in range(WORKERS)]]
        startup_seconds = time.monotonic() - startup_started
        if len(set(pids)) != WORKERS:
            raise RuntimeError("Pool did not start eight distinct workers")
        sample_stop = threading.Event()
        sample_state = {"samples": 0, "maximum_bytes": 0, "unavailable": False}
        sampler = threading.Thread(target=_sample_memory, args=(sample_stop, sample_state), daemon=True)
        sampler.start()
        warm_started = time.monotonic()
        try:
            futures = [pool.submit(_search_task, task) for task in tasks]
            results = [future.result() for future in cf.as_completed(futures)]
            warm_wall_seconds = time.monotonic() - warm_started
        finally:
            sample_stop.set()
            sampler.join(timeout=2)
    except BaseException as exc:
        for future in locals().get("futures", []):
            future.cancel()
        pool.shutdown(wait=True, cancel_futures=True)
        tiled.old.atomic_json(out / "parallel_benchmark_failure.json", {
            "schema": "national_a_tiled_parallel_failure/1", "error_type": type(exc).__name__,
            "error": str(exc), "selection_sha256": tiled.old.sha256(out / "parallel_benchmark_selection.json"),
            "index_manifest_sha256": index_sha, "audit_sha256": audit_sha,
            "resources_after": _resources()})
        raise
    else:
        pool.shutdown(wait=True)
    results.sort(key=lambda r: r["task_index"])
    if len(results) != 96 or [r["task_index"] for r in results] != list(range(96)):
        raise ValueError("Missing or duplicate parallel search result")
    projection = _projection(data, results)
    worker_seconds = float(sum(r["method_seconds"] for r in results))
    worker_io = {}
    for record in results:
        for key, value in record["worker_task_io_delta"].items():
            worker_io[key] = worker_io.get(key, 0) + value
    result = {"schema": "national_a_tiled_parallel_benchmark/1",
              "selection_sha256": tiled.old.sha256(out / "parallel_benchmark_selection.json"),
              "index_manifest_sha256": index_sha, "audit_sha256": audit_sha,
              "audit_part_sha256": part_hashes, "source_sha256": tiled.old.sha256(Path(__file__)),
              "binding_sha256": data.binding_sha, "protocol_sha256": data.protocol_sha,
              "worker_count": WORKERS, "worker_pids": sorted(set(pids)),
              "startup_wall_seconds": startup_seconds, "warm_search_wall_seconds": warm_wall_seconds,
              "observed_method_worker_seconds": worker_seconds,
              "observed_effective_parallelism": worker_seconds / warm_wall_seconds,
              "sampled_warm_cgroup_memory": sample_state,
              "sampled_memory_note": "250ms memory.current samples during warm search; may miss shorter peaks; memory.peak is cumulative and can predate this phase",
              "summed_worker_task_io_delta": worker_io,
              "resources_before": before, "resources_after": _resources(),
              "searches": results, "population_weighted_projection": projection,
              "method": "unchanged tiled search_one; audit IDs verified; no exact truth replay",
              "timing_scope": "warm process-pool search wall excludes parent data/index load and pool startup"}
    tiled.old.atomic_json(output_path, result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Package A national directory")
    parser.add_argument("--out", type=Path, required=True, help="Tiled evidence directory")
    args = parser.parse_args(argv)
    result = run(args.root, args.out)
    print(json.dumps({"searches": len(result["searches"]),
                      "startup_wall_seconds": result["startup_wall_seconds"],
                      "warm_search_wall_seconds": result["warm_search_wall_seconds"],
                      "observed_effective_parallelism": result["observed_effective_parallelism"]}))


if __name__ == "__main__":
    main()
