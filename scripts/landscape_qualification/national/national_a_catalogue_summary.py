"""Streaming coverage and descriptive summary for bound national A search chunks.

Search JSON chunks remain authoritative. This reads one chunk at a time and
retains only O(anchor count) incoming-match counters plus small aggregates.
No score bank, context vectors, photograph or national pair matrix is opened.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

try:
    from . import national_a_retrieval as retrieval
except ImportError:
    import national_a_retrieval as retrieval

CHANNELS = ("local", "context500")
LISTS = ("raw", "diverse")


class Moments:
    def __init__(self):
        self.n = 0
        self.total = 0.0
        self.total_sq = 0.0
        self.minimum = math.inf
        self.maximum = -math.inf

    def add(self, value: float):
        value = float(value)
        if not math.isfinite(value) or value < 0:
            raise ValueError("Nonfinite or negative L2 value in search output")
        self.n += 1
        self.total += value
        self.total_sq += value * value
        self.minimum = min(self.minimum, value)
        self.maximum = max(self.maximum, value)

    def output(self):
        if not self.n:
            return {"count": 0, "min": None, "mean": None, "std_population": None, "max": None}
        mean = self.total / self.n
        return {"count": self.n, "min": self.minimum, "mean": mean,
                "std_population": math.sqrt(max(0.0, self.total_sq / self.n - mean * mean)),
                "max": self.maximum}


def atomic_json(path: Path, value: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _rows(data, ids):
    ids = np.asarray(ids, np.int64)
    if ids.ndim != 1:
        raise ValueError("Partner IDs are not one-dimensional")
    positions = np.searchsorted(data.ids, ids)
    if np.any(positions >= data.n) or not np.array_equal(data.ids[positions], ids):
        raise ValueError("Partner outside bound anchor population")
    return positions


def _list_check(data, query_row, record, partner_rows):
    distances = record.get("exact_l2")
    codes = record.get("partner_source_codes")
    if not isinstance(distances, list) or not isinstance(codes, list) or \
            len(distances) != len(partner_rows) or len(codes) != len(partner_rows) or len(partner_rows) > 8:
        raise ValueError("Invalid ranked list fields")
    if int(record.get("list_shortfall", -1)) != 8 - len(partner_rows):
        raise ValueError("List shortfall differs from retained entries")
    if not np.array_equal(np.asarray(codes), data.meta["source_code"][partner_rows]):
        raise ValueError("Partner source codes differ from bound metadata")
    if np.any(data.family[partner_rows] != retrieval.FAMILIES.index(record["target_family"])):
        raise ValueError("Partner outside target provider family")
    if not retrieval.eligible(data, query_row, partner_rows).all():
        raise ValueError("Partner violates group or 100 km exclusion")
    if len(set(map(int, partner_rows))) != len(partner_rows):
        raise ValueError("Repeated partner in one ranked list")
    prior = None
    for partner, distance in zip(partner_rows, distances):
        value = float(distance)
        if not math.isfinite(value) or value < 0:
            raise ValueError("Invalid L2 distance")
        current = (value, int(data.ids[partner]))
        if prior is not None and current < prior:
            raise ValueError("Ranked list is not exact-distance/ID ordered")
        prior = current
    if record["list"] == "diverse":
        if len(np.unique(data.meta["group_id"][partner_rows])) != len(partner_rows) or \
                len({tuple(map(int, cell)) for cell in data.cell[partner_rows]}) != len(partner_rows):
            raise ValueError("Diversity list repeats group or 1 km cell")


def _incoming_summary(data, counts):
    used = np.flatnonzero(counts)
    total = int(counts.sum(dtype=np.int64))
    top = used[np.lexsort((data.ids[used], -counts[used]))][:10]
    group_count = len(np.unique(data.meta["group_id"][used]))
    cell_count = len({tuple(map(int, cell)) for cell in data.cell[used]})
    return {"match_entries": total, "unique_partner_captures": len(used),
            "unique_recorded_groups": group_count, "unique_occupied_1km_cells": cell_count,
            "zero_incoming_anchor_count": data.n - len(used),
            "max_incoming": int(counts.max(initial=0)),
            "top1_share": float(counts[top[:1]].sum() / total) if total else None,
            "top10_share": float(counts[top].sum() / total) if total else None,
            "hhi_capture_share": float(np.square(counts.astype(np.float64) / total).sum()) if total else None,
            "top10": [{"capture_id": int(data.ids[i]), "incoming": int(counts[i]),
                       "source_code": int(data.meta["source_code"][i]),
                       "recorded_group_id": int(data.meta["group_id"][i])} for i in top]}


def _field_summary(data):
    result = {}
    source = data.meta["source_code"]
    track = data.meta["capture_track"]
    for radius_index, radius in enumerate((100, 250, 500, 1000)):
        support = data.meta["supported"][:, radius_index].astype(bool)
        donor = data.meta["donor_count"][:, radius_index]
        result[str(radius)] = {
            "supported_anchor_count": int(support.sum()),
            "unsupported_anchor_count": int(data.n - support.sum()),
            "supported_by_original_source": {str(s): int(np.count_nonzero(support & (source == s)))
                                             for s in range(4)},
            "supported_by_track": {str(t): int(np.count_nonzero(support & (track == t)))
                                   for t in (0, 1, 2)},
            "donor_count_supported_mean": float(np.mean(donor[support])) if support.any() else None,
            "donor_count_unsupported_mean": float(np.mean(donor[~support])) if (~support).any() else None}
    return result


def _binding(data, root: Path):
    run_path = root / "search_run.json"
    panel_path = root / "panel.json"
    qualification_path = root / "qualification.json"
    bank_receipt = json.loads((data.root / "bank_receipt.json").read_text())
    if bank_receipt.get("status") != "complete" or \
            bank_receipt.get("binding_sha256") != data.binding_sha or \
            bank_receipt.get("bank_identity") != retrieval.file_identity(data.root / "bank.npy") or \
            not bank_receipt.get("bank_sha256") or \
            data.mean500_identity != retrieval.file_identity(data.root / "means_500.npy"):
        raise ValueError("Source bank or context mean physical identity differs")
    run = json.loads(run_path.read_text())
    panel, _ = retrieval.checked_panel(data, panel_path)
    qualification = json.loads(qualification_path.read_text())
    if qualification.get("admitted") is not True or \
            qualification.get("binding_sha256") != data.binding_sha or \
            qualification.get("panel_ids_sha256") != panel["panel_ids_sha256"]:
        raise ValueError("Recall qualification is absent, unadmitted or unbound")
    expected = {"schema": "national_a_search_run/1", "binding_sha256": data.binding_sha,
                "anchor_ids_sha256": data.binding["anchor_ids_sha256"],
                "panel_ids_sha256": panel["panel_ids_sha256"],
                "qualification_sha256": retrieval.sha256(qualification_path),
                "query_chunk_size": run.get("query_chunk_size"), "query_count": data.n,
                "chunk_count": math.ceil(data.n / run["query_chunk_size"])}
    if run != expected:
        raise ValueError("Search run binding differs from materialization/panel/qualification")
    return run, panel, qualification


def summarize(data, root: Path) -> dict:
    """Read all completed chunks once; fail closed before publishing a summary."""
    root = Path(root)
    run, panel, qualification = _binding(data, root)
    search = root / "search_chunks"
    files = sorted(search.glob("chunk_*.json"))
    if len(files) != run["chunk_count"] or \
            any(path.name != f"chunk_{i:06d}.json" for i, path in enumerate(files)):
        raise ValueError("Search chunks missing, duplicated or noncontiguous")
    support_labels, support_medians = retrieval.support_strata(data)
    incoming = {(channel, kind): np.zeros(data.n, np.int32)
                for channel in CHANNELS for kind in LISTS}
    pairs = defaultdict(int)
    grouped = defaultdict(lambda: {"lists": 0, "match_entries": 0,
                                   "short_lists": 0, "missing_slots": 0,
                                   "controls_censored": 0, "l2": Moments()})
    overlap = defaultdict(lambda: {"comparisons": 0, "shared_entries": 0,
                                 "union_entries": 0, "any_shared": 0})
    overlap_by_source = defaultdict(lambda: {"comparisons": 0, "shared_entries": 0,
                                           "union_entries": 0, "any_shared": 0})
    query_count = {"local": 0, "context500": 0}
    for i, path in enumerate(files):
        chunk = json.loads(path.read_text())
        span = retrieval.search_chunk_binding(data, i, run["query_chunk_size"])
        if chunk.get("schema") != "national_a_search_chunk/1" or \
                chunk.get("binding_sha256") != data.binding_sha or \
                chunk.get("panel_ids_sha256") != panel["panel_ids_sha256"] or \
                chunk.get("qualification_sha256") != run["qualification_sha256"]:
            raise ValueError(f"Search chunk binding differs: {path}")
        retrieval.check_search_chunk_binding(chunk, span)
        expected = set()
        for row in range(span["start"], span["stop"]):
            query_count["local"] += 1
            if data.support[row]:
                query_count["context500"] += 1
            for channel in CHANNELS:
                if channel == "context500" and not data.support[row]:
                    continue
                for provider in retrieval.FAMILIES:
                    for kind in LISTS:
                        expected.add((int(data.ids[row]), channel, provider, kind))
        seen = set()
        local_lists = {}
        context_lists = {}
        pending = []
        for record in chunk.get("records", []):
            key = (record.get("query_id"), record.get("channel"),
                   record.get("target_family"), record.get("list"))
            if key not in expected or key in seen:
                raise ValueError(f"Unexpected or duplicate query/channel/provider/list: {path}")
            seen.add(key)
            query_id, channel, provider, kind = key
            query = int(np.searchsorted(data.ids, query_id))
            if int(record.get("query_source_code", -1)) != int(data.meta["source_code"][query]) or \
                    int(record.get("query_track", -1)) != int(data.meta["capture_track"][query]) or \
                    int(record.get("support_label", -2)) != int(support_labels[query]) or \
                    record.get("energy_distance") is not None:
                raise ValueError("Search record differs from metadata or fabricates energy")
            if not isinstance(record.get("control_censored"), bool):
                raise ValueError("Control censoring must be an explicit boolean")
            partner_rows = _rows(data, record.get("partner_ids", []))
            _list_check(data, query, record, partner_rows)
            pending.append((record, query, partner_rows))
            if channel == "local":
                local_lists[(query_id, provider, kind)] = set(map(int, partner_rows))
            else:
                context_lists[(query_id, provider, kind)] = set(map(int, partner_rows))
        if seen != expected:
            raise ValueError(f"Incomplete query/channel/provider/list coverage: {path}")
        # Commit this chunk's counts only after every row passed validation.
        for record, query, partner_rows in pending:
            channel, kind, provider = record["channel"], record["list"], record["target_family"]
            source = int(data.meta["source_code"][query])
            support = int(support_labels[query])
            key = (channel, kind, source, support, provider)
            slot = grouped[key]
            slot["lists"] += 1
            slot["match_entries"] += len(partner_rows)
            slot["short_lists"] += int(len(partner_rows) < 8)
            slot["missing_slots"] += 8 - len(partner_rows)
            slot["controls_censored"] += int(record["control_censored"])
            for row, distance in zip(partner_rows, record["exact_l2"]):
                incoming[channel, kind][row] += 1
                slot["l2"].add(distance)
                target_source = int(data.meta["source_code"][row])
                pairs[(channel, kind, source, target_source, support, provider)] += 1
        for key, local in local_lists.items():
            if key not in context_lists:
                continue
            context = context_lists[key]
            kind = key[2]
            shared = len(local & context)
            query = int(np.searchsorted(data.ids, key[0]))
            source_key = (kind, int(data.meta["source_code"][query]),
                          int(support_labels[query]), key[1])
            for slot in (overlap[kind], overlap_by_source[source_key]):
                slot["comparisons"] += 1
                slot["shared_entries"] += shared
                slot["union_entries"] += len(local | context)
                slot["any_shared"] += int(shared > 0)
    summary = {
        "schema": "national_a_catalogue_summary/1",
        "materialization_binding_sha256": data.binding_sha,
        "search_run_sha256": retrieval.sha256(root / "search_run.json"),
        "qualification_sha256": run["qualification_sha256"],
        "panel_ids_sha256": panel["panel_ids_sha256"],
        "index_hashes": qualification["index_hashes"],
        "retrieval": "approximate HNSW candidate lists, exact float64 L2 reranking",
        "distance_channels": {"local": "source-precision local L2",
                              "context500": "exact full-donor 500m context-mean L2"},
        "population_unit": "eligible panorama capture, not area or independent human experience",
        "energy_distance": "uncomputed",
        "anchor_count": data.n, "search_chunk_count": len(files),
        "query_coverage": {channel: {"unique_query_captures": count,
                                     "unique_recorded_groups": len(np.unique(data.meta["group_id"][
                                         np.ones(data.n, bool) if channel == "local" else data.support])),
                                     "unique_occupied_1km_cells": len({tuple(map(int, cell)) for cell in data.cell[
                                         np.ones(data.n, bool) if channel == "local" else data.support]})}
                           for channel, count in query_count.items()},
        "fields": _field_summary(data),
        "support_medians": support_medians,
        "incoming_concentration": {f"{channel}_{kind}": _incoming_summary(data, counts)
                                   for (channel, kind), counts in incoming.items()},
        "source_support_provider_lists": [
            {"channel": channel, "list": kind, "query_source_code": source,
             "query_support_label": support, "target_provider_family": provider,
             "lists": slot["lists"], "match_entries": slot["match_entries"],
             "short_lists": slot["short_lists"], "missing_slots": slot["missing_slots"],
             "censored_control_lists": slot["controls_censored"], "exact_l2": slot["l2"].output()}
            for (channel, kind, source, support, provider), slot in sorted(grouped.items())],
        "source_pair_match_entries": [
            {"channel": channel, "list": kind, "query_source_code": source,
             "partner_source_code": target_source, "query_support_label": support,
             "target_provider_family": provider, "match_entries": count,
             "same_provider_family": retrieval.family(source) == retrieval.family(target_source)}
            for (channel, kind, source, target_source, support, provider), count in sorted(pairs.items())],
        "local_context_list_overlap": {kind: {**slot,
            "mean_shared_entries_per_comparison": slot["shared_entries"] / slot["comparisons"] if slot["comparisons"] else None,
            "pooled_jaccard": slot["shared_entries"] / slot["union_entries"] if slot["union_entries"] else None}
            for kind in LISTS for slot in (overlap[kind],)},
        "local_context_overlap_by_source_support_provider": [
            {"list": kind, "query_source_code": source, "query_support_label": support,
             "target_provider_family": provider, **slot,
             "mean_shared_entries_per_comparison": slot["shared_entries"] / slot["comparisons"] if slot["comparisons"] else None,
             "pooled_jaccard": slot["shared_entries"] / slot["union_entries"] if slot["union_entries"] else None}
            for (kind, source, support, provider), slot in sorted(overlap_by_source.items())],
        "notes": ["Counts are capture-weighted and constrained to retained approximate lists.",
                  "Short lists reflect candidate-search limits, not proven absence of distant partners.",
                  "1 km cells are display-diversity units only; no regional inference is made."]}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--materialized", required=True, type=Path)
    parser.add_argument("--retrieval", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    data = retrieval.Materialized(args.materialized, vectors=False)
    result = summarize(data, args.retrieval)
    atomic_json(args.output, result)
    print(json.dumps({"output": str(args.output), "anchor_count": result["anchor_count"],
                      "search_chunk_count": result["search_chunk_count"]}))


if __name__ == "__main__":
    main()
