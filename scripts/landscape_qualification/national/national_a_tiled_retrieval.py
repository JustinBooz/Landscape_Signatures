"""Fixed, geographically tiled national A analogue qualification.

Metadata freeze is the only stage that precedes vector access.  Production
catalogue search is deliberately outside this qualification command.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import resource
import time
from pathlib import Path

import numpy as np

try:
    from . import national_a_retrieval as old
except ImportError:
    import national_a_retrieval as old

DIM = old.DIM
TILE = 50_000
MIN = 100_000.0
EXACT_TILE = 2048
K = 8
SEED = 20261233
M = 32
EF_BUILD = 120
START_K = 512
START_EF = 1024
PROTOCOL = Path(__file__).resolve().parents[3] / "v2/package_a_tiled_retrieval_protocol_20261231.md"
FAMILIES = old.FAMILIES
CHANNELS = ("local", "context500")


def digest_ids(ids):
    return hashlib.sha256(np.asarray(ids, np.int64).tobytes()).hexdigest()


def file_id(path):
    return old.file_identity(Path(path))


def _checked_json(path, expected):
    value = json.loads(Path(path).read_text())
    if any(value.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Stale binding: {path}")
    return value


class Data:
    """One-process metadata cache; source arrays remain read-only memmaps."""

    def __init__(self, root: Path, *, vectors=False):
        self.root = Path(root)
        self.materialized = self.root / "materialized"
        self.descriptive = self.root / "descriptive_20261231"
        self.original_path = self.materialized / "binding.json"
        self.descriptive_path = self.descriptive / "binding.json"
        self.original = json.loads(self.original_path.read_text())
        self.binding = json.loads(self.descriptive_path.read_text())
        self.original_sha = old.sha256(self.original_path)
        self.binding_sha = old.sha256(self.descriptive_path)
        self.protocol_sha = old.sha256(PROTOCOL)
        if self.original.get("model") != old.MODEL or self.original.get("axes") != DIM or \
                self.binding.get("axes") != DIM or self.binding.get("materialized_binding_sha256") != self.original_sha or \
                self.binding.get("descriptive_only") is not True or \
                self.binding.get("split_safe_for_validation") is not False or \
                self.binding.get("weighting") != "capture_equal" or \
                self.binding.get("minimum_donors") != 1:
            raise ValueError("Source/precision/access binding differs")
        self.ids = np.load(self.materialized / "anchors.npy", mmap_mode="r", allow_pickle=False)
        if self.ids.dtype != np.int64 or self.ids.ndim != 1 or \
                len(self.ids) != self.binding["anchor_count"] or \
                np.any(np.diff(self.ids) <= 0) or digest_ids(self.ids) != self.binding["anchor_ids_sha256"]:
            raise ValueError("Anchor roster differs")
        self.n = len(self.ids)
        status = _checked_json(self.descriptive / "status.json", {
            "binding_sha256": self.binding_sha, "complete": True,
            "rows_completed": self.n, "target_rows": self.n})
        size = int(self.binding["chunk_size"])
        count = math.ceil(self.n / size)
        if status.get("chunks_completed") != count:
            raise ValueError("Incomplete descriptive chunks")
        names = ("capture_id", "capture_e", "capture_n", "group_id", "source_code",
                 "capture_track", "available", "donor_count", "own_group_fraction",
                 "own_group_count", "group_count", "source_counts", "track_counts")
        parts = {name: [] for name in names}
        means_identity = {str(r): file_id(self.descriptive / f"means_{r}.npy") for r in (100, 250, 500, 1000)}
        for i in range(count):
            start, stop = i * size, min((i + 1) * size, self.n)
            path = self.descriptive / "chunks" / f"chunk_{i:06d}.npz"
            receipt = _checked_json(path.with_suffix(".json"), {
                "binding_sha256": self.binding_sha, "start": start, "stop": stop,
                "rows": stop - start, "metadata_identity": file_id(path),
                "mean_file_identities": means_identity,
                "anchor_ids_sha256": digest_ids(self.ids[start:stop])})
            if old.sha256(path) != receipt.get("metadata_sha256"):
                raise ValueError(f"Descriptive metadata hash differs: {path}")
            with np.load(path, allow_pickle=False) as z:
                if not np.array_equal(z["capture_id"], self.ids[start:stop]):
                    raise ValueError("Descriptive chunk row order differs")
                for name in names:
                    parts[name].append(np.asarray(z[name]))
        self.meta = {name: np.concatenate(part) for name, part in parts.items()}
        if np.any(self.meta["capture_track"] == 3) or \
                not np.isin(self.meta["source_code"], (0, 1, 2, 3)).all() or \
                not np.array_equal(self.meta["available"], self.meta["donor_count"] > 0) or \
                not np.isfinite(self.meta["capture_e"]).all() or \
                not np.isfinite(self.meta["capture_n"]).all():
            raise PermissionError("Protected or invalid descriptive observation")
        self.family = old.family(self.meta["source_code"])
        self.support = self.meta["available"][:, 2].astype(bool)
        self.donors = self.meta["donor_count"][:, 2].astype(np.int32)
        self.cell = np.column_stack((np.floor(self.meta["capture_e"] / 1000).astype(np.int32),
                                     np.floor(self.meta["capture_n"] / 1000).astype(np.int32)))
        self.tiles = np.column_stack((np.floor(self.meta["capture_e"] / TILE).astype(np.int32),
                                      np.floor(self.meta["capture_n"] / TILE).astype(np.int32)))
        self._tile_group_cache = {}
        self.mean_identity = means_identity["500"]
        if vectors:
            self.open_vectors()

    def open_vectors(self):
        receipt = _checked_json(self.materialized / "bank_receipt.json", {
            "binding_sha256": self.original_sha, "status": "complete",
            "bank_identity": file_id(self.materialized / "bank.npy")})
        if self.binding.get("bank_receipt_sha256") != old.sha256(self.materialized / "bank_receipt.json") or \
                receipt.get("bank_sha256") is None or \
                self.binding.get("bank_identity") != receipt["bank_identity"] or \
                file_id(self.descriptive / "means_500.npy") != self.mean_identity:
            raise ValueError("Source score payload binding differs")
        self.bank_ids = np.load(self.materialized / "bank_ids.npy", mmap_mode="r", allow_pickle=False)
        self.bank = np.load(self.materialized / "bank.npy", mmap_mode="r", allow_pickle=False)
        self.mean500 = np.load(self.descriptive / "means_500.npy", mmap_mode="r", allow_pickle=False)
        if self.bank_ids.dtype != np.int64 or digest_ids(self.bank_ids) != self.binding["bank_ids_sha256"] or \
                self.bank.dtype != np.float32 or self.bank.shape != (len(self.bank_ids), DIM) or \
                self.mean500.dtype != np.float64 or self.mean500.shape != (self.n, DIM):
            raise ValueError("Score precision/shape differs")
        positions = np.searchsorted(self.bank_ids, self.ids)
        if np.any(positions >= len(self.bank_ids)) or not np.array_equal(self.bank_ids[positions], self.ids):
            raise PermissionError("Anchor absent from permitted source bank")
        self.bank_rows = positions

    def vector(self, channel, rows):
        rows = np.asarray(rows, np.int64)
        if channel == "local":
            return np.asarray(self.bank[self.bank_rows[rows]], np.float64)
        if channel == "context500" and self.support[rows].all():
            return np.asarray(self.mean500[rows], np.float64)
        raise ValueError("Unavailable context or unknown channel")

    def reference_rows(self, channel, target_family):
        mask = self.family == target_family
        if channel == "context500":
            mask &= self.support
        return np.flatnonzero(mask)


def tile_relation(e, n, tx, ty, size=TILE):
    """Classify the complete half-open LV95 rectangle conservatively."""
    left, bottom = tx * size, ty * size
    right, top = left + size, bottom + size
    dx = max(left - e, 0.0, e - right)
    dy = max(bottom - n, 0.0, n - top)
    min2 = dx * dx + dy * dy
    max2 = max((x - e) ** 2 + (y - n) ** 2
               for x in (left, right) for y in (bottom, top))
    if max2 < MIN * MIN:
        return "inside"
    if min2 >= MIN * MIN:
        return "outside"
    return "crossing"


def tile_groups(data, channel, family):
    cache = getattr(data, "_tile_group_cache", None)
    if cache is not None and (channel, family) in cache:
        return cache[channel, family]
    rows = data.reference_rows(channel, family)
    if not len(rows):
        return {}
    keys = data.tiles[rows]
    order = np.lexsort((keys[:, 1], keys[:, 0]))
    rows, keys = rows[order], keys[order]
    breaks = np.flatnonzero(np.any(keys[1:] != keys[:-1], axis=1)) + 1
    result = {}
    for part in np.split(np.arange(len(rows)), breaks):
        result[tuple(map(int, keys[part[0]]))] = rows[part]
    if cache is not None:
        cache[channel, family] = result
    return result


def freeze_panels(data, out, old_panel_path=None, supplemental_path=None):
    """Outcome-blind source/median strata and disjoint geographic cells."""
    out = Path(out)
    old_panel_path = Path(old_panel_path or data.root / "retrieval/panel.json")
    supplemental_path = Path(supplemental_path or data.root / "retrieval/unsupported_panel.json")
    old_main = json.loads(old_panel_path.read_text())
    old_extra = json.loads(supplemental_path.read_text())
    if old_main.get("binding_sha256") != data.original_sha or \
            old_extra.get("binding_sha256") != data.original_sha:
        raise ValueError("Old diagnostic panel binding differs")
    old_ids = np.asarray(old_main["panel_ids"] + old_extra["panel_ids"], np.int64)
    if len(old_ids) != 144 or len(np.unique(old_ids)) != 144:
        raise ValueError("Expected 144 unique old diagnostic IDs")
    excluded = set(map(int, old_ids))
    labels, medians = old.support_strata(data)
    rng = np.random.default_rng(SEED)

    def choose(rows, count):
        rows = np.asarray(rows, np.int64)
        order = rng.permutation(rows)
        cells = np.column_stack((np.floor(data.meta["capture_e"][order] / 20_000).astype(int),
                                 np.floor(data.meta["capture_n"][order] / 20_000).astype(int)))
        seen, first, rest = set(), [], []
        for row, cell in zip(order, cells):
            key = tuple(map(int, cell))
            if key in seen:
                rest.append(int(row))
            else:
                seen.add(key)
                first.append(int(row))
        selected = (first + rest)[:count]
        return selected, {"available_rows": len(rows), "available_cells": len(seen),
                          "selected": len(selected), "distinct_cell_selected": min(count, len(first))}

    fresh, strata = [], {}
    for source in range(4):
        for support in (0, 1):
            rows = np.flatnonzero((data.meta["source_code"] == source) & (labels == support) &
                                  ~np.isin(data.ids, old_ids))
            selected, detail = choose(rows, 24)
            fresh.extend(selected)
            strata[f"source{source}_{'low' if support == 0 else 'high'}"] = detail
    fresh_ids = np.asarray(data.ids[fresh], np.int64)
    excluded.update(map(int, fresh_ids))
    zero, zero_strata = [], {}
    for source in range(4):
        rows = np.flatnonzero((data.meta["source_code"] == source) & ~data.support &
                              ~np.isin(data.ids, list(excluded)))
        chosen, detail = choose(rows, 4)
        zero.extend(chosen)
        zero_strata[str(source)] = detail
    frozen = {"schema": "national_a_tiled_panels/1", "binding_sha256": data.binding_sha,
              "original_binding_sha256": data.original_sha, "protocol_sha256": data.protocol_sha,
              "seed": SEED, "support_medians": medians, "fresh_strata": strata,
              "fresh_ids": fresh_ids.tolist(), "fresh_ids_sha256": digest_ids(fresh_ids),
              "old_ids": old_ids.tolist(), "old_ids_sha256": digest_ids(old_ids),
              "old_main_sha256": old.sha256(old_panel_path),
              "old_extra_sha256": old.sha256(supplemental_path),
              "zero_strata": zero_strata, "zero_ids": np.asarray(data.ids[zero], np.int64).tolist(),
              "zero_ids_sha256": digest_ids(data.ids[zero])}
    path = out / "panels.json"
    if path.exists():
        if json.loads(path.read_text()) != frozen:
            raise ValueError("Frozen panels differ; refuse overwrite")
    else:
        old.atomic_json(path, frozen)
    return frozen


def checked_panels(data, out):
    panel = _checked_json(Path(out) / "panels.json", {
        "binding_sha256": data.binding_sha, "protocol_sha256": data.protocol_sha})
    for name in ("fresh", "old", "zero"):
        ids = np.asarray(panel[f"{name}_ids"], np.int64)
        if digest_ids(ids) != panel[f"{name}_ids_sha256"] or \
                not np.isin(ids, data.ids).all():
            raise ValueError(f"Frozen {name} panel differs")
    return panel


def tile_path(out, channel, family, key):
    return Path(out) / "indexes" / f"{channel}_{family}_{key[0]}_{key[1]}.faiss"


def build_indexes(data, out, *, threads=16):
    """Per-tile atomic write, hash-bound resume; exact small tiles need no index."""
    faiss = old.require_faiss()
    faiss.omp_set_num_threads(threads)
    out = Path(out)
    panel = checked_panels(data, out)
    records = []
    started = time.monotonic()
    expected_tiles = sum(len([rows for rows in tile_groups(data, ch, f).values() if len(rows) > EXACT_TILE])
                         for ch in CHANNELS for f in range(3))
    for channel in CHANNELS:
        for family in range(3):
            for key, rows in tile_groups(data, channel, family).items():
                if len(rows) <= EXACT_TILE:
                    continue
                path = tile_path(out, channel, family, key)
                receipt_path = path.with_suffix(".json")
                expected = {"binding_sha256": data.binding_sha,
                            "panel_sha256": old.sha256(out / "panels.json"),
                            "channel": channel, "family": family, "tile": list(key),
                            "rows": len(rows), "row_ids_sha256": digest_ids(data.ids[rows]),
                            "M": M, "efConstruction": EF_BUILD, "axes": DIM}
                if path.exists() or receipt_path.exists():
                    if not path.exists() or not receipt_path.exists():
                        raise ValueError(f"Incomplete tile index: {path}")
                    receipt = _checked_json(receipt_path, expected)
                    if old.sha256(path) != receipt.get("index_sha256"):
                        raise ValueError(f"Tile index hash differs: {path}")
                    records.append(receipt)
                    print(json.dumps({"stage": "build-index", "tiles_completed": len(records),
                                      "tiles_total": expected_tiles, "reused": True}), flush=True)
                    continue
                t0 = time.monotonic()
                base = faiss.IndexHNSWFlat(DIM, M, faiss.METRIC_L2)
                base.hnsw.efConstruction = EF_BUILD
                index = faiss.IndexIDMap2(base)
                for start in range(0, len(rows), 2048):
                    part = rows[start:start + 2048]
                    index.add_with_ids(np.ascontiguousarray(data.vector(channel, part).astype(np.float32)),
                                       np.asarray(part, np.int64))
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix(".tmp.faiss")
                faiss.write_index(index, str(temporary))
                os.replace(temporary, path)
                receipt = {"schema": "national_a_tiled_index/1", **expected,
                           "index_sha256": old.sha256(path), "index_bytes": path.stat().st_size,
                           "threads": threads, "elapsed_seconds": time.monotonic() - t0,
                           "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
                old.atomic_json(receipt_path, receipt)
                records.append(receipt)
                print(json.dumps({"stage": "build-index", "tiles_completed": len(records),
                                  "tiles_total": expected_tiles, "elapsed_seconds": time.monotonic() - started,
                                  "eta_seconds": (time.monotonic() - started) *
                                      (expected_tiles - len(records)) / max(1, len(records))}), flush=True)
                del index
    manifest = {"schema": "national_a_tiled_indexes/1", "binding_sha256": data.binding_sha,
                "panel_sha256": old.sha256(out / "panels.json"), "records": records}
    old.atomic_json(out / "indexes.json", manifest)
    return manifest


def load_indexes(data, out, *, threads=16):
    faiss = old.require_faiss()
    faiss.omp_set_num_threads(threads)
    out = Path(out)
    manifest = _checked_json(out / "indexes.json", {
        "binding_sha256": data.binding_sha, "panel_sha256": old.sha256(out / "panels.json")})
    indexes = {}
    expected_count = 0
    for channel in CHANNELS:
        for family in range(3):
            for key, rows in tile_groups(data, channel, family).items():
                if len(rows) > EXACT_TILE:
                    expected_count += 1
    if len(manifest["records"]) != expected_count:
        raise ValueError("Incomplete tile index manifest")
    for record in manifest["records"]:
        path = tile_path(out, record["channel"], record["family"], record["tile"])
        _checked_json(path.with_suffix(".json"), {k: record[k] for k in
                      ("binding_sha256", "panel_sha256", "channel", "family", "tile", "rows", "row_ids_sha256")})
        if old.sha256(path) != record["index_sha256"]:
            raise ValueError("Tile index hash differs")
        index = faiss.read_index(str(path))
        if index.ntotal != record["rows"]:
            raise ValueError("Tile index row count differs")
        indexes[(record["channel"], record["family"], tuple(record["tile"]))] = index
    return indexes


def _exact_tile(data, query, channel, rows, *, block=2048):
    qvec = data.vector(channel, [query])[0]
    selected, distances = [], []
    for start in range(0, len(rows), block):
        part = rows[start:start + block]
        good = part[old.eligible(data, query, part)]
        if len(good):
            selected.append(good)
            distances.append(old.exact_distances(qvec, data.vector(channel, good)))
    if selected:
        return np.concatenate(selected), np.concatenate(distances)
    return np.empty(0, np.int64), np.empty(0, np.float64)


def _ann_tile(data, query, channel, rows, index):
    faiss = old.require_faiss()
    qvec = data.vector(channel, [query])[0]
    count = min(START_K, len(rows))
    tried = []
    candidates = np.empty(0, np.int64)
    while True:
        ef = max(START_EF, 2 * count)
        faiss.downcast_index(index.index).hnsw.efSearch = ef
        _, found = index.search(np.ascontiguousarray(qvec[None].astype(np.float32)), count)
        found = np.asarray(found[0], np.int64)
        found = np.unique(found[found >= 0])
        if np.any(~np.isin(found, rows)):
            raise ValueError("Index returned row outside tile")
        candidates = np.union1d(candidates, found)
        good = candidates[old.eligible(data, query, candidates)]
        distances = old.exact_distances(qvec, data.vector(channel, good)) if len(good) else np.empty(0)
        _, diverse = old.rank_lists(data, good, distances)
        # Rank_lists caps at eight; evaluate the same greedy rule to 16 here.
        ordered = good[np.lexsort((data.ids[good], distances))]
        groups, cells, diverse16 = set(), set(), 0
        for row in ordered:
            group = int(data.meta["group_id"][row]); cell = tuple(map(int, data.cell[row]))
            if group in groups or cell in cells:
                continue
            groups.add(group); cells.add(cell); diverse16 += 1
            if diverse16 >= 16:
                break
        tried.append({"k": count, "efSearch": ef, "returned": len(found),
                      "eligible": len(good), "diverse16": diverse16})
        if diverse16 >= 16 or count >= len(rows):
            break
        count = min(len(rows), 2 * count)
    if diverse16 < 16:
        exact_rows, exact_distances = _exact_tile(data, query, channel, rows)
        return exact_rows, exact_distances, tried, len(rows), len(candidates)
    return good, distances, tried, 0, len(candidates)


def search_one(data, query, channel, target_family, indexes):
    """Exact crossing tiles plus fixed HNSW/exact exterior candidate method."""
    if channel == "context500" and not data.support[query]:
        raise ValueError("Context unavailable for query")
    e = float(data.meta["capture_e"][query]); n = float(data.meta["capture_n"][query])
    candidates, distances, tile_records = [], [], []
    counts = {"inside_tiles": 0, "crossing_tiles": 0, "outside_tiles": 0,
              "boundary_exact_refs": 0, "small_exact_refs": 0,
              "fallback_exact_refs": 0, "ann_candidates": 0,
              "boundary_exact_seconds": 0.0, "small_exact_seconds": 0.0,
              "ann_and_rerank_seconds": 0.0, "fallback_exact_seconds": 0.0}
    for key, rows in tile_groups(data, channel, target_family).items():
        relation = tile_relation(e, n, *key)
        if relation == "inside":
            counts["inside_tiles"] += 1
            continue
        counts[f"{relation}_tiles"] += 1
        tried = []
        t0 = time.monotonic()
        if relation == "crossing":
            chosen, dist = _exact_tile(data, query, channel, rows)
            counts["boundary_exact_refs"] += len(rows)
            counts["boundary_exact_seconds"] += time.monotonic() - t0
            operation = "exact_boundary"
        elif len(rows) <= EXACT_TILE:
            chosen, dist = _exact_tile(data, query, channel, rows)
            counts["small_exact_refs"] += len(rows)
            counts["small_exact_seconds"] += time.monotonic() - t0
            operation = "exact_small"
        else:
            index = indexes[(channel, target_family, key)]
            chosen, dist, tried, fallback, ann = _ann_tile(data, query, channel, rows, index)
            counts["fallback_exact_refs"] += fallback
            counts["ann_candidates"] += ann
            counts["fallback_exact_seconds" if fallback else "ann_and_rerank_seconds"] += time.monotonic() - t0
            operation = "exact_fallback" if fallback else "hnsw_candidates"
        candidates.append(chosen); distances.append(dist)
        tile_records.append({"tile": list(key), "relation": relation, "reference_count": len(rows),
                             "operation": operation, "eligible_candidates": len(chosen), "depths": tried})
    all_rows = np.concatenate(candidates) if candidates else np.empty(0, np.int64)
    all_distances = np.concatenate(distances) if distances else np.empty(0, np.float64)
    if len(np.unique(all_rows)) != len(all_rows):
        raise ValueError("Duplicate candidate across tiles")
    t_rank = time.monotonic()
    raw, diverse = old.rank_lists(data, all_rows, all_distances)
    return {"raw": raw, "diverse": diverse, "candidate_count": len(all_rows),
            "eligible_candidate_count": len(all_rows), "raw_shortfall": K - len(raw),
            "diversity_shortfall": K - len(diverse), "tile_records": tile_records,
            "global_rerank_seconds": time.monotonic() - t_rank, **counts}


def _rows_from_ids(data, ids):
    ids = np.asarray(ids, np.int64)
    rows = np.searchsorted(data.ids, ids)
    if np.any(rows >= data.n) or not np.array_equal(data.ids[rows], ids):
        raise ValueError("Panel ID absent")
    return rows


def audit(data, out, indexes, *, panels=("fresh", "old", "zero")):
    out = Path(out)
    frozen = checked_panels(data, out)
    index_sha = old.sha256(out / "indexes.json")
    records = []
    for panel_name in panels:
        for query in _rows_from_ids(data, frozen[f"{panel_name}_ids"]):
            source = int(data.meta["source_code"][query])
            stratum = "zero" if not data.support[query] else \
                ("high" if data.donors[query] >= frozen["support_medians"][FAMILIES[data.family[query]]]["median_donors"] else "low")
            for channel in CHANNELS:
                if channel == "context500" and not data.support[query]:
                    continue
                for family in range(3):
                    path = out / "audit_parts" / panel_name / f"{channel}_{int(data.ids[query])}_{FAMILIES[family].lower()}.json"
                    expected = {"binding_sha256": data.binding_sha,
                                "panel_sha256": old.sha256(out / "panels.json"),
                                "index_manifest_sha256": index_sha,
                                "protocol_sha256": data.protocol_sha}
                    if path.exists():
                        previous = _checked_json(path, expected)
                        record = previous["record"]
                    else:
                        t0 = time.monotonic()
                        truth_started = time.monotonic()
                        truth = old.exact_full_reference(data, int(query), channel, family)
                        truth_seconds = time.monotonic() - truth_started
                        method_started = time.monotonic()
                        approx = search_one(data, int(query), channel, family, indexes)
                        method_seconds = time.monotonic() - method_started
                        qvec = data.vector(channel, [query])[0]
                        record = {"panel": panel_name, "channel": channel,
                                  "query_id": int(data.ids[query]), "query_source": source,
                                  "query_support": stratum, "target_family": FAMILIES[family],
                                  "reference_eligible": truth["eligible_reference_count"],
                                  "exact_raw_ids": data.ids[truth["raw"]].astype(int).tolist(),
                                  "exact_diversity_ids": data.ids[truth["diverse"]].astype(int).tolist(),
                                  "exact_raw_l2": old.exact_distances(qvec, data.vector(channel, truth["raw"])).tolist(),
                                  "exact_diversity_l2": old.exact_distances(qvec, data.vector(channel, truth["diverse"])).tolist(),
                                  "approx_raw_ids": data.ids[approx["raw"]].astype(int).tolist(),
                                  "approx_diversity_ids": data.ids[approx["diverse"]].astype(int).tolist(),
                                  "approx_raw_l2": old.exact_distances(qvec, data.vector(channel, approx["raw"])).tolist(),
                                  "approx_diversity_l2": old.exact_distances(qvec, data.vector(channel, approx["diverse"])).tolist(),
                                  "raw_recall": old.recall(approx["raw"], truth["raw"]),
                                  "diversity_recall": old.recall(approx["diverse"], truth["diverse"]),
                                  "truth_seconds": truth_seconds, "method_search_seconds": method_seconds,
                                  "elapsed_seconds": time.monotonic() - t0,
                                  **{k: v for k, v in approx.items() if k not in ("raw", "diverse")}}
                        old.atomic_json(path, {"schema": "national_a_tiled_audit_part/1",
                                               **expected, "record": record})
                    records.append(record)
                    print(json.dumps({"stage": "audit", "panel": panel_name, "channel": channel,
                                      "query_id": int(data.ids[query]), "target_family": FAMILIES[family],
                                      "records_completed": len(records), "method_seconds": record["method_search_seconds"],
                                      "truth_seconds": record["truth_seconds"]}), flush=True)
    gates = {}
    for panel_name in panels:
        for channel in CHANNELS:
            for kind in ("raw", "diversity"):
                selected = [x for x in records if x["panel"] == panel_name and
                            x["channel"] == channel and x[f"{kind}_recall"] is not None]
                pooled = float(np.mean([x[f"{kind}_recall"] for x in selected])) if selected else None
                strata = {}
                for source in range(4):
                    for support in (("zero",) if panel_name == "zero" else ("low", "high")):
                        for family in FAMILIES:
                            vals = [x[f"{kind}_recall"] for x in selected if
                                    x["query_source"] == source and x["query_support"] == support and
                                    x["target_family"] == family]
                            strata[f"source{source}_{support}_{family}"] = {
                                "count": len(vals), "mean": float(np.mean(vals)) if vals else None,
                                "minimum": float(min(vals)) if vals else None}
                gates[f"{panel_name}_{channel}_{kind}"] = {
                    "pooled_mean": pooled, "minimum": float(min(x[f"{kind}_recall"] for x in selected)) if selected else None,
                    "strata": strata, "pass": pooled is not None and pooled >= .95 and
                    all(v["mean"] is None or v["mean"] >= .90 for v in strata.values())}
    fresh_keys = [f"fresh_{channel}_{kind}" for channel in CHANNELS for kind in ("raw", "diversity")]
    zero_keys = [f"zero_local_{kind}" for kind in ("raw", "diversity")]
    result = {"schema": "national_a_tiled_audit/1", "binding_sha256": data.binding_sha,
              "panel_sha256": old.sha256(out / "panels.json"), "index_manifest_sha256": index_sha,
              "protocol_sha256": data.protocol_sha, "records": records, "gates": gates,
              "fresh_admitted": all(gates[k]["pass"] for k in fresh_keys),
              "zero_local_admitted": all(gates[k]["pass"] for k in zero_keys)}
    old.atomic_json(out / "audit.json", result)
    return result


def benchmark(data, out):
    """Summarize measured audit parts, separating exact and ANN work."""
    out = Path(out)
    audit_result = _checked_json(out / "audit.json", {"binding_sha256": data.binding_sha})
    records = [r for r in audit_result["records"] if r["panel"] == "fresh"]
    if not records:
        raise ValueError("No fresh audit measurements")
    elapsed = np.asarray([r["method_search_seconds"] for r in records], float)
    truth_elapsed = np.asarray([r["truth_seconds"] for r in records], float)
    result = {"schema": "national_a_tiled_benchmark/1", "binding_sha256": data.binding_sha,
              "audit_sha256": old.sha256(out / "audit.json"), "measured_query_provider_channels": len(records),
              "mean_seconds": float(elapsed.mean()), "median_seconds": float(np.median(elapsed)),
              "mean_exact_truth_seconds": float(truth_elapsed.mean()),
              "mean_boundary_exact_seconds": float(np.mean([r["boundary_exact_seconds"] for r in records])),
              "mean_small_exact_seconds": float(np.mean([r["small_exact_seconds"] for r in records])),
              "mean_ann_and_rerank_seconds": float(np.mean([r["ann_and_rerank_seconds"] for r in records])),
              "mean_fallback_exact_seconds": float(np.mean([r["fallback_exact_seconds"] for r in records])),
              "mean_global_rerank_seconds": float(np.mean([r["global_rerank_seconds"] for r in records])),
              "boundary_exact_refs": int(sum(r["boundary_exact_refs"] for r in records)),
              "small_exact_refs": int(sum(r["small_exact_refs"] for r in records)),
              "fallback_exact_refs": int(sum(r["fallback_exact_refs"] for r in records)),
              "ann_candidates": int(sum(r["ann_candidates"] for r in records)),
              "serial_scalar_projection_seconds": float(elapsed.mean() * (3 * data.n + 3 * int(data.support.sum()))),
              "serial_scalar_projection_records": 3 * data.n + 3 * int(data.support.sum()),
              "projection_note": "Scalar serial projection, not a workstation completion forecast; panel geography and batching/parallel throughput may differ"}
    old.atomic_json(out / "benchmark.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze-panel", "build-index", "audit", "benchmark", "status"))
    parser.add_argument("--root", type=Path, required=True, help="Package A national directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args(argv)
    if not 1 <= args.threads <= 16:
        parser.error("threads must be 1..16")
    data = Data(args.root, vectors=False)
    if args.stage == "freeze-panel":
        print(json.dumps(freeze_panels(data, args.out), indent=2)); return
    checked_panels(data, args.out)
    if args.stage == "status":
        print(json.dumps({"binding_sha256": data.binding_sha,
                          "indexes": (args.out / "indexes.json").exists(),
                          "audit": (args.out / "audit.json").exists(),
                          "benchmark": (args.out / "benchmark.json").exists()}, indent=2)); return
    if args.stage == "benchmark":
        print(json.dumps(benchmark(data, args.out), indent=2)); return
    data.open_vectors()
    if args.stage == "build-index":
        result = build_indexes(data, args.out, threads=args.threads)
        print(json.dumps({"index_count": len(result["records"])})); return
    indexes = load_indexes(data, args.out, threads=args.threads)
    result = audit(data, args.out, indexes)
    print(json.dumps({"fresh_admitted": result["fresh_admitted"],
                      "zero_local_admitted": result["zero_local_admitted"]}))


if __name__ == "__main__":
    main()
