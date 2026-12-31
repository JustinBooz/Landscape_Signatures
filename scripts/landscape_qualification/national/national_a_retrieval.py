"""Native-axis, bounded national Package A analogue retrieval.

The CLI deliberately separates metadata-only panel freeze from every vector
operation.  Approximate HNSW candidates are always reranked with original
precision.  The exact audit scans only the frozen 96-query panel, never a
national all-pairs matrix.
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

DIM = 2112
MODEL = "9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475"
PROTOCOL = Path(__file__).resolve().parents[3] / "v2/package_a_national_retrieval_20261231.md"
FAMILIES = ("Google", "Mapillary", "Apple")
SOURCE_FAMILY = np.array([0, 1, 1, 2], np.int8)
DEPTHS = (256, 1024, 4096)
K = 8
SEED = 20261231
MIN_KM = 100_000.0


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def file_identity(path: Path) -> dict:
    stat = Path(path).stat()
    return {"device": stat.st_dev, "inode": stat.st_ino, "bytes": stat.st_size}


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
    os.replace(temporary, path)


def atomic_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez(temporary, **arrays)
    os.replace(temporary, path)


def family(source_code: np.ndarray | int) -> np.ndarray | int:
    source = np.asarray(source_code)
    if np.any((source < 0) | (source > 3)):
        raise ValueError("Unknown source code")
    result = SOURCE_FAMILY[source]
    return int(result) if result.ndim == 0 else result


class Materialized:
    """Read only row-aligned fields; vector payload is opened only on demand."""

    def __init__(self, root: Path, *, vectors: bool = False):
        self.root = Path(root)
        self.binding_path = self.root / "binding.json"
        self.binding = json.loads(self.binding_path.read_text())
        self.binding_sha = sha256(self.binding_path)
        if self.binding.get("model") != MODEL or int(self.binding.get("axes", -1)) != DIM:
            raise ValueError("Materialized model or axes differ")
        self.ids = np.load(self.root / "anchors.npy", mmap_mode="r")
        if self.ids.dtype != np.int64 or self.ids.ndim != 1 or np.any(np.diff(self.ids) <= 0):
            raise ValueError("Anchor IDs must be sorted unique int64")
        self.n = len(self.ids)
        self.meta = self._metadata()
        if not np.array_equal(self.meta["capture_id"], self.ids):
            raise ValueError("Metadata/anchor row alignment differs")
        if np.any(self.meta["capture_track"] == 3):
            raise PermissionError("Protected test row in comparison population")
        if not np.isin(self.meta["source_code"], [0, 1, 2, 3]).all():
            raise ValueError("Invalid source code")
        self.family = family(self.meta["source_code"])
        self.cell = np.column_stack((np.floor(self.meta["capture_e"] / 1000).astype(np.int32),
                                     np.floor(self.meta["capture_n"] / 1000).astype(np.int32)))
        self.support = self.meta["supported"][:, 2].astype(bool)
        self.donors = self.meta["donor_count"][:, 2].astype(np.int32)
        if vectors:
            self.open_vectors()

    def _metadata(self) -> dict[str, np.ndarray]:
        names = ("capture_id", "capture_e", "capture_n", "group_id", "source_code",
                 "capture_track", "donor_count", "supported")
        files = sorted((self.root / "chunks").glob("chunk_*.npz"))
        if not files:
            raise FileNotFoundError("No completed metadata chunks")
        parts: dict[str, list[np.ndarray]] = {k: [] for k in names}
        mean_identity = None
        expected_chunks = math.ceil(self.n / int(self.binding["chunk_size"]))
        if len(files) != expected_chunks:
            raise ValueError("Incomplete metadata chunk set")
        for i, path in enumerate(files):
            if path.name != f"chunk_{i:06d}.npz":
                raise ValueError("Noncontiguous metadata chunks")
            receipt = path.with_suffix(".json")
            if not receipt.exists():
                raise ValueError(f"Unreceipted metadata chunk: {path}")
            marker = json.loads(receipt.read_text())
            start = i * int(self.binding["chunk_size"])
            stop = min(start + int(self.binding["chunk_size"]), self.n)
            expected_ids = np.asarray(self.ids[start:stop], np.int64)
            if marker.get("binding_sha256") != self.binding_sha or \
                    marker.get("start") != start or marker.get("stop") != stop or \
                    marker.get("rows") != stop - start or \
                    marker.get("metadata_bytes") != path.stat().st_size or \
                    marker.get("metadata_identity") != file_identity(path) or \
                    marker.get("metadata_sha256") != sha256(path) or \
                    marker.get("anchor_ids_sha256") != hashlib.sha256(expected_ids.tobytes()).hexdigest():
                raise ValueError(f"Metadata receipt/binding mismatch: {path}")
            current_mean_identity = marker.get("mean_file_identities", {}).get("500")
            if not current_mean_identity or not marker.get("mean_sha256", {}).get("500") or \
                    (mean_identity is not None and current_mean_identity != mean_identity):
                raise ValueError(f"Context mean receipt/identity mismatch: {path}")
            mean_identity = current_mean_identity
            with np.load(path, allow_pickle=False) as packet:
                for name in names:
                    parts[name].append(np.asarray(packet[name]))
        result = {name: np.concatenate(parts[name]) for name in names}
        if len(result["capture_id"]) != self.n:
            raise ValueError("Incomplete metadata chunks")
        for name in ("donor_count", "supported"):
            if result[name].shape != (self.n, 4):
                raise ValueError(f"Wrong {name} shape")
        self.mean500_identity = mean_identity
        return result

    def open_vectors(self) -> None:
        bank_receipt = json.loads((self.root / "bank_receipt.json").read_text())
        if bank_receipt.get("status") != "complete" or \
                bank_receipt.get("binding_sha256") != self.binding_sha or \
                bank_receipt.get("bank_identity") != file_identity(self.root / "bank.npy") or \
                not bank_receipt.get("bank_sha256") or \
                self.mean500_identity != file_identity(self.root / "means_500.npy"):
            raise ValueError("Source bank is not complete/bound")
        self.bank_ids = np.load(self.root / "bank_ids.npy", mmap_mode="r")
        self.bank = np.load(self.root / "bank.npy", mmap_mode="r")
        self.mean500 = np.load(self.root / "means_500.npy", mmap_mode="r")
        if self.bank_ids.dtype != np.int64 or self.bank.dtype != np.float32 or \
                self.bank.shape != (len(self.bank_ids), DIM) or \
                self.mean500.dtype != np.float64 or self.mean500.shape != (self.n, DIM):
            raise ValueError("Bank/context shape or source precision differs")
        if np.any(np.diff(self.bank_ids) <= 0):
            raise ValueError("Bank IDs are not sorted unique")
        positions = np.searchsorted(self.bank_ids, self.ids)
        if np.any(positions >= len(self.bank_ids)) or not np.array_equal(self.bank_ids[positions], self.ids):
            raise PermissionError("Anchor absent from score-access bank")
        self.bank_rows = positions
        sample = np.flatnonzero(self.support)[::max(1, int(self.support.sum()) // 256)]
        if not np.isfinite(self.mean500[sample]).all():
            raise ValueError("Nonfinite supported context mean")

    def vector(self, channel: str, rows: np.ndarray) -> np.ndarray:
        rows = np.asarray(rows, np.int64)
        if channel == "local":
            return np.asarray(self.bank[self.bank_rows[rows]], dtype=np.float64)
        if channel == "context500":
            if not self.support[rows].all():
                raise ValueError("Unsupported context row requested")
            return np.asarray(self.mean500[rows], dtype=np.float64)
        raise ValueError("Channel must be local or context500")

    def reference_rows(self, channel: str, target_family: int) -> np.ndarray:
        mask = self.family == target_family
        if channel == "context500":
            mask &= self.support
        return np.flatnonzero(mask)


def support_strata(data: Materialized) -> tuple[np.ndarray, dict]:
    """Provider-specific median, ties assigned high, unsupported label -1."""
    labels = np.full(data.n, -1, np.int8)
    details = {}
    for f in range(3):
        rows = np.flatnonzero((data.family == f) & data.support)
        if not len(rows):
            raise ValueError(f"No supported reference for {FAMILIES[f]}")
        median = float(np.median(data.donors[rows]))
        labels[rows] = (data.donors[rows] >= median).astype(np.int8)
        details[FAMILIES[f]] = {"median_donors": median,
                               "low": int((labels[rows] == 0).sum()),
                               "high": int((labels[rows] == 1).sum())}
    return labels, details


def freeze_panel(data: Materialized, out: Path) -> dict:
    """Metadata-only deterministic 20 km geographic spread, 12/source×support."""
    labels, details = support_strata(data)
    rng = np.random.default_rng(SEED)
    selected: list[int] = []
    strata = {}
    for source in range(4):
        for support in (0, 1):
            rows = np.flatnonzero((data.meta["source_code"] == source) & (labels == support))
            # Shuffle only metadata rows; take one seeded row per occupied 20 km cell first.
            order = rng.permutation(rows)
            seen: set[tuple[int, int]] = set()
            chosen: list[int] = []
            for row in order:
                cell = (int(math.floor(data.meta["capture_e"][row] / 20_000)),
                        int(math.floor(data.meta["capture_n"][row] / 20_000)))
                if cell in seen:
                    continue
                seen.add(cell)
                chosen.append(int(row))
                # Continue the metadata scan to record actual geographic coverage.
                # Selection remains the first 12 distinct occupied cells.
            selected.extend(chosen[:12])
            strata[f"source{source}_{'low' if support == 0 else 'high'}"] = \
                {"available_rows": len(rows), "available_cells": len(seen), "selected": min(len(chosen), 12)}
    ids = np.asarray(data.ids[selected], np.int64)
    digest = hashlib.sha256(ids.tobytes()).hexdigest()
    receipt = {"schema": "national_a_panel/1", "binding_sha256": data.binding_sha,
               "protocol_sha256": sha256(PROTOCOL), "seed": SEED,
               "panel_ids": ids.tolist(), "panel_ids_sha256": digest,
               "source_support_strata": strata, "support_medians": details,
               "selection": "one seeded anchor per occupied 20km cell, up to 12/source/low-high"}
    if out.exists():
        previous = json.loads(out.read_text())
        if previous != receipt:
            raise ValueError("Frozen panel differs; refuse overwrite")
    else:
        atomic_json(out, receipt)
    return receipt


def checked_panel(data: Materialized, panel_path: Path) -> tuple[dict, np.ndarray]:
    panel = json.loads(panel_path.read_text())
    if panel["binding_sha256"] != data.binding_sha or panel["protocol_sha256"] != sha256(PROTOCOL):
        raise ValueError("Panel binding/protocol mismatch")
    ids = np.asarray(panel["panel_ids"], np.int64)
    if hashlib.sha256(ids.tobytes()).hexdigest() != panel["panel_ids_sha256"]:
        raise ValueError("Panel ID hash mismatch")
    positions = np.searchsorted(data.ids, ids)
    if np.any(positions >= data.n) or not np.array_equal(data.ids[positions], ids):
        raise ValueError("Panel ID absent")
    return panel, positions


def eligible(data: Materialized, query: int, candidates: np.ndarray) -> np.ndarray:
    candidates = np.asarray(candidates, np.int64)
    dx = data.meta["capture_e"][candidates] - data.meta["capture_e"][query]
    dy = data.meta["capture_n"][candidates] - data.meta["capture_n"][query]
    return (data.meta["group_id"][candidates] != data.meta["group_id"][query]) & \
           ((dx * dx + dy * dy) >= MIN_KM * MIN_KM)


def exact_distances(query: np.ndarray, refs: np.ndarray) -> np.ndarray:
    diff = np.asarray(refs, np.float64) - np.asarray(query, np.float64)[None, :]
    return np.sqrt(np.einsum("ij,ij->i", diff, diff, optimize=True))


def rank_lists(data: Materialized, rows: np.ndarray, distances: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact-distance order with deterministic ID ties, then display diversity."""
    rows = np.asarray(rows, np.int64)
    distances = np.asarray(distances, np.float64)
    if len(rows) != len(distances) or not np.isfinite(distances).all():
        raise ValueError("Invalid rerank distances")
    ordered = rows[np.lexsort((data.ids[rows], distances))]
    raw = ordered[:K]
    diverse = []
    groups, cells = set(), set()
    for row in ordered:
        group = int(data.meta["group_id"][row])
        cell = tuple(map(int, data.cell[row]))
        if group in groups or cell in cells:
            continue
        diverse.append(int(row))
        groups.add(group)
        cells.add(cell)
        if len(diverse) == K:
            break
    return raw, np.asarray(diverse, np.int64)


def exact_full_reference(data: Materialized, query: int, channel: str,
                         target_family: int, block: int = 4096) -> dict:
    """One query against all target references; at most a block in RAM."""
    refs = data.reference_rows(channel, target_family)
    distances = np.full(len(refs), np.inf, np.float64)
    qvec = data.vector(channel, np.array([query]))[0]
    for start in range(0, len(refs), block):
        part = refs[start:start + block]
        good = eligible(data, query, part)
        if good.any():
            distances[start:start + len(part)][good] = exact_distances(qvec, data.vector(channel, part[good]))
    good = np.isfinite(distances)
    raw, diverse = rank_lists(data, refs[good], distances[good])
    return {"raw": raw, "diverse": diverse, "eligible_reference_count": int(good.sum())}


def require_faiss():
    try:
        import faiss
    except ImportError as exc:
        raise RuntimeError("faiss CPU is required for native HNSW retrieval") from exc
    return faiss


def index_path(out: Path, channel: str, target_family: int) -> Path:
    return out / "indexes" / f"{channel}_{FAMILIES[target_family].lower()}.faiss"


def index_hashes(out: Path) -> dict:
    return {f"{channel}_{FAMILIES[f]}":
            json.loads(index_path(out, channel, f).with_suffix(".json").read_text())["index_sha256"]
            for channel in ("local", "context500") for f in range(3)}


def process_io() -> dict:
    path = Path("/proc/self/io")
    if not path.exists():
        return {}
    return {k.rstrip(":"): int(v) for k, v in (line.split() for line in path.read_text().splitlines())}


def build_indexes(data: Materialized, out: Path, panel: dict, *, threads=8, block=2048) -> None:
    faiss = require_faiss()
    faiss.omp_set_num_threads(threads)
    for channel in ("local", "context500"):
        for f in range(3):
            path = index_path(out, channel, f)
            receipt_path = path.with_suffix(".json")
            rows = data.reference_rows(channel, f)
            if path.exists() and receipt_path.exists():
                receipt = json.loads(receipt_path.read_text())
                if receipt.get("binding_sha256") != data.binding_sha or \
                        receipt.get("panel_ids_sha256") != panel["panel_ids_sha256"] or \
                        receipt.get("index_sha256") != sha256(path) or receipt.get("reference_count") != len(rows):
                    raise ValueError(f"Stale index receipt: {path}")
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_suffix(".partial.faiss")
            marker_path = path.with_suffix(".partial.json")
            if partial.exists() or marker_path.exists():
                if not partial.exists() or not marker_path.exists():
                    raise ValueError(f"Incomplete index checkpoint: {path}")
                marker = json.loads(marker_path.read_text())
                if marker.get("binding_sha256") != data.binding_sha or \
                        marker.get("panel_ids_sha256") != panel["panel_ids_sha256"] or \
                        marker.get("index_sha256") != sha256(partial):
                    raise ValueError(f"Stale index checkpoint: {path}")
                index = faiss.read_index(str(partial))
                start_at = int(marker["indexed_rows"])
                if index.ntotal != start_at:
                    raise ValueError(f"Index checkpoint row count differs: {path}")
            else:
                base = faiss.IndexHNSWFlat(DIM, 24, faiss.METRIC_L2)
                base.hnsw.efConstruction = 80
                index = faiss.IndexIDMap2(base)
                start_at = 0
            t0, io0 = time.monotonic(), process_io()
            for start in range(start_at, len(rows), block):
                part = rows[start:start + block]
                vec = data.vector(channel, part).astype(np.float32)
                index.add_with_ids(np.ascontiguousarray(vec), part.astype(np.int64))
                completed = min(start + len(part), len(rows))
                if completed - start_at >= 100_000 and (completed % 100_000 < block or completed == len(rows)):
                    temp_partial = path.with_suffix(".tmp.partial.faiss")
                    faiss.write_index(index, str(temp_partial))
                    os.replace(temp_partial, partial)
                    atomic_json(marker_path, {"schema": "national_a_index_checkpoint/1",
                            "binding_sha256": data.binding_sha,
                            "panel_ids_sha256": panel["panel_ids_sha256"],
                            "indexed_rows": completed, "reference_count": len(rows),
                            "index_sha256": sha256(partial),
                            "elapsed_seconds_this_attempt": time.monotonic() - t0,
                            "process_io_start": io0, "process_io_now": process_io(),
                            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
                    print(json.dumps({"channel": channel, "provider": FAMILIES[f],
                                      "indexed": completed, "target": len(rows),
                                      "elapsed_seconds": time.monotonic() - t0,
                                      "estimated_remaining_seconds":
                                      (time.monotonic() - t0) * (len(rows) - completed) / max(1, completed - start_at)}), flush=True)
            temporary = path.with_suffix(".tmp.faiss")
            faiss.write_index(index, str(temporary))
            os.replace(temporary, path)
            atomic_json(receipt_path, {"schema": "national_a_hnsw/1", "binding_sha256": data.binding_sha,
                        "panel_ids_sha256": panel["panel_ids_sha256"], "channel": channel,
                        "target_family": FAMILIES[f], "reference_count": len(rows),
                        "axes": DIM, "M": 24, "efConstruction": 80, "threads": threads,
                        "index_sha256": sha256(path), "candidate_dtype": "float32",
                        "exact_distance_dtype": "float64", "elapsed_seconds_this_attempt": time.monotonic() - t0,
                        "process_io_start": io0, "process_io_end": process_io(),
                        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                        "index_bytes": path.stat().st_size})
            partial.unlink(missing_ok=True)
            marker_path.unlink(missing_ok=True)


def load_indexes(data: Materialized, out: Path, panel: dict, threads=8) -> dict:
    faiss = require_faiss()
    faiss.omp_set_num_threads(threads)
    indexes = {}
    for channel in ("local", "context500"):
        for f in range(3):
            path = index_path(out, channel, f)
            receipt = json.loads(path.with_suffix(".json").read_text())
            if receipt["binding_sha256"] != data.binding_sha or \
                    receipt["panel_ids_sha256"] != panel["panel_ids_sha256"] or \
                    receipt["index_sha256"] != sha256(path):
                raise ValueError(f"Index binding/hash mismatch: {path}")
            indexes[(channel, f)] = faiss.read_index(str(path))
    return indexes


def benchmark(data: Materialized, panel_rows: np.ndarray, out: Path, *, threads=8,
              sample=10_000) -> dict:
    """Bounded, explicitly nonrepresentative HNSW build/query resource probe."""
    faiss = require_faiss()
    faiss.omp_set_num_threads(threads)
    rng = np.random.default_rng(SEED)
    records = []
    for channel in ("local", "context500"):
        qrows = panel_rows if channel == "local" else panel_rows[data.support[panel_rows]]
        for f in range(3):
            refs = data.reference_rows(channel, f)
            selected = np.sort(rng.choice(refs, size=min(sample, len(refs)), replace=False))
            base = faiss.IndexHNSWFlat(DIM, 24, faiss.METRIC_L2)
            base.hnsw.efConstruction = 80
            index = faiss.IndexIDMap2(base)
            t0, io0 = time.monotonic(), process_io()
            for start in range(0, len(selected), 2048):
                part = selected[start:start + 2048]
                index.add_with_ids(np.ascontiguousarray(data.vector(channel, part).astype(np.float32)),
                                   part.astype(np.int64))
            build_seconds = time.monotonic() - t0
            for row in qrows[:16]:
                approximate(data, int(row), channel, f, index)
            records.append({"channel": channel, "target_family": FAMILIES[f],
                            "sampled_reference_count": len(selected), "query_count": min(16, len(qrows)),
                            "build_seconds": build_seconds, "query_seconds": time.monotonic() - t0 - build_seconds,
                            "elapsed_seconds": time.monotonic() - t0,
                            "process_io_start": io0, "process_io_end": process_io(),
                            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
            del index
    result = {"schema": "national_a_benchmark/1", "binding_sha256": data.binding_sha,
              "panel_ids_sha256": hashlib.sha256(np.asarray(data.ids[panel_rows], np.int64).tobytes()).hexdigest(),
              "note": "10k seeded reference samples are a resource probe, not a full-scale runtime guarantee",
              "records": records}
    atomic_json(out, result)
    return result


def approximate(data: Materialized, query: int, channel: str, f: int, index,
                *, depths=DEPTHS) -> dict:
    qvec = data.vector(channel, np.array([query]))[0]
    final = None
    for depth in depths:
        # IDMap wraps HNSW; efSearch may be set on the contained base index.
        require_faiss().downcast_index(index.index).hnsw.efSearch = int(depth)
        _, ids = index.search(np.ascontiguousarray(qvec[None].astype(np.float32)), int(depth))
        found = np.asarray(ids[0], np.int64)
        found = np.unique(found[found >= 0])
        valid = found[eligible(data, query, found)]
        dist = exact_distances(qvec, data.vector(channel, valid)) if len(valid) else np.empty(0)
        raw, diverse = rank_lists(data, valid, dist)
        final = {"raw": raw, "diverse": diverse, "candidate_count": len(found),
                 "eligible_candidate_count": len(valid), "search_depth": int(depth),
                 "raw_shortfall": K - len(raw), "diversity_shortfall": K - len(diverse)}
        if len(raw) == K and len(diverse) == K:
            break
    return final


def recall(approx: np.ndarray, exact: np.ndarray) -> float | None:
    denominator = min(K, len(exact))
    if denominator == 0:
        return None
    return len(set(map(int, approx)) & set(map(int, exact[:denominator]))) / denominator


def qualification(data: Materialized, panel_rows: np.ndarray, indexes: dict,
                  out: Path, panel: dict, *, depths=DEPTHS) -> dict:
    records = []
    parts = out.parent / "qualify_parts" / ("depths_" + "_".join(map(str, depths)))
    parts.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    hashes = index_hashes(out.parent)
    for channel in ("local", "context500"):
        for query in panel_rows:
            if channel == "context500" and not data.support[query]:
                continue
            qsource = int(data.meta["source_code"][query])
            qstratum = "high" if data.donors[query] >= panel["support_medians"][FAMILIES[data.family[query]]]["median_donors"] else "low"
            for f in range(3):
                part_path = parts / f"{channel}_{int(data.ids[query])}_{FAMILIES[f].lower()}.json"
                if part_path.exists():
                    prior = json.loads(part_path.read_text())
                    if prior.get("binding_sha256") != data.binding_sha or \
                            prior.get("panel_ids_sha256") != panel["panel_ids_sha256"] or \
                            prior.get("depths") != list(depths) or prior.get("index_hashes") != hashes:
                        raise ValueError(f"Stale qualification part: {part_path}")
                    records.append(prior["record"])
                    continue
                t0 = time.monotonic()
                truth = exact_full_reference(data, int(query), channel, f)
                approx = approximate(data, int(query), channel, f, indexes[channel, f], depths=depths)
                record = {"channel": channel, "query_id": int(data.ids[query]),
                                "query_source": qsource, "query_support": qstratum,
                                "target_family": FAMILIES[f], "reference_eligible": truth["eligible_reference_count"],
                                "exact_raw_count": len(truth["raw"]), "exact_diversity_count": len(truth["diverse"]),
                                "exact_raw_ids": data.ids[truth["raw"]].astype(int).tolist(),
                                "exact_diversity_ids": data.ids[truth["diverse"]].astype(int).tolist(),
                                "approx_raw_ids": data.ids[approx["raw"]].astype(int).tolist(),
                                "approx_diversity_ids": data.ids[approx["diverse"]].astype(int).tolist(),
                                "raw_recall": recall(approx["raw"], truth["raw"]),
                                "diversity_recall": recall(approx["diverse"], truth["diverse"]),
                                "approx_raw_count": len(approx["raw"]),
                                "approx_diversity_count": len(approx["diverse"]),
                                "search_depth": approx["search_depth"],
                                "elapsed_seconds": time.monotonic() - t0}
                atomic_json(part_path, {"schema": "national_a_qualification_part/1",
                                        "binding_sha256": data.binding_sha,
                                        "panel_ids_sha256": panel["panel_ids_sha256"],
                                        "depths": list(depths), "index_hashes": hashes, "record": record})
                records.append(record)
    summary = {"schema": "national_a_recall/1", "binding_sha256": data.binding_sha,
               "panel_ids_sha256": panel["panel_ids_sha256"], "depths": list(depths),
               "index_hashes": hashes,
               "elapsed_seconds_this_attempt": time.monotonic() - started, "records": records}
    gates = {}
    for channel in ("local", "context500"):
        for kind in ("raw", "diversity"):
            relevant = [r for r in records if r["channel"] == channel and r[f"{kind}_recall"] is not None]
            pooled = float(np.mean([r[f"{kind}_recall"] for r in relevant])) if relevant else None
            strata = {}
            for source in range(4):
                for support in ("low", "high"):
                    for f in FAMILIES:
                        subset = [r[f"{kind}_recall"] for r in relevant if r["query_source"] == source and
                                  r["query_support"] == support and r["target_family"] == f]
                        strata[f"source{source}_{support}_{f}"] = \
                            {"count": len(subset), "mean": float(np.mean(subset)) if subset else None,
                             "minimum": float(min(subset)) if subset else None}
            gates[f"{channel}_{kind}"] = {"pooled_mean": pooled, "strata": strata,
                                          "pass": pooled is not None and pooled >= .95 and
                                          all(v["mean"] is None or v["mean"] >= .90 for v in strata.values())}
    summary["gates"] = gates
    summary["admitted"] = all(v["pass"] for v in gates.values())
    atomic_json(out, summary)
    return summary


def control_pools(data: Materialized, support_labels: np.ndarray) -> dict:
    """Pre-index target-provider/support metadata pools once per process."""
    return {(channel, f, stratum): data.reference_rows(channel, f)[
        support_labels[data.reference_rows(channel, f)] == stratum]
        for channel in ("local", "context500") for f in range(3) for stratum in (-1, 0, 1)}


def controls(data: Materialized, query: int, target_family: int, support_labels: np.ndarray,
             channel: str, pools: dict) -> dict:
    """Uniform seeded eligible draws; large-pool eligibility remains censored."""
    pool = pools[channel, target_family, int(support_labels[query])]
    # IDs and metadata only, deterministic independent of process/chunk order.
    seed = int.from_bytes(hashlib.blake2b(f"{SEED}:{channel}:{int(data.ids[query])}:{target_family}".encode(),
                                          digest_size=8).digest(), "little")
    rng = np.random.default_rng(seed)
    if len(pool) <= 4096:
        eligible_pool = pool[eligible(data, query, pool)]
        if not len(eligible_pool):
            return {"rows": np.empty(0, np.int64), "available_exact": 0,
                    "unique": 0, "repeated": 0, "draws": len(pool), "censored": False}
        chosen = rng.choice(eligible_pool, size=32, replace=len(eligible_pool) < 32)
        unique = len(np.unique(chosen))
        return {"rows": np.asarray(chosen, np.int64), "available_exact": len(eligible_pool),
                "unique": unique, "repeated": 32 - unique, "draws": len(pool), "censored": False}
    selected = []
    tested = set()
    draws = 0
    while draws < 8192 and len(selected) < 32:
        batch = rng.integers(0, len(pool), size=min(256, 8192 - draws))
        draws += len(batch)
        fresh = []
        for i in batch:
            j = int(i)
            if j not in tested:
                tested.add(j)
                fresh.append(j)
        if not fresh:
            continue
        rows = pool[fresh]
        selected.extend(map(int, rows[eligible(data, query, rows)]))
    rows = np.asarray(selected[:32], np.int64)
    return {"rows": rows, "available_exact": None, "unique": len(rows), "repeated": 0,
            "draws": draws, "censored": len(rows) < 32}


def search_chunk_binding(data: Materialized, chunk_index: int, query_chunk_size: int) -> dict:
    if chunk_index < 0 or query_chunk_size < 1:
        raise ValueError("Invalid search chunk index or size")
    start = chunk_index * query_chunk_size
    stop = min(start + query_chunk_size, data.n)
    if start >= data.n:
        raise ValueError("Search chunk starts beyond anchor roster")
    ids = np.asarray(data.ids[start:stop], np.int64)
    return {"query_chunk_size": query_chunk_size, "chunk_index": chunk_index,
            "start": start, "stop": stop, "query_count": stop - start,
            "query_ids_sha256": hashlib.sha256(ids.tobytes()).hexdigest()}


def check_search_chunk_binding(receipt: dict, expected: dict) -> None:
    if any(receipt.get(key) != value for key, value in expected.items()):
        raise ValueError("Search chunk query span/IDs differ from current invocation")


def freeze_search_run(data: Materialized, out: Path, panel: dict,
                      qualification_sha: str, query_chunk_size: int) -> dict:
    run = {"schema": "national_a_search_run/1", "binding_sha256": data.binding_sha,
           "anchor_ids_sha256": data.binding["anchor_ids_sha256"],
           "panel_ids_sha256": panel["panel_ids_sha256"],
           "qualification_sha256": qualification_sha,
           "query_chunk_size": query_chunk_size,
           "query_count": data.n, "chunk_count": math.ceil(data.n / query_chunk_size)}
    if out.exists():
        if json.loads(out.read_text()) != run:
            raise ValueError("Search run binding differs; refuse resume")
    else:
        atomic_json(out, run)
    return run


def verify_payload_chunk(data: Materialized, chunk_index: int) -> dict:
    """Bounded explicit checksum of one context chunk and one source bank bucket."""
    chunk_path = data.root / "chunks" / f"chunk_{chunk_index:06d}.json"
    marker = json.loads(chunk_path.read_text())
    start, stop = int(marker["start"]), int(marker["stop"])
    actual_mean = hashlib.sha256(np.asarray(data.mean500[start:stop]).tobytes()).hexdigest()
    if actual_mean != marker["mean_sha256"]["500"]:
        raise ValueError("Context mean chunk payload checksum differs")
    bucket = chunk_index % 256
    bank_marker = json.loads((data.root / "gather_shards" / f"{bucket:03d}.json").read_text())
    if bank_marker.get("binding_sha256") != data.binding_sha or \
            bank_marker.get("bucket") != bucket or \
            bank_marker.get("bank_identity") != file_identity(data.root / "bank.npy"):
        raise ValueError("Source bank bucket receipt differs")
    positions = np.flatnonzero(data.bank_ids % 256 == bucket)
    actual_bank = hashlib.sha256(np.asarray(data.bank[positions]).tobytes()).hexdigest()
    if actual_bank != bank_marker["payload_sha256"]:
        raise ValueError("Source bank bucket payload checksum differs")
    return {"schema": "national_a_payload_check/1", "binding_sha256": data.binding_sha,
            "context_chunk": chunk_index, "context_rows": stop - start,
            "context_payload_sha256": actual_mean, "source_bucket": bucket,
            "source_rows": len(positions), "source_payload_sha256": actual_bank}


def search_chunk(data: Materialized, indexes: dict, rows: np.ndarray, out: Path,
                 panel: dict, qualification_receipt: dict, qualification_sha: str, support_labels: np.ndarray,
                 pools: dict, chunk_index: int, query_chunk_size: int) -> None:
    if not qualification_receipt.get("admitted") or \
            qualification_receipt.get("panel_ids_sha256") != panel["panel_ids_sha256"] or \
            qualification_receipt.get("binding_sha256") != data.binding_sha or \
            qualification_receipt.get("index_hashes") != index_hashes(out.parent.parent):
        raise ValueError("Countrywide search requires admitted, bound recall qualification")
    span = search_chunk_binding(data, chunk_index, query_chunk_size)
    if not np.array_equal(rows, np.arange(span["start"], span["stop"])):
        raise ValueError("Search chunk rows differ from bound query span")
    records = []
    for channel in ("local", "context500"):
        for query in rows:
            if channel == "context500" and not data.support[query]:
                continue
            for f in range(3):
                result = approximate(data, int(query), channel, f, indexes[channel, f],
                                     depths=tuple(qualification_receipt["depths"]))
                control = controls(data, int(query), f, support_labels, channel, pools)
                control_rows = control["rows"]
                qvec = data.vector(channel, np.array([query]))[0]
                control_distance = exact_distances(qvec, data.vector(channel, control_rows)) if len(control_rows) else []
                for list_type in ("raw", "diverse"):
                    selected = result[list_type]
                    distances = exact_distances(qvec, data.vector(channel, selected)) if len(selected) else []
                    records.append({"query_id": int(data.ids[query]), "channel": channel,
                                    "query_source_code": int(data.meta["source_code"][query]),
                                    "query_track": int(data.meta["capture_track"][query]),
                                    "target_family": FAMILIES[f], "list": list_type,
                                    "partner_ids": data.ids[selected].astype(int).tolist(),
                                    "partner_source_codes": data.meta["source_code"][selected].astype(int).tolist(),
                                    "exact_l2": np.asarray(distances, float).tolist(),
                                    "candidate_count": result["candidate_count"],
                                    "eligible_candidate_count": result["eligible_candidate_count"],
                                    "search_depth": result["search_depth"],
                                    "list_shortfall": K - len(selected),
                                    "controls": data.ids[control_rows].astype(int).tolist(),
                                    "control_exact_l2": np.asarray(control_distance, float).tolist(),
                                    "control_available_exact": control["available_exact"],
                                    "control_unique": control["unique"],
                                    "control_repeated": control["repeated"],
                                    "control_draws": control["draws"],
                                    "control_censored": control["censored"],
                                    "control_seed": SEED,
                                    "support_label": int(support_labels[query]),
                                    "energy_distance": None})
    atomic_json(out, {"schema": "national_a_search_chunk/1", "binding_sha256": data.binding_sha,
                      "panel_ids_sha256": panel["panel_ids_sha256"],
                      "qualification_sha256": qualification_sha,
                      **span, "records": records})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze-panel", "verify-payload", "benchmark", "build-index", "qualify", "search", "status"))
    parser.add_argument("--materialized", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--query-chunk", type=int, default=128)
    parser.add_argument("--chunk", type=int, default=None)
    parser.add_argument("--depths", type=int, nargs=3, default=DEPTHS,
                        help="qualify only: frozen first pass or one diagnosed global escalation")
    args = parser.parse_args()
    if not 1 <= args.threads <= 8 or not 1 <= args.query_chunk <= 2048:
        parser.error("Bound threads to 1..8 and query chunk to 1..2048")
    if any(d < 1 or d > 16_384 for d in args.depths) or sorted(args.depths) != list(args.depths):
        parser.error("Search depths must increase within 1..16384")
    data = Materialized(args.materialized, vectors=False)
    panel_path = args.out / "panel.json"
    if args.stage == "freeze-panel":
        print(json.dumps(freeze_panel(data, panel_path), indent=2))
        return
    panel, panel_rows = checked_panel(data, panel_path)
    if args.stage == "status":
        print(json.dumps({"binding_sha256": data.binding_sha, "panel_ids_sha256": panel["panel_ids_sha256"],
                          "indexes": {f"{ch}_{f}": index_path(args.out, ch, f).exists()
                                      for ch in ("local", "context500") for f in range(3)},
                          "qualification": (args.out / "qualification.json").exists(),
                          "search_chunks": len(list((args.out / "search_chunks").glob("chunk_*.json")))}, indent=2))
        return
    # A successful metadata-only panel binding is required before any score read.
    data.open_vectors()
    if args.stage == "verify-payload":
        if args.chunk is None:
            parser.error("verify-payload requires one --chunk")
        result = verify_payload_chunk(data, args.chunk)
        atomic_json(args.out / f"payload_check_{args.chunk:06d}.json", result)
        print(json.dumps(result, indent=2))
        return
    if args.stage == "benchmark":
        print(json.dumps(benchmark(data, panel_rows, args.out / "benchmark.json", threads=args.threads), indent=2))
        return
    if args.stage == "build-index":
        build_indexes(data, args.out, panel, threads=args.threads)
        return
    indexes = load_indexes(data, args.out, panel, threads=args.threads)
    if args.stage == "qualify":
        result = qualification(data, panel_rows, indexes, args.out / "qualification.json", panel,
                               depths=tuple(args.depths))
        atomic_json(args.out / ("qualification_depths_" + "_".join(map(str, args.depths)) + ".json"), result)
        print(json.dumps({"admitted": result["admitted"], "gates": result["gates"]}, indent=2))
        return
    receipt = json.loads((args.out / "qualification.json").read_text())
    qualification_sha = sha256(args.out / "qualification.json")
    freeze_search_run(data, args.out / "search_run.json", panel, qualification_sha, args.query_chunk)
    labels, _ = support_strata(data)
    pools = control_pools(data, labels)
    n_chunks = math.ceil(data.n / args.query_chunk)
    chunks = range(n_chunks) if args.chunk is None else (args.chunk,)
    t0, io0, finished_now = time.monotonic(), process_io(), 0
    completed_total = len(list((args.out / "search_chunks").glob("chunk_*.json")))
    for chunk in chunks:
        if not 0 <= chunk < n_chunks:
            parser.error("Chunk out of range")
        target = args.out / "search_chunks" / f"chunk_{chunk:06d}.json"
        span = search_chunk_binding(data, chunk, args.query_chunk)
        if target.exists():
            existing = json.loads(target.read_text())
            if existing.get("binding_sha256") != data.binding_sha or \
                    existing.get("panel_ids_sha256") != panel["panel_ids_sha256"] or \
                    existing.get("qualification_sha256") != qualification_sha:
                raise ValueError(f"Stale search chunk {target}")
            check_search_chunk_binding(existing, span)
            continue
        rows = np.arange(span["start"], span["stop"])
        search_chunk(data, indexes, rows, target, panel, receipt, qualification_sha,
                     labels, pools, chunk, args.query_chunk)
        finished_now += 1
        completed_total += 1
        elapsed = time.monotonic() - t0
        progress = {"schema": "national_a_search_progress/1", "binding_sha256": data.binding_sha,
                    "panel_ids_sha256": panel["panel_ids_sha256"],
                    "target_chunks": n_chunks,
                    "completed_chunks": completed_total,
                    "completed_this_attempt": finished_now, "elapsed_seconds_this_attempt": elapsed,
                    "estimated_remaining_seconds":
                    elapsed * max(0, n_chunks - chunk - 1) / finished_now if args.chunk is None else None,
                    "process_io_start": io0, "process_io_now": process_io(),
                    "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    "last_chunk": chunk, "last_chunk_bytes": target.stat().st_size}
        atomic_json(args.out / "search_progress.json", progress)
        print(json.dumps({k: progress[k] for k in ("completed_chunks", "target_chunks", "last_chunk",
                                                       "elapsed_seconds_this_attempt", "estimated_remaining_seconds")}),
              flush=True)


if __name__ == "__main__":
    main()
