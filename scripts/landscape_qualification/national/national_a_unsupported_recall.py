"""Frozen unsupported-query, local-only recall qualification for national A."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import resource
import time

import numpy as np

try:
    from . import national_a_retrieval as r
except ImportError:
    import national_a_retrieval as r

ADDENDUM = Path(__file__).resolve().parents[3] / "v2/package_a_national_retrieval_support_addendum_20261231.md"
SCHEMA = "national_a_unsupported_recall/1"


def checked_unsupported_panel(data: r.Materialized, out: Path, original: dict) -> tuple[dict, np.ndarray]:
    path = out / "unsupported_panel.json"
    panel = json.loads(path.read_text())
    ids = np.asarray(panel.get("panel_ids", []), np.int64)
    expected_hash = hashlib.sha256(ids.tobytes()).hexdigest()
    if panel.get("schema") != "national_a_unsupported_panel/1" or \
            panel.get("binding_sha256") != data.binding_sha or \
            panel.get("addendum_sha256") != r.sha256(ADDENDUM) or \
            panel.get("original_panel_sha256") != r.sha256(out / "panel.json") or \
            panel.get("panel_ids_sha256") != expected_hash or \
            panel.get("seed") != 20261232 or panel.get("support_label") != -1 or \
            len(ids) > 48 or len(ids) == 0 or np.any(np.diff(ids) <= 0) or \
            panel.get("no_retrieval_outcomes_existed_at_freeze") is not True:
        raise ValueError("Unsupported panel is not frozen/bound")
    pos = np.searchsorted(data.ids, ids)
    if np.any(pos >= data.n) or not np.array_equal(data.ids[pos], ids) or data.support[pos].any() or \
            np.intersect1d(ids, np.asarray(original["panel_ids"], np.int64)).size:
        raise ValueError("Unsupported panel IDs are absent, supported or overlap original panel")
    for source in range(4):
        selected = pos[data.meta["source_code"][pos] == source]
        recorded = panel["strata"][str(source)]
        if len(selected) != int(recorded["selected"]) or len(selected) > 12 or \
                len(selected) > int(recorded["available_cells"]) or \
                len(selected) > int(recorded["available_rows"]):
            raise ValueError("Unsupported panel source stratum differs")
        e = np.floor(data.meta["capture_e"][selected] / 20_000).astype(np.int32)
        n = np.floor(data.meta["capture_n"][selected] / 20_000).astype(np.int32)
        if len(np.unique(np.stack((e, n), axis=1), axis=0)) != len(selected):
            raise ValueError("Unsupported panel repeats a 20 km cell within source")
    return panel, pos


def checked_index_hashes(data: r.Materialized, out: Path, original: dict) -> dict:
    hashes = r.index_hashes(out)
    for channel in ("local", "context500"):
        for f in range(3):
            path = r.index_path(out, channel, f)
            receipt = json.loads(path.with_suffix(".json").read_text())
            if receipt.get("schema") != "national_a_hnsw/1" or \
                    receipt.get("binding_sha256") != data.binding_sha or \
                    receipt.get("panel_ids_sha256") != original["panel_ids_sha256"] or \
                    receipt.get("channel") != channel or \
                    receipt.get("target_family") != r.FAMILIES[f] or \
                    receipt.get("axes") != r.DIM or \
                    receipt.get("index_sha256") != r.sha256(path):
                raise ValueError(f"Original index binding/hash mismatch: {path}")
    return hashes


def open_local_vectors(data: r.Materialized) -> None:
    """Bind the source-precision bank without mapping any context mean payload."""
    root = data.root
    receipt = json.loads((root / "bank_receipt.json").read_text())
    if receipt.get("status") != "complete" or receipt.get("binding_sha256") != data.binding_sha or \
            receipt.get("bank_identity") != r.file_identity(root / "bank.npy") or \
            not receipt.get("bank_sha256") or \
            data.mean500_identity != r.file_identity(root / "means_500.npy"):
        raise ValueError("Local source bank or context metadata identity differs")
    bank_ids = np.load(root / "bank_ids.npy", mmap_mode="r", allow_pickle=False)
    bank = np.load(root / "bank.npy", mmap_mode="r", allow_pickle=False)
    if bank_ids.dtype != np.int64 or bank_ids.ndim != 1 or \
            bank.dtype != np.float32 or bank.shape != (len(bank_ids), r.DIM) or \
            np.any(np.diff(bank_ids) <= 0):
        raise ValueError("Local source bank schema differs")
    positions = np.searchsorted(bank_ids, data.ids)
    if np.any(positions >= len(bank_ids)) or not np.array_equal(bank_ids[positions], data.ids):
        raise PermissionError("Unsupported panel anchor absent from score-access bank")
    data.bank_ids, data.bank, data.bank_rows = bank_ids, bank, positions
    data.bank_sha256 = receipt["bank_sha256"]
    data.bank_identity = receipt["bank_identity"]


def _exact_part(data: r.Materialized, out: Path, query: int, f: int, panel: dict) -> dict:
    target = out / "unsupported_exact_parts" / f"local_{int(data.ids[query])}_{r.FAMILIES[f].lower()}.json"
    base = {"schema": "national_a_unsupported_exact_part/1", "binding_sha256": data.binding_sha,
            "bank_sha256": data.bank_sha256, "bank_identity": data.bank_identity,
            "panel_ids_sha256": panel["panel_ids_sha256"],
            "original_panel_sha256": panel["original_panel_sha256"],
            "addendum_sha256": panel["addendum_sha256"],
            "query_id": int(data.ids[query]), "target_family": r.FAMILIES[f]}
    if target.exists():
        previous = json.loads(target.read_text())
        if any(previous.get(k) != v for k, v in base.items()):
            raise ValueError(f"Stale exact-reference part: {target}")
        record = previous.get("exact")
        if not isinstance(record, dict) or not isinstance(record.get("eligible_reference_count"), int):
            raise ValueError(f"Invalid exact-reference part: {target}")
        for key in ("raw", "diverse"):
            rows = np.asarray(record.get(key), np.int64)
            if rows.ndim != 1 or len(rows) > r.K or np.any(rows < 0) or np.any(rows >= data.n) or \
                    np.any(data.family[rows] != f) or not r.eligible(data, query, rows).all():
                raise ValueError(f"Invalid exact-reference IDs: {target}")
        return record
    truth = r.exact_full_reference(data, query, "local", f)
    record = {"raw": truth["raw"].astype(int).tolist(),
              "diverse": truth["diverse"].astype(int).tolist(),
              "eligible_reference_count": truth["eligible_reference_count"]}
    r.atomic_json(target, {**base, "exact": record})
    return record


def _gate(records: list[dict], kind: str) -> dict:
    field = f"{kind}_recall"
    eligible = [x[field] for x in records if x[field] is not None]
    pooled = float(np.mean(eligible)) if eligible else None
    strata = {}
    for source in range(4):
        for family in r.FAMILIES:
            matching = [x[field] for x in records if x["query_source"] == source and
                        x["target_family"] == family and x[field] is not None]
            missing = sum(x["query_source"] == source and x["target_family"] == family and
                          x[field] is None for x in records)
            strata[f"source{source}_{family}"] = {
                "eligible_exact_denominators": len(matching), "missing_exact_denominators": missing,
                "mean": float(np.mean(matching)) if matching else None,
                "minimum": float(min(matching)) if matching else None}
    return {"pooled_mean": pooled, "eligible_exact_denominators": len(eligible),
            "missing_exact_denominators": len(records) - len(eligible), "strata": strata,
            "pass": pooled is not None and pooled >= .95 and
                    all((x["eligible_exact_denominators"] > 0 and x["mean"] >= .90) or
                        (x["eligible_exact_denominators"] == 0 and
                         x["missing_exact_denominators"] == 0) for x in strata.values())}


def qualify(materialized: Path, out: Path, *, threads: int = 8,
            depths: tuple[int, ...] = r.DEPTHS) -> dict:
    if threads < 1 or threads > 8 or not depths or any(d < 8 for d in depths) or \
            any(a >= b for a, b in zip(depths, depths[1:])):
        raise ValueError("Invalid threads or increasing search depths")
    start, io0 = time.monotonic(), r.process_io()
    data = r.Materialized(materialized, vectors=False)
    original, _ = r.checked_panel(data, out / "panel.json")
    panel, panel_rows = checked_unsupported_panel(data, out, original)
    hashes = checked_index_hashes(data, out, original)
    open_local_vectors(data)
    faiss = r.require_faiss()
    faiss.omp_set_num_threads(threads)
    indexes = {f: faiss.read_index(str(r.index_path(out, "local", f))) for f in range(3)}
    depth_key = "depths_" + "_".join(map(str, depths))
    part_dir = out / "unsupported_qualify_parts" / depth_key
    part_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for query in panel_rows:
        source = int(data.meta["source_code"][query])
        for f in range(3):
            part_path = part_dir / f"local_{int(data.ids[query])}_{r.FAMILIES[f].lower()}.json"
            part_base = {"schema": "national_a_unsupported_qualification_part/1",
                         "binding_sha256": data.binding_sha,
                         "panel_ids_sha256": panel["panel_ids_sha256"],
                         "original_panel_sha256": panel["original_panel_sha256"],
                         "addendum_sha256": panel["addendum_sha256"],
                         "depths": list(depths), "index_hashes": hashes}
            if part_path.exists():
                part = json.loads(part_path.read_text())
                if any(part.get(k) != v for k, v in part_base.items()) or \
                        part.get("record", {}).get("query_id") != int(data.ids[query]) or \
                        part.get("record", {}).get("target_family") != r.FAMILIES[f]:
                    raise ValueError(f"Stale supplemental qualification part: {part_path}")
                records.append(part["record"])
                continue
            t0 = time.monotonic()
            truth = _exact_part(data, out, int(query), f, panel)
            approx = r.approximate(data, int(query), "local", f, indexes[f], depths=depths)
            raw, diverse = np.asarray(truth["raw"], np.int64), np.asarray(truth["diverse"], np.int64)
            record = {"channel": "local", "query_id": int(data.ids[query]),
                      "query_source": source, "query_support": "unsupported",
                      "target_family": r.FAMILIES[f],
                      "reference_eligible": truth["eligible_reference_count"],
                      "exact_raw_count": len(raw), "exact_diversity_count": len(diverse),
                      "exact_raw_ids": data.ids[raw].astype(int).tolist(),
                      "exact_diversity_ids": data.ids[diverse].astype(int).tolist(),
                      "approx_raw_ids": data.ids[approx["raw"]].astype(int).tolist(),
                      "approx_diversity_ids": data.ids[approx["diverse"]].astype(int).tolist(),
                      "raw_recall": r.recall(approx["raw"], raw),
                      "diversity_recall": r.recall(approx["diverse"], diverse),
                      "approx_raw_count": len(approx["raw"]),
                      "approx_diversity_count": len(approx["diverse"]),
                      "search_depth": approx["search_depth"],
                      "elapsed_seconds": time.monotonic() - t0}
            r.atomic_json(part_path, {**part_base, "record": record})
            records.append(record)
    gates = {f"local_{kind}": _gate(records, kind) for kind in ("raw", "diversity")}
    result = {"schema": SCHEMA, "status": "complete", "admitted": all(x["pass"] for x in gates.values()),
              "binding_sha256": data.binding_sha,
              "panel_sha256": r.sha256(out / "unsupported_panel.json"),
              "panel_ids_sha256": panel["panel_ids_sha256"],
              "original_panel_sha256": panel["original_panel_sha256"],
              "addendum_sha256": panel["addendum_sha256"],
              "depths": list(depths), "index_hashes": hashes,
              "source_sha256": {"national_a_unsupported_recall.py": r.sha256(Path(__file__)),
                                "national_a_retrieval.py": r.sha256(Path(r.__file__))},
              "query_count": len(panel_rows), "comparison_count": len(records),
              "gates": gates, "records": records,
              "elapsed_seconds_this_attempt": time.monotonic() - start,
              "process_io_start": io0, "process_io_end": r.process_io(),
              "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    versioned = out / f"unsupported_qualification_{depth_key}.json"
    if versioned.exists():
        previous = json.loads(versioned.read_text())
        stable = ("schema", "status", "admitted", "binding_sha256", "panel_sha256",
                  "panel_ids_sha256", "original_panel_sha256", "addendum_sha256",
                  "depths", "index_hashes", "source_sha256", "query_count",
                  "comparison_count", "gates", "records")
        if any(previous.get(key) != result.get(key) for key in stable):
            raise ValueError("Existing versioned supplemental qualification differs")
        result = previous
    else:
        r.atomic_json(versioned, result)
    r.atomic_json(out / "unsupported_qualification.json", result)
    return result


def validate_admission(out: Path, data_binding_sha: str | None = None) -> dict:
    """Fail-closed read-only two-panel admission check for the search driver."""
    out = Path(out)
    original_panel = json.loads((out / "panel.json").read_text())
    panel = json.loads((out / "unsupported_panel.json").read_text())
    original = json.loads((out / "qualification.json").read_text())
    supplement = json.loads((out / "unsupported_qualification.json").read_text())
    hashes = r.index_hashes(out)
    if original.get("schema") != "national_a_recall/1" or original.get("admitted") is not True or \
            supplement.get("schema") != SCHEMA or supplement.get("status") != "complete" or \
            supplement.get("admitted") is not True or \
            original.get("binding_sha256") != panel.get("binding_sha256") or \
            original_panel.get("binding_sha256") != panel.get("binding_sha256") or \
            supplement.get("binding_sha256") != panel.get("binding_sha256") or \
            (data_binding_sha is not None and panel.get("binding_sha256") != data_binding_sha) or \
            original.get("panel_ids_sha256") != original_panel.get("panel_ids_sha256") or \
            panel.get("original_panel_sha256") != r.sha256(out / "panel.json") or \
            supplement.get("original_panel_sha256") != panel.get("original_panel_sha256") or \
            panel.get("addendum_sha256") != r.sha256(ADDENDUM) or \
            supplement.get("addendum_sha256") != panel.get("addendum_sha256") or \
            panel.get("panel_ids_sha256") != hashlib.sha256(np.asarray(panel.get("panel_ids", []), np.int64).tobytes()).hexdigest() or \
            supplement.get("panel_ids_sha256") != panel.get("panel_ids_sha256") or \
            supplement.get("panel_sha256") != r.sha256(out / "unsupported_panel.json") or \
            original.get("index_hashes") != hashes or supplement.get("index_hashes") != hashes or \
            original.get("depths") != supplement.get("depths") or \
            not all(original.get("gates", {}).get(k, {}).get("pass") is True
                    for k in ("local_raw", "local_diversity", "context500_raw", "context500_diversity")) or \
            not all(supplement.get("gates", {}).get(k, {}).get("pass") is True
                    for k in ("local_raw", "local_diversity")):
        raise ValueError("National A original/supplemental retrieval admission differs")
    return {"binding_sha256": panel["binding_sha256"],
            "original_qualification_sha256": r.sha256(out / "qualification.json"),
            "unsupported_qualification_sha256": r.sha256(out / "unsupported_qualification.json"),
            "unsupported_panel_sha256": r.sha256(out / "unsupported_panel.json"),
            "addendum_sha256": panel["addendum_sha256"], "depths": supplement["depths"],
            "index_hashes": hashes}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("qualify",))
    parser.add_argument("--materialized", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--depths", type=int, nargs="+", default=list(r.DEPTHS))
    args = parser.parse_args()
    result = qualify(args.materialized, args.out, threads=args.threads, depths=tuple(args.depths))
    print(json.dumps({"admitted": result["admitted"], "gates": result["gates"],
                      "comparison_count": result["comparison_count"]}))


if __name__ == "__main__":
    main()
