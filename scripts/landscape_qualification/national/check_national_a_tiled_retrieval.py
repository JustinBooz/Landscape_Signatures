"""Independent bounded arithmetic checks for national A tiled retrieval.

The default command runs synthetic geometry/ranking cases without opening a
production vector. Saved qualification and fixed actual-row modes are added
once their frozen receipt interfaces are available.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TILE_M = 50_000
MIN_M = 100_000
K = 8
PRODUCTION = Path(__file__).with_name("national_a_tiled_retrieval.py")


@dataclass(frozen=True)
class Row:
    capture_id: int
    east: float
    north: float
    group: int
    source: int
    vector: tuple[float, ...]
    supported: bool = True


def tile_of(row: Row) -> tuple[int, int]:
    return math.floor(row.east / TILE_M), math.floor(row.north / TILE_M)


def tile_max_distance(query: Row, tile: tuple[int, int]) -> float:
    e0, n0 = tile[0] * TILE_M, tile[1] * TILE_M
    return max(math.hypot(e - query.east, n - query.north)
               for e in (e0, e0 + TILE_M) for n in (n0, n0 + TILE_M))


def tile_min_distance(query: Row, tile: tuple[int, int]) -> float:
    e0, n0 = tile[0] * TILE_M, tile[1] * TILE_M
    e1, n1 = e0 + TILE_M, n0 + TILE_M
    de = max(e0 - query.east, 0., query.east - e1)
    dn = max(n0 - query.north, 0., query.north - n1)
    return math.hypot(de, dn)


def tile_relation(query: Row, tile: tuple[int, int]) -> str:
    if tile_max_distance(query, tile) < MIN_M:
        return "inside"
    if tile_min_distance(query, tile) >= MIN_M:
        return "outside"
    return "crossing"


def skip_tile(query: Row, tile: tuple[int, int]) -> bool:
    return tile_max_distance(query, tile) < MIN_M


def family(source: int) -> int:
    return 1 if source in (1, 2) else (0 if source == 0 else 2)


def eligible(query: Row, row: Row) -> bool:
    return (query.group != row.group and
            (row.east - query.east) ** 2 + (row.north - query.north) ** 2 >= MIN_M ** 2)


def distance(query: Row, row: Row) -> float:
    a, b = np.asarray(query.vector, np.float64), np.asarray(row.vector, np.float64)
    return float(np.sqrt(np.sum((a - b) ** 2, dtype=np.float64)))


def exact_lists(query: Row, rows: list[Row], target_family: int,
                *, context: bool = False) -> dict:
    """Independent full-reference oracle for a tiny fixture or fixed replay."""
    candidates = [r for r in rows if family(r.source) == target_family and
                  (not context or r.supported) and eligible(query, r)]
    candidates.sort(key=lambda r: (distance(query, r), r.capture_id))
    raw = candidates[:K]
    diverse: list[Row] = []
    groups: set[int] = set()
    cells: set[tuple[int, int]] = set()
    for row in candidates:
        cell = (math.floor(row.east / 1000), math.floor(row.north / 1000))
        if row.group in groups or cell in cells:
            continue
        diverse.append(row)
        groups.add(row.group)
        cells.add(cell)
        if len(diverse) == K:
            break
    return {"raw": [r.capture_id for r in raw],
            "diverse": [r.capture_id for r in diverse],
            "eligible_count": len(candidates),
            "distances": {r.capture_id: distance(query, r) for r in candidates}}


def recall_ids(approx: list[int], truth: list[int]) -> float | None:
    denominator = min(K, len(truth))
    return len(set(approx) & set(truth[:denominator])) / denominator if denominator else None


def independently_score_records(records: list[dict], *, channels=("local", "context500")) -> dict:
    """Recompute per-record recall and all primary admission cells from IDs."""
    checked: list[dict] = []
    for record in records:
        row = dict(record)
        for kind, prefix in (("raw", "raw"), ("diversity", "diversity")):
            truth = list(map(int, row[f"exact_{prefix}_ids"]))
            approx = list(map(int, row[f"approx_{prefix}_ids"]))
            if len(truth) != len(set(truth)) or len(approx) != len(set(approx)):
                raise AssertionError("Duplicate IDs in a saved rank list")
            if len(truth) > K or len(approx) > K:
                raise AssertionError("Saved rank list exceeds eight")
            computed = recall_ids(approx, truth)
            reported = row.get(f"{kind}_recall")
            if computed is None:
                if reported is not None:
                    raise AssertionError("Zero-denominator recall reported as number")
            elif reported is None or not math.isclose(computed, float(reported), abs_tol=1e-12):
                raise AssertionError("Saved recall arithmetic differs")
            row[f"_computed_{kind}"] = computed
        checked.append(row)
    gates = {}
    for channel in channels:
        for kind in ("raw", "diversity"):
            selected = [r for r in checked if r["channel"] == channel and
                        r[f"_computed_{kind}"] is not None]
            pooled = sum(r[f"_computed_{kind}"] for r in selected) / len(selected) if selected else None
            strata = {}
            for source in range(4):
                for support in ("low", "high"):
                    for provider in ("Google", "Mapillary", "Apple"):
                        values = [r[f"_computed_{kind}"] for r in selected if
                                  int(r["query_source"]) == source and
                                  r["query_support"] == support and
                                  r["target_family"] == provider]
                        key = f"source{source}_{support}_{provider}"
                        strata[key] = {"count": len(values),
                                       "mean": sum(values) / len(values) if values else None,
                                       "minimum": min(values) if values else None}
            gates[f"{channel}_{kind}"] = {"pooled_mean": pooled, "strata": strata,
                                          "pass": pooled is not None and pooled >= .95 and
                                          all(v["mean"] is None or v["mean"] >= .90
                                              for v in strata.values())}
    return {"records": len(checked), "gates": gates,
            "admitted": all(v["pass"] for v in gates.values())}


def score_saved_audit(audit: dict, panels: dict) -> dict:
    """Independent ID arithmetic and panel gate check, including null cells."""
    records = audit["records"]
    panel_sets = {name: set(map(int, panels[f"{name}_ids"]))
                  for name in ("fresh", "old", "zero")}
    if any(panel_sets[a] & panel_sets[b] for a, b in
           (("fresh", "old"), ("fresh", "zero"), ("old", "zero"))):
        raise AssertionError("Qualification panels overlap")
    for name in panel_sets:
        values = np.asarray(panels[f"{name}_ids"], np.int64)
        if hashlib.sha256(values.tobytes()).hexdigest() != panels[f"{name}_ids_sha256"]:
            raise AssertionError(f"{name} panel ID hash differs")
    seen = set()
    for row in records:
        key = (row["panel"], row["channel"], int(row["query_id"]), row["target_family"])
        if row["panel"] not in panel_sets or row["channel"] not in ("local", "context500") or \
                row["target_family"] not in ("Google", "Mapillary", "Apple"):
            raise AssertionError("Unknown panel/channel/provider in audit record")
        if key in seen:
            raise AssertionError("Duplicate panel/channel/query/provider record")
        seen.add(key)
        if int(row["query_id"]) not in panel_sets[row["panel"]]:
            raise AssertionError("Audit query absent from frozen panel")
        if row["panel"] == "zero" and (row["channel"] != "local" or row["query_support"] != "zero"):
            raise AssertionError("Zero-context panel opened an unsupported context")
        for kind in ("raw", "diversity"):
            exact = list(map(int, row[f"exact_{kind}_ids"]))
            approx = list(map(int, row[f"approx_{kind}_ids"]))
            if len(exact) > K or len(approx) > K or len(set(exact)) != len(exact) or \
                    len(set(approx)) != len(approx):
                raise AssertionError("Invalid saved ID list")
            for label, ids in (("exact", exact), ("approx", approx)):
                distances = row[f"{label}_{kind}_l2"]
                if len(ids) != len(distances) or not np.isfinite(distances).all():
                    raise AssertionError("Saved ID/distance shape differs")
                if any(float(distances[i]) > float(distances[i+1]) + 1e-10
                       for i in range(len(distances) - 1)):
                    raise AssertionError("Saved exact-distance order differs")
            expected = recall_ids(approx, exact)
            actual = row[f"{kind}_recall"]
            if (expected is None) != (actual is None) or \
                    (expected is not None and not math.isclose(expected, float(actual), abs_tol=1e-12)):
                raise AssertionError("Saved recall differs from ID intersection")
    for panel, query_ids in panel_sets.items():
        for query_id in query_ids:
            local = [r for r in records if r["panel"] == panel and r["channel"] == "local" and
                     int(r["query_id"]) == query_id]
            if len(local) != 3 or {r["target_family"] for r in local} != \
                    {"Google", "Mapillary", "Apple"}:
                raise AssertionError("Incomplete local provider records for frozen query")
            if len({(r["query_source"], r["query_support"]) for r in local}) != 1:
                raise AssertionError("Inconsistent source/support labels for frozen query")
            context = [r for r in records if r["panel"] == panel and r["channel"] == "context500" and
                       int(r["query_id"]) == query_id]
            expected_context = 3 if panel == "fresh" or (panel == "old" and
                          local[0]["query_support"] != "zero") else 0
            if len(context) != expected_context or \
                    (expected_context and {r["target_family"] for r in context} !=
                     {"Google", "Mapillary", "Apple"}):
                raise AssertionError("Incomplete contextual provider records for frozen query")
            if any((r["query_source"], r["query_support"]) !=
                   (local[0]["query_source"], local[0]["query_support"]) for r in context):
                raise AssertionError("Context query source/support differs from local")
    recomputed = {}
    for panel in ("fresh", "old", "zero"):
        for channel in ("local", "context500"):
            for kind in ("raw", "diversity"):
                selected = [r for r in records if r["panel"] == panel and
                            r["channel"] == channel and r[f"{kind}_recall"] is not None]
                values = [float(r[f"{kind}_recall"]) for r in selected]
                pooled = sum(values) / len(values) if values else None
                strata = {}
                for source in range(4):
                    supports = ("zero",) if panel == "zero" else ("low", "high")
                    for support in supports:
                        for provider in ("Google", "Mapillary", "Apple"):
                            cell = [float(r[f"{kind}_recall"]) for r in selected if
                                    int(r["query_source"]) == source and
                                    r["query_support"] == support and r["target_family"] == provider]
                            strata[f"source{source}_{support}_{provider}"] = {
                                "count": len(cell), "mean": sum(cell)/len(cell) if cell else None,
                                "minimum": min(cell) if cell else None}
                passed = pooled is not None and pooled >= .95 and all(
                    cell["mean"] is None or cell["mean"] >= .90 for cell in strata.values())
                key = f"{panel}_{channel}_{kind}"
                recomputed[key] = {"pooled_mean": pooled,
                                   "minimum": min(values) if values else None,
                                   "strata": strata, "pass": passed}
    for key, gate in recomputed.items():
        reported = audit["gates"][key]
        for field in ("pooled_mean", "minimum"):
            expected, actual = gate[field], reported[field]
            if (expected is None) != (actual is None) or \
                    (expected is not None and not math.isclose(expected, float(actual), abs_tol=1e-12)):
                raise AssertionError(f"{key} {field} differs")
        for stratum, cell in gate["strata"].items():
            actual_cell = reported["strata"][stratum]
            if cell["count"] != actual_cell["count"]:
                raise AssertionError(f"{key}/{stratum} count differs")
            for field in ("mean", "minimum"):
                expected, actual = cell[field], actual_cell[field]
                if (expected is None) != (actual is None) or \
                        (expected is not None and not math.isclose(expected, float(actual), abs_tol=1e-12)):
                    raise AssertionError(f"{key}/{stratum} {field} differs")
        if gate["pass"] != reported["pass"]:
            raise AssertionError(f"{key} admission decision differs")
    fresh = all(recomputed[f"fresh_{channel}_{kind}"]["pass"] for channel in
                ("local", "context500") for kind in ("raw", "diversity"))
    zero = all(recomputed[f"zero_local_{kind}"]["pass"] for kind in ("raw", "diversity"))
    if fresh != audit["fresh_admitted"] or zero != audit["zero_local_admitted"]:
        raise AssertionError("Final admission decision differs")
    return {"schema": "independent_tiled_saved_id_check/1", "records": len(records),
            "panel_counts": {k: len(v) for k, v in panel_sets.items()},
            "fresh_admitted": fresh, "zero_local_admitted": zero,
            "gates": recomputed}


def direct_full_reference(ids: np.ndarray, meta: dict, bank_ids: np.ndarray,
                          bank: np.ndarray, means500: np.ndarray, query_row: int,
                          channel: str, target_family: int, *, block: int = 4096) -> dict:
    """Independent original-array oracle; caller controls production read budget."""
    n = len(ids)
    assert ids.shape == (n,) and bank_ids.ndim == 1
    assert bank.dtype == np.float32 and means500.dtype == np.float64
    assert bank.shape[1] == means500.shape[1] == 2112
    source = np.asarray(meta["source_code"])
    families = np.where((source == 1) | (source == 2), 1,
                        np.where(source == 0, 0, 2))
    availability = np.asarray(meta["available"] if "available" in meta else meta["supported"])
    support = np.asarray(availability if availability.ndim == 1 else availability[:, 2], bool)
    refs = np.flatnonzero((families == target_family) &
                          (support if channel == "context500" else True))
    if channel == "context500":
        if not support[query_row]:
            raise ValueError("Unsupported query context")
        qvec = np.asarray(means500[query_row], np.float64)
    elif channel == "local":
        qid = int(ids[query_row])
        pos = int(np.searchsorted(bank_ids, qid))
        if pos >= len(bank_ids) or int(bank_ids[pos]) != qid:
            raise AssertionError("Query absent from source bank")
        qvec = np.asarray(bank[pos], np.float64)
    else:
        raise ValueError(channel)
    qe = float(meta["capture_e"][query_row])
    qn = float(meta["capture_n"][query_row])
    qgroup = int(meta["group_id"][query_row])
    valid_rows: list[np.ndarray] = []
    valid_distances: list[np.ndarray] = []
    for start in range(0, len(refs), block):
        part = refs[start:start + block]
        de = np.asarray(meta["capture_e"][part], np.float64) - qe
        dn = np.asarray(meta["capture_n"][part], np.float64) - qn
        keep = ((np.asarray(meta["group_id"][part]) != qgroup) &
                (de * de + dn * dn >= float(MIN_M * MIN_M)))
        part = part[keep]
        if not len(part):
            continue
        if channel == "context500":
            values = np.asarray(means500[part], np.float64)
        else:
            positions = np.searchsorted(bank_ids, ids[part])
            if np.any(positions >= len(bank_ids)) or not np.array_equal(bank_ids[positions], ids[part]):
                raise AssertionError("Reference absent from source bank")
            values = np.asarray(bank[positions], np.float64)
        delta = values - qvec[None, :]
        dist = np.sqrt(np.einsum("ij,ij->i", delta, delta, optimize=True))
        if not np.isfinite(dist).all():
            raise AssertionError("Nonfinite exact source distance")
        valid_rows.append(part)
        valid_distances.append(dist)
    if not valid_rows:
        return {"raw": [], "diverse": [], "eligible_count": 0, "distances": {}}
    rows = np.concatenate(valid_rows)
    distances = np.concatenate(valid_distances)
    order = np.lexsort((ids[rows], distances))
    ranked = rows[order]
    ranked_distances = distances[order]
    raw = ids[ranked[:K]].astype(int).tolist()
    diverse: list[int] = []
    groups: set[int] = set()
    cells: set[tuple[int, int]] = set()
    for row in ranked:
        group = int(meta["group_id"][row])
        cell = (math.floor(float(meta["capture_e"][row]) / 1000),
                math.floor(float(meta["capture_n"][row]) / 1000))
        if group in groups or cell in cells:
            continue
        diverse.append(int(ids[row]))
        groups.add(group)
        cells.add(cell)
        if len(diverse) == K:
            break
    selected = set(raw + diverse)
    selected_distances: dict[int, float] = {}
    for row, value in zip(ranked, ranked_distances):
        capture_id = int(ids[row])
        if capture_id in selected:
            selected_distances[capture_id] = float(value)
            if len(selected_distances) == len(selected):
                break
    return {"raw": raw, "diverse": diverse, "eligible_count": len(ranked),
            "distances": selected_distances}


def direct_selected_distances(ids: np.ndarray, bank_ids: np.ndarray, bank: np.ndarray,
                              means500: np.ndarray, query_row: int, partner_ids: list[int],
                              channel: str) -> list[float]:
    partner_ids_array = np.asarray(partner_ids, np.int64)
    rows = np.searchsorted(ids, partner_ids_array)
    if np.any(rows >= len(ids)) or not np.array_equal(ids[rows], partner_ids_array):
        raise AssertionError("Saved partner absent from original anchor roster")
    if channel == "local":
        qpos = int(np.searchsorted(bank_ids, ids[query_row]))
        positions = np.searchsorted(bank_ids, partner_ids_array)
        if qpos >= len(bank_ids) or int(bank_ids[qpos]) != int(ids[query_row]) or \
                np.any(positions >= len(bank_ids)) or not np.array_equal(bank_ids[positions], partner_ids_array):
            raise AssertionError("Saved partner absent from original source bank")
        query = np.asarray(bank[qpos], np.float64)
        values = np.asarray(bank[positions], np.float64)
    else:
        query = np.asarray(means500[query_row], np.float64)
        values = np.asarray(means500[rows], np.float64)
    delta = values - query[None, :]
    return np.sqrt(np.einsum("ij,ij->i", delta, delta, optimize=True)).tolist()


def check_real_replay(root: Path, tiled_root: Path, out: Path) -> dict:
    """Fixed four-query direct original-array replay; run only after dispatch."""
    prod = load_production()
    data = prod.Data(root, vectors=False)  # Verified metadata/roster only.
    panels_path = tiled_root / "panels.json"
    panels = json.loads(panels_path.read_text())
    fresh_ids = np.asarray(panels["fresh_ids"], np.int64)
    fresh_rows = np.searchsorted(data.ids, fresh_ids)
    if np.any(fresh_rows >= data.n) or not np.array_equal(data.ids[fresh_rows], fresh_ids):
        raise AssertionError("Fresh panel absent from attached roster")
    fixed = {}
    for source in range(4):
        candidates = fresh_ids[data.meta["source_code"][fresh_rows] == source]
        if not len(candidates):
            raise AssertionError(f"No fresh primary query for source {source}")
        capture_id = int(candidates.min())
        row = int(np.searchsorted(data.ids, capture_id))
        if not data.support[row]:
            raise AssertionError("Fixed primary query lacks descriptive context")
        fixed[str(source)] = capture_id
    frozen = {"schema": "national_a_tiled_fixed_replay_queries/1",
              "binding_sha256": data.binding_sha,
              "panel_sha256": hashlib.sha256(panels_path.read_bytes()).hexdigest(),
              "queries_by_source": fixed}
    frozen_path = out.parent / "fixed_replay_queries.json"
    if frozen_path.exists():
        if json.loads(frozen_path.read_text()) != frozen:
            raise AssertionError("Fixed real replay query binding changed")
    else:
        frozen_path.parent.mkdir(parents=True, exist_ok=True)
        frozen_path.write_text(json.dumps(frozen, sort_keys=True, indent=2) + "\n")
    # Open original arrays only after the metadata query list has been frozen.
    bank_ids = np.load(root / "materialized/bank_ids.npy", mmap_mode="r", allow_pickle=False)
    bank = np.load(root / "materialized/bank.npy", mmap_mode="r", allow_pickle=False)
    means500 = np.load(root / "descriptive_20261231/means_500.npy", mmap_mode="r", allow_pickle=False)
    if bank_ids.dtype != np.int64 or bank.dtype != np.float32 or means500.dtype != np.float64 or \
            bank.shape != (len(bank_ids), 2112) or means500.shape != (data.n, 2112):
        raise AssertionError("Original score arrays have wrong precision/shape")
    checked = []
    for source_text, capture_id in fixed.items():
        query = int(np.searchsorted(data.ids, capture_id))
        query_row = Row(capture_id, float(data.meta["capture_e"][query]),
                        float(data.meta["capture_n"][query]),
                        int(data.meta["group_id"][query]), int(source_text), ())
        for channel in ("local", "context500"):
            for family_name, family_id in (("Google", 0), ("Mapillary", 1), ("Apple", 2)):
                path = tiled_root / "audit_parts" / "fresh" / \
                    f"{channel}_{capture_id}_{family_name.lower()}.json"
                part = json.loads(path.read_text())
                if part["binding_sha256"] != data.binding_sha or \
                        part["panel_sha256"] != frozen["panel_sha256"] or \
                        part["protocol_sha256"] != data.protocol_sha:
                    raise AssertionError("Audit part binding differs")
                record = part["record"]
                truth = direct_full_reference(data.ids, data.meta, bank_ids, bank,
                                              means500, query, channel, family_id)
                if record["reference_eligible"] != truth["eligible_count"]:
                    raise AssertionError("Exact reference eligibility count differs")
                for kind in ("raw", "diversity"):
                    truth_ids = truth["diverse" if kind == "diversity" else "raw"]
                    if record[f"exact_{kind}_ids"] != truth_ids:
                        raise AssertionError("Fixed full-reference ID truth differs")
                    exact_l2 = direct_selected_distances(data.ids, bank_ids, bank, means500,
                                                         query, truth_ids, channel)
                    if not np.allclose(exact_l2, record[f"exact_{kind}_l2"],
                                       rtol=0, atol=1e-10):
                        raise AssertionError("Fixed exact source distances differ")
                    candidate_ids = list(map(int, record[f"approx_{kind}_ids"]))
                    candidate_rows = np.searchsorted(data.ids, candidate_ids)
                    for candidate_row in candidate_rows:
                        partner = Row(int(data.ids[candidate_row]),
                                      float(data.meta["capture_e"][candidate_row]),
                                      float(data.meta["capture_n"][candidate_row]),
                                      int(data.meta["group_id"][candidate_row]),
                                      int(data.meta["source_code"][candidate_row]), ())
                        if family(partner.source) != family_id or not eligible(query_row, partner) or \
                                (channel == "context500" and not data.support[candidate_row]):
                            raise AssertionError("Saved candidate violates provider/eligibility/support")
                    approx_l2 = direct_selected_distances(data.ids, bank_ids, bank, means500,
                                                          query, candidate_ids, channel)
                    if not np.allclose(approx_l2, record[f"approx_{kind}_l2"],
                                       rtol=0, atol=1e-10):
                        raise AssertionError("Saved candidate source distance differs")
                    if candidate_ids != sorted(candidate_ids, key=lambda cid:
                                               (approx_l2[candidate_ids.index(cid)], cid)):
                        raise AssertionError("Saved candidate exact rank order differs")
                    if kind == "diversity":
                        groups, cells = set(), set()
                        for candidate_row in candidate_rows:
                            group = int(data.meta["group_id"][candidate_row])
                            cell = (math.floor(float(data.meta["capture_e"][candidate_row]) / 1000),
                                    math.floor(float(data.meta["capture_n"][candidate_row]) / 1000))
                            if group in groups or cell in cells:
                                raise AssertionError("Saved diversity list repeats group or cell")
                            groups.add(group); cells.add(cell)
                    if recall_ids(candidate_ids, truth_ids) != record[f"{kind}_recall"]:
                        raise AssertionError("Fixed record recall differs")
                checked.append({"query_id": capture_id, "channel": channel,
                                "target_family": family_name,
                                "eligible_reference_count": truth["eligible_count"]})
    result = {"schema": "independent_tiled_fixed_real_check/1",
              "binding_sha256": data.binding_sha,
              "panel_sha256": frozen["panel_sha256"],
              "fixed_queries_by_source": fixed,
              "comparisons": len(checked), "records": checked,
              "distance_tolerance": 1e-10, "status": "pass"}
    out.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    return result


def check_synthetic() -> dict:
    q = Row(1, 100_000, 100_000, 1, 0, (0., 0.))
    # A crossing tile has a near corner inside 100 km and a far corner outside;
    # using the minimum distance to omit it would be the exclusion inversion.
    crossing = (3, 2)
    assert tile_max_distance(q, crossing) >= MIN_M
    assert not skip_tile(q, crossing)
    assert skip_tile(q, (2, 2))
    assert not skip_tile(q, (4, 2))
    assert tile_relation(q, (2, 2)) == "inside"
    assert tile_relation(q, crossing) == "crossing"
    assert tile_relation(q, (4, 2)) == "outside"
    # At the outer boundary, exact equality may be allowed; treating an
    # equality as wholly inside would exclude a legitimate boundary partner.
    assert tile_relation(q, (0, 2)) == "crossing"
    edge = Row(2, 200_000, 100_000, 2, 1, (1., 0.))
    inside = Row(3, 199_999, 100_000, 3, 1, (0., 0.))
    same_group = Row(4, 250_000, 100_000, 1, 1, (0., 0.))
    assert eligible(q, edge) and not eligible(q, inside) and not eligible(q, same_group)

    # One tile contributes many closer repeats of a recorded group, so
    # per-tile raw-eight truncation cannot supply the global diverse eight.
    refs: list[Row] = [edge, inside, same_group]
    refs += [Row(10 + i, 200_000 + i * .01, 101_000, 10, 1,
                 (.01 + i * .001, 0.)) for i in range(12)]
    refs += [Row(30 + i, 210_000 + i * 1_001, 110_000, 30 + i, 2,
                 (.3 + i * .01, 0.)) for i in range(8)]
    result = exact_lists(q, refs, 1)
    assert result["raw"][:8] == list(range(10, 18))
    assert len(result["diverse"]) == 8
    assert result["diverse"][0] == 10
    assert set(result["diverse"][1:]) == set(range(30, 37))
    assert 2 not in result["raw"] and 3 not in result["raw"]
    # Stable capture-ID tie rule, independent of input ordering.
    tied = [Row(99, 220_000, 100_000, 99, 0, (1.,)),
            Row(98, 221_000, 100_000, 98, 0, (-1.,))]
    tq = Row(90, 100_000, 100_000, 90, 0, (0.,))
    assert exact_lists(tq, tied, 0)["raw"] == [98, 99]
    # Final float64 arithmetic must distinguish context means collapsed by
    # the float32 candidate proxy.
    cq = Row(100, 100_000, 100_000, 100, 0, (0.,))
    precise = [Row(101, 200_000, 100_000, 101, 3, (1.00000001,)),
               Row(102, 201_000, 100_000, 102, 3, (1.00000002,))]
    assert np.float32(precise[0].vector[0]) == np.float32(precise[1].vector[0])
    assert exact_lists(cq, precise, 2)["raw"] == [101, 102]
    assert recall_ids([101], [101, 102]) == .5
    assert recall_ids([], []) is None
    synthetic_record = {"channel": "local", "query_source": 0, "query_support": "high",
                        "target_family": "Google", "exact_raw_ids": [101, 102],
                        "approx_raw_ids": [101], "raw_recall": .5,
                        "exact_diversity_ids": [], "approx_diversity_ids": [],
                        "diversity_recall": None}
    arithmetic = independently_score_records([synthetic_record])
    assert arithmetic["gates"]["local_raw"]["pooled_mean"] == .5
    assert not arithmetic["admitted"]
    test_ids = np.array([100, 101, 102], np.int64)
    test_bank = np.zeros((3, 2112), np.float32)
    test_bank[1, 0], test_bank[2, 0] = 1., 2.
    test_mean = test_bank.astype(np.float64)
    test_mean[1, 0], test_mean[2, 0] = 1.00000001, 1.00000002
    test_meta = {"capture_e": np.array([100_000., 200_000., 201_000.]),
                 "capture_n": np.array([100_000., 100_000., 100_000.]),
                 "group_id": np.array([100, 101, 102]),
                 "source_code": np.array([0, 3, 3]),
                 "supported": np.ones((3, 4), bool)}
    assert direct_full_reference(test_ids, test_meta, test_ids, test_bank,
                                 test_mean, 0, "local", 2)["raw"] == [101, 102]
    assert direct_full_reference(test_ids, test_meta, test_ids, test_bank,
                                 test_mean, 0, "context500", 2)["raw"] == [101, 102]
    return {"synthetic": "pass", "crossing_tile": crossing,
            "diverse_count": len(result["diverse"])}


def check_saved_fixture() -> dict:
    panels = {"zero_strata": {str(i): {"selected": int(i == 2)} for i in range(4)}}
    for panel, capture_id in (("fresh", 1), ("old", 2), ("zero", 3)):
        values = np.array([capture_id], np.int64)
        panels[f"{panel}_ids"] = values.tolist()
        panels[f"{panel}_ids_sha256"] = hashlib.sha256(values.tobytes()).hexdigest()
    records = []
    for panel, channels, capture_id, source, support in (
            ("fresh", ("local", "context500"), 1, 0, "high"),
            ("old", ("local",), 2, 1, "zero"),
            ("zero", ("local",), 3, 2, "zero")):
        for channel in channels:
            for family_id, provider in enumerate(("Google", "Mapillary", "Apple")):
                partner = 100 + family_id
                record = {"panel": panel, "channel": channel, "query_id": capture_id,
                          "query_source": source, "query_support": support,
                          "target_family": provider}
                for kind in ("raw", "diversity"):
                    record[f"exact_{kind}_ids"] = [partner]
                    record[f"approx_{kind}_ids"] = [partner]
                    record[f"exact_{kind}_l2"] = [1.]
                    record[f"approx_{kind}_l2"] = [1.]
                    record[f"{kind}_recall"] = 1.
                records.append(record)
    gates = {}
    for panel in ("fresh", "old", "zero"):
        for channel in ("local", "context500"):
            for kind in ("raw", "diversity"):
                selected = [r for r in records if r["panel"] == panel and r["channel"] == channel]
                strata = {}
                for source in range(4):
                    for support in (("zero",) if panel == "zero" else ("low", "high")):
                        for provider in ("Google", "Mapillary", "Apple"):
                            present = any(r["query_source"] == source and r["query_support"] == support and
                                          r["target_family"] == provider for r in selected)
                            strata[f"source{source}_{support}_{provider}"] = {
                                "count": int(present), "mean": 1. if present else None,
                                "minimum": 1. if present else None}
                gates[f"{panel}_{channel}_{kind}"] = {
                    "pooled_mean": 1. if selected else None,
                    "minimum": 1. if selected else None, "strata": strata,
                    "pass": bool(selected)}
    audit = {"records": records, "gates": gates,
             "fresh_admitted": True, "zero_local_admitted": True}
    result = score_saved_audit(audit, panels)
    assert result["fresh_admitted"] and result["zero_local_admitted"]
    incomplete = dict(audit, records=records[:-1])
    try:
        score_saved_audit(incomplete, panels)
    except AssertionError as exc:
        assert "Incomplete local provider" in str(exc)
    else:
        raise AssertionError("Missing frozen query/provider record was accepted")
    return {"saved_fixture": "pass", "records": len(records)}


def load_production():
    if not PRODUCTION.is_file():
        raise FileNotFoundError(PRODUCTION)
    spec = importlib.util.spec_from_file_location("national_a_tiled_retrieval", PRODUCTION)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def check_production_geometry() -> dict:
    prod = load_production()
    cases = 0
    # Include locations exactly on a 50 km boundary, just to either side,
    # and tiles with corners at the 100 km circle.
    for e in (99_999.99, 100_000., 100_000.01, 125_000., 150_000.):
        for n in (99_999.99, 100_000., 100_000.01, 125_000.):
            query = Row(1, e, n, 1, 0, (0.,))
            for tx in range(-1, 7):
                for ty in range(-1, 7):
                    expected = tile_relation(query, (tx, ty))
                    actual = prod.tile_relation(e, n, tx, ty)
                    if actual != expected:
                        raise AssertionError((e, n, tx, ty, expected, actual))
                    cases += 1
    return {"production_geometry": "pass", "cases": cases}


def check_production_search() -> dict:
    prod = load_production()
    q = Row(1, 100_000, 100_000, 1, 0, (0., 0.))
    refs = [q, Row(2, 200_000, 100_000, 2, 1, (1., 0.)),
            Row(3, 199_999, 100_000, 3, 1, (0., 0.)),
            Row(4, 250_000, 100_000, 1, 1, (0., 0.))]
    refs += [Row(10 + i, 200_000 + i * .01, 101_000, 10, 1,
                 (.01 + i * .001, 0.)) for i in range(12)]
    refs += [Row(30 + i, 210_000 + i * 1_001, 110_000, 30 + i, 2,
                 (.3 + i * .01, 0.)) for i in range(8)]
    refs += [Row(98, 220_000, 100_000, 98, 3, (1., 0.)),
             Row(99, 221_000, 100_000, 99, 3, (-1., 0.))]

    class SyntheticData:
        def __init__(self):
            self.ids = np.array([r.capture_id for r in refs], np.int64)
            self.n = len(refs)
            self.meta = {"capture_e": np.array([r.east for r in refs], np.float64),
                         "capture_n": np.array([r.north for r in refs], np.float64),
                         "group_id": np.array([r.group for r in refs], np.int64),
                         "source_code": np.array([r.source for r in refs], np.int8)}
            self.family = np.array([family(r.source) for r in refs], np.int8)
            self.support = np.ones(self.n, bool)
            self.cell = np.column_stack((np.floor(self.meta["capture_e"] / 1000).astype(int),
                                         np.floor(self.meta["capture_n"] / 1000).astype(int)))
            self.tiles = np.column_stack((np.floor(self.meta["capture_e"] / TILE_M).astype(int),
                                          np.floor(self.meta["capture_n"] / TILE_M).astype(int)))
            self.vectors = np.array([r.vector for r in refs], np.float64)

        def vector(self, channel, rows):
            assert channel in ("local", "context500")
            return self.vectors[np.asarray(rows, np.int64)]

        def reference_rows(self, channel, target_family):
            assert channel in ("local", "context500")
            return np.flatnonzero((self.family == target_family) & self.support)

    data = SyntheticData()
    comparisons = 0
    for channel in ("local", "context500"):
        for target_family in range(3):
            expected = exact_lists(q, refs, target_family, context=(channel == "context500"))
            actual = prod.search_one(data, 0, channel, target_family, {})
            assert data.ids[actual["raw"]].tolist() == expected["raw"]
            assert data.ids[actual["diverse"]].tolist() == expected["diverse"]
            assert actual["eligible_candidate_count"] == expected["eligible_count"]
            assert actual["raw_shortfall"] == K - len(expected["raw"])
            assert actual["diversity_shortfall"] == K - len(expected["diverse"])
            comparisons += 1
    return {"production_search": "pass", "comparisons": comparisons}


def check_production_adaptive_ann() -> dict:
    prod = load_production()
    # One wholly exterior tile has >2048 references, forcing the ANN branch.
    # The first 512 have one group/cell; the next batch includes 16 distinct
    # cells/groups. A controlled index exposes the exact requested k/ef policy.
    nref = 2050
    ids = np.arange(1, nref + 2, dtype=np.int64)
    east = np.full(nref + 1, 260_000., np.float64)
    north = np.full(nref + 1, 100_000., np.float64)
    east[0] = 100_000.
    groups = np.full(nref + 1, 10, np.int64)
    groups[0] = 1
    values = np.full(nref + 1, 10., np.float64)
    values[0] = 0.
    for i in range(1, 513):
        values[i] = .001 + i * .000001
    for j in range(16):
        i = 513 + j
        east[i] = 261_000. + 1_001 * j
        groups[i] = 20 + j
        values[i] = .6 + .01 * j

    class SyntheticData:
        def __init__(self):
            self.ids = ids
            self.n = len(ids)
            self.meta = {"capture_e": east, "capture_n": north,
                         "group_id": groups.copy(),
                         "source_code": np.r_[0, np.ones(nref, np.int8)]}
            self.family = np.r_[0, np.ones(nref, np.int8)]
            self.support = np.ones(self.n, bool)
            self.cell = np.column_stack((np.floor(east / 1000).astype(int),
                                         np.floor(north / 1000).astype(int)))
            self.tiles = np.column_stack((np.floor(east / TILE_M).astype(int),
                                          np.floor(north / TILE_M).astype(int)))
            self.vectors = values[:, None]

        def vector(self, channel, rows):
            return self.vectors[np.asarray(rows, np.int64)]

        def reference_rows(self, channel, target_family):
            return np.flatnonzero((self.family == target_family) & self.support)

    class FakeIndex:
        def __init__(self):
            self.index = self
            self.hnsw = type("HNSW", (), {"efSearch": 0})()
            self.calls = []

        def search(self, query, count):
            self.calls.append((int(count), int(self.hnsw.efSearch)))
            return np.zeros((1, count), np.float32), np.arange(1, count + 1, dtype=np.int64)[None]

    class FakeFaiss:
        @staticmethod
        def downcast_index(index):
            return index

    original_faiss = prod.old.require_faiss
    prod.old.require_faiss = lambda: FakeFaiss
    try:
        data = SyntheticData()
        index = FakeIndex()
        result = prod.search_one(data, 0, "local", 1, {("local", 1, (5, 2)): index})
        assert index.calls == [(512, 1024), (1024, 2048)], index.calls
        assert result["ann_candidates"] == 1024
        assert result["fallback_exact_refs"] == 0
        assert len(result["raw"]) == len(result["diverse"]) == K
        # Independent full-reference oracle in one dimension.
        order = np.lexsort((ids[1:], values[1:])) + 1
        assert ids[result["raw"]].tolist() == ids[order[:K]].tolist()
        assert ids[result["diverse"]].tolist() == [2] + ids[np.arange(513, 520)].tolist()

        # Exhaustion with only one available diversity group requires a full
        # exact scan, even though the ANN returned the entire tile.
        data.meta["group_id"][1:] = 10
        exhausted_index = FakeIndex()
        exhausted = prod.search_one(data, 0, "local", 1,
                                    {("local", 1, (5, 2)): exhausted_index})
        assert exhausted_index.calls == [(512, 1024), (1024, 2048),
                                         (2048, 4096), (2050, 4100)], exhausted_index.calls
        assert exhausted["fallback_exact_refs"] == nref
        assert len(exhausted["diverse"]) == 1
        assert ids[exhausted["raw"]].tolist() == ids[order[:K]].tolist()
        return {"production_adaptive_ann": "pass", "initial_calls": len(index.calls),
                "exhaustion_calls": len(exhausted_index.calls)}
    finally:
        prod.old.require_faiss = original_faiss


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("synthetic", "production-geometry", "production-search",
                                          "production-adaptive-ann", "saved-fixture",
                                          "saved-recall", "real-replay"))
    parser.add_argument("--root", type=Path, help="Package A root; needed for real-replay")
    parser.add_argument("--tiled", type=Path, help="Versioned tiled output root")
    parser.add_argument("--max-metadata-mb", type=float, default=5.,
                        help="Saved-recall JSON read ceiling; raise only with explicit budget")
    args = parser.parse_args()
    if args.stage == "synthetic":
        print(json.dumps(check_synthetic(), sort_keys=True))
    elif args.stage == "saved-fixture":
        print(json.dumps(check_saved_fixture(), sort_keys=True))
    elif args.stage == "production-geometry":
        print(json.dumps(check_production_geometry(), sort_keys=True))
    elif args.stage == "production-search":
        print(json.dumps(check_production_search(), sort_keys=True))
    elif args.stage == "production-adaptive-ann":
        print(json.dumps(check_production_adaptive_ann(), sort_keys=True))
    elif args.stage == "saved-recall":
        if args.tiled is None:
            parser.error("saved-recall requires --tiled")
        audit_path = args.tiled / "audit.json"
        panels_path = args.tiled / "panels.json"
        total = audit_path.stat().st_size + panels_path.stat().st_size
        if total > args.max_metadata_mb * 1024 * 1024:
            raise ValueError(f"Saved audit JSON read ceiling exceeded: {total} bytes")
        result = score_saved_audit(json.loads(audit_path.read_text()),
                                   json.loads(panels_path.read_text()))
        out = args.tiled / "review/independent_saved_recall_check.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
        print(json.dumps({k: result[k] for k in ("records", "panel_counts",
                                                   "fresh_admitted", "zero_local_admitted")}, sort_keys=True))
    elif args.stage == "real-replay":
        if args.root is None or args.tiled is None:
            parser.error("real-replay requires --root and --tiled")
        out = args.tiled / "review/independent_actual_row_check.json"
        result = check_real_replay(args.root, args.tiled, out)
        print(json.dumps({k: result[k] for k in ("status", "comparisons",
                                                   "fixed_queries_by_source")}, sort_keys=True))


if __name__ == "__main__":
    main()
