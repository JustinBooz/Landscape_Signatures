"""Finite CPU analysis of the registered whole-panorama repeat fallback.

Only the new eight-seam whole-panorama feature bank is accepted. Directional
features and older numerical results are never inputs. Run after all three
feature banks have complete receipts.
"""

from __future__ import annotations

import collections
import hashlib
import io
import json
import math
import os
from pathlib import Path
import time

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np


BASE = Path("/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/panorama_repeat_expansion_20261229")
FALLBACK = BASE / "whole_panorama_fallback"
PREP = FALLBACK / "prepare" / "manifest.json"
FEATURES = FALLBACK / "features"
OUT = FALLBACK / "analysis"
ROLLS = [0, 56, 112, 168, 224, 280, 336, 392]
DIMS = {"dino": 4096, "aim": 4096, "vjepa2": 1664}
MODES = {"all8": list(range(8)), "even4": [0, 2, 4, 6],
         "odd4": [1, 3, 5, 7], "seam0": [0]}


def digest(path: Path) -> dict:
    raw = path.read_bytes()
    return {"path": str(path), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def read_json(path: Path) -> tuple[dict, dict]:
    raw = path.read_bytes()
    return json.loads(raw), {"path": str(path), "bytes": len(raw),
                             "sha256": hashlib.sha256(raw).hexdigest()}


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n")
    os.replace(temp, path)


def unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if not math.isfinite(n) or n <= 1e-12:
        raise ValueError("zero or nonfinite feature norm")
    return v / n


def dist2(a: np.ndarray, b: np.ndarray) -> float:
    d = a - b
    return float(d @ d)


def load_graphs(expected_keys: set[str]) -> tuple[list[dict], list[dict], dict]:
    rows = []
    bindings = []
    seen = set()
    freeze, freeze_binding = read_json(BASE / "analysis" / "input_freeze_receipt.json")
    expected_graphs = {x["path"]: x["sha256"] for x in freeze["graphs"]}
    if len(expected_graphs) != 4:
        raise ValueError("input freeze does not bind exactly four graphs")
    for path in sorted((BASE / "analysis" / "graphs").glob("*.json")):
        if path.name == "receipt.json":
            continue
        graph_doc, bound = read_json(path)
        if expected_graphs.get(str(path)) != bound["sha256"]:
            raise ValueError(f"graph does not match original input freeze: {path}")
        bindings.append(bound)
        label, allocation = graph_doc["label"], graph_doc["allocation"]
        places = {r["id"]: r for r in graph_doc["roster"] if r["eligible"]}
        edges = [e for g in graph_doc["graphs"] if g["arm"].startswith("google_")
                 for e in g["selected_edges"]]
        for e in edges:
            qid = e["quartet_id"]
            if qid in seen:
                raise ValueError(f"duplicate Google quartet {qid}")
            seen.add(qid)
            pa, pb = places[e["place_a"]], places[e["place_b"]]
            keys = [pa["a"], pb["a"], pa["b"], pb["b"]]
            if len(set(keys)) != 4 or any(k not in expected_keys for k in keys):
                raise ValueError(f"invalid place mapping for {qid}")
            if pa["dependency_component"] != pb["dependency_component"]:
                raise ValueError(f"component differs within {qid}")
            if pa["variant"] != pb["variant"]:
                raise ValueError(f"variant differs within {qid}")
            rows.append({"quartet_id": qid, "graph_label": label,
                         "allocation": allocation,
                         "graph": f"{label}__{allocation}",
                         "source_width": int(pa["variant"].split("_")[0].removeprefix("eq")),
                         "variant": pa["variant"],
                         "component": pa["dependency_component"],
                         "place_a_id": pa["id"], "place_b_id": pb["id"],
                         "place_a_visit_a": pa["a"], "place_b_visit_a": pb["a"],
                         "place_a_visit_b": pa["b"], "place_b_visit_b": pb["b"],
                         "place_a_offset_m": pa["repeat_offset_m"],
                         "place_b_offset_m": pb["repeat_offset_m"],
                         "same_calendar_month": pa["month_a"][-2:] == pa["month_b"][-2:]
                           and pb["month_a"][-2:] == pb["month_b"][-2:],
                         "both_offsets_le_3m": pa["repeat_offset_m"] <= 3
                           and pb["repeat_offset_m"] <= 3,
                         "distance_m": e["distance_m"]})
    if len(rows) != 80 or {k for r in rows for k in
           (r["place_a_visit_a"], r["place_b_visit_a"],
            r["place_a_visit_b"], r["place_b_visit_b"])} != expected_keys:
        raise ValueError("graph roster differs from 80-quartet/320-capture prepared population")
    if {x["path"] for x in bindings} != set(expected_graphs):
        raise ValueError("frozen graph set incomplete")
    return sorted(rows, key=lambda x: x["quartet_id"]), bindings, freeze_binding


def feature_file(key: str, model: str) -> tuple[Path, Path]:
    stem = hashlib.sha256(key.encode()).hexdigest()[:24]
    directory = FEATURES / model / "features"
    return directory / f"{stem}.npy", directory / f"{stem}.json"


def load_features(model: str, frame_by_key: dict, input_binding: dict) -> tuple[dict, list[dict], dict]:
    run, run_binding = read_json(FEATURES / model / "run.json")
    if (run.get("schema") != "whole_panorama_extraction_run_v1" or
            run.get("status") != "complete" or run.get("model") != model or
            run.get("completed_rows") != 2560 or run.get("total_rows") != 2560 or
            run.get("selected_captures") != 320 or
            run.get("manifest") != input_binding or not run.get("version_key")):
        raise ValueError(f"incomplete {model} run receipt")
    vectors = {}
    bindings = [run_binding]
    for key in sorted(frame_by_key):
        file, sidecar = feature_file(key, model)
        meta, meta_binding = read_json(sidecar)
        image_sha = frame_by_key[key]["file"]["sha256"]
        if (meta.get("schema") != "whole_panorama_capture_features_v1" or
                meta.get("capture_key") != key or
                meta.get("source_sha256") != image_sha or
                meta.get("version_key") != run["version_key"]):
            raise ValueError(f"feature/input binding mismatch: {model} {key}")
        if meta.get("roll_px") != ROLLS:
            raise ValueError(f"wrong seam positions: {model} {key}")
        raw = file.read_bytes()
        file_binding = {"path": str(file), "bytes": len(raw),
                        "sha256": hashlib.sha256(raw).hexdigest()}
        if (meta.get("feature_sha256") != file_binding["sha256"] or
                meta.get("feature_bytes") != file_binding["bytes"] or
                meta.get("shape") != [8, DIMS[model]] or meta.get("dtype") != "float32"):
            raise ValueError(f"feature file binding mismatch: {model} {key}")
        matrix = np.load(io.BytesIO(raw), allow_pickle=False)
        if matrix.shape != (8, DIMS[model]) or matrix.dtype != np.float32 or not np.isfinite(matrix).all():
            raise ValueError(f"invalid shape or nonfinite feature: {model} {key}: {matrix.shape}")
        matrix = matrix.astype(np.float64)
        normalized = np.stack([unit(v) for v in matrix])
        vectors[key] = {mode: unit(normalized[idx].mean(axis=0))
                        for mode, idx in MODES.items()}
        bindings.extend((meta_binding, file_binding))
    return vectors, bindings, run


def measure_quartet(q: dict, model: str, vectors: dict) -> list[dict]:
    ka, kb = q["place_a_visit_a"], q["place_b_visit_a"]
    la, lb = q["place_a_visit_b"], q["place_b_visit_b"]
    seam_values = [dist2(vectors[k]["even4"], vectors[k]["odd4"])
                   for k in (ka, kb, la, lb)]
    base = {k: v for k, v in q.items()}
    base["model"] = model
    base["same_image_even_odd_sqdist_mean"] = math.fsum(seam_values) / 4
    base["same_image_even_odd_sqdist_by_capture"] = dict(zip((ka, kb, la, lb), seam_values))
    outputs = []
    for mode in MODES:
        a, b, c, d = (vectors[k][mode] for k in (ka, kb, la, lb))
        da, db = a - b, c - d
        C = float(da @ db)
        DA, DB = float(da @ da), float(db @ db)
        D = (DA + DB) / 2
        same_a, same_b = dist2(a, c), dist2(b, d)
        diff_a, diff_b = DA, DB
        if not all(math.isfinite(v) for v in (C, DA, DB, D, same_a, same_b)):
            raise ValueError(f"nonfinite quartet statistic: {model} {q['quartet_id']}")
        outputs.append(dict(base, mode=mode, C=C, D=D, visit_a_diff_sqdist=DA,
                            visit_b_diff_sqdist=DB,
                            same_place_across_visit_sqdist_mean=(same_a + same_b) / 2,
                            same_place_across_visit_sqdist_by_place=[same_a, same_b],
                            different_place_within_visit_sqdist_mean=(diff_a + diff_b) / 2,
                            same_image_even_odd_over_same_place_across_visit=None
                            if same_a + same_b <= 0 else base["same_image_even_odd_sqdist_mean"] / ((same_a + same_b) / 2),
                            same_image_even_odd_over_different_place_within_visit=None
                            if D <= 0 else base["same_image_even_odd_sqdist_mean"] / D))
    return outputs


def summarize(rows: list[dict], group_label: str, keys: dict) -> dict:
    C = math.fsum(r["C"] for r in rows)
    D = math.fsum(r["D"] for r in rows)
    comps = collections.defaultdict(list)
    for r in rows:
        comps[r["component"]].append(r)
    component_means = [{"component": c, "n": len(v),
                        "mean_C": math.fsum(x["C"] for x in v) / len(v),
                        "mean_D": math.fsum(x["D"] for x in v) / len(v)}
                       for c, v in sorted(comps.items())]
    eC = math.fsum(x["mean_C"] for x in component_means)
    eD = math.fsum(x["mean_D"] for x in component_means)
    largest = sorted(comps, key=lambda c: (-len(comps[c]), c))[0]
    kept = [r for r in rows if r["component"] != largest]
    kC, kD = math.fsum(r["C"] for r in kept), math.fsum(r["D"] for r in kept)
    out = {"group_label": group_label, "filters": keys, "n": len(rows),
           "positive_C": sum(r["C"] > 0 for r in rows), "zero_C": sum(r["C"] == 0 for r in rows),
           "negative_C": sum(r["C"] < 0 for r in rows),
           "sum_C": C, "sum_D": D, "alignment": None if D <= 0 else C / D,
           "components": component_means, "equal_component_sum_mean_C": eC,
           "equal_component_sum_mean_D": eD,
           "equal_component_alignment": None if eD <= 0 else eC / eD,
           "largest_component_omission": {"component": largest,
                                          "omitted_n": len(comps[largest]),
                                          "remaining_n": len(kept), "sum_C": kC,
                                          "sum_D": kD,
                                          "alignment": None if kD <= 0 else kC / kD},
           "same_place_across_visit_sqdist_mean": math.fsum(r["same_place_across_visit_sqdist_mean"] for r in rows) / len(rows),
           "different_place_within_visit_sqdist_mean": math.fsum(r["different_place_within_visit_sqdist_mean"] for r in rows) / len(rows),
           "same_image_even_odd_sqdist_mean": math.fsum(r["same_image_even_odd_sqdist_mean"] for r in rows) / len(rows),
           "same_image_even_odd_over_same_place_ratio_of_means": None,
           "same_image_even_odd_over_different_place_ratio_of_means": None}
    seam = out["same_image_even_odd_sqdist_mean"]
    same = out["same_place_across_visit_sqdist_mean"]
    diff = out["different_place_within_visit_sqdist_mean"]
    out["same_image_even_odd_over_same_place_ratio_of_means"] = None if same <= 0 else seam / same
    out["same_image_even_odd_over_different_place_ratio_of_means"] = None if diff <= 0 else seam / diff
    return out


def summaries(rows: list[dict]) -> list[dict]:
    result = []
    for model in DIMS:
        for mode in MODES:
            base = [r for r in rows if r["model"] == model and r["mode"] == mode]
            result.append(summarize(base, "all", {"model": model, "mode": mode}))
            for graph in sorted({r["graph"] for r in base}):
                group = [r for r in base if r["graph"] == graph]
                result.append(summarize(group, "graph", {"model": model, "mode": mode,
                                                           "graph": graph}))
                for width in sorted({r["source_width"] for r in group}):
                    v = [r for r in group if r["source_width"] == width]
                    result.append(summarize(v, "graph_source_width",
                                            {"model": model, "mode": mode,
                                             "graph": graph, "source_width": width}))
            for width in sorted({r["source_width"] for r in base}):
                v = [r for r in base if r["source_width"] == width]
                result.append(summarize(v, "source_width",
                                        {"model": model, "mode": mode, "source_width": width}))
            for subset in ("same_calendar_month", "both_offsets_le_3m"):
                v = [r for r in base if r[subset]]
                if v:
                    result.append(summarize(v, "secondary_subset",
                                            {"model": model, "mode": mode, "subset": subset}))
    return result


def seam_difference(rows: list[dict]) -> list[dict]:
    by = collections.defaultdict(dict)
    for r in rows:
        by[(r["model"], r["quartet_id"])][r["mode"]] = r
    output = []
    for (model, qid), modes in sorted(by.items()):
        even, odd = modes["even4"], modes["odd4"]
        output.append({"model": model, "quartet_id": qid, "graph": even["graph"],
                       "source_width": even["source_width"], "component": even["component"],
                       "even_C": even["C"], "odd_C": odd["C"],
                       "even_D": even["D"], "odd_D": odd["D"],
                       "C_difference_even_minus_odd": even["C"] - odd["C"],
                       "alignment_difference_even_minus_odd": None
                       if even["D"] <= 0 or odd["D"] <= 0 else even["C"] / even["D"] - odd["C"] / odd["D"],
                       "sign_change": (even["C"] > 0) != (odd["C"] > 0)
                       if even["C"] != 0 and odd["C"] != 0 else None})
    return output


def finite_between_quartet(rows: list[dict], vectors_by_model: dict) -> list[dict]:
    # One deterministic successor in a different geographic dependency group;
    # four corresponding capture distances, no all-pairs search or null test.
    groups = collections.defaultdict(list)
    for q in rows:
        groups[(q["graph"], q["source_width"])].append(q)
    result = []
    for (graph, width), qs in sorted(groups.items()):
        qs = sorted(qs, key=lambda q: q["quartet_id"])
        for i, q in enumerate(qs):
            other = next((qs[(i + step) % len(qs)] for step in range(1, len(qs))
                          if qs[(i + step) % len(qs)]["component"] != q["component"]), None)
            if other is None:
                continue
            fields = ("place_a_visit_a", "place_b_visit_a", "place_a_visit_b", "place_b_visit_b")
            for model, vec in vectors_by_model.items():
                for mode in MODES:
                    distances = [dist2(vec[q[f]][mode], vec[other[f]][mode]) for f in fields]
                    result.append({"model": model, "mode": mode, "graph": graph,
                                   "source_width": width, "quartet_id": q["quartet_id"],
                                   "successor_quartet_id": other["quartet_id"],
                                   "component": q["component"],
                                   "successor_component": other["component"],
                                   "corresponding_capture_sqdist_mean": math.fsum(distances) / 4,
                                   "corresponding_capture_sqdist": distances,
                                   "design": "cyclic_next_sorted_quartet_in_different_component_same_graph_and_width"})
    return result


def main() -> None:
    start_cpu = time.process_time()
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    prep, prep_binding = read_json(PREP)
    assert prep["counts"] == {"google_quartets": 80, "google_frames": 320,
                              "apple_complete_sphere_frames": 0}
    frame_by_key = {r["capture_key"]: r for r in prep["frames"]}
    assert len(frame_by_key) == 320
    input_doc, input_binding = read_json(FALLBACK / "input_inspection" / "input_manifest.json")
    input_receipt, input_receipt_binding = read_json(FALLBACK / "input_inspection" / "receipt.json")
    if (input_doc.get("schema") != "whole_panorama_input_manifest_v1" or
            input_doc.get("source_manifest") != prep_binding or
            input_doc.get("counts") != {"captures": 320, "inputs": 2560} or
            input_doc.get("geometry", {}).get("roll_px") != ROLLS or
            input_receipt.get("status") != "complete" or
            input_receipt.get("input_manifest") != input_binding):
        raise ValueError("whole-panorama model input manifest/receipt mismatch")
    input_rows = collections.defaultdict(list)
    for row in input_doc["items"]:
        key = row["capture_key"]
        if key not in frame_by_key or row["source_file"] != frame_by_key[key]["file"]:
            raise ValueError(f"model input source differs from prepared frame: {key}")
        input_rows[key].append(row["roll_px"])
    if len(input_rows) != 320 or any(rolls != ROLLS for rolls in input_rows.values()):
        raise ValueError("model input seam roster incomplete")
    graph_rows, graph_bindings, graph_freeze_binding = load_graphs(set(frame_by_key))
    prep_q = {q["quartet_id"]: q for q in prep["quartets"]}
    for q in graph_rows:
        pq = prep_q[q["quartet_id"]]
        assert q["source_width"] == pq["matched_width"]
        assert set(pq["keys"]) == {q[f] for f in
               ("place_a_visit_a", "place_b_visit_a", "place_a_visit_b", "place_b_visit_b")}
    vectors_by_model = {}
    feature_bindings = {}
    run_receipts = {}
    all_rows = []
    for model in DIMS:
        vectors, bindings, receipt = load_features(model, frame_by_key, input_binding)
        vectors_by_model[model] = vectors
        feature_bindings[model] = bindings
        run_receipts[model] = receipt
        for q in graph_rows:
            all_rows.extend(measure_quartet(q, model, vectors))
    assert len(all_rows) == 80 * 3 * 4
    between = finite_between_quartet(graph_rows, vectors_by_model)
    within_lookup = {(r["model"], r["mode"], r["quartet_id"]): r for r in all_rows}
    for r in between:
        within = within_lookup[(r["model"], r["mode"], r["quartet_id"])]
        same = within["same_place_across_visit_sqdist_mean"]
        diff = within["different_place_within_visit_sqdist_mean"]
        r["withinquartet_same_place_across_visit_sqdist_mean"] = same
        r["withinquartet_different_place_within_visit_sqdist_mean"] = diff
        r["between_over_within_same_place"] = None if same <= 0 else r["corresponding_capture_sqdist_mean"] / same
        r["between_over_within_different_place"] = None if diff <= 0 else r["corresponding_capture_sqdist_mean"] / diff
    between_summaries = []
    for model in DIMS:
        for mode in MODES:
            v = [r for r in between if r["model"] == model and r["mode"] == mode]
            bm = None if not v else math.fsum(x["corresponding_capture_sqdist_mean"] for x in v) / len(v)
            sm = None if not v else math.fsum(x["withinquartet_same_place_across_visit_sqdist_mean"] for x in v) / len(v)
            dm = None if not v else math.fsum(x["withinquartet_different_place_within_visit_sqdist_mean"] for x in v) / len(v)
            between_summaries.append({"model": model, "mode": mode, "n": len(v),
                                      "mean_corresponding_capture_sqdist": bm,
                                      "mean_withinquartet_same_place_sqdist": sm,
                                      "mean_withinquartet_different_place_sqdist": dm,
                                      "between_over_within_same_place_ratio_of_means": None if sm is None or sm <= 0 else bm / sm,
                                      "between_over_within_different_place_ratio_of_means": None if dm is None or dm <= 0 else bm / dm})
    seam = seam_difference(all_rows)
    result = {"schema": "panorama_whole_fallback_analysis_v1",
              "status": "descriptive_no_null_test",
              "method": {"per_roll": "float64 L2 normalize each saved FP32 descriptor",
                         "modes": MODES,
                         "mode_descriptor": "float64 L2 normalize the mean of unit roll descriptors",
                         "quartet": "dA=place_a_visit_a-place_b_visit_a; dB=place_a_visit_b-place_b_visit_b; C=dA dot dB; D=(norm2(dA)+norm2(dB))/2",
                         "equal_component": "equal weight each geographic dependency component's mean C and mean D, then divide summed means",
                         "largest_component_tie": "largest quartet count, then lexicographically smallest component ID",
                         "same_image_seam": "mean over four captures of squared Euclidean distance between even4 and odd4 descriptor",
                         "between_quartet": "cyclic next sorted quartet in different dependency component, same graph and source width; mean four corresponding-position descriptor squared distances; descriptive only",
                         "same_month": "both repeat places have equal calendar-month suffix across visits",
                         "close_position": "both repeat offsets <=3m"},
              "inputs": {"prepared_manifest": prep_binding,
                         "model_input_manifest": input_binding,
                         "model_input_receipt": input_receipt_binding,
                         "original_graph_input_freeze_receipt": graph_freeze_binding,
                         "graph_bindings": graph_bindings,
                         "feature_bindings": feature_bindings, "run_receipts": run_receipts,
                         "analysis_source": digest(Path(__file__))},
              "counts": {"quartets": 80, "captures": 320, "models": 3,
                         "modes": 4, "metric_rows": len(all_rows)},
              "per_quartet": all_rows, "summaries": summaries(all_rows),
              "even_odd_differences": seam,
              "even_odd_sign_changes_by_model": {model: sum(r["sign_change"] is True for r in seam if r["model"] == model)
                                                 for model in DIMS},
              "finite_between_quartet": between,
              "finite_between_quartet_summaries": between_summaries,
              "cpu_seconds": time.process_time() - start_cpu}
    if result["cpu_seconds"] > 180:
        raise RuntimeError(f"CPU budget exceeded before write: {result['cpu_seconds']:.1f}s")
    write_json(OUT / "whole_panorama_results.json", result)
    print(json.dumps({"output": str(OUT / "whole_panorama_results.json"),
                      "cpu_seconds": result["cpu_seconds"], "counts": result["counts"]}))


if __name__ == "__main__":
    main()
