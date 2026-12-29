"""Outcome-blind circular image-registration pilot on 12 fixed Google quartets.

Uses retained full panoramas and SIFT correspondences, never heading metadata or
embedding agreement. Candidate shifts require subsequent human image review.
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
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

cv2.setNumThreads(1)


BASE = Path("/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/panorama_repeat_expansion_20261229")
PREP = BASE / "whole_panorama_fallback" / "prepare" / "manifest.json"
OUT = BASE / "whole_panorama_fallback" / "alignment_pilot"
W, H = 1024, 512
X_TOL, Y_TOL = 10.0, 12.0
RATIO = 0.75
TOP_K = 8


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def bind(path: Path) -> dict:
    raw = path.read_bytes()
    return {"path": str(path), "bytes": len(raw), "sha256": sha(raw)}


def load(path: Path) -> tuple[dict, dict]:
    raw = path.read_bytes()
    return json.loads(raw), {"path": str(path), "bytes": len(raw), "sha256": sha(raw)}


def save(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(tmp, path)


def circular(v: np.ndarray | float) -> np.ndarray | float:
    return (v + W / 2) % W - W / 2


def graph_panel(qids: set[str]) -> tuple[list[dict], list[dict]]:
    pairs = []
    bindings = []
    found = collections.defaultdict(list)
    freeze, _ = load(BASE / "analysis" / "input_freeze_receipt.json")
    expected = {x["path"]: x["sha256"] for x in freeze["graphs"]}
    if len(expected) != 4:
        raise ValueError("original graph freeze does not bind four graph files")
    for path in sorted((BASE / "analysis" / "graphs").glob("*.json")):
        if path.name == "receipt.json":
            continue
        doc, bound = load(path)
        if expected.get(str(path)) != bound["sha256"]:
            raise ValueError(f"graph differs from original input freeze: {path}")
        bindings.append(bound)
        roster = {r["id"]: r for r in doc["roster"] if r["eligible"]}
        for group in doc["graphs"]:
            if not group["arm"].startswith("google_"):
                continue
            for edge in group["selected_edges"]:
                qid = edge["quartet_id"]
                if qid not in qids:
                    continue
                for name in ("place_a", "place_b"):
                    place = roster[edge[name]]
                    found[qid].append({"quartet_id": qid, "place": name,
                                       "place_id": edge[name], "source": place["a"],
                                       "target": place["b"],
                                       "component": place["dependency_component"],
                                       "graph": f"{doc['label']}__{doc['allocation']}"})
    if {x["path"] for x in bindings} != set(expected):
        raise ValueError("frozen graph set incomplete")
    if set(found) != qids or any(len(v) != 2 for v in found.values()):
        raise ValueError("fixed panel does not resolve to 24 repeat pairs")
    for qid, v in found.items():
        if {x["place"] for x in v} != {"place_a", "place_b"}:
            raise ValueError(f"incorrect place pairing {qid}")
        pairs.extend(sorted(v, key=lambda x: x["place"]))
    return sorted(pairs, key=lambda x: (x["quartet_id"], x["place"])), bindings


def image_and_features(row: dict, detector) -> tuple[np.ndarray, list, np.ndarray]:
    path = Path(row["path"])
    raw = path.read_bytes()
    if sha(raw) != row["file"]["sha256"] or len(raw) != row["file"]["bytes"]:
        raise ValueError(f"prepared image changed: {path}")
    with Image.open(io.BytesIO(raw)) as im:
        im.load()
        if im.size != (row["width"], row["height"]) or im.size[0] != 2 * im.size[1]:
            raise ValueError("prepared geometry changed")
        image = np.asarray(im.convert("RGB").resize((W, H), Image.Resampling.LANCZOS))
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    mask = np.zeros((H, W), dtype=np.uint8)
    mask[int(.16 * H):int(.84 * H), :] = 255
    kp, des = detector.detectAndCompute(gray, mask)
    if des is None:
        des = np.empty((0, 128), dtype=np.float32)
    return image, kp, des


def correspondence(a: tuple, b: tuple, matcher) -> dict:
    _, ka, da = a
    _, kb, db = b
    if len(da) < 2 or len(db) < 2:
        return {"keypoints_source": len(ka), "keypoints_target": len(kb),
                "ratio_mutual_matches": 0, "matches": []}
    ab = matcher.knnMatch(da, db, k=2)
    ba = matcher.knnMatch(db, da, k=2)
    reverse = {m.queryIdx: m.trainIdx for pair in ba if len(pair) == 2
               for m, n in [pair] if m.distance < RATIO * n.distance}
    good = [m for pair in ab if len(pair) == 2 for m, n in [pair]
            if m.distance < RATIO * n.distance and reverse.get(m.trainIdx) == m.queryIdx]
    data = []
    for m in good:
        x1, y1 = ka[m.queryIdx].pt
        x2, y2 = kb[m.trainIdx].pt
        data.append({"source_xy": [float(x1), float(y1)],
                     "target_xy": [float(x2), float(y2)],
                     "dx_circular": float(circular(x2 - x1)), "dy": float(y2 - y1),
                     "descriptor_distance": float(m.distance)})
    return {"keypoints_source": len(ka), "keypoints_target": len(kb),
            "ratio_mutual_matches": len(data), "matches": data}


def estimate(data: dict) -> dict:
    matches = data["matches"]
    if not matches:
        return {"status": "failed_no_correspondences", "candidate": None,
                "inlier_indices": [], "alternative_support": []}
    dx = np.array([m["dx_circular"] for m in matches])
    dy = np.array([m["dy"] for m in matches])
    # Fixed coarse 2D translation bins; finite candidate list avoids all-pairs.
    hist, xe, ye = np.histogram2d(dx, dy,
        bins=[np.arange(-W / 2, W / 2 + 4, 4), np.arange(-H, H + 4, 4)])
    flat = np.argsort(hist.ravel())[::-1]
    candidates = []
    for flat_index in flat:
        if hist.ravel()[flat_index] == 0 or len(candidates) >= TOP_K:
            break
        ix, iy = np.unravel_index(flat_index, hist.shape)
        seed_x, seed_y = (xe[ix] + xe[ix + 1]) / 2, (ye[iy] + ye[iy + 1]) / 2
        inlier = (np.abs(circular(dx - seed_x)) <= X_TOL) & (np.abs(dy - seed_y) <= Y_TOL)
        if not np.any(inlier):
            continue
        sx = float(circular(seed_x + np.median(circular(dx[inlier] - seed_x))))
        sy = float(np.median(dy[inlier]))
        inlier = (np.abs(circular(dx - sx)) <= X_TOL) & (np.abs(dy - sy) <= Y_TOL)
        candidates.append((int(inlier.sum()), sx, sy, inlier))
    candidates.sort(key=lambda c: (-c[0], abs(c[2]), abs(c[1])))
    best = candidates[0]
    _, sx, sy, mask = best
    # A materially different peak is evidence of repeating structure/ambiguity.
    alternatives = [c for c in candidates[1:]
                    if abs(circular(c[1] - sx)) >= 25 or abs(c[2] - sy) >= 20]
    second = alternatives[0][0] if alternatives else 0
    ids = np.flatnonzero(mask).tolist()
    inlier_x = np.array([matches[i]["source_xy"][0] for i in ids])
    inlier_y = np.array([matches[i]["source_xy"][1] for i in ids])
    xr = np.abs(circular(dx[mask] - sx))
    yr = np.abs(dy[mask] - sy)
    x_bins = len(np.unique(np.clip((inlier_x / (W / 8)).astype(int), 0, 7)))
    y_bins = len(np.unique(np.clip((inlier_y / (H / 4)).astype(int), 0, 3)))
    enough = len(ids) >= 12 and x_bins >= 3 and y_bins >= 2
    unambiguous = second == 0 or len(ids) >= 1.5 * second
    status = "candidate_for_visual_review" if enough and unambiguous else (
             "ambiguous" if enough else "insufficient_support")
    return {"status": status,
            "candidate": {"target_relative_shift_px": sx,
                          "target_relative_shift_deg": sx * 360 / W,
                          "target_roll_to_align_source_px": -sx,
                          "vertical_offset_px_diagnostic_only": sy,
                          "inlier_count": len(ids),
                          "inlier_fraction_of_mutual_matches": len(ids) / len(matches),
                          "source_support_x_eighths": x_bins,
                          "source_support_y_quarters": y_bins,
                          "source_x_span_px": float(np.ptp(inlier_x)) if len(ids) else None,
                          "source_y_span_px": float(np.ptp(inlier_y)) if len(ids) else None,
                          "horizontal_residual_abs_median_px": float(np.median(xr)),
                          "horizontal_residual_abs_p90_px": float(np.percentile(xr, 90)),
                          "vertical_residual_abs_median_px": float(np.median(yr)),
                          "vertical_residual_abs_p90_px": float(np.percentile(yr, 90)),
                          "alternative_nonlocal_peak_inliers": second},
            "inlier_indices": ids,
            "alternative_support": [{"inliers": c[0], "shift_px": c[1], "vertical_px": c[2]}
                                    for c in alternatives[:3]]}


def figure(path: Path, source: np.ndarray, target: np.ndarray, matches: list,
           inlier_indices: list[int], candidate: dict | None, label: str) -> dict:
    top = Image.new("RGB", (2 * W, H), (0, 0, 0))
    top.paste(Image.fromarray(source), (0, 0))
    top.paste(Image.fromarray(target), (W, 0))
    draw = ImageDraw.Draw(top)
    for i in inlier_indices[:60]:
        m = matches[i]
        x1, y1 = m["source_xy"]
        x2, y2 = m["target_xy"]
        draw.line((x1, y1, W + x2, y2), fill=(255, 220, 0), width=1)
        draw.ellipse((x1 - 2, y1 - 2, x1 + 2, y1 + 2), outline=(255, 30, 30), width=2)
        draw.ellipse((W + x2 - 2, y2 - 2, W + x2 + 2, y2 + 2), outline=(255, 30, 30), width=2)
    aligned = np.roll(target, -int(round(candidate["target_relative_shift_px"])) if candidate else 0, axis=1)
    overlay = Image.blend(Image.fromarray(source), Image.fromarray(aligned), .5)
    canvas = Image.new("RGB", (2 * W, 2 * H + 70), (245, 245, 245))
    canvas.paste(top, (0, 30))
    canvas.paste(Image.fromarray(source), (0, H + 65))
    canvas.paste(overlay, (W, H + 65))
    d = ImageDraw.Draw(canvas)
    d.text((8, 7), label + " | before: source / target, yellow inlier lines", fill=(0, 0, 0))
    d.text((8, H + 42), "after: source / 50% source-target overlay after candidate horizontal roll", fill=(0, 0, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, format="JPEG", quality=88)
    return bind(path)


def main() -> None:
    start = time.process_time()
    OUT.mkdir(parents=True, exist_ok=True)
    stat = os.statvfs(OUT)
    if stat.f_bavail * stat.f_frsize < 40 * 2**30:
        raise RuntimeError("fewer than 40 GiB free")
    prep, prep_binding = load(PREP)
    quartets = sorted(prep["quartets"], key=lambda q: q["quartet_id"])[:12]
    qids = {q["quartet_id"] for q in quartets}
    if len(qids) != 12:
        raise ValueError("fixed panel needs 12 distinct quartets")
    frame = {r["capture_key"]: r for r in prep["frames"]}
    pairs, graph_bindings = graph_panel(qids)
    if {k for p in pairs for k in (p["source"], p["target"])} != {
            k for q in quartets for k in q["keys"]}:
        raise ValueError("panel key mismatch")
    detector = cv2.SIFT_create(nfeatures=1500, contrastThreshold=.03)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    cache = {k: image_and_features(frame[k], detector)
             for k in sorted({k for p in pairs for k in (p["source"], p["target"])})}
    observations = []
    for p in pairs:
        a, b = cache[p["source"]], cache[p["target"]]
        corr = correspondence(a, b, matcher)
        est = estimate(corr)
        name = p["quartet_id"] + "__" + p["place"]
        fig = figure(OUT / "before_after" / (name + ".jpg"), a[0], b[0],
                     corr["matches"], est["inlier_indices"], est["candidate"], name)
        observations.append(dict(p, **{k: v for k, v in corr.items() if k != "matches"},
                                 **est, inlier_matches=[corr["matches"][i] for i in est["inlier_indices"]],
                                 figure=fig))
    # Positive controls are fixed off-grid shifts of the first panel image.
    first_key = quartets[0]["keys"][0]
    source = cache[first_key]
    positive = []
    for degrees in (13, 37, 83):
        shift = round(degrees * W / 360)
        rolled = np.roll(source[0], shift, axis=1)
        gray = cv2.cvtColor(rolled, cv2.COLOR_RGB2GRAY)
        mask = np.zeros((H, W), dtype=np.uint8)
        mask[int(.16 * H):int(.84 * H), :] = 255
        kp, des = detector.detectAndCompute(gray, mask)
        target = (rolled, kp, des if des is not None else np.empty((0, 128), np.float32))
        corr = correspondence(source, target, matcher)
        est = estimate(corr)
        fig = figure(OUT / "controls" / f"positive_{degrees:02d}.jpg", source[0], rolled,
                     corr["matches"], est["inlier_indices"], est["candidate"], f"known shift {degrees} deg")
        estimated = est["candidate"]["target_relative_shift_px"] if est["candidate"] else None
        positive.append({"degrees_requested": degrees, "exact_integer_roll_px": shift,
                         "actual_roll_deg": shift * 360 / W,
                         "estimated_shift_px": estimated,
                         "circular_error_px": None if estimated is None else float(circular(estimated - shift)),
                         "status": est["status"], "candidate": est["candidate"],
                         "matches": corr["ratio_mutual_matches"], "figure": fig})
    # Unrelated geographic groups are a diagnostic, never assumed nonmatching.
    first = observations[0]
    other = next(p for p in pairs if p["component"] != first["component"])
    a, b = cache[first["source"]], cache[other["source"]]
    corr = correspondence(a, b, matcher)
    est = estimate(corr)
    neg_fig = figure(OUT / "controls" / "different_group.jpg", a[0], b[0],
                     corr["matches"], est["inlier_indices"], est["candidate"], "different geographic groups")
    negative = {"source": first["source"], "target": other["source"],
                "source_component": first["component"], "target_component": other["component"],
                "status": est["status"], "candidate": est["candidate"],
                "matches": corr["ratio_mutual_matches"], "figure": neg_fig}
    elapsed = time.process_time() - start
    if elapsed > 300:
        raise RuntimeError(f"alignment pilot CPU cap exceeded: {elapsed:.1f}s")
    total_bytes = sum(x["figure"]["bytes"] for x in observations) + sum(x["figure"]["bytes"] for x in positive) + neg_fig["bytes"]
    if total_bytes >= 2 * 2**30:
        raise RuntimeError("alignment pilot output cap exceeded")
    result = {"schema": "panorama_image_alignment_pilot_v1", "status": "candidate_shifts_only_pending_visual_review",
              "panel_rule": "first 12 selected Google quartets by lexicographic quartet ID; both explicit graph-roster repeat places",
              "method": {"image_size": [W, H], "resampling": "full-frame LANCZOS only for image matching",
                         "detector": "OpenCV SIFT nfeatures=1500 contrastThreshold=0.03",
                         "match": "bidirectional Lowe ratio 0.75",
                         "matching_mask": "y in [0.16H,0.84H); retained full panorama pixels unchanged",
                         "shift": "2D circular-horizontal/linear-vertical translation histogram bins 4px; top8 candidate bins; inlier tolerance |dx|<=10px, |dy|<=12px",
                         "candidate_rule": ">=12 inliers, >=3/8 source horizontal bins, >=2/4 source vertical bins, best support >=1.5x strongest nonlocal peak; candidate still needs visual review",
                         "shift_sign": "target_relative_shift_px means target feature x minus source feature x; roll target by negative shift to align horizontally",
                         "limitations": "same-place parallax, panorama stitch differences, capture change, repeated texture and vertical orientation can invalidate a translation; no exact world heading or repeat-effect interpretation"},
              "bindings": {"prepared_manifest": prep_binding, "original_graphs": graph_bindings,
                           "script": bind(Path(__file__)),
                           "input_pngs": [frame[k]["file"] for k in sorted(cache)]},
              "counts": {"quartets": 12, "repeat_pairs": len(pairs),
                         "candidate_for_visual_review": sum(x["status"] == "candidate_for_visual_review" for x in observations),
                         "ambiguous": sum(x["status"] == "ambiguous" for x in observations),
                         "insufficient_or_failed": sum(x["status"] not in ("candidate_for_visual_review", "ambiguous") for x in observations),
                         "figure_bytes": total_bytes},
              "repeat_pairs": observations, "positive_controls": positive,
              "different_group_diagnostic": negative, "cpu_seconds": elapsed}
    save(OUT / "pilot.json", result)
    print(json.dumps({"output": str(OUT / "pilot.json"), "counts": result["counts"],
                      "cpu_seconds": elapsed}))


if __name__ == "__main__":
    main()
