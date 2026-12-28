"""Frozen, finite E4 conditional development calculation.

The numerical core accepts endpoint means only. Actual score decoding is gated by
an explicit, exact-bound admission; --benchmark-generated never opens them.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import resource
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts.landscape_qualification.national.hq import FrozenHQTransform, TransformBinding

R_VALUES = (0.01, 0.1, 1.0, 10.0, 100.0)
ROSTER_SHA = "48403adf124c75e731ba2fb64519f037b09ad87c50f3171e0ebe8263ae9965a5"
PRIOR_RAW_Q_SHA = "eadd1896e8094ade67532ace42bd196ba548b249170edfc31d5387997913c278"
PRIOR_RAW_Q_PATH = Path("/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/"
                        "national_temporal_metadata_20261228/actual_repeat_v1/run/result.json")
PROTOCOL = Path(__file__).resolve().parents[3] / "v2/e4_conditional_development_20261228.md"


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_stat(path: str | Path) -> tuple[int, int, int, int]:
    s = Path(path).stat()
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)


def selected_roster(roster: dict) -> list[dict]:
    supported = {(r["type"], r["before_month"], r["after_month"])
                 for r in roster["strata"] if r["descriptive_support"]}
    rows = [r for r in roster["selected"]
            if (r["stl_type"], r["before_month"], r["after_month"]) in supported]
    if len(rows) != 54 or len(supported) != 13 or len({r["pair_id"] for r in rows}) != 54:
        raise ValueError("Frozen supported 54-place/13-stratum roster mismatch")
    if any(len(r["block_10km"]) != 2 for r in rows):
        raise ValueError("Missing common endpoint block")
    for row in rows:
        frozen=tuple(row["block_10km"])
        for visit in ("before","after"):
            actual=(math.floor(row[f"{visit}_e"]/10000),math.floor(row[f"{visit}_n"]/10000))
            if actual!=frozen:
                raise ValueError("Both visits must share the frozen earlier-camera 10 km block")
    return rows


def pair_plan(rows: list[dict]) -> tuple[list[dict], dict[tuple, list[int]]]:
    """Exact full pair roster; each training set excludes both visits in held blocks."""
    if len(rows) != 54 or len({r["pair_id"] for r in rows}) != 54:
        raise ValueError("Expected 54 unique places")
    groups: dict[tuple, list[int]] = defaultdict(list)
    for i, row in enumerate(rows):
        groups[(row["stl_type"], row["before_month"], row["after_month"])].append(i)
        if row["before_year"] != 2021 or row["after_year"] != 2026:
            raise ValueError("Unexpected acquisition years")
    if len(groups) != 13:
        raise ValueError("Expected 13 strata")
    pairs = []
    blocks = [tuple(r["block_10km"]) for r in rows]
    for stratum, members in sorted(groups.items()):
        n = len(members)
        if n < 2:
            raise ValueError("Singleton supported stratum")
        weight = 2 / (54 * (n - 1))
        for j, a in enumerate(members):
            for b in members[j + 1:]:
                held = tuple(sorted({blocks[a], blocks[b]}))
                train = tuple(k for k, block in enumerate(blocks) if block not in held)
                if a in train or b in train:
                    raise AssertionError("Block exclusion failed")
                pairs.append({"a": a, "b": b, "stratum": stratum,
                              "held_blocks": held, "train": train, "weight": weight})
    training = {p["train"]: list(p["held_blocks"]) for p in pairs}
    if len(pairs) != 122 or len(training) != 53 or not np.isclose(sum(p["weight"] for p in pairs), 1, atol=1e-14):
        raise ValueError("Full pair/weight/training-set closure failed")
    if min(map(len, training)) < 46 or max(map(len, training)) > 52:
        raise ValueError("Training-place support outside frozen range")
    return pairs, training


def acquisition(row: dict, visit: str) -> int:
    key = (row[f"{visit}_year"], row[f"{visit}_month"])
    try:
        return ((2021, 8), (2021, 9), (2026, 6), (2026, 7)).index(key)
    except ValueError as exc:
        raise ValueError(f"Unregistered acquisition category: {key}") from exc


def prepare_fit(h_train: np.ndarray, q_train: np.ndarray, categories: np.ndarray) -> dict:
    """Training-only Z projection and one small-Gram factorization for all five r."""
    h = np.asarray(h_train, dtype=np.float64)
    q = np.asarray(q_train, dtype=np.float64)
    cat = np.asarray(categories)
    if h.ndim != 2 or q.ndim != 2 or h.shape[0] != q.shape[0] or h.shape[0] != len(cat):
        raise ValueError("Training matrix shapes mismatch")
    if len(h) < 2 or not np.isfinite(h).all() or not np.isfinite(q).all() or np.any((cat < 0) | (cat > 3)):
        raise ValueError("Invalid training endpoints/categories")
    z = np.eye(4, dtype=np.float64)[cat]
    uz, singular, _ = np.linalg.svd(z, full_matrices=False)
    ztol = np.finfo(np.float64).eps * max(z.shape) * singular[0]
    zrank = int(np.count_nonzero(singular > ztol))
    if zrank == 0:
        raise ValueError("Zero acquisition rank")
    uz = uz[:, :zrank]
    h0 = h - uz @ (uz.T @ h)
    q0 = q - uz @ (uz.T @ q)
    residual_h_norm = float(np.linalg.norm(h0, ord="fro"))
    h_input_norm = float(np.linalg.norm(h, ord="fro"))
    h_roundoff_bound = float(64 * np.finfo(np.float64).eps * max(h.shape[0], h.shape[1], z.shape[1]) * h_input_norm)
    if not np.isfinite(residual_h_norm) or not np.isfinite(h_roundoff_bound) or residual_h_norm <= h_roundoff_bound:
        raise ValueError("Numerically zero residual H scale after acquisition projection")
    gram = h0 @ h0.T
    gram = (gram + gram.T) / 2
    eigen, u = np.linalg.eigh(gram)
    largest = max(0.0, float(eigen[-1]))
    etol = np.finfo(np.float64).eps * max(h0.shape) * largest
    if eigen[0] < -etol:
        raise ValueError("Materially negative Gram eigenvalue")
    eigen = np.maximum(eigen, 0)
    scale = float(np.trace(gram) / len(h))
    if not np.isfinite(scale) or scale <= 0 or largest <= 0:
        raise ValueError("Zero/nonfinite residual H scale")
    # The Gram cutoff is expressed in squared singular-value units.
    rank = int(np.count_nonzero(eigen > etol))
    return {"h0": h0, "q0": q0, "u": u, "eigen": eigen,
            "u_t_q0": u.T @ q0, "scale": scale, "rank": rank,
            "gram_eigen_cutoff": etol, "z_rank": zrank, "z_svd_cutoff": ztol,
            "residual_h_frobenius_norm": residual_h_norm,
            "residual_h_roundoff_bound": h_roundoff_bound,
            "acquisition_counts": np.bincount(cat.astype(int), minlength=4).tolist()}


def fit_at_r(prepared: dict, r: float) -> dict:
    if r not in R_VALUES:
        raise ValueError("Only the five registered penalties are allowed")
    alpha = float(r * prepared["scale"])
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("Invalid ridge penalty")
    eigen = prepared["eigen"]
    # Zero numerical eigenvalues get zero dual coefficient: the minimum-norm
    # primal solution is invariant to their arbitrary null-space eigenvectors.
    keep = eigen > prepared["gram_eigen_cutoff"]
    inv = np.zeros_like(eigen)
    inv[keep] = 1 / (eigen[keep] + alpha)
    dual = prepared["u"] @ (inv[:, None] * prepared["u_t_q0"])
    edf = float(np.sum(eigen[keep] / (eigen[keep] + alpha)))
    return {"dual": dual, "alpha": alpha, "r": r, "edf_slope": edf,
            "edf_total": prepared["z_rank"] + edf, "h_rank": prepared["rank"]}


def _pair_metrics(dqa: np.ndarray, dqb: np.ndarray, pa: np.ndarray, pb: np.ndarray) -> dict:
    ra, rb = dqa - pa, dqb - pb
    dot = lambda x, y: float(np.dot(x, y))
    raw_a, raw_b = dot(dqa, dqa), dot(dqb, dqb)
    res_a, res_b = dot(ra, ra), dot(rb, rb)
    metrics = {"raw_C": dot(dqa, dqb), "raw_D": (raw_a + raw_b) / 2,
               "residual_C": dot(ra, rb), "residual_D": (res_a + res_b) / 2,
               "prediction_C": dot(pa, pb), "raw_prediction_AB": dot(dqa, pb),
               "prediction_raw_AB": dot(pa, dqb),
               "raw_sq_before": raw_a, "raw_sq_after": raw_b,
               "residual_sq_before": res_a, "residual_sq_after": res_b,
               "prediction_sq_before": dot(pa, pa), "prediction_sq_after": dot(pb, pb),
               "raw_prediction_sq_before": dot(dqa, pa),
               "raw_prediction_sq_after": dot(dqb, pb)}
    if not np.isclose(metrics["residual_C"], metrics["raw_C"] - metrics["raw_prediction_AB"]
                      - metrics["prediction_raw_AB"] + metrics["prediction_C"], rtol=1e-9, atol=1e-9):
        raise ArithmeticError("Cross-term closure failed")
    for v in ("before", "after"):
        if not np.isclose(metrics[f"residual_sq_{v}"], metrics[f"raw_sq_{v}"]
                          - 2 * metrics[f"raw_prediction_sq_{v}"] + metrics[f"prediction_sq_{v}"],
                          rtol=1e-9, atol=1e-9):
            raise ArithmeticError("Squared-difference closure failed")
    return metrics


METRIC_KEYS = ("raw_C", "raw_D", "residual_C", "residual_D", "prediction_C",
               "raw_prediction_AB", "prediction_raw_AB", "raw_sq_before", "raw_sq_after",
               "residual_sq_before", "residual_sq_after", "prediction_sq_before",
               "prediction_sq_after", "raw_prediction_sq_before", "raw_prediction_sq_after")


def _pool(pairs: list[dict]) -> dict:
    # Within each stratum, normalized weights recover the original place-weighted
    # contrast; pooled weights across all strata sum to one.
    mass = sum(p["weight"] for p in pairs)
    values = {key: sum(p["weight"] * p[key] for p in pairs) / mass for key in METRIC_KEYS}
    rd = values["residual_D"]
    qd = values["raw_D"]
    values.update({"weight_mass": mass, "pairs": len(pairs),
                   "raw_C_over_D": values["raw_C"] / qd if qd > 0 else None,
                   "residual_C_over_D": values["residual_C"] / rd if rd > 0 else None,
                   "residual_C_over_raw_D": values["residual_C"] / qd if qd > 0 else None,
                   "before_residual_over_raw_squared": values["residual_sq_before"] / values["raw_sq_before"] if values["raw_sq_before"] > 0 else None,
                   "after_residual_over_raw_squared": values["residual_sq_after"] / values["raw_sq_after"] if values["raw_sq_after"] > 0 else None})
    return values


def raw_q_moments(rows: list[dict], q_before: np.ndarray, q_after: np.ndarray) -> dict:
    """Pair-weighted B=0 moments, independent of H and any fit."""
    qb,qa=np.asarray(q_before,dtype=np.float64),np.asarray(q_after,dtype=np.float64)
    if qb.shape!=(54,64) or qa.shape!=(54,64) or not np.isfinite(qb).all() or not np.isfinite(qa).all():
        raise ValueError("Full finite Q64 endpoint means required for raw gate")
    pairs,_=pair_plan(rows)
    allrows=[];by_stratum=defaultdict(list)
    zero=np.zeros(64,dtype=np.float64)
    for p in pairs:
        a,b=p["a"],p["b"]
        m=_pair_metrics(qb[a]-qb[b],qa[a]-qa[b],zero,zero)
        m["weight"]=p["weight"]
        allrows.append(m);by_stratum[p["stratum"]].append(m)
    return {"pooled":_pool(allrows),"strata":{k:_pool(v) for k,v in by_stratum.items()}}


def assert_prior_raw_q(rows: list[dict], q_before: np.ndarray, q_after: np.ndarray,
                       prior_result: dict) -> dict:
    """Refuse any selected-score/raw-Q disagreement before conditional fitting."""
    actual=raw_q_moments(rows,q_before,q_after)
    prior=prior_result["results"]["Q"]
    if prior_result["places"]!=54 or prior_result["endpoints"]!=108 or prior_result["strata"]!=13:
        raise ValueError("Prior raw-Q population mismatch")
    checks=[]
    def compare(label,got,want):
        if got is None or want is None:
            if got is not want: raise ValueError(f"Prior raw-Q {label} unsupported-ratio mismatch")
        elif not np.isfinite([got,want]).all() or not np.isclose(got,want,rtol=1e-10,atol=1e-9):
            raise ValueError(f"Prior raw-Q {label} mismatch: {got} versus {want}")
        checks.append(label)
    pp=prior["pooled"];now=actual["pooled"]
    for old,new in (("contrast","raw_C"),("normalizer","raw_D"),("alignment","raw_C_over_D")):
        compare("pooled."+old,now[new],pp[old])
    old_strata={tuple(s["stratum"]):s for s in prior["strata"]}
    if set(old_strata)!=set(actual["strata"]) or len(old_strata)!=13:
        raise ValueError("Prior raw-Q strata mismatch")
    pooled_visit={"before":0.0,"after":0.0};weighted_old={"before":0.0,"after":0.0}
    for key,now in actual["strata"].items():
        old=old_strata[key]
        if old["places"]!=round(54*now["weight_mass"]):
            raise ValueError("Prior raw-Q stratum place count mismatch")
        for oldkey,newkey in (("contrast","raw_C"),("normalizer","raw_D"),
                              ("alignment","raw_C_over_D"),
                              ("visit_a_squared_contrast","raw_sq_before"),
                              ("visit_b_squared_contrast","raw_sq_after")):
            compare(f"stratum.{key}.{oldkey}",now[newkey],old[oldkey])
        for visit,oldkey,newkey in (("before","visit_a_squared_contrast","raw_sq_before"),
                                     ("after","visit_b_squared_contrast","raw_sq_after")):
            pooled_visit[visit]+=now["weight_mass"]*now[newkey]
            weighted_old[visit]+=old["places"]/54*old[oldkey]
    for visit in ("before","after"):
        compare("pooled.visit_squared."+visit,pooled_visit[visit],weighted_old[visit])
    return {"status":"matched","checks":checks,"rtol":1e-10,"atol":1e-9,
            "raw_Q":actual["pooled"]}


def evaluate(rows: list[dict], h_before: np.ndarray, h_after: np.ndarray,
             q_before: np.ndarray, q_after: np.ndarray) -> dict:
    pairs, training = pair_plan(rows)
    hb, ha, qb, qa = [np.asarray(x, dtype=np.float64) for x in (h_before, h_after, q_before, q_after)]
    if hb.shape != ha.shape or qb.shape != qa.shape or hb.shape[0] != 54 or qb.shape[0] != 54:
        raise ValueError("Endpoint arrays must match 54 places")
    if hb.shape[1] != 2048 or qb.shape[1] != 64 or any(not np.isfinite(x).all() for x in (hb, ha, qb, qa)):
        raise ValueError("Full finite H2048/Q64 endpoint means required")
    allpairs: dict[float, list[dict]] = {r: [] for r in R_VALUES}
    fit_records = []
    unsupported = []
    for train, held in training.items():
        ix = np.array(train, dtype=int)
        categories = np.array([acquisition(rows[i], "before") for i in ix] +
                              [acquisition(rows[i], "after") for i in ix])
        htr = np.concatenate((hb[ix], ha[ix]), axis=0)
        qtr = np.concatenate((qb[ix], qa[ix]), axis=0)
        affected = [p for p in pairs if p["train"] == train]
        try:
            prep = prepare_fit(htr, qtr, categories)
        except (ValueError, np.linalg.LinAlgError) as exc:
            for r in R_VALUES:
                fit_records.append({"r":r,"held_blocks":[list(b) for b in held],
                                    "train_places":len(train),"train_endpoints":len(htr),
                                    "status":"unsupported","reason":str(exc),
                                    "comparison_count":len(affected)})
                unsupported.extend({"r":r,"pair_ids":[rows[p["a"]]["pair_id"],rows[p["b"]]["pair_id"]],
                                    "held_blocks":[list(b) for b in held],"reason":str(exc)} for p in affected)
            continue
        for r in R_VALUES:
            try:
                fit = fit_at_r(prep, r)
            except (ValueError, np.linalg.LinAlgError) as exc:
                fit_records.append({"r":r,"held_blocks":[list(b) for b in held],
                                    "train_places":len(train),"train_endpoints":len(htr),
                                    "status":"unsupported","reason":str(exc),
                                    "comparison_count":len(affected)})
                unsupported.extend({"r":r,"pair_ids":[rows[p["a"]]["pair_id"],rows[p["b"]]["pair_id"]],
                                    "held_blocks":[list(b) for b in held],"reason":str(exc)} for p in affected)
                continue
            fit_records.append({"r": r, "held_blocks": [list(b) for b in held],
                                "train_places": len(train), "train_endpoints": len(htr),
                                "acquisition_counts": prep["acquisition_counts"],
                                "z_rank": prep["z_rank"], "z_svd_cutoff": prep["z_svd_cutoff"],
                                "h_rank": prep["rank"], "gram_eigen_cutoff": prep["gram_eigen_cutoff"],
                                "residual_h_frobenius_norm":prep["residual_h_frobenius_norm"],
                                "residual_h_roundoff_bound":prep["residual_h_roundoff_bound"],
                                "alpha": fit["alpha"], "edf_slope": fit["edf_slope"],
                                "edf_total": fit["edf_total"], "comparison_count": len(affected)})
            for p in affected:
                a, b = p["a"], p["b"]
                dh0, dh1 = hb[a] - hb[b], ha[a] - ha[b]
                dq0, dq1 = qb[a] - qb[b], qa[a] - qa[b]
                pa = (dh0 @ prep["h0"].T) @ fit["dual"]
                pb = (dh1 @ prep["h0"].T) @ fit["dual"]
                m = _pair_metrics(dq0, dq1, pa, pb)
                m.update({"pair_ids": [rows[a]["pair_id"], rows[b]["pair_id"]],
                          "stratum": list(p["stratum"]), "held_blocks": [list(b) for b in p["held_blocks"]],
                          "weight": p["weight"], "r": r, "fit_train_places": len(train)})
                allpairs[r].append(m)
    if len(fit_records) != 265 or any(len(allpairs[r])+sum(x["r"]==r for x in unsupported)!=122 for r in R_VALUES):
        raise AssertionError("Complete fit/pair-or-unsupported closure failed")
    curves = []
    for r in R_VALUES:
        pp = sorted(allpairs[r], key=lambda x: tuple(x["pair_ids"]))
        strata = defaultdict(list)
        for p in pp:
            strata[tuple(p["stratum"])].append(p)
        ff = [f for f in fit_records if f["r"] == r]
        good = [f for f in ff if f.get("status") != "unsupported"]
        complete = len(pp)==122
        curves.append({"r": r, "pooled": _pool(pp) if complete else None,
                       "strata": [{"stratum": list(k), **_pool(v)} for k, v in sorted(strata.items())
                                  if len(v)==sum(p["stratum"]==k for p in pairs)],
                       "fit_summary": {"fits_attempted": len(ff), "fits": len(good),
                                       "train_places_range": [min(f["train_places"] for f in good), max(f["train_places"] for f in good)] if good else None,
                                       "z_rank_range": [min(f["z_rank"] for f in good), max(f["z_rank"] for f in good)] if good else None,
                                       "h_rank_range": [min(f["h_rank"] for f in good), max(f["h_rank"] for f in good)] if good else None,
                                       "edf_total_range": [min(f["edf_total"] for f in good), max(f["edf_total"] for f in good)] if good else None},
                       "pairs": pp})
    if not unsupported:
        first = curves[0]["pooled"]
        if any(not np.isclose(c["pooled"]["raw_C"], first["raw_C"], rtol=1e-12, atol=1e-12) or
               not np.isclose(c["pooled"]["raw_D"], first["raw_D"], rtol=1e-12, atol=1e-12)
               for c in curves):
            raise AssertionError("Raw Q contrast changed across penalties")
    return {"status": "unsupported" if unsupported else "generated_or_development_conditional", "places": 54,
            "endpoints": 108, "views": 432, "strata": 13, "pairs_per_r": 122,
            "training_sets": 53, "fits": 265, "r_grid": list(R_VALUES),
            "pair_weight_sum": sum(p["weight"] for p in pairs),
            "unsupported_pairs": unsupported, "fit_records": fit_records, "curves": curves,
            "limitations": ["Exploratory development cohort; earlier raw contrast already inspected.",
                            "Different held-block sets use different predictors; each pair uses one common predictor.",
                            "No independent-campaign, nonlinear, causal, or national inference."]}


def generated_profiles(rows: list[dict], seed: int = 20261228) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(seed)
    h_place = rng.standard_normal((54, 2048))
    hb = h_place + 0.3 * rng.standard_normal((54, 2048))
    ha = h_place + 0.3 * rng.standard_normal((54, 2048))
    beta = rng.standard_normal((2048, 64)) / np.sqrt(2048)
    qb = hb @ beta + 0.5 * rng.standard_normal((54, 64))
    qa = ha @ beta + 0.5 * rng.standard_normal((54, 64))
    for i, row in enumerate(rows):
        qb[i] += 2 * acquisition(row, "before")
        qa[i] += 2 * acquisition(row, "after")
    return hb, ha, qb, qa


def endpoint_means_npz(rows: list[dict], hb: np.ndarray, ha: np.ndarray,
                       qb: np.ndarray, qa: np.ndarray) -> bytes:
    """Exact, deterministic selected-row replay payload (no score decoding)."""
    if len(rows)!=54 or any(np.asarray(x).dtype!=np.float64 for x in (hb,ha,qb,qa)):
        raise ValueError("Replay requires 54 exact FP64 endpoint means")
    if hb.shape!=ha.shape or hb.shape!=(54,2048) or qb.shape!=qa.shape or qb.shape!=(54,64):
        raise ValueError("Replay endpoint shape mismatch")
    ids=[r["pair_id"] for r in rows]
    if len(set(ids))!=54 or any(not isinstance(x,str) or not x for x in ids):
        raise ValueError("Replay requires 54 distinct, nonempty exact pair IDs")
    buf=io.BytesIO()
    np.savez(buf,pair_ids=np.asarray(ids,dtype=np.str_),
             h_before=hb,q_before=qb,h_after=ha,q_after=qa)
    return buf.getvalue()


def run_generated(roster_path: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    if sha256(roster_path) != ROSTER_SHA:
        raise ValueError("Frozen roster SHA mismatch")
    rows = selected_roster(json.loads(roster_path.read_text()))
    t = time.monotonic()
    result = evaluate(rows, *generated_profiles(rows))
    result["status"] = "generated_full_size_benchmark_only" if not result["unsupported_pairs"] else "generated_unsupported"
    result["numerical_wall_seconds"] = time.monotonic() - t
    result["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    output.mkdir(parents=True)
    payload = json.dumps(result, separators=(",", ":"), allow_nan=False).encode()
    if len(payload) > 16 * 2**20:
        raise ValueError("Generated output cap")
    (output / "result.json").write_bytes(payload)
    print(json.dumps({"fits": result["fits"], "pairs_per_r": result["pairs_per_r"],
                      "numerical_wall_seconds": result["numerical_wall_seconds"],
                      "output_bytes": len(payload)}))


def run_actual(admission_path: Path, output: Path) -> None:
    """Decode only admitted cached endpoint scores; no original image/feature reads."""
    if output.exists():
        raise FileExistsError(output)
    if any(os.environ.get(key)!="1" for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS")):
        raise ValueError("Actual execution requires one BLAS/OpenMP thread")
    t = time.monotonic()
    cpu0 = time.process_time()
    reads = 0
    bound: dict[str, dict] = {}
    admission_bytes = admission_path.read_bytes(); reads += len(admission_bytes)
    admission = json.loads(admission_bytes)
    if admission.get("permission") != "e4_conditional_development_20261228" or admission.get("r_grid") != list(R_VALUES):
        raise ValueError("Explicit frozen E4 admission required")
    reads += Path(__file__).stat().st_size + PROTOCOL.stat().st_size
    if admission.get("script_sha256") != sha256(__file__) or admission.get("protocol_sha256") != sha256(PROTOCOL):
        raise ValueError("Code/protocol admission identity mismatch")
    reads += Path(admission["prior_admission"]).stat().st_size
    if admission.get("roster_sha256") != ROSTER_SHA or admission.get("prior_admission_sha256") != sha256(admission["prior_admission"]):
        raise ValueError("Prior protection/roster admission identity mismatch")
    if (admission.get("prior_actual_result_sha256") != PRIOR_RAW_Q_SHA or
        not admission.get("prior_actual_result") or
        Path(admission["prior_actual_result"]).resolve()!=PRIOR_RAW_Q_PATH.resolve()):
        raise ValueError("Exact prior actual raw-Q result admission required")
    prior = json.loads(Path(admission["prior_admission"]).read_text()); reads += Path(admission["prior_admission"]).stat().st_size
    if prior.get("permission") != "finite_temporal_development_20261228" or prior.get("places") != 54:
        raise ValueError("Incompatible prior admission")
    caps = admission["caps"]
    for key, ceiling in (("cpu_seconds",120),("wall_seconds",300),("rss_bytes",2*2**30),
                         ("logical_reads_bytes",512*2**20),("output_bytes",16*2**20)):
        if caps[key] > ceiling:
            raise ValueError(f"Admission {key} exceeds protocol ceiling")
    def guard() -> None:
        if time.monotonic()-t > caps["wall_seconds"] or time.process_time()-cpu0 > caps["cpu_seconds"]:
            raise RuntimeError("Admitted time cap exceeded")
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 > caps["rss_bytes"] or reads > caps["logical_reads_bytes"]:
            raise RuntimeError("Admitted RSS/read cap exceeded")
    def bind(path: str | Path, expected: str) -> None:
        nonlocal reads
        p=Path(path); before=file_stat(p); actual=sha256(p); reads+=before[2]; guard()
        if actual != expected or file_stat(p) != before:
            raise ValueError(f"Source binding mismatch: {p}")
        bound[str(p)]={"sha256":expected,"stat":before}
    def load_json(path: str | Path) -> dict:
        nonlocal reads
        p=Path(path); raw=p.read_bytes(); reads+=len(raw); guard(); return json.loads(raw)
    output.mkdir(parents=True)
    try:
        for p,h in prior["inputs"].items(): bind(p,h)
        bind(admission["prior_actual_result"],PRIOR_RAW_Q_SHA)
        prior_raw_q=load_json(admission["prior_actual_result"])
        roster=load_json(prior["roster"]); city=load_json(prior["city"]); national=load_json(prior["national"])
        reads += Path(prior["roster"]).stat().st_size; guard()
        if sha256(prior["roster"]) != ROSTER_SHA or national["exact_capture_catalog_matches"] != 0 or national["endpoint_count"] != 392:
            raise ValueError("Frozen protection closure failed")
        rows=selected_roster(roster); pair_plan(rows)
        catalog=Path(prior["national_catalog"]); ns=national["stat_before_after_catalog_hash"]["after"]
        s=catalog.stat()
        if [s.st_size,s.st_mtime_ns,s.st_ino] != [ns["size_bytes"],ns["mtime_ns"],ns["inode"]]:
            raise ValueError("National catalog identity changed")
        for p,rec in city["io"]["source_hashes_and_stats"].items(): bind(p,rec["sha256"])
        states={x["endpoint_id"]:x["state"] for x in city["per_identity_status"]}
        eids={x[f"{v}_endpoint_id"] for x in rows for v in ("before","after")}
        if len(eids)!=108 or any(states[e] not in ("no_recorded_overlap","exposed_only") for e in eids):
            raise ValueError("Endpoint protection mismatch")
        inv=load_json(prior["inventory"])["observed_image_artifacts"]
        paths={x["endpoint_id"]:x for x in inv["candidate_paths_and_stats"]}
        binding=TransformBinding(**load_json(prior["transform_receipt"])["transform_binding"])
        model=load_json(inv["endpoint_score_manifest_path"])
        if model["code_sha256"]!=prior["writer_sha256"] or model["axes_sha256"]!=binding.axes_file_sha256 or model["visual_state_sha256"]!=binding.visual_state_sha256:
            raise ValueError("Score model binding mismatch")
        bind(prior["axes"], binding.axes_file_sha256)
        # from_npz performs its own complete hash and read; meter both passes.
        transform=FrozenHQTransform.from_npz(prior["axes"],binding,max_batch_rows=4)
        reads+=2*Path(prior["axes"]).stat().st_size; guard()
        profiles={}
        for eid in sorted(eids):
            rec=paths[eid]; receipt=load_json(rec["receipt_path"])
            if receipt["endpoint_id"]!=eid or receipt["supported_views"]!=4 or receipt["heading_harmonized"] is not False or receipt["binding_sha256"]!=inv["endpoint_score_manifest_sha256"]:
                raise ValueError("Endpoint receipt mismatch")
            crop=Path(rec["feature_path"]).parent.parent/"receipts"/f"{rec['asset_key']}.json"
            bind(crop,receipt["crop_receipt_sha256"])
            crop_rec=load_json(crop)
            if crop_rec["endpoint_id"]!=eid or len(crop_rec["faces"])!=4:
                raise ValueError("Crop/view support mismatch")
            fp=Path(rec["feature_path"]); before=file_stat(fp); raw=fp.read_bytes(); reads+=len(raw); guard()
            if hashlib.sha256(raw).hexdigest()!=receipt["scores_sha256"] or receipt["scores_sha256"]!=rec["feature_sha256_recorded_not_recomputed"] or file_stat(fp)!=before:
                raise ValueError("Score source identity mismatch")
            bound[str(fp)]={"sha256":receipt["scores_sha256"],"stat":before}
            with np.load(io.BytesIO(raw),allow_pickle=False) as npz:
                z=npz["scores"]; supported=npz["supported"]
            if z.shape!=(4,2112) or z.dtype!=np.float32 or not np.isfinite(z).all() or not np.array_equal(supported,np.arange(4)):
                raise ValueError("Unexpected score payload")
            recovered=transform.recover(z,binding=binding,storage_kind="view_float32")
            profiles[eid]=(recovered.h.mean(0),recovered.q.mean(0))
        arrays=[]
        for visit in ("before","after"):
            arrays.extend([np.stack([profiles[r[f"{visit}_endpoint_id"]][j] for r in rows]) for j in (0,1)])
        raw_gate=assert_prior_raw_q(rows,arrays[1],arrays[3],prior_raw_q)
        guard()
        result=evaluate(rows, arrays[0],arrays[2],arrays[1],arrays[3]); guard()
        for p,rec in bound.items():
            if file_stat(p)!=tuple(rec["stat"]) or sha256(p)!=rec["sha256"]:
                raise ValueError("Source changed on readback")
            reads+=rec["stat"][2]; guard()
        s=catalog.stat()
        if [s.st_size,s.st_mtime_ns,s.st_ino] != [ns["size_bytes"],ns["mtime_ns"],ns["inode"]]:
            raise ValueError("National catalog changed")
        # Deterministic, uncompressed NPZ keeps exact FP64 selected endpoint means
        # for a separate SVD/contrast replay without reopening protected scores.
        profile_bytes=endpoint_means_npz(rows,arrays[0],arrays[2],arrays[1],arrays[3])
        profile_hash=hashlib.sha256(profile_bytes).hexdigest()
        profile_path=output/"selected_endpoint_means_fp64.npz"
        profile_path.write_bytes(profile_bytes)
        profile_readback=profile_path.read_bytes(); reads+=len(profile_readback); guard()
        if profile_readback != profile_bytes:
            raise RuntimeError("Selected endpoint mean readback mismatch")
        admission_hash=hashlib.sha256(admission_bytes).hexdigest()
        result.update({"status":"measured_development_only" if not result["unsupported_pairs"] else "unsupported_development",
                       "admission_sha256":admission_hash,
                       "prior_raw_q_result_sha256":PRIOR_RAW_Q_SHA,
                       "prior_raw_q_gate":raw_gate,
                       "selected_endpoint_means_fp64_sha256":profile_hash,
                       "selected_endpoint_means_fp64_bytes":len(profile_bytes),
                       "source_bindings":bound, "logical_bytes_read_account":reads,
                       "internal_cpu_seconds":time.process_time()-cpu0,
                       "internal_wall_seconds":time.monotonic()-t,
                       "peak_rss_bytes":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024})
        for _ in range(4):
            payload=json.dumps(result,separators=(",",":"),allow_nan=False).encode()
            accounted=reads+len(payload)
            if result["logical_bytes_read_account"] == accounted:
                break
            result["logical_bytes_read_account"] = accounted
        else:
            raise ArithmeticError("Output read-account length did not stabilize")
        if len(payload)+len(profile_bytes)>caps["output_bytes"]:
            raise RuntimeError("Result exceeds admitted output cap")
        (output/"result.json").write_bytes(payload)
        readback=(output/"result.json").read_bytes(); reads+=len(readback); guard()
        if readback != payload:
            raise RuntimeError("Result readback mismatch")
        if sum(p.stat().st_size for p in output.iterdir() if p.is_file())>caps["output_bytes"]:
            raise RuntimeError("Total output cap exceeded")
        guard()
        completion=(json.dumps({"result_sha256":hashlib.sha256(payload).hexdigest(),
            "selected_endpoint_means_fp64_sha256":profile_hash,
            "selected_endpoint_means_fp64_bytes":len(profile_bytes),
            "admission_sha256":admission_hash,"script_sha256":admission["script_sha256"]})+"\n").encode()
        if len(payload)+len(profile_bytes)+len(completion)>caps["output_bytes"]:
            raise RuntimeError("Completion would exceed admitted output cap")
        pending=output/"completion.json.pending"
        pending.write_bytes(completion)
        if sum(p.stat().st_size for p in output.iterdir() if p.is_file())>caps["output_bytes"]:
            raise RuntimeError("Total output cap exceeded")
        pending.replace(output/"completion.json")
    except BaseException as exc:
        (output/"failure.json").write_text(json.dumps({"error":repr(exc),"reads":reads,
            "wall_seconds":time.monotonic()-t})+"\n")
        raise


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--benchmark-generated",action="store_true")
    mode.add_argument("--admission",type=Path)
    parser.add_argument("--roster",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.benchmark_generated:
        if args.roster is None: parser.error("--roster required for generated benchmark")
        run_generated(args.roster,args.output)
    else:
        run_actual(args.admission,args.output)
