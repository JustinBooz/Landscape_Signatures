#!/usr/bin/env python3
"""Descriptive coordinatewise evidence from observed place/acquisition rectangles.

This module does not load corpus observations, infer independent acquisitions, fit a
filter, estimate uncertainty, or assign semantic labels. Upstream code must verify
view comparability, capture independence, valid decoding and dictionary identities.
The API checks explicit corner identities and attestations; it cannot verify the
truth of an upstream attestation. Rectangle products are sparse and reductions are
bounded in the feature dimension, never atom-by-atom or frame-by-frame matrices.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tempfile
from typing import Sequence

import numpy as np
from scipy import sparse


ROOT = Path(__file__).resolve().parents[2]
DESIGN = ROOT / "v2/landscape_content_separation_design.md"
DEFAULT_CERTIFICATE = (
    ROOT / "graph_pipeline/outputs_v2_7b/landscape_content_separation_20260923/certificate.json"
)
MOMENTS = (
    "L", "C", "I", "place_energy_c", "place_energy_d",
    "capture_energy_p", "capture_energy_q",
)
VARIANCE_WARNING = (
    "L, C and I are descriptive transported contrasts, not a partition of total "
    "or native embedding variance. Nonorthogonal atom coefficients are not additive "
    "explained variance; native reconstruction requires the decoder and cross-terms."
)


@dataclass(frozen=True)
class Rectangle:
    """Corner order throughout is (pc, pd, qc, qd).

    Acquisition labels may name sequences, but independent_unit_c/d must identify
    independently verified acquisitions. Two sequences from one physical visit
    cannot be certified independent by giving their sequence labels different names.
    """

    rectangle_id: str
    place_p: str
    place_q: str
    acquisition_c: str
    acquisition_d: str
    independent_unit_c: str
    independent_unit_d: str
    geographic_block: str
    physical_frame_ids: tuple[str, str, str, str]
    corner_place_ids: tuple[str, str, str, str]
    corner_acquisition_ids: tuple[str, str, str, str]
    independence_verified: bool
    views_comparable_verified: bool


def _id(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def validate_rectangles(rectangles: Sequence[Rectangle], n: int) -> None:
    if n <= 0 or len(rectangles) != n:
        raise ValueError("All four corners and metadata for at least one rectangle are required")
    seen: set[str] = set()
    seen_physical_rectangles: set[frozenset[str]] = set()
    acquisition_units: dict[str, str] = {}
    physical_owners: dict[str, tuple[str, str, str]] = {}
    for r in rectangles:
        ids = (r.rectangle_id, r.place_p, r.place_q, r.acquisition_c, r.acquisition_d,
               r.independent_unit_c, r.independent_unit_d, r.geographic_block)
        if not all(_id(v) for v in ids):
            raise ValueError("Unknown/empty rectangle, place, acquisition or block identity")
        if r.rectangle_id in seen:
            raise ValueError("Duplicate rectangle ID")
        seen.add(r.rectangle_id)
        if r.place_p == r.place_q:
            raise ValueError("The two places must be distinct")
        if r.acquisition_c == r.acquisition_d or r.independent_unit_c == r.independent_unit_d:
            raise ValueError("The two acquisitions must have distinct actual independent units")
        if r.independence_verified is not True or r.views_comparable_verified is not True:
            raise ValueError("Verified acquisition independence and comparable views are required")
        if len(r.physical_frame_ids) != 4 or not all(_id(v) for v in r.physical_frame_ids):
            raise ValueError("Missing physical-frame corner identity")
        if len(set(r.physical_frame_ids)) != 4:
            raise ValueError("Physical duplicates within a rectangle are not independent corners")
        physical_rectangle = frozenset(r.physical_frame_ids)
        if physical_rectangle in seen_physical_rectangles:
            raise ValueError("Duplicate physical rectangle under another label/orientation")
        seen_physical_rectangles.add(physical_rectangle)
        expected_places = (r.place_p, r.place_p, r.place_q, r.place_q)
        expected_acquisitions = (r.acquisition_c, r.acquisition_d,
                                 r.acquisition_c, r.acquisition_d)
        if tuple(r.corner_place_ids) != expected_places:
            raise ValueError("Corner place IDs do not form the stated rectangle")
        if tuple(r.corner_acquisition_ids) != expected_acquisitions:
            raise ValueError("Corner acquisition IDs do not form the stated rectangle")
        for acquisition, unit in ((r.acquisition_c, r.independent_unit_c),
                                  (r.acquisition_d, r.independent_unit_d)):
            if acquisition in acquisition_units and acquisition_units[acquisition] != unit:
                raise ValueError("Inconsistent actual acquisition identity")
            acquisition_units[acquisition] = unit
        units = (r.independent_unit_c, r.independent_unit_d,
                 r.independent_unit_c, r.independent_unit_d)
        for physical, place, acquisition, unit in zip(
            r.physical_frame_ids, expected_places, expected_acquisitions, units
        ):
            owner = (place, acquisition, unit)
            if physical in physical_owners and physical_owners[physical] != owner:
                raise ValueError("A physical frame cannot belong to different corners/acquisitions")
            physical_owners[physical] = owner


def _matrix(value: object) -> sparse.csr_matrix:
    if value is None:
        raise ValueError("Missing response corner; no imputation is permitted")
    if not hasattr(value, "ndim") or value.ndim != 2:
        raise ValueError("Each response corner must be a two-dimensional matrix")
    # Cast before subtraction/products: fp16 and integer arithmetic are unsuitable.
    out = sparse.csr_matrix(value, dtype=np.float64, copy=True)
    out.sum_duplicates()
    out.eliminate_zeros()
    if not np.isfinite(out.data).all():
        raise ValueError("Nonfinite observed responses are not permitted")
    return out


def _chunk_moments(pc, pd, qc, qd, *, exchange_acquisitions, exchange_places) -> np.ndarray:
    u, v = pc - qc, pd - qd
    w, z = pc - pd, qc - qd
    interaction = u - v
    eu, ev, ew, ez = (a.multiply(a) * .5 for a in (u, v, w, z))
    # Products are exchange-invariant; energy arms must also be canonicalized so
    # swapping labels on only some rectangles cannot change a pooled correlation.
    acq = np.asarray(exchange_acquisitions, dtype=np.float64)[:, None]
    places = np.asarray(exchange_places, dtype=np.float64)[:, None]
    values = (u.multiply(v) * .5, w.multiply(z) * .5,
              interaction.multiply(interaction) * .25,
              eu.multiply(1-acq) + ev.multiply(acq),
              ev.multiply(1-acq) + eu.multiply(acq),
              ew.multiply(1-places) + ez.multiply(places),
              ez.multiply(1-places) + ew.multiply(places))
    sums = np.stack([np.asarray(a.sum(axis=0)).ravel() for a in values])
    if not np.isfinite(sums).all():
        raise ValueError("Response products overflowed or became nonfinite")
    return sums


def _correlation(cov: np.ndarray, energy_a: np.ndarray, energy_b: np.ndarray) -> np.ndarray:
    """Uncentered contrast agreement, not Pearson correlation of raw responses.

    Both energies are E[contrast**2 / 2]; cov is E[contrast_a*contrast_b / 2].
    Scaling via square roots avoids overflow of an unnecessary energy product.
    """
    result = np.full(cov.shape, np.nan)
    valid = (energy_a > 0) & (energy_b > 0)
    denom = np.sqrt(energy_a[valid]) * np.sqrt(energy_b[valid])
    result[valid] = cov[valid] / denom
    return result


def calculate(pc, pd, qc, qd, rectangles: Sequence[Rectangle], *, chunk_size: int = 256,
              allow_shared_acquisitions: bool = False) -> dict:
    """Equal rectangles/block, equal blocks/pair, equal unordered actual-unit pairs.

    Returns feature-coordinate arrays plus explicit support. Zeros in sparse rows are
    observed zero responses, not missing corners. Unknown observations must not be
    passed as zero rows. No statistical or semantic confidence follows from this API.
    All acquisitions, geographic blocks and view support are supplied upstream.
    """
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    arrays = tuple(_matrix(x) for x in (pc, pd, qc, qd))
    n, features = arrays[0].shape
    if features <= 0 or any(a.shape != (n, features) for a in arrays):
        raise ValueError("Four complete identically shaped response corners are required")
    validate_rectangles(rectangles, n)
    grouped: dict[tuple[str, str], dict[str, list[int]]] = {}
    for i, r in enumerate(rectangles):
        # Actual independence unit, not source label or collection/sequence alias.
        pair = tuple(sorted((r.independent_unit_c, r.independent_unit_d)))
        grouped.setdefault(pair, {}).setdefault(r.geographic_block, []).append(i)
    unit_degree: dict[str, int] = {}
    for pair in grouped:
        for unit in pair:
            unit_degree[unit] = unit_degree.get(unit, 0) + 1
    disjoint = max(unit_degree.values()) == 1
    if not disjoint and not allow_shared_acquisitions:
        raise ValueError("Primary acquisition pairs must be disjoint; explicitly request the all-pairs sensitivity")
    exchange_acquisitions = np.array([r.independent_unit_c > r.independent_unit_d for r in rectangles])
    exchange_places = np.array([r.place_p > r.place_q for r in rectangles])
    total = np.zeros((len(MOMENTS), features), dtype=np.float64)
    pair_support = []
    for pair, blocks in sorted(grouped.items()):
        pair_sum = np.zeros_like(total)
        block_support = []
        for block, indices in sorted(blocks.items()):
            block_sum = np.zeros_like(total)
            for start in range(0, len(indices), chunk_size):
                rows = indices[start:start + chunk_size]
                block_sum += _chunk_moments(*(a[rows] for a in arrays),
                    exchange_acquisitions=exchange_acquisitions[rows],
                    exchange_places=exchange_places[rows])
            pair_sum += block_sum / len(indices)
            block_support.append({"block": block, "rectangles": len(indices)})
        total += pair_sum / len(blocks)
        pair_support.append({"independent_units": list(pair), "blocks": block_support})
    total /= len(grouped)
    if not np.isfinite(total).all():
        raise ValueError("Aggregated moments are nonfinite")
    moments = dict(zip(MOMENTS, total))
    moments["place_contrast_energy"] = (moments["place_energy_c"] + moments["place_energy_d"]) / 2
    moments["capture_contrast_energy"] = (moments["capture_energy_p"] + moments["capture_energy_q"]) / 2
    moments["place_contrast_correlation"] = _correlation(
        moments["L"], moments["place_energy_c"], moments["place_energy_d"])
    moments["capture_contrast_correlation"] = _correlation(
        moments["C"], moments["capture_energy_p"], moments["capture_energy_q"])
    return {
        "moments": moments,
        "support": {"rectangles": n, "features": features,
                    "unordered_independent_unit_pairs": len(grouped),
                    "geographic_blocks": len({r.geographic_block for r in rectangles}),
                    "independent_units": len({u for pair in grouped for u in pair}),
                    "acquisition_pairs_disjoint": disjoint,
                    "maximum_acquisition_pair_degree": max(unit_degree.values()),
                    "pair_blocks": pair_support},
        "weighting": "equal rectangles within pair/block; equal blocks within pair; equal pairs",
        "uncertainty_certified": False,
        "semantic_accuracy_certified": False,
        "is_variance_partition": False,
        "native_explained_variance": None,
        "warning": VARIANCE_WARNING,
        "identity_scope": "Checks upstream declarations; does not establish their empirical truth",
        "energy_arm_order": "lexicographic actual acquisition IDs and place IDs within each rectangle",
    }


def variance_fractions(result: dict) -> None:
    """Explicitly refuse the scientifically invalid normalization of these moments."""
    raise ValueError(VARIANCE_WARNING)


def _rectangle(i: int, *, pair: tuple[str, str] = ("c", "d"), block: str = "b") -> Rectangle:
    p, q = f"p{i}", f"q{i}"
    c, d = pair
    return Rectangle(str(i), p, q, c, d, c, d, block,
                     tuple(f"{i}:{k}" for k in ("pc", "pd", "qc", "qd")),
                     (p, p, q, q), (c, d, c, d), True, True)


def _dense_moments(pc, pd, qc, qd) -> np.ndarray:
    u, v, w, z = pc-qc, pd-qd, pc-pd, qc-qd
    return np.stack((u*v/2, w*z/2, (u-v)**2/4, u*u/2, v*v/2, w*w/2, z*z/2))


def self_test() -> dict:
    checks = []

    def check(name, assertion, **detail):
        passed = bool(assertion)
        checks.append({"name": name, "passed": passed, **detail})
        if not passed:
            raise AssertionError(name)

    def reject(name, function):
        try:
            function()
        except ValueError as error:
            check(name, True, error=str(error))
        else:
            check(name, False)

    rng = np.random.default_rng(230923)
    n, m = 19, 11
    xs = [rng.normal(size=(n, m)) * (rng.random((n, m)) < .35) for _ in range(4)]
    meta = [_rectangle(i) for i in range(n)]
    got = calculate(*(sparse.csr_matrix(x) for x in xs), meta, chunk_size=3)
    expected = _dense_moments(*xs).mean(axis=1)
    check("sparse/dense coordinatewise oracle", np.allclose(
        np.stack([got["moments"][k] for k in MOMENTS]), expected, rtol=1e-13, atol=1e-13))
    # Multiple blocks and pairs deliberately have unequal numbers of rectangles.
    hmeta = [_rectangle(i, pair=("a", "b") if i < 15 else ("c", "d"),
                        block="x" if i < 2 or i >= 15 else "y") for i in range(n)]
    hgot = calculate(*xs, hmeta, chunk_size=2)
    dense = _dense_moments(*xs)
    hexpected = ((dense[:, :2].mean(1) + dense[:, 2:15].mean(1))/2 + dense[:, 15:].mean(1))/2
    check("equal block then equal pair weighting", np.allclose(
        np.stack([hgot["moments"][k] for k in MOMENTS]), hexpected))
    check("hierarchical estimate differs from frame weighting", not np.allclose(hexpected, expected))
    for chunk in (1, 7, 100):
        alt = calculate(*xs, hmeta, chunk_size=chunk)
        check(f"chunk invariance {chunk}", all(np.allclose(
            hgot["moments"][k], alt["moments"][k], equal_nan=True) for k in hgot["moments"]))
    offset = rng.normal(size=m) * 5
    off = calculate(*(x + offset for x in xs), meta)
    check("global coordinate offset invariance", all(np.allclose(
        got["moments"][k], off["moments"][k], equal_nan=True) for k in got["moments"]))

    # Replace metadata coherently while swapping corners; every moment is invariant.
    swap_c = [replace(r, acquisition_c=r.acquisition_d, acquisition_d=r.acquisition_c,
                      independent_unit_c=r.independent_unit_d, independent_unit_d=r.independent_unit_c,
                      physical_frame_ids=tuple(r.physical_frame_ids[i] for i in (1,0,3,2)),
                      corner_acquisition_ids=tuple(r.corner_acquisition_ids[i] for i in (1,0,3,2)))
              for r in meta]
    sc = calculate(xs[1], xs[0], xs[3], xs[2], swap_c)
    check("acquisition exchange L/C/I invariance", all(np.allclose(
        got["moments"][k], sc["moments"][k]) for k in ("L", "C", "I")))
    swap_p = [replace(r, place_p=r.place_q, place_q=r.place_p,
                      physical_frame_ids=tuple(r.physical_frame_ids[i] for i in (2,3,0,1)),
                      corner_place_ids=tuple(r.corner_place_ids[i] for i in (2,3,0,1))) for r in meta]
    sp = calculate(xs[2], xs[3], xs[0], xs[1], swap_p)
    check("place exchange L/C/I invariance", all(np.allclose(
        got["moments"][k], sp["moments"][k]) for k in ("L", "C", "I")))
    flip = np.arange(n) % 2 == 0
    partial_meta = [swap_c[i] if flip[i] else meta[i] for i in range(n)]
    partial = calculate(*(np.where(flip[:,None], xs[j], xs[i])
                          for i,j in ((0,1),(1,0),(2,3),(3,2))), partial_meta)
    check("partial acquisition exchange preserves pooled energies/correlations", all(np.allclose(
        got["moments"][k], partial["moments"][k], equal_nan=True) for k in got["moments"]))

    # Five coordinates: pure landscape, pure acquisition, mixed, constant, reversal.
    example = [np.array([v], float) for v in (
        [3, 5, 8, 7, 3], [3, 1, 4, 7, 0],
        [1, 5, 6, 7, 0], [1, 1, 2, 7, 3])]
    eg = calculate(*example, [_rectangle(0)])["moments"]
    check("pure landscape oracle", np.allclose([eg[k][0] for k in ("L", "C", "I")], [2,0,0]))
    check("pure acquisition oracle", np.allclose([eg[k][1] for k in ("L", "C", "I")], [0,8,0]))
    check("mixed atom retains both mechanisms", np.allclose([eg[k][2] for k in ("L", "C", "I")], [2,8,0]))
    check("constant response is not identified", np.allclose([eg[k][3] for k in ("L", "C", "I")], 0)
          and np.isnan(eg["place_contrast_correlation"][3]) and np.isnan(eg["capture_contrast_correlation"][3]))
    check("signed reversal is not clamped", np.allclose([eg[k][4] for k in ("L", "C", "I")], [-4.5,-4.5,9]))
    check("zero-contrast correlation is undefined", np.isnan(eg["capture_contrast_correlation"][0])
          and np.isnan(eg["place_contrast_correlation"][1]))
    source = calculate(*example, [_rectangle(0, pair=("mapillary_drive_a", "mapillary_drive_b"))])
    check("source-specific landscape has no cross-provider veto", source["moments"]["L"][0] == 2)
    # The same atom can carry two different mechanisms in different observations.
    mixed_instances = [np.array([[a], [b]], float) for a, b in ((3,5),(3,1),(1,5),(1,1))]
    mi = calculate(*mixed_instances, [_rectangle(0), _rectangle(1)])["moments"]
    check("per-instance mixture is retained", mi["L"][0] == 1 and mi["C"][0] == 4)
    check("algebraic energy identity", np.allclose(eg["place_contrast_energy"] - eg["L"], eg["I"])
          and np.allclose(eg["capture_contrast_energy"] - eg["C"], eg["I"]))

    rect = _rectangle(0)
    reject("missing response corner rejects rather than imputes", lambda: calculate(None, *example[1:], [rect]))
    reject("missing metadata corner rejects", lambda: calculate(*example, [replace(rect, physical_frame_ids=("a","b","c"))]))
    reject("same actual capture rejects sequence aliases", lambda: calculate(*example, [replace(rect, independent_unit_d="c")]))
    reject("same physical frame rejects", lambda: calculate(*example, [replace(rect, physical_frame_ids=("a","b","a","d"))]))
    reject("duplicate physical rectangle rejects relabeling", lambda: calculate(
        *(np.repeat(x, 2, axis=0) for x in example), [rect, replace(rect, rectangle_id="other")]))
    reject("unverified independence rejects", lambda: calculate(*example, [replace(rect, independence_verified=False)]))
    reject("unverified view comparability rejects", lambda: calculate(*example, [replace(rect, views_comparable_verified=False)]))
    reject("corner identity mismatch rejects", lambda: calculate(*example, [replace(rect, corner_place_ids=("p0","q0","q0","q0"))]))
    reject("nonfinite responses reject", lambda: calculate(np.full_like(example[0], np.nan), *example[1:], [rect]))
    reject("infinite responses reject", lambda: calculate(np.full_like(example[0], np.inf), *example[1:], [rect]))
    reject("no crossing is unsupported", lambda: calculate(*(np.zeros((0,1)) for _ in range(4)), []))
    overlapping = [_rectangle(0, pair=("a","b")), _rectangle(1, pair=("a","c"))]
    reject("shared acquisition requires explicit sensitivity", lambda: calculate(
        *(np.repeat(x, 2, axis=0) for x in example), overlapping))
    overlap = calculate(*(np.repeat(x, 2, axis=0) for x in example), overlapping,
                        allow_shared_acquisitions=True)
    check("shared acquisition concentration is explicit", not overlap["support"]["acquisition_pairs_disjoint"]
          and overlap["support"]["maximum_acquisition_pair_degree"] == 2)
    reject("variance fraction request refused", lambda: variance_fractions(got))
    check("nonorthogonal variance limitation exported", not got["is_variance_partition"]
          and got["native_explained_variance"] is None and "cross-terms" in got["warning"])
    check("no uncertainty or semantic certification", not got["uncertainty_certified"]
          and not got["semantic_accuracy_certified"])

    # Monte Carlo interpretation oracle only, not a confidence-interval validation.
    draws = 120_000
    lp, lq = rng.normal(0, np.sqrt(2), (2, draws))
    cc, cd = rng.normal(0, np.sqrt(3), (2, draws))
    errors = rng.normal(0, np.sqrt(.5), (4, draws))
    sim = [v[:, None] for v in (lp+cc+errors[0], lp+cd+errors[1],
                               lq+cc+errors[2], lq+cd+errors[3])]
    simeta = [_rectangle(i) for i in range(draws)]
    simout = calculate(*sim, simeta, chunk_size=4096)["moments"]
    simvals = [float(simout[k][0]) for k in ("L", "C", "I")]
    check("independent additive noise oracle 2/3/0.5", np.allclose(simvals, [2,3,.5], atol=.055, rtol=0), observed=simvals)
    # A correlated error that travels with place is algebraically inseparable from L.
    correlated = [v[:, None] for v in (errors[0], errors[0], errors[2], errors[2])]
    corr = calculate(*correlated, simeta, chunk_size=4096)["moments"]
    check("correlated errors can mimic place transport", corr["L"][0] > .45
          and abs(corr["C"][0]) < 1e-12 and abs(corr["I"][0]) < 1e-12,
          observed_L=float(corr["L"][0]), interpretation="Calculator does not certify independence assumptions")
    return {"passed": True, "checks": checks, "checks_passed": len(checks),
            "scope": "Synthetic exact-calculator certification only; no empirical observations fitted",
            "uncertainty_certified": False, "semantic_accuracy_certified": False,
            "warning": VARIANCE_WARNING}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", required=True)
    parser.add_argument("--certificate", type=Path, default=DEFAULT_CERTIFICATE)
    args = parser.parse_args()
    script_hash, design_hash = _sha(Path(__file__)), _sha(DESIGN)
    result = self_test()
    if script_hash != _sha(Path(__file__)) or design_hash != _sha(DESIGN):
        raise RuntimeError("Calculator/design changed during certification; rerun against frozen inputs")
    result.update(script=str(Path(__file__).resolve()), script_sha256=script_hash,
                  design=str(DESIGN), design_sha256=design_hash,
                  timestamp_utc=datetime.now(timezone.utc).isoformat())
    args.certificate.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=args.certificate.parent,
                                     prefix="certificate.", suffix=".tmp", delete=False) as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
        temporary = Path(handle.name)
    temporary.replace(args.certificate)
    print(json.dumps({"passed": result["passed"], "checks_passed": result["checks_passed"],
                      "certificate": str(args.certificate), "uncertainty_certified": False}))


if __name__ == "__main__":
    main()
