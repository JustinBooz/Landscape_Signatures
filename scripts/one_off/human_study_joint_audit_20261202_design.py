#!/usr/bin/env python3
"""Bounded descriptive audit of fixed human-study endpoints; no selection or fit.

Uses the unchanged four distance scales and the earlier joint image/place
covariance model. Panorama recipes are sensitivity calculations, not replicates.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

for _thread_variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_thread_variable] = "2"

import numpy as np

SCALES = np.array([0.09354085530227144, 0.08499442875313847,
                   0.13374402080065628, 0.11484363599692453])
BLOCKS = ["content", "configuration", "environment", "geographic_prediction"]
NUISANCE = ["intercept", "same_place", "mixed_single_temporal",
            "different_provider", "absolute_year_gap_over_10", "either_year_missing"]
RATIOS = (0.0, 0.3, 1.0)
ORIGINAL_IDS = [312384, 404345, 7586, 416675, 476698, 350834]
ORIGINAL_SCORE = 0.9921080379375191
RCOND = 1e-10
PANELS = {
    "six_singles": list(range(6)),
    "full_ten": list(range(10)),
    "latest_eight": list(range(6)) + [7, 9],
    "without_T03": list(range(6)) + [8, 9],
    "without_T04": list(range(8)),
}
NESTED = [("full_ten", "six_singles"), ("full_ten", "latest_eight"),
          ("full_ten", "without_T03"), ("full_ten", "without_T04"),
          ("latest_eight", "six_singles"),
          ("without_T03", "six_singles"), ("without_T04", "six_singles")]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(path)


def save_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def rank(matrix):
    s = np.linalg.svd(matrix, compute_uv=False)
    return int(np.sum(s > RCOND * s[0])) if len(s) and s[0] else 0


def geometry(endpoints):
    """Fixed provenance, not temporal labels inferred from the retained subset."""
    i, j = np.triu_indices(len(endpoints), 1)
    b = np.zeros((len(i), len(endpoints)))
    b[np.arange(len(i)), i] = 1
    b[np.arange(len(i)), j] = 1
    groups = [str(e["place_id"]) for e in endpoints]
    labels = sorted(set(groups))
    membership = np.zeros((len(endpoints), len(labels)))
    membership[np.arange(len(endpoints)), [labels.index(g) for g in groups]] = 1
    place = b @ membership  # A same-place pair has loading TWO, not one.
    provider = np.array([str(e.get("source_code", e.get("provider", "")))
                         for e in endpoints])
    years = np.array([float(e["year"]) if e.get("year") is not None
                      else np.nan for e in endpoints])
    years[years <= 0] = np.nan
    temporal = np.array([e["kind"] == "temporal" for e in endpoints])
    missing = ~np.isfinite(years[i]) | ~np.isfinite(years[j])
    z = np.column_stack((np.ones(len(i)), np.array(groups)[i] == np.array(groups)[j],
                         temporal[i] != temporal[j], provider[i] != provider[j],
                         np.where(missing, 0, np.abs(years[i] - years[j]) / 10), missing))
    covariance = {}
    for r in RATIOS:
        v = np.eye(len(i)) + r * (b @ b.T + place @ place.T)
        sd = np.sqrt(np.diag(v))
        covariance[r] = v / sd[:, None] / sd[None, :]
    return i, j, z, covariance


def distances(profiles, projector, environment, geographic):
    i, j = np.triu_indices(len(profiles), 1)
    configuration = profiles @ projector
    full_sq = np.square(profiles[i] - profiles[j]).sum(1)
    cfg_sq = np.square(configuration[i] - configuration[j]).sum(1)
    assert np.all(cfg_sq <= full_sq + 1e-8 * np.maximum(1, full_sq)), "Invalid configuration projection"
    raw = np.column_stack((np.sqrt(np.maximum(0, full_sq - cfg_sq)),
                           np.sqrt(cfg_sq),
                           np.sqrt(np.square(environment[i] - environment[j]).mean(1)),
                           np.linalg.norm(geographic[i] - geographic[j], axis=1)))
    return raw, raw / SCALES


def information(x, z, covariance):
    """Return total J and row-normalized H, with independent Schur verification."""
    chol = np.linalg.cholesky(covariance)
    y = np.linalg.solve(chol, x)
    q = np.linalg.solve(chol, z)
    residual = y - q @ np.linalg.lstsq(q, y, rcond=RCOND)[0]
    total = residual.T @ residual
    total = (total + total.T) / 2
    # This reproduces the frozen selection engine's independently coded formula.
    w = np.linalg.inv(covariance)
    wq = w @ z
    schur = x.T @ w @ x - x.T @ wq @ np.linalg.pinv(z.T @ wq, rcond=RCOND) @ wq.T @ x
    schur = (schur + schur.T) / 2
    error = float(np.max(np.abs(total - schur)))
    assert error <= 2e-7 * max(1.0, float(np.max(np.abs(total)))), ("Schur mismatch", error)
    return total, total / len(x), rank(q), error, rank(residual)


def matrix_metrics(matrix):
    eigenvalues, eigenvectors = np.linalg.eigh((matrix + matrix.T) / 2)
    tolerance = RCOND * max(0.0, float(eigenvalues[-1]))
    numerical_rank = int(np.sum(eigenvalues > tolerance)) if tolerance else 0
    unique = []
    for k in range(len(matrix)):
        other = [j for j in range(len(matrix)) if j != k]
        conditional = matrix[k, k] - matrix[k, other] @ np.linalg.pinv(
            matrix[np.ix_(other, other)], rcond=RCOND) @ matrix[other, k]
        unique.append(max(0.0, float(conditional)))
    return dict(eigenvalues=eigenvalues, smallest_eigenvalue=max(0.0, float(eigenvalues[0])),
                weakest_direction=eigenvectors[:, 0], numerical_rank=numerical_rank,
                rank_relative_tolerance=RCOND,
                condition_number=float(eigenvalues[-1] / eigenvalues[0])
                if numerical_rank == len(matrix) else None,
                unique_information_by_block=dict(zip(BLOCKS, unique)))


def analyze_panel(x, z, covariance, endpoint_ids):
    scenarios = []
    for ratio, c in covariance.items():
        total, normalized, nuisance_rank, error, residual_rank = information(x, z, c)
        # Intercept-only sensitivity deliberately changes nuisance adjustment;
        # it is not used for fixed-model nested information comparisons.
        j0, h0, _, error0, _ = information(x, np.ones((len(x), 1)), c)
        # Retain intercept and pair-type controls while removing only the
        # provider/year/missing-year terms, making this sensitivity interpretable.
        j_no_source_year, h_no_source_year, _, error_no_source_year, _ = information(x, z[:, :3], c)
        total_eigenvalues = np.linalg.eigvalsh(total)
        assert total_eigenvalues[0] >= -2e-10 * max(1.0, float(total_eigenvalues[-1]))
        scenarios.append(dict(ratio=ratio, nuisance_rank=nuisance_rank,
                              residual_design_rank=residual_rank,
                              total_information=total, normalized_information=normalized,
                              total_metrics=matrix_metrics(total), normalized_metrics=matrix_metrics(normalized),
                              intercept_only_total_metrics=matrix_metrics(j0),
                              intercept_only_normalized_metrics=matrix_metrics(h0),
                              without_source_year_total_metrics=matrix_metrics(j_no_source_year),
                              without_source_year_normalized_metrics=matrix_metrics(h_no_source_year),
                              independent_schur_max_error=max(error, error0, error_no_source_year)))
    nonconstant = [k for k in range(z.shape[1]) if np.ptp(z[:, k]) > 0]
    return dict(endpoint_ids=endpoint_ids, endpoint_count=len(endpoint_ids), pair_count=len(x),
                scaled_distances=x, nuisance_columns=NUISANCE, nuisance_matrix=z,
                nonconstant_nuisance_columns=[NUISANCE[k] for k in nonconstant],
                nuisance_correlations=np.corrcoef(z[:, nonconstant].T)
                if len(nonconstant) > 1 else None,
                normalized_score=min(s["normalized_metrics"]["smallest_eigenvalue"] for s in scenarios),
                total_score=min(s["total_metrics"]["smallest_eigenvalue"] for s in scenarios),
                scenarios=scenarios)


def pair_records(recipe, endpoints, raw):
    i, j = np.triu_indices(len(endpoints), 1)
    records = []
    for row, (a, b) in enumerate(zip(i, j)):
        ea, eb = endpoints[a], endpoints[b]
        rec = dict(recipe=recipe, endpoint_a=ea["endpoint_id"], endpoint_b=eb["endpoint_id"],
                   place_a=ea["place_id"], place_b=eb["place_id"],
                   same_place=ea["place_id"] == eb["place_id"],
                   geographic_km=float(np.hypot(ea["e"] - eb["e"], ea["n"] - eb["n"]) / 1000))
        rec.update({f"{name}_raw": float(raw[row, k]) for k, name in enumerate(BLOCKS)})
        rec.update({f"{name}_scaled": float(raw[row, k] / SCALES[k]) for k, name in enumerate(BLOCKS)})
        records.append(rec)
    return records


def temporal_distances(endpoints, pair_rows):
    singles = {e["endpoint_id"] for e in endpoints[:6]}
    output = {"nearest_single_by_endpoint": [], "within_temporal_pairs": []}
    single_pairs = [r for r in pair_rows if r["endpoint_a"] in singles and r["endpoint_b"] in singles]
    for endpoint in endpoints[6:]:
        eid = endpoint["endpoint_id"]
        candidates = [r for r in pair_rows if eid in (r["endpoint_a"], r["endpoint_b"])
                      and (r["endpoint_a"] in singles or r["endpoint_b"] in singles)]
        nearest = {}
        for metric in [f"{name}_raw" for name in BLOCKS] + ["geographic_km"]:
            best = min(candidates, key=lambda r: (r[metric], r["endpoint_a"], r["endpoint_b"]))
            nearest[metric] = dict(endpoint_id=best["endpoint_a"] if best["endpoint_a"] in singles
                                   else best["endpoint_b"], distance=best[metric])
        output["nearest_single_by_endpoint"].append(dict(endpoint_id=eid, nearest=nearest))
    for row in [r for r in pair_rows if r["same_place"]]:
        compare = {}
        for name in BLOCKS:
            field = name + "_raw"
            reference = np.array([r[field] for r in single_pairs])
            value = row[field]
            median = float(np.median(reference))
            midrank = float((np.sum(reference < value) + np.sum(reference <= value)) / (2 * len(reference)))
            compare[name] = dict(single_pair_min=float(reference.min()),
                                 single_pair_median=median,
                                 single_pair_max=float(reference.max()),
                                 ratio_to_single_pair_median=float(value / median) if median > 0 else None,
                                 midrank_among_15_single_pairs=midrank,
                                 midrank_percentile_among_15_single_pairs=100 * midrank,
                                 scope="Descriptive comparison to the 15 selected single-site pairs, not a national percentile or inferential test.")
        output["within_temporal_pairs"].append(dict(distances=row, descriptive_single_pair_comparison=compare))
    return output


def analyze_recipe(name, profiles, projector, environment, geographic, endpoints):
    raw, x = distances(profiles, projector, environment, geographic)
    i, j, z, covariance = geometry(endpoints)
    panels, selectors = {}, {}
    for panel_name, indices in PANELS.items():
        selected = np.isin(i, indices) & np.isin(j, indices)
        rows = np.flatnonzero(selected)
        selectors[panel_name] = rows
        # Always inherit the same full-model principal covariance and nuisance rows.
        panel_cov = {r: c[np.ix_(rows, rows)] for r, c in covariance.items()}
        panels[panel_name] = analyze_panel(x[rows], z[rows], panel_cov,
                                           [endpoints[k]["endpoint_id"] for k in indices])
        _, _, independent_z, independent_cov = geometry([endpoints[k] for k in indices])
        np.testing.assert_array_equal(independent_z, z[rows])
        for r in RATIOS:
            np.testing.assert_allclose(independent_cov[r], panel_cov[r], atol=1e-14, rtol=0)
    comparisons = []
    for larger, smaller in NESTED:
        assert set(selectors[smaller]).issubset(set(selectors[larger]))
        for k, r in enumerate(RATIOS):
            a, b = panels[larger]["scenarios"][k], panels[smaller]["scenarios"][k]
            delta = a["total_information"] - b["total_information"]
            delta = (delta + delta.T) / 2
            eig = np.linalg.eigvalsh(delta)
            tolerance = 2e-7 * max(1.0, float(np.linalg.norm(a["total_information"], 2)))
            assert eig[0] >= -tolerance, ("Nested total information decreased", name, larger, smaller, r, eig)
            unique_gains = {block: a["total_metrics"]["unique_information_by_block"][block]
                            - b["total_metrics"]["unique_information_by_block"][block] for block in BLOCKS}
            assert min(unique_gains.values()) >= -tolerance, ("Nested unique information decreased", unique_gains)
            assert a["total_metrics"]["smallest_eigenvalue"] >= b["total_metrics"]["smallest_eigenvalue"] - tolerance
            comparisons.append(dict(larger=larger, smaller=smaller, ratio=r,
                                    total_information_increment=delta, increment_eigenvalues=eig,
                                    unique_total_information_increment=unique_gains,
                                    positive_semidefinite_within_tolerance=True, tolerance=tolerance,
                                    normalized_score_change=a["normalized_metrics"]["smallest_eigenvalue"]
                                    - b["normalized_metrics"]["smallest_eigenvalue"],
                                    total_score_change=a["total_metrics"]["smallest_eigenvalue"]
                                    - b["total_metrics"]["smallest_eigenvalue"]))
    pairs = pair_records(name, endpoints, raw)
    return dict(panels=panels, nested_comparisons=comparisons,
                temporal_distances=temporal_distances(endpoints, pairs)), pairs


def fixture_endpoints():
    return [dict(endpoint_id=f"s{k}", place_id=f"s{k}", kind="single", source_code=3,
                 year=2021 + k % 3, e=2600000 + 20000*k, n=1200000 + 3000*k) for k in range(6)] + [
        dict(endpoint_id=f"T{pair}_{phase}", place_id=f"T{pair}", kind="temporal",
             source_code=0 if phase == "before" else 3,
             year=2013 if phase == "before" else 2021 + pair,
             e=2500000 + 200000*pair, n=1100000 + (phase == "after"))
        for pair in range(2) for phase in ("before", "after")]


def self_test():
    rng = np.random.default_rng(20261202)
    endpoints = fixture_endpoints()
    i, j, z, covariance = geometry(endpoints)
    assert len(i) == 45 and np.sum(z[:, 1]) == 2
    for c in covariance.values():
        np.testing.assert_allclose(np.diag(c), 1)
        assert np.linalg.eigvalsh(c)[0] > 0
    np.testing.assert_array_equal(covariance[0.0], np.eye(45))
    six = geometry(endpoints[:6])
    b = np.zeros((15, 6)); b[np.arange(15), six[0]] = 1; b[np.arange(15), six[1]] = 1
    for r in RATIOS:
        np.testing.assert_allclose(six[3][r], (np.eye(15) + 2*r*b@b.T)/(1+4*r))
    known = z @ rng.normal(size=(6, 4))
    total, _, _, _, _ = information(known, z, covariance[0.3])
    assert np.max(np.abs(total)) < 1e-22
    # Zero residual degrees of variation: numerical zero must not become a claim of rank.
    assert matrix_metrics(np.zeros((4, 4)))["numerical_rank"] == 0
    profiles = rng.normal(size=(10, 12)); projector = np.eye(12)[:, -3:]
    result, _ = analyze_recipe("synthetic", profiles, projector, rng.uniform(size=(10, 10)),
                               rng.normal(size=(10, 8)), endpoints)
    assert len(result["nested_comparisons"]) == 21
    # Adding a mean-valued observation leaves total information unchanged while
    # decreasing normalized information: it is not evidence of a worse experiment.
    a = information(np.array([[-1.], [0.], [1.]]), np.ones((3, 1)), np.eye(3))
    b = information(np.array([[-1.], [0.], [1.], [0.]]), np.ones((4, 1)), np.eye(4))
    np.testing.assert_allclose(a[0], b[0]); assert b[1][0, 0] < a[1][0, 0]
    return dict(passed=True, seed=20261202, covariance_scenarios=3, nested_psd_checks=21,
                checks=["unit marginal variance and positive definite covariance",
                        "same-place loading and six-single covariance reduction",
                        "known nuisance-only signal removes to zero",
                        "independent Cholesky/lstsq versus Schur information",
                        "fixed provenance and principal covariance in nested subsets",
                        "total information monotonicity and nonmonotone row normalization"])


def run(manifest_path, out):
    manifest_path = Path(manifest_path).resolve(); out = Path(out).resolve()
    manifest = json.loads(manifest_path.read_text())
    bindings = {str(manifest_path): sha(manifest_path)}

    def path_of(value):
        path = Path(value["path"] if isinstance(value, dict) else value)
        if not path.is_absolute():
            path = manifest_path.parent / path
        path = path.resolve()
        digest = sha(path)
        if isinstance(value, dict) and value.get("sha256"):
            assert digest == value["sha256"], ("Input hash mismatch", path)
        bindings[str(path)] = digest
        return path

    def array(value, shape):
        data = np.load(path_of(value), allow_pickle=False)
        assert data.shape == shape, (data.shape, shape)
        assert np.isfinite(data).all()
        return data.astype(np.float64)

    endpoints = manifest["endpoints"]
    if not isinstance(endpoints, list):
        endpoints = json.loads(path_of(endpoints).read_text())
        if isinstance(endpoints, dict):
            endpoints = endpoints["endpoints"]
    assert len(endpoints) == 10
    assert [int(e["capture_id"]) for e in endpoints[:6]] == ORIGINAL_IDS
    assert len({e["endpoint_id"] for e in endpoints}) == 10
    assert all(e["kind"] == "single" for e in endpoints[:6])
    assert all(e["kind"] == "temporal" for e in endpoints[6:])
    assert [e["phase"] for e in endpoints[6:]] == ["before", "after", "before", "after"]
    assert endpoints[6]["place_id"] == endpoints[7]["place_id"]
    assert endpoints[8]["place_id"] == endpoints[9]["place_id"]
    assert len({e["place_id"] for e in endpoints}) == 8
    for e in endpoints:
        assert np.isfinite([e["e"], e["n"]]).all()
        assert "source_code" in e or "provider" in e
    provider_codes = {}
    for e in endpoints:
        if "source_code" in e and "provider" in e:
            code, provider = str(e["source_code"]), str(e["provider"])
            assert code not in provider_codes or provider_codes[code] == provider
            provider_codes[code] = provider
    assert len(set(provider_codes.values())) == len(provider_codes), "Provider codes must map one-to-one to names"
    if "distance_scales" in manifest:
        np.testing.assert_allclose(manifest["distance_scales"], SCALES, rtol=0, atol=1e-15)
    arrays = manifest["arrays"]
    if "configuration_projector" in arrays:
        projector = array(arrays["configuration_projector"], (2112, 64))
    else:
        with np.load(path_of(arrays["axes_npz"]), allow_pickle=False) as axes:
            projector = axes["scene_V"][2048:, :].T.astype(float)
    assert projector.shape == (2112, 64)
    np.testing.assert_allclose(projector.T @ projector, np.eye(64), rtol=0, atol=1e-5)
    environment = array(arrays["environment_rank10"], (10, 10))
    assert ((environment >= 0) & (environment <= 1)).all()
    geographic = array(arrays["geographic8"], (10, 8))
    original = array(arrays["original_six_profiles"], (6, 2112))
    raw, x = distances(original, projector, environment[:6], geographic[:6])
    _, _, z, covariance = geometry(endpoints[:6])
    baseline = analyze_panel(x, z, covariance, [e["endpoint_id"] for e in endpoints[:6]])
    expected = float(manifest.get("expected_original_six_score", ORIGINAL_SCORE))
    error = abs(baseline["normalized_score"] - expected)
    assert error < 1e-6, ("Original six score failed reproduction", baseline["normalized_score"], expected)
    recipes = dict(manifest.get("recipes", {}))
    primary_name = manifest.get("primary_recipe", "mean4seams")
    primary_path = path_of(arrays["panorama_profiles"])
    if primary_name not in recipes:
        recipes[primary_name] = str(primary_path)
    outputs, pair_rows, scenario_rows = {}, pair_records("original_six", endpoints[:6], raw), []
    for name, value in recipes.items():
        if isinstance(value, dict) and "profiles" in value:
            value = value["profiles"]
        if name == primary_name:
            assert path_of(value) == primary_path, "Primary recipe does not match panorama_profiles"
        profiles = array(value, (10, 2112))
        result, pairs = analyze_recipe(name, profiles, projector, environment, geographic, endpoints)
        outputs[name] = result; pair_rows.extend(pairs)
    for recipe, panels in [("original_six", {"six_singles": baseline})] + [
            (name, value["panels"]) for name, value in outputs.items()]:
        for panel, value in panels.items():
            for s in value["scenarios"]:
                row = dict(recipe=recipe, panel=panel, endpoint_count=value["endpoint_count"],
                           pair_count=value["pair_count"], ratio=s["ratio"], nuisance_rank=s["nuisance_rank"],
                           residual_design_rank=s["residual_design_rank"],
                           normalized_min_eigenvalue=s["normalized_metrics"]["smallest_eigenvalue"],
                           total_min_eigenvalue=s["total_metrics"]["smallest_eigenvalue"],
                           information_rank=s["normalized_metrics"]["numerical_rank"],
                           condition_number=s["normalized_metrics"]["condition_number"],
                           intercept_only_normalized_min=s["intercept_only_normalized_metrics"]["smallest_eigenvalue"],
                           without_source_year_normalized_min=s["without_source_year_normalized_metrics"]["smallest_eigenvalue"])
                row.update({"normalized_unique_" + k: v for k, v in s["normalized_metrics"]["unique_information_by_block"].items()})
                scenario_rows.append(row)
    summary = {}
    for panel in PANELS:
        values = {name: value["panels"][panel]["normalized_score"] for name, value in outputs.items()}
        totals = {name: value["panels"][panel]["total_score"] for name, value in outputs.items()}
        yaw = [v for k, v in values.items() if k.startswith("yaw")]
        primary_panel = outputs[primary_name]["panels"][panel]
        summary[panel] = dict(primary_recipe=primary_name, primary_score=values[primary_name],
                              primary_normalized_score=values[primary_name], primary_total_score=totals[primary_name],
                              endpoint_count=primary_panel["endpoint_count"], pair_count=primary_panel["pair_count"],
                              primary_without_source_year_score=min(s["without_source_year_normalized_metrics"]["smallest_eigenvalue"]
                                                                    for s in primary_panel["scenarios"]),
                              recipe_scores=values, recipe_total_scores=totals, all_recipe_min=min(values.values()),
                              all_recipe_max=max(values.values()),
                              yaw_score_mean=float(np.mean(yaw)) if yaw else None,
                              yaw_score_range=[min(yaw), max(yaw)] if yaw else None)
    result = dict(schema="human-study-joint-audit-result-v1", completed_at=datetime.now(timezone.utc).isoformat(),
                  input_manifest=str(manifest_path), input_sha256=bindings, code_sha256=sha(__file__),
                  input_provenance=manifest.get("provenance", {}),
                  endpoints=endpoints, distance_blocks=BLOCKS, distance_scales=SCALES,
                  provider_code_labels=provider_codes,
                  primary_recipe=primary_name, original_six=baseline,
                  provider_time_structure=[{k: e.get(k) for k in ("endpoint_id", "kind", "phase", "provider", "source_code", "year")}
                                           for e in endpoints],
                  original_six_reproduction=dict(expected=expected, actual=baseline["normalized_score"],
                                                 absolute_error=error, passed=True),
                  recipes=outputs, summary=summary, math_checks=self_test(),
                  interpretation=[
                      "This is an audit of the fixed selected endpoints, not a site selection or national optimization.",
                      "Whole-panorama seam recipes extend the frozen representation descriptively; original stimulus validation does not transfer automatically.",
                      "The primary score uses the mean of four seam-position profiles. It is not the mean of four independently replicated experimental results.",
                      "Normalized H=J/number_of_dyads and total J answer different descriptive questions. A larger total value from extra rows does not establish improved study efficiency or statistical power.",
                      "Nested total-information comparisons hold endpoint recipe, nuisance columns and covariance principal submatrices fixed. Original-corpus six versus panorama six changes recipe and is not such a nested comparison.",
                      "Temporal before/after differences retain provider, capture-year, season, orientation and camera effects. Nuisance regression cannot establish a causal construction effect or remove all capture confounding.",
                      "Both temporal before endpoints are Google captures from 2013; both after endpoints and all six singles are Apple captures from 2021 to 2025. Provider and historical phase are not independently crossed in this selected panel.",
                      "The two temporal pairs supply two change comparisons; the 45 dyads are not 45 independent sites or human observations.",
                      "The inherited same-place nuisance absorbs the common level of within-place comparisons. With one temporal pair remaining it can absorb that sole within-place row. Pair-removal information changes therefore include cross-site contributions and are not isolated measurements of temporal-change information.",
                      "Eigenvector signs are arbitrary. Numerical rank and conditional information use relative tolerance 1e-10; singular condition numbers are reported as null.",
                      "Environmental values are mapped source-date context, not reconstructed environments at the capture dates; geographic prediction is expected visual profile, not physical distance."])
    for path, expected_sha in bindings.items():
        assert sha(path) == expected_sha, ("Input changed during audit", path)
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / "DESIGN_AUDIT.json", result)
    save_json(out / "SUMMARY.json", dict(original_six_reproduction=result["original_six_reproduction"],
                                         primary_recipe=primary_name, panels=summary,
                                         interpretation=result["interpretation"]))
    save_csv(out / "PAIR_DISTANCES.csv", pair_rows)
    save_csv(out / "SCENARIOS.csv", scenario_rows)
    save_json(out / "COMPLETE.json", dict(complete=True, created_at=result["completed_at"],
                                          code_sha256=sha(__file__), input_sha256=bindings,
                                          files={p.name: sha(p) for p in [out / "DESIGN_AUDIT.json",
                                              out / "SUMMARY.json", out / "PAIR_DISTANCES.csv", out / "SCENARIOS.csv"]}))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--out", type=Path,
                        default=Path("/media/jubooz/EXTERNAL_2/human_study_joint_audit_20261202/design"))
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
    elif args.manifest:
        result = run(args.manifest, args.out)
        print(json.dumps(clean(dict(output=str(args.out), original_six=result["original_six_reproduction"],
                                    primary_recipe=result["primary_recipe"], summary=result["summary"])), indent=2))
    else:
        parser.error("Supply --manifest or --self-test")


if __name__ == "__main__":
    main()
