#!/usr/bin/env python3
"""CPU-only, read-only audit of the 10 October exploratory study proposal.

Reconstructs native content/configuration distances from the saved capture means
and temporal crop scores, audits the saved pair design, and separates same-place
temporal image variants from alternative places. Does not select a new panel.

The covariance sensitivity assumes additive shared-image errors. Its variance
ratios are hypothetical, not estimated from responses; it is not a power or
participant-precision calculation. Only the existing 18-stimulus design is used.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

# This audit neither imports torch nor opens a GPU context.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = Path("/media/jubooz/DISK_4/study_panel_20261010")
REL = Path("/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007")
LIB = Path("/media/jubooz/EXTERNAL_3/human_study_options_20261009")
PAN = Path("/media/jubooz/DISK_4/human_study_panel_design_20261009")
MODEL_ID = "9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def logdet(matrix):
    sign, value = np.linalg.slogdet(matrix)
    if sign <= 0:
        raise ValueError("Information matrix is not positive definite")
    return float(value)


def distance_information(x, precision):
    """Schur complement: four distances after intercept/within/mixed controls."""
    q, d = x[:, [0, 5, 6]], x[:, 1:5]
    return d.T @ precision @ d - d.T @ precision @ q @ np.linalg.solve(
        q.T @ precision @ q, q.T @ precision @ d)


def incidence(n):
    i, j = np.triu_indices(n, 1)
    b = np.zeros((len(i), n))
    b[np.arange(len(i)), i] = 1
    b[np.arange(len(i)), j] = 1
    return b


def shared_image_sensitivity(x, n):
    b = incidence(n)
    identity = np.eye(len(x))
    baseline = logdet(distance_information(x, identity))
    results = []
    for ratio in (0.0, 0.1, 0.3, 1.0, 3.0):
        # Woodbury inverse of I + ratio B B^T, only n x n inversion.
        precision = identity if ratio == 0 else identity - b @ np.linalg.solve(
            np.eye(n) / ratio + b.T @ b, b.T)
        val = logdet(distance_information(x, precision))
        marginal = 1 + 2 * ratio
        results.append(dict(
            shared_image_variance_to_residual_ratio=ratio,
            marginal_variance_to_residual_ratio=marginal,
            correlation_when_one_image_is_shared=ratio / marginal,
            distance_information_logdet_residual_variance_fixed=val,
            geometric_mean_information_relative_to_independence_residual_variance_fixed=float(np.exp((val - baseline) / 4)),
            geometric_mean_information_relative_to_independence_marginal_variance_fixed=float(np.exp((val - baseline) / 4) * marginal),
        ))
    return dict(
        assumption="Covariance = I + lambda B B^T; B has a 1 for each of the two images in a comparison. lambda is assumed shared-image variance divided by residual variance.",
        scope="Existing panel only. No alternative-panel ranking, participant sample size, repeated-measures protocol, response variance, power or precision is inferred.",
        normalization="Both residual-variance-fixed and marginal-variance-fixed information ratios are reported; covariance alone must not be confused with increasing total response variance.",
        nuisance_terms=["intercept", "within-location indicator", "mixed single/temporal indicator"],
        rows=results,
    )


def native_profiles(proposal):
    wanted = {int(r["capture_id"]) for r in proposal["singles"]}
    found, provenance = {}, []
    shards = REL / "trials/_release_scores" / MODEL_ID / "captures"
    for path in sorted(shards.glob("captures_[0-9][0-9][0-9].npz")):
        with np.load(path) as z:
            ids = z["capture_id"]
            rows = np.flatnonzero(np.isin(ids, list(wanted)))
            if not len(rows):
                continue
            means_path = Path(str(z["mean_path"]))
            means = np.load(means_path, mmap_mode="r")
            for row in rows:
                found[int(ids[row])] = np.asarray(means[row], np.float64).copy()
            provenance.append(dict(shard=str(path), shard_sha256=sha(path), means=str(means_path),
                                   capture_ids=[int(ids[row]) for row in rows]))
    if set(found) != wanted:
        raise ValueError(f"Missing exact capture means: {sorted(wanted - set(found))}")
    manifest_path = PAN / "sphere_faces/temporal_manifest.json"
    manifest = {r["scene_id"]: r for r in json.loads(manifest_path.read_text())["records"]}
    profiles = [found[int(r["capture_id"])] for r in proposal["singles"]]
    endpoints = []
    for pair in proposal["pairs"]:
        if pair["score_source"] != "crop":
            raise ValueError("This reconstruction explicitly supports corpus-crop temporal scores only")
        for role in ("before", "after"):
            scene = manifest[pair[role]]
            path = LIB / "temporal/scores" / (scene["asset_key"] + ".npz")
            with np.load(path) as z:
                scores, supported = z["scores"], z["supported"]
                if not len(supported):
                    raise ValueError(f"No supported views: {pair[role]}")
                profiles.append(np.mean(scores[supported], axis=0, dtype=np.float64))
                endpoints.append(dict(scene_id=pair[role], source=str(path), sha256=sha(path),
                                      scored_views=len(scores), supported_views=len(supported)))
    return np.array(profiles), dict(single_capture_means=provenance, temporal_endpoints=endpoints,
                                    temporal_manifest_sha256=sha(manifest_path))


def alternative_places(proposal, library):
    lookup = {pair["id"]: (place, pair) for place in library["temporal"] for pair in place["pairs"]}
    minimum = float(proposal["parameters"]["min_sep_m"])
    slots = {}
    for slot, current in enumerate(proposal["pairs"]):
        current_place, _ = lookup[current["pair_id"]]
        annotated, distinct = [], []
        for alternative in proposal["alternatives"][f"pair_{slot}"]:
            place, pair = lookup[alternative["pair_id"]]
            offset = float(np.hypot(place["e"] - current_place["e"], place["n"] - current_place["n"]))
            record = dict(alternative, place_id=place["id"], municipality=place.get("municipality"),
                          canton=place.get("canton"), e=place["e"], n=place["n"],
                          before_id=place["before"]["id"], after_id=pair["after"]["id"],
                          same_before_capture=place["before"]["id"] == current_place["before"]["id"],
                          distance_from_proposed_place_m=offset,
                          alternative_kind="same-place image variant" if offset < minimum else "different place")
            annotated.append(record)
            if offset >= minimum and all(np.hypot(place["e"] - r["e"], place["n"] - r["n"]) >= minimum for r in distinct):
                distinct.append(record)
        slots[f"pair_{slot}"] = dict(current_pair_id=current["pair_id"], current_place_id=current_place["id"],
            current_municipality=current_place.get("municipality"), published_alternatives=len(annotated),
            unique_before_positions=len({r["before_id"] for r in annotated}),
            same_before_capture_variants=sum(r["same_before_capture"] for r in annotated),
            distinct_places_in_existing_list=len(distinct), annotated_alternatives=annotated,
            distinct_place_alternatives_in_existing_list=distinct)
    return dict(scope="Annotates the saved six alternatives per slot, preserving their original conditional scores. Does not claim to rank all 311 inventory pairs.",
                minimum_separation_m=minimum, slots=slots,
                full_inventory_rerank_status="not_run: exact geographic and environment feature vectors were not saved for every temporal candidate; no nearest-location proxy is substituted")


def verify_same_place_alternative_scores(proposal, alternatives, profiles, basis, design):
    """Same-place variants preserve geography/environment, so need no model load."""
    manifest = {r["scene_id"]: r for r in json.loads((PAN / "sphere_faces/temporal_manifest.json").read_text())["records"]}
    i, j = np.triu_indices(len(profiles), 1)
    baseline = logdet(design.T @ design)
    verified = []
    for slot_name, slot in alternatives["slots"].items():
        slot_index = int(slot_name.split("_")[1])
        for row in slot["annotated_alternatives"]:
            if row["distance_from_proposed_place_m"] != 0:
                continue
            changed = profiles.copy()
            endpoint_hashes = []
            for offset, key in enumerate(("before_id", "after_id")):
                path = LIB / "temporal/scores" / (manifest[row[key]]["asset_key"] + ".npz")
                with np.load(path) as z:
                    assert len(z["supported"]) > 0
                    changed[len(proposal["singles"]) + 2 * slot_index + offset] = np.mean(z["scores"][z["supported"]], axis=0, dtype=np.float64)
                endpoint_hashes.append(sha(path))
            native = changed @ basis.T
            x = design.copy()
            x[:, 1] = np.linalg.norm(native[i, :2048] - native[j, :2048], axis=1)
            x[:, 2] = np.linalg.norm(native[i, 2048:] - native[j, 2048:], axis=1)
            delta = logdet(x.T @ x) - baseline
            error = float(abs(delta - row["delta_logdet"]))
            assert error < 1e-5
            verified.append(dict(slot=slot_name, pair_id=row["pair_id"], recomputed_delta_logdet=delta,
                                 saved_delta_logdet=row["delta_logdet"], absolute_error=error,
                                 endpoint_score_sha256=endpoint_hashes))
    return dict(scope="Same exact place only: geography/environment columns are unchanged. Different-place alternatives require their original exact feature vectors and were not reconstructed.",
                verified=len(verified), max_absolute_error=max((r["absolute_error"] for r in verified), default=None), records=verified)


def self_test():
    rng = np.random.default_rng(271)
    b = incidence(18)
    assert b.shape == (153, 18) and np.all(b.sum(1) == 2)
    for ratio in (0.1, 1, 3):
        precision = np.eye(153) - b @ np.linalg.solve(np.eye(18) / ratio + b.T @ b, b.T)
        assert np.max(np.abs(precision @ (np.eye(153) + ratio * b @ b.T) - np.eye(153))) < 1e-12
    x = np.c_[np.ones(153), rng.normal(size=(153, 6))]
    info = distance_information(x, np.eye(153))
    q, d = x[:, [0, 5, 6]], x[:, 1:5]
    residual = d - q @ np.linalg.lstsq(q, d, rcond=None)[0]
    assert np.max(np.abs(info - residual.T @ residual)) < 1e-10
    return dict(woodbury_matches_full_covariance=True, nuisance_projection_matches_lstsq=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=BASE / "selection")
    parser.add_argument("--output", type=Path, default=BASE / "audit_20261011/selector_review.json")
    args = parser.parse_args()
    tests = self_test()
    proposal_path, x_path = args.selection / "proposal.json", args.selection / "pair_design_X.npy"
    proposal, x = json.loads(proposal_path.read_text()), np.load(x_path).astype(np.float64)
    n_single, n_pair = len(proposal["singles"]), len(proposal["pairs"])
    n = n_single + 2 * n_pair
    assert (n_single, n_pair, n) == (12, 3, 18)
    assert x.shape == (n * (n - 1) // 2, 7) and np.isfinite(x).all()
    i, j = np.triu_indices(n, 1)
    within = np.array([a >= n_single and (a - n_single) % 2 == 0 and b == a + 1 for a, b in zip(i, j)])
    mixed = (i < n_single) & (j >= n_single)
    assert np.array_equal(x[:, 0], np.ones(len(x)))
    assert np.array_equal(x[:, 5], within) and np.array_equal(x[:, 6], mixed)
    assert np.all(x[within, 3:5] == 0)
    computed = logdet(x.T @ x)
    assert abs(computed - proposal["log_det_exact"]) < 1e-9
    profiles, provenance = native_profiles(proposal)
    final = json.loads((REL / "production/final.json").read_text())
    axes_path = Path(final["models"][final["primary"]]["axes"]["axes"])
    with np.load(axes_path) as axes:
        v = axes["scene_V"]
    orthogonality = float(np.max(np.abs(v.T @ v - np.eye(v.shape[1]))))
    assert orthogonality < 1e-10
    native = profiles @ v.T
    content = np.linalg.norm(native[i, :2048] - native[j, :2048], axis=1)
    configuration = np.linalg.norm(native[i, 2048:] - native[j, 2048:], axis=1)
    errors = dict(content_max_abs=float(np.max(np.abs(content - x[:, 1]))),
                  configuration_max_abs=float(np.max(np.abs(configuration - x[:, 2]))))
    assert max(errors.values()) < 5e-6
    screen_squared = np.square(profiles[i, :512] - profiles[j, :512]).sum(1) - configuration ** 2
    screen_error = (np.sqrt(np.maximum(screen_squared, 0)) - content) / content
    library_path = LIB / "review/data.json"
    selector = ROOT / "scripts/one_off/study_panel_selector_20261010.py"
    alternatives = alternative_places(proposal, json.loads(library_path.read_text()))
    out = dict(status="passed saved-design arithmetic and native block reconstruction; exploratory proposal is not a validated final stimulus panel",
        known_answer_checks=tests,
        inputs=dict(proposal_sha256=sha(proposal_path), design_sha256=sha(x_path), axes_sha256=sha(axes_path),
                    temporal_library_sha256=sha(library_path), audit_code_sha256=sha(__file__),
                    selector_code_sha256_now=sha(selector), selector_code_sha256_in_proposal=proposal["code_sha256"],
                    selected_profile_bytes_sha256=hashlib.sha256(profiles.tobytes()).hexdigest(), **provenance),
        arithmetic=dict(images=n, physical_locations=n_single + n_pair, pair_rows=len(x), design_rank=int(np.linalg.matrix_rank(x)),
                        recomputed_logdet=computed, saved_logdet=proposal["log_det_exact"],
                        standardized_condition_number=float(np.linalg.cond(np.c_[np.ones(len(x)), (x[:, 1:] - x[:, 1:].mean(0)) / x[:, 1:].std(0)])),
                        scene_basis_orthogonality_max_abs=orthogonality, native_block_reconstruction=errors),
        screening=dict(scope="Selected panel only; this does not certify the national shortlists", leading_axes=512,
                       negative_approximate_content_squared_distances=int((screen_squared < 0).sum()),
                       content_distance_relative_error_min_median_max=np.quantile(screen_error, [0, .5, 1]).tolist(),
                       limitation="Subtracting all configuration energy from only 512 scene axes is a screening approximation. Full native distances were verified for the saved panel, but discarded candidates are not exact-ranked."),
        representation=dict(singles="Observed national corpus-crop capture means", temporal="Four corpus-recipe camera-view means",
                            full_sphere_scores_used_for_this_proposal=False,
                            limitation="Interactive panoramas can show content outside the scored camera views. Complete six-face sphere outputs exist but were not this selector's primary representation."),
        shared_image_error_sensitivity=shared_image_sensitivity(x, n),
        temporal_alternatives=alternatives,
        temporal_alternative_score_verification=verify_same_place_alternative_scores(proposal, alternatives, profiles, v, x),
        not_validated=["geographic/environmental inputs", "full national exact optimum", "all eligible captures' enclosure status",
                       "provider and season eligibility sensitivity", "1 km separation sensitivity", "full-sphere selection stability",
                       "human-response precision or power", "actual participant comparison schedule"],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    temporary.replace(args.output)
    print(json.dumps(dict(output=str(args.output), status=out["status"], arithmetic=out["arithmetic"],
                         distinct_place_alternatives={k: v["distinct_places_in_existing_list"] for k, v in out["temporal_alternatives"]["slots"].items()}), indent=2))


if __name__ == "__main__":
    main()
