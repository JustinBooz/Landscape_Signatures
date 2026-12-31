"""Independent, bounded real-fixture check for descriptive national A contexts.

This module intentionally does not import the descriptive builder. It reuses the
accepted routing implementation with an independently widened, protected-safe
donor mask, and reduces only the fixed fixture's donor scores from the existing
float32 bank.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import time
from types import SimpleNamespace

import numpy as np

try:
    from .package_a_contexts import PackageAContexts, STATUS
except ImportError:
    from package_a_contexts import PackageAContexts, STATUS

RADII = (100, 250, 500, 1000)
AXES = 2112


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for part in iter(lambda: handle.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def identity(path: Path) -> dict:
    stat = path.stat()
    return {"device": stat.st_dev, "inode": stat.st_ino, "bytes": stat.st_size}


def direct_moments(scores: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Capture-equal population moments, independently of production reducer."""
    x = np.asarray(scores, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != AXES or len(x) == 0 or not np.isfinite(x).all():
        raise ValueError("Nonempty finite 2112-axis fixture donor scores required")
    mean = np.sum(x, axis=0, dtype=np.float64) / len(x)
    delta = x - mean
    trace = float(np.sum(delta * delta, dtype=np.float64) / len(x))
    return mean, trace, float(len(x))


def safe_donor_mask(c: PackageAContexts) -> np.ndarray:
    """Widen fit-only donors to permitted complete-four tracks 0/1/2."""
    track = c.catalog["capture_track"]
    mask = (c.catalog["score_access"] & c.catalog["complete_four_supported"] &
            np.isin(track, (0, 1, 2)) & ~c.identity_has_protected_test &
            ~c.group_has_protected_test &
            (c.attachments["public"]["status"] == STATUS["matched"]))
    if np.any(mask & (track == 3)):
        raise PermissionError("Protected track entered descriptive donor mask")
    return mask


def fixture_summary(c: PackageAContexts, anchor_id: int, bank_ids: np.ndarray,
                    bank: np.ndarray) -> list[dict]:
    row = c.capture_row(anchor_id)
    if not (c.catalog["complete_four_supported"][row] and
            not c.identity_has_protected_test[row] and
            not c.group_has_protected_test[row] and
            c.attachments["public"]["status"][row] == STATUS["matched"]):
        raise PermissionError("Fixture anchor is not protected-safe and attached")
    route = c.route(anchor_id, radii=RADII, mode="public",
                    complete_four_only=True, exclude_same_group=False)
    ids = np.asarray(route["donor_capture_ids"], np.int64)
    dr = np.asarray(route["donor_catalog_rows"], np.int32)
    distances = np.asarray(route["donor_distance_m"], np.float64)
    if len(ids) != len(dr) or len(ids) != len(distances) or not np.array_equal(c.ids[dr], ids):
        raise AssertionError("Route donor arrays differ")
    if len(ids) and (np.any(c.catalog["capture_track"][dr] == 3) or
                     np.any(c.identity_representative[dr] == c.identity_representative[row]) or
                     len(np.unique(c.identity_representative[dr])) != len(dr) or
                     not np.all(c.donor_eligible[dr])):
        raise AssertionError("Protected/self/duplicate donor survived independent gate")
    if np.any(~np.isfinite(distances)) or np.any(distances < 0):
        raise AssertionError("Invalid network distance")
    out = []
    for radius in RADII:
        use = distances <= radius
        ri = dr[use]; di = ids[use]; dd = distances[use]
        n = len(di)
        groups = c.catalog["group_id"][ri]
        sources = c.catalog["source_code"][ri]
        tracks = c.catalog["capture_track"][ri]
        own = int(np.count_nonzero(groups == c.catalog["group_id"][row]))
        _, group_sizes = np.unique(groups, return_counts=True)
        source_counts = np.bincount(sources.astype(np.int64), minlength=4).astype(np.int64)
        track_counts = np.bincount(tracks.astype(np.int64), minlength=4).astype(np.int64)
        if n:
            pos = np.searchsorted(bank_ids, di)
            if np.any(pos >= len(bank_ids)) or not np.array_equal(bank_ids[pos], di):
                raise AssertionError("Allowed fixture donor missing from accepted bank")
            x = np.asarray(bank[pos], np.float32)
            mean, trace, ess = direct_moments(x)
        else:
            mean, trace, ess = np.full(AXES, np.nan), np.nan, np.nan
        out.append({"donor_count": n, "group_count": int(len(np.unique(groups))),
                    "source_counts": source_counts, "track_counts": track_counts,
                    "source_weight_mass": source_counts / n if n else np.full(4, np.nan),
                    "track_weight_mass": track_counts / n if n else np.full(4, np.nan),
                    "own_group_count": own,
                    "own_group_fraction": own / n if n else np.nan,
                    "own_group_only": bool(n and own == n),
                    "max_group_weight_mass": (float(group_sizes.max()) / n if n else np.nan),
                    "group_mass_hhi": (float(np.square(group_sizes / n).sum()) if n else np.nan),
                    "zero_distance_count": int(np.count_nonzero(dd == 0)),
                    "nearest_distance_m": float(dd.min()) if n else np.nan,
                    "farthest_distance_m": float(dd.max()) if n else np.nan,
                    "available": bool(n), "singleton": bool(n == 1),
                    "source_offset_m": float(route["source_offset_m"]),
                    "mean": mean, "trace_variance": trace, "ess": ess,
                    "donor_ids": di})
    return out


def check(root: Path, fixture: Path, manifest: Path, fixture_receipt: Path) -> dict:
    started = time.monotonic()
    root = root.resolve(); fixture = fixture.resolve(); manifest = manifest.resolve()
    materialized = root / "materialized"
    freeze_path = root / "descriptive_protocol_freeze.json"
    freeze = json.loads(freeze_path.read_text())
    selection_path = root / "descriptive_fixture_selection.json"
    selection = json.loads(selection_path.read_text())
    fixture_ids_path = root / "descriptive_fixture_ids.npy"
    ids = np.load(fixture_ids_path, allow_pickle=False)
    if freeze.get("status") != "frozen_before_descriptive_fields" or \
            freeze.get("protocol_sha256") != sha(Path(freeze["protocol_path"])) or \
            freeze.get("materialized_binding_sha256") != sha(materialized / "binding.json") or \
            freeze.get("bank_receipt_sha256") != sha(materialized / "bank_receipt.json") or \
            freeze.get("fixture_selection") != str(selection_path) or \
            freeze.get("output_root") != str(root / "descriptive_20261231"):
        raise ValueError("Descriptive freeze/baseline binding differs")
    if selection.get("schema") != "national_a_descriptive_fixture_selection/1" or \
            selection.get("ids_sha256") != sha(fixture_ids_path) or \
            selection.get("count") != 16 or ids.dtype != np.int64 or ids.shape != (16,) or \
            len(np.unique(ids)) != 16 or \
            selection.get("records") is None or \
            sorted(x["capture_id"] for x in selection["records"]) != ids.tolist():
        raise ValueError("Fixed 16-ID metadata-selected fixture differs")
    if not fixture.is_relative_to(root / "descriptive_20261231") or \
            not manifest.is_relative_to(root / "descriptive_20261231") or \
            not fixture_receipt.is_relative_to(root / "descriptive_20261231"):
        raise ValueError("Checker requires descriptive-root fixture and receipts")
    marker = json.loads(fixture_receipt.read_text())
    production = json.loads(manifest.read_text())
    if marker.get("metadata_sha256") != sha(fixture) or \
            marker.get("metadata_identity") != identity(fixture) or \
            marker.get("fixture_ids_sha256") != hashlib.sha256(ids.tobytes()).hexdigest() or \
            marker.get("fixture_file_sha256") != sha(fixture_ids_path) or \
            marker.get("binding_sha256") != sha(manifest) or \
            marker.get("rows") != 16 or marker.get("start") != 0 or marker.get("stop") != 16 or \
            marker.get("fixture") is not True:
        raise ValueError("Fixture marker hash/identity/ID binding differs")
    required_binding = {"protocol_freeze_sha256": sha(freeze_path),
                        "materialized_binding_sha256": sha(materialized / "binding.json"),
                        "bank_receipt_sha256": sha(materialized / "bank_receipt.json"),
                        "bank_identity": identity(materialized / "bank.npy"),
                        "anchor_ids_sha256": json.loads((materialized / "binding.json").read_text())["anchor_ids_sha256"],
                        "axes": AXES, "radii_m": list(RADII), "anchor_count": 1_298_354,
                        "descriptive_only": True, "split_safe_for_validation": False,
                        "allowed_donor_tracks": [0, 1, 2],
                        "donor_membership": "all_safe_complete_four_exclude_self_identity",
                        "weighting": "capture_equal",
                        "source_code_sha256": sha(Path(__file__).with_name("national_a_descriptive.py"))}
    if any(production.get(k) != v for k, v in required_binding.items()):
        raise ValueError("Descriptive binding split/protocol/bank/code fields differ")
    bank_receipt = json.loads((materialized / "bank_receipt.json").read_text())
    bank_ids = np.load(materialized / "bank_ids.npy", mmap_mode="r", allow_pickle=False)
    bank = np.load(materialized / "bank.npy", mmap_mode="r", allow_pickle=False)
    if bank_receipt.get("status") != "complete" or bank_receipt.get("protected_test_reads") != 0 or \
            bank_receipt.get("binding_sha256") != freeze["materialized_binding_sha256"] or \
            bank_receipt.get("dtype") != "float32" or bank_receipt.get("axes") != AXES or \
            bank_receipt.get("bank_identity") != identity(materialized / "bank.npy") or \
            bank_ids.dtype != np.int64 or bank_ids.ndim != 1 or \
            bank.dtype != np.float32 or bank.shape != (len(bank_ids), AXES) or \
            np.any(np.diff(bank_ids) <= 0):
        raise ValueError("Accepted bank binding/float32 roster differs")
    parity = root / "review/source_parity_receipt.json"
    parity_receipt = json.loads(parity.read_text())
    parity_ids = np.load(root / "review/source_parity_ids.npy", allow_pickle=False)
    parity_expected_path = root / "review/source_parity_expected.npy"
    parity_expected = np.load(parity_expected_path, allow_pickle=False)
    pos = np.searchsorted(bank_ids, parity_ids)
    if parity_receipt.get("ids") != parity_ids.tolist() or \
            parity_receipt.get("sha256") != sha(parity_expected_path) or \
            np.any(pos >= len(bank_ids)) or not np.array_equal(bank_ids[pos], parity_ids) or \
            parity_expected.dtype != np.float32 or parity_expected.shape != (8, AXES) or \
            not np.array_equal(bank[pos].view(np.uint32),
                               parity_expected.view(np.uint32)):
        raise AssertionError("Cached exact-source float32 parity differs")
    c = PackageAContexts(root.parent, modes=("public",))
    mask = safe_donor_mask(c)
    if not np.array_equal(bank_ids, c.ids[c.catalog["score_access"] &
                                        c.catalog["complete_four_supported"] &
                                        ~c.identity_has_protected_test &
                                        ~c.group_has_protected_test]):
        raise AssertionError("Accepted bank roster differs from independent protected-safe metadata")
    c.donor_eligible = mask
    if c.binding != json.loads((materialized / "binding.json").read_text())["catalog_binding"]:
        raise AssertionError("Accepted catalog/graph/identity bindings differ")
    with np.load(fixture, allow_pickle=False) as z:
        f = {key: np.asarray(z[key]) for key in z.files}
    required = {"capture_id", "mean", "trace_variance", "donor_count", "group_count",
                "source_counts", "track_counts", "source_weight_mass", "track_weight_mass",
                "own_group_count", "own_group_fraction", "own_group_only",
                "zero_distance_count", "nearest_distance_m", "farthest_distance_m",
                "available", "singleton", "ess", "max_group_weight_mass",
                "group_mass_hhi", "capture_e", "capture_n", "group_id",
                "source_code", "capture_track", "year", "season", "source_offset_m"}
    if not required.issubset(f) or not np.array_equal(f["capture_id"], ids) or \
            f["mean"].dtype != np.float64 or f["mean"].shape != (16, 4, AXES):
        raise ValueError("Fixture member schema/IDs/float64 mean differs")
    shapes = {"trace_variance": (16, 4), "donor_count": (16, 4),
              "group_count": (16, 4), "source_counts": (16, 4, 4),
              "track_counts": (16, 4, 4), "source_weight_mass": (16, 4, 4),
              "track_weight_mass": (16, 4, 4), "own_group_count": (16, 4),
              "own_group_fraction": (16, 4), "own_group_only": (16, 4),
              "zero_distance_count": (16, 4), "nearest_distance_m": (16, 4),
              "farthest_distance_m": (16, 4), "available": (16, 4),
              "singleton": (16, 4), "ess": (16, 4)}
    shapes.update({"max_group_weight_mass": (16, 4), "group_mass_hhi": (16, 4),
                   "capture_e": (16,), "capture_n": (16,), "group_id": (16,),
                   "source_code": (16,), "capture_track": (16,), "year": (16,),
                   "season": (16,), "source_offset_m": (16,)})
    if any(f[key].shape != shape for key, shape in shapes.items()):
        raise ValueError("Fixture support descriptor shape differs")
    if any(marker.get("mean_sha256", {}).get(str(radius)) !=
           hashlib.sha256(f["mean"][:, j].tobytes()).hexdigest()
           for j, radius in enumerate(RADII)):
        raise ValueError("Fixture mean hash differs from bound marker")
    max_mean = max_trace = 0.0
    track12 = own_group = zero_distance = singleton = available = 0
    for i, anchor in enumerate(ids):
        anchor_row = c.capture_row(int(anchor))
        for key in ("group_id", "source_code", "capture_track", "year", "season"):
            if not np.array_equal(f[key][i], c.catalog[key][anchor_row]):
                raise AssertionError(f"Anchor {key} differs for {int(anchor)}")
        for key in ("capture_e", "capture_n"):
            np.testing.assert_allclose(f[key][i], c.catalog[key][anchor_row],
                                       rtol=0, atol=1e-12)
        expected = fixture_summary(c, int(anchor), bank_ids, bank)
        np.testing.assert_allclose(f["source_offset_m"][i],
                                   expected[0]["source_offset_m"], rtol=0, atol=1e-12)
        for j, row in enumerate(expected):
            n = row["donor_count"]
            for key in ("donor_count", "group_count", "source_counts", "track_counts",
                        "own_group_count", "own_group_only", "zero_distance_count",
                        "available", "singleton"):
                if not np.array_equal(f[key][i, j], row[key]):
                    raise AssertionError(f"{key} differs for {int(anchor)} at {RADII[j]} m")
            for key in ("source_weight_mass", "track_weight_mass", "own_group_fraction",
                        "max_group_weight_mass", "group_mass_hhi",
                        "nearest_distance_m", "farthest_distance_m", "ess"):
                np.testing.assert_allclose(f[key][i, j], row[key], atol=1e-12,
                                           rtol=1e-12, equal_nan=True,
                                           err_msg=f"{key}: {int(anchor)} at {RADII[j]} m")
            if n:
                diff = np.max(np.abs(f["mean"][i, j] - row["mean"]))
                td = abs(float(f["trace_variance"][i, j]) - row["trace_variance"])
                max_mean = max(max_mean, float(diff)); max_trace = max(max_trace, td)
                np.testing.assert_allclose(f["mean"][i, j], row["mean"],
                                           atol=1e-12, rtol=1e-12)
                np.testing.assert_allclose(f["trace_variance"][i, j],
                                           row["trace_variance"], atol=1e-12, rtol=1e-12)
                if n == 1 and (float(f["trace_variance"][i, j]) != 0.0 or
                               not bool(f["singleton"][i, j])):
                    raise AssertionError("Singleton must be flagged with zero empirical variance")
            elif not np.isnan(f["mean"][i, j]).all() or \
                    not np.isnan(f["trace_variance"][i, j]):
                raise AssertionError("Zero-donor context must remain missing")
            track12 += int(np.sum(row["track_counts"][1:]))
            own_group += row["own_group_count"]
            zero_distance += row["zero_distance_count"]
            singleton += int(row["singleton"])
            available += int(row["available"])
    return {"schema": "national_a_descriptive_fixture_independent_check/1",
            "status": "PASS", "fixture_rows": len(ids), "radius_comparisons": len(ids) * len(RADII),
            "max_abs_mean_error": max_mean, "max_abs_trace_error": max_trace,
            "track_1_2_donor_occurrences": track12,
            "own_group_donor_occurrences": own_group,
            "zero_distance_donor_occurrences": zero_distance,
            "singleton_contexts": singleton, "available_contexts": available,
            "absent_case_note": "A zero occurrence count means the fixed fixture did not exercise that case; it is not evidence of national absence.",
            "source_paths": {"fixture": str(fixture), "fixture_receipt": str(fixture_receipt),
                             "manifest": str(manifest), "bank_receipt": str(materialized / "bank_receipt.json"),
                             "protocol_freeze": str(freeze_path), "fixture_selection": str(selection_path)},
            "source_sha256": sha(Path(__file__)),
            "elapsed_seconds": time.monotonic() - started,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


def self_test() -> None:
    x = np.zeros((2, AXES), np.float32)
    x[1, 0] = 4
    mean, trace, ess = direct_moments(x)
    assert mean[0] == 2 and trace == 4 and ess == 2
    mean, trace, ess = direct_moments(x[:1])
    assert mean[0] == 0 and trace == 0 and ess == 1
    try:
        direct_moments(x[:0])
    except ValueError:
        pass
    else:
        raise AssertionError("Empty scores entered reducer")
    track = np.array([0, 1, 2, 3, 1, 2], np.int8)
    attachment = np.zeros(6, dtype=[("status", np.int8)])
    attachment["status"] = STATUS["matched"]
    attachment["status"][5] = -1
    fake = SimpleNamespace(
        catalog={"capture_track": track,
                 "score_access": np.array([1, 1, 1, 0, 1, 1], bool),
                 "complete_four_supported": np.ones(6, bool)},
        identity_has_protected_test=np.array([0, 0, 0, 0, 1, 0], bool),
        group_has_protected_test=np.zeros(6, bool),
        attachments={"public": attachment})
    assert safe_donor_mask(fake).tolist() == [True, True, True, False, False, False]
    donor_bank = np.zeros((3, AXES), np.float32)
    donor_bank[:, 0] = [0, 2, 4]
    donor_ids = np.array([20, 30, 40], np.int64)
    fake_route = SimpleNamespace(
        ids=np.array([10, 20, 30, 40], np.int64),
        catalog={"complete_four_supported": np.ones(4, bool),
                 "group_id": np.array([5, 5, 6, 6], np.int64),
                 "source_code": np.array([0, 1, 2, 3], np.int8),
                 "capture_track": np.array([0, 1, 2, 0], np.int8)},
        identity_has_protected_test=np.zeros(4, bool),
        group_has_protected_test=np.zeros(4, bool),
        identity_representative=np.arange(4, dtype=np.int64),
        donor_eligible=np.array([False, True, True, True]),
        attachments={"public": np.zeros(4, dtype=[("status", np.int8)])},
        capture_row=lambda capture_id: 0,
        route=lambda *args, **kwargs: {
            "donor_capture_ids": donor_ids,
            "donor_catalog_rows": np.array([1, 2, 3], np.int32),
            "donor_distance_m": np.array([0.0, 50.0, 500.0]),
            "source_offset_m": 2.5})
    fake_route.attachments["public"]["status"] = STATUS["matched"]
    summary = fixture_summary(fake_route, 10, donor_ids, donor_bank)
    assert summary[0]["donor_count"] == 2
    assert summary[0]["track_counts"].tolist() == [0, 1, 1, 0]
    assert summary[0]["own_group_count"] == 1
    assert summary[0]["zero_distance_count"] == 1
    assert summary[0]["trace_variance"] == 1.0
    assert summary[2]["donor_count"] == 3
    fake_route.route = lambda *args, **kwargs: {
        "donor_capture_ids": donor_ids[:0],
        "donor_catalog_rows": np.empty(0, np.int32),
        "donor_distance_m": np.empty(0, np.float64),
        "source_offset_m": 2.5}
    empty = fixture_summary(fake_route, 10, donor_ids, donor_bank)[0]
    assert not empty["available"] and np.isnan(empty["mean"]).all()
    fake_route.route = lambda *args, **kwargs: {
        "donor_capture_ids": donor_ids[:1],
        "donor_catalog_rows": np.array([1], np.int32),
        "donor_distance_m": np.array([0.0]),
        "source_offset_m": 2.5}
    one = fixture_summary(fake_route, 10, donor_ids, donor_bank)[0]
    assert one["singleton"] and one["own_group_only"] and \
        one["trace_variance"] == 0 and one["ess"] == 1


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path)
    p.add_argument("--fixture", type=Path)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--fixture-receipt", type=Path)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        self_test(); print("synthetic direct-moment checks PASS"); return
    if not all((args.root, args.fixture, args.manifest, args.fixture_receipt)):
        p.error("--root, --fixture, --manifest and --fixture-receipt are required")
    out = args.root / "review/independent_descriptive_fixture_check.json"
    try:
        result = check(args.root, args.fixture, args.manifest, args.fixture_receipt)
    except Exception as exc:
        result = {"schema": "national_a_descriptive_fixture_independent_check/1",
                  "status": "FAIL", "error_type": type(exc).__name__,
                  "error": str(exc), "source_sha256": sha(Path(__file__))}
        if out.exists():
            previous = out.read_bytes()
            archive = out.with_name(out.stem + ".previous_" +
                                    hashlib.sha256(previous).hexdigest()[:12] + ".json")
            if not archive.exists():
                archive.write_bytes(previous)
        tmp = out.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        os.replace(tmp, out)
        raise
    if out.exists() and json.loads(out.read_text()).get("status") == "FAIL":
        previous = out.read_bytes()
        archive = out.with_name(out.stem + ".previous_" +
                                hashlib.sha256(previous).hexdigest()[:12] + ".json")
        if not archive.exists():
            archive.write_bytes(previous)
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, out)
    print(json.dumps({"status": result["status"], "receipt": str(out),
                      "max_abs_mean_error": result["max_abs_mean_error"]}))


if __name__ == "__main__":
    main()
