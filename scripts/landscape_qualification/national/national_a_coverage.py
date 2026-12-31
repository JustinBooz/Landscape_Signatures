"""Metadata-only national Package A observation coverage and field support maps.

Plots are display-only counts of catalogued capture locations in 2 km LV95
bins. They are not area prevalence, interpolation, or candidate regions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

try:
    from .package_a_contexts import PackageAContexts, ROOT, STATUS
except ImportError:
    from package_a_contexts import PackageAContexts, ROOT, STATUS

A = ROOT / "package_a_national_20261231"
RADII = (100, 250, 500, 1000)
TARGET_CATALOG = 2_172_447
TARGET_ANCHORS = 1_298_354
BIN_M = 2000
LV95_BOUNDS = (2_000_000., 3_000_000., 800_000., 1_500_000.)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def identity(path: Path) -> dict:
    s = path.stat()
    return {"device": s.st_dev, "inode": s.st_ino, "bytes": s.st_size}


def save_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def count_by(values: np.ndarray, mask: np.ndarray) -> dict[str, int]:
    unique, counts = np.unique(values[mask], return_counts=True)
    return {str(int(k)): int(v) for k, v in zip(unique, counts)}


def coordinate_valid(e: np.ndarray, n: np.ndarray) -> np.ndarray:
    lo_e, hi_e, lo_n, hi_n = LV95_BOUNDS
    return np.isfinite(e) & np.isfinite(n) & (e >= lo_e) & (e <= hi_e) & (n >= lo_n) & (n <= hi_n)


def display_edges(actual_extent: list[float] | None) -> tuple[np.ndarray, np.ndarray, str]:
    """Use a declared empty-display frame when no catalogued coordinate is valid."""
    if actual_extent is None:
        lo_e, hi_e, lo_n, hi_n = LV95_BOUNDS
        basis = "fixed broad LV95 bounds; no valid observed coordinates"
    else:
        lo_e, hi_e, lo_n, hi_n = actual_extent
        basis = "actual valid catalogued coordinate extent"
    edges_e = np.arange(math.floor(lo_e / BIN_M) * BIN_M,
                        math.ceil(hi_e / BIN_M) * BIN_M + BIN_M, BIN_M)
    edges_n = np.arange(math.floor(lo_n / BIN_M) * BIN_M,
                        math.ceil(hi_n / BIN_M) * BIN_M + BIN_M, BIN_M)
    return edges_e, edges_n, basis


def catalog_accounting(c: PackageAContexts, expected: dict, *, enforce_targets=True) -> tuple[dict, np.ndarray]:
    cat = c.catalog
    n = len(c.ids)
    if enforce_targets and n != TARGET_CATALOG:
        raise ValueError("Catalog row count differs from frozen national census")
    track = cat["capture_track"]
    score = cat["score_access"].astype(bool)
    complete = cat["complete_four_supported"].astype(bool)
    safe = ~c.identity_has_protected_test & ~c.group_has_protected_test
    public = c.attachments["public"]["status"]
    strict = c.attachments["strict"]["status"]
    matched = public == 1
    anchor = score & complete & safe & matched
    primary = (track == 0) & complete & matched & c.donor_eligible
    legacy = (track == 1) & complete & matched & safe & score
    if np.any(anchor & (track == 3)):
        raise PermissionError("Protected test capture in anchor cohort")
    anchor_rows = np.flatnonzero(anchor)
    if enforce_targets and len(anchor_rows) != TARGET_ANCHORS:
        raise ValueError("Anchor count differs from frozen national census")
    stages = {
        "all_panoramas": n, "score_access": int(score.sum()),
        "complete_four": int(complete.sum()), "public_matched": int(matched.sum()),
        "strict_matched": int(np.count_nonzero(strict == 1)),
        "safe_identity_and_group": int(safe.sum()),
        "donor_fit_eligible": int(np.count_nonzero(c.donor_eligible)),
        "score_complete_public": int(np.count_nonzero(score & complete & matched)),
        "score_complete_public_safe": len(anchor_rows),
        "primary_fit": int(primary.sum()),
        "legacy_track1": int(legacy.sum()),
        "primary_strict": int(np.count_nonzero(primary & (strict == 1))),
        "legacy_strict": int(np.count_nonzero(legacy & (strict == 1))),
    }
    for key, value in stages.items():
        if expected["stages"][key] != value:
            raise ValueError(f"Census stage differs: {key}")
    if expected["total"] != n or expected["public_attachment_status"] != count_by(public, np.ones(n, bool)) or \
            expected["strict_attachment_status"] != count_by(strict, np.ones(n, bool)):
        raise ValueError("Catalog or attachment status differs from accepted census")
    by_track = {str(t): int(np.count_nonzero(track == t)) for t in range(4)}
    for t in range(4):
        gates = {"all_panoramas": np.ones(n, bool), "score_access": score,
                 "complete_four": complete, "public_matched": matched,
                 "strict_matched": strict == 1, "safe_identity_and_group": safe,
                 "donor_fit_eligible": c.donor_eligible,
                 "score_complete_public": score & complete & matched,
                 "score_complete_public_safe": anchor, "primary_fit": primary,
                 "legacy_track1": legacy, "primary_strict": primary & (strict == 1),
                 "legacy_strict": legacy & (strict == 1)}
        if any(expected["by_track"][str(t)][key] != int(np.count_nonzero((track == t) & mask))
               for key, mask in gates.items()):
            raise ValueError(f"Protected track {t} differs from accepted census")
    if expected["source_complete_public_safe"] != count_by(cat["source_code"], anchor):
        raise ValueError("Anchor source composition differs from accepted census")
    if expected["source_primary"] != count_by(cat["source_code"], primary) or \
            expected["source_legacy_track1"] != count_by(cat["source_code"], legacy) or \
            expected["source_track_complete_public_safe"] != {
                str(t): count_by(cat["source_code"], anchor & (track == t)) for t in range(4)}:
        raise ValueError("Track/source cohort differs from accepted census")
    excluded = {
        "protected_test_track3": int(np.count_nonzero(~score)),
        "score_accessible_incomplete_four": int(np.count_nonzero(score & ~complete)),
        "complete_score_unsafe_identity_or_group": int(np.count_nonzero(score & complete & ~safe)),
        "complete_score_safe_public_unmatched": int(np.count_nonzero(score & complete & safe & ~matched)),
        "eligible_public_anchors": len(anchor_rows),
    }
    if sum(excluded.values()) != n:
        raise ValueError("Sequential exclusions do not partition catalog")
    e, north = cat["capture_e"], cat["capture_n"]
    valid = coordinate_valid(e, north)
    extent = [float(np.min(e[valid])), float(np.max(e[valid])),
              float(np.min(north[valid])), float(np.max(north[valid]))] if valid.any() else None
    result = {
        "catalog_rows": n, "eligible_anchor_count": len(anchor_rows),
        "stage_counts": stages, "sequential_exclusions": excluded,
        "catalog_by_track": by_track,
        "catalog_by_source": count_by(cat["source_code"], np.ones(n, bool)),
        "anchors_by_track": count_by(track, anchor),
        "anchors_by_source": count_by(cat["source_code"], anchor),
        "anchors_by_source_track": {str(t): count_by(cat["source_code"], anchor & (track == t)) for t in range(4)},
        "public_attachment_status": count_by(public, np.ones(n, bool)),
        "strict_attachment_status": count_by(strict, np.ones(n, bool)),
        "attachment_status_codes": STATUS,
        "public_attachment_status_by_track": {str(t): count_by(public, track == t) for t in range(4)},
        "public_attachment_status_by_source": {str(s): count_by(public, cat["source_code"] == s) for s in range(4)},
        "strict_attachment_status_by_track": {str(t): count_by(strict, track == t) for t in range(4)},
        "strict_attachment_status_by_source": {str(s): count_by(strict, cat["source_code"] == s) for s in range(4)},
        "sequential_exclusions_by_track": {
            str(t): {
                "protected_test_track3": int(np.count_nonzero((track == t) & ~score)),
                "score_accessible_incomplete_four": int(np.count_nonzero((track == t) & score & ~complete)),
                "complete_score_unsafe_identity_or_group": int(np.count_nonzero((track == t) & score & complete & ~safe)),
                "complete_score_safe_public_unmatched": int(np.count_nonzero((track == t) & score & complete & safe & ~matched)),
                "eligible_public_anchors": int(np.count_nonzero((track == t) & anchor)),
            } for t in range(4)},
        "sequential_exclusions_by_source": {
            str(s): {
                "protected_test_track3": int(np.count_nonzero((cat["source_code"] == s) & ~score)),
                "score_accessible_incomplete_four": int(np.count_nonzero((cat["source_code"] == s) & score & ~complete)),
                "complete_score_unsafe_identity_or_group": int(np.count_nonzero((cat["source_code"] == s) & score & complete & ~safe)),
                "complete_score_safe_public_unmatched": int(np.count_nonzero((cat["source_code"] == s) & score & complete & safe & ~matched)),
                "eligible_public_anchors": int(np.count_nonzero((cat["source_code"] == s) & anchor)),
            } for s in range(4)},
        "coordinate_rule": "finite E/N within broad EPSG:2056 plausibility bounds E 2,000,000..3,000,000; N 800,000..1,500,000 m",
        "coordinate_valid_catalog": int(valid.sum()),
        "coordinate_invalid_catalog": int(n - valid.sum()),
        "coordinate_valid_anchors": int(np.count_nonzero(valid & anchor)),
        "coordinate_invalid_anchors": int(np.count_nonzero(~valid & anchor)),
        "coordinate_valid_by_track": {str(t): int(np.count_nonzero(valid & (track == t))) for t in range(4)},
        "coordinate_valid_by_source": {str(s): int(np.count_nonzero(valid & (cat["source_code"] == s))) for s in range(4)},
        "actual_valid_extent_en_m": extent,
        "unique_catalog_groups": int(len(np.unique(cat["group_id"]))),
        "unique_anchor_groups": int(len(np.unique(cat["group_id"][anchor]))),
    }
    return result, anchor_rows


def new_support_counts() -> dict:
    return {str(r): {"supported": 0, "unsupported": 0, "under_8_donors": 0,
                     "under_2_groups_given_8_donors": 0,
                     "supported_by_source": {str(s): 0 for s in range(4)},
                     "supported_by_track": {str(t): 0 for t in range(3)},
                     "coordinate_valid_supported": 0,
                     "coordinate_valid_unsupported": 0} for r in RADII}


def add_field_chunk(counts: dict, packet: dict, source: np.ndarray, track: np.ndarray,
                    valid: np.ndarray) -> None:
    n = len(source)
    supported = np.asarray(packet["supported"])
    donors = np.asarray(packet["donor_count"])
    groups = np.asarray(packet["group_count"])
    if supported.shape != (n, 4) or donors.shape != (n, 4) or groups.shape != (n, 4) or \
            supported.dtype != np.bool_ or np.any(donors < 0) or np.any(groups < 0) or \
            np.any(groups > donors) or not np.array_equal(supported, (donors >= 8) & (groups >= 2)):
        raise ValueError("Field support/count schema or >=8/>=2 rule differs")
    if not np.isin(source, range(4)).all() or not np.isin(track, range(3)).all():
        raise ValueError("Invalid source or protected track in field chunk")
    for j, radius in enumerate(RADII):
        slot = counts[str(radius)]
        yes = supported[:, j]
        slot["supported"] += int(yes.sum())
        slot["unsupported"] += int(n - yes.sum())
        slot["under_8_donors"] += int(np.count_nonzero(donors[:, j] < 8))
        slot["under_2_groups_given_8_donors"] += int(np.count_nonzero((donors[:, j] >= 8) & (groups[:, j] < 2)))
        slot["coordinate_valid_supported"] += int(np.count_nonzero(valid & yes))
        slot["coordinate_valid_unsupported"] += int(np.count_nonzero(valid & ~yes))
        for code in range(4):
            slot["supported_by_source"][str(code)] += int(np.count_nonzero(yes & (source == code)))
        for code in range(3):
            slot["supported_by_track"][str(code)] += int(np.count_nonzero(yes & (track == code)))


def _plot_panels(path: Path, panels: list[tuple[str, np.ndarray]], e: np.ndarray,
                 north: np.ndarray, valid: np.ndarray, edges_e: np.ndarray,
                 edges_n: np.ndarray, *, columns: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    rows = math.ceil(len(panels) / columns)
    hist = [np.histogram2d(e[valid & mask], north[valid & mask],
                           bins=(edges_e, edges_n))[0].T for _, mask in panels]
    top = max(2., max(float(h.max(initial=0)) for h in hist))
    fig, axes = plt.subplots(rows, columns, figsize=(5 * columns, 4.5 * rows), squeeze=False,
                             constrained_layout=True)
    for ax, ((label, _), h) in zip(axes.flat, zip(panels, hist)):
        image = ax.imshow(np.ma.masked_equal(h, 0), origin="lower", interpolation="nearest",
                          extent=(edges_e[0], edges_e[-1], edges_n[0], edges_n[-1]),
                          cmap="viridis", norm=LogNorm(vmin=1, vmax=top), aspect="equal")
        ax.set_title(label)
        ax.set_xlabel("LV95 E (m)")
        ax.set_ylabel("LV95 N (m)")
        fig.colorbar(image, ax=ax, label=f"captures / {BIN_M // 1000} km display bin", shrink=.78)
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    fig.suptitle("EPSG:2056 catalogued observation locations; empty bins transparent. No area inference.")
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run(root: Path, a: Path, output: Path) -> dict:
    root, a, output = Path(root), Path(a), Path(output)
    materialized = a / "materialized"
    bpath = materialized / "binding.json"
    b = json.loads(bpath.read_text())
    bsha = sha(bpath)
    freeze = json.loads((a / "protocol_freeze.json").read_text())
    protocol = Path(__file__).resolve().parents[3] / "v2/package_a_national_protocol_20261231.md"
    if freeze.get("protocol_sha256") != sha(protocol) or b.get("protocol_sha256") != sha(protocol) or \
            b.get("protocol_freeze_sha256") != sha(a / "protocol_freeze.json") or \
            b.get("source_code_sha256") != sha(Path(__file__).with_name("national_a_materialize.py")) or \
            b.get("radii_m") != list(RADII) or b.get("anchor_count") != TARGET_ANCHORS:
        raise ValueError("Frozen materialization/protocol binding differs")
    status = json.loads((materialized / "status.json").read_text())
    bank_receipt = json.loads((materialized / "bank_receipt.json").read_text())
    if status.get("schema") != "national_a_contexts_status/1" or status.get("complete") is not True or \
            status.get("fixture") is not False or status.get("binding_sha256") != bsha or \
            status.get("rows_completed") != TARGET_ANCHORS or \
            bank_receipt.get("status") != "complete" or bank_receipt.get("binding_sha256") != bsha or \
            bank_receipt.get("bank_identity") != identity(materialized / "bank.npy"):
        raise ValueError("Field status or bank is incomplete/unbound")
    feasibility = json.loads((a / "feasibility/national_a_feasibility.json").read_text())
    c = PackageAContexts(root, modes=("public", "strict"))
    if feasibility["cohort"]["binding"] != c.binding or b.get("catalog_binding") != c.binding:
        raise ValueError("Catalog binding differs from feasibility/materialization")
    catalog, anchor_rows = catalog_accounting(c, feasibility["census"])
    anchors = np.load(materialized / "anchors.npy", mmap_mode="r", allow_pickle=False)
    if anchors.dtype != np.int64 or anchors.shape != (TARGET_ANCHORS,) or \
            not np.array_equal(anchors, c.ids[anchor_rows]) or \
            hashlib.sha256(anchors.tobytes()).hexdigest() != b.get("anchor_ids_sha256"):
        raise ValueError("Completed anchor roster differs from bound census")
    counts = new_support_counts()
    support = np.zeros((TARGET_ANCHORS, 4), bool)
    chunks = materialized / "chunks"
    expected_chunks = math.ceil(TARGET_ANCHORS / int(b["chunk_size"]))
    markers = sorted(chunks.glob("chunk_*.json"))
    packets = sorted(chunks.glob("chunk_*.npz"))
    if len(markers) != expected_chunks or len(packets) != expected_chunks:
        raise ValueError("Missing or extra field chunks")
    marker_support = np.zeros(4, np.int64)
    for i, (marker_path, packet_path) in enumerate(zip(markers, packets)):
        if marker_path.name != f"chunk_{i:06d}.json" or packet_path.name != f"chunk_{i:06d}.npz":
            raise ValueError("Noncontiguous field chunk names")
        marker = json.loads(marker_path.read_text())
        start = i * int(b["chunk_size"])
        stop = min(start + int(b["chunk_size"]), TARGET_ANCHORS)
        ids = np.asarray(anchors[start:stop], np.int64)
        if marker.get("schema") != "national_a_context_chunk/1" or marker.get("fixture") is not False or \
                marker.get("index") != i or marker.get("start") != start or marker.get("stop") != stop or \
                marker.get("rows") != stop - start or marker.get("binding_sha256") != bsha or \
                marker.get("anchor_ids_sha256") != hashlib.sha256(ids.tobytes()).hexdigest() or \
                marker.get("metadata_identity") != identity(packet_path) or \
                marker.get("metadata_sha256") != sha(packet_path) or \
                any(marker.get("mean_file_identities", {}).get(str(r)) != identity(materialized / f"means_{r}.npy")
                    for r in RADII):
            raise ValueError(f"Field chunk receipt differs: {marker_path}")
        rows = anchor_rows[start:stop]
        with np.load(packet_path, allow_pickle=False) as packet:
            if not np.array_equal(packet["capture_id"], ids) or \
                    not np.array_equal(packet["source_code"], c.catalog["source_code"][rows]) or \
                    not np.array_equal(packet["capture_track"], c.catalog["capture_track"][rows]) or \
                    not np.array_equal(packet["group_id"], c.catalog["group_id"][rows]) or \
                    not np.array_equal(packet["capture_e"], c.catalog["capture_e"][rows]) or \
                    not np.array_equal(packet["capture_n"], c.catalog["capture_n"][rows]):
                raise ValueError(f"Field metadata row differs: {packet_path}")
            fields = {key: packet[key] for key in ("supported", "donor_count", "group_count")}
        support[start:stop] = fields["supported"]
        marker_support += fields["supported"].sum(axis=0)
        add_field_chunk(counts, fields, c.catalog["source_code"][rows],
                        c.catalog["capture_track"][rows], coordinate_valid(c.catalog["capture_e"][rows], c.catalog["capture_n"][rows]))
        if marker.get("supported_per_radius") != fields["supported"].sum(axis=0).astype(int).tolist():
            raise ValueError("Field receipt support count differs")
    if status.get("chunks_completed") != expected_chunks or \
            status.get("supported_per_radius") != marker_support.astype(int).tolist() or \
            any(counts[str(r)]["supported"] + counts[str(r)]["unsupported"] != TARGET_ANCHORS for r in RADII):
        raise ValueError("Completed status does not reconcile field support")
    e, north = c.catalog["capture_e"], c.catalog["capture_n"]
    valid = coordinate_valid(e, north)
    edges_e, edges_n, display_extent_basis = display_edges(catalog["actual_valid_extent_en_m"])
    anchor_mask = np.zeros(len(c.ids), bool)
    anchor_mask[anchor_rows] = True
    output.mkdir(parents=True, exist_ok=True)
    _plot_panels(output / "catalogue_coverage_epsg2056.png",
                 [("All catalogued panoramas", np.ones(len(c.ids), bool)),
                  ("Score-accessible", c.catalog["score_access"].astype(bool)),
                  ("Eligible public anchors", anchor_mask)], e, north, valid, edges_e, edges_n, columns=3)
    panels = []
    for j, r in enumerate(RADII):
        mask = np.zeros(len(c.ids), bool)
        mask[anchor_rows] = support[:, j]
        panels.append((f"{r} m supported anchors", mask))
    for j, r in enumerate(RADII):
        mask = np.zeros(len(c.ids), bool)
        mask[anchor_rows] = ~support[:, j]
        panels.append((f"{r} m unsupported anchors", mask))
    _plot_panels(output / "field_support_epsg2056.png", panels, e, north, valid, edges_e, edges_n, columns=4)
    result = {"schema": "national_a_coverage/1", "status": "complete", "epsg": 2056,
              "materialization_binding_sha256": bsha, "catalog_binding": c.binding,
              "feasibility_sha256": sha(a / "feasibility/national_a_feasibility.json"),
              "status_sha256": sha(materialized / "status.json"),
              "bin_m": BIN_M, "display_bin_rule": "capture counts at original LV95 observation coordinates; no interpolation",
              "display_extent_basis": display_extent_basis,
              "display_extent_en_m": [float(edges_e[0]), float(edges_e[-1]),
                                      float(edges_n[0]), float(edges_n[-1])],
              "catalog": catalog, "field_support": counts,
              "plots": {name: {"sha256": sha(output / name), "bytes": (output / name).stat().st_size}
                        for name in ("catalogue_coverage_epsg2056.png", "field_support_epsg2056.png")},
              "limitations": ["Capture density is not land-area prevalence or independent human experience.",
                              "Recorded groups are dependence identifiers, not verified acquisition campaigns.",
                              "Display-only 2 km bins are not an aggregation scale for landscape signatures or regions.",
                              "Blank bins mean no catalogued observation, not absence of a visual quality.",
                              "Protected track 3 contributes metadata counts/locations only; no protected score is opened."]}
    save_json(output / "coverage_support.json", result)
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT, help="Bound national conditioner root")
    p.add_argument("--national", type=Path, default=A, help="Package A national root")
    p.add_argument("--output", type=Path, default=None, help="Coverage output directory")
    args = p.parse_args()
    result = run(args.root, args.national, args.output or args.national / "coverage")
    print(json.dumps({"status": result["status"], "output": str(args.output or args.national / "coverage"),
                      "anchors": result["catalog"]["eligible_anchor_count"]}))


if __name__ == "__main__":
    main()
