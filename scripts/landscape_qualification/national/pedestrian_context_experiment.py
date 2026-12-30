"""Finite metadata-only Biel pedestrian-versus-Euclidean support pilot.

No image features are read. The output describes source support and operator
overlap, not pedestrian exposure, representation effects, or scientific validity.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import time
from typing import Iterable

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from pedestrian_network import (Attachment, Mode, PedestrianNetwork,
                                blocked_nodes_from_geojson, edges_from_geojson)


SCALES_M = (5, 10, 25, 50, 100, 200, 400, 800, 1600, 3200)
SEED = 20261230
MAX_TARGETS = 128
ARMS = ((Mode.PUBLIC, 10.0, "primary_public_10m"),
        (Mode.PUBLIC, 20.0, "offset_sensitivity_public_20m"),
        (Mode.STRICT, 10.0, "access_sensitivity_strict_10m"),
        (Mode.STRICT, 20.0, "joint_sensitivity_strict_20m"))
CONFIG = {"schema": "pedestrian_support_pilot/1", "scales_m": SCALES_M,
          "seed": SEED, "max_targets": MAX_TARGETS, "arms": [(m.value, o, n) for m, o, n in ARMS],
          "ambiguity_margin_m": 1.0, "junction_tolerance_m": 0.05,
          "adjacent_same_way_equivalence_m": 3.0,
          "coordinate_duplicate_tolerance_m": 0.0,
          "self_exclusion_tolerance_m": 1e-6,
          "rung_interpretation": "5m and 10m are attachment-scale support counts only",
          "eligibility": "eligible_provider_pano_parent or eligible_explicit_mapillary_spherical_camera; core; dev; exact coordinate; no conflict",
          "provider_family": "mapillary_pano and mapillary_pano_ch count as mapillary"}


@dataclass(frozen=True)
class Site:
    site_id: str
    x: float
    y: float
    parent_ids: tuple[str, ...]
    providers: tuple[str, ...]
    core: bool


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_sites(parent_csv: Path) -> tuple[list[Site], dict[str, int]]:
    """Use only exact parent IDs and coordinates; reject mixed/uncertain rows."""
    groups = defaultdict(lambda: {"parents": [], "providers": set(), "core": False})
    counts = Counter()
    with parent_csv.open(newline="") as stream:
        for row in csv.DictReader(stream):
            counts["parent_rows"] += 1
            if row["eligibility_basis"] not in (
                    "eligible_provider_pano_parent", "eligible_explicit_mapillary_spherical_camera"):
                counts["ineligible_basis"] += 1
                continue
            if row["coordinate_conflict_over_10m"].lower() == "true":
                counts["coordinate_conflict"] += 1
                continue
            regions = json.loads(row["regions"])
            splits = json.loads(row["spatial_splits"])
            coords = json.loads(row["exact_lv95_locations_m"])
            if len(regions) != 1 or len(splits) != 1 or len(coords) != 1:
                counts["mixed_region_split_or_coordinate"] += 1
                continue
            region, split = next(iter(regions)), next(iter(splits))
            if split != "dev" or region not in ("core", "context"):
                counts["excluded_split_or_region"] += 1
                continue
            x, y = map(float, coords[0])
            if not math.isfinite(x) or not math.isfinite(y):
                counts["nonfinite_coordinate"] += 1
                continue
            # Exact equality only: never merge positions merely because <10 m.
            group = groups[(x, y)]
            group["parents"].append(f"{row['source']}:{row['pano_id']}")
            provider = "mapillary" if row["source"] in ("mapillary_pano", "mapillary_pano_ch") else row["source"]
            group["providers"].add(provider)
            group["core"] |= region == "core"
            counts["eligible_parents"] += 1
    sites = []
    for index, ((x, y), group) in enumerate(sorted(groups.items())):
        sites.append(Site(f"site_{index:06d}", x, y,
                          tuple(sorted(group["parents"])),
                          tuple(sorted(group["providers"])), group["core"]))
    counts["eligible_sites"] = len(sites)
    counts["core_sites"] = sum(site.core for site in sites)
    counts["exact_coordinate_duplicate_parents"] = counts["eligible_parents"] - len(sites)
    return sites, dict(counts)


def select_targets(sites: list[Site], *, count: int = MAX_TARGETS,
                   seed: int = SEED) -> list[int]:
    """Outcome-blind farthest-point selection, O(count * core sites), no N×N array."""
    core = np.asarray([i for i, site in enumerate(sites) if site.core], dtype=np.int64)
    if not len(core):
        return []
    coords = np.asarray([(sites[i].x, sites[i].y) for i in core], dtype=np.float64)
    rng = np.random.default_rng(seed)
    chosen_local = [int(rng.integers(len(core)))]
    nearest_sq = np.sum((coords - coords[chosen_local[0]]) ** 2, axis=1)
    nearest_sq[chosen_local[0]] = -1
    for _ in range(min(count, len(core)) - 1):
        next_local = int(np.argmax(nearest_sq))
        chosen_local.append(next_local)
        dist_sq = np.sum((coords - coords[next_local]) ** 2, axis=1)
        nearest_sq = np.minimum(nearest_sq, dist_sq)
        nearest_sq[chosen_local] = -1
    return [int(core[i]) for i in chosen_local]


def _projection_row(site: Site, arm: str, attachment: Attachment) -> dict:
    p = attachment.projection
    return {"arm": arm, "site_id": site.site_id, "x": site.x, "y": site.y,
            "core": site.core, "parent_ids_json": json.dumps(site.parent_ids),
            "providers_json": json.dumps(site.providers), "parent_count": len(site.parent_ids),
            "status": attachment.status, "edge_id": p.edge_id if p else None,
            "projected_x": p.x if p else None, "projected_y": p.y if p else None,
            "measure_m": p.measure_m if p else None, "offset_m": p.offset_m if p else None,
            "edge_access": p.access.value if p else None,
            "alternative_edge_ids_json": json.dumps([q.edge_id for q in attachment.alternatives])}


def _write_parquet(path: Path, rows: Iterable[dict]) -> None:
    materialized = list(rows)
    if not materialized:
        raise ValueError(f"cannot infer an empty Parquet schema: {path}")
    # Some target rows are unsupported and have fewer diagnostics; retain the
    # full union of fields even when the first row is unsupported.
    fields = sorted({key for row in materialized for key in row})
    pq.write_table(pa.Table.from_pylist([{key: row.get(key) for key in fields}
                                        for row in materialized]), path, compression="zstd")


def _quantiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"min": None, "p50": None, "p90": None, "max": None}
    return {"min": float(min(values)), "p50": float(np.median(values)),
            "p90": float(np.quantile(values, 0.9)), "max": float(max(values))}


def _summary_row(target: Site, arm: str, scale: int, euc_ids: set[int],
                 net_ids: set[int], pairs: dict[int, tuple[float, float | None]],
                 sites: list[Site]) -> dict:
    overlap = euc_ids & net_ids
    union = euc_ids | net_ids
    target_providers = set(target.providers)

    def provider_counts(ids: set[int]) -> tuple[int, int]:
        same = sum(bool(target_providers & set(sites[i].providers)) for i in ids)
        cross = sum(bool(set(sites[i].providers) - target_providers) for i in ids)
        return same, cross  # mixed-provider sites may contribute to both counts

    es, ec = provider_counts(euc_ids)
    ns, nc = provider_counts(net_ids)
    eq = _quantiles([pairs[i][0] for i in euc_ids])
    nq = _quantiles([pairs[i][1] for i in net_ids if pairs[i][1] is not None])
    neq = _quantiles([pairs[i][0] for i in net_ids])
    return {"arm": arm, "target_site_id": target.site_id, "scale_m": scale,
            "euclidean_site_count": len(euc_ids), "network_site_count": len(net_ids),
            "intersection_count": len(overlap), "union_count": len(union),
            "jaccard": len(overlap) / len(union) if union else None,
            "euclidean_same_provider_sites": es, "euclidean_cross_provider_sites": ec,
            "network_same_provider_sites": ns, "network_cross_provider_sites": nc,
            "euclidean_distance_min_m": eq["min"], "euclidean_distance_p50_m": eq["p50"],
            "euclidean_distance_p90_m": eq["p90"], "euclidean_distance_max_m": eq["max"],
            "network_distance_min_m": nq["min"], "network_distance_p50_m": nq["p50"],
            "network_distance_p90_m": nq["p90"], "network_distance_max_m": nq["max"],
            "network_contributor_euclidean_p50_m": neq["p50"],
            "network_contributor_euclidean_p90_m": neq["p90"]}


def _edge_components(edges, blocked: set[str], mode: Mode) -> dict[str, int]:
    """Undirected component inventory over admitted edges, with blocked junctions cut."""
    admitted = {edge.edge_id: edge for edge in edges if PedestrianNetwork._admitted(edge, mode)}
    parent = {edge_id: edge_id for edge_id in admitted}

    def find(edge_id):
        while parent[edge_id] != edge_id:
            parent[edge_id] = parent[parent[edge_id]]
            edge_id = parent[edge_id]
        return edge_id

    by_node = defaultdict(list)
    for edge in admitted.values():
        for node in (edge.start_node, edge.end_node):
            if node not in blocked:
                by_node[node].append(edge.edge_id)
    for incident in by_node.values():
        first = incident[0]
        for edge_id in incident[1:]:
            parent[find(edge_id)] = find(first)
    sizes = Counter(find(edge_id) for edge_id in admitted)
    return {"component_count": len(sizes), "largest_component_edges": max(sizes.values(), default=0),
            "admitted_edges": len(admitted), "isolated_edge_components": sum(n == 1 for n in sizes.values())}


def _source_tables(edges, nodes_geojson: Path, blocked: set[str]) -> dict:
    length_by_reason = defaultdict(lambda: {"edges": 0, "length_m": 0.0})
    direction_counts = Counter()
    for edge in edges:
        reason = str(edge.metadata.get("classification_reason", "(missing)"))
        key = f"{edge.access.value}|{reason}"
        length_by_reason[key]["edges"] += 1
        length_by_reason[key]["length_m"] += edge.geometry.length
        direction_counts[edge.foot_direction.value] += 1
    nodes = json.loads(nodes_geojson.read_text())
    barrier_counts = Counter()
    for feature in nodes["features"]:
        props = feature["properties"]
        barrier_counts[f"{props.get('barrier_status', '(missing)')}|{props.get('barrier', '(missing)')}"] += 1
    return {"length_by_classification_reason": dict(length_by_reason),
            "foot_direction_counts": dict(direction_counts),
            "barrier_status_and_tag_counts": dict(barrier_counts),
            "components_primary_barriers_blocked": {mode.value: _edge_components(edges, blocked, mode)
                                                   for mode in (Mode.PUBLIC, Mode.STRICT)},
            "components_unknown_barriers_passable": {
                mode.value: _edge_components(edges,
                    blocked_nodes_from_geojson(nodes_geojson, blocked_statuses=frozenset({"blocked"})), mode)
                for mode in (Mode.PUBLIC, Mode.STRICT)}}


def run(parent_csv: Path, edges_geojson: Path, nodes_geojson: Path,
        output_root: Path, *, max_targets: int = MAX_TARGETS,
        census_receipt: Path | None = None, graph_manifest: Path | None = None) -> Path:
    if max_targets < 1 or max_targets > MAX_TARGETS:
        raise ValueError(f"max_targets must be 1..{MAX_TARGETS}")
    started = time.monotonic()
    source_paths = [("parent_csv", parent_csv), ("edges_geojson", edges_geojson),
                    ("nodes_geojson", nodes_geojson)]
    if census_receipt is not None:
        source_paths.append(("census_receipt", census_receipt))
    if graph_manifest is not None:
        source_paths.append(("graph_manifest", graph_manifest))
    inputs = {name: {"path": str(path.resolve()), "bytes": path.stat().st_size,
                     "sha256": _sha256_file(path)}
              for name, path in source_paths}
    code_files = (Path(__file__), Path(__file__).with_name("pedestrian_network.py"))
    config = {**CONFIG, "max_targets_actual": max_targets,
              "code_sha256": {path.name: _sha256_file(path) for path in code_files}}
    binding = hashlib.sha256(json.dumps({"inputs": inputs, "config": config},
                                        sort_keys=True).encode()).hexdigest()
    output_root.mkdir(parents=True, exist_ok=True)
    result_dir = output_root / f"run_{binding[:16]}"
    manifest_path = result_dir / "manifest.json"
    if manifest_path.exists():
        prior = json.loads(manifest_path.read_text())
        if prior.get("binding_sha256") == binding and prior.get("complete") is True:
            return result_dir
        raise RuntimeError(f"existing run directory has incomplete or conflicting manifest: {result_dir}")
    if result_dir.exists():
        raise RuntimeError(f"existing run directory is incomplete: {result_dir}")
    temp_dir = output_root / f".run_{binding[:16]}_{os.getpid()}.partial"
    if temp_dir.exists():
        raise RuntimeError(f"temporary run directory already exists: {temp_dir}")
    temp_dir.mkdir()
    try:
        sites, census = load_sites(parent_csv)
        if not sites or not census["core_sites"]:
            raise ValueError("no eligible core development sites")
        targets = select_targets(sites, count=max_targets)
        edges = edges_from_geojson(edges_geojson)
        blocked = blocked_nodes_from_geojson(nodes_geojson)
        network = PedestrianNetwork(edges, blocked_node_ids=blocked)
        site_xy = np.asarray([(s.x, s.y) for s in sites], dtype=np.float64)
        spatial_tree = cKDTree(site_xy)
        _write_parquet(temp_dir / "sites.parquet", (asdict(s) for s in sites))
        _write_parquet(temp_dir / "targets.parquet", (
            {"rank": rank, **asdict(sites[index])} for rank, index in enumerate(targets)))
        arm_receipts = {}
        all_attachment_rows = []
        summary_rows = []
        arm_attachments = {}
        legacy_status_counts = {}
        for mode, max_offset, arm in ARMS:
            arm_attachments[arm] = [network.project(
                site.site_id, site.x, site.y, mode=mode, max_offset_m=max_offset,
                ambiguity_margin_m=CONFIG["ambiguity_margin_m"],
                junction_tolerance_m=CONFIG["junction_tolerance_m"],
                adjacent_way_equivalence_m=CONFIG["adjacent_same_way_equivalence_m"])
                for site in sites]
            legacy_status_counts[arm] = dict(Counter(network.project(
                site.site_id, site.x, site.y, mode=mode, max_offset_m=max_offset,
                ambiguity_margin_m=CONFIG["ambiguity_margin_m"],
                junction_tolerance_m=CONFIG["junction_tolerance_m"],
                adjacent_way_equivalence_m=0).status for site in sites))
        common_by_offset = {}
        for offset in (10, 20):
            public = arm_attachments[f"primary_public_{offset}m" if offset == 10
                                     else f"offset_sensitivity_public_{offset}m"]
            strict = arm_attachments[f"access_sensitivity_strict_{offset}m" if offset == 10
                                     else f"joint_sensitivity_strict_{offset}m"]
            common_by_offset[offset] = {i for i, (a, b) in enumerate(zip(public, strict))
                                        if a.status == "matched" and b.status == "matched"}
        pair_writer = None
        pair_schema = pa.schema([("arm", pa.string()), ("target_rank", pa.int64()),
                                 ("target_site_id", pa.string()),
                                 ("contributor_site_id", pa.string()),
                                 ("euclidean_m", pa.float64()),
                                 ("network_m", pa.float64()),
                                 ("target_providers_json", pa.string()),
                                 ("contributor_providers_json", pa.string()),
                                 ("contributor_parent_count", pa.int64())])
        try:
            for mode, max_offset, arm in ARMS:
                attachments = arm_attachments[arm]
                common_indices = common_by_offset[int(max_offset)]
                all_attachment_rows.extend(_projection_row(site, arm, att)
                                           for site, att in zip(sites, attachments))
                status_counts = dict(Counter(att.status for att in attachments))
                prepared = network.index_attachments(attachments, mode=mode)
                matched_indices = {i for i, att in enumerate(attachments) if att.status == "matched"}
                id_to_index = {site.site_id: i for i, site in enumerate(sites)}
                target_status = Counter()
                pair_count = 0
                for target_rank, ti in enumerate(targets):
                    target = sites[ti]
                    att = attachments[ti]
                    target_status[att.status] += 1
                    if att.status != "matched":
                        for population in ("arm_attached", "public_strict_common"):
                            for scale in SCALES_M:
                                summary_rows.append({"arm": arm, "target_site_id": target.site_id,
                                                     "scale_m": scale, "population": population,
                                                     "target_status": att.status,
                                                     **{k: None for k in ("euclidean_site_count", "network_site_count",
                                                        "intersection_count", "union_count", "jaccard")}})
                        continue
                    nearby = spatial_tree.query_ball_point(site_xy[ti], max(SCALES_M))
                    euc = {i: float(np.linalg.norm(site_xy[i] - site_xy[ti]))
                           for i in nearby if i in matched_indices and i != ti and
                           np.linalg.norm(site_xy[i] - site_xy[ti]) > CONFIG["self_exclusion_tolerance_m"]}
                    net_raw = network.neighborhood(att, prepared, mode=mode,
                                                   max_distance_m=max(SCALES_M))
                    net = {id_to_index[site_id]: float(distance)
                           for site_id, distance in net_raw.items()
                           if id_to_index[site_id] != ti and
                           np.linalg.norm(site_xy[id_to_index[site_id]] - site_xy[ti]) >
                           CONFIG["self_exclusion_tolerance_m"]}
                    union = sorted(set(euc) | set(net))
                    pair_rows = [{"arm": arm, "target_rank": target_rank,
                                  "target_site_id": target.site_id, "contributor_site_id": sites[i].site_id,
                                  "euclidean_m": float(np.linalg.norm(site_xy[i] - site_xy[ti])),
                                  "network_m": net.get(i), "target_providers_json": json.dumps(target.providers),
                                  "contributor_providers_json": json.dumps(sites[i].providers),
                                  "contributor_parent_count": len(sites[i].parent_ids)}
                                 for i in union]
                    if pair_rows:
                        table = pa.Table.from_pylist(pair_rows, schema=pair_schema)
                        if pair_writer is None:
                            pair_writer = pq.ParquetWriter(temp_dir / "sparse_pairs.parquet",
                                                           pair_schema, compression="zstd")
                        pair_writer.write_table(table)
                    pair_count += len(pair_rows)
                    pairs = {i: (float(np.linalg.norm(site_xy[i] - site_xy[ti])), net.get(i))
                             for i in union}
                    for population, pool in (("arm_attached", matched_indices),
                                             ("public_strict_common", common_indices)):
                        for scale in SCALES_M:
                            if ti not in pool:
                                summary_rows.append({"arm": arm, "target_site_id": target.site_id,
                                                     "scale_m": scale, "population": population,
                                                     "target_status": "not_common_attached"})
                                continue
                            euc_ids = {i for i, d in euc.items() if i in pool and d <= scale}
                            net_ids = {i for i, d in net.items() if i in pool and d <= scale}
                            row = _summary_row(target, arm, scale, euc_ids, net_ids, pairs, sites)
                            row["target_status"] = "matched"
                            row["population"] = population
                            summary_rows.append(row)
                arm_receipts[arm] = {"mode": mode.value, "max_offset_m": max_offset,
                                     "attachment_status_counts": status_counts,
                                     "legacy_endpoint_only_status_counts": legacy_status_counts[arm],
                                     "target_status_counts": dict(target_status),
                                     "common_attached_site_count": len(common_indices),
                                     "common_attached_target_count": sum(i in common_indices for i in targets),
                                     "sparse_pair_rows": pair_count}
        finally:
            if pair_writer is not None:
                pair_writer.close()
        if pair_writer is None:
            pq.write_table(pa.Table.from_pylist([], schema=pair_schema),
                           temp_dir / "sparse_pairs.parquet", compression="zstd")
        _write_parquet(temp_dir / "attachments.parquet", all_attachment_rows)
        _write_parquet(temp_dir / "scale_support.parquet", summary_rows)
        source_tables = _source_tables(edges, nodes_geojson, blocked)
        manifest = {"complete": True, "binding_sha256": binding, "inputs": inputs,
                    "config": config, "population": census, "network": {"edge_count": len(edges),
                    "blocked_node_count": len(blocked), **source_tables}, "target_count": len(targets),
                    "arms": arm_receipts, "elapsed_seconds": time.monotonic() - started,
                    "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    "outputs": {name: (temp_dir / name).stat().st_size for name in
                                ("sites.parquet", "targets.parquet", "attachments.parquet",
                                 "scale_support.parquet", "sparse_pairs.parquet")},
                    "interpretation": "metadata-only support; not walking exposure or representation effect"}
        (temp_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
        temp_dir.rename(result_dir)
        return result_dir
    except Exception:
        # Keep failed artifacts for diagnosis and a targeted rerun; never present
        # a partial directory as a complete scientific result.
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-csv", required=True, type=Path)
    parser.add_argument("--edges-geojson", required=True, type=Path)
    parser.add_argument("--nodes-geojson", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--max-targets", type=int, default=MAX_TARGETS)
    parser.add_argument("--census-receipt", type=Path)
    parser.add_argument("--graph-manifest", type=Path)
    args = parser.parse_args()
    print(run(args.parent_csv, args.edges_geojson, args.nodes_geojson,
              args.output_root, max_targets=args.max_targets,
              census_receipt=args.census_receipt, graph_manifest=args.graph_manifest))


if __name__ == "__main__":
    main()
