"""Finite Biel pedestrian-context comparison; metadata is frozen before features.

This module makes nested, full-ball uniform-K context draws and campaign/distance
matched Euclidean controls. The CLI reads metadata only. ``energy_parts`` is the
small-K float64 scorer used after the selection receipt is reviewed and frozen.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial import cKDTree, distance

from pedestrian_network import (Access, Attachment, Mode, PedestrianNetwork,
                                Projection, blocked_nodes_from_geojson,
                                edges_from_geojson)


SEED = 20261230
SCALES = (5, 10, 25, 50, 100, 200, 400, 800, 1600, 3200)
K_VALUES = (4, 8)
DRAW_COUNT = 20
MAX_ATTEMPTS = 4096
GUARD_M = 10.0
TV_CUTOFF = 0.5
ARM = "primary_public_10m"
CONFIG = {
    "schema": "biel_pedestrian_comparison_metadata/1",
    "seed": SEED, "scales_m": SCALES, "k_values": K_VALUES,
    "control_draws": DRAW_COUNT, "max_attempts_per_target_rung_k": MAX_ATTEMPTS,
    "guard_m": GUARD_M, "distance_caliper": "max(2m, 0.05*network_contributor_euclidean_distance)",
    "target_campaign_exclusion": True, "same_provider": True,
    "target_original_split_retained": True,
    "nested_ball_draw": "lowest fixed hash priority among all eligible network-ball positions, uniform without replacement",
    "control_assignment": "independent uniform slot draws from same-campaign Euclidean-ball caliper candidates; reject entire assignment if duplicate site",
    "discordance": "TV of full uniform eligible network and Euclidean ball weights >=0.5, before K draw",
    "support_only_scales_m": (5, 10), "primary_scales_m": (25, 50, 100, 200, 400, 800),
    "descriptive_scales_m": (1600, 3200),
    "campaign_semantics": "provider x recorded day Apple or recorded month Google; proxy, not certified drive",
    "month_adjacent_sensitivity": "exclude contributors with absolute month index difference <=1",
    "content_support": "each face cells_ok>=64 and exterior>=64; source support eligibility true",
    "projection_boundary": "query original positions to rmax+2*attachment_max=3220m; report network-only cases whose original Euclidean distance exceeds rung",
}


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def priority(*items: object) -> int:
    data = "|".join(map(str, items)).encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:8], "big")


def month_index(campaign: str) -> int | None:
    try:
        date = campaign.split(":", 1)[1]
        return int(date[:4]) * 12 + int(date[5:7])
    except (IndexError, ValueError):
        return None


def total_variation_uniform(a: set[str], b: set[str]) -> float | None:
    if not a or not b:
        return None
    intersection = len(a & b)
    return 0.5 * (intersection * abs(1 / len(a) - 1 / len(b))
                  + (len(a) - intersection) / len(a)
                  + (len(b) - intersection) / len(b))


def select_network(ball: list[dict], *, target: str, k: int) -> list[dict]:
    """A fixed priority induces nested sampling as the reachable ball grows."""
    return sorted(ball, key=lambda c: (priority(SEED, target, c["parent_key"]),
                                       c["parent_key"]))[:k]


def matched_control_draws(network: list[dict], euclidean: list[dict], *,
                          seed_key: str, scale: int, k: int,
                          draws: int = DRAW_COUNT, attempts: int = MAX_ATTEMPTS) -> tuple[list[list[dict]], int, list[int]]:
    """Uniform random feasible injective assignments by whole-draw rejection."""
    if len(network) != k:
        return [], 0, []
    pools: list[list[dict]] = []
    for case in network:
        tolerance = max(2.0, 0.05 * case["euclidean_m"])
        options = [c for c in euclidean if c["campaign_key"] == case["campaign_key"]
                   and abs(c["euclidean_m"] - case["euclidean_m"]) <= tolerance + 1e-9]
        options.sort(key=lambda c: c["site_id"])
        pools.append(options)
    sizes = [len(pool) for pool in pools]
    if any(size == 0 for size in sizes):
        return [], 0, sizes
    # A small exact feasibility check prevents thousands of futile rejection
    # attempts when caliper pools violate the injectivity condition.
    occupied: dict[str, int] = {}

    def augment(slot: int, visited: set[str]) -> bool:
        for option in pools[slot]:
            site = option["site_id"]
            if site in visited:
                continue
            visited.add(site)
            if site not in occupied or augment(occupied[site], visited):
                occupied[site] = slot
                return True
        return False

    if not all(augment(slot, set()) for slot in range(k)):
        return [], 0, sizes
    rng = np.random.default_rng(priority(SEED, seed_key, scale, k))
    accepted: list[list[dict]] = []
    attempted = 0
    while len(accepted) < draws and attempted < attempts:
        attempted += 1
        selection = [pool[int(rng.integers(len(pool)))] for pool in pools]
        if len({c["site_id"] for c in selection}) == k:
            accepted.append(selection)
    return accepted, attempted, sizes


def energy_parts(target: np.ndarray, contributors: np.ndarray) -> dict[str, float]:
    """Exact uniform-mixture Euclidean energy score, float64 and small K."""
    y = np.asarray(target, dtype=np.float64)
    x = np.asarray(contributors, dtype=np.float64)
    if y.ndim != 1 or x.ndim != 2 or len(x) == 0 or x.shape[1] != len(y):
        raise ValueError("target and nonempty contributor matrix dimensions must agree")
    if not np.isfinite(y).all() or not np.isfinite(x).all():
        raise ValueError("nonfinite descriptor")
    closeness = float(np.linalg.norm(x - y, axis=1).mean())
    # Exact ordered-pair expectation includes diagonal zeros, as the energy score requires.
    spread = float(2.0 * distance.pdist(x, metric="euclidean").sum() / (len(x) ** 2))
    return {"target_distance": closeness, "internal_spread": spread,
            "energy_score": closeness - 0.5 * spread}


def physical_spread(coords: np.ndarray) -> float:
    xy = np.asarray(coords, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) == 0:
        raise ValueError("nonempty two-dimensional coordinates required")
    if len(xy) < 2:
        return 0.0
    return float(distance.pdist(xy, metric="euclidean").mean())


def _write_parquet(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"empty table: {path.name}")
    fields = sorted(set().union(*(row.keys() for row in rows)))
    pq.write_table(pa.Table.from_pylist([{key: row.get(key) for key in fields} for row in rows]),
                   path, compression="zstd")


def _input(path: Path) -> dict:
    return {"path": str(path.resolve()), "bytes": path.stat().st_size,
            "sha256": sha_file(path)}


def _attachment(row: dict) -> Attachment:
    if row["status"] != "matched":
        return Attachment(row["site_id"], row["status"], None)
    p = Projection(str(row["edge_id"]), float(row["projected_x"]),
                   float(row["projected_y"]), float(row["measure_m"]),
                   0.0, float(row["offset_m"]), Access(row["edge_access"]))
    return Attachment(row["site_id"], "matched", p)


def run(*, four_view: Path, content_support: Path, campaign_parents: Path, sites: Path, attachments: Path,
        edges: Path, nodes: Path, graph_manifest: Path, output_root: Path) -> Path:
    start = time.monotonic()
    inputs = {name: _input(path) for name, path in {
        "four_view": four_view, "content_support": content_support, "campaign_parents": campaign_parents,
        "sites": sites, "attachments": attachments, "edges": edges,
        "nodes": nodes, "graph_manifest": graph_manifest}.items()}
    codes = {name: sha_file(Path(__file__).with_name(name)) for name in
             (Path(__file__).name, "pedestrian_network.py")}
    binding = hashlib.sha256(json.dumps({"inputs": inputs, "code": codes, "config": CONFIG},
                                        sort_keys=True).encode()).hexdigest()
    output_root.mkdir(parents=True, exist_ok=True)
    dest = output_root / f"run_{binding[:16]}"
    if dest.exists():
        receipt = json.loads((dest / "receipt.json").read_text())
        if receipt.get("binding_sha256") == binding and receipt.get("complete"):
            return dest
        raise FileExistsError(f"stale/incomplete output: {dest}")
    tmp = output_root / f".run_{binding[:16]}_{os.getpid()}.partial"
    tmp.mkdir()

    # The bridge also records Apple parents; this finite comparison is Google
    # only, and its quality support table deliberately contains those 2,600.
    cand = [row for row in pq.read_table(four_view).to_pylist()
            if row["provider"] == "google"]
    support_by_parent = {r["parent_key"]: r for r in pq.read_table(
        content_support, columns=["parent_key", "eligible_content", "cells_ok_by_face_json",
                                  "exterior_by_face_json"]).to_pylist()}
    if {c["parent_key"] for c in cand} != set(support_by_parent):
        raise ValueError("four-view and content-support parent identities differ")
    for c in cand:
        q = support_by_parent[c["parent_key"]]
        cells = json.loads(q["cells_ok_by_face_json"])
        exterior = json.loads(q["exterior_by_face_json"])
        if len(cells) != 4 or len(exterior) != 4:
            raise ValueError("four face support values required")
        c["eligible_content"] = bool(q["eligible_content"] and
            all(float(v) >= 64 for v in cells) and all(float(v) >= 64 for v in exterior))
    campaigns = {r["source"] + ":" + r["pano_id"]: r for r in
                 pq.read_table(campaign_parents, columns=["source", "pano_id", "campaign_key",
                    "original_split", "campaign_known"]).to_pylist()}
    sites_rows = pq.read_table(sites, columns=["site_id", "x", "y", "core"]).to_pylist()
    site_by_xy = {(float(s["x"]), float(s["y"])): s for s in sites_rows}
    att_rows = pq.read_table(attachments, columns=["arm", "site_id", "status",
        "edge_id", "projected_x", "projected_y", "measure_m", "offset_m",
        "edge_access"]).to_pylist()
    att_by_site = {r["site_id"]: _attachment(r) for r in att_rows if r["arm"] == ARM}
    for c in cand:
        parent = campaigns.get(c["parent_key"])
        if parent is None or not parent["campaign_known"]:
            raise ValueError(f"candidate has no known campaign: {c['parent_key']}")
        site = site_by_xy.get((float(c["x"]), float(c["y"])))
        if site is None:
            raise ValueError(f"candidate exact position absent from pilot: {c['parent_key']}")
        c["site_id"] = site["site_id"]
        c["campaign_key"] = parent["campaign_key"]
        c["original_split"] = parent["original_split"]
        c["attached"] = att_by_site[c["site_id"]].status == "matched"
    targets = [c for c in cand if c["provider"] == "google" and c["region"] == "core" and c["eligible_content"]]
    contributors = [c for c in cand if c["provider"] == "google" and c["attached"] and c["eligible_content"]]
    if len(targets) != 1212:
        raise ValueError(f"expected 1212 core Google complete-four-view parents, got {len(targets)}")
    if len([c for c in cand if c["provider"] == "google"]) != 2600:
        raise ValueError("Google four-view parent count differs from frozen 2600")
    coords = np.array([(c["x"], c["y"]) for c in contributors], dtype=np.float64)
    tree = cKDTree(coords)
    by_site = defaultdict(list)
    for i, c in enumerate(contributors):
        by_site[c["site_id"]].append(i)
    graph = PedestrianNetwork(edges_from_geojson(edges),
                              blocked_node_ids=blocked_nodes_from_geojson(nodes))
    attached_sites = [att_by_site[sid] for sid in by_site]
    index = graph.index_attachments(attached_sites, mode=Mode.PUBLIC)
    selection_rows: list[dict] = []
    support_rows: list[dict] = []
    target_rows: list[dict] = []
    diagnostics = Counter()
    for t in targets:
        if len(target_rows) % 100 == 0:
            print(f"metadata targets {len(target_rows)}/{len(targets)} elapsed={time.monotonic()-start:.1f}s", flush=True)
        target_rows.append({key: t[key] for key in ("parent_key", "site_id", "campaign_key",
                           "original_split", "x", "y", "attached")})
        status = att_by_site[t["site_id"]].status
        if status != "matched":
            diagnostics[f"target_{status}"] += 1
            for policy in ("normal", "exclude_adjacent_month"):
                for r in SCALES:
                    for k in K_VALUES:
                        support_rows.append({"target_parent": t["parent_key"], "scale_m": r,
                                             "k": k, "policy": policy, "status": "target_" + status})
            continue
        nearby = tree.query_ball_point([t["x"], t["y"]], 3220)
        guard_removed = 0
        campaign_removed = 0
        site_best: dict[str, dict] = {}
        for i in nearby:
            c = contributors[i]
            euc = math.hypot(c["x"] - t["x"], c["y"] - t["y"])
            if euc <= GUARD_M:
                guard_removed += 1
                continue
            if c["campaign_key"] == t["campaign_key"]:
                campaign_removed += 1
                continue
            row = {**c, "euclidean_m": euc}
            old = site_best.get(c["site_id"])
            if old is None or (priority(SEED, t["parent_key"], row["parent_key"]), row["parent_key"]) < (priority(SEED, t["parent_key"], old["parent_key"]), old["parent_key"]):
                site_best[c["site_id"]] = row
        # Graph search runs once at 3.2 km; all smaller balls derive from it.
        net_dist = graph.neighborhood(att_by_site[t["site_id"]], index, mode=Mode.PUBLIC,
                                      max_distance_m=3200)
        eligible = list(site_best.values())
        for c in eligible:
            c["network_m"] = net_dist.get(c["site_id"])
            c["month_adjacent"] = (month_index(c["campaign_key"]) is not None and
                month_index(t["campaign_key"]) is not None and
                abs(month_index(c["campaign_key"]) - month_index(t["campaign_key"])) <= 1)
        for policy in ("normal", "exclude_adjacent_month"):
            eligible_policy = eligible if policy == "normal" else [c for c in eligible if not c["month_adjacent"]]
            prior_selection = {}
            for r in SCALES:
                euclidean_ball = [c for c in eligible_policy if c["euclidean_m"] <= r]
                network_ball = [c for c in eligible_policy if c["network_m"] is not None
                                and c["network_m"] <= r]
                e_ids = {c["site_id"] for c in euclidean_ball}
                n_ids = {c["site_id"] for c in network_ball}
                tv = total_variation_uniform(n_ids, e_ids)
                for k in K_VALUES:
                    common = {"policy": policy, "target_parent": t["parent_key"], "target_site": t["site_id"],
                              "target_campaign": t["campaign_key"], "target_original_split": t["original_split"],
                              "scale_m": r, "k": k, "network_pool": len(network_ball),
                              "euclidean_pool": len(euclidean_ball), "tv_full_pool": tv,
                              "network_only_projection_boundary": sum(c["euclidean_m"] > r for c in network_ball),
                              "discordant": tv is not None and tv >= TV_CUTOFF,
                              "guard_removed_parent_rows": guard_removed,
                              "campaign_removed_parent_rows": campaign_removed,
                              "target_attachment_offset_m": att_by_site[t["site_id"]].projection.offset_m,
                              "block_500m": f"{math.floor(t['x']/500)}_{math.floor(t['y']/500)}",
                              "block_1000m": f"{math.floor(t['x']/1000)}_{math.floor(t['y']/1000)}"}
                    if len(network_ball) < k:
                        support_rows.append({**common, "status": "insufficient_network_k"})
                        continue
                    network_set = select_network(network_ball, target=t["parent_key"], k=k)
                    selected_ids = tuple(sorted(c["site_id"] for c in network_set))
                    repeated_set = selected_ids == prior_selection.get(k)
                    prior_selection[k] = selected_ids
                    draws, attempts, sizes = matched_control_draws(
                        network_set, euclidean_ball, seed_key=t["parent_key"], scale=r, k=k)
                    plain = sorted(euclidean_ball, key=lambda c: (priority(SEED, "plain", t["parent_key"], c["parent_key"]), c["parent_key"]))[:k]
                    overlap = [len({c["site_id"] for c in network_set} & {c["site_id"] for c in draw}) / k
                               for draw in draws]
                    distance_residuals = [abs(case["euclidean_m"] - control["euclidean_m"])
                        for draw in draws for case, control in zip(network_set, draw)]
                    status = "matched_20" if len(draws) == DRAW_COUNT else "insufficient_control_draws"
                    support_rows.append({**common, "status": status, "accepted_draws": len(draws),
                        "attempts": attempts, "caliper_pool_min": min(sizes, default=0),
                        "mean_control_overlap": float(np.mean(overlap)) if overlap else None,
                        "network_set_repeated_from_previous_supported_rung": repeated_set,
                        "mean_abs_distance_match_error_m": float(np.mean(distance_residuals)) if distance_residuals else None,
                        "max_abs_distance_match_error_m": max(distance_residuals, default=None),
                        "network_adjacent_month_share": sum(c["month_adjacent"] for c in network_set) / k,
                        "control_adjacent_month_share": float(np.mean([sum(c["month_adjacent"] for c in draw) / k for draw in draws])) if draws else None,
                        "network_mean_euclidean_m": float(np.mean([c["euclidean_m"] for c in network_set])),
                        "control_mean_euclidean_m": float(np.mean([c["euclidean_m"] for draw in draws for c in draw])) if draws else None,
                        "network_halo_share": sum(c["region"] == "context" for c in network_set) / k,
                        "network_physical_pair_spread_m": physical_spread(np.array([(c["x"], c["y"]) for c in network_set])),
                        "control_physical_pair_spread_m": float(np.mean([physical_spread(np.array([(c["x"], c["y"]) for c in draw])) for draw in draws])) if draws else None,
                        "control_halo_share": float(np.mean([sum(c["region"] == "context" for c in draw) / k for draw in draws])) if draws else None})
                    diagnostics[f"{policy}|{status}"] += 1
                    for label, draw_no, chosen in ([("network", 0, network_set), ("plain_euclidean", 0, plain)] +
                                                   [("matched_control", j, draw) for j, draw in enumerate(draws)]):
                        for slot, c in enumerate(chosen):
                            selection_rows.append({"policy": policy, "target_parent": t["parent_key"], "scale_m": r,
                                "k": k, "arm": label, "draw": draw_no, "slot": slot,
                                "contributor_parent": c["parent_key"], "contributor_site": c["site_id"],
                                "contributor_campaign": c["campaign_key"], "contributor_original_split": c["original_split"],
                                "contributor_region": c["region"], "x": c["x"], "y": c["y"],
                                "euclidean_m": c["euclidean_m"], "network_m": c["network_m"],
                                "month_adjacent": c["month_adjacent"]})
    _write_parquet(tmp / "targets.parquet", target_rows)
    _write_parquet(tmp / "support.parquet", support_rows)
    _write_parquet(tmp / "selections.parquet", selection_rows)
    receipt = {"schema": CONFIG["schema"], "binding_sha256": binding, "complete": True,
               "config": CONFIG, "inputs": inputs, "code_sha256": codes,
               "target_count": len(targets), "contributor_parent_count": len(contributors),
               "diagnostics": dict(diagnostics), "selection_rows": len(selection_rows),
               "support_rows": len(support_rows), "feature_arrays_read": False,
               "elapsed_seconds": time.monotonic() - start,
               "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               "outputs": {name: {**_input(tmp / name), "path": str(dest / name)} for name in
                           ("targets.parquet", "support.parquet", "selections.parquet")}}
    (tmp / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True))
    tmp.rename(dest)
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("four_view", "content_support", "campaign_parents", "sites", "attachments", "edges",
                 "nodes", "graph_manifest", "output_root"):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    print(run(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
