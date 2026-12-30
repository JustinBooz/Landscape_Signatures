"""Bounded OSM pedestrian-context graph. Requires pyosmium and pyproj.

Original OSM vertices and topology are retained: no geometric snapping or
new 2-D intersections. A segment touching the requested LV95 box is kept in
full so both endpoint IDs remain original OSM nodes.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import resource
import time
from collections import Counter
from pathlib import Path

import osmium
import pyproj
import shapely
from pyproj import Transformer

VERSION = "pedestrian-osm-2"
EDGE_TAGS = (
    "highway", "footway", "sidewalk", "sidewalk:left", "sidewalk:right",
    "sidewalk:both", "foot", "access", "foot:conditional", "access:conditional",
    "oneway:foot", "oneway", "bridge", "tunnel", "layer", "level",
    "surface", "lit", "wheelchair", "crossing", "crossing:signals",
    "crossing:markings", "kerb", "construction", "proposed",
    "motorroad", "service", "area",
)
NODE_TAGS = (
    "barrier", "foot", "access", "foot:conditional", "access:conditional",
    "highway", "crossing", "crossing:signals", "crossing:markings",
    "kerb", "wheelchair", "layer", "level",
)
NO_FOOT = {"no", "private"}
CONDITIONAL = {"permissive", "destination", "customers", "delivery", "permit", "agricultural", "forestry"}
YES_FOOT = {"yes", "designated", "official"}
PEDESTRIAN_HIGHWAYS = {"footway", "pedestrian", "steps", "path", "corridor"}
INFERRED_ROADS = {"living_street", "residential", "service", "unclassified", "tertiary", "tertiary_link", "secondary", "secondary_link", "primary", "primary_link", "track"}
PROHIBITED_HIGHWAYS = {"motorway", "motorway_link", "trunk", "trunk_link", "construction", "proposed", "raceway", "busway"}
PASSABLE_BARRIERS = {"kerb", "bollard", "cycle_barrier", "entrance"}
BLOCKED_BARRIERS = {"fence", "wall", "hedge", "ditch", "retaining_wall"}


def tags_of(obj, keys):
    return {k: obj.tags.get(k) for k in keys if obj.tags.get(k) is not None}


def foot_class(tags):
    """Return class and explicit reason; mode-specific access wins."""
    highway = tags.get("highway", "")
    foot = tags.get("foot")
    access = tags.get("access")
    if "foot:conditional" in tags:
        return "conditional", "foot_conditional"
    if foot in NO_FOOT:
        return "prohibited", "foot_prohibited"
    if foot in CONDITIONAL or foot in {"use_sidepath", "discouraged"}:
        return "conditional", "foot_conditional"
    if foot in YES_FOOT:
        if highway in PROHIBITED_HIGHWAYS or tags.get("motorroad") == "yes":
            return "conditional", "contradictory_motorway_foot_yes"
        if highway == "service" and tags.get("service") in {"driveway", "parking_aisle"}:
            return "inferred", "service_foot_affirmative"
        return ("explicit", "foot_affirmative") if highway in PEDESTRIAN_HIGHWAYS | {"cycleway"} else ("inferred", "road_foot_affirmative")
    if foot is not None:
        return "conditional", "unrecognised_foot_value"
    if access in NO_FOOT:
        return "prohibited", "access_prohibited"
    if access in CONDITIONAL or "access:conditional" in tags:
        return "conditional", "access_conditional"
    if access not in {None, "yes", "designated", "official"}:
        return "conditional", "unrecognised_access_value"
    if tags.get("motorroad") == "yes":
        return "prohibited", "motorroad_prohibited"
    if highway in PROHIBITED_HIGHWAYS:
        return "prohibited", "highway_prohibited"
    if highway == "service" and tags.get("service") in {"driveway", "parking_aisle"} and access is None:
        return "conditional", "service_access_unknown"
    if highway == "service" and tags.get("service") in {"driveway", "parking_aisle"}:
        return "inferred", "service_access_affirmative"
    if highway in PEDESTRIAN_HIGHWAYS:
        return "explicit", "pedestrian_highway"
    if highway == "cycleway":
        return "conditional", "cycleway_foot_unknown"
    if highway in INFERRED_ROADS:
        return "inferred", "public_road_centreline"
    return "conditional", "unsupported_highway_or_access_unknown"


def foot_direction(tags):
    # Generic oneway on streets governs vehicles, not walkers. On footways,
    # paths, corridors and steps its pedestrian meaning is ambiguous; see
    # https://wiki.openstreetmap.org/wiki/Key:oneway#Oneway_and_pedestrians
    value = tags.get("oneway:foot", "").lower()
    if value in {"yes", "1", "true", "forward"}:
        return "forward"
    if value in {"-1", "reverse", "backward"}:
        return "backward"
    if value in {"no", "0", "false", "both"}:
        return "both"
    if value:
        return "unknown"
    if tags.get("highway") in {"footway", "path", "corridor", "steps"} and tags.get("oneway") not in {None, "no", "0", "false"}:
        return "unknown"
    if not value:
        return "both"
    return "unknown"


def barrier_status(tags):
    barrier = tags.get("barrier")
    foot = tags.get("foot")
    access = tags.get("access")
    if "foot:conditional" in tags:
        return "unknown"
    if foot in NO_FOOT:
        return "blocked"
    if foot in YES_FOOT:
        return "allowed"
    if foot in CONDITIONAL or "foot:conditional" in tags:
        return "unknown"
    if access in NO_FOOT:
        return "blocked"
    if access in CONDITIONAL or "access:conditional" in tags:
        return "unknown"
    if foot is not None and foot not in YES_FOOT:
        return "unknown"
    if access is not None and access not in YES_FOOT:
        return "unknown"
    if not barrier:
        return "none"
    if barrier in PASSABLE_BARRIERS:
        return "allowed"
    if barrier in BLOCKED_BARRIERS:
        return "blocked"
    return "unknown"


def segment_touches_box(a, b, box):
    """Liang-Barsky intersection without creating a synthetic boundary node."""
    x0, y0 = a
    x1, y1 = b
    xmin, ymin, xmax, ymax = box
    dx, dy = x1 - x0, y1 - y0
    p = (-dx, dx, -dy, dy)
    q = (x0 - xmin, xmax - x0, y0 - ymin, ymax - y0)
    lo, hi = 0.0, 1.0
    for pi, qi in zip(p, q):
        if pi == 0:
            if qi < 0:
                return False
            continue
        t = qi / pi
        if pi < 0:
            lo = max(lo, t)
        else:
            hi = min(hi, t)
        if lo > hi:
            return False
    return True


def feature(geometry_type, coordinates, properties):
    return {"type": "Feature", "geometry": {"type": geometry_type, "coordinates": coordinates}, "properties": properties}


class FeatureWriter:
    def __init__(self, path):
        self.file = open(path, "w", encoding="utf-8")
        self.file.write('{"type":"FeatureCollection","name":"EPSG:2056","crs":{"type":"name","properties":{"name":"EPSG:2056"}},"features":[')
        self.first = True

    def write(self, item):
        if not self.first:
            self.file.write(",")
        json.dump(item, self.file, ensure_ascii=False, separators=(",", ":"))
        self.first = False

    def close(self):
        self.file.write("]}")
        self.file.close()


class TagNodes(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.tags = {}

    def node(self, node):
        if any(node.tags.get(k) is not None for k in NODE_TAGS):
            self.tags[int(node.id)] = tags_of(node, NODE_TAGS)


class GraphHandler(osmium.SimpleHandler):
    def __init__(self, box, node_tags, writer):
        super().__init__()
        self.box = box
        self.node_tags = node_tags
        self.writer = writer
        self.transform = Transformer.from_crs(4326, 2056, always_xy=True)
        self.used_nodes = {}
        self.counts = Counter()
        self.lengths = Counter()
        self.reason_lengths = Counter()
        self.barrier_types = Counter()
        self.restriction_ids = []
        self.used_way_ids = set()

    def way(self, way):
        tags = tags_of(way, EDGE_TAGS)
        if "highway" not in tags:
            return
        classification, reason = foot_class(tags)
        direction = foot_direction(tags)
        if direction == "unknown" and classification != "prohibited":
            classification, reason = "conditional", "ambiguous_foot_direction"
        refs = list(way.nodes)
        pilot_hit = False
        for i in range(len(refs) - 1):
            left, right = refs[i], refs[i + 1]
            if not left.location.valid() or not right.location.valid():
                self.counts["missing_location_segment_national"] += 1
                for node in (left, right):
                    if node.location.valid():
                        point = self.transform.transform(node.lon, node.lat)
                        if self.box[0] <= point[0] <= self.box[2] and self.box[1] <= point[1] <= self.box[3]:
                            self.counts["missing_location_segment_pilot_endpoint"] += 1
                            break
                continue
            a = self.transform.transform(left.lon, left.lat)
            b = self.transform.transform(right.lon, right.lat)
            if not segment_touches_box(a, b, self.box):
                continue
            pilot_hit = True
            u, v = int(left.ref), int(right.ref)
            length = math.dist(a, b)
            if length == 0:
                self.counts["zero_length_segment"] += 1
                continue
            props = {
                "edge_id": f"osm:{way.id}:{i}", "u": u, "v": v,
                "way_id": int(way.id), "from_osm_node_id": u,
                "to_osm_node_id": v, "length_m": length,
                "classification": classification, "classification_reason": reason,
                "foot_direction": direction, "tags": tags,
            }
            props.update(tags)
            self.writer.write(feature("LineString", [a, b], props))
            self.used_way_ids.add(int(way.id))
            self.used_nodes[u] = a
            self.used_nodes[v] = b
            self.counts[f"edge_{classification}"] += 1
            self.lengths[classification] += length
            self.reason_lengths[reason] += length
            if direction == "unknown":
                self.counts["edge_unknown_foot_direction"] += 1
        if pilot_hit and len(refs) >= 4 and refs[0].ref == refs[-1].ref:
            self.counts["closed_highway_way_pilot"] += 1
            if tags.get("area") == "yes":
                self.counts["area_way_pilot"] += 1
            if tags.get("highway") == "pedestrian":
                self.counts["closed_pedestrian_way_pilot"] += 1

    def relation(self, relation):
        if relation.tags.get("type") == "multipolygon":
            self.counts["multipolygon_relations_national"] += 1
            if relation.tags.get("highway") == "pedestrian" or relation.tags.get("area") == "yes":
                self.counts["pedestrian_or_area_multipolygons_national"] += 1
                if any(str(member.type) == "w" and int(member.ref) in self.used_way_ids for member in relation.members):
                    self.counts["pedestrian_or_area_multipolygons_with_graph_member_pilot"] += 1
        if relation.tags.get("type") != "restriction":
            return
        self.counts["all_osm_turn_restrictions_national"] += 1
        if not any(str(member.type) == "w" and int(member.ref) in self.used_way_ids for member in relation.members):
            return
        self.counts["all_osm_turn_restrictions_pilot"] += 1
        tags = relation.tags
        if tags.get("restriction:foot") is not None or tags.get("restriction:pedestrian") is not None:
            self.counts["unsupported_foot_turn_restrictions"] += 1
            if len(self.restriction_ids) < 100:
                self.restriction_ids.append(int(relation.id))


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def implementation_binding(box):
    code_path = Path(__file__).resolve()
    test_path = code_path.with_name("test_pedestrian_osm.py")
    west_to_lv95 = Transformer.from_crs(4326, 2056, always_xy=True)
    lv95_to_west = Transformer.from_crs(2056, 4326, always_xy=True)
    lon, lat = lv95_to_west.transform((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
    west_to_lv95.transform(lon, lat)
    operation = west_to_lv95.get_last_used_operation()
    return {
        "parser_sha256": sha256(code_path),
        "test_sha256": sha256(test_path),
        "pyosmium_version": importlib.metadata.version("osmium"),
        "pyproj_version": pyproj.__version__,
        "proj_version": pyproj.proj_version_str,
        "shapely_version": shapely.__version__,
        "wgs84_to_lv95_operation": {"description": operation.description,
                                      "definition": operation.definition,
                                      "accuracy_m": operation.accuracy},
    }


def run(pbf, box, output_dir):
    pbf = Path(pbf).resolve(strict=True)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if pbf.stat().st_size == 0:
        raise ValueError("Empty OSM source")
    if len(box) != 4 or box[0] >= box[2] or box[1] >= box[3]:
        raise ValueError("Expected --bbox xmin,ymin,xmax,ymax in EPSG:2056")
    begun = time.monotonic()
    source_stat = pbf.stat()
    binding = {"version": VERSION, "source_path": str(pbf),
               "source_size": source_stat.st_size, "source_sha256": sha256(pbf),
               "bbox_epsg2056": list(box),
               "implementation": implementation_binding(box)}
    paths = [output_dir / n for n in ("edges.geojson", "nodes.geojson", "manifest.json")]
    if all(x.exists() for x in paths):
        old = json.loads(paths[2].read_text())
        if old.get("binding") == binding:
            return old
        raise RuntimeError("Existing output bound to a different source, bbox or parser version")
    if any(x.exists() for x in paths):
        raise RuntimeError("Incomplete existing output; inspect and move it before retrying")
    temp_edges, temp_nodes, temp_manifest = [Path(str(x) + ".tmp") for x in paths]
    if any(x.exists() for x in (temp_edges, temp_nodes, temp_manifest)):
        raise RuntimeError("Existing temporary output; inspect before retrying")
    try:
        tagged = TagNodes()
        tagged.apply_file(str(pbf))
        writer = FeatureWriter(temp_edges)
        graph = GraphHandler(box, tagged.tags, writer)
        try:
            graph.apply_file(str(pbf), locations=True, idx="flex_mem")
        finally:
            writer.close()
        if graph.counts["missing_location_segment_pilot_endpoint"]:
            raise RuntimeError("Missing OSM node location on a segment with an endpoint inside pilot bbox")
        final_stat = pbf.stat()
        if (final_stat.st_size, final_stat.st_mtime_ns) != (source_stat.st_size, source_stat.st_mtime_ns):
            raise RuntimeError("OSM source changed while parsing; output discarded")
        node_writer = FeatureWriter(temp_nodes)
        try:
            for node_id, point in sorted(graph.used_nodes.items()):
                tags = tagged.tags.get(node_id, {})
                props = {"node_id": node_id, "osm_node_id": node_id,
                         "barrier_status": barrier_status(tags), "tags": tags}
                props.update(tags)
                node_writer.write(feature("Point", point, props))
                graph.counts[f"node_barrier_{props['barrier_status']}"] += 1
                if tags.get("barrier"):
                    graph.barrier_types[tags["barrier"]] += 1
                if tags.get("foot") or tags.get("access") or tags.get("foot:conditional") or tags.get("access:conditional"):
                    graph.counts[f"node_with_access_tag_{props['barrier_status']}"] += 1
        finally:
            node_writer.close()
        manifest = {"binding": binding, "counts": dict(graph.counts),
                    "length_m_by_classification": dict(graph.lengths),
                    "length_m_by_classification_reason": dict(graph.reason_lengths),
                    "used_node_barrier_type_counts": dict(graph.barrier_types),
                    "unsupported_foot_turn_restriction_ids_sample": graph.restriction_ids,
                    "tagged_nodes_read": len(tagged.tags), "used_nodes": len(graph.used_nodes),
                    "runtime_seconds": time.monotonic() - begun,
                    "peak_process_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    "source_scan_passes": 2, "source_sha256_passes": 1,
                    "notes": ["Segments touching bbox kept in full with original OSM endpoints.",
                              "No 2-D intersections, boundary vertices, or side crossings are invented.",
                              "Unknown/blocked barrier nodes must not be traversed by primary routes.",
                              "Access-only node restrictions also carry blocked/unknown barrier_status.",
                              "Area ways are represented by perimeter segments only; multipolygons are not tessellated. National multipolygon counts are not a complete Biel-local census when ring ways lack highway tags.",
                              "Missing-location segments with no known pilot endpoint are counted nationally but cannot be spatially assigned.",
                              "Foot turn restrictions counted but not implemented."]}
        temp_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        os.replace(temp_edges, paths[0])
        os.replace(temp_nodes, paths[1])
        os.replace(temp_manifest, paths[2])
        return manifest
    except Exception:
        for path in (temp_edges, temp_nodes, temp_manifest):
            path.unlink(missing_ok=True)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pbf", required=True, help="Raw OSM PBF (also accepts OSM XML for tests)")
    parser.add_argument("--bbox", required=True, help="EPSG:2056 xmin,ymin,xmax,ymax")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    box = tuple(float(x) for x in args.bbox.split(","))
    print(json.dumps(run(args.pbf, box, args.output_dir), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
