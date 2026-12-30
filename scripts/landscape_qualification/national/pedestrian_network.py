"""Bounded, source-declared pedestrian network distances in EPSG:2056.

Only shared endpoint *node IDs* connect edges. Geometric intersections, including
overpasses, never create topology. Access is supplied by the caller, not inferred
from a road class. All distances below are metres along original LineStrings.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
import heapq
import json
import math
from pathlib import Path
from typing import Iterable, Mapping

from shapely.geometry import LineString, Point, box, shape
from shapely.strtree import STRtree


class Access(str, Enum):
    EXPLICIT = "explicit"
    INFERRED = "inferred"
    CONDITIONAL = "conditional"
    PROHIBITED = "prohibited"
    SUPPORTED = "explicit"
    POSSIBLE = "inferred"
    UNKNOWN = "conditional"
    EXCLUDED = "prohibited"


class FootDirection(str, Enum):
    BOTH = "both"
    FORWARD = "forward"
    BACKWARD = "backward"
    UNKNOWN = "unknown"


class Mode(str, Enum):
    STRICT = "strict"  # explicit pedestrian access only
    PUBLIC = "public"  # explicit plus inferred ordinary-road connectors
    PERMISSIVE = "permissive"  # explicit, inferred, conditional


@dataclass(frozen=True)
class Edge:
    edge_id: str
    start_node: str
    end_node: str
    geometry: LineString
    access: Access
    metadata: Mapping[str, object] = field(default_factory=dict)
    foot_direction: FootDirection = FootDirection.BOTH


@dataclass(frozen=True)
class Projection:
    edge_id: str
    x: float
    y: float
    measure_m: float
    edge_length_m: float
    offset_m: float
    access: Access


@dataclass(frozen=True)
class Attachment:
    observation_id: str
    status: str  # matched, ambiguous, unmatched
    projection: Projection | None
    alternatives: tuple[Projection, ...] = ()


@dataclass(frozen=True)
class AttachmentIndex:
    """Prepared edge-to-observation lookup for repeated neighborhood queries."""

    owner: object
    mode: Mode
    by_edge: Mapping[str, tuple[Attachment, ...]]


class PedestrianNetwork:
    """An explicitly noded graph; constructor validates coordinates and IDs."""

    def __init__(self, edges: Iterable[Edge], *, endpoint_tolerance_m: float = 0.001,
                 blocked_node_ids: Iterable[str] = ()):
        self.edges: dict[str, Edge] = {}
        self.node_xy: dict[str, tuple[float, float]] = {}
        self.blocked_node_ids = frozenset(str(node) for node in blocked_node_ids)
        self.adj: dict[Mode, dict[str, list[tuple[str, float, str]]]] = {
            mode: defaultdict(list) for mode in Mode
        }
        if not math.isfinite(endpoint_tolerance_m) or endpoint_tolerance_m < 0:
            raise ValueError("endpoint_tolerance_m must be finite and nonnegative")
        geometries = []
        self._geometry_edge_ids = []
        weak: dict[Mode, dict[str, list[str]]] = {mode: defaultdict(list) for mode in Mode}
        for edge in edges:
            if edge.edge_id in self.edges:
                raise ValueError(f"duplicate edge ID: {edge.edge_id}")
            if not isinstance(edge.geometry, LineString) or edge.geometry.is_empty or edge.geometry.length <= 0:
                raise ValueError(f"edge {edge.edge_id}: nonempty LineString required")
            if not all(math.isfinite(c) for xy in edge.geometry.coords for c in xy[:2]):
                raise ValueError(f"edge {edge.edge_id}: nonfinite coordinate")
            if not isinstance(edge.access, Access):
                raise ValueError(f"edge {edge.edge_id}: explicit Access required")
            if not isinstance(edge.foot_direction, FootDirection):
                raise ValueError(f"edge {edge.edge_id}: explicit FootDirection required")
            for node, xy in ((edge.start_node, edge.geometry.coords[0]),
                             (edge.end_node, edge.geometry.coords[-1])):
                point = (float(xy[0]), float(xy[1]))
                prior = self.node_xy.setdefault(node, point)
                if math.dist(prior, point) > endpoint_tolerance_m:
                    raise ValueError(f"node {node}: inconsistent endpoint coordinates")
            self.edges[edge.edge_id] = edge
            geometries.append(edge.geometry)
            self._geometry_edge_ids.append(edge.edge_id)
            for mode in Mode:
                if self._admitted(edge, mode):
                    length = edge.geometry.length
                    weak[mode][edge.start_node].append(edge.end_node)
                    weak[mode][edge.end_node].append(edge.start_node)
                    if edge.foot_direction != FootDirection.BACKWARD:
                        self.adj[mode][edge.start_node].append((edge.end_node, length, edge.edge_id))
                    if edge.foot_direction != FootDirection.FORWARD:
                        self.adj[mode][edge.end_node].append((edge.start_node, length, edge.edge_id))
        self._tree = STRtree(geometries) if geometries else None
        self._component = {mode: self._components(weak[mode]) for mode in Mode}

    @staticmethod
    def _admitted(edge: Edge, mode: Mode) -> bool:
        if edge.foot_direction == FootDirection.UNKNOWN:
            return False
        return edge.access == Access.EXPLICIT or (
            mode in (Mode.PUBLIC, Mode.PERMISSIVE) and edge.access == Access.INFERRED
        ) or (
            mode == Mode.PERMISSIVE and edge.access == Access.CONDITIONAL
        )

    @staticmethod
    def _components(weak: Mapping[str, list[str]]) -> dict[str, int]:
        components = {}
        number = 0
        for node in weak:
            if node in components:
                continue
            stack = [node]
            components[node] = number
            while stack:
                for neighbor in weak[stack.pop()]:
                    if neighbor not in components:
                        components[neighbor] = number
                        stack.append(neighbor)
            number += 1
        return components

    def project(self, observation_id: str, x: float, y: float, *, mode: Mode,
                max_offset_m: float, ambiguity_margin_m: float = 1.0,
                junction_tolerance_m: float = 0.05,
                adjacent_way_equivalence_m: float = 3.0) -> Attachment:
        """Project to lines; flag near-tied distinct edges except a shared junction.

        A remote graph connection cannot resolve a local match to parallel streets
        or sidewalks. The caller must review ambiguity or use an independent match.
        """
        if not isinstance(mode, Mode):
            raise ValueError("explicit Mode required")
        if not all(math.isfinite(v) for v in (x, y, max_offset_m, ambiguity_margin_m,
                                               junction_tolerance_m, adjacent_way_equivalence_m)):
            raise ValueError("coordinates and radii must be finite")
        if max_offset_m < 0 or ambiguity_margin_m < 0 or junction_tolerance_m < 0 or adjacent_way_equivalence_m < 0:
            raise ValueError("radii must be nonnegative")
        if self._tree is None:
            return Attachment(observation_id, "unmatched", None)
        point = Point(x, y)
        candidates = []
        # A bounding box avoids polygon-buffer approximation missing a segment
        # exactly on the requested search radius.
        search_geom = point if max_offset_m == 0 else box(
            x - max_offset_m, y - max_offset_m, x + max_offset_m, y + max_offset_m
        )
        for index in self._tree.query(search_geom):
            edge = self.edges[self._geometry_edge_ids[int(index)]]
            if not self._admitted(edge, mode):
                continue
            measure = edge.geometry.project(point)
            projected = edge.geometry.interpolate(measure)
            offset = point.distance(projected)
            if offset <= max_offset_m + 1e-9:
                candidates.append(Projection(edge.edge_id, projected.x, projected.y,
                                             measure, edge.geometry.length, offset, edge.access))
        if not candidates:
            return Attachment(observation_id, "unmatched", None)
        candidates.sort(key=lambda p: (p.offset_m, p.edge_id))
        best = candidates[0]
        near = tuple(p for p in candidates if p.offset_m <= best.offset_m + ambiguity_margin_m + 1e-9)
        ambiguous = any(not self._locally_equivalent(best, p, junction_tolerance_m,
                                                     adjacent_way_equivalence_m)
                        for p in near[1:])
        return Attachment(observation_id, "ambiguous" if ambiguous else "matched",
                          best, near if ambiguous else ())

    def _locally_equivalent(self, a: Projection, b: Projection, tolerance_m: float,
                            adjacent_way_equivalence_m: float) -> bool:
        if a.edge_id == b.edge_id:
            return True
        ea, eb = self.edges[a.edge_id], self.edges[b.edge_id]
        shared = {ea.start_node, ea.end_node} & {eb.start_node, eb.end_node}
        for node in shared:
            if (math.dist((a.x, a.y), self.node_xy[node]) <= tolerance_m and
                    math.dist((b.x, b.y), self.node_xy[node]) <= tolerance_m):
                return True
            # Original OSM way adjacent segments are locally interchangeable
            # near their shared vertex, even when a point projects to one
            # interior and the other's endpoint. Never use remote connectivity
            # or just geometric proximity to merge different ways.
            way_a = ea.metadata.get("way_id")
            way_b = eb.metadata.get("way_id")
            if (adjacent_way_equivalence_m > 0 and way_a is not None and way_a == way_b and
                    self._arc_to_node(ea, a, node) + self._arc_to_node(eb, b, node)
                    <= adjacent_way_equivalence_m):
                return True
        return False

    @staticmethod
    def _arc_to_node(edge: Edge, projection: Projection, node: str) -> float:
        return projection.measure_m if node == edge.start_node else edge.geometry.length - projection.measure_m

    def _require_projection(self, projection: Projection, mode: Mode) -> Edge:
        edge = self.edges.get(projection.edge_id)
        if edge is None or not self._admitted(edge, mode):
            raise ValueError("projection edge absent or not admitted in mode")
        if not (0 <= projection.measure_m <= edge.geometry.length + 1e-8):
            raise ValueError("projection measure outside edge")
        return edge

    def distance(self, a: Projection, b: Projection, *, mode: Mode,
                 max_distance_m: float) -> float | None:
        """Shortest along-edge distance, or None if disconnected/beyond limit."""
        if not isinstance(mode, Mode) or not math.isfinite(max_distance_m) or max_distance_m < 0:
            raise ValueError("explicit mode and finite nonnegative distance limit required")
        ea, eb = self._require_projection(a, mode), self._require_projection(b, mode)
        if self._component[mode][ea.start_node] != self._component[mode][eb.start_node]:
            return None
        best = math.inf
        if ea.edge_id == eb.edge_id:
            delta = b.measure_m - a.measure_m
            if ((delta >= 0 and ea.foot_direction != FootDirection.BACKWARD) or
                    (delta <= 0 and ea.foot_direction != FootDirection.FORWARD)):
                best = abs(delta)
        target_ends = []
        if eb.foot_direction != FootDirection.BACKWARD:
            target_ends.append((eb.start_node, b.measure_m))
        if eb.foot_direction != FootDirection.FORWARD:
            target_ends.append((eb.end_node, eb.geometry.length - b.measure_m))
        frontier = []
        if ea.foot_direction != FootDirection.FORWARD:
            frontier.append((a.measure_m, ea.start_node))
        if ea.foot_direction != FootDirection.BACKWARD:
            frontier.append((ea.geometry.length - a.measure_m, ea.end_node))
        heapq.heapify(frontier)
        settled = {}
        while frontier:
            dist, node = heapq.heappop(frontier)
            if dist > min(best, max_distance_m):
                break
            if node in settled:
                continue
            settled[node] = dist
            if node in self.blocked_node_ids:
                continue
            for end_node, tail in target_ends:
                if node == end_node:
                    best = min(best, dist + tail)
            for next_node, length, _ in self.adj[mode][node]:
                candidate = dist + length
                if next_node not in settled and candidate <= min(best, max_distance_m):
                    heapq.heappush(frontier, (candidate, next_node))
        return best if best <= max_distance_m else None

    def index_attachments(self, observations: Iterable[Attachment], *, mode: Mode) -> AttachmentIndex:
        """Build once after projection; reuse for many target/rung queries."""
        if not isinstance(mode, Mode):
            raise ValueError("explicit Mode required")
        by_edge: dict[str, list[Attachment]] = defaultdict(list)
        for obs in observations:
            if obs.status == "matched" and obs.projection is not None:
                self._require_projection(obs.projection, mode)
                by_edge[obs.projection.edge_id].append(obs)
        return AttachmentIndex(self, mode, {k: tuple(v) for k, v in by_edge.items()})

    def neighborhood(self, target: Attachment, observations: Iterable[Attachment] | AttachmentIndex, *,
                     mode: Mode, max_distance_m: float,
                     include_self: bool = False) -> dict[str, float]:
        """Sparse target-to-observation distances, excluding ambiguous/unmatched rows.

        Performs one radius-limited vertex search. Work scales with reached edges and
        attached observations, and returns only in-radius pairs (no dense matrix).
        Pass a prepared AttachmentIndex for repeated queries; passing an iterable
        rebuilds the index each time and is suitable only for small local panels.
        """
        if target.status != "matched" or target.projection is None:
            return {}
        if not isinstance(mode, Mode) or not math.isfinite(max_distance_m) or max_distance_m < 0:
            raise ValueError("explicit mode and finite nonnegative distance limit required")
        edge = self._require_projection(target.projection, mode)
        if isinstance(observations, AttachmentIndex):
            if observations.owner is not self or observations.mode != mode:
                raise ValueError("attachment index belongs to another network or mode")
            by_edge = observations.by_edge
        else:
            by_edge = self.index_attachments(observations, mode=mode).by_edge
        result: dict[str, float] = {}

        def record(obs: Attachment, distance: float) -> None:
            if distance <= max_distance_m and (include_self or obs.observation_id != target.observation_id):
                result[obs.observation_id] = min(distance, result.get(obs.observation_id, math.inf))

        for obs in by_edge.get(edge.edge_id, ()):
            delta = obs.projection.measure_m - target.projection.measure_m
            if ((delta >= 0 and edge.foot_direction != FootDirection.BACKWARD) or
                    (delta <= 0 and edge.foot_direction != FootDirection.FORWARD)):
                record(obs, abs(delta))
        frontier = []
        if edge.foot_direction != FootDirection.FORWARD:
            frontier.append((target.projection.measure_m, edge.start_node))
        if edge.foot_direction != FootDirection.BACKWARD:
            frontier.append((edge.geometry.length - target.projection.measure_m, edge.end_node))
        heapq.heapify(frontier)
        settled = set()
        while frontier:
            dist, node = heapq.heappop(frontier)
            if dist > max_distance_m:
                break
            if node in settled:
                continue
            settled.add(node)
            if node in self.blocked_node_ids:
                continue
            for other_node, length, edge_id in self.adj[mode][node]:
                linked = self.edges[edge_id]
                for obs in by_edge.get(edge_id, ()):
                    measure = obs.projection.measure_m
                    tail = measure if node == linked.start_node else length - measure
                    record(obs, dist + tail)
                if other_node not in settled and dist + length <= max_distance_m:
                    heapq.heappush(frontier, (dist + length, other_node))
        return result


def edges_from_geojson(path: str | Path, *, edge_id: str = "edge_id",
                       start_node: str = "u", end_node: str = "v",
                       access: str = "classification",
                       foot_direction: str = "foot_direction") -> list[Edge]:
    """Read a small GeoJSON FeatureCollection with explicit IDs/access and EPSG:2056.

    Larger GeoPackage inputs can be read with geopandas/pyogrio and converted to
    ``Edge`` records. No class-to-walkability inference is performed here.
    """
    obj = json.loads(Path(path).read_text())
    crs = obj.get("crs", {}).get("properties", {}).get("name", "")
    if crs.upper() not in ("EPSG:2056", "URN:OGC:DEF:CRS:EPSG::2056"):
        raise ValueError("GeoJSON must declare EPSG:2056 CRS explicitly")
    if obj.get("type") != "FeatureCollection":
        raise ValueError("GeoJSON FeatureCollection required")
    output = []
    for feature in obj["features"]:
        props = feature["properties"]
        geometry = shape(feature["geometry"])
        if "length_m" in props and abs(float(props["length_m"]) - geometry.length) > 0.05:
            raise ValueError(f"edge {props[edge_id]}: source length differs from geometry")
        output.append(Edge(str(props[edge_id]), str(props[start_node]),
                           str(props[end_node]), geometry,
                           Access(props[access]), props, FootDirection(props[foot_direction])))
    return output


def edges_from_geodataframe(frame, *, edge_id: str = "edge_id",
                            start_node: str = "u", end_node: str = "v",
                            access: str = "classification",
                            foot_direction: str = "foot_direction") -> list[Edge]:
    """Adapt a caller-loaded GeoPackage/GeoJSON GeoDataFrame; geopandas is optional."""
    if frame.crs is None or frame.crs.to_epsg() != 2056:
        raise ValueError("source GeoDataFrame must use EPSG:2056")
    return [Edge(str(row[edge_id]), str(row[start_node]), str(row[end_node]),
                 row.geometry, Access(row[access]), row.to_dict(), FootDirection(row[foot_direction]))
            for _, row in frame.iterrows()]


def blocked_nodes_from_geojson(path: str | Path, *, node_id: str = "node_id",
                               status: str = "barrier_status",
                               blocked_statuses: frozenset[str] = frozenset({"unknown", "blocked"})) -> set[str]:
    """Read parser decisions for route-blocking nodes.

    Unknown barriers stop through-routing in the primary graph. A conditional
    sensitivity can construct another network with a narrower blocked set.
    """
    obj = json.loads(Path(path).read_text())
    crs = obj.get("crs", {}).get("properties", {}).get("name", "")
    if crs.upper() not in ("EPSG:2056", "URN:OGC:DEF:CRS:EPSG::2056"):
        raise ValueError("GeoJSON must declare EPSG:2056 CRS explicitly")
    if obj.get("type") != "FeatureCollection":
        raise ValueError("GeoJSON FeatureCollection required")
    return {str(feature["properties"][node_id]) for feature in obj["features"]
            if feature["properties"][status] in blocked_statuses}
