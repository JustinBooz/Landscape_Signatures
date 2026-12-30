"""Independent arithmetic fixtures for source-declared pedestrian topology."""

import json
import tempfile
import unittest
from pathlib import Path

from shapely.geometry import LineString

from pedestrian_network import (Access, Edge, FootDirection, Mode, PedestrianNetwork,
                                blocked_nodes_from_geojson, edges_from_geojson)


def edge(name, a, b, coords, access=Access.SUPPORTED):
    return Edge(name, a, b, LineString(coords), access)


class PedestrianNetworkTests(unittest.TestCase):
    def setUp(self):
        # E1 bends through (5, 5): its 14.142 m original arc is not a chord.
        self.net = PedestrianNetwork([
            edge("bend", "a", "b", [(0, 0), (5, 5), (10, 0)]),
            edge("branch", "b", "c", [(10, 0), (20, 0)]),
            edge("parallel", "p", "q", [(0, 2), (10, 2)]),
            # This line crosses branch in 2D, but has distinct endpoint IDs.
            edge("overpass", "u", "v", [(15, -5), (15, 5)]),
            edge("uncertain", "c", "d", [(20, 0), (30, 0)], Access.UNKNOWN),
            edge("closed", "d", "e", [(30, 0), (40, 0)], Access.EXCLUDED),
        ])

    def p(self, name, x, y, mode=Mode.STRICT, radius=0.01, ambiguity=0.0):
        return self.net.project(name, x, y, mode=mode,
                                max_offset_m=radius, ambiguity_margin_m=ambiguity)

    def test_original_arc_and_same_edge_interior(self):
        a = self.p("a", 2.5, 2.5)
        b = self.p("b", 7.5, 2.5)
        self.assertEqual(a.status, "matched")
        self.assertAlmostEqual(a.projection.measure_m, 2.5 * 2**0.5)
        self.assertAlmostEqual(self.net.distance(a.projection, b.projection,
                               mode=Mode.STRICT, max_distance_m=20), 5 * 2**0.5)
        self.assertEqual((a.projection.x, a.projection.y), (2.5, 2.5))

    def test_real_junction_and_limit(self):
        a = self.p("a", 7.5, 2.5)
        b = self.p("b", 13, 0)
        expected = 2.5 * 2**0.5 + 3
        self.assertAlmostEqual(self.net.distance(a.projection, b.projection,
                               mode=Mode.STRICT, max_distance_m=10), expected)
        self.assertIsNone(self.net.distance(a.projection, b.projection,
                          mode=Mode.STRICT, max_distance_m=expected - 0.01))

    def test_disconnected_parallel_and_crossing(self):
        a = self.p("a", 4, 4)
        parallel = self.p("parallel", 4, 2)
        crossing = self.p("crossing", 15, 4)
        self.assertIsNone(self.net.distance(a.projection, parallel.projection,
                          mode=Mode.STRICT, max_distance_m=100))
        self.assertIsNone(self.net.distance(a.projection, crossing.projection,
                          mode=Mode.STRICT, max_distance_m=100))

    def test_offset_ambiguity_and_unmatched(self):
        # Branch and overpass cross in 2D but are disconnected.
        between = self.p("between", 15, 0, radius=0.1, ambiguity=0)
        self.assertEqual(between.status, "ambiguous")
        self.assertEqual({p.edge_id for p in between.alternatives}, {"branch", "overpass"})
        self.assertAlmostEqual(between.projection.offset_m, 0)
        self.assertEqual(self.p("far", 100, 100, radius=2).status, "unmatched")
        offset = self.p("offset", 12, 1, radius=2)
        self.assertAlmostEqual(offset.projection.offset_m, 1)
        self.assertEqual((offset.projection.x, offset.projection.y), (12, 0))

    def test_access_modes_and_sparse_neighborhood(self):
        start = self.p("start", 19, 0)
        branch = self.p("branch", 12, 0)
        unknown_strict = self.p("unknown", 25, 0)
        unknown_possible = self.p("unknown", 25, 0, mode=Mode.PERMISSIVE)
        self.assertEqual(unknown_strict.status, "unmatched")
        self.assertEqual(unknown_possible.status, "matched")
        self.assertEqual(self.p("closed", 35, 0, mode=Mode.PERMISSIVE).status, "unmatched")
        around = self.net.neighborhood(start, [start, branch, unknown_strict],
                                       mode=Mode.STRICT, max_distance_m=8)
        self.assertEqual(around, {"branch": 7})
        start_possible = self.p("start", 19, 0, mode=Mode.PERMISSIVE)
        around = self.net.neighborhood(start_possible, [start_possible, branch, unknown_possible],
                                       mode=Mode.PERMISSIVE, max_distance_m=8)
        self.assertEqual(around, {"branch": 7, "unknown": 6})
        around = self.net.neighborhood(start_possible, [branch, unknown_possible],
                                       mode=Mode.PERMISSIVE, max_distance_m=6)
        self.assertEqual(around, {"unknown": 6})

    def test_public_primary_includes_inferred_but_excludes_conditional(self):
        net = PedestrianNetwork([
            edge("explicit", "a", "b", [(0, 0), (10, 0)], Access.EXPLICIT),
            edge("inferred", "b", "c", [(10, 0), (20, 0)], Access.INFERRED),
            edge("conditional", "c", "d", [(20, 0), (30, 0)], Access.CONDITIONAL),
        ])
        start = net.project("start", 5, 0, mode=Mode.PUBLIC, max_offset_m=0)
        inferred = net.project("inferred", 15, 0, mode=Mode.PUBLIC, max_offset_m=0)
        conditional = net.project("conditional", 25, 0, mode=Mode.PUBLIC, max_offset_m=0)
        self.assertEqual(inferred.status, "matched")
        self.assertEqual(conditional.status, "unmatched")
        self.assertEqual(net.distance(start.projection, inferred.projection,
                         mode=Mode.PUBLIC, max_distance_m=20), 10)
        self.assertEqual(net.project("inferred", 15, 0, mode=Mode.STRICT,
                         max_offset_m=0).status, "unmatched")
        self.assertEqual(net.project("conditional", 25, 0, mode=Mode.PERMISSIVE,
                         max_offset_m=0).status, "matched")

    def test_parallel_near_tie_ambiguous_even_with_remote_connection(self):
        net = PedestrianNetwork([
            edge("lower", "a", "b", [(0, 0), (100, 0)]),
            edge("upper", "c", "d", [(0, 2), (100, 2)]),
            edge("distant_join", "b", "d", [(100, 0), (100, 2)]),
        ])
        tie = net.project("tie", 5, 1, mode=Mode.PUBLIC,
                          max_offset_m=1.1, ambiguity_margin_m=0)
        self.assertEqual(tie.status, "ambiguous")
        self.assertEqual({p.edge_id for p in tie.alternatives}, {"lower", "upper"})
        junction = net.project("junction", 100, 0, mode=Mode.PUBLIC,
                               max_offset_m=0, ambiguity_margin_m=0)
        self.assertEqual(junction.status, "matched")

    def test_short_same_way_segments_near_vertex_are_equivalent(self):
        for second_coords, query_y in (([(10, 0), (20, 0)], 5),
                                       ([(10, 0), (15, 5)], -5)):
            net = PedestrianNetwork([
                Edge("first", "a", "b", LineString([(0, 0), (10, 0)]),
                     Access.EXPLICIT, {"way_id": 77}),
                Edge("second", "b", "c", LineString(second_coords),
                     Access.EXPLICIT, {"way_id": 77}),
            ])
            near = net.project("near", 8, query_y, mode=Mode.PUBLIC,
                               max_offset_m=6, ambiguity_margin_m=1)
            old = net.project("near", 8, query_y, mode=Mode.PUBLIC,
                              max_offset_m=6, ambiguity_margin_m=1,
                              adjacent_way_equivalence_m=0)
            self.assertEqual(near.status, "matched")
            self.assertEqual(old.status, "ambiguous")

    def test_unknown_foot_direction_is_excluded(self):
        net = PedestrianNetwork([Edge("u", "a", "b", LineString([(0, 0), (10, 0)]),
                                      Access.EXPLICIT, foot_direction=FootDirection.UNKNOWN)])
        for mode in Mode:
            self.assertEqual(net.project("x", 5, 0, mode=mode,
                             max_offset_m=0).status, "unmatched")

    def test_reusable_index_matches_direct_neighborhood(self):
        target = self.p("target", 12, 0)
        others = [self.p("near", 18, 0), self.p("far", 2.5, 2.5),
                  self.p("unmatched", 300, 300)]
        index = self.net.index_attachments(others, mode=Mode.PUBLIC)
        direct = self.net.neighborhood(target, others, mode=Mode.PUBLIC,
                                       max_distance_m=10)
        prepared = self.net.neighborhood(target, index, mode=Mode.PUBLIC,
                                         max_distance_m=10)
        self.assertEqual(direct, prepared)
        self.assertEqual(prepared, {"near": 6})
        with self.assertRaisesRegex(ValueError, "another network or mode"):
            self.net.neighborhood(target, index, mode=Mode.STRICT, max_distance_m=10)

    def test_explicit_node_identity_and_coordinate_consistency(self):
        with self.assertRaisesRegex(ValueError, "inconsistent endpoint"):
            PedestrianNetwork([edge("one", "a", "b", [(0, 0), (1, 0)]),
                               edge("two", "b", "c", [(2, 0), (3, 0)])])
        # Same geometric endpoint but different IDs stays disconnected.
        net = PedestrianNetwork([edge("one", "a", "b", [(0, 0), (1, 0)]),
                                 edge("two", "x", "y", [(1, 0), (2, 0)])])
        a = net.project("a", 0, 0, mode=Mode.STRICT, max_offset_m=0.1)
        b = net.project("b", 2, 0, mode=Mode.STRICT, max_offset_m=0.1)
        self.assertIsNone(net.distance(a.projection, b.projection,
                          mode=Mode.STRICT, max_distance_m=10))

    def test_pedestrian_oneway_and_blocked_barrier_node(self):
        forward = Edge("f", "a", "b", LineString([(0, 0), (10, 0)]),
                       Access.EXPLICIT, foot_direction=FootDirection.FORWARD)
        next_edge = edge("next", "b", "c", [(10, 0), (20, 0)])
        net = PedestrianNetwork([forward, next_edge])
        left = net.project("left", 2, 0, mode=Mode.STRICT, max_offset_m=0)
        right = net.project("right", 8, 0, mode=Mode.STRICT, max_offset_m=0)
        far = net.project("far", 18, 0, mode=Mode.STRICT, max_offset_m=0)
        self.assertEqual(net.distance(left.projection, right.projection,
                         mode=Mode.STRICT, max_distance_m=20), 6)
        self.assertIsNone(net.distance(right.projection, left.projection,
                          mode=Mode.STRICT, max_distance_m=20))
        self.assertEqual(net.distance(right.projection, far.projection,
                         mode=Mode.STRICT, max_distance_m=20), 10)
        self.assertEqual(net.neighborhood(right, [left, far], mode=Mode.STRICT,
                         max_distance_m=20), {"far": 10})
        blocked = PedestrianNetwork([forward, next_edge], blocked_node_ids={"b"})
        left_b = blocked.project("left", 2, 0, mode=Mode.STRICT, max_offset_m=0)
        far_b = blocked.project("far", 18, 0, mode=Mode.STRICT, max_offset_m=0)
        self.assertIsNone(blocked.distance(left_b.projection, far_b.projection,
                          mode=Mode.STRICT, max_distance_m=20))

    def test_geojson_requires_crs_and_explicit_access(self):
        data = {"type": "FeatureCollection", "crs": {"type": "name", "properties": {"name": "EPSG:2056"}},
                "features": [{"type": "Feature", "properties": {"edge_id": "e", "u": "a",
                              "v": "b", "classification": "explicit", "foot_direction": "both", "length_m": 1},
                              "geometry": {"type": "LineString", "coordinates": [[0, 0], [1, 0]]}}]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "edges.geojson"
            path.write_text(json.dumps(data))
            self.assertEqual(edges_from_geojson(path)[0].access, Access.SUPPORTED)
            del data["crs"]
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "EPSG:2056"):
                edges_from_geojson(path)

    def test_barrier_status_loader(self):
        data = {"type": "FeatureCollection", "crs": {"type": "name", "properties": {"name": "EPSG:2056"}},
                "features": [{"properties": {"node_id": str(i), "barrier_status": status}}
                             for i, status in enumerate(("none", "allowed", "unknown", "blocked"))]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nodes.geojson"
            path.write_text(json.dumps(data))
            self.assertEqual(blocked_nodes_from_geojson(path), {"2", "3"})


if __name__ == "__main__":
    unittest.main()
