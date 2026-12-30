"""Small topology and access fixture for pedestrian_osm."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from xml.sax.saxutils import escape

from pyproj import Transformer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pedestrian_osm import barrier_status, foot_class, foot_direction, run


def osm_fixture(path):
    nodes = [
        (1, 7.2400, 47.1400, {}),
        (2, 7.2410, 47.1400, {"highway": "crossing"}),
        (3, 7.2420, 47.1400, {"barrier": "gate"}),
        (4, 7.2430, 47.1400, {"barrier": "gate", "foot": "no"}),
        (5, 7.2440, 47.1400, {}),
        (6, 7.2410, 47.1390, {}),
        (7, 7.2410, 47.1410, {}),
        (8, 7.2500, 47.1400, {}),
        (9, 7.2510, 47.1400, {}),
        (10, 7.2405, 47.1395, {}),
        (11, 7.2405, 47.1405, {}),
        (12, 7.2400, 47.1405, {}),
        (13, 7.2410, 47.1405, {}),
        (14, 7.2420, 47.1405, {}),
        (15, 7.2430, 47.1405, {}),
        (16, 7.2400, 47.1410, {"access": "no"}),
        (17, 7.2405, 47.1410, {"foot": "yes", "foot:conditional": "no @ (22:00-06:00)"}),
        (18, 7.2410, 47.1410, {}),
        (19, 7.2415, 47.1410, {}),
        (20, 7.2420, 47.1410, {}),
        (21, 7.2425, 47.1410, {}),
        (22, 7.2430, 47.1410, {}),
        (23, 7.2435, 47.1410, {}),
        (24, 7.2440, 47.1410, {}),
        (25, 7.2440, 47.1415, {}),
        (26, 7.2435, 47.1415, {}),
    ]
    ways = [
        (101, [1, 2, 3, 4, 5], {"highway": "footway", "footway": "sidewalk"}),
        (102, [6, 2, 7], {"highway": "footway", "footway": "crossing"}),
        (103, [10, 11], {"highway": "residential", "oneway": "yes"}),
        (104, [12, 13], {"highway": "footway", "access": "no", "foot": "yes", "oneway:foot": "-1"}),
        (105, [13, 14], {"highway": "footway", "foot": "no"}),
        (106, [14, 15], {"highway": "path", "foot": "permissive"}),
        (107, [8, 9], {"highway": "footway"}),
        (108, [16, 17], {"highway": "primary", "motorroad": "yes"}),
        (109, [17, 18], {"highway": "primary", "motorroad": "yes", "foot": "yes"}),
        (110, [18, 19], {"highway": "service", "service": "driveway"}),
        (111, [19, 20], {"highway": "footway", "oneway": "yes"}),
        (112, [20, 21], {"highway": "pedestrian", "oneway": "yes"}),
        (113, [23, 24, 25, 26, 23], {"highway": "pedestrian", "area": "yes"}),
    ]
    def tags(data):
        return "".join(f'<tag k="{escape(k)}" v="{escape(v)}"/>' for k, v in data.items())
    lines = ['<?xml version="1.0" encoding="UTF-8"?>', '<osm version="0.6" generator="fixture">']
    for nid, lon, lat, data in nodes:
        lines.append(f'<node id="{nid}" lon="{lon}" lat="{lat}" version="1">{tags(data)}</node>')
    for wid, refs, data in ways:
        lines.append(f'<way id="{wid}" version="1">' + "".join(f'<nd ref="{ref}"/>' for ref in refs) + tags(data) + '</way>')
    lines.append('<relation id="201" version="1"><member type="way" ref="101" role="from"/><tag k="type" v="restriction"/><tag k="restriction:foot" v="no_left_turn"/></relation>')
    lines.append('<relation id="202" version="1"><member type="way" ref="113" role="outer"/><tag k="type" v="multipolygon"/><tag k="highway" v="pedestrian"/></relation>')
    lines.append('</osm>')
    path.write_text("\n".join(lines))


class TestPedestrianOSM(unittest.TestCase):
    def test_access_precedence_and_barriers(self):
        self.assertEqual(foot_class({"highway": "footway", "access": "no", "foot": "yes"})[0], "explicit")
        self.assertEqual(foot_class({"highway": "footway", "access": "yes", "foot": "no"})[0], "prohibited")
        self.assertEqual(foot_class({"highway": "cycleway"})[0], "conditional")
        self.assertEqual(foot_class({"highway": "residential", "foot": "use_sidepath"})[0], "conditional")
        self.assertEqual(foot_class({"highway": "residential", "foot": "mystery"})[0], "conditional")
        self.assertEqual(foot_class({"highway": "residential", "motor_vehicle": "no"})[0], "inferred")
        self.assertEqual(foot_class({"highway": "primary", "motorroad": "yes"})[0], "prohibited")
        self.assertEqual(foot_class({"highway": "primary", "motorroad": "yes", "foot": "yes"})[0], "conditional")
        self.assertEqual(foot_class({"highway": "service", "service": "driveway"})[0], "conditional")
        self.assertEqual(foot_class({"highway": "service", "service": "driveway", "access": "yes"})[0], "inferred")
        self.assertEqual(foot_class({"highway": "service", "service": "driveway", "foot": "yes"})[0], "inferred")
        self.assertEqual(foot_class({"highway": "footway", "foot": "yes", "foot:conditional": "no @ (22:00-06:00)"})[0], "conditional")
        self.assertEqual(barrier_status({"barrier": "gate"}), "unknown")
        self.assertEqual(barrier_status({"barrier": "gate", "foot": "no"}), "blocked")
        self.assertEqual(barrier_status({"access": "no"}), "blocked")
        self.assertEqual(barrier_status({"foot": "yes", "foot:conditional": "no @ (22:00-06:00)"}), "unknown")
        self.assertEqual(foot_direction({"oneway": "yes"}), "both")
        self.assertEqual(foot_direction({"highway": "pedestrian", "oneway": "yes"}), "both")
        self.assertEqual(foot_direction({"highway": "footway", "oneway": "yes"}), "unknown")
        self.assertEqual(foot_direction({"oneway:foot": "-1"}), "backward")

    def test_graph_keeps_original_nodes_and_source_binding(self):
        with tempfile.TemporaryDirectory() as td:
            source = Path(td) / "tiny.osm"
            osm_fixture(source)
            xform = Transformer.from_crs(4326, 2056, always_xy=True)
            x0, y0 = xform.transform(7.2415, 47.1400)
            box = (x0 - 350, y0 - 250, x0 + 350, y0 + 250)
            out = Path(td) / "out"
            manifest = run(source, box, out)
            impl = manifest["binding"]["implementation"]
            self.assertEqual(len(impl["parser_sha256"]), 64)
            self.assertEqual(len(impl["test_sha256"]), 64)
            self.assertIn("proj=pipeline", impl["wgs84_to_lv95_operation"]["definition"])
            edges = json.loads((out / "edges.geojson").read_text())["features"]
            nodes = json.loads((out / "nodes.geojson").read_text())["features"]
            self.assertEqual(manifest["counts"]["unsupported_foot_turn_restrictions"], 1)
            self.assertEqual({e["properties"]["way_id"] for e in edges}, {101, 102, 103, 104, 105, 106, 108, 109, 110, 111, 112, 113})
            self.assertFalse(any(e["properties"]["way_id"] == 107 for e in edges))
            byway = {e["properties"]["way_id"]: e["properties"] for e in edges}
            self.assertEqual(byway[104]["classification"], "explicit")
            self.assertEqual(byway[104]["foot_direction"], "backward")
            self.assertEqual(byway[105]["classification"], "prohibited")
            self.assertEqual(byway[106]["classification"], "conditional")
            self.assertEqual(byway[103]["foot_direction"], "both")
            self.assertEqual(byway[108]["classification"], "prohibited")
            self.assertEqual(byway[109]["classification"], "conditional")
            self.assertEqual(byway[110]["classification_reason"], "service_access_unknown")
            self.assertEqual(byway[111]["classification"], "conditional")
            self.assertEqual(byway[111]["foot_direction"], "unknown")
            self.assertEqual(byway[112]["foot_direction"], "both")
            self.assertEqual(byway[113]["area"], "yes")
            self.assertGreater(manifest["length_m_by_classification_reason"]["service_access_unknown"], 0)
            self.assertEqual(manifest["counts"]["area_way_pilot"], 1)
            self.assertEqual(manifest["counts"]["pedestrian_or_area_multipolygons_with_graph_member_pilot"], 1)
            self.assertEqual(byway[102]["tags"]["footway"], "crossing")
            road_endpoints = {p[k] for e in edges if (p := e["properties"])["way_id"] == 103 for k in ("u", "v")}
            sidewalk_endpoints = {p[k] for e in edges if (p := e["properties"])["way_id"] == 101 for k in ("u", "v")}
            self.assertFalse(road_endpoints & sidewalk_endpoints)  # geometric crossing is not a shared OSM node
            node_by_id = {n["properties"]["node_id"]: n["properties"] for n in nodes}
            self.assertEqual(node_by_id[3]["barrier_status"], "unknown")
            self.assertEqual(node_by_id[4]["barrier_status"], "blocked")
            self.assertEqual(node_by_id[16]["barrier_status"], "blocked")
            self.assertEqual(node_by_id[17]["barrier_status"], "unknown")
            self.assertEqual(node_by_id[2]["tags"]["highway"], "crossing")
            self.assertNotIn(10, {e["properties"]["u"] for e in edges if e["properties"]["way_id"] == 101})
            self.assertEqual(manifest, run(source, box, out))  # exact checkpoint reuse
            with self.assertRaisesRegex(RuntimeError, "different source"):
                run(source, (box[0] + 1, *box[1:]), out)

    def test_missing_location_at_pilot_endpoint_fails(self):
        with tempfile.TemporaryDirectory() as td:
            source = Path(td) / "missing.osm"
            source.write_text('''<?xml version="1.0" encoding="UTF-8"?>
<osm version="0.6" generator="fixture">
<node id="1" lon="7.24" lat="47.14" version="1"/>
<way id="10" version="1"><nd ref="1"/><nd ref="999"/><tag k="highway" v="footway"/></way>
</osm>''')
            x, y = Transformer.from_crs(4326, 2056, always_xy=True).transform(7.24, 47.14)
            with self.assertRaisesRegex(RuntimeError, "Missing OSM node location"):
                run(source, (x - 10, y - 10, x + 10, y + 10), Path(td) / "out")
            self.assertFalse((Path(td) / "out" / "edges.geojson").exists())


if __name__ == "__main__":
    unittest.main()
