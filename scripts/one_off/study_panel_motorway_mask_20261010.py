#!/usr/bin/env python3
"""Captures within 20 m of a motorway or expressway (OSM highway = motorway, motorway_link, trunk, trunk_link; car-only roads in
Switzerland), for the study-panel eligibility: single scenes are recaptured on foot (360-degree camera, audio, lidar). Conservative:
overpasses crossing these roads fall inside the buffer too. Source: DISK_2/proxy_data/osm_switzerland/switzerland-latest.osm.pbf.
Output: national/motorway20.npy (bool, national table row order) + MOTORWAY.json. (Claude, 2026-10-10)
"""
import hashlib, json, time
from pathlib import Path
import numpy as np, pyogrio, shapely, geopandas as gpd

NAT = Path('/media/jubooz/DISK_4/study_panel_20261010/national'); PBF = Path('/media/jubooz/DISK_2/proxy_data/osm_switzerland/switzerland-latest.osm.pbf')
t0 = time.time()
g = pyogrio.read_dataframe(PBF, layer='lines', columns=['highway'], where="highway IN ('motorway','motorway_link','trunk','trunk_link')")
g = g.set_crs(4326).to_crs(2056); print(f'{len(g)} motorway/expressway ways in {time.time() - t0:.0f} s', flush=True)
geoms = shapely.buffer(g.geometry.values, 20.0); tree = shapely.STRtree(geoms)
e = np.load(NAT / 'e.npy'); n = np.load(NAT / 'n.npy'); hit = np.zeros(len(e), bool)
for a in range(0, len(e), 500000):
    pts = shapely.points(e[a:a + 500000], n[a:a + 500000]); idx = tree.query(pts, predicate='within')
    hit[a + np.unique(idx[0])] = True
np.save(NAT / 'motorway20.npy', hit)
(NAT / 'MOTORWAY.json').write_text(json.dumps(dict(ways=len(g), buffer_m=20, captures_flagged=int(hit.sum()), captures=len(hit), source=str(PBF),
    source_mtime=PBF.stat().st_mtime, code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), seconds=time.time() - t0), indent=1))
print(f'{int(hit.sum())} of {len(hit)} captures within 20 m ({time.time() - t0:.0f} s)')
