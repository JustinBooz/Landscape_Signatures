"""Pitch / roll / heading for every Biel Streetside panorama (the ledger stage kept only position and compass): the same bbox
quadtree sweep as ledger.stage_streetside, storing the attitude fields. Output distortion_audit/bing_attitude.parquet."""
import json, time, sys
from pathlib import Path
import pandas as pd
from streetlevel import streetside
R = Path('/home/jubooz/landscape_signatures'); A = R / 'v2_data/biel_acquisition_20260930'; fp = json.loads((A / 'scope.json').read_text()) if (A / 'scope.json').exists() else None
sys.path.insert(0, str(R / 'scripts/corpus_expansion/biel_acquisition')); import ledger as LG
fp = LG.footprint() if hasattr(LG, 'footprint') else fp
b = fp['bbox_wgs84']; stack = [(b[3], b[0], b[1], b[2])]; rows = {}; calls = 0
while stack:
    north, west, south, east = stack.pop(); res = streetside.find_panoramas_in_bbox(north, west, south, east, limit=50) or []; calls += 1; time.sleep(0.2)
    if len(res) >= 50 and (north - south) > 0.002:   # the ledger stage's guard against endless splitting
        mlat = (north + south) / 2; mlon = (west + east) / 2; stack += [(north, west, mlat, mlon), (north, mlon, mlat, east), (mlat, west, south, mlon), (mlat, mlon, south, east)]
    for p in res: rows[str(p.id)] = dict(id=str(p.id), lat=p.lat, lon=p.lon, heading=p.heading, pitch=p.pitch, roll=p.roll, date=str(p.date)[:10])
    if calls % 500 == 0: print(f'{calls} calls, {len(rows)} panoramas', flush=True)
pd.DataFrame(list(rows.values())).to_parquet(A / 'distortion_audit/bing_attitude.parquet', index=False); print(f'done: {calls} calls, {len(rows)} panoramas', flush=True)
