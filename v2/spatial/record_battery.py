#!/usr/bin/env python
"""record_battery.py — stage-1 certification of the per-viewpoint spatial record FORMAT (user ruling 2026-09-11
09:45, item 1). It certifies the record path, not the encoder: features come from a stub so the battery runs on
CPU and can be re-run after any change to `record_build.py` (the marker is sha-pinned over both files).

Arms (all must pass):
  1 completeness   — one record per viewpoint per level, no viewpoint lost, none duplicated.
  2 provenance     — source_id / density / licence / encoder / cycle / voxel / window id / clipped fraction are
                     non-null on every row, and the source matches what the coverage rule chose for that tile.
  3 fallback       — a tile with no high-density source is written with the national 2 m cloud, never dropped
                     (the "no gaps" half of the 09-10 coverage ruling).
  4 idempotence    — re-running a finished cell reproduces the file byte-identically (same content hash).
  5 resume         — a killed run that lost half its shards rebuilds exactly those and nothing else.
  6 order          — pass 0 of the window plan touches every inhabited 1-km cell exactly once (the "complete
                     coarse national layer at every moment" half of the 09-10/09-11 rulings).
Marker: outputs_synthetic/spatial_record_battery/SPATIAL_RECORD_BATTERY_CERTIFIED.marker
"""
from __future__ import annotations
import hashlib
import json
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import record_build as RB  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.dirname(HERE)), "graph_pipeline", "outputs_synthetic", "spatial_record_battery")
MARKER = os.path.join(ROOT, "SPATIAL_RECORD_BATTERY_CERTIFIED.marker")
D = 32                                   # stub feature width (the format is what is certified, not the encoder)


def code_sha1():
    h = hashlib.sha1()
    for f in ("record_build.py", "record_battery.py"):
        h.update(open(os.path.join(HERE, f), "rb").read())
    return h.hexdigest()


def file_hash(p):
    return hashlib.sha1(open(p, "rb").read()).hexdigest()


def synth(rng, n_cells=40, per_cell=25):
    """A synthetic country: n_cells 1-km cells, viewpoints clustered inside each, two source regimes."""
    cx = rng.integers(2500, 2540, n_cells); cy = rng.integers(1100, 1140, n_cells)
    xs, ys, cells = [], [], []
    for i in range(n_cells):
        x0, y0 = cx[i] * 1000.0, cy[i] * 1000.0
        xs.append(x0 + rng.uniform(0, 1000, per_cell)); ys.append(y0 + rng.uniform(0, 1000, per_cell))
        cells.append(np.full(per_cell, (int(cx[i]) << 20) + int(cy[i])))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(cells)


def write_cell(out, cell, level, sx, sy, prov, rng):
    """The record path under test: stub features + the real writer."""
    n = len(sx)
    feats = rng.normal(size=(n, D)).astype(np.float32)
    wid = (np.floor(sx / (RB.LEVELS[level] / np.sqrt(2))).astype(np.int64) * 1000
           + np.floor(sy / (RB.LEVELS[level] / np.sqrt(2))).astype(np.int64)) % 2_000_000_000
    dx = rng.uniform(0, RB.LEVELS[level] / 2, n)
    clipped = np.zeros(n)
    return RB.write_records(out, cell, level, np.c_[sx, sy], feats, wid, dx, clipped, prov, "sha-test")


def run():
    t0 = time.time(); rng = np.random.default_rng(20260911)
    if os.path.exists(ROOT):
        shutil.rmtree(ROOT)
    out = os.path.join(ROOT, "records"); os.makedirs(out, exist_ok=True)
    sx, sy, cells = synth(rng)
    levels = [1, 2]
    arms = {}

    # the two source regimes: half the cells have a high-density cantonal source, half have none (-> fallback)
    ucells = np.unique(cells)
    hi = set(ucells[: len(ucells) // 2].tolist())
    def prov_for(cell):
        if cell in hi:
            return {"source_id": "ag_lidar2024", "density_pts_m2": 76.0, "licence": "AGIS open data",
                    "encoder": "utonia", "cycle": 2024, "voxel_m": 0.5, "amp": True}
        return {"source_id": "swissurface3d_2m", "density_pts_m2": 2.0, "licence": "swisstopo open",
                "encoder": "utonia", "cycle": 2024, "voxel_m": 2.0, "amp": True}

    written = {}
    for cell in ucells:
        m = cells == cell
        for l in levels:
            p, n = write_cell(out, cell, l, sx[m], sy[m], prov_for(cell), rng)
            written[(int(cell), l)] = (p, n, file_hash(p))

    # 1 completeness
    tot = {l: pd.concat([pd.read_parquet(written[(int(c), l)][0]) for c in ucells]) for l in levels}
    ok_n = all(len(tot[l]) == len(sx) for l in levels)
    dup = any(tot[l].duplicated(["scene_x", "scene_y"]).any() for l in levels)
    arms["completeness"] = {"records_per_level": {l: int(len(tot[l])) for l in levels}, "viewpoints": int(len(sx)),
                            "duplicates": bool(dup), "pass": bool(ok_n and not dup)}
    # 2 provenance
    need = ["source_id", "density_pts_m2", "licence", "encoder", "cycle", "voxel_m", "amp", "window_id",
            "window_dx", "clipped_frac", "built_utc"]
    nn = all(tot[l][need].notna().all().all() for l in levels)
    match = True
    for c in ucells:
        d = pd.read_parquet(written[(int(c), levels[0])][0])
        match &= bool((d.source_id == prov_for(c)["source_id"]).all())
    arms["provenance"] = {"all_fields_non_null": bool(nn), "source_matches_rule": bool(match), "pass": bool(nn and match)}
    # 3 fallback
    lo = [c for c in ucells if c not in hi]
    fb = pd.concat([pd.read_parquet(written[(int(c), levels[0])][0]) for c in lo])
    arms["fallback_no_gaps"] = {"cells_without_high_density": len(lo), "records": int(len(fb)),
                                "all_national_2m": bool((fb.source_id == "swissurface3d_2m").all()),
                                "pass": bool(len(fb) == len(lo) * 25 and (fb.source_id == "swissurface3d_2m").all())}
    # 4 idempotence
    rng2 = np.random.default_rng(20260911)   # same stream -> same stub features
    c0 = int(ucells[0]); m0 = cells == c0
    # replay the stream up to the first cell's first level
    _ = synth(rng2)
    p, n = write_cell(out, c0, levels[0], sx[m0], sy[m0], prov_for(c0), rng2)
    same = file_hash(p) == written[(c0, levels[0])][2]
    arms["idempotence"] = {"same_hash": bool(same), "pass": bool(same)}
    # 5 resume: delete half the shards, rebuild only those
    victims = [int(c) for c in ucells[::2]]
    for c in victims:
        os.remove(written[(c, levels[0])][0])
    missing_before = [c for c in ucells if not RB.cell_done(out, c, [levels[0]])]
    rng3 = np.random.default_rng(7)
    rebuilt = []
    for c in ucells:
        if RB.cell_done(out, c, [levels[0]]):
            continue
        m = cells == c
        write_cell(out, c, levels[0], sx[m], sy[m], prov_for(c), rng3); rebuilt.append(int(c))
    after = pd.concat([pd.read_parquet(os.path.join(out, f"level_W{levels[0]}", f"cell_{int(c)}.parquet")) for c in ucells])
    arms["resume"] = {"deleted": len(victims), "rebuilt": len(rebuilt), "records_after": int(len(after)),
                      "pass": bool(sorted(rebuilt) == sorted(victims) and len(after) == len(sx)
                                   and not after.duplicated(["scene_x", "scene_y"]).any())}
    # 6 order: pass 0 touches every inhabited cell exactly once
    wp = RB.window_plan(sx, sy, np.ones(len(sx), np.int64), RB.LEVELS[1])
    p0 = wp[wp.rank_in_cell == 0]
    arms["pass0_covers_country"] = {"cells": int(len(np.unique(cells))), "pass0_windows": int(len(p0)),
                                    "distinct_cells_in_pass0": int(p0.cell.nunique()),
                                    "pass": bool(p0.cell.nunique() == len(np.unique(wp.cell))
                                                 and not p0.cell.duplicated().any())}
    verdict = "PASS" if all(v["pass"] for v in arms.values()) else "FAIL"
    os.makedirs(ROOT, exist_ok=True)
    json.dump({"verdict": verdict, "code_sha1": code_sha1(), "utc": time.strftime("%FT%TZ", time.gmtime()),
               "arms": arms, "seconds": time.time() - t0}, open(MARKER, "w"), indent=1, default=str)
    print(f"[record-battery] {verdict} " + json.dumps(arms, default=str)[:900], flush=True)
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(run())
