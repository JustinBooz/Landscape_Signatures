#!/usr/bin/env python
"""partition.py — read access to the registered adaptive place partition (`build_partition.py`; RESULTS §5b).

    P = Partition.load()            # cells (DataFrame), frame_cell (int64 per canonical 7b_v2 frame row)
    P.cell_of(xy)                   # cell id for arbitrary LV95 points (spatial record viewpoints, external data)
    P.cells.loc[...]                # id, level, size_m, n_frames, n_squares, bbox, centroid (cx, cy), area_m2, members
Refuses to load when the marker is missing or does not match the builder's code sha (stale partition).
"""
from __future__ import annotations
import hashlib, json, os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
X0, Y0, ROOT = 2_480_000.0, 1_070_000.0, 524_288.0
MASK = (1 << 28) - 1


def _pack(level, ix, iy):
    return (np.int64(level) << 56) | (np.asarray(ix, np.int64) << 28) | np.asarray(iy, np.int64)


class Partition:
    def __init__(self, cells, frame_cell, meta):
        self.cells, self.frame_cell, self.meta = cells, frame_cell, meta
        self._sq = {}                                            # level -> {square id -> cell id}
        for cid, mem in zip(cells.cell_id.to_numpy(), cells.members):
            for m in mem:
                self._sq.setdefault(int(m) >> 56, {})[int(m)] = int(cid)
        self.levels = sorted(self._sq)

    @classmethod
    def load(cls, root=HERE, check=True):
        mk = os.path.join(root, "PARTITION_REGISTERED.marker")
        if not os.path.exists(mk):
            raise SystemExit(f"[partition] REFUSED: {mk} missing — build_partition.py has not passed its battery")
        meta = json.load(open(os.path.join(root, "meta.json"))); m = json.load(open(mk))
        if check:
            sha = hashlib.sha1(open(os.path.join(root, "build_partition.py"), "rb").read()).hexdigest()
            if m.get("code_sha1") != sha or m.get("verdict") != "PASS":
                raise SystemExit("[partition] REFUSED: marker stale (builder changed since registration) — rebuild")
        cells = pd.read_parquet(os.path.join(root, "cells.parquet"))
        fc = np.load(os.path.join(root, "frame_cell.npy"), mmap_mode="r")
        return cls(cells, fc, meta)

    def cell_of(self, xy):
        """cell id per point (LV95, (n, 2)); -1 where no cell owns the point (outside the corpus' squares)."""
        xy = np.asarray(xy, np.float64); out = np.full(len(xy), -1, np.int64); todo = np.ones(len(xy), bool)
        for L in self.levels:                                    # coarse to fine: the first owning square wins
            s = ROOT / 2 ** L
            ix = np.floor((xy[:, 0] - X0) / s).astype(np.int64); iy = np.floor((xy[:, 1] - Y0) / s).astype(np.int64)
            sq = _pack(L, ix, iy); d = self._sq[L]
            hit = np.array([d.get(int(v), -1) for v in sq[todo]], np.int64)
            idx = np.flatnonzero(todo)[hit >= 0]; out[idx] = hit[hit >= 0]; todo[idx] = False
            if not todo.any():
                break
        return out

    def size_of(self, cell_ids):
        return ROOT / 2 ** (np.asarray(cell_ids, np.int64) >> 56)


if __name__ == "__main__":
    P = Partition.load(); c = P.cells
    print(f"{len(c):,} cells; frame_cell {P.frame_cell.shape}; levels {P.levels}")
    test = c[["cx", "cy"]].to_numpy()[:2000]; got = P.cell_of(test)
    print("centroid self-lookup hits its own cell:", float((got == c.cell_id.to_numpy()[:2000]).mean()))
