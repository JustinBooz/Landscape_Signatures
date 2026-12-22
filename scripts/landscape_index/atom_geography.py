"""Observed geography of region atoms on the released Swiss selector.

Each source cell is a photographed 1 km LV95 cell. ``field_incidence`` is the
fraction of selector photographs in that cell on which the atom fires. These
counts describe photographed observations, not the fraction of land covered by
an element. Display aggregation sums the underlying numerators and denominators.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .spatial import bounds
except ImportError:  # service.py also imports this module from its local script directory
    from spatial import bounds


SOURCE = Path(__file__).resolve().parents[2] / "graph_pipeline/outputs_v2_vitl/regional_atoms"
SCOPE = (
    "Observed incidence of a region atom among the 9,525,693 photographed selector views. "
    "Cells without photographs are unknown, not absent. Incidence is not land-area prevalence, "
    "a validated object label, or an image-conditioned geographic prediction."
)


def _cell_size(bbox, pixels):
    if not 100 <= pixels <= 3000:
        raise ValueError("Map width must be 100 through 3000 pixels")
    span = max(bbox[2] - bbox[0], bbox[3] - bbox[1])
    target = max(1000.0, span / max(32, min(80, pixels / 10)))
    decade = 10 ** math.floor(math.log10(target))
    return float(next(v * decade for v in (1, 2, 2.5, 5, 10) if v * decade >= target))


class AtomGeography:
    def __init__(self, source=SOURCE):
        self.source = Path(source)
        cells = self.source / "cells.parquet"
        field = self.source / "fields/field_incidence.npy"
        meta = self.source / "fields/fields_meta.json"
        self.cells = pd.read_parquet(cells, columns=["cell", "gx", "gy", "n", "powered"])
        self.field = np.load(field, mmap_mode="r")
        self.meta = __import__("json").loads(meta.read_text())
        if self.field.shape != (len(self.cells), 32768) or self.meta.get("n_cells") != len(self.cells):
            raise ValueError("Released region-atom field and cell rows differ")
        if int(self.cells.n.sum()) != self.meta.get("n_frames") or not np.array_equal(
                self.cells.cell.to_numpy(), self.cells.gx.to_numpy() * (1 << 20) + self.cells.gy.to_numpy()):
            raise ValueError("Released region-atom cell identity or selector count differs")
        self.signatures = {str(p): (p.stat().st_dev, p.stat().st_ino, p.stat().st_size, p.stat().st_mtime_ns)
                           for p in (cells, field, meta)}
        self.gx = self.cells.gx.to_numpy(np.int64)
        self.gy = self.cells.gy.to_numpy(np.int64)
        self.n = self.cells.n.to_numpy(np.int64)

    def map(self, atom, bbox, pixels=1000):
        started = time.monotonic()
        if not isinstance(atom, int) or not 0 <= atom < self.field.shape[1]:
            raise ValueError("Unknown region atom")
        b = bounds(bbox)
        cell_m = _cell_size(b, int(pixels))
        for name, signature in self.signatures.items():
            p = Path(name)
            if (p.stat().st_dev, p.stat().st_ino, p.stat().st_size, p.stat().st_mtime_ns) != signature:
                raise ValueError("Region-atom source changed; restart after checking the release")
        # The source cell is the atomic observation unit. A half-open viewport
        # includes its centre; zoom cannot invent a finer atom measurement.
        e = self.gx * 1000 + 500
        n = self.gy * 1000 + 500
        sel = (e >= b[0]) & (e < b[2]) & (n >= b[1]) & (n < b[3])
        rows = np.flatnonzero(sel)
        if not len(rows):
            return dict(atom_id=atom, bbox=b.tolist(), cell_m=cell_m, items=[], totals=dict(views=0, matches=0, cells=0),
                        population=dict(selector_views=int(self.n.sum()), observed_cells=len(self.n)), scope=SCOPE,
                        seconds=time.monotonic() - started)
        rate = np.array(self.field[rows, atom], dtype=np.float64)
        if not np.isfinite(rate).all() or np.any((rate < 0) | (rate > 1)):
            raise ValueError("Invalid released atom incidence")
        views = self.n[rows]
        hits = np.rint(rate * views).astype(np.int64)
        if np.max(np.abs(rate * views - hits)) > 0.01:
            raise ValueError("Atom incidence does not reconstruct photographed counts")
        ix = np.floor(e[rows] / cell_m).astype(np.int64)
        iy = np.floor(n[rows] / cell_m).astype(np.int64)
        keys, inv = np.unique(np.column_stack((ix, iy)), axis=0, return_inverse=True)
        counts = np.bincount(inv, weights=views, minlength=len(keys)).astype(np.int64)
        matched = np.bincount(inv, weights=hits, minlength=len(keys)).astype(np.int64)
        observed = np.bincount(inv, minlength=len(keys))
        qualified = np.bincount(inv, weights=self.cells.powered.to_numpy()[rows], minlength=len(keys))
        items = [dict(e=float(keys[i, 0] * cell_m), n=float(keys[i, 1] * cell_m),
                      views=int(counts[i]), matches=int(matched[i]), rate=float(matched[i] / counts[i]),
                      observed_1km_cells=int(observed[i]), powered_1km_cells=int(qualified[i]))
                 for i in range(len(keys))]
        return dict(atom_id=atom, bbox=b.tolist(), cell_m=cell_m, mode="observed_cells", items=items,
                    totals=dict(views=int(views.sum()), matches=int(hits.sum()), cells=len(rows)),
                    population=dict(selector_views=int(self.n.sum()), observed_cells=len(self.n),
                                    powered_cells=int(self.cells.powered.sum()), source="regional_atoms/fields/field_incidence.npy"),
                    denominator="Selector photographs in each observed 1 km cell, summed within display cells; no interpolation",
                    boundary="The source cell centre lies inside the half-open viewport [west,east) × [south,north)",
                    scope=SCOPE, seconds=time.monotonic() - started)
