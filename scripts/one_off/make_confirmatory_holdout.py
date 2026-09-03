#!/usr/bin/env python
"""
make_confirmatory_holdout.py — generate the v2 confirmatory spatial holdout (audit V2-22; D15).

Seeded, committed BEFORE any v2 embedding exists. Holdout = 12% of populated H3 resolution-6 cells
(seed 0). Buffer = a thin shell of r7 cells (1 r7-ring around the holdout cells' r7 children,
~1.2-2.4 km wide) excluded from the development partition — wide enough for the km-scale spatial
autocorrelation of the gate statistics without sacrificing half the corpus (an r5/r6 full-cell ring
buffer proved to exclude 30-50% of rows). Depends only on v1 manifest coordinates.

Output: graph_pipeline/outputs/crop_audit/confirmatory_holdout_r6.json
  {holdout_cells_r6, buffer_cells_r7, dev/holdout/buffer row fractions (v1), params}

Discipline (registered in PREREGISTRATION.md v2): during v2 development all gate statistics are
computed with --holdout exclude (dev partition = rows outside holdout r6 cells and buffer r7 shell).
The single final confirmatory pass recomputes every gate full-data after analysis choices freeze;
dev-vs-full deltas are reported per gate.
"""
import os, json
os.environ.setdefault("OMP_NUM_THREADS", "6")
import numpy as np
import pandas as pd
import h3

REPO = "/home/jubooz/landscape_signatures"
OUT = f"{REPO}/graph_pipeline/outputs/crop_audit/confirmatory_holdout_r6.json"
SEED = 0
RES = 6            # holdout cell resolution (~3.7 km edge)
BUF_RES = 7        # buffer shell resolution (~1.2 km edge)
FRAC = 0.12

try:  # h3 v4 api
    to_cell = h3.latlng_to_cell
    ring1 = lambda c: h3.grid_ring(c, 1)
    children = lambda c: h3.cell_to_children(c, BUF_RES)
except AttributeError:  # h3 v3 api
    to_cell = h3.geo_to_h3
    ring1 = lambda c: h3.hex_ring(c, 1)
    children = lambda c: h3.h3_to_children(c, BUF_RES)

m = pd.read_parquet(f"{REPO}/graph_pipeline/outputs/manifest.parquet", columns=["lat", "lon"])
ok = m["lat"].notna().values & m["lon"].notna().values
lat = m["lat"].values[ok]
lon = m["lon"].values[ok]

print("assigning r6/r7 cells to all rows ...", flush=True)
r6 = np.array([to_cell(a, o, RES) for a, o in zip(lat, lon)])
r7 = np.array([to_cell(a, o, BUF_RES) for a, o in zip(lat, lon)])

populated = sorted(set(r6.tolist()))
rng = np.random.default_rng(SEED)
n_hold = max(1, int(round(FRAC * len(populated))))
holdout = sorted(rng.choice(np.array(populated, dtype=object), size=n_hold, replace=False).tolist())
hold_set = set(holdout)

# thin buffer: 1 r7-ring around the holdout cells' r7 children, excluding the children themselves
child_set = set()
for c in holdout:
    child_set.update(children(c))
shell = set()
for c in child_set:
    shell.update(ring1(c))
shell -= child_set
buffer_shell = sorted(shell)
buf_set = set(buffer_shell)

# Membership and shell must share one geometry: H3 children do NOT tile their parent, so rows
# whose r7 cell is a holdout child but whose exact r6 cell is a neighbour would otherwise land in
# DEV (verified: ~0.7% leakage). Buffer therefore includes the child cells themselves.
buf_or_child = buf_set | child_set
in_hold = np.fromiter((c in hold_set for c in r6), bool, len(r6))
in_buf = (~in_hold) & np.fromiter((c in buf_or_child for c in r7), bool, len(r7))
out = {"holdout_resolution": RES, "buffer_resolution": BUF_RES, "seed": SEED,
       "cell_fraction": FRAC, "n_populated_cells_r6": len(populated),
       "n_holdout_cells_r6": len(holdout), "n_buffer_cells_r7": len(buffer_shell),
       "v1_row_frac_holdout": round(float(in_hold.mean()), 5),
       "v1_row_frac_buffer": round(float(in_buf.mean()), 5),
       "v1_row_frac_dev": round(float((~in_hold & ~in_buf).mean()), 5),
       "holdout_cells_r6": holdout, "buffer_cells_r7": buffer_shell}
with open(OUT, "w") as f:
    json.dump(out, f, indent=1)
print(f"wrote {OUT}: {len(holdout)} holdout r6 cells, {len(buffer_shell)} buffer r7 cells; "
      f"row fractions holdout={out['v1_row_frac_holdout']} buffer={out['v1_row_frac_buffer']} "
      f"dev={out['v1_row_frac_dev']}")
