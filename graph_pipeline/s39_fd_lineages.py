#!/usr/bin/env python
"""s39 on the FD PERSISTENT LINEAGES (backfill, user 2026-09-12 "Go ahead"): the regional-atoms instrument (s39, unchanged code,
its battery marker intact) run with ONE class layer = the FD persistent region set (Amendment 2; finest admitted region per
cell), in its own output directory `regional_atoms_fd/` (own BH family — one family per unit set, as registered per unit set).

  build     copy `cells.parquet`, `elements.parquet`, `units/` from `regional_atoms/`, add the column `fd_region` (lineage id;
            -1 for the 6 % of cells outside every admitted region, excluded like unassigned sites), link `fields/`
  run       membership -> classify -> motifs -> terms (with the targeted caption store) -> report, LAYERS_CLASS = ["fd_region"]
  montages  s39d sheets for the lineage-specific atoms (layer fd_region), 3 per lineage by IndVal + top 20 by z
Usage: python s39_fd_lineages.py build|run|montages
"""
from __future__ import annotations
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "element_atlas"))

B7 = os.path.join(_HERE, "outputs_v2_7b")
SRC = os.path.join(B7, "regional_atoms")
OUT = os.path.join(B7, "regional_atoms_fd")
LINEAGES = os.path.join(B7, "content_regions", "persistence", "FD", "cells_persistent.parquet")
LAYER = "fd_region"


def build():
    os.makedirs(os.path.join(OUT, "units"), exist_ok=True)
    for f in ("cells.parquet", "elements.parquet"):
        shutil.copy2(os.path.join(SRC, f), os.path.join(OUT, f))
    if not os.path.exists(os.path.join(OUT, "fields")):
        os.symlink(os.path.join(SRC, "fields"), os.path.join(OUT, "fields"))
    lin = pd.read_parquet(LINEAGES).set_index("cell").lineage
    fu = pd.read_parquet(os.path.join(SRC, "units", "frame_units.parquet"))
    cu = pd.read_parquet(os.path.join(SRC, "units", "cell_units.parquet"))
    fu[LAYER] = lin.reindex(fu.cell).fillna(-1).to_numpy(np.int64)
    cu[LAYER] = lin.reindex(cu.cell).fillna(-1).to_numpy(np.int64)
    fu.to_parquet(os.path.join(OUT, "units", "frame_units.parquet"), index=False)
    cu.to_parquet(os.path.join(OUT, "units", "cell_units.parquet"), index=False)
    meta = json.load(open(os.path.join(SRC, "units", "units_meta.json")))
    meta["class_columns"] = list(meta["class_columns"]) + [LAYER]
    meta["fd_region"] = {"source": LINEAGES, "n_lineages": int(lin.max()) + 1, "frames_assigned_frac": float((fu[LAYER] >= 0).mean()),
                         "cells_assigned_frac": float((cu[LAYER] >= 0).mean()), "note": "FD persistent region set (Amendment 2), finest admitted region per cell; -1 excluded"}
    json.dump(meta, open(os.path.join(OUT, "units", "units_meta.json"), "w"), indent=2)
    print(f"[s39-fd] built {OUT}: {int(lin.max()) + 1} lineages; frames assigned {meta['fd_region']['frames_assigned_frac']:.3f}, cells {meta['fd_region']['cells_assigned_frac']:.3f}")


def run():
    import s39_regional_atoms as S
    S.LAYERS_CLASS = [LAYER]
    tdir = os.path.join(os.path.dirname(_HERE), "v2_data", "caption_campaign", "targeted")
    stores = [os.path.join(tdir, "regional_atoms")]
    fd_atoms = os.path.join(tdir, "fd_atoms")                      # the lineage-atom caption pass (09-13 → 09-15)
    if os.path.exists(os.path.join(fd_atoms, "TARGETED_CAPTIONS_DONE.marker")):
        stores.append(fd_atoms)
    force_terms = os.environ.get("S39_FD_FORCE_TERMS") == "1"      # re-run terms + report on the enlarged caption union
    for step in ("membership", "classify", "motifs", "terms", "report"):
        argv = [step, "--out-dir", OUT]
        if step == "terms":
            argv += ["--extra-caption-store", ",".join(stores)]
        if step in ("terms", "report") and force_terms:
            argv += ["--force"]
        sys.argv = ["s39_regional_atoms.py"] + argv
        rc = S.main()
        if rc:
            raise SystemExit(f"[s39-fd] step {step} rc={rc}")


def montages():
    import s39d_regional_atom_montages as D
    import time
    mdir = os.path.join(OUT, "montages"); cache = os.path.join(mdir, "_tiles"); os.makedirs(mdir, exist_ok=True)
    sel = D.select(OUT, 3, 20, layer=LAYER)
    D.log(f"{len(sel)} (atom, lineage) sheets over {sel.class_label.nunique()} lineages")
    tiles = D.resolve(D.frames_for(sel, OUT, layer=LAYER)); tiles.to_parquet(os.path.join(mdir, "tiles.parquet"), index=False)
    miss, status = D.extract_images(tiles, cache)
    lines = ["# s39 regional atoms on the FD persistent lineages — exemplar montages (no names)", ""]
    for r in sel.itertuples():
        path = os.path.join(mdir, f"lineage{int(r.class_label)}_a{int(r.atom)}.jpg")
        at = tiles[(tiles.atom == r.atom) & (tiles.zone == r.class_label)]
        if not os.path.exists(path):
            D.sheet(at, r, cache, path)
        lines.append(f"- lineage {int(r.class_label)} · atom a{int(r.atom)} · IndVal {r.indval_g:.2f} · lift {r.log2_lift:.2f} · z {r.z:.1f} · `montages/{os.path.basename(path)}`")
    open(os.path.join(mdir, "index.md"), "w").write("\n".join(lines) + "\n")
    D.log(f"DONE {len(sel)} sheets ({miss} unresolved tiles)")


if __name__ == "__main__":
    {"build": build, "run": run, "montages": montages}[sys.argv[1]]()
