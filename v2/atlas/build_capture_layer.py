#!/usr/bin/env python
"""build_capture_layer.py — atlas layer: capture composition per partition cell (the confound companion of every content
layer): frames per source, dominant source + its share, source entropy (nats), image-type mix, month coverage where the
manifest has a capture month. Writes v2/atlas/layers/capture_cells.parquet + json. Internal only (sources named);
the public build strips the source columns."""
import json, os, sys, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "graph_pipeline")); sys.path.insert(0, os.path.join(REPO, "v2", "partition"))

def main():
    t0 = time.time()
    from interrogation import io as iio
    from partition import Partition
    P = Partition.load(); fc = np.asarray(P.frame_cell)
    man = iio.manifest_cols(("source", "image_type"), "7b_v2")
    cols = {"source": man.source.astype(str).to_numpy(), "image_type": man.image_type.astype(str).to_numpy()}
    month = None
    for cname in ("captured_month", "month", "captured_at", "capture_day", "datetime"):
        try:
            m = iio.manifest_cols((cname,), "7b_v2")[cname]
            if cname in ("captured_at", "datetime", "capture_day"):
                m = pd.to_datetime(m, errors="coerce").dt.month
            month = pd.to_numeric(m, errors="coerce").to_numpy(); break
        except Exception:
            continue
    df = pd.DataFrame({"cell": fc, "source": cols["source"], "image_type": cols["image_type"]}); df = df[df.cell >= 0]
    if month is not None:
        df["month"] = month[df.index]
    src = pd.crosstab(df.cell, df.source); typ = pd.crosstab(df.cell, df.image_type)
    n = src.sum(1); p = src.div(n, axis=0); ent = -(p * np.log(p.where(p > 0, 1))).sum(1)
    out = pd.DataFrame({"cell_id": src.index, "n": n.to_numpy(), "dominant_source": src.idxmax(1).to_numpy(), "dominant_share": p.max(1).to_numpy(), "source_entropy": ent.to_numpy(), "n_sources": (src > 0).sum(1).to_numpy()})
    for c in src.columns: out[f"src_{c}"] = src[c].to_numpy()
    for c in typ.columns: out[f"type_{c}"] = typ[c].reindex(src.index).fillna(0).to_numpy().astype(np.int64)
    if month is not None:
        mo = pd.crosstab(df.cell, df.month.fillna(0).astype(int)).reindex(src.index).fillna(0)
        out["months_covered"] = (mo.drop(columns=[0], errors="ignore") > 0).sum(1).to_numpy()
        for mth in range(1, 13):
            out[f"month_{mth}"] = mo[mth].to_numpy().astype(np.int64) if mth in mo.columns else 0
    out = out.set_index("cell_id").reindex(P.cells.cell_id).fillna(0).reset_index()
    os.makedirs(os.path.join(HERE, "layers"), exist_ok=True); out.to_parquet(os.path.join(HERE, "layers", "capture_cells.parquet"), index=False)
    json.dump(dict(n_cells=int(len(out)), sources=list(map(str, src.columns)), image_types=list(map(str, typ.columns)), month_column=month is not None, partition_coords_sha1=P.meta["coords_sha1"],
                   built=time.strftime("%FT%T"), seconds=round(time.time() - t0, 1)), open(os.path.join(HERE, "layers", "capture_cells.json"), "w"), indent=1)
    print(f"wrote capture_cells.parquet: {len(out):,} cells; sources {list(src.columns)}; month {'yes' if month is not None else 'no'}; entropy median {float(out.source_entropy.median()):.2f} ({time.time() - t0:.0f}s)")

if __name__ == "__main__":
    main()
