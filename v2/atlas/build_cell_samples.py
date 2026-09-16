#!/usr/bin/env python
"""build_cell_samples.py — atlas layer C: a seeded, source-stratified sample of frames per partition cell (default 4)
with thumbnails, for the cell pages. Frames are resolved by the authoritative key (embedding_file → tar, sample_key +
image_type → member) through corpus_tars.open_tar, never by row position; thumbnails (max side 320 px, JPEG q85) go to
v2/atlas/site/data/thumbs/<cell_id>/<k>.jpg; the table v2/atlas/layers/cell_samples.parquet keeps cell_id, k, row,
image_uid, source, x, y (source stays internal — the public build strips it). Resumable: existing thumbnails are kept."""
import argparse, io, json, os, sys, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "graph_pipeline")); sys.path.insert(0, os.path.join(REPO, "v2", "partition"))
THUMBS = os.path.join(HERE, "site", "data", "thumbs")
def log(m): print(f"[cell-samples {time.strftime('%m-%d %H:%M:%S')}] {m}", flush=True)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--per-cell", type=int, default=4); ap.add_argument("--side", type=int, default=320); ap.add_argument("--seed", type=int, default=20260916); a = ap.parse_args()
    from interrogation import io as iio
    from partition import Partition
    import corpus_tars
    from PIL import Image
    P = Partition.load(); fc = np.asarray(P.frame_cell); t0 = time.time()
    man = iio.manifest_cols(("image_uid", "embedding_file", "sample_key", "image_type", "source"), "7b_v2"); xy = iio.lv95("7b_v2")
    rng = np.random.default_rng(a.seed)
    df = pd.DataFrame({"cell": fc, "u": rng.random(len(fc)), "src": man.source.astype(str).to_numpy()}); df["row"] = np.arange(len(df))
    df = df[df.cell >= 0].sort_values(["cell", "src", "u"]); df["r_src"] = df.groupby(["cell", "src"]).cumcount()
    df = df.sort_values(["cell", "r_src", "u"]); df["k"] = df.groupby("cell").cumcount(); sel = df[df.k < a.per_cell].copy()
    sub = man.iloc[sel.row.to_numpy()]
    sel["image_uid"] = sub.image_uid.astype(str).to_numpy(); sel["embedding_file"] = sub.embedding_file.astype(str).to_numpy()
    sel["member"] = [corpus_tars.member_name(r) for r in sub.itertuples()]
    sel["x"] = xy[sel.row.to_numpy(), 0]; sel["y"] = xy[sel.row.to_numpy(), 1]
    sel["thumb"] = [f"thumbs/{c}/{k}.jpg" for c, k in zip(sel.cell, sel.k)]
    log(f"sample: {len(sel):,} frames over {sel.cell.nunique():,} cells, {sel.embedding_file.nunique():,} tars ({time.time() - t0:.0f}s)")
    have = np.array([os.path.exists(os.path.join(HERE, "site", "data", t)) for t in sel.thumb]); need = sel[~have]
    log(f"thumbnails present {int(have.sum()):,}; to extract {len(need):,}")
    unresolved, n_done, n_tar = 0, 0, 0
    for ef, g in need.groupby("embedding_file"):
        want = {m: t for m, t in zip(g.member, g.thumb)}
        try:
            tf, tp, st = corpus_tars.open_tar(embedding_file=ef)
        except Exception as e:  # noqa: BLE001
            log(f"{ef}: unresolved ({str(e)[:80]})"); unresolved += len(g); continue
        try:
            for m in tf:
                if m.name in want:
                    raw = tf.extractfile(m).read()
                    try:
                        im = Image.open(io.BytesIO(raw)); im = im.convert("RGB"); im.thumbnail((a.side, a.side))
                        p = os.path.join(HERE, "site", "data", want[m.name]); os.makedirs(os.path.dirname(p), exist_ok=True); im.save(p, "JPEG", quality=85)
                        n_done += 1
                    except Exception as e:  # noqa: BLE001
                        log(f"{want[m.name]}: bad image ({str(e)[:60]})"); unresolved += 1
                    del want[m.name]
                    if not want:
                        break
        finally:
            tf.close()
        unresolved += len(want); n_tar += 1
        if n_tar % 100 == 0:
            el = time.time() - t0; log(f"tars {n_tar:,}/{need.embedding_file.nunique():,}, thumbnails {n_done:,} ({el / 60:.1f} min, ETA {(need.embedding_file.nunique() - n_tar) * el / max(n_tar, 1) / 60:.0f} min)")
    out = sel[["cell", "k", "row", "image_uid", "source" if "source" in sel else "src", "x", "y", "thumb"]].rename(columns={"cell": "cell_id", "src": "source"})
    out["has_thumb"] = [os.path.exists(os.path.join(HERE, "site", "data", t)) for t in out.thumb]
    os.makedirs(os.path.join(HERE, "layers"), exist_ok=True); out.to_parquet(os.path.join(HERE, "layers", "cell_samples.parquet"), index=False)
    json.dump(dict(per_cell=a.per_cell, side=a.side, seed=a.seed, n_frames=int(len(out)), n_cells=int(out.cell_id.nunique()), n_thumbs=int(out.has_thumb.sum()), unresolved=int(unresolved),
                   partition_coords_sha1=P.meta["coords_sha1"], resolver="corpus_tars.open_tar", built=time.strftime("%FT%T"), seconds=round(time.time() - t0, 1)),
              open(os.path.join(HERE, "layers", "cell_samples.json"), "w"), indent=1)
    log(f"DONE: {int(out.has_thumb.sum()):,}/{len(out):,} thumbnails, unresolved {unresolved:,} ({(time.time() - t0) / 60:.1f} min)")

if __name__ == "__main__":
    main()
