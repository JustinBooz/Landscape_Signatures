#!/usr/bin/env python
"""s39d — exemplar montages for the zone-specific atoms of the regional-feature test (user ruling
2026-09-06 ~17:40, "Exemplar montages": top-firing frames per zone-specific atom for VISUAL reading; no
names are assigned — atoms stay numbered, the only text on a sheet is measured statistics and ids).

Selection: per joint zone (layer zone_k48) the `--per-zone` atoms classified zone-specific with the highest
IndVal_g in that zone, plus the `--extra-top` zone-specific atoms with the highest z overall. Per (atom, zone):
12 in-zone frames with the highest activation (rows 1-3) and 4 frames from OUTSIDE the zone with the highest
activation (row 4, the contrast). Images are resolved by the authoritative key (embedding_file -> tar,
sample_key + image_type -> member `<key>.<img1|img2>.jpg`), never by row position (2026-06-08 lesson),
through `corpus_tars.open_tar` (the ONE resolver: identity-verified canonical copy, never a glob — audit F16).
Outputs <out>/montages/zone<Z>_a<atom>.jpg, an
index.md, and tiles.parquet (row, image_uid, activation, in_zone per tile) for provenance. Resumable.
"""
from __future__ import annotations
import argparse
import io
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import sparse

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import corpus_tars  # noqa: E402

TILE = 256
COLS, ROWS = 4, 4
N_IN, N_OUT = 12, 4


def log(msg):
    print(f"[s39d {time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)


def select(out, per_zone, extra_top, layer="zone_k48"):
    per = pd.read_parquet(os.path.join(out, "atom_layer_class.parquet"))
    mem = pd.read_parquet(os.path.join(out, "membership.parquet"))
    zs = per[(per.layer == layer) & (per.geo_class == "zone-specific")]
    m = mem[(mem.layer == layer) & mem.member & (mem.log2_lift >= 0.5) & mem.atom.isin(zs.atom)]
    m = m.merge(zs[["atom", "top_class_by_indval"]], on="atom")
    m = m[m.class_label == m.top_class_by_indval]
    top = m.sort_values("indval_g", ascending=False).groupby("class_label").head(per_zone)
    extra = m.sort_values("z", ascending=False).head(extra_top)
    sel = pd.concat([top, extra]).drop_duplicates(["atom", "class_label"])
    return sel.sort_values(["class_label", "indval_g"], ascending=[True, False]).reset_index(drop=True)


def frames_for(sel, out, layer="zone_k48"):
    fu = pd.read_parquet(os.path.join(out, "units", "frame_units.parquet"), columns=["row", layer])
    codes = sparse.load_npz(os.path.join(out, "fields", "codes_selector.npz")).tocsc()
    zone = fu[layer].to_numpy(); rows = fu.row.to_numpy()
    tiles = []
    for r in sel.itertuples():
        col = codes.getcol(int(r.atom)); fr = col.indices; act = col.data
        inz = zone[fr] == int(r.class_label)
        o_in = fr[inz][np.argsort(-act[inz])[:N_IN]]; a_in = np.sort(act[inz])[::-1][:N_IN]
        o_out = fr[~inz][np.argsort(-act[~inz])[:N_OUT]]; a_out = np.sort(act[~inz])[::-1][:N_OUT]
        for pos, a, flag in [(p, v, True) for p, v in zip(o_in, a_in)] + [(p, v, False) for p, v in zip(o_out, a_out)]:
            tiles.append({"atom": int(r.atom), "zone": int(r.class_label), "row": int(rows[pos]), "activation": float(a),
                          "in_zone": bool(flag), "n_fire_in_zone": int(inz.sum()), "n_fire_total": int(len(fr))})
    return pd.DataFrame(tiles)


def resolve(tiles, variant="7b_v2"):
    from interrogation import io as iio
    man = iio.manifest_cols(("image_uid", "embedding_file", "sample_key", "image_type", "source"), variant)
    sub = man.iloc[tiles.row.to_numpy()].reset_index(drop=True)
    tiles = tiles.copy()
    tiles["image_uid"] = sub.image_uid.astype(str).to_numpy()
    tiles["embedding_file"] = sub.embedding_file.astype(str).to_numpy()
    tiles["member"] = [corpus_tars.member_name(r) for r in sub.itertuples()]
    tiles["source"] = sub.source.astype(str).to_numpy()
    return tiles


def extract_images(tiles, cache):
    """Pull each tile's member from its canonical tar via corpus_tars.open_tar (identity-verified)."""
    os.makedirs(cache, exist_ok=True)
    need = tiles[[not os.path.exists(os.path.join(cache, f"{u}.jpg")) for u in tiles.image_uid]]
    unresolved = 0; status = {}
    for ef, g in need.groupby("embedding_file"):
        want = {m: u for m, u in zip(g.member, g.image_uid)}
        try:
            tf, tp, st = corpus_tars.open_tar(embedding_file=ef)
        except Exception as e:  # noqa: BLE001
            log(f"{ef}: unresolved ({str(e)[:80]})"); unresolved += len(g); continue
        status[ef] = st
        try:
            for m in tf:
                if m.name in want:
                    with open(os.path.join(cache, f"{want[m.name]}.jpg"), "wb") as f:
                        f.write(tf.extractfile(m).read())
                    del want[m.name]
                    if not want:
                        break
        finally:
            tf.close()
    return unresolved, status


def sheet(atom_tiles, r, cache, path):
    W, H = COLS * TILE, ROWS * TILE + 64
    im = Image.new("RGB", (W, H), (20, 20, 20))
    d = ImageDraw.Draw(im)
    order = list(atom_tiles[atom_tiles.in_zone].itertuples()) + list(atom_tiles[~atom_tiles.in_zone].itertuples())
    for k, t in enumerate(order[:COLS * ROWS]):
        x, y = (k % COLS) * TILE, (k // COLS) * TILE
        p = os.path.join(cache, f"{t.image_uid}.jpg")
        if os.path.exists(p):
            try:
                tile = Image.open(p).convert("RGB"); tile.thumbnail((TILE, TILE))
                im.paste(tile, (x + (TILE - tile.width) // 2, y + (TILE - tile.height) // 2))
            except Exception:  # noqa: BLE001
                d.rectangle([x, y, x + TILE, y + TILE], outline=(120, 40, 40))
        else:
            d.rectangle([x + 2, y + 2, x + TILE - 2, y + TILE - 2], outline=(90, 90, 90))
            d.text((x + 8, y + 8), "image not on disk", fill=(160, 160, 160))
        d.text((x + 4, y + TILE - 14), f"{'in' if t.in_zone else 'OUT'} · {t.activation:.2f} · {t.source[:12]}", fill=(230, 230, 230))
    foot = (f"7b_v2 atom a{int(r.atom)} · joint zone {int(r.class_label)} · rows 1-3 in-zone (top 12 by activation), row 4 outside the zone · "
            f"IndVal_g {r.indval_g:.2f} [{r.indval_lo:.2f},{r.indval_hi:.2f}] · A_g {r.A_g:.2f} · log2 lift {r.log2_lift:.2f} · z {r.z:.1f} · "
            f"fires in zone {int(atom_tiles.n_fire_in_zone.iloc[0]):,} of {int(atom_tiles.n_fire_total.iloc[0]):,} frames · no name assigned")
    import textwrap
    for i, line in enumerate(textwrap.wrap(foot, width=175)[:3]):
        d.text((8, ROWS * TILE + 6 + 18 * i), line, fill=(240, 240, 240))
    im.save(path, quality=88)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(_HERE, "outputs_v2_7b", "regional_atoms"))
    ap.add_argument("--per-zone", type=int, default=3)
    ap.add_argument("--extra-top", type=int, default=20)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    t0 = time.time()
    mdir = os.path.join(a.out, "montages"); cache = os.path.join(mdir, "_tiles"); os.makedirs(mdir, exist_ok=True)
    sel = select(a.out, a.per_zone, a.extra_top)
    if a.limit:
        sel = sel.head(a.limit)
    log(f"{len(sel)} (atom, zone) sheets over {sel.class_label.nunique()} zones")
    tiles = resolve(frames_for(sel, a.out))
    tiles.to_parquet(os.path.join(mdir, "tiles.parquet"), index=False)
    log(f"{tiles.embedding_file.nunique()} tars needed (canonical copies via corpus_tars)")
    miss, status = extract_images(tiles, cache)
    have = int(sum(os.path.exists(os.path.join(cache, f"{u}.jpg")) for u in tiles.image_uid))
    n_equiv = sum(1 for v in status.values() if v != "identical")
    log(f"images on disk {have:,}/{len(tiles):,} (unresolved {miss}; tars equivalent-not-identical {n_equiv} of {len(status)})")
    lines = ["# s39 regional atoms — exemplar montages (visual reading; no names)", "",
             "Rows 1-3: the 12 in-zone frames with the highest activation; row 4: the 4 highest-activation frames outside the zone.", ""]
    for r in sel.itertuples():
        path = os.path.join(mdir, f"zone{int(r.class_label)}_a{int(r.atom)}.jpg")
        at = tiles[(tiles.atom == r.atom) & (tiles.zone == r.class_label)]
        if not os.path.exists(path):
            sheet(at, r, cache, path)
        lines.append(f"- zone {int(r.class_label)} · atom a{int(r.atom)} · IndVal {r.indval_g:.2f} [{r.indval_lo:.2f},{r.indval_hi:.2f}] · "
                     f"A {r.A_g:.2f} · lift {r.log2_lift:.2f} · z {r.z:.1f} · `montages/{os.path.basename(path)}`")
    with open(os.path.join(mdir, "index.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(mdir, "montages_meta.json"), "w") as f:
        json.dump({"n_sheets": int(len(sel)), "per_zone": a.per_zone, "extra_top": a.extra_top, "tiles": int(len(tiles)),
                   "images_on_disk": have, "unresolved_tiles": int(miss), "tars_equivalent_not_identical": int(n_equiv),
                   "resolver": "corpus_tars.open_tar", "seconds": time.time() - t0,
                   "layout": "4x4 tiles of 256 px; rows 1-3 in-zone, row 4 outside", "names": "none assigned"}, f, indent=1)
    log(f"DONE {len(sel)} sheets -> {mdir} ({(time.time() - t0) / 60:.1f} min)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
