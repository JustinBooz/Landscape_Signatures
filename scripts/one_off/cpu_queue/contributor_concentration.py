#!/usr/bin/env python
"""Contributor-identity concentration per place unit (review 2026-09-17 blocking finding → queued 13:05).

One Mapillary account supplies a large share of the corpus and no unit carried a per-contributor concentration.
This joins `creator_id` (Mapillary expansion worklist, keyed by the Mapillary image id) and `sequence_id` to the
manifest, and publishes per 1-km cell and per adopted FD lineage: the top contributor's share of frames, the number of
distinct contributors, and the corpus-wide contributor histogram. Frames from non-Mapillary sources carry their source
as the contributor class (Google, Apple: one institutional contributor each; Flickr / Commons: unknown here — the
harvest owner ids are not in the manifest and are reported as 'not joined'). Output:
outputs_v2_7b/content_regions/contributor_concentration.{parquet,md} + per-cell layer contributor_cells.parquet.
Nothing is re-run; this is the badge the parked leave-top-creator-out arm would use.
"""
import os, sys, time
import numpy as np, pandas as pd
G = "/home/jubooz/landscape_signatures/graph_pipeline"; sys.path.insert(0, G)
from interrogation import io as iio   # noqa: E402
WL = os.path.join(os.path.dirname(G), "v2_data", "expansion_crops", "_wsc_work", "wsc_worklist.parquet")   # the scrape worklist (creator_id, sequence_id per Mapillary image id)
OUT = os.path.join(iio.out_dir("7b_v2"), "content_regions")


def main():
    man = iio.manifest_cols(["image_uid", "source", "mapillary_image_id", "lv95_easting", "lv95_northing"], "7b_v2")
    wl = pd.read_parquet(WL, columns=["id", "creator_id", "sequence_id"])
    wl["id"] = wl.id.astype(str); man["mid"] = man.mapillary_image_id.astype(str)
    j = man.merge(wl, left_on="mid", right_on="id", how="left")
    contrib = np.where(j.creator_id.notna(), "mly:" + j.creator_id.astype("Int64").astype(str), np.where(j.source.isin(["google", "apple"]), j.source, "unjoined:" + j.source))
    j["contributor"] = contrib
    joined = float(j.creator_id.notna().mean()); exp = j[j.source == "mapillary_expansion"]
    print(f"joined creator ids for {joined:.1%} of frames ({exp.creator_id.notna().mean():.1%} of the expansion source)", flush=True)
    hist = j.contributor.value_counts(); top = hist.head(15)
    j["gx"] = np.floor(j.lv95_easting / 1000).astype(np.int64); j["gy"] = np.floor(j.lv95_northing / 1000).astype(np.int64)
    lin = pd.read_parquet(os.path.join(OUT, "persistence", "FD", "cells_persistent.parquet"))
    key = {(int(a), int(b)): int(L) for a, b, L in zip(lin.gx, lin.gy, lin.lineage)}
    j["lineage"] = [key.get((int(a), int(b)), -1) for a, b in zip(j.gx, j.gy)]
    def conc(g):
        vc = g.contributor.value_counts(normalize=True)
        return pd.Series({"n_frames": len(g), "n_contributors": int(g.contributor.nunique()), "top_share": float(vc.iloc[0]), "top_contributor": vc.index[0]})
    cells = j.groupby(["gx", "gy"]).apply(conc).reset_index()
    cells.to_parquet(os.path.join(OUT, "contributor_cells.parquet"), index=False)
    byl = j[j.lineage >= 0].groupby("lineage").apply(conc).reset_index()
    byl.to_parquet(os.path.join(OUT, "contributor_concentration.parquet"), index=False)
    lines = [f"# Contributor concentration ({time.strftime('%F %H:%M')})", "",
             f"Creator ids joined for {joined:.1%} of all frames; Google and Apple counted as one institutional contributor each; Flickr / Commons owner ids not in the manifest (badged unjoined).", "",
             "## Corpus-wide top contributors", "", "| contributor | frames | share |", "|---|---|---|"]
    lines += [f"| {k} | {int(v):,} | {v / len(j):.1%} |" for k, v in top.items()]
    lines += ["", f"- cells (1 km) where one contributor supplies > 50 % of frames: {int((cells.top_share > 0.5).sum()):,} of {len(cells):,}",
              "", "## Per adopted FD lineage", "", "| lineage | frames | contributors | top share | top contributor |", "|---|---|---|---|---|"]
    lines += [f"| {int(r.lineage)} | {int(r.n_frames):,} | {int(r.n_contributors):,} | {r.top_share:.1%} | {r.top_contributor} |" for r in byl.sort_values("top_share", ascending=False).itertuples()]
    open(os.path.join(OUT, "contributor_concentration.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines[:26]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
