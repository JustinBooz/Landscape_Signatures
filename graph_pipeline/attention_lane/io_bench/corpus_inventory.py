#!/usr/bin/env python
"""Corpus inventory for the single-read attention-lane pass (read-only; CPU; no model).

Answers: how the 16,576,564 frames are enumerated, which tar each shard is read from, on which drive / file system /
device type, how large; and how the ViT-L patch stream split and resumed its work (from its own records).

Truth sources (read, never written):
  - training_data_v2_7b/<stem>.pt           the 2,028 CLS shards that ENUMERATE the corpus (row order = sample_keys,
                                             image_type); scripts/archive_ingestion/extract_vitl_patch_stream.py:139-142
  - <ROOT>/<stem>.vitl.rows.json             the tar the ViT-L stream actually read per shard (tar_path) + rows /
                                             n_done / n_missing / seconds / img_per_s (extract_vitl_patch_stream.py:489-518)
  - graph_pipeline/outputs_v2_7b/canonical_tar_index.parquet   the registered resolver's index (corpus_tars.py:1-18)
  - graph_pipeline/outputs_v2_vitl/patch_stream_index.json     stem -> sidecar root

Writes graph_pipeline/attention_lane/io_bench/corpus_inventory.json (+ .csv per shard).
Run: nice -n 10 <baukultur_vpr python> corpus_inventory.py
"""
import json
import os
import subprocess
import sys
import time

import pandas as pd

R = "/home/jubooz/landscape_signatures"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_META = os.path.join(R, "graph_pipeline", "outputs_v2_vitl")
INDEX = os.path.join(OUT_META, "patch_stream_index.json")
TAR_INDEX = os.path.join(R, "graph_pipeline", "outputs_v2_7b", "canonical_tar_index.parquet")


def mounts():
    """mount point -> (fstype, device, rotational) from findmnt + lsblk (no writes)."""
    fm = json.loads(subprocess.run(["findmnt", "-J", "-o", "TARGET,SOURCE,FSTYPE"], capture_output=True,
                                   text=True).stdout)
    out = {}

    def walk(n):
        for c in n:
            out[c["target"]] = {"fstype": c["fstype"], "source": c["source"]}
            walk(c.get("children", []))
    walk(fm["filesystems"])
    lb = json.loads(subprocess.run(["lsblk", "-J", "-o", "NAME,ROTA,TRAN,MODEL,PKNAME"], capture_output=True,
                                   text=True).stdout)
    rota = {}

    def walk2(n, parent=None):
        for c in n:
            rota["/dev/" + c["name"]] = {"rota": c.get("rota"), "tran": c.get("tran") or (parent or {}).get("tran"),
                                         "model": c.get("model") or (parent or {}).get("model")}
            walk2(c.get("children", []), c)
    walk2(lb["blockdevices"])
    for m in out.values():
        m.update(rota.get(m["source"], {}))
    return out


def mount_of(path, mt):
    p = os.path.realpath(path)
    best = "/"
    for m in mt:
        if (p == m or p.startswith(m.rstrip("/") + "/")) and len(m) > len(best):
            best = m
    return best


def main():
    t0 = time.time()
    idx = json.load(open(INDEX))
    ti = pd.read_parquet(TAR_INDEX).set_index("stem")
    mt = mounts()
    rows = []
    for stem, root in sorted(idx.items()):
        rj = os.path.join(root, stem + ".vitl.rows.json")
        rec = json.load(open(rj))
        tp = rec.get("tar_path")
        size = os.path.getsize(tp) if tp and os.path.exists(tp) else 0
        m = mount_of(tp, mt) if tp else None
        rows.append({"stem": stem, "prefix": stem.split("__")[0], "source_group": stem.split("__")[1].rsplit("-", 1)[0],
                     "rows": rec["rows"], "n_done": rec["n_done"], "n_missing": rec["n_missing"],
                     "n_decode_fail": rec.get("n_decode_fail", 0), "tar_path": tp, "tar_bytes": size,
                     "tar_mount": m, "tar_fstype": mt.get(m, {}).get("fstype") if m else None,
                     "tar_rota": mt.get(m, {}).get("rota") if m else None,
                     "tar_tran": mt.get(m, {}).get("tran") if m else None,
                     "resolver_path": ti.loc[stem, "tar_path"] if stem in ti.index else None,
                     "resolver_status": ti.loc[stem, "status"] if stem in ti.index else None,
                     "sidecar_root": root, "stream_seconds": rec.get("seconds"), "stream_img_per_s": rec.get("img_per_s"),
                     "saved_at": rec.get("saved_at")})
    d = pd.DataFrame(rows)
    d["same_as_resolver"] = [(a == b) or (pd.isna(a) and pd.isna(b)) for a, b in zip(d.tar_path, d.resolver_path)]
    d.to_csv(os.path.join(HERE, "corpus_inventory_shards.csv"), index=False)
    g = d.groupby(["tar_mount", "tar_fstype", "tar_rota", "tar_tran"], dropna=False).agg(
        shards=("stem", "size"), rows=("rows", "sum"), n_done=("n_done", "sum"), tar_GB=("tar_bytes", lambda s: s.sum() / 1e9))
    g["bytes_per_frame_kB"] = g.tar_GB * 1e6 / g.rows
    gp = d.groupby(["prefix", "source_group"]).agg(shards=("stem", "size"), rows=("rows", "sum"),
                                                     tar_GB=("tar_bytes", lambda s: s.sum() / 1e9))
    out = {
        "built": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": round(time.time() - t0, 1),
        "n_shards": int(len(d)), "rows_total": int(d.rows.sum()), "n_done_total": int(d.n_done.sum()),
        "n_missing_total": int(d.n_missing.sum()), "n_decode_fail_total": int(d.n_decode_fail.sum()),
        "tar_GB_total": round(float(d.tar_bytes.sum() / 1e9), 1),
        "mean_tar_kB_per_frame": round(float(d.tar_bytes.sum() / d.rows.sum() / 1e3), 1),
        "shards_tar_path_equals_registered_resolver": int(d.same_as_resolver.sum()),
        "shard_rows_quantiles": {q: int(d.rows.quantile(q)) for q in (0, 0.1, 0.5, 0.9, 1.0)},
        "by_mount": [dict(zip(["mount", "fstype", "rota", "tran"], k), **{kk: (round(float(vv), 2) if isinstance(vv, float) else int(vv)) for kk, vv in v.items()})
                     for k, v in g.to_dict("index").items()],
        "by_source": [dict(zip(["prefix", "source_group"], k), **{kk: (round(float(vv), 2) if isinstance(vv, float) else int(vv)) for kk, vv in v.items()})
                      for k, v in gp.to_dict("index").items()],
        "sidecar_roots": d.sidecar_root.value_counts().to_dict(),
    }
    json.dump(out, open(os.path.join(HERE, "corpus_inventory.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "by_source"}, indent=1))
    print(pd.DataFrame(out["by_source"]).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
