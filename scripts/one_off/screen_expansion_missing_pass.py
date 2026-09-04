#!/usr/bin/env python
"""Second pass of the corpus-wide expansion identity screen (audit 2026-09-02).

The main screener resolves a frame's tar by `embedding_file` (shard index N ->
tar N). The 2026-08-05 restore audit recorded that the RE-DOWNLOAD's tar
membership drifted vs the original scrape (overlap 4,954-4,999 / 5,000, "all
joins must go by sample_key"), so ~1.2% of frames per tar are reported
`member_missing` although they exist in a NEIGHBOURING tar. Verified on tar
000131: 214/214 "missing" keys resolve through the re-download status ledger
(`status-NNNNNN.parquet`, one per landed tar) to tars 000130/000132.

This pass: collect member_missing rows -> resolve their CURRENT tar via the
status ledgers -> stream those tars -> write parts under
PARTS/missing_pass/<tar>.parquet with status `ok_relocated` (+ the original
and actual tar indices) or `member_missing_confirmed`.  `--report` aggregates
BOTH passes and reports ok / ok_relocated / confirmed-missing / no_tar
SEPARATELY (the main log's pass@0.90 folds NaN-missing into the denominator).
Same model/preprocess/threshold as the main screener; GPU pinned by launcher.
"""
import glob
import json
import os
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

R = "/home/jubooz/landscape_signatures"
sys.path.insert(0, f"{R}/graph_pipeline")
sys.path.insert(0, f"{R}/scripts/one_off")
from screen_expansion_corpuswide import PARTS, BATCH, SHM  # noqa: E402

LEDGER = "/media/jubooz/DISK_1/v2_redownload/mapillary_expansion/status"
# relocated frames live in a NEIGHBOURING tar (membership drift): resolve that tar by
# basename through corpus_tars (canonical index + open-time identity), never a path string.
sys.path.insert(0, f"{R}/graph_pipeline")
from corpus_tars import resolve_basename, verify_identity  # noqa: E402
OUT = f"{PARTS}/missing_pass"


def log(m):
    print(f"[screen-miss] {m}", flush=True)


def collect_missing():
    fs = [f for f in glob.glob(f"{PARTS}/*.parquet")]
    df = pd.concat([pd.read_parquet(f).assign(
        tar_from=os.path.basename(f)[:-8]) for f in fs], ignore_index=True)
    return df[df.status == "member_missing"][["image_uid", "tar_from"]]


def ledger_map(image_ids):
    """image_id (sample_key) -> current tar index, from the status ledgers."""
    want = set(map(str, image_ids))
    out = {}
    for f in sorted(glob.glob(f"{LEDGER}/status-*.parquet")):
        i = int(os.path.basename(f)[7:13])
        s = pd.read_parquet(f, columns=["image_id"]).image_id.astype(str)
        for k in s[s.isin(want)]:
            out[k] = i
    return out


def report():
    fs = glob.glob(f"{PARTS}/*.parquet") + glob.glob(f"{OUT}/*.parquet")
    df = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    # a relocated row supersedes its member_missing row
    reloc = set(df.loc[df.status.str.startswith("ok_relocated"), "image_uid"])
    df = df[~((df.status == "member_missing") & df.image_uid.isin(reloc))]
    conf = set(df.loc[df.status == "member_missing_confirmed", "image_uid"])
    df = df[~((df.status == "member_missing") & df.image_uid.isin(conf))]
    n = len(df)
    rep = {"n_rows": int(n)}
    for st, g in df.groupby("status"):
        d = {"n": int(len(g)), "frac_of_rows": float(len(g) / n)}
        if g.identity_cos.notna().any():
            c = g.identity_cos.dropna()
            d.update(pass_at_0_90=float((c >= 0.90).mean()),
                     median_cos=float(c.median()), min_cos=float(c.min()))
        rep[st] = d
    ok = df[df.status.isin(["ok", "ok_relocated"])].identity_cos
    rep["embedded_only_pass_at_0_90"] = float((ok >= 0.90).mean())
    rep["n_embedded"] = int(ok.notna().sum())
    rep["note"] = ("pass@0.90 is over EMBEDDED frames only; missing/no_tar are "
                   "reported as their own classes, never folded into the denominator")
    p = f"{R}/graph_pipeline/outputs_v2_7b/expansion_screen_report.json"
    json.dump(rep, open(p, "w"), indent=1)
    log(json.dumps(rep, indent=1))
    log(f"written {p}")


def main():
    if "--report" in sys.argv:
        return report()
    import torch
    from ws3d_causal_ablation import _load_dino7b, load_crop01, IMAGENET_MEAN, \
        IMAGENET_STD
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(SHM, exist_ok=True)
    miss = collect_missing()
    log(f"{len(miss):,} member_missing rows across {miss.tar_from.nunique()} tars")
    man = pd.read_parquet(
        f"{R}/graph_pipeline/outputs_v2_7b/manifest.parquet",
        columns=["image_uid", "sample_key", "image_type"])
    man["row"] = np.arange(len(man))
    m = miss.merge(man, on="image_uid", how="left")
    assert m.row.notna().all()
    lm = ledger_map(m.sample_key)
    m["tar_to"] = [lm.get(str(k)) for k in m.sample_key]
    unres = m[m.tar_to.isna()]
    log(f"ledger resolves {m.tar_to.notna().sum():,}; {len(unres):,} not in any ledger")
    if len(unres):
        unres[["image_uid", "tar_from"]].assign(
            identity_cos=np.nan, status="member_missing_confirmed",
            tar_to=-1).to_parquet(f"{OUT}/_not_in_ledger.parquet", index=False)
    m = m[m.tar_to.notna()].astype({"tar_to": int})
    shape = json.load(open(
        f"{R}/graph_pipeline/outputs_v2_7b/embeddings_normed_shape.json"))["shape"]
    emb = np.memmap(f"{R}/graph_pipeline/outputs_v2_7b/embeddings_normed.mmap",
                    dtype=np.float16, mode="r", shape=tuple(shape))
    done = {os.path.basename(f)[:-8] for f in glob.glob(f"{OUT}/*.parquet")}
    model = _load_dino7b()
    mean = torch.tensor(np.array(IMAGENET_MEAN, np.float32).reshape(3, 1, 1)).cuda()
    std = torch.tensor(np.array(IMAGENET_STD, np.float32).reshape(3, 1, 1)).cuda()
    pool = ThreadPoolExecutor(6)

    def decode(args):
        i, data = args
        p = f"{SHM}/{os.getpid()}_m{i}.jpg"
        with open(p, "wb") as f:
            f.write(data)
        try:
            return load_crop01(p)
        finally:
            os.unlink(p)

    for ti, g in m.groupby("tar_to"):
        key = f"expansion-mapillary_expansion-{ti:06d}"
        if key in done:
            continue
        try:
            tp = resolve_basename(f"{key}.tar")[0]
            verify_identity(tp)
        except (KeyError, RuntimeError) as e:
            log(f"TAR UNRESOLVED {key}: {e}")
            continue
        want = {f"{r.sample_key}.{r.image_type}.jpg": r for r in g.itertuples()}
        rows, uids, mats, frm = [], [], [], []
        try:
            with tarfile.open(tp) as tf:
                buf = []
                for mem in tf:
                    w = want.get(mem.name)
                    if w is not None:
                        buf.append((w, tf.extractfile(mem).read()))
                for (w, arr) in zip((b[0] for b in buf),
                                    pool.map(decode, enumerate(b[1] for b in buf))):
                    uids.append(w.image_uid); rows.append(int(w.row))
                    mats.append(arr); frm.append(w.tar_from)
        except Exception as e:
            log(f"TAR ERROR {key}: {e}")
            continue
        cos = np.full(len(uids), np.nan)
        with torch.no_grad():
            for s in range(0, len(mats), BATCH):
                t = torch.stack([torch.from_numpy(x) for x in mats[s:s + BATCH]]).cuda()
                t = ((t - mean) / std).to(torch.bfloat16)
                e = torch.nn.functional.normalize(
                    model.forward_features(t)["x_norm_clstoken"].float(),
                    p=2, dim=-1).cpu().numpy()
                stored = np.asarray(emb[np.asarray(rows[s:s + BATCH])], dtype=np.float32)
                cos[s:s + len(e)] = (e * stored).sum(1)
        found = set(uids)
        still = g[~g.image_uid.isin(found)]
        df = pd.DataFrame({"image_uid": uids, "identity_cos": cos,
                           "status": "ok_relocated", "tar_from": frm,
                           "tar_to": ti})
        if len(still):
            df = pd.concat([df, pd.DataFrame(
                {"image_uid": still.image_uid, "identity_cos": np.nan,
                 "status": "member_missing_confirmed",
                 "tar_from": still.tar_from, "tar_to": ti})])
        df.to_parquet(f"{OUT}/{key}.parquet", index=False)
        ok = df.identity_cos.dropna()
        log(f"{key}: {len(uids)}/{len(want)} relocated+embedded, "
            f"pass@0.90 {(ok >= 0.90).mean() if len(ok) else float('nan'):.4f}, "
            f"{len(still)} confirmed missing")
    log("MISSING PASS DONE")
    report()


if __name__ == "__main__":
    main()
