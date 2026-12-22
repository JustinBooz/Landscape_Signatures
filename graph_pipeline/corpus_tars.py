"""corpus_tars — THE ONE resolver from a corpus row to the tar member that its embeddings were
computed from. Registered 2026-09-04 after audit F16 (caption images read a secondary tar root
with different pixels) and the 2026-08-29 screener void (same defect): several roots hold tars
with the SAME basename and DIFFERENT pixels, and every first-wins glob resolved wrongly.

Truth source: the 7B extraction records (`training_data_v2_7b/<stem>.rows.json`: tar_path, size,
sha1 at extraction time). Resolution rule, per shard stem:
  1. a candidate tar with the recorded SIZE and (the recorded mtime_ns — an `rsync -a` mirror — or
     the recorded sha1) is `identical` (the local repo copy is preferred; sha1 spot-checked again);
  2. no size match (the 1,331 expansion tars were re-corrected on 2026-08-05 from the re-download;
     the originals are gone): the screener-certified canonical root
     (`/media/jubooz/Data_1/v2_expansion_corrected/native_corrected`, pass@0.90 = 1.000, median
     cos 0.9985 vs the stored embeddings) is `equivalent_not_identical` — recorded as such;
  3. anything else is UNRESOLVED and `resolve()` raises. Never a glob, never first-wins.

Index: `graph_pipeline/outputs_v2_7b/canonical_tar_index.parquet` (stem, tar_basename, tar_path,
status, recorded_size, recorded_sha1, n_copies_seen). Build: `python -m corpus_tars build`.
Use:   from corpus_tars import resolve, index;  resolve(embedding_file) -> (tar_path, status)
"""
import glob
import hashlib
import json
import os
import sys

import pandas as pd

R = "/home/jubooz/landscape_signatures"
CLS_DIR = f"{R}/training_data_v2_7b"
INDEX = f"{R}/graph_pipeline/outputs_v2_7b/canonical_tar_index.parquet"
CANDIDATES = f"{R}/graph_pipeline/outputs_v2_7b/canonical_tar_candidates.parquet"  # every copy seen, identical or not
CANON_EXP = "/media/jubooz/Data_1/v2_expansion_corrected/native_corrected"
ROOTS = [
    f"{R}/v2_data/corrected_crops",
    CANON_EXP,
    "/media/jubooz/DISK_2/v2_offload/corrected_crops",
    "/media/jubooz/DISK_1/landscape_signatures_v2_offload/corrected_crops",
    f"{R}/v2_data/expansion_crops",
]
_IDX = None


def stem_of(embedding_file):
    b = os.path.basename(str(embedding_file))
    for suf in (".patch16x256.pt", ".rows.json", ".pt", ".npy"):
        if b.endswith(suf):
            b = b[: -len(suf)]
    return b


def _sha1(p):
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def build(spot_check=8):
    cands = {}
    for root in ROOTS:
        for p in glob.glob(os.path.join(root, "**", "*.tar"), recursive=True):
            # quarantined non-canonical copies and the never-audited _hold_native folders are
            # not candidates at all — they must not even appear as an option (F16, 2026-09-04)
            if "QUARANTINE" in p or "/_hold_native/" in p:
                continue
            cands.setdefault(os.path.basename(p), []).append(p)
    rows = []
    for rj in sorted(glob.glob(f"{CLS_DIR}/*.rows.json")):
        if ".patch" in rj:
            continue
        rec = json.load(open(rj))
        stem = stem_of(rj)
        size = int(rec["size"]); sha1 = rec["sha1"]; b = rec["tar_basename"]
        c = cands.get(b, [])
        mtime = int(rec.get("mtime_ns", -1))
        # identical := size equal AND (mtime_ns equal — an rsync -a mirror — OR sha1 equal).
        # Size alone is NOT identity: expansion-001104's re-corrected copy has the recorded
        # size and a different sha1 (build 2026-09-04). sha1 is computed only where needed.
        same = []
        for p in sorted(c, key=lambda p: (not p.startswith(R), p)):
            if os.path.getsize(p) != size:
                continue
            if int(os.stat(p).st_mtime_ns) == mtime or _sha1(p) == sha1:
                same.append(p)
        if same:
            rows.append(dict(stem=stem, tar_basename=b, tar_path=same[0], status="identical",
                             recorded_size=size, recorded_sha1=sha1, n_copies_seen=len(c)))
        else:
            canon = [p for p in c if p.startswith(CANON_EXP)]
            if canon and stem.startswith("native_corrected__expansion"):
                rows.append(dict(stem=stem, tar_basename=b, tar_path=canon[0],
                                 status="equivalent_not_identical", recorded_size=size,
                                 recorded_sha1=sha1, n_copies_seen=len(c)))
            else:
                rows.append(dict(stem=stem, tar_basename=b, tar_path=None, status="unresolved",
                                 recorded_size=size, recorded_sha1=sha1, n_copies_seen=len(c)))
    df = pd.DataFrame(rows)
    # every candidate copy seen per stem, with its identity verdict — the quarantine
    # list for non-identical duplicates is derived from this, never guessed
    cand_rows = []
    rec_by_b = {r.tar_basename: r for r in df.itertuples()}
    for b, paths in cands.items():
        r = rec_by_b.get(b)
        for pth in paths:
            same = None
            if r is not None:
                same = (os.path.getsize(pth) == int(r.recorded_size)) and (
                    pth == r.tar_path or int(os.stat(pth).st_mtime_ns) == int(json.load(open(f"{CLS_DIR}/{r.stem}.rows.json")).get("mtime_ns", -1)))
            cand_rows.append(dict(tar_basename=b, path=pth, size=os.path.getsize(pth),
                                  is_canonical=(r is not None and pth == r.tar_path),
                                  identical_to_record=same, stem=(r.stem if r is not None else None)))
    pd.DataFrame(cand_rows).to_parquet(CANDIDATES, index=False)
    # sha1 spot-check of `identical` resolutions against the extraction record
    chk = df[df.status == "identical"].sample(min(spot_check, int((df.status == "identical").sum())), random_state=0)
    bad = [r.stem for r in chk.itertuples() if _sha1(r.tar_path) != r.recorded_sha1]
    assert not bad, f"sha1 mismatch on size-matched tars: {bad}"
    os.makedirs(os.path.dirname(INDEX), exist_ok=True)
    df.to_parquet(INDEX, index=False)
    print(f"[corpus_tars] index written: {len(df)} stems; "
          f"{df.status.value_counts().to_dict()}; sha1 spot-check {len(chk)}/{len(chk)} OK")
    return df


def index():
    global _IDX
    if _IDX is None:
        if not os.path.exists(INDEX):
            raise FileNotFoundError(f"{INDEX} missing — run `python -m corpus_tars build`")
        d = pd.read_parquet(INDEX)
        _IDX = {r.stem: (r.tar_path, r.status) for r in d.itertuples()}
    return _IDX


_BYB = None


def resolve_basename(tar_basename, allow_equivalent=True):
    """(tar_path, status) for a tar BASENAME (e.g. a relocated frame's neighbouring tar
    from the re-download ledger). Same index, keyed by basename; raises if unknown."""
    global _BYB
    if _BYB is None:
        d = pd.read_parquet(INDEX)
        _BYB = {r.tar_basename: (r.tar_path, r.status) for r in d.itertuples()}
    ent = _BYB.get(tar_basename)
    if ent is None or ent[0] is None:
        raise KeyError(f"[corpus_tars] no canonical tar for basename {tar_basename} (never fall back to a glob)")
    if ent[1] != "identical" and not allow_equivalent:
        raise KeyError(f"[corpus_tars] {tar_basename} is {ent[1]}; identical copy required")
    return ent


def _record(stem):
    return json.load(open(f"{CLS_DIR}/{stem}.rows.json"))


def verify_identity(tar_path, stem=None):
    """Open-time identity check against the extraction record: size must match and
    (mtime_ns or sha1) must match for `identical` stems; for `equivalent_not_identical`
    stems (re-corrected expansion tars) the path must be under the certified canonical
    root. Raises RuntimeError on any drift — a moved/replaced/rewritten tar can never
    be read silently."""
    stem = stem or os.path.basename(tar_path)[:-4]
    ent = index().get(stem)
    if ent is None:
        for st, (tp, status) in index().items():
            if tp == tar_path:
                stem, ent = st, (tp, status)
                break
    if ent is None:
        raise RuntimeError(f"[corpus_tars] {tar_path} is not in the canonical index")
    tp, status = ent
    if os.path.realpath(tp) != os.path.realpath(tar_path):
        raise RuntimeError(f"[corpus_tars] {tar_path} is not the canonical copy for {stem} ({tp})")
    if status == "identical":
        rec = _record(stem)
        if os.path.getsize(tar_path) != int(rec["size"]):
            raise RuntimeError(f"[corpus_tars] size drift on {tar_path}: {os.path.getsize(tar_path)} != recorded {rec['size']}")
        if int(os.stat(tar_path).st_mtime_ns) != int(rec.get("mtime_ns", -1)) and _sha1(tar_path) != rec["sha1"]:
            raise RuntimeError(f"[corpus_tars] content drift on {tar_path}: mtime and sha1 both differ from the extraction record")
    elif status == "equivalent_not_identical":
        if not os.path.realpath(tar_path).startswith(os.path.realpath(CANON_EXP)):
            raise RuntimeError(f"[corpus_tars] {tar_path} is not under the certified canonical expansion root")
    else:
        raise RuntimeError(f"[corpus_tars] {stem} is {status}")
    return status


def open_tar(embedding_file=None, tar_basename=None, allow_equivalent=True, stream=False):
    """THE sanctioned way to read corpus frames: resolve (never glob), verify identity
    at open time, return (tarfile.TarFile, tar_path, status). Caller closes it.
    stream=True opens the tar in sequential stream mode ('r|', 8 MiB buffer): a full pass over
    a tar on a spinning drive then reads it front to back instead of one seek per member
    (2026-09-26: the seek pattern capped a USB spinner at ~40 MB/s); members must be consumed
    in order and the archive cannot be indexed or re-read."""
    import tarfile
    if embedding_file is not None:
        tp, status = resolve(embedding_file, allow_equivalent)
        stem = stem_of(embedding_file)
    else:
        tp, status = resolve_basename(tar_basename, allow_equivalent)
        stem = None
    verify_identity(tp, stem)
    return (tarfile.open(tp, 'r|', bufsize=8 * 1024 * 1024) if stream else tarfile.open(tp)), tp, status


def member_name(row):
    """The exact member for a manifest row: `{sample_key}.{image_type}.jpg` — never a first match."""
    return f"{row.sample_key}.{row.image_type}.jpg"


def resolve(embedding_file, allow_equivalent=True):
    """(tar_path, status) for a manifest `embedding_file`; raises if unresolved."""
    stem = stem_of(embedding_file)
    ent = index().get(stem)
    if ent is None or ent[0] is None:
        raise KeyError(f"[corpus_tars] no canonical tar for {stem} (unresolved — never fall back to a glob)")
    if ent[1] != "identical" and not allow_equivalent:
        raise KeyError(f"[corpus_tars] {stem} is {ent[1]}; identical copy required")
    return ent


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "build":
        build()
    else:
        print(__doc__)
