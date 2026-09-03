"""
legc_vocab_probes.py — Leg C stage 1: vocabulary-probe classifiers on PATCH embeddings.
=======================================================================================
A LANGUAGE channel independent of generative VLMs and CLIP: for each term of the
curated vocabulary (config/legc_vocabulary.yaml) a linear probe is trained on
HUMAN-CURATED positive/negative patch sets in the Layer-A patch space, then
streamed over the corpus into a per-image term-activation summary parquet.

PATCH SPACE (verified against patch_token_layers.py + extract_7b_embeddings.py,
2026-07-31, incl. a live v2 sidecar):
  * <stem>.patch16x256.pt = torch.save dict: layer="A"; tokens fp16 shape
    (rows, 16, 256) — 4x4 equal-block pooled final-norm patch tokens projected to
    256-D by the fixed-seed sparse random projection; sample_keys/image_type
    python lists of length rows; grid_pooled [4,4]; grid_native (e.g. [32,32]);
    proj meta dict carrying the projection sha1; row_contract "row i == row i of
    the embedding .pt (same order)".
  * <stem>.patch16x256.rows.json describes the SIDECAR itself ({rows, layer:"A",
    proj_sha1}), written after the atomic publish. Alignment with the parent .pt
    is by construction (the writer refuses mismatched row counts); row identity
    is carried INSIDE the sidecar via sample_keys+image_type, so every join here
    is by (embedding_file, sample_key, image_type) key — NEVER by row position.
  * Region index r is row-major over the 4x4 grid of the 518 center crop:
    r = row*4 + col, top-left origin (pool_grid_tokens's reshape order).

Probes operate on L2-NORMALIZED 256-D region vectors (pinned everywhere: mining,
fit, evaluate, apply, certification). Linear logistic probes only — no kernels,
no deep heads: the channel must stay auditable.

CLI stages (checkpoint-driven, resumable, idempotent):
  mine-candidates --term T [--seeds F]  nearest-patch retrieval to a human seed
                                        set -> candidate ids + montage PNGs for
                                        human curation (never a label source)
  fit        [--terms a,b] [--force]    per-term probe from probe_dir curation;
                                        skips probes whose curation is unchanged
  evaluate   [--floor F] [--calib-images N]
                                        held-out precision/recall per term PLUS
                                        a corpus-level calibration on a uniform
                                        random-image sample (activation rates at
                                        the 0.5 threshold, incl. the per-image
                                        16-region MAX that `apply` publishes) ->
                                        probe_quality.csv + probe_report.md;
                                        terms below the floor are marked
                                        UNUSABLE (reported, never dropped).
                                        Heldout metrics live in the similarity-
                                        mined curation band and do NOT estimate
                                        corpus-wide precision — the report says
                                        so explicitly. REFUSES to run until
                                        `certify` passed for THIS exact script
                                        version. The heldout split is grouped
                                        by image (global_index): regions of one
                                        image never straddle train/heldout.
  apply      [--allow-missing-shards]   stream all Layer-A sidecars, chunked ->
                                        legc_term_activations_patch16x256.parquet
                                        (max + mean activation per term per image).
                                        Certification-gated like evaluate; the
                                        attached verdicts are checked against
                                        each probe's curation_sha1; parts + the
                                        final are fingerprinted by the probe set
                                        (terms x curation x weights) and rebuilt
                                        on any probe change — row counts alone
                                        never satisfy the checkpoint.
  certify                               known-answer battery (planted directions
                                        recovered; null term rejected) -> writes
                                        the certification marker evaluate requires
  selftest                              CPU-only end-to-end on synthetic data
                                        (sandboxed; never touches real artifacts)

Outputs -> <variant OUTPUT_DIR>/legc/ (variant-scoped via graph_pipeline/config).
The patch layer is orthogonal to the CLS reduction tag; artifacts are tagged
"patch16x256" and additionally scoped by LANDSCAPE_VARIANT through OUTPUT_DIR.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
import time
from contextlib import contextmanager

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import config  # noqa: E402

REPO = os.path.dirname(BASE)

# --- contract constants ------------------------------------------------------
PATCH_TAG = "patch16x256"
LAYER_A_SUFFIX = f".{PATCH_TAG}.pt"
N_REGIONS = 16
PATCH_DIM = 256
POOL_SIDE = 4                      # 4x4 region grid, row-major
CROP_SIZE = 518                    # extractor framing: resize short side + center crop
MIN_POS, MIN_NEG = 8, 16           # minimum curated patches to fit a probe
HELDOUT_FRAC = 0.25
DEFAULT_TOP = 256
MONTAGE_COLS, MONTAGE_TILE = 8, 128
CERT_MARKER_NAME = "LEGC_PROBE_BATTERY_CERTIFIED.marker"

# --- mutable path globals (swapped by the selftest/certify sandbox) ----------
PT_DIR_ACTIVE = config.PT_DIR
MANIFEST = config.manifest_path()
LEGC_DIR = os.path.join(config.OUTPUT_DIR, "legc")
VOCAB_PATH = os.path.join(REPO, "config", "legc_vocabulary.yaml")
REQUIRE_ALIGNMENT_MARKER = True    # sandbox disables; real v1 runs must gate


def probes_dir():
    return os.path.join(LEGC_DIR, "probes")


def candidates_dir():
    return os.path.join(LEGC_DIR, "candidates")


def apply_parts_dir():
    return os.path.join(LEGC_DIR, "apply_parts")


def cert_marker_path():
    return os.path.join(LEGC_DIR, CERT_MARKER_NAME)


def quality_csv_path():
    return os.path.join(LEGC_DIR, "probe_quality.csv")


def report_md_path():
    return os.path.join(LEGC_DIR, "probe_report.md")


def activations_path():
    return os.path.join(LEGC_DIR, f"legc_term_activations_{PATCH_TAG}.parquet")


def activations_meta_path():
    return os.path.join(LEGC_DIR, f"legc_term_activations_{PATCH_TAG}.meta.json")


def log(m):
    print(f"[legc] {m}", flush=True)


def die(m):
    print(f"[legc] FATAL: {m}", flush=True)
    sys.exit(1)


def script_sha1():
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha1(f.read()).hexdigest()


# ---------------------------- vocabulary -------------------------------------
def load_vocab():
    """-> (meta dict, [entry dicts]). Hard-validates structure; a malformed
    vocabulary must never silently shrink the term set."""
    import yaml
    if not os.path.exists(VOCAB_PATH):
        die(f"vocabulary not found: {VOCAB_PATH}")
    with open(VOCAB_PATH) as f:
        doc = yaml.safe_load(f)
    if not isinstance(doc, dict) or "terms" not in doc or "meta" not in doc:
        die(f"{VOCAB_PATH}: expected top-level 'meta' + 'terms'")
    meta, terms = doc["meta"], doc["terms"]
    cats = set(meta.get("categories") or [])
    if not cats:
        die(f"{VOCAB_PATH}: meta.categories missing/empty")
    seen = set()
    for e in terms:
        for k in ("term", "category", "probe_policy", "probe_dir"):
            if k not in e:
                die(f"{VOCAB_PATH}: entry {e!r} missing key {k!r}")
        if e["term"] in seen:
            die(f"{VOCAB_PATH}: duplicate term {e['term']!r}")
        seen.add(e["term"])
        if e["category"] not in cats:
            die(f"{VOCAB_PATH}: term {e['term']!r} has unknown category "
                f"{e['category']!r} (allowed: {sorted(cats)})")
        if e["probe_policy"] != "human_curated":
            die(f"{VOCAB_PATH}: term {e['term']!r} probe_policy "
                f"{e['probe_policy']!r} unsupported (only human_curated)")
    return meta, terms


def vocab_entry(term):
    meta, terms = load_vocab()
    for e in terms:
        if e["term"] == term:
            return meta, e
    die(f"term {term!r} not in {VOCAB_PATH}")


def resolve_probe_dir(entry):
    """probe_dir path or None when still TODO (reported by callers, never
    silently skipped)."""
    p = str(entry.get("probe_dir", "TODO")).strip()
    if p.upper() == "TODO" or not p:
        return None
    return p if os.path.isabs(p) else os.path.join(REPO, p)


# ---------------------------- Layer-A IO -------------------------------------
def list_layer_a_shards():
    paths = sorted(glob.glob(os.path.join(PT_DIR_ACTIVE, "*" + LAYER_A_SUFFIX)))
    if not paths:
        die(f"no *{LAYER_A_SUFFIX} sidecars under {PT_DIR_ACTIVE} — Layer-A patch "
            f"persistence has not run for LANDSCAPE_VARIANT={config.VARIANT!r} "
            f"(v1 extractions predate it; Leg C targets the v2 trio).")
    return paths


def load_layer_a(path):
    """-> (stem, tokens fp16 np (rows,16,256), sample_keys, image_types, proj_sha1).
    Validates the sidecar against the registered Layer-A contract; any deviation
    is a hard error (a wrong layout would silently scramble every probe)."""
    import torch
    d = torch.load(path, map_location="cpu", weights_only=False)
    stem = os.path.basename(path)[: -len(LAYER_A_SUFFIX)]
    if d.get("layer") != "A":
        die(f"{path}: layer={d.get('layer')!r}, expected 'A'")
    toks = d["tokens"]
    if toks.dtype != torch.float16 or toks.ndim != 3 or \
            toks.shape[1] != N_REGIONS or toks.shape[2] != PATCH_DIM:
        die(f"{path}: tokens {tuple(toks.shape)} {toks.dtype}, expected "
            f"(rows, {N_REGIONS}, {PATCH_DIM}) float16")
    keys, types = d["sample_keys"], d["image_type"]
    if len(keys) != toks.shape[0] or len(types) != toks.shape[0]:
        die(f"{path}: identity lists ({len(keys)}/{len(types)}) != rows "
            f"{toks.shape[0]}")
    sha = (d.get("proj") or {}).get("sha1")
    if not sha:
        die(f"{path}: proj.sha1 missing — cannot verify projection identity")
    rj = path[:-3] + ".rows.json"
    if os.path.exists(rj):
        with open(rj) as f:
            rec = json.load(f)
        if int(rec["rows"]) != toks.shape[0] or rec.get("proj_sha1") != sha:
            die(f"{path}: rows.json disagrees with payload "
                f"({rec.get('rows')}/{rec.get('proj_sha1', '')[:12]} vs "
                f"{toks.shape[0]}/{sha[:12]})")
    else:
        log(f"WARNING {os.path.basename(path)}: no rows.json (interrupted "
            f"publish?) — payload is self-describing, proceeding on it")
    return stem, toks.numpy(), list(keys), list(types), sha


def unit_rows(X):
    """L2-normalize rows, float32; zero rows left as zero (never NaN)."""
    X = np.ascontiguousarray(X, dtype=np.float32)
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n[n < 1e-8] = 1.0
    return X / n


# ---------------------------- manifest join ----------------------------------
def _require_meta_alignment():
    """v1 manifests are key-valid only post-F8 repair; v2 manifests are
    born-aligned (build_corrected_manifest). Sandbox runs disable the gate."""
    if not REQUIRE_ALIGNMENT_MARKER:
        return
    if config.VARIANT in ("7b", "vith16plus", "vjepa2"):
        marker = os.path.join(config.OUTPUT_DIR, "META_ALIGNMENT_REPAIRED.marker")
        if not os.path.exists(marker):
            die(f"manifest key columns are only valid with {marker} present "
                f"(F8 contract) — refusing key joins on unrepaired meta")


def load_manifest_keys():
    """DataFrame[global_index, embedding_file, sample_key, image_type] — the
    (shard, sample_key, image_type) -> global_index key space."""
    import pandas as pd
    if not os.path.exists(MANIFEST):
        die(f"manifest not found: {MANIFEST} (for v2 variants it is built by "
            f"build_corrected_manifest.py in the finalization chain)")
    _require_meta_alignment()
    cols = ["global_index", "embedding_file", "sample_key", "image_type"]
    df = pd.read_parquet(MANIFEST, columns=cols)
    if "global_index" not in df.columns:
        die(f"{MANIFEST}: no global_index column")
    df["embedding_file"] = df["embedding_file"].astype("category")
    df["image_type"] = df["image_type"].astype("category")
    return df


def fetch_patch_vectors(pairs, man=None):
    """[(gid, region|None)] -> (X unit fp32 (n,256), uids ['gid:region'],
    proj_sha1). region None expands to all 16 regions. Joins by
    (embedding_file, sample_key, image_type) key, never row position."""
    import pandas as pd  # noqa: F401  (manifest is pandas)
    man = load_manifest_keys() if man is None else man
    gids = sorted({int(g) for g, _ in pairs})
    sub = man[man.global_index.isin(gids)]
    found = set(sub.global_index.astype(int))
    missing = [g for g in gids if g not in found]
    if missing:
        die(f"{len(missing)} curated global_index values not in the manifest "
            f"(first: {missing[:5]}) — stale curation or wrong variant")
    row = {int(r.global_index): (str(r.embedding_file), str(r.sample_key),
                                 str(r.image_type))
           for r in sub.itertuples()}
    by_shard = {}
    for g, reg in pairs:
        ef, sk, it = row[int(g)]
        stem = ef[:-3] if ef.endswith(".pt") else ef
        regs = range(N_REGIONS) if reg is None else [int(reg)]
        for r in regs:
            by_shard.setdefault(stem, []).append((int(g), sk, it, r))
    X, uids, sha_seen = [], [], set()
    for stem in sorted(by_shard):
        path = os.path.join(PT_DIR_ACTIVE, stem + LAYER_A_SUFFIX)
        if not os.path.exists(path):
            die(f"Layer-A sidecar missing for curated shard: {path}")
        _, toks, keys, types, sha = load_layer_a(path)
        sha_seen.add(sha)
        kmap = {}
        for i, (k, t) in enumerate(zip(keys, types)):
            if (k, t) in kmap:
                die(f"{stem}: duplicate sidecar key ({k!r},{t!r}) — row "
                    f"identity is ambiguous, refusing")
            kmap[(k, t)] = i
        for g, sk, it, r in by_shard[stem]:
            i = kmap.get((sk, it))
            if i is None:
                die(f"{stem}: manifest row gid={g} ({sk!r},{it!r}) not found in "
                    f"the sidecar key index — manifest/sidecar drift")
            X.append(toks[i, r])
            uids.append(f"{g}:{r}")
    if len(sha_seen) > 1:
        die(f"mixed projection sha1 across sidecars: {sorted(sha_seen)}")
    return unit_rows(np.stack(X)), uids, sha_seen.pop()


# ---------------------------- curation parsing --------------------------------
def parse_patch_lines(path):
    """Curation file -> [(gid, region|None)]; '#' comments and blanks ignored."""
    if not os.path.exists(path):
        die(f"curation file missing: {path}")
    out = []
    with open(path) as f:
        for ln, line in enumerate(f, 1):
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            if ":" in line:
                g, r = line.split(":", 1)
                if not (g.strip().isdigit() and r.strip().isdigit()):
                    die(f"{path}:{ln}: {line!r} — expected '<gid>' or '<gid>:<region>'")
                r = int(r)
                if not 0 <= r < N_REGIONS:
                    die(f"{path}:{ln}: region {r} out of range 0-{N_REGIONS - 1}")
                out.append((int(g), r))
            else:
                if not line.isdigit():
                    die(f"{path}:{ln}: {line!r} — expected '<gid>' or '<gid>:<region>'")
                out.append((int(line), None))
    if not out:
        die(f"{path}: empty curation file")
    return out


def curation_sha1(pdir):
    h = hashlib.sha1()
    for name in ("positives.txt", "negatives.txt"):
        p = os.path.join(pdir, name)
        with open(p, "rb") as f:
            h.update(name.encode() + b"\0" + f.read() + b"\0")
    return h.hexdigest()


def _expand_uids(pairs, src):
    """[(gid, region|None)] -> expanded uid list ['gid:region']. Dies on
    duplicates: a bare '<gid>' line plus a '<gid>:<r>' line (or any repeated
    line) double-labels the same physical patch, and duplicate copies could
    otherwise land on both sides of the heldout split."""
    seen, out, dups = set(), [], set()
    for g, r in pairs:
        regs = range(N_REGIONS) if r is None else [int(r)]
        for rr in regs:
            u = f"{int(g)}:{rr}"
            if u in seen:
                dups.add(u)
            else:
                seen.add(u)
                out.append(u)
    if dups:
        die(f"{src}: {len(dups)} duplicated curated patch(es) "
            f"(first: {sorted(dups)[:5]}) — each physical patch may be listed "
            f"at most once (a bare '<gid>' line expands to all {N_REGIONS} "
            f"regions)")
    return out


# ---------------------------- mine-candidates ---------------------------------
def _resolve_tar(stem, tar_dirs):
    for d in tar_dirs:
        p = os.path.join(d, stem + ".tar")
        if os.path.exists(p):
            return p
    return None


def _region_crop(img, region):
    """Replicate the extractor framing (resize short side to 518 bicubic +
    center crop 518), then cut region r of the row-major 4x4 grid."""
    from PIL import Image
    w, h = img.size
    s = CROP_SIZE / min(w, h)
    img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
    w, h = img.size
    x0, y0 = (w - CROP_SIZE) // 2, (h - CROP_SIZE) // 2
    img = img.crop((x0, y0, x0 + CROP_SIZE, y0 + CROP_SIZE))
    b = [round(i * CROP_SIZE / POOL_SIDE) for i in range(POOL_SIDE + 1)]
    row, col = region // POOL_SIDE, region % POOL_SIDE
    return img.crop((b[col], b[row], b[col + 1], b[row + 1]))


def _write_montages(term, winners, tar_dirs, allow_missing):
    """winners: DataFrame rows with embedding_file/sample_key/image_type/region.
    One tile per candidate, rank-annotated; index csv maps tile -> uid."""
    import tarfile
    from PIL import Image, ImageDraw
    os.makedirs(candidates_dir(), exist_ok=True)
    tiles, missing = [], 0
    by_stem = {}
    for i, r in enumerate(winners.itertuples()):
        stem = r.embedding_file[:-3] if r.embedding_file.endswith(".pt") \
            else r.embedding_file
        by_stem.setdefault(stem, []).append((i, r))
    imgs = {}
    for stem, rows in sorted(by_stem.items()):
        tp = _resolve_tar(stem, tar_dirs)
        if tp is None:
            if not allow_missing:
                die(f"tar for shard {stem!r} not found in {tar_dirs} — pass "
                    f"--tar-dirs (or --allow-missing-images to skip)")
            missing += len(rows)
            continue
        with tarfile.open(tp) as tf:
            names = tf.getnames()
            for i, r in rows:
                prefix = f"{r.sample_key}.{r.image_type}."
                member = next((n for n in names if n.startswith(prefix)), None)
                if member is None:
                    if not allow_missing:
                        die(f"{tp}: no member {prefix}* for candidate row {i}")
                    missing += 1
                    continue
                with tf.extractfile(member) as fh:
                    imgs[i] = _region_crop(Image.open(fh).convert("RGB"),
                                           int(r.region))
    per_page = MONTAGE_COLS * MONTAGE_COLS
    pages, index_rows = [], []
    order = [i for i in range(len(winners)) if i in imgs]
    for p0 in range(0, len(order), per_page):
        page_ids = order[p0:p0 + per_page]
        rows_n = (len(page_ids) + MONTAGE_COLS - 1) // MONTAGE_COLS
        canvas = Image.new("RGB", (MONTAGE_COLS * MONTAGE_TILE,
                                   rows_n * MONTAGE_TILE), (16, 16, 16))
        draw = ImageDraw.Draw(canvas)
        for j, i in enumerate(page_ids):
            x = (j % MONTAGE_COLS) * MONTAGE_TILE
            y = (j // MONTAGE_COLS) * MONTAGE_TILE
            canvas.paste(imgs[i].resize((MONTAGE_TILE, MONTAGE_TILE),
                                        Image.BICUBIC), (x, y))
            draw.text((x + 3, y + 2), str(i), fill=(255, 60, 60))
            w = winners.iloc[i]
            index_rows.append({"rank": i, "page": len(pages),
                               "tile": j, "uid": w["uid"]})
        out = os.path.join(candidates_dir(), f"{term}_montage_{len(pages):02d}.png")
        canvas.save(out + ".tmp.png")
        os.replace(out + ".tmp.png", out)
        pages.append(out)
    if index_rows:
        import pandas as pd
        idx = os.path.join(candidates_dir(), f"{term}_montage_index.csv")
        pd.DataFrame(index_rows).to_csv(idx + ".tmp", index=False)
        os.replace(idx + ".tmp", idx)
    if missing:
        log(f"WARNING {term}: {missing} candidate image(s) skipped "
            f"(tar/member missing, --allow-missing-images)")
    log(f"{term}: {len(pages)} montage page(s) -> {candidates_dir()}")


def mine_candidates(args):
    """Mining and montage generation are SEPARABLE stages: an existing
    candidates parquet skips mining only, and montages are (re)built whenever
    they are missing — a montage-stage failure (e.g. wrong --tar-dirs on the
    first run) must never strand the montages behind the parquet checkpoint."""
    import pandas as pd
    meta, entry = vocab_entry(args.term)
    os.makedirs(candidates_dir(), exist_ok=True)
    out = os.path.join(candidates_dir(), f"{args.term}_candidates.parquet")
    mined_now = False
    if os.path.exists(out) and not args.force:
        log(f"{args.term}: candidates exist -> {out} (skip mining; --force to redo)")
        df = pd.read_parquet(out)
    else:
        df = _mine_term(args, entry, out)
        mined_now = True
    if args.no_montage:
        return
    m0 = os.path.join(candidates_dir(), f"{args.term}_montage_00.png")
    if not mined_now and os.path.exists(m0):
        log(f"{args.term}: montages exist — skip (--force to rebuild)")
        return
    tar_dirs = (args.tar_dirs.split(",") if args.tar_dirs
                else (os.environ.get("LEGC_TAR_DIRS", "").split(":")
                      if os.environ.get("LEGC_TAR_DIRS") else [PT_DIR_ACTIVE]))
    _write_montages(args.term, df.reset_index(drop=True),
                    [d for d in tar_dirs if d], args.allow_missing_images)


def _mine_term(args, entry, out):
    seeds_path = args.seeds
    if seeds_path is None:
        pdir = resolve_probe_dir(entry)
        if pdir and os.path.exists(os.path.join(pdir, "seeds.txt")):
            seeds_path = os.path.join(pdir, "seeds.txt")
    if seeds_path is None:
        die(f"{args.term}: no seed set — pass --seeds FILE (probe_dir is "
            f"{entry.get('probe_dir')!r}, no seeds.txt found)")
    pairs = parse_patch_lines(seeds_path)
    man = load_manifest_keys()
    S, seed_uids, seed_sha = fetch_patch_vectors(pairs, man)
    centroid = S.mean(axis=0)
    nrm = np.linalg.norm(centroid)
    if nrm < 1e-6:
        die(f"{args.term}: seed centroid is ~zero — seeds are contradictory")
    centroid = (centroid / nrm).astype(np.float32)
    seed_set = set(seed_uids)
    pool = max(args.top * 4, args.top + len(seed_set))   # headroom for caps/seeds

    cand = []                                            # (sim, stem, row, region, key, type)
    for path in list_layer_a_shards():
        stem, toks, keys, types, sha = load_layer_a(path)
        if sha != seed_sha:
            die(f"{stem}: sidecar projection {sha[:12]} != seed projection "
                f"{seed_sha[:12]} — mixed-projection corpus, mining would "
                f"compare incomparable spaces")
        X = unit_rows(toks.reshape(-1, PATCH_DIM))
        sims = X @ centroid
        k = min(pool, sims.shape[0])
        top = np.argpartition(-sims, k - 1)[:k]
        for f in top:
            i, r = divmod(int(f), N_REGIONS)
            cand.append((float(sims[f]), stem, i, r, keys[i], types[i]))
        cand.sort(key=lambda c: -c[0])
        cand = cand[:pool]
    if not cand:
        die(f"{args.term}: no candidates mined (empty corpus?)")

    import pandas as pd
    df = pd.DataFrame(cand, columns=["similarity", "stem", "row", "region",
                                     "sample_key", "image_type"])
    df["embedding_file"] = df["stem"] + ".pt"
    # Key translation by a FILTERED merge on the candidate shards only — never
    # a 21M-row MultiIndex (object-key index blowup; and a duplicated manifest
    # key must die loudly, not raise an accidental TypeError).
    key_cols = ["embedding_file", "sample_key", "image_type"]
    sub = man[man.embedding_file.isin(set(df["embedding_file"]))]
    sub = sub[["global_index"] + key_cols].copy()
    for c in ("embedding_file", "image_type"):
        sub[c] = sub[c].astype(str)
    if sub.duplicated(key_cols).any():
        d = sub[sub.duplicated(key_cols, keep=False)].iloc[0]
        die(f"manifest holds duplicate (embedding_file, sample_key, image_type)"
            f" key ({d.embedding_file},{d.sample_key},{d.image_type}) — key "
            f"space is ambiguous, refusing")
    merged = df.merge(sub, on=key_cols, how="left")
    if merged["global_index"].isna().any():
        r = merged[merged["global_index"].isna()].iloc[0]
        die(f"candidate ({r.embedding_file},{r.sample_key},{r.image_type}) "
            f"not in the manifest — manifest/sidecar drift")
    df["global_index"] = merged["global_index"].astype(np.int64).to_numpy()
    df["uid"] = df.global_index.astype(str) + ":" + df.region.astype(str)
    df = df[~df.uid.isin(seed_set)]
    if args.max_per_image > 0:
        df = df.groupby("global_index", group_keys=False).head(args.max_per_image)
    df = df.sort_values("similarity", ascending=False).head(args.top)
    df = df.reset_index(drop=True)
    df["rank"] = df.index
    cols = ["rank", "uid", "global_index", "region", "similarity",
            "embedding_file", "sample_key", "image_type"]
    df = df[cols]
    df.to_parquet(out + ".tmp", index=False)
    os.replace(out + ".tmp", out)
    log(f"{args.term}: {len(df)} candidates ({len(seed_uids)} seed patches) -> {out}")
    return df


# ---------------------------- fit ---------------------------------------------
def probe_path(term):
    return os.path.join(probes_dir(), f"{term}.npz")


def load_probe(term):
    p = probe_path(term)
    if not os.path.exists(p):
        return None
    with np.load(p, allow_pickle=False) as z:
        return {"w": z["w"].astype(np.float32), "b": float(z["b"]),
                "meta": json.loads(bytes(z["meta"]).decode())}


def _term_rng(term, csha):
    """Per-term deterministic rng: the heldout split must be reproducible from
    the recorded seed alone — independent of term order, --terms subsetting and
    --force (a shared rng stream is none of those)."""
    digest = hashlib.sha1(
        f"{config.RANDOM_STATE}:{term}:{csha}".encode()).digest()
    seed = int.from_bytes(digest[:8], "big")
    return np.random.default_rng(seed), seed


def _fit_one(term, entry, man):
    """-> status string in {'fitted','kept','not_curated','insufficient'}"""
    pdir = resolve_probe_dir(entry)
    if pdir is None or not (os.path.exists(os.path.join(pdir, "positives.txt"))
                            and os.path.exists(os.path.join(pdir, "negatives.txt"))):
        return "not_curated"
    csha = curation_sha1(pdir)
    have = load_probe(term)
    if have is not None and have["meta"].get("curation_sha1") == csha:
        return "kept"
    pos = parse_patch_lines(os.path.join(pdir, "positives.txt"))
    neg = parse_patch_lines(os.path.join(pdir, "negatives.txt"))
    exp_pos = _expand_uids(pos, os.path.join(pdir, "positives.txt"))
    exp_neg = _expand_uids(neg, os.path.join(pdir, "negatives.txt"))
    overlap = set(exp_pos) & set(exp_neg)
    if overlap:
        die(f"{term}: {len(overlap)} patch(es) curated as BOTH pos and neg "
            f"(first: {sorted(overlap)[:3]})")
    if len(exp_pos) < MIN_POS or len(exp_neg) < MIN_NEG:
        log(f"{term}: insufficient curation ({len(exp_pos)} pos / "
            f"{len(exp_neg)} neg; need {MIN_POS}/{MIN_NEG}) — reported, "
            f"not fitted")
        return "insufficient"
    from collections import Counter

    def gid_of(u):
        return int(u.split(":", 1)[0])

    cpos = Counter(gid_of(u) for u in exp_pos)
    cneg = Counter(gid_of(u) for u in exp_neg)
    if len(cpos) < 2 or len(cneg) < 2:
        log(f"{term}: curation spans <2 images on a side ({len(cpos)} pos / "
            f"{len(cneg)} neg images) — an image-grouped heldout split is "
            f"impossible; curate more images. Reported, not fitted")
        return "insufficient"
    Xp, up, sha_p = fetch_patch_vectors(pos, man)
    Xn, un, sha_n = fetch_patch_vectors(neg, man)
    if sha_p != sha_n:
        die(f"{term}: pos/neg span different projections ({sha_p[:12]}/{sha_n[:12]})")

    # --- image-grouped heldout split. Adjacent regions of one photo are
    # near-duplicates: a patch-level split leaks them across train/heldout and
    # inflates exactly the metrics that gate the `usable` verdict. Every
    # global_index therefore contributes to EXACTLY one side.
    rng, seed = _term_rng(term, csha)
    hp = max(2, int(round(len(up) * HELDOUT_FRAC)))
    hn = max(4, int(round(len(un) * HELDOUT_FRAC)))
    all_gids = np.array(sorted(set(cpos) | set(cneg)), dtype=np.int64)
    held_gids, got_p, got_n = set(), 0, 0
    for g in rng.permutation(all_gids):
        g = int(g)
        if got_p >= hp and got_n >= hn:
            break
        if (got_p < hp and cpos.get(g, 0)) or (got_n < hn and cneg.get(g, 0)):
            held_gids.add(g)
            got_p += cpos.get(g, 0)
            got_n += cneg.get(g, 0)
    held_p = [i for i, u in enumerate(up) if gid_of(u) in held_gids]
    train_p = [i for i, u in enumerate(up) if gid_of(u) not in held_gids]
    held_n = [i for i, u in enumerate(un) if gid_of(u) in held_gids]
    train_n = [i for i, u in enumerate(un) if gid_of(u) not in held_gids]
    if not held_p or not held_n or len(train_p) < 2 or len(train_n) < 4:
        log(f"{term}: image-grouped split leaves too little on a side "
            f"(train {len(train_p)}p/{len(train_n)}n, heldout "
            f"{len(held_p)}p/{len(held_n)}n) — curate more images. "
            f"Reported, not fitted")
        return "insufficient"

    from sklearn.linear_model import LogisticRegression
    X = np.vstack([Xp[train_p], Xn[train_n]])
    y = np.r_[np.ones(len(train_p)), np.zeros(len(train_n))]
    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)
    clf.fit(X, y)
    meta = {"term": term, "category": entry["category"], "space": PATCH_TAG,
            "variant": config.VARIANT, "proj_sha1": sha_p,
            "curation_sha1": csha, "probe_dir": pdir,
            "n_pos": len(up), "n_neg": len(un),
            "split": "grouped_by_global_index",
            "n_train_pos": len(train_p), "n_train_neg": len(train_n),
            "heldout_pos": [up[i] for i in held_p],
            "heldout_neg": [un[i] for i in held_n],
            "normalization": "l2_unit_rows", "C": 1.0,
            "seed": seed,
            "seed_recipe": "sha1(f'{RANDOM_STATE}:{term}:{curation_sha1}')[:8]",
            "fitted_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    os.makedirs(probes_dir(), exist_ok=True)
    # tmp name must NEVER match *.npz (np.savez appends .npz to bare paths —
    # writing through a file handle keeps the name exact, so a crashed fit can
    # never leave a glob-visible phantom probe).
    tmp = probe_path(term) + ".tmp"
    with open(tmp, "wb") as fh:
        np.savez(fh, w=clf.coef_[0].astype(np.float32),
                 b=np.float32(clf.intercept_[0]),
                 meta=np.frombuffer(json.dumps(meta, sort_keys=True).encode(),
                                    dtype=np.uint8))
    os.replace(tmp, probe_path(term))
    return "fitted"


def fit_terms(args):
    meta, terms = load_vocab()
    want = set(args.terms.split(",")) if args.terms else None
    if want:
        unknown = want - {e["term"] for e in terms}
        if unknown:
            die(f"unknown terms: {sorted(unknown)}")
    man = load_manifest_keys()
    stats = {"fitted": [], "kept": [], "not_curated": [], "insufficient": []}
    for e in terms:
        if want and e["term"] not in want:
            continue
        if args.force and os.path.exists(probe_path(e["term"])):
            os.remove(probe_path(e["term"]))
        stats[_fit_one(e["term"], e, man)].append(e["term"])
    log(f"fit: {len(stats['fitted'])} fitted, {len(stats['kept'])} kept "
        f"(curation unchanged), {len(stats['insufficient'])} insufficient, "
        f"{len(stats['not_curated'])} not curated (probe_dir TODO)")
    if stats["not_curated"]:
        log(f"  not curated: {', '.join(stats['not_curated'])}")
    if not (stats["fitted"] or stats["kept"]):
        die("no term could be fitted — curate at least one probe_dir "
            "(vocabulary probe_dirs are all TODO in the skeleton)")
    return stats


# ---------------------------- evaluate ----------------------------------------
def _check_certified():
    p = cert_marker_path()
    if not os.path.exists(p):
        die(f"probe instrument NOT certified — run `certify` first (missing "
            f"{p}). Verdicts (usable/unusable) are refused until the "
            f"known-answer battery passes for this script version.")
    with open(p) as f:
        rec = json.load(f)
    if rec.get("script_sha1") != script_sha1():
        die(f"certification marker was written for a DIFFERENT script version "
            f"({rec.get('script_sha1', '')[:12]} vs {script_sha1()[:12]}) — "
            f"the verdict code changed; re-run `certify`.")
    return rec


def _probe_metrics(term, probe, man):
    """Held-out precision/recall/AP for one fitted probe."""
    m = probe["meta"]
    pdir = m.get("probe_dir")
    if pdir and os.path.isdir(pdir) and \
            curation_sha1(pdir) != m.get("curation_sha1"):
        return {"term": term, "status": "stale_probe", "note":
                "curation changed since fit — re-run fit"}
    pairs = [(int(u.split(":")[0]), int(u.split(":")[1]))
             for u in m["heldout_pos"] + m["heldout_neg"]]
    X, uids, sha = fetch_patch_vectors(pairs, man)
    if sha != m["proj_sha1"]:
        die(f"{term}: corpus projection {sha[:12]} != probe projection "
            f"{m['proj_sha1'][:12]} — incomparable spaces")
    order = {u: i for i, u in enumerate(uids)}
    y = np.r_[np.ones(len(m["heldout_pos"])), np.zeros(len(m["heldout_neg"]))]
    idx = [order[u] for u in m["heldout_pos"] + m["heldout_neg"]]
    s = X[idx] @ probe["w"] + probe["b"]
    p = 1.0 / (1.0 + np.exp(-np.clip(s, -30, 30)))
    pred = p >= 0.5
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    from sklearn.metrics import average_precision_score
    return {"term": term, "status": "ok",
            "curation_sha1": m.get("curation_sha1"),
            "n_pos": m["n_pos"], "n_neg": m["n_neg"],
            "heldout_pos": len(m["heldout_pos"]),
            "heldout_neg": len(m["heldout_neg"]),
            "precision": (tp / (tp + fp)) if (tp + fp) else float("nan"),
            "recall": (tp / (tp + fn)) if (tp + fn) else float("nan"),
            "ap": float(average_precision_score(y, p))}


def _corpus_calibration(probes, n_images):
    """Corpus-level calibration on a random image sample (cluster-sampled by
    shard, deterministic seed): per term, the activation rate at the 0.5
    verdict threshold for single patches AND for the per-image 16-region MAX
    that `apply` publishes. Heldout P/R are measured inside the similarity-
    mined curation band and say nothing about corpus-wide behavior, where the
    base rate is tiny and `apply` gives every image 16 chances to fire — these
    rates are the corpus-side complement (an UPPER bound on the false-positive
    rate, since true positives occur in the sample at base rate)."""
    terms = sorted(probes)
    W = np.stack([probes[t]["w"] for t in terms])
    b = np.array([probes[t]["b"] for t in terms], np.float32)
    proj = {probes[t]["meta"]["proj_sha1"] for t in terms}
    rng = np.random.default_rng(config.RANDOM_STATE)
    shards = list_layer_a_shards()
    cap = max(64, -(-n_images // len(shards)))       # per-shard cap bounds IO
    patch_s, img_max, n_img = [], [], 0
    for path in [shards[i] for i in rng.permutation(len(shards))]:
        if n_img >= n_images:
            break
        stem, toks, keys, types, sha = load_layer_a(path)
        if sha not in proj:
            die(f"{stem}: sidecar projection {sha[:12]} != probe projection — "
                f"calibration would score an incomparable space")
        take = min(toks.shape[0], cap, n_images - n_img)
        if take <= 0:
            continue
        idx = rng.choice(toks.shape[0], size=take, replace=False)
        X = unit_rows(toks[idx].reshape(-1, PATCH_DIM))
        S = X @ W.T + b
        A = (1.0 / (1.0 + np.exp(-np.clip(S, -30, 30)))) \
            .reshape(take, N_REGIONS, len(terms))
        patch_s.append(A.reshape(-1, len(terms)))
        img_max.append(A.max(axis=1))
        n_img += take
    if n_img == 0:
        die("corpus calibration sampled zero images — empty corpus?")
    P = np.concatenate(patch_s)
    M = np.concatenate(img_max)
    return {t: {"calib_images": int(n_img),
                "corpus_frac_patch_ge_05": float((P[:, j] >= 0.5).mean()),
                "corpus_frac_imgmax_ge_05": float((M[:, j] >= 0.5).mean()),
                "corpus_p99_patch": float(np.quantile(P[:, j], 0.99))}
            for j, t in enumerate(terms)}


def _evaluate_terms(floor, calib_images=0):
    """All fitted probes -> rows with verdicts (+ corpus calibration columns
    when calib_images > 0). Certification gate is applied by the public
    `evaluate`; the battery calls this directly."""
    import pandas as pd
    meta, terms = load_vocab()
    man = load_manifest_keys()
    rows = []
    fitted_probes = {}
    for e in terms:
        probe = load_probe(e["term"])
        if probe is None:
            rows.append({"term": e["term"], "category": e["category"],
                         "status": "not_fitted", "verdict": "not_fitted"})
            continue
        r = _probe_metrics(e["term"], probe, man)
        r["category"] = e["category"]
        if r["status"] != "ok":
            r["verdict"] = r["status"]
        elif not np.isfinite(r["precision"]):
            r["verdict"] = "unusable"       # no predicted positives on heldout
        elif r["precision"] < floor:
            r["verdict"] = "unusable"       # reported, never silently dropped
        else:
            r["verdict"] = "usable"
        if r["status"] == "ok":
            fitted_probes[e["term"]] = probe
        rows.append(r)
    if calib_images and fitted_probes:
        shas = {p["meta"]["proj_sha1"] for p in fitted_probes.values()}
        if len(shas) > 1:
            die(f"probes span multiple projections: "
                f"{sorted(s[:12] for s in shas)} — calibration impossible")
        cal = _corpus_calibration(fitted_probes, calib_images)
        for r in rows:
            if r["term"] in cal:
                r.update(cal[r["term"]])
    orphans = [os.path.basename(p)[:-4] for p in
               glob.glob(os.path.join(probes_dir(), "*.npz"))
               if os.path.basename(p)[:-4] not in {e["term"] for e in terms}]
    return pd.DataFrame(rows), orphans


def evaluate(args):
    cert = _check_certified()
    meta, _terms = load_vocab()
    floor = args.floor if args.floor is not None else \
        float(meta.get("precision_floor", 0.80))
    calib_images = getattr(args, "calib_images", 4096)
    df, orphans = _evaluate_terms(floor, calib_images=calib_images)
    if not (df.verdict.isin(["usable", "unusable"])).any():
        die("no fitted probes to evaluate — run `fit` first")
    os.makedirs(LEGC_DIR, exist_ok=True)
    df.to_csv(quality_csv_path() + ".tmp", index=False)
    os.replace(quality_csv_path() + ".tmp", quality_csv_path())
    n_us = int((df.verdict == "usable").sum())
    n_un = int((df.verdict == "unusable").sum())
    md = ["# Leg C vocabulary-probe quality", "",
          f"variant `{config.VARIANT}` · space `{PATCH_TAG}` · precision floor "
          f"{floor:.2f} · certified {cert['passed_at']} "
          f"(script {cert['script_sha1'][:12]})", "",
          f"{n_us} usable · {n_un} UNUSABLE (below floor — retained + reported, "
          f"never dropped) · {int((df.verdict == 'not_fitted').sum())} not fitted", "",
          "**Selection-bias caveat:** heldout P/R are measured on the "
          "human-curated set, which is drawn from the similarity-mined top "
          "band around each term's seed centroid — they do NOT estimate "
          "corpus-wide precision. The corpus calibration columns score a "
          "uniform random image sample: `corpus img-max >=.5` is the fraction "
          "of random images whose 16-region MAX activation crosses 0.5 — the "
          "operative per-image false-positive exposure of `apply` (an upper "
          "bound on the FPR, since true positives occur in the sample at base "
          "rate). A term can be `usable` in-band and still have its `__max` "
          "column dominated by corpus false positives if this rate is far "
          "above the term's plausible prevalence.", "",
          "| term | category | verdict | heldout P | heldout R | AP | "
          "corpus img-max >=.5 | corpus patch >=.5 | n_pos | n_neg |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in df.itertuples():
        fmt = (lambda v: f"{v:.4g}" if isinstance(v, float) and np.isfinite(v)
               else "—")
        md.append(f"| {r.term} | {r.category} | **{r.verdict}** | "
                  f"{fmt(getattr(r, 'precision', float('nan')))} | "
                  f"{fmt(getattr(r, 'recall', float('nan')))} | "
                  f"{fmt(getattr(r, 'ap', float('nan')))} | "
                  f"{fmt(getattr(r, 'corpus_frac_imgmax_ge_05', float('nan')))} | "
                  f"{fmt(getattr(r, 'corpus_frac_patch_ge_05', float('nan')))} | "
                  f"{getattr(r, 'n_pos', '—')} | {getattr(r, 'n_neg', '—')} |")
    if orphans:
        md += ["", f"Orphaned probes (not in the vocabulary): {', '.join(orphans)}"]
    with open(report_md_path() + ".tmp", "w") as f:
        f.write("\n".join(md) + "\n")
    os.replace(report_md_path() + ".tmp", report_md_path())
    log(f"evaluate: {n_us} usable / {n_un} unusable -> {quality_csv_path()} + "
        f"{report_md_path()}")


# ---------------------------- apply -------------------------------------------
def load_all_probes():
    """Fitted probes restricted to the CURRENT vocabulary. Non-vocabulary .npz
    files (removed terms, legacy tmp leftovers) are skipped with a warning —
    `evaluate` reports them as orphans; `apply` must never score a phantom or
    orphaned probe across the whole corpus."""
    _meta, terms = load_vocab()
    vocab = {e["term"] for e in terms}
    out = {}
    for p in sorted(glob.glob(os.path.join(probes_dir(), "*.npz"))):
        term = os.path.basename(p)[:-4]
        if term not in vocab:
            log(f"WARNING: {os.path.basename(p)} is not a vocabulary term — "
                f"skipped (orphan; `evaluate` reports it)")
            continue
        out[term] = load_probe(term)
    if not out:
        die("no fitted probes — run `fit` first")
    shas = {pr["meta"]["proj_sha1"] for pr in out.values()}
    if len(shas) > 1:
        die(f"probes span multiple projections: {sorted(s[:12] for s in shas)}")
    return out, shas.pop()


def probes_fingerprint(probes):
    """Content hash of everything probe-side that determines apply's output:
    the term SET plus, per term, its curation identity, projection and the
    exact fitted weights. Apply parts and the final parquet carry this
    fingerprint; a mismatch means they were produced by different probes and
    they are rebuilt — a row count alone can never satisfy the checkpoint."""
    h = hashlib.sha1()
    for t in sorted(probes):
        pr = probes[t]
        h.update(t.encode() + b"\0")
        h.update(str(pr["meta"].get("curation_sha1")).encode() + b"\0")
        h.update(str(pr["meta"].get("proj_sha1")).encode() + b"\0")
        h.update(np.ascontiguousarray(pr["w"], dtype=np.float32).tobytes())
        h.update(np.float32(pr["b"]).tobytes() + b"\0")
    return h.hexdigest()


FP_META_KEY = b"legc_probes_fp"


def apply_stage(args):
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    _check_certified()      # apply is verdict-bearing: same gate as evaluate
    if not os.path.exists(quality_csv_path()):
        die("apply requires `evaluate` output (probe_quality.csv) so usable/"
            "unusable verdicts can be attached to the activation parquet — "
            "run `evaluate` first")
    quality = pd.read_csv(quality_csv_path())
    if "curation_sha1" not in quality.columns:
        die("probe_quality.csv predates the probe-identity contract — "
            "re-run `evaluate`")
    probes, proj_sha = load_all_probes()
    terms = sorted(probes)
    qrow = {r.term: r for r in quality.itertuples()}
    for t in terms:
        r = qrow.get(t)
        if r is None:
            die(f"{t}: fitted probe has no row in probe_quality.csv — "
                f"re-run `evaluate`")
        if r.verdict not in ("usable", "unusable"):
            die(f"{t}: quality verdict {r.verdict!r} is not attachable — "
                f"re-run `fit` + `evaluate`")
        if str(r.curation_sha1) != probes[t]["meta"].get("curation_sha1"):
            die(f"{t}: probe_quality.csv verdict was computed for a DIFFERENT "
                f"curation ({str(r.curation_sha1)[:12]} vs "
                f"{str(probes[t]['meta'].get('curation_sha1'))[:12]}) — stale "
                f"verdicts; re-run `evaluate`")
    fp = probes_fingerprint(probes)
    W = np.stack([probes[t]["w"] for t in terms])            # (T, 256)
    b = np.array([probes[t]["b"] for t in terms], np.float32)
    man = load_manifest_keys()
    os.makedirs(apply_parts_dir(), exist_ok=True)

    skipped_shards, done_rows, parts = [], 0, []
    groups = man.groupby("embedding_file", sort=True, observed=True)
    for ef, sub in groups:
        stem = ef[:-3] if str(ef).endswith(".pt") else str(ef)
        part = os.path.join(apply_parts_dir(), f"{stem}.parquet")
        parts.append((part, len(sub)))
        if os.path.exists(part):
            pf = pq.ParquetFile(part)
            part_fp = ((pf.schema_arrow.metadata or {})
                       .get(FP_META_KEY) or b"").decode()
            if part_fp == fp:
                if pf.metadata.num_rows != len(sub):
                    die(f"{part}: probe fingerprint is current but rows "
                        f"({pf.metadata.num_rows}) != manifest rows "
                        f"({len(sub)}) for this shard — manifest/shard "
                        f"drift; diagnose before deleting the part")
                done_rows += len(sub)
                continue
            log(f"{stem}: part was written by a different probe set "
                f"({part_fp[:12] if part_fp else 'unfingerprinted'} != "
                f"{fp[:12]}) — rebuilding")
        sc = os.path.join(PT_DIR_ACTIVE, stem + LAYER_A_SUFFIX)
        if not os.path.exists(sc):
            if args.allow_missing_shards:
                skipped_shards.append(stem)
                parts.pop()
                continue
            die(f"Layer-A sidecar missing: {sc} (pass --allow-missing-shards "
                f"to skip and record the hole)")
        _, toks, keys, types, sha = load_layer_a(sc)
        if sha != proj_sha:
            die(f"{stem}: sidecar projection {sha[:12]} != probe projection "
                f"{proj_sha[:12]}")
        if toks.shape[0] != len(sub):
            die(f"{stem}: sidecar rows {toks.shape[0]} != manifest rows "
                f"{len(sub)} for this shard")
        gmap = {}
        for r in sub.itertuples():
            kk = (str(r.sample_key), str(r.image_type))
            if kk in gmap:
                die(f"{stem}: duplicate manifest key {kk} within the shard — "
                    f"key space is ambiguous, refusing")
            gmap[kk] = int(r.global_index)
        try:
            gids = np.array([gmap[(k, t)] for k, t in zip(keys, types)],
                            np.int64)
        except KeyError as e:
            die(f"{stem}: sidecar key {e} not in the manifest — drift")
        X = unit_rows(toks.reshape(-1, PATCH_DIM))
        S = X @ W.T + b                                       # (rows*16, T)
        A = (1.0 / (1.0 + np.exp(-np.clip(S, -30, 30)))) \
            .reshape(toks.shape[0], N_REGIONS, len(terms)).astype(np.float32)
        cols = {"global_index": gids}
        amax, amean = A.max(axis=1), A.mean(axis=1)
        for j, t in enumerate(terms):
            cols[f"{t}__max"] = amax[:, j]
            cols[f"{t}__mean"] = amean[:, j]
        table = pa.Table.from_pandas(pd.DataFrame(cols), preserve_index=False)
        md = dict(table.schema.metadata or {})
        md[FP_META_KEY] = fp.encode()
        table = table.replace_schema_metadata(md)
        pq.write_table(table, part + ".tmp")
        os.replace(part + ".tmp", part)
        done_rows += toks.shape[0]
    log(f"apply: {len(parts)} shard part(s), {done_rows:,} rows"
        + (f", {len(skipped_shards)} shard(s) SKIPPED (no sidecar)"
           if skipped_shards else ""))
    if not parts:
        die("no apply parts produced — every shard was skipped")

    total = sum(n for _, n in parts)
    final = activations_path()
    if os.path.exists(final):
        pf = pq.ParquetFile(final)
        final_fp = ((pf.schema_arrow.metadata or {})
                    .get(FP_META_KEY) or b"").decode()
        if pf.metadata.num_rows == total and final_fp == fp:
            log(f"assemble: {final} up to date ({total:,} rows, probes "
                f"{fp[:12]}) — skip")
            return
    # Streaming assembly — never a full-corpus pandas materialization (at 21M
    # rows x ~44 terms a concat+sort holds ~3 copies of a multi-GB frame).
    names0 = pq.read_schema(parts[0][0]).names
    for p, _n in parts[1:]:
        if pq.read_schema(p).names != names0:
            die(f"{p}: column set differs across parts — mixed probe sets; "
                f"delete {apply_parts_dir()} and re-run")
    gid_arrs = [pq.read_table(p, columns=["global_index"])
                .column("global_index").to_numpy() for p, _n in parts]
    all_g = np.concatenate(gid_arrs)
    if len(np.unique(all_g)) != len(all_g):
        die("duplicate global_index in assembled activations — key-join defect")
    meta_bytes = {FP_META_KEY: fp.encode()}
    order = np.argsort([int(a.min()) for a in gid_arrs], kind="stable")
    disjoint = all(int(gid_arrs[order[i]].max()) < int(gid_arrs[order[i + 1]].min())
                   for i in range(len(order) - 1))
    if disjoint:            # shard gid ranges don't interleave: O(1 part) memory
        schema = pq.read_schema(parts[0][0]).with_metadata(meta_bytes)
        with pq.ParquetWriter(final + ".tmp", schema) as w:
            for oi in order:
                t = pq.read_table(parts[oi][0]).sort_by("global_index")
                w.write_table(t.replace_schema_metadata(meta_bytes))
    else:                   # interleaved ranges: zero-copy arrow concat + sort
        big = pa.concat_tables([pq.read_table(p) for p, _n in parts]) \
            .sort_by("global_index")
        pq.write_table(big.replace_schema_metadata(meta_bytes), final + ".tmp")
    os.replace(final + ".tmp", final)
    vmap = {t: qrow[t].verdict for t in terms}
    meta = {"space": PATCH_TAG, "variant": config.VARIANT,
            "proj_sha1": proj_sha, "rows": int(total),
            "probes_fingerprint": fp,
            "columns": "per term: <term>__max + <term>__mean (sigmoid probe "
                       "activation over the 16 region tokens)",
            "terms": {t: {"verdict": vmap[t],
                          "curation_sha1":
                              probes[t]["meta"].get("curation_sha1")}
                      for t in terms},
            "unusable_terms_included": [t for t in terms
                                        if vmap.get(t) == "unusable"],
            "skipped_shards": skipped_shards,
            "written_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with open(activations_meta_path() + ".tmp", "w") as f:
        json.dump(meta, f, indent=1)
    os.replace(activations_meta_path() + ".tmp", activations_meta_path())
    log(f"assemble: {total:,} rows x {len(terms)} terms -> {final}")


# ---------------------------- synthetic corpus / sandbox ----------------------
@contextmanager
def _sandbox(root):
    """Route every path global into `root`; alignment gate off (synthetic
    manifests are born-aligned). Restores on exit — the selftest/battery must
    NEVER touch real artifacts (pole_terms 2026-07-16 incident)."""
    global PT_DIR_ACTIVE, MANIFEST, LEGC_DIR, VOCAB_PATH, REQUIRE_ALIGNMENT_MARKER
    saved = (PT_DIR_ACTIVE, MANIFEST, LEGC_DIR, VOCAB_PATH,
             REQUIRE_ALIGNMENT_MARKER)
    PT_DIR_ACTIVE = os.path.join(root, "pt")
    MANIFEST = os.path.join(root, "manifest.parquet")
    LEGC_DIR = os.path.join(root, "legc")
    VOCAB_PATH = os.path.join(root, "vocab.yaml")
    REQUIRE_ALIGNMENT_MARKER = False
    try:
        yield root
    finally:
        (PT_DIR_ACTIVE, MANIFEST, LEGC_DIR, VOCAB_PATH,
         REQUIRE_ALIGNMENT_MARKER) = saved


SYNTH_TERMS = ("synthetic_term_a", "synthetic_term_b", "synthetic_null")


def _build_synth_corpus(root, with_tars=False, n_shards=3, per_shard=60):
    """Planted-direction corpus in the exact Layer-A sidecar format.
    term_a: images i%3==0, regions {5,6}; term_b: i%3==1, region {9};
    synthetic_null: no signal anywhere. Returns ground truth."""
    import pandas as pd
    import torch
    rng = np.random.default_rng(0)
    d_a = rng.standard_normal(PATCH_DIM).astype(np.float32)
    d_a /= np.linalg.norm(d_a)
    d_b = rng.standard_normal(PATCH_DIM).astype(np.float32)
    d_b -= d_a * (d_b @ d_a)
    d_b /= np.linalg.norm(d_b)
    os.makedirs(os.path.join(root, "pt"), exist_ok=True)
    man_rows, gt = [], {"synthetic_term_a": set(), "synthetic_term_b": set(),
                        "img_a": set(), "img_clean": set()}
    gid = 0
    for s in range(n_shards):
        stem = f"dataset-selftest-{s:06d}"
        toks = (rng.standard_normal((per_shard, N_REGIONS, PATCH_DIM))
                .astype(np.float32) * 0.5)
        keys, types = [], []
        for i in range(per_shard):
            key = f"synth_{s}_{i:03d}"
            keys.append(key)
            types.append("img")
            if i % 3 == 0:
                for r in (5, 6):
                    toks[i, r] += 3.0 * d_a
                    gt["synthetic_term_a"].add(f"{gid}:{r}")
                gt["img_a"].add(gid)
            elif i % 3 == 1:
                toks[i, 9] += 3.0 * d_b
                gt["synthetic_term_b"].add(f"{gid}:9")
            else:
                gt["img_clean"].add(gid)
            man_rows.append({"global_index": gid, "embedding_file": stem + ".pt",
                             "sample_key": key, "image_type": "img"})
            gid += 1
        payload = {"layer": "A", "tokens": torch.from_numpy(toks).to(torch.float16),
                   "grid_pooled": [4, 4], "grid_native": [32, 32],
                   "proj": {"recipe": "synthetic", "dim_in": 64,
                            "dim_out": PATCH_DIM, "seed": 0,
                            "sha1": "f" * 40},
                   "sample_keys": keys, "image_type": types,
                   "token_source": "synthetic", "backbone": "selftest",
                   "row_contract": "row i == row i of the embedding .pt (same order)"}
        sp = os.path.join(root, "pt", stem + LAYER_A_SUFFIX)
        torch.save(payload, sp + ".tmp")
        os.replace(sp + ".tmp", sp)
        with open(sp[:-3] + ".rows.json", "w") as f:
            json.dump({"rows": per_shard, "layer": "A", "proj_sha1": "f" * 40}, f)
        if with_tars:
            import io
            import tarfile
            from PIL import Image
            os.makedirs(os.path.join(root, "tars"), exist_ok=True)
            with tarfile.open(os.path.join(root, "tars", stem + ".tar"), "w") as tf:
                for key in keys:
                    img = Image.new("RGB", (32, 32),
                                    tuple(int(x) for x in rng.integers(0, 255, 3)))
                    buf = io.BytesIO()
                    img.save(buf, format="JPEG")
                    info = tarfile.TarInfo(f"{key}.img.jpg")
                    info.size = buf.getbuffer().nbytes
                    buf.seek(0)
                    tf.addfile(info, buf)
    pd.DataFrame(man_rows).to_parquet(os.path.join(root, "manifest.parquet"),
                                      index=False)
    # vocabulary + ground-truth curation (simulating the human curation step).
    # Negatives deliberately MIX bare-gid lines (all 16 regions of one image —
    # the vocabulary's documented primary line format, the exact shape that
    # leaked under a patch-level split) with per-region lines, so the
    # image-grouped split and expansion-dedup paths are exercised for real.
    cur_root = os.path.join(root, "curation")
    entries = []
    rng2 = np.random.default_rng(1)
    clean_pool = sorted(f"{g}:{r}" for g in gt["img_clean"]
                        for r in range(N_REGIONS))
    used = set()
    perm_gids = [int(g) for g in
                 rng2.permutation(np.array(sorted(gt["img_clean"]), np.int64))]
    bare_negs = {"synthetic_term_a": perm_gids[0:5],
                 "synthetic_term_b": perm_gids[5:10]}
    for gs in bare_negs.values():           # reserve whole images up front
        used.update(f"{g}:{r}" for g in gs for r in range(N_REGIONS))

    def draw_clean(n):
        pick = [u for u in rng2.permutation(clean_pool) if u not in used][:n]
        used.update(pick)
        return pick

    for term, cat in (("synthetic_term_a", "vegetation"),
                      ("synthetic_term_b", "landform"),
                      ("synthetic_null", "material")):
        pdir = os.path.join(cur_root, term)
        os.makedirs(pdir, exist_ok=True)
        if term == "synthetic_null":
            pos = draw_clean(40)                 # random labels: no real signal
        else:
            pos = sorted(gt[term])[:60]
        bare = bare_negs.get(term, [])
        n_neg = 4 * max(len(pos), 40)
        neg = ([str(g) for g in bare]
               + draw_clean(n_neg - N_REGIONS * len(bare)))
        for name, lines in (("positives.txt", pos), ("negatives.txt", neg)):
            with open(os.path.join(pdir, name), "w") as f:
                f.write("\n".join(lines) + "\n")
        entries.append(f"  - {{term: {term}, category: {cat}, "
                       f"probe_policy: human_curated, probe_dir: {pdir}}}")
    seeds = sorted(gt["synthetic_term_a"])[:4]
    with open(os.path.join(cur_root, "synthetic_term_a", "seeds.txt"), "w") as f:
        f.write("# seed patches\n" + "\n".join(seeds) + "\n")
    with open(os.path.join(root, "vocab.yaml"), "w") as f:
        f.write("meta:\n  version: selftest\n  space: patch16x256\n"
                "  probe_kind: linear_logistic\n  precision_floor: 0.80\n"
                "  categories: [vegetation, landform, material]\n"
                "terms:\n" + "\n".join(entries) + "\n")
    return gt


# ---------------------------- certification battery ---------------------------
def run_battery():
    """Known-answer battery through the REAL fit/evaluate/apply code paths.
    -> (checks dict, failures list)."""
    import tempfile
    import pandas as pd
    checks, fails = {}, []

    def check(name, ok, detail=""):
        checks[name] = {"ok": bool(ok), "detail": detail}
        log(f"  [{'ok' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
        if not ok:
            fails.append(name)

    with tempfile.TemporaryDirectory(prefix="legc_battery_") as td, _sandbox(td):
        gt = _build_synth_corpus(td)
        stats = fit_terms(argparse.Namespace(terms=None, force=False))
        check("fit: all 3 synthetic terms fitted",
              sorted(stats["fitted"]) == sorted(SYNTH_TERMS),
              f"fitted={stats['fitted']}")
        # --- split hygiene: the heldout split must be grouped by image — no
        # global_index may contribute patches to BOTH train and heldout
        # (structural check: planted signal is learnable either way, so the
        # recovery checks alone cannot see a patch-level leak).
        leaks = {}
        for term in SYNTH_TERMS:
            m = load_probe(term)["meta"]
            pdir = m["probe_dir"]
            exp = (_expand_uids(parse_patch_lines(
                       os.path.join(pdir, "positives.txt")), "pos")
                   + _expand_uids(parse_patch_lines(
                       os.path.join(pdir, "negatives.txt")), "neg"))
            held = set(m["heldout_pos"] + m["heldout_neg"])
            hg = {int(u.split(":")[0]) for u in held}
            bad = [u for u in exp
                   if u not in held and int(u.split(":")[0]) in hg]
            if bad:
                leaks[term] = len(bad)
        check("heldout split image-grouped (no gid straddles train/heldout)",
              not leaks, str(leaks))
        # --- per-term deterministic seeding: a solo refit must reproduce the
        # split byte-identically (a shared rng stream depends on term order).
        hb0 = (load_probe("synthetic_term_b")["meta"]["heldout_pos"],
               load_probe("synthetic_term_b")["meta"]["heldout_neg"])
        os.remove(probe_path("synthetic_term_b"))
        fit_terms(argparse.Namespace(terms="synthetic_term_b", force=False))
        hb1 = (load_probe("synthetic_term_b")["meta"]["heldout_pos"],
               load_probe("synthetic_term_b")["meta"]["heldout_neg"])
        check("heldout split reproducible under --terms subsetting/refit",
              hb0 == hb1)
        df, _orph = _evaluate_terms(floor=0.80, calib_images=200)
        row = {r.term: r for r in df.itertuples()}
        a, b_, nul = (row["synthetic_term_a"], row["synthetic_term_b"],
                      row["synthetic_null"])
        check("planted term A recovered (heldout P>=0.95, R>=0.90)",
              a.verdict == "usable" and a.precision >= 0.95 and a.recall >= 0.90,
              f"P={a.precision:.3f} R={a.recall:.3f}")
        check("planted term B recovered (heldout P>=0.95, R>=0.90)",
              b_.verdict == "usable" and b_.precision >= 0.95
              and b_.recall >= 0.90, f"P={b_.precision:.3f} R={b_.recall:.3f}")
        check("null term rejected (verdict unusable, below floor)",
              nul.verdict == "unusable",
              f"P={nul.precision if np.isfinite(nul.precision) else float('nan'):.3f}")
        # verdict rows must be REPORTED, not dropped
        check("unusable term still reported", "synthetic_null" in set(df.term))
        # --- corpus calibration: the random-image sample must see the planted
        # third fire on the per-image MAX (the statistic apply publishes)
        cal_a = float(getattr(a, "corpus_frac_imgmax_ge_05", float("nan")))
        check("corpus calibration: term A per-image max rate = planted third",
              0.25 <= cal_a <= 0.45, f"rate={cal_a:.3f}")
        check("corpus calibration: rates present for all fitted terms",
              all(np.isfinite(getattr(row[t], "corpus_frac_imgmax_ge_05",
                                      float("nan"))) for t in SYNTH_TERMS))
        # apply: per-image activation summary separates planted from clean images
        os.makedirs(LEGC_DIR, exist_ok=True)
        df.to_csv(quality_csv_path() + ".tmp", index=False)
        os.replace(quality_csv_path() + ".tmp", quality_csv_path())
        # apply is verdict-bearing -> certification-gated exactly like evaluate
        try:
            apply_stage(argparse.Namespace(allow_missing_shards=False))
            check("apply refuses before certification", False)
        except SystemExit as e:
            check("apply refuses before certification", e.code == 1)
        with open(cert_marker_path() + ".tmp", "w") as f:
            json.dump({"passed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                       "script_sha1": script_sha1(),
                       "provisional": "battery-internal sandbox marker"}, f)
        os.replace(cert_marker_path() + ".tmp", cert_marker_path())
        apply_stage(argparse.Namespace(allow_missing_shards=False))
        act = pd.read_parquet(activations_path())
        from sklearn.metrics import roc_auc_score
        is_a = act.global_index.isin(gt["img_a"]).to_numpy()
        is_clean = act.global_index.isin(gt["img_clean"]).to_numpy()
        m = is_a | is_clean
        auc = roc_auc_score(is_a[m], act["synthetic_term_a__max"].to_numpy()[m])
        check("apply: planted images rank above clean (AUC>=0.90)",
              auc >= 0.90, f"AUC={auc:.3f}")
        check("apply: max >= mean per construction",
              bool((act["synthetic_term_a__max"] + 1e-6
                    >= act["synthetic_term_a__mean"]).all()))
        meta = json.load(open(activations_meta_path()))
        check("apply meta lists the unusable term explicitly",
              meta["unusable_terms_included"] == ["synthetic_null"],
              str(meta["unusable_terms_included"]))
        check("apply meta carries the probes fingerprint",
              meta.get("probes_fingerprint")
              == probes_fingerprint(load_all_probes()[0]))
    return checks, fails


def certify(args):
    p = cert_marker_path()
    if os.path.exists(p) and not args.force:
        with open(p) as f:
            rec = json.load(f)
        if rec.get("script_sha1") == script_sha1():
            log(f"already certified for this script version ({p}) — skip "
                f"(--force to re-run)")
            return
        log("marker exists for a DIFFERENT script version — re-certifying")
    log("running known-answer battery (synthetic planted directions, CPU) ...")
    checks, fails = run_battery()
    if fails:
        die(f"certification FAILED: {', '.join(fails)} — verdicts remain refused")
    os.makedirs(LEGC_DIR, exist_ok=True)
    with open(p + ".tmp", "w") as f:
        json.dump({"passed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                   "script_sha1": script_sha1(),
                   "checks": checks}, f, indent=1)
    os.replace(p + ".tmp", p)
    log(f"CERTIFIED -> {p}")


# ---------------------------- selftest ----------------------------------------
def selftest():
    """CPU-only end-to-end on synthetic data: battery + mining/montage +
    refusal + resumability. Never touches real artifacts."""
    import tempfile
    import pandas as pd
    fails = []

    def check(name, ok, detail=""):
        print(f"  [{'ok' if ok else 'FAIL'}] {name}"
              + (f" — {detail}" if detail else ""), flush=True)
        if not ok:
            fails.append(name)

    log("selftest: certification battery")
    real_marker = os.path.join(config.OUTPUT_DIR, "legc", CERT_MARKER_NAME)
    real_marker_before = os.path.exists(real_marker)
    checks, bfails = run_battery()
    check("battery passes end-to-end", not bfails, ", ".join(bfails))

    with tempfile.TemporaryDirectory(prefix="legc_selftest_") as td, _sandbox(td):
        gt = _build_synth_corpus(td, with_tars=True)

        # 1. verdict refusal before certification
        try:
            evaluate(argparse.Namespace(floor=None, calib_images=180))
            check("evaluate refuses without certification marker", False)
        except SystemExit as e:
            check("evaluate refuses without certification marker", e.code == 1)

        # 2. certify (writes the SANDBOX marker only)
        certify(argparse.Namespace(force=False))
        check("certification marker written in sandbox",
              os.path.exists(cert_marker_path()))
        check("selftest did not create the REAL marker",
              os.path.exists(real_marker) == real_marker_before)

        # 3. mine-candidates + montage from tars
        mine_candidates(argparse.Namespace(
            term="synthetic_term_a", seeds=None, top=40, max_per_image=2,
            force=False, no_montage=False,
            tar_dirs=os.path.join(td, "tars"), allow_missing_images=False))
        cand = pd.read_parquet(os.path.join(
            candidates_dir(), "synthetic_term_a_candidates.parquet"))
        purity = cand.uid.isin(gt["synthetic_term_a"]).mean()
        check("mining: top candidates are mostly planted patches (>=0.8)",
              purity >= 0.8, f"purity={purity:.2f} over {len(cand)}")
        check("mining: montage page written",
              os.path.exists(os.path.join(candidates_dir(),
                                          "synthetic_term_a_montage_00.png")))
        seed_uids = {f"{g}:{r}" for g, r in parse_patch_lines(
            os.path.join(td, "curation", "synthetic_term_a", "seeds.txt"))}
        check("mining: seeds excluded from candidates",
              not cand.uid.isin(seed_uids).any())

        # 3b. montage reachable from an existing candidates parquet (a montage
        #     failure on the first run must not strand montages behind the skip)
        m0 = os.path.join(candidates_dir(), "synthetic_term_a_montage_00.png")
        os.remove(m0)
        mine_candidates(argparse.Namespace(
            term="synthetic_term_a", seeds=None, top=40, max_per_image=2,
            force=False, no_montage=False,
            tar_dirs=os.path.join(td, "tars"), allow_missing_images=False))
        check("mining: montage rebuilt from existing candidates on resume",
              os.path.exists(m0))

        # 4. fit + resume (curation unchanged -> kept)
        s1 = fit_terms(argparse.Namespace(terms=None, force=False))
        s2 = fit_terms(argparse.Namespace(terms=None, force=False))
        check("fit: first pass fits all", len(s1["fitted"]) == 3)
        check("fit: re-run keeps unchanged probes (checkpoint)",
              len(s2["kept"]) == 3 and not s2["fitted"])

        # 4b. duplicated curation lines must die (bare gid + gid:region
        #     double-label the same physical patch)
        ppath = os.path.join(td, "curation", "synthetic_term_a", "positives.txt")
        with open(ppath) as f:
            orig_pos = f.read()
        dup_gid = orig_pos.strip().splitlines()[0].split(":")[0]
        with open(ppath, "a") as f:
            f.write(f"{dup_gid}\n")
        try:
            fit_terms(argparse.Namespace(terms="synthetic_term_a", force=True))
            check("fit dies on a duplicated curated patch", False)
        except SystemExit as e:
            check("fit dies on a duplicated curated patch", e.code == 1)
        with open(ppath, "w") as f:
            f.write(orig_pos)
        fit_terms(argparse.Namespace(terms="synthetic_term_a", force=True))

        # 4c. orphan + tmp-leftover pollution: apply must load ONLY vocabulary
        #     probes (crashed-fit leftovers and removed terms never score)
        import shutil
        shutil.copyfile(probe_path("synthetic_term_a"),
                        os.path.join(probes_dir(), "zzz_orphan.npz"))
        with open(probe_path("synthetic_term_b") + ".tmp", "wb") as f:
            f.write(b"crash leftover")
        with open(probe_path("synthetic_term_b") + ".tmp.npz", "wb") as f:
            f.write(b"legacy crash leftover")     # pre-fix tmp naming on disk
        loaded, _sha = load_all_probes()
        check("apply loads only vocabulary probes (orphan/tmp leftovers "
              "skipped)", sorted(loaded) == sorted(SYNTH_TERMS),
              str(sorted(loaded)))
        for junk in ("zzz_orphan.npz", "synthetic_term_b.npz.tmp",
                     "synthetic_term_b.npz.tmp.npz"):
            jp = os.path.join(probes_dir(), junk)
            if os.path.exists(jp):
                os.remove(jp)

        # 5. evaluate under the marker; report artifacts
        evaluate(argparse.Namespace(floor=None, calib_images=180))
        q = pd.read_csv(quality_csv_path())
        v = dict(zip(q.term, q.verdict))
        check("evaluate: planted usable / null unusable",
              v.get("synthetic_term_a") == "usable"
              and v.get("synthetic_term_b") == "usable"
              and v.get("synthetic_null") == "unusable", str(v))
        check("evaluate: report.md written", os.path.exists(report_md_path()))
        check("evaluate: csv carries curation_sha1 + corpus calibration",
              {"curation_sha1", "corpus_frac_imgmax_ge_05"} <= set(q.columns))

        # 6. apply + idempotent re-run (parts kept, assembly skipped)
        import pyarrow.parquet as pq
        apply_stage(argparse.Namespace(allow_missing_shards=False))
        n_parts = len(glob.glob(os.path.join(apply_parts_dir(), "*.parquet")))
        mt0 = os.path.getmtime(activations_path())
        apply_stage(argparse.Namespace(allow_missing_shards=False))
        check("apply: 3 shard parts", n_parts == 3, str(n_parts))
        check("apply: re-run leaves final parquet untouched",
              os.path.getmtime(activations_path()) == mt0)
        act = pd.read_parquet(activations_path())
        check("apply: one row per image, gid-sorted",
              len(act) == 180 and act.global_index.is_monotonic_increasing)

        # 7. probe-identity checkpointing: a re-curated term must invalidate
        #    stale verdicts AND every fingerprinted apply checkpoint
        final = activations_path()
        fp0 = ((pq.read_schema(final).metadata or {})
               .get(FP_META_KEY, b"")).decode()
        check("apply: final parquet carries the probes fingerprint", bool(fp0))
        extra = sorted(gt["synthetic_term_a"])[60]   # unseen planted patch
        with open(ppath, "a") as f:
            f.write(extra + "\n")
        s3 = fit_terms(argparse.Namespace(terms=None, force=False))
        check("fit: only the re-curated term refits",
              s3["fitted"] == ["synthetic_term_a"] and len(s3["kept"]) == 2,
              str({k: v for k, v in s3.items() if v}))
        try:
            apply_stage(argparse.Namespace(allow_missing_shards=False))
            check("apply refuses stale verdicts after a refit", False)
        except SystemExit as e:
            check("apply refuses stale verdicts after a refit", e.code == 1)
        evaluate(argparse.Namespace(floor=None, calib_images=180))
        apply_stage(argparse.Namespace(allow_missing_shards=False))
        fp1 = ((pq.read_schema(final).metadata or {})
               .get(FP_META_KEY, b"")).decode()
        part_fps = {((pq.read_schema(p).metadata or {})
                     .get(FP_META_KEY, b"")).decode()
                    for p in glob.glob(os.path.join(apply_parts_dir(),
                                                    "*.parquet"))}
        check("apply: refit rotates the fingerprint on parts + final",
              bool(fp1) and fp1 != fp0 and part_fps == {fp1},
              f"{fp0[:8]}->{fp1[:8]}")
        with open(activations_meta_path()) as f:
            check("apply meta fingerprint matches the final parquet",
                  json.load(f).get("probes_fingerprint") == fp1)

        # 8. removing a term from the vocabulary must rebuild WITHOUT its
        #    columns (no frozen columns from deleted probes)
        with open(VOCAB_PATH) as f:
            vocab_txt = f.read()
        with open(VOCAB_PATH, "w") as f:
            f.write("\n".join(l for l in vocab_txt.splitlines()
                              if "synthetic_term_b" not in l) + "\n")
        apply_stage(argparse.Namespace(allow_missing_shards=False))
        act2 = pd.read_parquet(final)
        check("apply: removed term's columns are rebuilt away",
              "synthetic_term_b__max" not in act2.columns
              and "synthetic_term_a__max" in act2.columns
              and len(act2) == 180)
        with open(VOCAB_PATH, "w") as f:
            f.write(vocab_txt)

    print(f"[selftest] {'PASS' if not fails else 'FAIL: ' + ', '.join(fails)}",
          flush=True)
    return 0 if not fails else 1


# ---------------------------- main --------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    sub = ap.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("mine-candidates",
                       help="seed-similarity retrieval -> candidates + montages")
    m.add_argument("--term", required=True)
    m.add_argument("--seeds", default=None,
                   help="seed patch list (default: probe_dir/seeds.txt)")
    m.add_argument("--top", type=int, default=DEFAULT_TOP)
    m.add_argument("--max-per-image", type=int, default=2)
    m.add_argument("--no-montage", action="store_true")
    m.add_argument("--tar-dirs", default=None,
                   help="comma-separated dirs holding <stem>.tar (default: "
                        "env LEGC_TAR_DIRS, else the .pt dir)")
    m.add_argument("--allow-missing-images", action="store_true")
    m.add_argument("--force", action="store_true")

    f = sub.add_parser("fit", help="fit per-term linear probes from curation")
    f.add_argument("--terms", default=None, help="comma-separated subset")
    f.add_argument("--force", action="store_true")

    e = sub.add_parser("evaluate", help="held-out quality table + verdicts + "
                                        "corpus calibration (requires "
                                        "certification)")
    e.add_argument("--floor", type=float, default=None,
                   help="precision floor (default: vocabulary meta)")
    e.add_argument("--calib-images", type=int, default=4096,
                   help="random images for the corpus-level calibration "
                        "(activation rates at 0.5 incl. the per-image "
                        "16-region max; 0 disables — heldout metrics alone "
                        "do NOT describe corpus behavior)")

    a = sub.add_parser("apply", help="stream sidecars -> per-image activations")
    a.add_argument("--allow-missing-shards", action="store_true")

    c = sub.add_parser("certify", help="known-answer battery -> marker")
    c.add_argument("--force", action="store_true")

    sub.add_parser("selftest", help="CPU-only synthetic end-to-end")

    args = ap.parse_args()
    if args.cmd == "mine-candidates":
        mine_candidates(args)
    elif args.cmd == "fit":
        fit_terms(args)
    elif args.cmd == "evaluate":
        evaluate(args)
    elif args.cmd == "apply":
        apply_stage(args)
    elif args.cmd == "certify":
        certify(args)
    elif args.cmd == "selftest":
        sys.exit(selftest())


if __name__ == "__main__":
    if "--selftest" in sys.argv:                 # convention alias
        sys.exit(selftest())
    main()
