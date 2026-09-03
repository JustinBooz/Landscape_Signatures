"""
Content gate — analysis-corpus membership for the Dataset-v2 corpus.
====================================================================
Defines which of the ~21M v2 rows (mapillary sequence/pano + expansion +
flickr + commons) belong to the ANALYSIS corpus. DECIDED policy
(config/content_gate_prereg.yaml — the pre-registration skeleton):

EXCLUSION-BURDEN HYBRID
  * ONE multi-class LINEAR classifier over the L2-normed RAW embeddings
    (the s02 memmap contract; never PCA/DR) with classes
      landscape_scene | portrait_group | indoor | document_artwork |
      screenshot_render
  * a row is EXCLUDED only when a NON-landscape class clears its per-class
    HELD-OUT-calibrated threshold at precision >= 0.98 AND carries
    BURDEN_ODDS-to-1 posterior odds against landscape_scene — the burden is
    on exclusion; anything uncertain stays IN;
  * every row keeps a continuous landscape_score float32. Badge, never
    delete: the corpus is untouched; membership is a sidecar.

Output: <OUTPUT_DIR>/content_gate/content_gate.parquet
  [row_key, landscape_score (f32), gate_exclude (bool), gate_reason (str|null)]
row_key = the manifest's image_uid (THE v2 join key); --row-key overrides for
non-v2 manifests, which carry no globally-unique string key.

Subcommands (CPU-only; BLAS thread-capped at import):
  build-probes  candidate mining for the HUMAN montage curation, stratified by
                source: (1) per-source random pool, (2) optional cosine-
                prototype mining per class from probes/seed_gids.json (fills
                rare classes a street corpus barely contains). Writes
                candidate parquets, montage PNGs (tiles captioned with gid,
                from --img-dir jpg cache), and the curation sheet CSV. The
                tool only ASSISTS — labels are filled by a HUMAN.
  fit           multinomial logistic regression on the curated probe set;
                location-block held-out split (leakage guard) persisted in
                the model npz.
  calibrate     per-class precision-first thresholds. The held-out block is
                cell-hash split into a TUNE half and a disjoint CERTIFY half:
                tau is chosen on the tune half only; the CERTIFIED precision/
                recall (the numbers written to gate_thresholds.json, with a
                Clopper-Pearson 95% lower bound) are measured ONLY on the
                certify half — no winner's-curse reuse of the tuning rows.
                Writes gate_thresholds.json + calibration_report.md with
                per-class PR tables. A class whose support on EITHER half is
                below the floor, or whose certify-half precision misses the
                bar, is DISABLED (tau null, never fires) — logged loud.
  apply         stream ALL rows chunked over the normed memmap; writes the
                gate parquet + apply_summary.json. Resumable: a complete
                parquet is skipped ONLY when its embedded key-value metadata
                (model sha1, thresholds sha1, embedding fingerprint) matches
                the current inputs — a refit/recalibration invalidates it.
  selftest      synthetic separable embeddings -> full pipeline (fit ->
                calibrate -> apply) -> planted classes recovered, thresholds
                behave, exclusion counts EXACT, ambiguous rows stay IN.
                CPU-only, no network, never touches the real corpus.

VERDICT CONTRACT (synthetic_validation.py pattern): `apply` renders the
membership verdict and REFUSES to run until the known-answer battery
(`selftest`) has certified THIS exact code under the active variant —
content_gate/CONTENT_GATE_CERTIFIED.marker pins the code sha1, so any edit
invalidates certification. Run selftest under the SAME LANDSCAPE_VARIANT you
will apply under (it is cheap; the marker is variant-scoped).
"""
from __future__ import annotations

import os
import sys
import json
import glob
import hashlib
import argparse
import numpy as np
import pandas as pd

# concurrent-lane discipline: uncapped BLAS across lanes segfaults (rc=139)
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import config  # noqa: E402

CLASSES = ("landscape_scene", "portrait_group", "indoor",
           "document_artwork", "screenshot_render")
LANDSCAPE_CLASS = "landscape_scene"
EXCLUDING_CLASSES = tuple(c for c in CLASSES if c != LANDSCAPE_CLASS)
PRECISION_BAR = 0.98          # per-class exclusion precision (pre-registered)
# Exclusion-burden decision rule (battery-shaped; every constant below was
# forced by a caught failure mode): exclude iff
#   p_class >= tau_class  AND  p_class >= BURDEN_ODDS * p_landscape
# TAU_FLOOR backstop: an uncalibratably-low tau (separable held-out data
# certifies tau ~0.03) must never ship — majority posterior minimum.
# BURDEN_ODDS vs the LANDSCAPE class specifically (not an absolute bar):
# ratio form is robust to posterior sharpness — a landscape<->class coin-flip
# row has odds ~1 regardless of temperature, while an absolute 0.8 floor
# either swallows ambiguity (sharp fits) or kills recall (soft fits).
# LR_C soft: sharp fits (C=1.0) saturate borderline posteriors to ~1, turning
# ambiguity into confident exclusion that even the odds rule cannot see.
TAU_FLOOR = 0.5
BURDEN_ODDS = 4.0
LR_C = 0.1
MIN_HELDOUT_SUPPORT = 20      # PER HALF (tune AND certify) — below on either
                              # half the class is DISABLED, never fired
CERTIFY_FRAC = 0.5            # held-out cells hash-split: tune vs certify
CP_ALPHA = 0.05               # one-sided Clopper-Pearson LCB level (95%)
MIN_CURATED_EXCLUDING = 25    # curated rows per excluding class (hard floor)
MIN_CURATED_LANDSCAPE = 150   # curated landscape rows (the precision denominator)
HELDOUT_FRAC = 0.30
SPLIT_CELL_M = 1000.0         # location-block split cell (LV95 metres)
SEED = 0
DISCARD_LABEL = "discard"     # curation sheet: unusable tile, dropped


def log(m):
    print(f"[gate] {m}", flush=True)


def _code_sha1():
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha1(f.read()).hexdigest()


def _file_sha1(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


# Layer-A patch-token sidecars share the pt dir with the embedding shards
# (v2_reconcile glob-pollution class — 5th site); never ingest them as shards.
PT_SIDECAR_SUFFIXES = (".patch16x256.pt", ".patchfull256.pt")


def _pt_shard_files(pt_dir):
    return sorted(f for f in glob.glob(os.path.join(pt_dir, "*.pt"))
                  if not f.endswith(PT_SIDECAR_SUFFIXES))


def _content_fingerprint(path, max_full=64 << 20, n_blocks=16, block=1 << 20):
    """Content-based file fingerprint: full sha1 for files <= max_full, else
    size + sha1 over n_blocks evenly-spaced 1-MB blocks (first + last always
    included). Deterministic, content-derived — a regenerated file with the
    same shape but different bytes gets a different fingerprint (mtime-free)."""
    size = os.path.getsize(path)
    h = hashlib.sha1(f"size:{size}|".encode())
    with open(path, "rb") as f:
        if size <= max_full:
            for blk in iter(lambda: f.read(block), b""):
                h.update(blk)
        else:
            span = max(size - block, 1)
            offs = sorted({0, size - block,
                           *(i * span // (n_blocks - 1)
                             for i in range(n_blocks))})
            for off in offs:
                f.seek(off)
                h.update(f.read(block))
    return h.hexdigest()


def _emb_fingerprint(P):
    """Fingerprint of the embedding input actually consumed (D16 pattern:
    fingerprint every input that affects the output). Memmap path: content
    fingerprint of the memmap + full sha1 of the shape json. Fallback:
    pt-set fingerprint (basename + size per shard, sidecars excluded)."""
    if os.path.exists(P.emb_mmap) and os.path.exists(P.emb_shape):
        return ("mmap:" + _content_fingerprint(P.emb_mmap)
                + ":" + _file_sha1(P.emb_shape))
    h = hashlib.sha1()
    for f in _pt_shard_files(P.pt_dir):
        h.update(f"{os.path.basename(f)}|{os.path.getsize(f)}|".encode())
    return "ptset:" + h.hexdigest()


def _manifest_fingerprint(P):
    return _content_fingerprint(P.manifest)


def _check_fingerprint(kind, recorded, current, stage):
    if recorded != current:
        raise SystemExit(
            f"[gate] {kind} fingerprint mismatch at {stage}: model was fit "
            f"against {recorded[:20]}… but the current input is "
            f"{current[:20]}… — the {kind} was regenerated/replaced since "
            f"fit; re-run fit --force (labels re-bind to rows via the "
            f"manifest, so a foreign input silently re-attaches every human "
            f"label)")


def _cp_lcb(successes, n, alpha=CP_ALPHA):
    """One-sided Clopper-Pearson lower confidence bound for a binomial
    proportion (exact; scipy.stats.beta — an sklearn dependency)."""
    if n <= 0:
        return 0.0
    if successes <= 0:
        return 0.0
    from scipy.stats import beta
    return float(beta.ppf(alpha, successes, n - successes + 1))


# ------------------------------ paths --------------------------------------- #
class GatePaths:
    """Every gate artifact for one corpus. Real runs resolve from config
    (variant-scoped OUTPUT_DIR); the battery builds a scratch instance —
    stage functions take a GatePaths so the selftest never touches real data."""

    def __init__(self, out_dir, manifest, emb_mmap, emb_shape, pt_dir):
        self.out_dir = out_dir
        self.manifest = manifest
        self.emb_mmap = emb_mmap
        self.emb_shape = emb_shape
        self.pt_dir = pt_dir
        self.gate_dir = os.path.join(out_dir, "content_gate")
        self.probe_dir = os.path.join(self.gate_dir, "probes")
        self.montage_dir = os.path.join(self.gate_dir, "montages")
        self.seed_gids = os.path.join(self.probe_dir, "seed_gids.json")
        self.curation_sheet = os.path.join(self.probe_dir, "curation_sheet.csv")
        self.model_npz = os.path.join(self.gate_dir, "gate_model.npz")
        self.thresholds_json = os.path.join(self.gate_dir, "gate_thresholds.json")
        self.report_md = os.path.join(self.gate_dir, "calibration_report.md")
        self.gate_parquet = os.path.join(self.gate_dir, "content_gate.parquet")
        self.apply_summary = os.path.join(self.gate_dir, "apply_summary.json")
        self.cert_marker = os.path.join(self.gate_dir,
                                        "CONTENT_GATE_CERTIFIED.marker")

    def candidates(self, name):
        return os.path.join(self.probe_dir, f"candidates_{name}.parquet")

    def ensure_dirs(self):
        for d in (self.gate_dir, self.probe_dir, self.montage_dir):
            os.makedirs(d, exist_ok=True)


def paths_from_config():
    return GatePaths(config.OUTPUT_DIR, config.manifest_path(),
                     config.normed_embeddings_path(),
                     config.normed_embeddings_shape_path(), config.PT_DIR)


# ------------------------------ data access --------------------------------- #
def _open_mmap(P):
    if not (os.path.exists(P.emb_mmap) and os.path.exists(P.emb_shape)):
        return None
    meta = json.load(open(P.emb_shape))
    return np.memmap(P.emb_mmap, dtype=meta.get("dtype", "float16"),
                     mode="r", shape=tuple(meta["shape"]))


def _emb_rows(P, gids):
    """float32 rows for `gids` (given order). Memmap preferred; .pt-shard
    fallback L2-normalizes on read to match the s02 contract exactly."""
    gids = np.asarray(gids, np.int64)
    mm = _open_mmap(P)
    if mm is not None:
        order = np.argsort(gids)
        rows = np.asarray(mm[gids[order]], np.float32)
        inv = np.empty_like(order)
        inv[order] = np.arange(len(order))
        return rows[inv]
    log(f"memmap missing — falling back to .pt shards in {P.pt_dir} "
        f"(slow; run s02 for the memmap path)")
    import torch  # only the fallback needs it
    pt_files = _pt_shard_files(P.pt_dir)  # patch-token sidecars excluded
    if not pt_files:
        raise SystemExit(f"[gate] no embeddings: neither {P.emb_mmap} nor any "
                         f".pt shard in {P.pt_dir} — run the extractor/s02 first")
    want = np.unique(gids)
    found = {}
    offset = 0
    for f in pt_files:
        d = torch.load(f, map_location="cpu", weights_only=False)
        emb = d["embeddings"]
        n = int(emb.shape[0])
        sel = want[(want >= offset) & (want < offset + n)]
        if sel.size:
            rows = emb[torch.as_tensor(sel - offset)].float().numpy()
            rows /= np.maximum(
                np.linalg.norm(rows, axis=1, keepdims=True), 1e-12)
            for g, r in zip(sel, rows):
                found[int(g)] = r
        offset += n
        if len(found) == want.size:
            break
    missing = [int(g) for g in want if int(g) not in found]
    if missing:
        raise SystemExit(f"[gate] {len(missing)} gids beyond the .pt shard "
                         f"total ({offset:,} rows) — e.g. {missing[:5]}; "
                         f"manifest and shard set disagree")
    return np.stack([found[int(g)] for g in gids])


def _manifest_schema(P):
    import pyarrow.parquet as pq
    return pq.read_schema(P.manifest).names


def _row_key_col(P, override=None):
    names = _manifest_schema(P)
    if override:
        if override not in names:
            raise SystemExit(f"[gate] --row-key {override!r} not in manifest "
                             f"columns {names}")
        return override
    for c in ("image_uid", "row_key"):
        if c in names:
            return c
    raise SystemExit(f"[gate] no image_uid/row_key column in {P.manifest} "
                     f"(columns: {names}) — a v1 manifest has no globally-"
                     f"unique string key; pass --row-key explicitly")


def _source_col(P):
    names = _manifest_schema(P)
    for c in ("source", "source_dataset"):
        if c in names:
            return c
    raise SystemExit(f"[gate] no source/source_dataset column in {P.manifest} "
                     f"— probe stratification requires one")


def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


# ------------------------------ split --------------------------------------- #
def _split_cells(P, gids, row_keys):
    """Per-gid split-cell ids for the location-block held-out split (nearby
    near-duplicate frames must never straddle train/held-out — the leakage
    class fixed in AUDIT_2026-07-06). Basis per availability: LV95 1 km cell >
    lat/lon 0.01 deg cell > row_key (each basis choice is logged, not silent)."""
    names = _manifest_schema(P)
    cells = np.array([f"k|{rk}" for rk in row_keys], dtype=object)
    basis = "row_key"
    if "lv95_easting" in names and "lv95_northing" in names:
        m = pd.read_parquet(P.manifest,
                            columns=["lv95_easting", "lv95_northing"])
        E = m.lv95_easting.to_numpy(np.float64)[gids]
        N = m.lv95_northing.to_numpy(np.float64)[gids]
        ok = np.isfinite(E) & np.isfinite(N)
        for i in np.flatnonzero(ok):
            cells[i] = (f"e{int(E[i] // SPLIT_CELL_M)}"
                        f"n{int(N[i] // SPLIT_CELL_M)}")
        basis = f"lv95 ({int(ok.sum())}/{len(gids)} rows)"
    elif "lat" in names and "lon" in names:
        m = pd.read_parquet(P.manifest, columns=["lat", "lon"])
        la = m.lat.to_numpy(np.float64)[gids]
        lo = m.lon.to_numpy(np.float64)[gids]
        ok = np.isfinite(la) & np.isfinite(lo)
        for i in np.flatnonzero(ok):
            cells[i] = f"a{int(la[i] * 100)}o{int(lo[i] * 100)}"
        basis = f"lat/lon ({int(ok.sum())}/{len(gids)} rows)"
    log(f"split cells: basis {basis}")
    return cells


def _heldout_mask(cells):
    h = np.array([int(hashlib.sha1(f"{c}|{SEED}".encode()).hexdigest(), 16)
                  % 1000 for c in cells])
    return h < int(HELDOUT_FRAC * 1000)


def _certify_mask(cells):
    """Second, independent cell-level hash: splits the HELD-OUT cells into a
    tune half and a certify half (meaningful only where heldout is True).
    Cell-level so near-duplicate frames never straddle tune/certify either."""
    h = np.array([int(hashlib.sha1(
        f"{c}|certify|{SEED}".encode()).hexdigest(), 16) % 1000
        for c in cells])
    return h < int(CERTIFY_FRAC * 1000)


# ------------------------------ build-probes -------------------------------- #
SEED_SCAFFOLD = {
    "_instructions": (
        "OPTIONAL cosine-prototype mining seeds. For each class list a few "
        "montage-VERIFIED global indices of that class; build-probes then "
        "mines the corpus for the nearest candidates (rare classes — "
        "portrait/indoor/document/screenshot — are near-absent in a street "
        "corpus, so random sampling alone will not surface them). Leave a "
        "class empty to skip mining for it. Seeds are provenance: record "
        "where each came from in the prereg yaml."),
}
SEED_SCAFFOLD.update({c: [] for c in CLASSES})


def _montage(gids, path, img_dir, cols=8, thumb=160):
    from PIL import Image, ImageDraw
    tiles = []
    for gid in gids:
        jp = os.path.join(img_dir, f"{int(gid)}.jpg")
        if not os.path.exists(jp):
            continue
        try:
            im = Image.open(jp).convert("RGB").resize((thumb, thumb))
        except Exception:
            continue
        d = ImageDraw.Draw(im)
        d.rectangle([0, thumb - 14, thumb, thumb], fill=(0, 0, 0))
        d.text((2, thumb - 13), f"g{int(gid)}", fill=(255, 255, 0))
        tiles.append(im)
    if not tiles:
        return 0
    from PIL import Image as I
    rows = (len(tiles) + cols - 1) // cols
    grid = I.new("RGB", (cols * thumb, rows * thumb), (24, 24, 24))
    for i, t in enumerate(tiles):
        grid.paste(t, ((i % cols) * thumb, (i // cols) * thumb))
    grid.save(path)
    return len(tiles)


def _mine_prototype(P, seeds, src_arr, top_m, chunk):
    """Global + per-source top candidates by cosine to the seed prototype.
    Scores the FULL corpus in one chunked pass (N f32 scores in RAM — no
    all-pairs anything)."""
    mm = _open_mmap(P)
    if mm is None:
        raise SystemExit(f"[gate] prototype mining needs the normed memmap "
                         f"({P.emb_mmap}) — run s02 first")
    proto = _emb_rows(P, np.asarray(seeds, np.int64)).mean(axis=0)
    proto /= max(np.linalg.norm(proto), 1e-12)
    n = mm.shape[0]
    scores = np.empty(n, np.float32)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        scores[s:e] = np.asarray(mm[s:e], np.float32) @ proto
    scores[np.asarray(seeds, np.int64)] = -np.inf   # never re-surface seeds
    take = set()
    top = np.argpartition(-scores, min(top_m, n - 1))[:top_m]
    take.update(int(g) for g in top)
    per_src = max(20, top_m // 10)
    for src in pd.unique(src_arr):
        idx = np.flatnonzero(src_arr == src)
        if idx.size == 0:
            continue
        k = min(per_src, idx.size)
        take.update(int(g) for g in idx[np.argpartition(-scores[idx], k - 1)[:k]])
    gids = np.array(sorted(take, key=lambda g: -scores[g]), np.int64)
    return gids, scores[gids]


def cmd_build_probes(a, P):
    P.ensure_dirs()
    if not os.path.exists(P.seed_gids):
        json.dump(SEED_SCAFFOLD, open(P.seed_gids, "w"), indent=2)
        log(f"scaffolded {P.seed_gids} (optional seeds; see _instructions)")
    key_col = _row_key_col(P, a.row_key)
    src_col = _source_col(P)
    man = pd.read_parquet(P.manifest, columns=[key_col, src_col])
    keys = man[key_col].to_numpy()
    src_arr = man[src_col].fillna("unknown").astype(str).to_numpy()
    rng = np.random.default_rng(SEED)

    def _write_candidates(name, gids, scores, hint):
        df = pd.DataFrame({
            "rank": np.arange(len(gids)),
            "global_index": np.asarray(gids, np.int64),
            "row_key": keys[np.asarray(gids, np.int64)],
            "source": src_arr[np.asarray(gids, np.int64)],
            "score": np.asarray(scores, np.float32),
            "class_hint": hint})
        tmp = P.candidates(name) + ".tmp"
        df.to_parquet(tmp, index=False)
        os.replace(tmp, P.candidates(name))
        comp = df.source.value_counts().to_dict()
        log(f"candidates_{name}: {len(df)} rows -> "
            f"{P.candidates(name)} | by source {comp}")
        return df

    made = []
    # (1) per-source random pool: base rates + landscape positives
    if os.path.exists(P.candidates("random")):
        log("candidates_random exists — skip (checkpoint)")
        made.append(pd.read_parquet(P.candidates("random")))
    else:
        gids = []
        for src in pd.unique(src_arr):
            idx = np.flatnonzero(src_arr == src)
            gids.extend(rng.choice(idx, min(a.per_source, idx.size),
                                   replace=False))
        gids = np.array(sorted(set(int(g) for g in gids)), np.int64)
        made.append(_write_candidates("random", gids,
                                      np.zeros(len(gids)), "unlabeled"))
    # (2) prototype mining per seeded class
    seeds_cfg = json.load(open(P.seed_gids))
    for cls in CLASSES:
        seeds = seeds_cfg.get(cls, [])
        if not seeds:
            log(f"mining[{cls}]: no seeds in seed_gids.json — skipped")
            continue
        if os.path.exists(P.candidates(cls)):
            log(f"candidates_{cls} exists — skip (checkpoint)")
            made.append(pd.read_parquet(P.candidates(cls)))
            continue
        gids, scores = _mine_prototype(P, seeds, src_arr, a.mine_top, a.chunk)
        made.append(_write_candidates(cls, gids, scores, cls))
    # (3) curation sheet: union of candidates; existing HUMAN labels preserved
    cand = pd.concat(made, ignore_index=True).drop_duplicates("global_index")
    sheet = cand[["global_index", "row_key", "source",
                  "class_hint", "score"]].copy()
    sheet["label"] = ""
    if os.path.exists(P.curation_sheet):
        old = pd.read_csv(P.curation_sheet, dtype={"label": str},
                          keep_default_na=False)
        n_lab = int((old.label.astype(str).str.strip() != "").sum())
        sheet = pd.concat([old, sheet[~sheet.global_index.isin(
            set(old.global_index))]], ignore_index=True)
        log(f"curation sheet merged: {n_lab} existing labels preserved")
    tmp = P.curation_sheet + ".tmp"
    sheet.to_csv(tmp, index=False)
    os.replace(tmp, P.curation_sheet)
    log(f"curation sheet: {len(sheet)} rows -> {P.curation_sheet}")
    # (4) montages for HUMAN review (tiles captioned g<gid>)
    if a.skip_montages:
        log("montages skipped (--skip-montages) — populate the jpg cache and "
            "re-run to render them")
        return
    img_dir = a.img_dir or os.path.join(P.gate_dir, "probe_images")
    n_tiles = 0
    for name in ["random"] + list(CLASSES):
        cp = P.candidates(name)
        if not os.path.exists(cp):
            continue
        gids = pd.read_parquet(cp).global_index.to_numpy(np.int64)
        for page in range((len(gids) + 63) // 64):
            out = os.path.join(P.montage_dir, f"{name}_p{page:02d}.png")
            if os.path.exists(out):
                n_tiles += 1  # page done earlier counts as rendered
                continue
            n_tiles += _montage(gids[page * 64:(page + 1) * 64], out, img_dir)
    if n_tiles == 0:
        raise SystemExit(
            f"[gate] no montage tiles rendered — {img_dir} has no "
            f"<global_index>.jpg for any candidate. Candidate lists + "
            f"curation sheet ARE written (resumable): extract the candidate "
            f"jpgs into that dir (tar resolver: embedding_file -> tar + "
            f"sample_key, NEVER positional image_id), then re-run "
            f"build-probes to render montages.")
    log(f"montages -> {P.montage_dir} ({n_tiles} tiles). HUMAN GATE: review "
        f"them, fill the `label` column in {P.curation_sheet} "
        f"(values: {', '.join(CLASSES)}, or '{DISCARD_LABEL}'), then run fit.")


# ------------------------------ fit ----------------------------------------- #
def _load_curated(path):
    if not os.path.exists(path):
        raise SystemExit(
            f"[gate] curation sheet {path} missing — run build-probes, "
            f"complete the HUMAN montage review, fill the label column, "
            f"then re-run fit. Curation is human; the tool never self-labels.")
    df = pd.read_csv(path, dtype={"label": str}, keep_default_na=False)
    for c in ("global_index", "label"):
        if c not in df.columns:
            raise SystemExit(f"[gate] {path} lacks column {c!r}")
    df["label"] = df.label.astype(str).str.strip()
    df = df[df.label != ""]
    df = df[df.label != DISCARD_LABEL]
    bad = sorted(set(df.label) - set(CLASSES))
    if bad:
        raise SystemExit(f"[gate] unknown labels in {path}: {bad} "
                         f"(allowed: {CLASSES} + '{DISCARD_LABEL}')")
    conf = df.groupby("global_index").label.nunique()
    if (conf > 1).any():
        raise SystemExit(f"[gate] conflicting labels for gids "
                         f"{conf[conf > 1].index.tolist()[:10]} — resolve in "
                         f"the sheet")
    df = df.drop_duplicates("global_index")
    counts = df.label.value_counts().to_dict()
    log(f"curated labels: {len(df)} rows | {counts}")
    if counts.get(LANDSCAPE_CLASS, 0) < MIN_CURATED_LANDSCAPE:
        raise SystemExit(f"[gate] {LANDSCAPE_CLASS} has "
                         f"{counts.get(LANDSCAPE_CLASS, 0)} curated rows "
                         f"(< {MIN_CURATED_LANDSCAPE}) — the precision "
                         f"denominator needs more verified landscape rows")
    thin = [c for c in EXCLUDING_CLASSES
            if counts.get(c, 0) < MIN_CURATED_EXCLUDING]
    if thin:
        raise SystemExit(f"[gate] classes below the {MIN_CURATED_EXCLUDING}-"
                         f"row curation floor: {thin} — mine + label more "
                         f"(seed_gids.json prototype mining)")
    return df


def cmd_fit(a, P, row_keys_override=None):
    P.ensure_dirs()
    cur_path = a.curated or P.curation_sheet
    df = _load_curated(cur_path)
    cur_sha = _file_sha1(cur_path)
    if os.path.exists(P.model_npz) and not a.force:
        d = np.load(P.model_npz, allow_pickle=False)
        if str(d["curated_sha1"]) == cur_sha:
            log(f"model exists for this curated set — skip (checkpoint); "
                f"heldout_acc {float(d['heldout_acc']):.4f}")
            return
        raise SystemExit(f"[gate] {P.model_npz} was trained on a DIFFERENT "
                         f"curated set (sha {str(d['curated_sha1'])[:12]} != "
                         f"{cur_sha[:12]}) — pass --force to retrain "
                         f"(downstream thresholds/parquet become stale)")
    gids = df.global_index.to_numpy(np.int64)
    y = np.array([CLASSES.index(l) for l in df.label], np.int64)
    if row_keys_override is not None:
        rks = row_keys_override
    else:
        key_col = _row_key_col(P, getattr(a, "row_key", None))
        rks = pd.read_parquet(P.manifest, columns=[key_col])[key_col] \
            .to_numpy()[gids]
    # IDENTITY RE-VALIDATION: the sheet's labels are bound to global_index at
    # curation time; if the sheet also carries row_key (build-probes always
    # writes it), every labeled gid must still resolve to the SAME key in the
    # CURRENT manifest — a rebuilt/reordered manifest would otherwise silently
    # re-attach every human label to a different image.
    if "row_key" in df.columns:
        srk = df.row_key.astype(str).str.strip().to_numpy()
        cur = pd.Series(np.asarray(rks)).astype(str).to_numpy()
        checkable = srk != ""
        bad = np.flatnonzero(checkable & (srk != cur))
        if bad.size:
            ex = [(int(gids[i]), srk[i], cur[i]) for i in bad[:5]]
            raise SystemExit(
                f"[gate] curated-label identity violation: {bad.size} labeled "
                f"rows whose sheet row_key != current-manifest key at the same "
                f"global_index (gid, sheet, manifest): {ex} — the manifest was "
                f"rebuilt/reordered since curation; re-run build-probes + "
                f"curation against the current manifest (labels must NEVER "
                f"re-bind positionally)")
        log(f"row_key identity check: {int(checkable.sum())}/{len(df)} "
            f"labeled rows verified against the current manifest")
    cells = _split_cells(P, gids, rks)
    held = _heldout_mask(cells)
    cert = _certify_mask(cells)
    for ci, cls in enumerate(CLASSES):
        n_tr = int(((y == ci) & ~held).sum())
        n_tu = int(((y == ci) & held & ~cert).sum())
        n_ce = int(((y == ci) & held & cert).sum())
        log(f"  {cls}: train {n_tr}, heldout {n_tu + n_ce} "
            f"(tune {n_tu} / certify {n_ce})")
        if n_tr == 0 or (n_tu + n_ce) == 0:
            raise SystemExit(f"[gate] class {cls} empty on one side of the "
                             f"location-block split — label more rows in "
                             f"more places")
    X = _emb_rows(P, gids)
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(C=LR_C, max_iter=5000, class_weight="balanced")
    clf.fit(X[~held], y[~held])
    # softmax rows in CLASSES order regardless of clf.classes_ ordering
    order = np.argsort(clf.classes_)
    assert (clf.classes_[order] == np.arange(len(CLASSES))).all()
    W = clf.coef_[order].astype(np.float32)
    b = clf.intercept_[order].astype(np.float32)
    pred_tr = _softmax(X[~held] @ W.T + b).argmax(axis=1)
    pred_he = _softmax(X[held] @ W.T + b).argmax(axis=1)
    acc_tr = float((pred_tr == y[~held]).mean())
    acc_he = float((pred_he == y[held]).mean())
    conf = np.zeros((len(CLASSES), len(CLASSES)), np.int64)
    for t, p in zip(y[held], pred_he):
        conf[t, p] += 1
    log(f"fit: n={len(y)} (heldout {int(held.sum())}) | acc train "
        f"{acc_tr:.4f}, heldout {acc_he:.4f}")
    log(f"heldout confusion (rows=true, cols=pred, order {CLASSES}):\n{conf}")
    tmp = P.model_npz + ".tmp.npz"
    np.savez(tmp, W=W, b=b, classes=np.array(CLASSES), dim=np.int64(X.shape[1]),
             gids=gids, y=y, heldout=held, certify=cert, curated_sha1=cur_sha,
             emb_fingerprint=_emb_fingerprint(P),
             manifest_fingerprint=_manifest_fingerprint(P),
             train_acc=np.float32(acc_tr), heldout_acc=np.float32(acc_he),
             heldout_confusion=conf, code_sha1=_code_sha1())
    os.replace(tmp, P.model_npz)
    log(f"wrote {P.model_npz}")


# ------------------------------ calibrate ----------------------------------- #
def _calibrate_class(p_tu, pl_tu, pos_tu, p_ce, pl_ce, pos_ce, bar,
                     floor=TAU_FLOOR, odds=BURDEN_ODDS):
    """Tune/certify calibration of the DEPLOYED rule
    (p >= tau AND p >= odds * p_landscape). Calibrating any other rule than
    the deployed one would certify a precision apply never delivers.

    TUNE half: lowest distinct tau >= floor whose tune-half precision meets
    the bar (max recall under the pre-registered precision bar; distinct-value
    sweep, ties handled exactly; zero-flag candidates never qualify).
    CERTIFY half (DISJOINT, cell-hash split): the certified precision/recall
    — the only numbers a downstream consumer may quote — are measured at that
    frozen tau on the certify half ONLY, with a Clopper-Pearson LCB. The tune
    half is never reused for certification (winner's-curse guard).
    Returns (chosen|None, tune_table_rows); chosen carries tune_* and
    certify_* fields; `precision`/`recall` ARE the certify-half numbers."""
    burden_tu = p_tu >= odds * pl_tu
    burden_ce = p_ce >= odds * pl_ce
    n_pos_tu = max(int(pos_tu.sum()), 1)
    cand = np.unique(np.concatenate([p_tu[p_tu >= floor], [floor]]))[::-1]
    chosen, table = None, []
    for t in cand:
        pred = (p_tu >= t) & burden_tu
        tp = int((pred & pos_tu).sum())
        fp = int((pred & ~pos_tu).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / n_pos_tu
        table.append((float(t), prec, rec, tp + fp))
        if tp + fp > 0 and prec >= bar:
            chosen = {"tau": float(t), "tune_precision": prec,
                      "tune_recall": rec, "tune_n_flagged": tp + fp}
    if chosen is None:
        return None, table
    pred = (p_ce >= chosen["tau"]) & burden_ce
    tp = int((pred & pos_ce).sum())
    fp = int((pred & ~pos_ce).sum())
    n_flag = tp + fp
    chosen.update(
        certify_tp=tp, certify_fp=fp, certify_n_flagged=n_flag,
        certify_precision=(tp / n_flag) if n_flag else None,
        certify_recall=tp / max(int(pos_ce.sum()), 1),
        certify_precision_lcb95=_cp_lcb(tp, n_flag))
    # the headline numbers are the CERTIFY-half measurements, never tune
    chosen["precision"] = chosen["certify_precision"]
    chosen["recall"] = chosen["certify_recall"]
    chosen["n_flagged"] = n_flag
    return chosen, table


def cmd_calibrate(a, P):
    if not os.path.exists(P.model_npz):
        raise SystemExit(f"[gate] {P.model_npz} missing — run fit first")
    model_sha = _file_sha1(P.model_npz)
    if os.path.exists(P.thresholds_json) and not a.force:
        thr = json.load(open(P.thresholds_json))
        if thr.get("model_sha1") == model_sha:
            log("thresholds exist for this model — skip (checkpoint)")
            return
        raise SystemExit(f"[gate] {P.thresholds_json} was calibrated on a "
                         f"different model — pass --force to recalibrate")
    d = np.load(P.model_npz, allow_pickle=False)
    if "certify" not in d or "emb_fingerprint" not in d:
        raise SystemExit(f"[gate] {P.model_npz} predates the tune/certify + "
                         f"fingerprint contract — re-run fit --force")
    _check_fingerprint("embedding", str(d["emb_fingerprint"]),
                       _emb_fingerprint(P), "calibrate")
    W, b = d["W"], d["b"]
    held = d["heldout"]
    cert = d["certify"][held]
    gids, y = d["gids"][held], d["y"][held]
    X = _emb_rows(P, gids)
    probs = _softmax(X @ W.T + b)
    p_land = probs[:, CLASSES.index(LANDSCAPE_CLASS)]
    tu, ce = ~cert, cert
    n_tu, n_ce = int(tu.sum()), int(ce.sum())
    land_i = CLASSES.index(LANDSCAPE_CLASS)
    for half, nm in ((tu, "tune"), (ce, "certify")):
        n_land = int((y[half] == land_i).sum())
        if n_land < MIN_HELDOUT_SUPPORT:
            raise SystemExit(
                f"[gate] only {n_land} curated {LANDSCAPE_CLASS} rows on the "
                f"{nm} half (< {MIN_HELDOUT_SUPPORT}) — the precision "
                f"denominator is unpowered for EVERY class; label more "
                f"landscape rows in more places")
    out = {"precision_bar": PRECISION_BAR,
           "tau_floor": TAU_FLOOR,
           "burden_odds": BURDEN_ODDS,
           "min_heldout_support": MIN_HELDOUT_SUPPORT,
           "landscape_class": LANDSCAPE_CLASS,
           "n_heldout": int(held.sum()),
           "split": "cell-hash tune/certify (disjoint; tau tuned on the "
                    "tune half, certified numbers measured on the certify "
                    "half only)",
           "certify_frac": CERTIFY_FRAC,
           "n_tune": n_tu,
           "n_certify": n_ce,
           "model_sha1": model_sha,
           "curated_sha1": str(d["curated_sha1"]),
           "emb_fingerprint": str(d["emb_fingerprint"]),
           "code_sha1": _code_sha1(),
           "classes": {}}
    lines = ["# Content-gate calibration report", "",
             f"Held-out rows: {int(held.sum())} (location-block split, "
             f"frac {HELDOUT_FRAC}, cell {SPLIT_CELL_M:.0f} m), cell-hash "
             f"split into tune {n_tu} / certify {n_ce} | "
             f"precision bar {PRECISION_BAR} | rule: p >= tau AND "
             f"p >= {BURDEN_ODDS:g} * p_landscape, tau floor {TAU_FLOOR} | "
             f"model `{model_sha[:12]}`", "",
             "tau is chosen on the TUNE half; the certified precision/recall "
             "(and their Clopper-Pearson 95% LCB) are measured ONLY on the "
             "disjoint CERTIFY half — the sweep tables below are tune-half "
             "diagnostics, not certificates.", "",
             "NOTE: precision is measured on the curated held-out mix, not "
             "the deployment class prior — the prereg's sensitivity cuts "
             "bracket this.", ""]
    for cls in EXCLUDING_CLASSES:
        ci = CLASSES.index(cls)
        p = probs[:, ci]
        is_pos = y == ci
        sup_tu = int((is_pos & tu).sum())
        sup_ce = int((is_pos & ce).sum())
        supports = {"heldout_support": int(is_pos.sum()),
                    "tune_support": sup_tu, "certify_support": sup_ce}
        lines += [f"## {cls} (support tune {sup_tu} / certify {sup_ce})", ""]
        if sup_tu < MIN_HELDOUT_SUPPORT or sup_ce < MIN_HELDOUT_SUPPORT:
            out["classes"][cls] = dict(
                tau=None, disabled=True,
                reason=f"support tune {sup_tu} / certify {sup_ce} — below "
                       f"the per-half floor {MIN_HELDOUT_SUPPORT}",
                **supports)
            log(f"calibrate[{cls}]: DISABLED — support tune {sup_tu} / "
                f"certify {sup_ce} < per-half floor {MIN_HELDOUT_SUPPORT} "
                f"(never fires; label more rows)")
            lines += [f"**DISABLED** — support below the per-half "
                      f"{MIN_HELDOUT_SUPPORT}-row floor; this class never "
                      f"excludes.", ""]
            continue
        chosen, table = _calibrate_class(
            p[tu], p_land[tu], is_pos[tu],
            p[ce], p_land[ce], is_pos[ce], PRECISION_BAR)
        if chosen is None:
            out["classes"][cls] = dict(
                tau=None, disabled=True,
                reason=f"no tau reaches precision >= {PRECISION_BAR} on the "
                       f"tune half", **supports)
            log(f"calibrate[{cls}]: DISABLED — no threshold reaches "
                f"precision {PRECISION_BAR} on the tune half")
            lines += [f"**DISABLED** — no threshold reaches precision "
                      f">= {PRECISION_BAR} on the tune half.", ""]
            continue
        if (not chosen["certify_n_flagged"]
                or chosen["certify_precision"] < PRECISION_BAR):
            got = ("no rows flagged" if not chosen["certify_n_flagged"] else
                   f"precision {chosen['certify_precision']:.4f}")
            out["classes"][cls] = dict(
                chosen, tau=None, disabled=True,
                reason=f"tune-half tau {chosen['tau']:.4f} FAILED "
                       f"certification on the disjoint certify half ({got} "
                       f"< {PRECISION_BAR})", **supports)
            log(f"calibrate[{cls}]: DISABLED — tau {chosen['tau']:.4f} "
                f"passed the tune half but FAILED the certify half ({got})")
            lines += [f"**DISABLED** — tune-half tau {chosen['tau']:.4f} "
                      f"failed certification on the certify half ({got}).", ""]
            continue
        out["classes"][cls] = dict(chosen, disabled=False, **supports)
        log(f"calibrate[{cls}]: tau {chosen['tau']:.4f} (tune prec "
            f"{chosen['tune_precision']:.4f}) -> CERTIFIED precision "
            f"{chosen['certify_precision']:.4f} (LCB95 "
            f"{chosen['certify_precision_lcb95']:.4f}), recall "
            f"{chosen['certify_recall']:.4f}, flagged "
            f"{chosen['certify_n_flagged']}/{n_ce} certify rows")
        lines += ["Tune-half sweep (diagnostic):", "",
                  "| tau | precision | recall | n_flagged |",
                  "|-----|-----------|--------|-----------|"]
        step = max(1, len(table) // 20)
        shown = table[::step]
        if table[-1] not in shown:
            shown.append(table[-1])
        for t, prec, rec, nf in shown:
            mark = " **<- chosen**" if abs(t - chosen["tau"]) < 1e-12 else ""
            lines += [f"| {t:.4f} | {prec:.4f} | {rec:.4f} | {nf}{mark} |"]
        lines += ["", f"chosen tau **{chosen['tau']:.4f}** -> **CERTIFIED "
                  f"(certify half)** precision "
                  f"{chosen['certify_precision']:.4f} (95% LCB "
                  f"{chosen['certify_precision_lcb95']:.4f}, "
                  f"tp {chosen['certify_tp']} / fp {chosen['certify_fp']}), "
                  f"recall {chosen['certify_recall']:.4f}",
                  ""]
    enabled = [c for c, v in out["classes"].items() if not v["disabled"]]
    if not enabled:
        raise SystemExit("[gate] EVERY excluding class is disabled — the gate "
                         "would be a no-op; label more probe rows before "
                         "shipping thresholds")
    tmp = P.thresholds_json + ".tmp"
    json.dump(out, open(tmp, "w"), indent=2)
    os.replace(tmp, P.thresholds_json)
    lines += [f"Enabled excluding classes: {enabled}", ""]
    tmp_md = P.report_md + ".tmp"
    with open(tmp_md, "w") as f:
        f.write("\n".join(lines))
    os.replace(tmp_md, P.report_md)
    log(f"wrote {P.thresholds_json} + {P.report_md} (enabled: {enabled})")


# ------------------------------ apply --------------------------------------- #
def _require_certified(P):
    if not os.path.exists(P.cert_marker):
        raise SystemExit(
            f"[gate] {P.cert_marker} missing — `apply` renders the corpus-"
            f"membership VERDICT and refuses until the synthetic known-answer "
            f"battery has certified this code under this variant. Run:\n"
            f"  LANDSCAPE_VARIANT={config.VARIANT} python "
            f"{os.path.basename(__file__)} selftest")
    m = json.load(open(P.cert_marker))
    if m.get("code_sha1") != _code_sha1():
        raise SystemExit(f"[gate] code changed since certification "
                         f"({str(m.get('code_sha1'))[:12]} != "
                         f"{_code_sha1()[:12]}) — re-run selftest")
    if not m.get("battery_pass"):
        raise SystemExit("[gate] certification marker records a FAILED "
                         "battery — fix and re-run selftest")


def cmd_apply(a, P, battery=False):
    import pyarrow as pa
    import pyarrow.parquet as pq
    P.ensure_dirs()
    if not battery:
        _require_certified(P)
    if not os.path.exists(P.thresholds_json):
        raise SystemExit(f"[gate] {P.thresholds_json} missing — run calibrate")
    thr = json.load(open(P.thresholds_json))
    if not os.path.exists(P.model_npz):
        raise SystemExit(f"[gate] {P.model_npz} missing — run fit")
    if thr.get("model_sha1") != _file_sha1(P.model_npz):
        raise SystemExit("[gate] thresholds were calibrated on a DIFFERENT "
                         "model file — re-run calibrate")
    d = np.load(P.model_npz, allow_pickle=False)
    if "emb_fingerprint" not in d:
        raise SystemExit(f"[gate] {P.model_npz} predates the fingerprint "
                         f"contract — re-run fit --force")
    W, b = d["W"].astype(np.float32), d["b"].astype(np.float32)
    mm = _open_mmap(P)
    if mm is None:
        raise SystemExit(f"[gate] apply streams the normed memmap and "
                         f"{P.emb_mmap} is missing — run s02 first")
    n, dim = mm.shape
    if dim != int(d["dim"]):
        raise SystemExit(f"[gate] model dim {int(d['dim'])} != memmap dim "
                         f"{dim} — model from another generation/variant")
    key_col = _row_key_col(P, getattr(a, "row_key", None))
    man = pd.read_parquet(P.manifest, columns=[key_col])
    if len(man) != n:
        raise SystemExit(f"[gate] manifest rows {len(man):,} != memmap rows "
                         f"{n:,} — foreign-generation manifest")
    raw_keys = man[key_col]
    n_null = int(raw_keys.isna().sum())
    if n_null:
        raise SystemExit(
            f"[gate] {n_null:,} null {key_col} values in {P.manifest} — a "
            f"null key crashes the string cast mid-stream and breaks every "
            f"downstream join; fix the manifest (or pass a valid --row-key) "
            f"before apply")
    dup = raw_keys.duplicated()
    if dup.any():
        ex = raw_keys[dup].head(5).tolist()
        raise SystemExit(
            f"[gate] {int(dup.sum()):,} duplicate {key_col} values in "
            f"{P.manifest} (e.g. {ex}) — a non-unique row_key fans out every "
            f"downstream join silently; {key_col} must be globally unique "
            f"(the v2 image_uid contract)")
    keys = raw_keys.astype(str).to_numpy()
    emb_fp = _emb_fingerprint(P)
    _check_fingerprint("embedding", str(d["emb_fingerprint"]), emb_fp,
                       "apply")
    _check_fingerprint("manifest", str(d["manifest_fingerprint"]),
                       _manifest_fingerprint(P), "apply")
    model_sha = thr["model_sha1"]
    thr_sha = _file_sha1(P.thresholds_json)
    if os.path.exists(P.gate_parquet):
        have = pq.read_metadata(P.gate_parquet).num_rows
        pmeta = pq.read_schema(P.gate_parquet).metadata or {}
        stale = []
        if have != n:
            stale.append(f"rows {have:,} != corpus N {n:,}")
        for kk, want in ((b"gate_model_sha1", model_sha),
                         (b"gate_thresholds_sha1", thr_sha),
                         (b"gate_emb_fingerprint", emb_fp)):
            got = pmeta.get(kk, b"").decode()
            if got != want:
                stale.append(f"{kk.decode()} {got[:16] or '<absent>'}… != "
                             f"current {want[:16]}…")
        if not stale:
            log(f"{P.gate_parquet} complete ({have:,} rows; model/"
                f"thresholds/embedding keys match) — skip (checkpoint)")
            _ensure_apply_summary(P, thr, n, model_sha, battery)
            return "skipped"
        raise SystemExit(
            f"[gate] {P.gate_parquet} is STALE — {'; '.join(stale)} — it was "
            f"built from different inputs (refit/recalibration/regenerated "
            f"embeddings); delete it to rebuild. Serving it silently would "
            f"pin the analysis corpus to the OLD model's exclusions.")
    taus = {cls: v["tau"] for cls, v in thr["classes"].items()
            if not v.get("disabled")}
    log(f"apply: N={n:,}, dim={dim}, enabled taus "
        f"{ {k: round(v, 4) for k, v in taus.items()} }")
    land_idx = CLASSES.index(LANDSCAPE_CLASS)
    schema = pa.schema([("row_key", pa.string()),
                        ("landscape_score", pa.float32()),
                        ("gate_exclude", pa.bool_()),
                        ("gate_reason", pa.string())],
                       metadata={  # the resume/staleness key (finding: never
                           # skip on row count alone)
                           b"gate_model_sha1": model_sha.encode(),
                           b"gate_thresholds_sha1": thr_sha.encode(),
                           b"gate_emb_fingerprint": emb_fp.encode(),
                           b"gate_code_sha1": _code_sha1().encode()})
    tmp = P.gate_parquet + ".tmp"
    writer = pq.ParquetWriter(tmp, schema)
    n_excl = 0
    reason_counts = {c: 0 for c in taus}
    score_sum = 0.0
    for s in range(0, n, a.chunk):
        e = min(s + a.chunk, n)
        X = np.asarray(mm[s:e], np.float32)
        pr = _softmax(X @ W.T + b)
        ls = pr[:, land_idx].astype(np.float32)
        excl = np.zeros(e - s, bool)
        best_p = np.zeros(e - s, np.float32)
        reason_idx = np.full(e - s, -1, np.int64)
        for cls, tau in taus.items():
            ci = CLASSES.index(cls)
            m = (pr[:, ci] >= tau) & (pr[:, ci] >= BURDEN_ODDS * ls)
            better = m & (pr[:, ci] > best_p)
            reason_idx[better] = ci
            best_p[better] = pr[better, ci]
            excl |= m
        reasons = [CLASSES[i] if i >= 0 else None for i in reason_idx]
        for cls in taus:
            reason_counts[cls] += int(
                (reason_idx == CLASSES.index(cls)).sum())
        n_excl += int(excl.sum())
        score_sum += float(ls.sum())
        writer.write_table(pa.table(
            {"row_key": pa.array(keys[s:e], type=pa.string()),
             "landscape_score": pa.array(ls, type=pa.float32()),
             "gate_exclude": pa.array(excl, type=pa.bool_()),
             "gate_reason": pa.array(reasons, type=pa.string())},
            schema=schema))
        if (s // a.chunk) % 10 == 0:
            log(f"apply: {e:,}/{n:,} (excluded so far {n_excl:,})")
    writer.close()
    if pq.read_metadata(tmp).num_rows != n:
        raise SystemExit(f"[gate] wrote {pq.read_metadata(tmp).num_rows:,} "
                         f"rows != {n:,} — refusing to promote {tmp}")
    os.replace(tmp, P.gate_parquet)
    summary = {"n_rows": int(n), "n_excluded": int(n_excl),
               "excluded_frac": round(n_excl / n, 6),
               "reason_counts": reason_counts,
               "landscape_score_mean": round(score_sum / n, 6),
               "thresholds_model_sha1": model_sha,
               "thresholds_sha1": thr_sha,
               "emb_fingerprint": emb_fp,
               "code_sha1": _code_sha1(), "battery_mode": bool(battery)}
    _atomic_json(summary, P.apply_summary)
    log(f"wrote {P.gate_parquet}: {n:,} rows, excluded {n_excl:,} "
        f"({n_excl / n:.4%}) | reasons {reason_counts}")
    return "written"


def _atomic_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def _ensure_apply_summary(P, thr, n, model_sha, battery):
    """Self-heal the summary sidecar on the skip path: a crash between the
    parquet promote and the summary write must not leave the promoted
    parquet's sole exclusion record permanently absent/corrupt."""
    try:
        s = json.load(open(P.apply_summary))
        if (s.get("n_rows") == int(n)
                and s.get("thresholds_model_sha1") == model_sha):
            return
        why = "summary describes different inputs"
    except FileNotFoundError:
        why = "summary missing"
    except (json.JSONDecodeError, ValueError):
        why = "summary corrupt"
    log(f"apply_summary self-heal ({why}) — rebuilding from the parquet")
    df = pd.read_parquet(P.gate_parquet,
                         columns=["landscape_score", "gate_exclude",
                                  "gate_reason"])
    taus = {c: v["tau"] for c, v in thr["classes"].items()
            if not v.get("disabled")}
    rc = df.gate_reason.value_counts().to_dict()
    n_excl = int(df.gate_exclude.sum())
    _atomic_json(
        {"n_rows": int(n), "n_excluded": n_excl,
         "excluded_frac": round(n_excl / n, 6),
         "reason_counts": {c: int(rc.get(c, 0)) for c in taus},
         "landscape_score_mean":
             round(float(df.landscape_score.mean()), 6),
         "thresholds_model_sha1": model_sha,
         "thresholds_sha1": _file_sha1(P.thresholds_json),
         "emb_fingerprint": _emb_fingerprint(P),
         "code_sha1": _code_sha1(), "battery_mode": bool(battery),
         "self_healed": why}, P.apply_summary)


# ------------------------------ selftest ------------------------------------ #
def _synth_corpus(scratch, rng, dim=32, n_core=800, n_ambig=250,
                  noise=0.08, ambig_noise=0.12):
    """Separable class Gaussians on the sphere + planted AMBIGUOUS midpoints
    (landscape<->excluding) that the exclusion burden must leave IN."""
    means = rng.normal(size=(len(CLASSES), dim))
    means /= np.linalg.norm(means, axis=1, keepdims=True)
    rows, truth = [], []
    for ci in range(len(CLASSES)):
        x = means[ci] + rng.normal(scale=noise, size=(n_core, dim))
        rows.append(x)
        truth.extend([ci] * n_core)
    AMBIG = -1
    for j in range(n_ambig):
        ci = 1 + (j % len(EXCLUDING_CLASSES))
        mid = 0.5 * (means[0] + means[ci])
        rows.append(mid + rng.normal(scale=ambig_noise, size=(1, dim)))
        truth.append(AMBIG)
    X = np.concatenate(rows).astype(np.float32)
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    truth = np.array(truth, np.int64)
    perm = rng.permutation(len(truth))
    X, truth = X[perm], truth[perm]
    n = len(truth)
    out_dir = os.path.join(scratch, "outputs")
    os.makedirs(out_dir, exist_ok=True)
    mmap_p = os.path.join(out_dir, "embeddings_normed.mmap")
    mm = np.memmap(mmap_p, dtype=np.float16, mode="w+", shape=(n, dim))
    mm[:] = X.astype(np.float16)
    mm.flush()
    shape_p = os.path.join(out_dir, "embeddings_normed_shape.json")
    json.dump({"shape": [n, dim], "dtype": "float16"}, open(shape_p, "w"))
    man_p = os.path.join(out_dir, "manifest.parquet")
    pd.DataFrame({
        "image_uid": [f"syn{i:08d}" for i in range(n)],
        "source": [("mapillary_sequence", "flickr", "commons")[i % 3]
                   for i in range(n)],
        "lv95_easting": rng.uniform(config.MIN_EASTING, config.MAX_EASTING, n),
        "lv95_northing": rng.uniform(config.MIN_NORTHING,
                                     config.MAX_NORTHING, n),
    }).to_parquet(man_p, index=False)
    P = GatePaths(out_dir, man_p, mmap_p, shape_p,
                  os.path.join(scratch, "pt_unused"))
    P.ensure_dirs()
    return P, truth


def _expect_refusal(fn, needle, what):
    """Battery helper: fn MUST raise SystemExit whose message contains
    `needle` — a guard that fails to fire is a battery failure."""
    try:
        fn()
    except SystemExit as e:
        msg = str(e)
        assert needle in msg, \
            f"{what}: refused for the WRONG reason: {msg[:300]}"
        log(f"CHECK negative[{what}]: refused as designed")
        return
    raise AssertionError(f"{what}: expected refusal did not happen")


def cmd_selftest(a):
    import shutil
    import tempfile
    import pyarrow.parquet as pq
    rng = np.random.default_rng(SEED)
    scratch = a.scratch or tempfile.mkdtemp(prefix="content_gate_selftest_")
    # re-runnable with a reused --scratch: the battery owns scratch/outputs
    # and rebuilds it deterministically from SEED — stale artifacts from a
    # previous (possibly crashed/tampered) run must never checkpoint-skip
    shutil.rmtree(os.path.join(scratch, "outputs"), ignore_errors=True)
    shutil.rmtree(os.path.join(scratch, "pt_shards"), ignore_errors=True)
    log(f"selftest scratch: {scratch} (outputs wiped for a clean battery)")
    P, truth = _synth_corpus(scratch, rng)
    n = len(truth)
    man_keys = pd.read_parquet(
        P.manifest, columns=["image_uid"]).image_uid.to_numpy()
    # curated probe set from planted cores only (the human never sees truth
    # for ambiguous rows either — they are the deployment population);
    # row_key travels with each label (the identity-rebind guard's contract)
    rows = []
    for ci, cls in enumerate(CLASSES):
        pool = np.flatnonzero(truth == ci)
        k = 300 if cls == LANDSCAPE_CLASS else 240
        sel = rng.choice(pool, k, replace=False)
        rows.append(pd.DataFrame({"global_index": sel,
                                  "row_key": man_keys[sel],
                                  "label": cls}))
    pd.concat(rows, ignore_index=True).to_csv(P.curation_sheet, index=False)

    ns = argparse.Namespace(curated=None, force=False, row_key=None)
    cmd_fit(ns, P)
    d = np.load(P.model_npz, allow_pickle=False)
    acc = float(d["heldout_acc"])
    assert acc >= 0.95, f"planted classes not recovered: heldout acc {acc}"
    assert str(d["emb_fingerprint"]) == _emb_fingerprint(P)
    assert str(d["manifest_fingerprint"]) == _manifest_fingerprint(P)
    log(f"CHECK fit: heldout acc {acc:.4f} >= 0.95; input fingerprints "
        f"recorded in the model npz")

    # NEGATIVE: a label whose sheet row_key no longer matches the manifest at
    # its global_index (= manifest rebuilt/reordered since curation) must be
    # refused BEFORE any training
    sheet = pd.read_csv(P.curation_sheet, dtype={"label": str},
                        keep_default_na=False)
    bad_sheet = sheet.copy()
    bad_sheet.loc[0, "row_key"] = "REBOUND_WRONG_KEY"
    bad_path = os.path.join(scratch, "tampered_sheet.csv")
    bad_sheet.to_csv(bad_path, index=False)
    _expect_refusal(
        lambda: cmd_fit(argparse.Namespace(curated=bad_path, force=True,
                                           row_key=None), P),
        "identity violation", "row-key rebind")

    cmd_calibrate(argparse.Namespace(force=False), P)
    thr = json.load(open(P.thresholds_json))
    assert thr["n_tune"] > 0 and thr["n_certify"] > 0, thr
    assert thr["n_tune"] + thr["n_certify"] == thr["n_heldout"], \
        "tune/certify halves are not a partition of held-out"
    for cls in EXCLUDING_CLASSES:
        v = thr["classes"][cls]
        assert not v.get("disabled"), f"{cls} disabled on separable data: {v}"
        assert v["precision"] == v["certify_precision"], \
            f"{cls}: headline precision is not the certify-half number"
        assert v["precision"] >= PRECISION_BAR, (cls, v)
        assert v["recall"] == v["certify_recall"] and v["recall"] >= 0.5, \
            f"{cls} certified recall {v['recall']} < 0.5"
        assert TAU_FLOOR <= v["tau"] <= 1.0, \
            f"{cls} tau {v['tau']} outside [{TAU_FLOOR}, 1]"
        assert v["tune_support"] >= MIN_HELDOUT_SUPPORT \
            and v["certify_support"] >= MIN_HELDOUT_SUPPORT, (cls, v)
        assert 0.0 <= v["certify_precision_lcb95"] \
            <= v["certify_precision"] + 1e-12, (cls, v)
    log("CHECK calibrate: every excluding class enabled; headline "
        f"precision/recall are certify-half numbers >= bar {PRECISION_BAR} / "
        f"0.5; per-half supports >= {MIN_HELDOUT_SUPPORT}; LCB sane")

    # ANTI-LEAK PROOF: recompute the certified numbers INDEPENDENTLY from the
    # persisted certify mask — they must be derivable from the certify half
    # alone and match the shipped certificate exactly (tau tuned on rows the
    # certificate never touches)
    W, b = d["W"].astype(np.float32), d["b"].astype(np.float32)
    held = d["heldout"]
    cert_h = d["certify"][held]
    assert cert_h.any() and (~cert_h).any(), "degenerate tune/certify split"
    gids_h, y_h = d["gids"][held], d["y"][held]
    pr_h = _softmax(_emb_rows(P, gids_h) @ W.T + b)
    pl_h = pr_h[:, CLASSES.index(LANDSCAPE_CLASS)]
    for cls in EXCLUDING_CLASSES:
        ci = CLASSES.index(cls)
        v = thr["classes"][cls]
        pc, pl, yy = pr_h[cert_h, ci], pl_h[cert_h], y_h[cert_h]
        pred = (pc >= v["tau"]) & (pc >= BURDEN_ODDS * pl)
        pos = yy == ci
        tp, fp = int((pred & pos).sum()), int((pred & ~pos).sum())
        assert tp == v["certify_tp"] and fp == v["certify_fp"], \
            (cls, tp, fp, v)
        assert abs(v["certify_precision"] - tp / max(tp + fp, 1)) < 1e-12
        assert abs(v["certify_precision_lcb95"]
                   - _cp_lcb(tp, tp + fp)) < 1e-12
    log("CHECK anti-leak: certified precision/tp/fp reproduce EXACTLY from "
        "the disjoint certify half alone (tune rows untouched)")

    # NEGATIVE: a regenerated/replaced embedding input must be refused — the
    # model npz pins a content fingerprint of what it was fit against
    with open(P.emb_mmap, "r+b") as f:
        orig16 = f.read(16)
        f.seek(0)
        f.write(bytes(bb ^ 0xFF for bb in orig16))
    _expect_refusal(
        lambda: cmd_calibrate(argparse.Namespace(force=True), P),
        "embedding fingerprint mismatch", "regenerated embeddings")
    with open(P.emb_mmap, "r+b") as f:
        f.seek(0)
        f.write(orig16)
    cmd_calibrate(argparse.Namespace(force=False), P)  # restore verified

    res = cmd_apply(argparse.Namespace(row_key=None, chunk=1000), P,
                    battery=True)
    assert res == "written", res
    gate = pd.read_parquet(P.gate_parquet)
    assert len(gate) == n, (len(gate), n)
    assert gate.landscape_score.dtype == np.float32
    assert np.isfinite(gate.landscape_score).all()
    assert gate.landscape_score.between(0, 1).all()

    # resume key is embedded in the parquet footer (never row count alone)
    pmeta = pq.read_schema(P.gate_parquet).metadata or {}
    assert pmeta.get(b"gate_model_sha1", b"").decode() \
        == _file_sha1(P.model_npz), "parquet not keyed to the model sha"
    assert pmeta.get(b"gate_thresholds_sha1", b"").decode() \
        == _file_sha1(P.thresholds_json), \
        "parquet not keyed to the thresholds sha"
    assert pmeta.get(b"gate_emb_fingerprint", b"").decode() \
        == _emb_fingerprint(P), "parquet not keyed to the embedding input"
    log("CHECK apply: parquet footer pins model sha1 + thresholds sha1 + "
        "embedding fingerprint")

    # EXACT exclusion counts: independent full-matrix recompute of the same
    # decision rule must match the streamed parquet row-for-row
    mm = _open_mmap(P)
    pr = _softmax(np.asarray(mm[:], np.float32) @ W.T + b)
    taus = {c: v["tau"] for c, v in thr["classes"].items()
            if not v.get("disabled")}
    exp_excl = np.zeros(n, bool)
    best_p = np.zeros(n, np.float32)
    exp_reason = np.full(n, -1, np.int64)
    p_land_full = pr[:, CLASSES.index(LANDSCAPE_CLASS)]
    for cls, tau in taus.items():
        ci = CLASSES.index(cls)
        m = (pr[:, ci] >= tau) & (pr[:, ci] >= BURDEN_ODDS * p_land_full)
        better = m & (pr[:, ci] > best_p)
        exp_reason[better] = ci
        best_p[better] = pr[better, ci]
        exp_excl |= m
    got_excl = gate.gate_exclude.to_numpy()
    assert (got_excl == exp_excl).all(), (
        f"exclusion mismatch: parquet {int(got_excl.sum())} vs recompute "
        f"{int(exp_excl.sum())}, {int((got_excl != exp_excl).sum())} rows differ")
    got_reason = gate.gate_reason.to_numpy(dtype=object)
    exp_reason_s = np.array([CLASSES[i] if i >= 0 else None
                             for i in exp_reason], dtype=object)
    assert (pd.isna(got_reason) == pd.isna(exp_reason_s)).all() and \
        (got_reason[~pd.isna(got_reason)]
         == exp_reason_s[~pd.isna(exp_reason_s)]).all(), "reason mismatch"
    log(f"CHECK apply: exclusion counts EXACT ({int(exp_excl.sum())} rows), "
        f"reasons match")

    # planted-population behavior
    land = truth == 0
    ambig = truth == -1
    n_land_excl = int(got_excl[land].sum())
    assert n_land_excl == 0, \
        f"{n_land_excl} planted landscape rows excluded (precision broken)"
    for ci, cls in enumerate(CLASSES):
        if ci == 0:
            continue
        rate = float(got_excl[truth == ci].mean())
        assert rate >= 0.9, f"{cls} core exclusion rate {rate:.3f} < 0.9"
    ambig_rate = float(got_excl[ambig].mean())
    assert ambig_rate <= 0.10, (
        f"ambiguous rows excluded at {ambig_rate:.3f} > 0.10 — the exclusion "
        f"burden is not being respected")
    ls = gate.landscape_score.to_numpy()
    assert ls[land].mean() > ls[truth > 0].mean(), "landscape_score inverted"
    log(f"CHECK burden: landscape cores excluded 0/{int(land.sum())}, "
        f"excluding cores >= 0.9 each, ambiguous rate {ambig_rate:.3f} <= 0.10")

    ns_apply = argparse.Namespace(row_key=None, chunk=1000)
    res2 = cmd_apply(ns_apply, P, battery=True)
    assert res2 == "skipped", f"idempotent re-run not skipped: {res2}"
    log("CHECK idempotency: complete parquet skipped on re-run "
        "(all resume keys match)")

    # summary self-heal: a crash between parquet promote and summary write
    # must be repaired on the next (skipping) apply, from the parquet itself
    os.remove(P.apply_summary)
    res3 = cmd_apply(ns_apply, P, battery=True)
    assert res3 == "skipped", res3
    s = json.load(open(P.apply_summary))
    assert s["n_rows"] == n and s["n_excluded"] == int(exp_excl.sum()) \
        and s.get("self_healed"), s
    log("CHECK self-heal: missing apply_summary.json rebuilt from the "
        "parquet on the skip path, counts exact")

    # NEGATIVE: recalibration (changed thresholds file) must NOT silently
    # serve the old parquet — the stale-resume class from the review
    orig_thr = open(P.thresholds_json, "rb").read()
    t2 = json.loads(orig_thr)
    t2["_battery_tamper"] = 1
    json.dump(t2, open(P.thresholds_json, "w"))
    _expect_refusal(lambda: cmd_apply(ns_apply, P, battery=True),
                    "STALE", "stale parquet after recalibration")
    with open(P.thresholds_json, "wb") as f:
        f.write(orig_thr)
    assert cmd_apply(ns_apply, P, battery=True) == "skipped"
    log("CHECK stale-resume: thresholds change refuses the old parquet; "
        "restore skips again")

    # NEGATIVE: manifest key-integrity + provenance guards in apply
    man_df = pd.read_parquet(P.manifest)
    for tag, mutate, needle in (
            ("dup", lambda m: m.__setitem__("image_uid",
                m.image_uid.where(m.index != 1, m.image_uid.iloc[0])),
             "duplicate image_uid"),
            ("null", lambda m: m.__setitem__("image_uid",
                m.image_uid.where(m.index != 1, None)),
             "null image_uid"),
            ("rekey", lambda m: m.__setitem__("image_uid",
                m.image_uid.where(m.index != 1, "foreign_key_00000001")),
             "manifest fingerprint mismatch")):
        m2 = man_df.copy()
        mutate(m2)
        mp = os.path.join(scratch, f"manifest_{tag}.parquet")
        m2.to_parquet(mp, index=False)
        Q = GatePaths(P.out_dir, mp, P.emb_mmap, P.emb_shape, P.pt_dir)
        _expect_refusal(lambda: cmd_apply(ns_apply, Q, battery=True),
                        needle, f"manifest-{tag}")

    # pt-shard fallback: patch-token sidecars in the pt dir must be ignored
    # (glob-pollution class; a poisoned sidecar WITH an `embeddings` key
    # would silently shift every gid->row mapping if ingested)
    import torch
    pt_dir = os.path.join(scratch, "pt_shards")
    os.makedirs(pt_dir, exist_ok=True)
    rng2 = np.random.default_rng(123)
    e0 = rng2.normal(size=(5, 8)).astype(np.float32)
    e1 = rng2.normal(size=(7, 8)).astype(np.float32)
    poison = rng2.normal(size=(5, 8)).astype(np.float32)
    torch.save({"embeddings": torch.from_numpy(e0)},
               os.path.join(pt_dir, "a.pt"))
    torch.save({"embeddings": torch.from_numpy(poison)},
               os.path.join(pt_dir, "a.patch16x256.pt"))
    torch.save({"embeddings": torch.from_numpy(e1)},
               os.path.join(pt_dir, "b.pt"))
    torch.save({"embeddings": torch.from_numpy(poison[:2])},
               os.path.join(pt_dir, "b.patchfull256.pt"))
    assert [os.path.basename(f) for f in _pt_shard_files(pt_dir)] \
        == ["a.pt", "b.pt"], _pt_shard_files(pt_dir)
    Pfb = GatePaths(os.path.join(scratch, "fb_out"), None,
                    os.path.join(scratch, "absent.mmap"),
                    os.path.join(scratch, "absent.json"), pt_dir)
    gids_fb = np.array([9, 0, 6, 4, 11], np.int64)  # both shards, unsorted
    got = _emb_rows(Pfb, gids_fb)
    exp = np.concatenate([e0, e1])[gids_fb]
    exp = exp / np.maximum(np.linalg.norm(exp, axis=1, keepdims=True), 1e-12)
    assert np.allclose(got, exp, atol=1e-5), \
        "pt fallback returned wrong rows (sidecar pollution?)"
    log("CHECK pt-fallback: patch sidecars filtered; gid->row mapping exact "
        "across shard boundaries")

    # certification: marker is VARIANT-SCOPED (the real gate dir of the
    # active LANDSCAPE_VARIANT) — apply refuses without it
    real = paths_from_config()
    real.ensure_dirs()
    marker = {"code_sha1": _code_sha1(), "battery_pass": True,
              "variant": config.VARIANT,
              "battery": {"heldout_acc": acc,
                          "n_synth": int(n),
                          "n_excluded": int(exp_excl.sum()),
                          "ambig_exclusion_rate": ambig_rate,
                          "taus": {k: round(v, 6) for k, v in taus.items()}},
              "battery_checks": [
                  "fit recovers planted classes; input fingerprints recorded",
                  "row-key rebind (rebuilt manifest) refused before training",
                  "calibrate: tune/certify partition; certified numbers are "
                  "certify-half; per-half support floor; LCB sane",
                  "anti-leak: certified precision/tp/fp reproduce exactly "
                  "from the disjoint certify half",
                  "regenerated embeddings refused via content fingerprint",
                  "apply: exact exclusion recompute; burden respected; "
                  "parquet footer pins model+thresholds+embedding keys",
                  "idempotent skip only when all resume keys match",
                  "apply_summary self-heal on the skip path",
                  "stale parquet after recalibration refused",
                  "manifest dup/null/rekey refused",
                  "pt fallback filters patch sidecars; mapping exact"],
              "scratch": scratch}
    tmp = real.cert_marker + ".tmp"
    json.dump(marker, open(tmp, "w"), indent=2)
    os.replace(tmp, real.cert_marker)
    log(f"selftest PASS — certification marker written: {real.cert_marker} "
        f"(variant {config.VARIANT}; apply is now unlocked for this code "
        f"under this variant)")


# ------------------------------ main ---------------------------------------- #
def main():
    if "--selftest" in sys.argv:  # convention alias for the subcommand
        sys.argv = ([sys.argv[0], "selftest"]
                    + [x for x in sys.argv[1:] if x != "--selftest"])
    ap = argparse.ArgumentParser(
        description="Content gate: analysis-corpus membership "
                    "(exclusion-burden hybrid)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    bp = sub.add_parser("build-probes")
    bp.add_argument("--per-source", type=int, default=400)
    bp.add_argument("--mine-top", type=int, default=600)
    bp.add_argument("--img-dir", default=None,
                    help="jpg cache dir (<global_index>.jpg) for montages")
    bp.add_argument("--chunk", type=int, default=200_000)
    bp.add_argument("--row-key", default=None)
    bp.add_argument("--skip-montages", action="store_true")
    ft = sub.add_parser("fit")
    ft.add_argument("--curated", default=None,
                    help="override curation-sheet path")
    ft.add_argument("--row-key", default=None)
    ft.add_argument("--force", action="store_true")
    cal = sub.add_parser("calibrate")
    cal.add_argument("--force", action="store_true")
    apl = sub.add_parser("apply")
    apl.add_argument("--row-key", default=None)
    apl.add_argument("--chunk", type=int, default=200_000)
    st = sub.add_parser("selftest")
    st.add_argument("--scratch", default=None)
    a = ap.parse_args()
    if a.cmd == "selftest":
        cmd_selftest(a)
        return
    P = paths_from_config()
    {"build-probes": cmd_build_probes, "fit": cmd_fit,
     "calibrate": cmd_calibrate, "apply": cmd_apply}[a.cmd](a, P)


if __name__ == "__main__":
    main()
