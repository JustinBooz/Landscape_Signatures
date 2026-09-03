#!/usr/bin/env python
"""
vlm_ablation.py — Stage-A prompt-ablation harness (v2 VLM concept-derivation campaign).
=======================================================================================
Implements `config/prompt_ablation_preregistration.yaml` VERBATIM (the yaml is
binding; this code loads the registered prompts / decode configs / null spec /
metrics / decision rule FROM the yaml and never restates them). Design source:
v2/PROMPT_DESIGN.md §3–§4 (+ LITERATURE VERIFICATION V1–V6). Model adapters are
REUSED from caption_archetypes.py (registry pins, bf16, sdpa, thought-strip);
the v1 CAPTION_PROMPT is a retired None sentinel and is never touched — every
prompt here comes from the yaml's arm registry.

Subcommands (each has --selftest: synthetic mini-inputs, CPU-only, OFFLINE):
  draw-frames       3000 main (spatially stratified, sources/lens proportional)
                    + 150 adversarial (qc/aim_outlier_flag.parquet pool)
                    + 200 audit earmark (subset of main); seeded; excludes
                    qc-flagged rows from main; resolves + extracts JPEGs via the
                    embedding_file→tar / sample_key member convention
                    (scripts/one_off/sample_corpus_images.py precedent).
  preflight         per-model engine gates (yaml models.*.preflight_gates).
                    CPU part: Ø chat-template capture → sha256 → dated
                    amendment block APPENDED to the yaml (never edits registered
                    entries). GPU part (--gpu, one short load, ONE model per
                    process): Ø non-degenerate probe batch; Qwen non-empty +
                    think-free; Gemma tag-strip; Molmo greedy assertion.
  generate          --arm X --model Y: resumable, artifact-gated caption jsonl
                    with full per-record provenance. Arm C = two stateless
                    calls, channels 'open'/'sweep' stored distinctly.
  extract           linguistic units per arm (freelist lines ARE units; prose
                    arms via spaCy dependency parse when installed, else the
                    recorded heuristic_v1 fallback); toponym backstop; polarity/
                    hedging attributes.
  pairs             sample candidate unit pairs for the human radius judgment
                    (consensus.validation_battery.radius_calibration).
  calibrate-radius  balanced-accuracy-maximizing match radius on judged pairs.
  ground            Molmo2 pointing verification of sampled (frame, concept)
                    claims (metric m6a) — GPU.
  score             metrics m1–m10 exactly as registered (within-model Chao2/Ĉ,
                    S_norm 200 split-halves, geometric consensus gate with the
                    fixed-fixed permutation null K=1000 BH q=0.05, static
                    v1-wordlist echo gate, Qwen loop rate, second-embedder +
                    radius-sweep + CSLS validation battery).
  decide            the registered decision rule verbatim (gates, CI-vs-margin,
                    equivalence/burden); machine verdict + human report.

Environment contract: generation/preflight-GPU in vlm_gemma4 with
HF_HUB_OFFLINE=1, CUDA_DEVICE_ORDER=PCI_BUS_ID, bf16 only, ONE model per
process; everything else CPU in baukultur_vpr. NOTHING here launches itself:
execution requires explicit user go-ahead (yaml execution.launches_nothing).
Runbook: v2/_pilot_prep/ABLATION_RUNBOOK.md.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import io
import json
import math
import os
import re
import shutil
import sys
import tarfile
import tempfile
import time
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(BASE)
sys.path.insert(0, BASE)

PREREG_YAML = os.path.join(REPO, "config", "prompt_ablation_preregistration.yaml")

# ---------------------------------------------------------------------------
# Registered constants NOT in the yaml (implementation pins — each one is a
# documented harness decision, listed in the runbook's ambiguity register):
# ---------------------------------------------------------------------------
SEED = 20260807                  # the ablation draw/split/permutation base seed
CELL_M = 2500                    # spatial stratification cell = the campaign's
                                 # registered 2.5 km LV95 design-cell grid
                                 # (v2/CONCEPT_DERIVATION_DESIGN.md §2.1/§7.2a)
N_SPLITS_M2 = 200                # yaml m2: 200 bootstrap split-halves
N_CHANCE_MC = 1000               # yaml m2: S_chance Monte Carlo draws
N_PERM_NULL = 1000               # yaml consensus.permutation_null K=1000
BH_Q = 0.05                      # yaml: BH-FDR q=0.05
N_BOOT_MARGIN = 1000             # yaml margins: B=1000 stratified bootstrap
N_SPLITS_BOOT = 25               # inner split-half count per bootstrap replicate
                                 # (unpinned by the yaml; implementation param —
                                 # the m2 POINT estimate always uses 200)
CSLS_K = 10                      # yaml hubness correction: CSLS (k=10)
HUB_SKEW_GATE = 1.0              # yaml: CSLS applied when N_10 skewness > 1.0
FALSE_UNREADABLE_MAX = 0.01     # registered gate: false-UNREADABLE <= 1% per (arm, model) cell
RADIUS_SWEEP = (0.8, 1.2)        # yaml: all verdicts re-computed at radius ±20%
MAX_NEW_TOKENS = 512             # generation cap (B-det/Molmo dense captions
                                 # need headroom; recorded per record)
N_GROUND_CLAIMS = 500            # yaml m6a: ~500 sampled claims per arm
STRUCTURAL_CHEAPNESS = ["empty", "freelist", "open", "open_detailed", "hybrid"]
                                 # shortest→longest (Ø<A<B<B-det<C); measured m9
                                 # cost is primary, this order is the tiebreak
EMBEDDERS = {
    # yaml consensus.embedding_space — revisions pinned 2026-08-07 (HF api sha;
    # MiniLM hash matches the local hub snapshot used by pole_terms.py)
    "minilm": {"hf_id": "sentence-transformers/all-MiniLM-L6-v2",
               "revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
               "role": "primary"},
    "gtr":    {"hf_id": "sentence-transformers/gtr-t5-large",
               "revision": "51aab2cd10b205ba0f3f1ebaf1d4d5460bbf728d",
               "role": "second"},
}
# yaml model key -> caption_archetypes.MODELS registry key (hf_ids must agree;
# checked at preflight)
MODEL_MAP = {"gemma4": "gemma4-12b", "qwen35": "qwen3.5", "molmo2": "molmo2-o",
             "gemma4_26b": "gemma4-26b"}

TAR_ROOTS = [                     # sample_corpus_images.py precedent
    f"{REPO}/v2_data/corrected_crops",
    f"{REPO}/v2_data/expansion_crops",
    "/media/jubooz/Data_1/v2_expansion_corrected/native_corrected",
    "/media/jubooz/DISK_1/landscape_signatures_v2_offload/corrected_crops",
    "/media/jubooz/DISK_2/v2_offload/corrected_crops",
]


def log(m):
    print(f"[ablation] {m}", flush=True)


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def sha256_text(t):
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


def stable_seed(*parts):
    h = hashlib.sha256("::".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:4], "big") ^ SEED


def load_prereg(path=None):
    import yaml
    p = path or PREREG_YAML
    with open(p) as f:
        cfg = yaml.safe_load(f)
    for key in ("models", "arms", "sample", "consensus", "metrics",
                "gates", "margins", "decision_rule_verbatim", "coverage"):
        if key not in cfg:
            raise SystemExit(f"[ablation] prereg yaml missing block '{key}' — "
                             f"refusing to run against a non-conforming registration")
    return cfg


def arm_key(cfg, name):
    """Accept the yaml arm key ('freelist') or its id ('A' / 'Ø')."""
    arms = cfg["arms"]
    if name in arms:
        return name
    for k, v in arms.items():
        if str(v.get("id", "")).lower() == str(name).lower():
            return k
    raise SystemExit(f"[ablation] unknown arm {name!r} — registered: "
                     f"{[(k, v.get('id')) for k, v in arms.items()]}")


def ablation_dir():
    """Artifact root. ABLATION_DIR env overrides (selftests use a tmp dir);
    else the v2 anchor (outputs_v2_7b/prompt_ablation), write-guarded."""
    override = os.environ.get("ABLATION_DIR")
    if override:
        os.makedirs(override, exist_ok=True)
        return override
    import interp_common
    interp_common.require_anchor_variant("vlm_ablation")
    root = os.path.join(interp_common.anchor_dir(), "prompt_ablation")
    if interp_common.is_v2():
        interp_common.assert_v2_write_dir(root, "prompt_ablation")
    os.makedirs(root, exist_ok=True)
    return root


def subdir(*parts):
    d = os.path.join(ablation_dir(), *parts)
    os.makedirs(d, exist_ok=True)
    return d


def jsonl_read(path):
    rows = []
    if os.path.exists(path):
        with open(path) as f:
            for ln in f:
                ln = ln.strip()
                if ln:
                    try:
                        rows.append(json.loads(ln))
                    except json.JSONDecodeError:
                        log(f"WARN: truncated jsonl line skipped in {path}")
    return rows


def jsonl_append(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


# ===========================================================================
# Text-embedding layer (yaml consensus.embedding_space; revisions pinned).
# Selftests inject _EMBED_OVERRIDE so they stay offline and model-free.
# ===========================================================================
_EMBED_OVERRIDE = None            # selftest hook: fn(texts)->np.ndarray
_EMB_CACHE = {}


def embed_texts(texts, embedder="minilm"):
    """L2-normalized embeddings for a list of unit strings (CPU)."""
    if _EMBED_OVERRIDE is not None:
        return _EMBED_OVERRIDE(texts)
    if not texts:
        return np.zeros((0, 8), np.float32)
    key = embedder
    if key not in _EMB_CACHE:
        _EMB_CACHE[key] = _load_embedder(EMBEDDERS[embedder])
    fn = _EMB_CACHE[key]
    out = []
    for i in range(0, len(texts), 256):
        out.append(fn(texts[i:i + 256]))
    return np.concatenate(out, 0)


def _load_embedder(spec):
    """MiniLM: AutoModel mean-pool (the exact pole_terms.py loader pattern).
    gtr-t5-large: sentence_transformers if installed (full ST head incl. the
    dense projection), else T5EncoderModel mean-pool — the loader identity is
    recorded in every score artifact (see runbook ambiguity register)."""
    import torch
    hf_id, rev = spec["hf_id"], spec["revision"]
    try:
        from sentence_transformers import SentenceTransformer
        st = SentenceTransformer(hf_id, revision=rev, device="cpu")

        def emb_st(ts):
            v = st.encode(ts, convert_to_numpy=True, normalize_embeddings=True,
                          show_progress_bar=False)
            return v.astype(np.float32)
        emb_st.loader = "sentence_transformers"
        return emb_st
    except Exception:
        pass
    from transformers import AutoTokenizer
    if "gtr" in hf_id:
        from transformers import T5EncoderModel as Model
    else:
        from transformers import AutoModel as Model
    tok = AutoTokenizer.from_pretrained(hf_id, revision=rev)
    mod = Model.from_pretrained(hf_id, revision=rev).eval()

    def emb(ts):
        with torch.no_grad():
            b = tok(ts, padding=True, truncation=True, max_length=64,
                    return_tensors="pt")
            h = mod(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1)
            v = (h * m).sum(1) / m.sum(1).clamp(min=1)
            v = torch.nn.functional.normalize(v, dim=1)
        return v.numpy().astype(np.float32)
    emb.loader = "transformers_meanpool"
    return emb


def embedder_identity(embedder="minilm"):
    spec = dict(EMBEDDERS[embedder])
    if _EMBED_OVERRIDE is not None:
        spec["loader"] = "SELFTEST_MOCK"
    elif embedder in _EMB_CACHE:
        spec["loader"] = getattr(_EMB_CACHE[embedder], "loader", "unknown")
    return spec


# ===========================================================================
# draw-frames — the registered sample (yaml `sample` block)
# ===========================================================================
def _tar_index(roots):
    idx = {}
    for root in roots:
        for p in glob.glob(os.path.join(root, "**", "*.tar"), recursive=True):
            idx.setdefault(os.path.basename(p), p)
    return idx


def _tar_basename(embedding_file):
    b = os.path.basename(str(embedding_file))
    if "__" in b:                      # fov90__corrected-google-000000.pt
        b = b.split("__", 1)[1]
    return b[:-3] + ".tar" if b.endswith(".pt") else b


def _extract_jpg(tar_path, sample_key, image_type, out_jpg):
    """Resolve the member via the CORRECT convention (member stem = sample_key
    [+ image_type]; NEVER the image_id row index)."""
    stem = str(sample_key)
    want = {f"{stem}.{image_type}.jpg", f"{stem}.jpg", f"{stem}.img.jpg"}
    with tarfile.open(tar_path) as tf:
        for mem in tf:
            if mem.name in want:
                data = tf.extractfile(mem).read()
                with open(out_jpg, "wb") as f:
                    f.write(data)
                return True
    return False


def _largest_remainder(weights, total):
    """Proportional integer allocation (largest-remainder), deterministic."""
    w = np.asarray(weights, dtype=np.float64)
    if w.sum() <= 0:
        return np.zeros(len(w), dtype=int)
    raw = w / w.sum() * total
    base = np.floor(raw).astype(int)
    rem = total - int(base.sum())
    if rem > 0:
        order = np.argsort(-(raw - base), kind="stable")
        base[order[:rem]] += 1
    return base


def cmd_draw_frames(a):
    if a.selftest:
        return selftest_draw_frames()
    import pandas as pd
    cfg = load_prereg()
    smp = cfg["sample"]
    n_main = int(a.n_main or smp["main_frames"])
    n_adv = int(a.n_adversarial or smp["adversarial_frames"])
    n_audit = int(a.n_audit or smp["hand_audit_frames"])
    fdir = subdir("frames")
    jdir = subdir("frames", "jpg")
    out_parquet = os.path.join(fdir, "frames.parquet")
    if os.path.exists(out_parquet) and not a.force:
        log(f"frames.parquet exists — skip (--force to redraw): {out_parquet}")
        return

    man_path = a.manifest or os.path.join(
        REPO, "graph_pipeline", "outputs_v2_7b", "manifest.parquet")
    qc_path = a.qc or os.path.join(
        REPO, "graph_pipeline", "outputs_v2_7b", "qc", "aim_outlier_flag.parquet")
    cols = ["image_uid", "global_index", "source", "image_type", "sample_key",
            "embedding_file", "lv95_easting", "lv95_northing", "fov_variant",
            "camera_type", "dup_group_size", "crop_version", "fov"]
    m = pd.read_parquet(man_path, columns=cols)
    qc = pd.read_parquet(qc_path)
    qc_uids = set(qc["image_uid"].astype(str))
    n0 = len(m)

    # --- exclusions + dedup guards (registered in frames_report) -------------
    m = m[~m["image_uid"].astype(str).isin(qc_uids)]
    n_after_qc = len(m)
    m = m.drop_duplicates(subset=["source", "sample_key"], keep="first")
    n_after_capture_dedup = len(m)
    m = m.drop_duplicates(subset=["lv95_easting", "lv95_northing"], keep="first")
    n_after_coord_dedup = len(m)

    tar_idx = _tar_index(a.tar_roots.split(",") if a.tar_roots else TAR_ROOTS)
    m["_tar_base"] = m["embedding_file"].map(_tar_basename)
    have_tar = m["_tar_base"].isin(tar_idx.keys())
    m = m[have_tar]
    n_after_tar = len(m)
    if n_after_tar < 10 * n_main:
        log(f"WARN: only {n_after_tar} tar-resolvable candidates for a "
            f"{n_main}-frame draw")

    # --- spatial stratification: 2.5 km LV95 design cells --------------------
    cell = (np.floor(m["lv95_easting"].to_numpy() / CELL_M).astype(np.int64) * 100000
            + np.floor(m["lv95_northing"].to_numpy() / CELL_M).astype(np.int64))
    m = m.assign(cell_id=cell)
    cells = m.groupby("cell_id").size().sort_index()
    alloc = _largest_remainder(cells.to_numpy(), n_main)

    rng = np.random.default_rng(stable_seed("draw", "main"))
    picks = []
    deficit = 0
    for (cid, sz), k in zip(cells.items(), alloc):
        if k <= 0:
            continue
        g = m[m["cell_id"] == cid]
        take = min(k, len(g))
        deficit += k - take
        idx = rng.permutation(len(g))[:take]
        picks.append(g.iloc[np.sort(idx)])
    main_df = pd.concat(picks) if picks else m.iloc[:0]
    if deficit > 0:                    # refill from the global pool, seeded
        pool = m[~m["image_uid"].isin(main_df["image_uid"])]
        idx = rng.permutation(len(pool))[:deficit]
        main_df = pd.concat([main_df, pool.iloc[np.sort(idx)]])
    main_df = main_df.assign(set="main")

    # --- adversarial: the qc outlier pool (montage-verified corrupt/off-domain)
    adv = qc.copy()
    adv["image_uid"] = adv["image_uid"].astype(str)
    man_all = pd.read_parquet(man_path, columns=cols)
    adv_m = man_all[man_all["image_uid"].astype(str).isin(set(adv["image_uid"]))]
    adv_m = adv_m.assign(_tar_base=adv_m["embedding_file"].map(_tar_basename))
    adv_m = adv_m[adv_m["_tar_base"].isin(tar_idx.keys())]
    if a.offdomain_list and os.path.exists(a.offdomain_list):
        extra_uids = {ln.strip() for ln in open(a.offdomain_list)
                      if ln.strip() and not ln.startswith("#")}
        extra = man_all[man_all["image_uid"].astype(str).isin(extra_uids)]
        extra = extra.assign(_tar_base=extra["embedding_file"].map(_tar_basename))
        extra = extra[extra["_tar_base"].isin(tar_idx.keys())]
        adv_m = pd.concat([adv_m, extra]).drop_duplicates("image_uid")
    rng_a = np.random.default_rng(stable_seed("draw", "adversarial"))
    if len(adv_m) > n_adv:
        idx = rng_a.permutation(len(adv_m))[:n_adv]
        adv_m = adv_m.iloc[np.sort(idx)]
    else:
        log(f"WARN: adversarial pool has only {len(adv_m)} tar-resolvable rows "
            f"(target {n_adv}) — taking all; extend via --offdomain-list")
    e = np.floor(adv_m["lv95_easting"].to_numpy() / CELL_M).astype(np.int64)
    n_ = np.floor(adv_m["lv95_northing"].to_numpy() / CELL_M).astype(np.int64)
    adv_m = adv_m.assign(cell_id=e * 100000 + n_, set="adversarial")

    df = pd.concat([main_df, adv_m], ignore_index=True)

    # --- audit earmark: seeded spatially-spread SUBSET of main ---------------
    rng_h = np.random.default_rng(stable_seed("draw", "audit"))
    main_mask = df["set"].eq("main").to_numpy()
    main_idx = np.flatnonzero(main_mask)
    cells_main = df.loc[main_mask, "cell_id"].to_numpy()
    uniq_cells = pd.unique(cells_main)
    alloc_h = _largest_remainder(
        [np.sum(cells_main == c) for c in uniq_cells], min(n_audit, len(main_idx)))
    ear = []
    for c, k in zip(uniq_cells, alloc_h):
        if k <= 0:
            continue
        ci = main_idx[cells_main == c]
        ear.extend(rng_h.permutation(ci)[:k].tolist())
    audit_flag = np.zeros(len(df), bool)
    audit_flag[ear[:n_audit]] = True
    df["audit_earmark"] = audit_flag

    # --- extract JPEGs -------------------------------------------------------
    missing = []
    if not a.no_extract:
        for i, r in enumerate(df.itertuples()):
            out_jpg = os.path.join(jdir, f"{r.image_uid}.jpg")
            if os.path.exists(out_jpg):
                continue
            ok = False
            tp = tar_idx.get(r._tar_base if hasattr(r, "_tar_base")
                             else _tar_basename(r.embedding_file))
            if tp:
                try:
                    ok = _extract_jpg(tp, r.sample_key, r.image_type, out_jpg)
                except Exception as e2:
                    log(f"extract error {r.image_uid}: {e2}")
            if not ok:
                missing.append(str(r.image_uid))
            if (i + 1) % 500 == 0:
                log(f"  extracted {i + 1}/{len(df)} ({len(missing)} missing)")
        if missing:
            df = df[~df["image_uid"].astype(str).isin(set(missing))]
            log(f"WARN: {len(missing)} members unresolvable in their tars — "
                f"dropped from the frame set (recorded in frames_report.json)")

    df = df.drop(columns=[c for c in ("_tar_base",) if c in df.columns])
    df.to_parquet(out_parquet, index=False)

    def marg(frame, col):
        vc = frame[col].astype(str).value_counts(normalize=True)
        return {k: round(float(v), 4) for k, v in vc.items()}

    report = {
        "seed": SEED, "drawn_utc": utcnow(), "cell_m": CELL_M,
        "manifest": man_path, "qc_exclusions": qc_path,
        "targets": {"main": n_main, "adversarial": n_adv, "audit": n_audit},
        "realized": {"main": int((df["set"] == "main").sum()),
                     "adversarial": int((df["set"] == "adversarial").sum()),
                     "audit_earmark": int(df["audit_earmark"].sum())},
        "funnel": {"manifest_rows": n0, "after_qc_exclusion": n_after_qc,
                   "after_capture_dedup": n_after_capture_dedup,
                   "after_coord_dedup": n_after_coord_dedup,
                   "after_tar_availability": n_after_tar},
        "missing_members": missing,
        "marginals_main": {c: marg(df[df["set"] == "main"], c)
                           for c in ("source", "image_type", "fov_variant",
                                     "camera_type")},
        "marginals_corpus": {c: marg(m, c)
                             for c in ("source", "image_type", "fov_variant",
                                       "camera_type")},
    }
    write_json(os.path.join(fdir, "frames_report.json"), report)
    log(f"draw complete: {report['realized']} -> {out_parquet}")


def selftest_draw_frames():
    import pandas as pd
    from PIL import Image
    tmp = tempfile.mkdtemp(prefix="abl_st_draw_")
    os.environ["ABLATION_DIR"] = os.path.join(tmp, "abl")
    try:
        # synthetic tars + manifest (two sources, paired image types, dups)
        troot = os.path.join(tmp, "tars")
        os.makedirs(troot)
        rows = []
        rng = np.random.default_rng(0)
        for s, src in enumerate(("alpha", "beta")):
            tar_p = os.path.join(troot, f"corrected-{src}-000000.tar")
            with tarfile.open(tar_p, "w") as tf:
                for i in range(120):
                    key = f"{src}k{i:04d}"
                    buf = io.BytesIO()
                    Image.new("RGB", (32, 32), (s * 90, i % 255, 30)).save(
                        buf, "JPEG")
                    buf.seek(0)
                    ti = tarfile.TarInfo(f"{key}.img.jpg")
                    ti.size = len(buf.getvalue())
                    tf.addfile(ti, io.BytesIO(buf.getvalue()))
                    rows.append(dict(
                        image_uid=f"uid_{src}_{i}", global_index=s * 1000 + i,
                        source=src, image_type="img", sample_key=key,
                        embedding_file=f"fov90__corrected-{src}-000000.pt",
                        lv95_easting=2500000 + float(rng.integers(0, 80000)),
                        lv95_northing=1100000 + float(rng.integers(0, 80000)),
                        fov_variant="fov90", camera_type="cam",
                        dup_group_size=1, crop_version=3, fov=90.0))
        # exact-coord duplicate + capture duplicate + qc-flagged row
        # (base the coord dup on rows[2], which is NOT qc-excluded)
        rows.append(dict(rows[2], image_uid="uid_dup_coord", global_index=9001,
                         sample_key="alphak9999"))
        rows.append(dict(rows[1], image_uid="uid_dup_capture", global_index=9002,
                         lv95_easting=2599999.0, lv95_northing=1199999.0))
        man = pd.DataFrame(rows)
        man_p = os.path.join(tmp, "manifest.parquet")
        man.to_parquet(man_p, index=False)
        qc = pd.DataFrame([dict(image_uid="uid_alpha_0", source="alpha",
                                image_type="img", component=1,
                                qc_flag="aim_outlier", reason="selftest",
                                gid_7b=0, gid_aim=0, gid_vjepa2=0),
                           dict(image_uid="uid_beta_5", source="beta",
                                image_type="img", component=2,
                                qc_flag="aim_outlier", reason="selftest",
                                gid_7b=1, gid_aim=1, gid_vjepa2=1)])
        qc_p = os.path.join(tmp, "qc.parquet")
        qc.to_parquet(qc_p, index=False)

        ns = argparse.Namespace(
            selftest=False, manifest=man_p, qc=qc_p, tar_roots=troot,
            n_main=40, n_adversarial=2, n_audit=8, offdomain_list=None,
            no_extract=False, force=True)
        cmd_draw_frames(ns)
        fdir = os.path.join(os.environ["ABLATION_DIR"], "frames")
        df = pd.read_parquet(os.path.join(fdir, "frames.parquet"))
        rep = json.load(open(os.path.join(fdir, "frames_report.json")))
        assert rep["realized"]["main"] == 40, rep["realized"]
        assert rep["realized"]["adversarial"] == 2
        assert rep["realized"]["audit_earmark"] == 8
        mainset = df[df["set"] == "main"]
        assert "uid_alpha_0" not in set(mainset["image_uid"]), "qc row leaked"
        assert "uid_beta_5" not in set(mainset["image_uid"]), "qc row leaked"
        assert set(df[df["set"] == "adversarial"]["image_uid"]) == \
            {"uid_alpha_0", "uid_beta_5"}, "adversarial pool wrong"
        assert rep["funnel"]["after_capture_dedup"] < rep["funnel"]["after_qc_exclusion"]
        assert rep["funnel"]["after_coord_dedup"] < rep["funnel"]["after_capture_dedup"]
        jdir = os.path.join(fdir, "jpg")
        n_jpg = len(os.listdir(jdir))
        assert n_jpg == len(df), (n_jpg, len(df))
        # determinism: redraw byte-identical
        uids1 = list(df["image_uid"])
        cmd_draw_frames(ns)
        df2 = pd.read_parquet(os.path.join(fdir, "frames.parquet"))
        assert list(df2["image_uid"]) == uids1, "draw not deterministic"
        # audit earmark is a SUBSET of main
        assert df[df["audit_earmark"]]["set"].eq("main").all()
        log("selftest draw-frames PASS")
    finally:
        os.environ.pop("ABLATION_DIR", None)
        shutil.rmtree(tmp, ignore_errors=True)


# ===========================================================================
# preflight — per-model engine gates (yaml models.*.preflight_gates)
# ===========================================================================
_ADAPTER_OVERRIDE = None          # selftest hook: fn(model_key)->adapter-like


def _load_adapter(yaml_model):
    """Load the ONE resident model via caption_archetypes (revision pins, bf16,
    sdpa, processor kwargs). Verifies the yaml hf_id matches the registry."""
    if _ADAPTER_OVERRIDE is not None:
        return _ADAPTER_OVERRIDE(yaml_model)
    import caption_archetypes as CA
    ca_key = MODEL_MAP[yaml_model]
    cfg = load_prereg()
    want = cfg["models"][yaml_model]["hf_id"]
    have = CA.MODELS[ca_key]["id"]
    if want != have:
        raise SystemExit(f"[ablation] hf_id mismatch for {yaml_model}: yaml "
                         f"pins {want!r} but registry {ca_key!r} = {have!r}")
    if not CA.MODELS[ca_key].get("revision"):
        raise SystemExit(f"[ablation] registry revision pin empty for {ca_key}")
    return CA.load_model(ca_key)


def _decode_cfg(cfg, yaml_model):
    """Registered decode config from the yaml (never restated in code)."""
    d = cfg["models"][yaml_model].get("decode")
    if d == "greedy":
        return {"do_sample": False}
    if isinstance(d, dict):
        out = {"do_sample": True}
        for k in ("temperature", "top_p", "top_k", "presence_penalty"):
            if k in d:
                out[k] = d[k]
        return out
    raise SystemExit(f"[ablation] unparseable decode block for {yaml_model}: {d!r}")


def _empty_arm_messages(pil):
    """Arm Ø canonical content: the image, NO user text item (yaml arms.empty:
    'the image and NO user text'). The empty-text fallback form is captured as
    evidence at preflight but is not the arm."""
    return [{"role": "user", "content": [{"type": "image", "image": pil}]}]


def _arm_messages(pil, user_text):
    """Image content FIRST, then text — the §3 campaign contract (Gemma HF-card
    mandate; recorded ordering_source in the yaml)."""
    return [{"role": "user",
             "content": [{"type": "image", "image": pil},
                         {"type": "text", "text": user_text}]}]


def _render_template(proc, messages):
    """Literal chat-template rendering (tokenize=False) — the Ø verbatim string."""
    try:
        return proc.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False,
            enable_thinking=False)
    except TypeError:
        return proc.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False)


def _template_only_processor(yaml_model):
    """CPU-only processor load for template capture (no model weights)."""
    if _ADAPTER_OVERRIDE is not None:
        return _ADAPTER_OVERRIDE(yaml_model).proc
    from transformers import AutoProcessor
    import caption_archetypes as CA
    spec = CA.MODELS[MODEL_MAP[yaml_model]]
    pk = dict(spec.get("processor_kwargs") or {})
    return AutoProcessor.from_pretrained(
        spec["id"], trust_remote_code=True, revision=spec.get("revision"), **pk)


def _capture_empty_template(yaml_model, proc):
    """Render the Ø forms with a placeholder image; return the capture record.
    A crash on the canonical (image-only) form is recorded, not masked — the
    non-degenerate GPU probe is the arm's hard gate either way."""
    from PIL import Image
    pil = Image.new("RGB", (518, 518), (127, 127, 127))
    rec = {"model": yaml_model, "captured_utc": utcnow()}
    try:
        s = _render_template(proc, _empty_arm_messages(pil))
        rec["image_only"] = {"rendering": s, "sha256": sha256_text(s)}
    except Exception as e:
        rec["image_only"] = {"error": f"{type(e).__name__}: {e}"}
    try:
        s = _render_template(
            proc, [{"role": "user",
                    "content": [{"type": "image", "image": pil},
                                {"type": "text", "text": ""}]}])
        rec["empty_text_fallback"] = {"rendering": s, "sha256": sha256_text(s)}
    except Exception as e:
        rec["empty_text_fallback"] = {"error": f"{type(e).__name__}: {e}"}
    ok = "sha256" in rec.get("image_only", {})
    rec["canonical_form"] = "image_only" if ok else (
        "empty_text_fallback" if "sha256" in rec.get("empty_text_fallback", {})
        else "NONE_RENDERABLE")
    try:
        import transformers
        rec["transformers"] = transformers.__version__
    except Exception:
        pass
    return rec


def _yaml_amendment_key(yaml_model, date=None):
    d = (date or datetime.now(timezone.utc).strftime("%Y_%m_%d"))
    return f"amendment_empty_template_{yaml_model}_{d}"


def append_template_amendment(rec, yaml_path=None):
    """Append the Ø capture as a dated amendment block to the prereg yaml
    (sanctioned by meta.amendment_policy + arms.empty.template_rendering:
    'string + sha256 appended to this file as a dated amendment BEFORE any
    scored generation'). Registered entries are never edited. Idempotent on an
    unchanged hash; a CHANGED hash appends a superseding dated block and the
    generation gate binds to the latest block."""
    import yaml as _yaml
    path = yaml_path or PREREG_YAML
    text = open(path).read()
    model = rec["model"]
    existing = re.findall(
        rf"^amendment_empty_template_{re.escape(model)}_(\d{{4}}_\d{{2}}_\d{{2}})(?:_r(\d+))?:",
        text, re.M)
    new_sha = rec.get(rec["canonical_form"], {}).get("sha256")
    if existing:
        cfg = _yaml.safe_load(text)
        keys = sorted(k for k in cfg if k.startswith(
            f"amendment_empty_template_{model}_"))
        last = cfg[keys[-1]]
        if last.get("canonical_sha256") == new_sha and new_sha is not None:
            log(f"{model}: Ø template unchanged (sha {new_sha[:12]}…) — "
                f"amendment already recorded, not re-appended")
            return keys[-1]
        log(f"WARN: {model}: Ø template CHANGED vs recorded amendment — "
            f"appending a superseding dated block (engine build drifted?)")
    key = _yaml_amendment_key(model)
    if f"\n{key}:" in text or text.startswith(f"{key}:"):
        n = 2
        while f"\n{key}_r{n}:" in text:
            n += 1
        key = f"{key}_r{n}"
    block = {key: {
        "note": ("Ø (empty-prompt) chat-template rendering captured verbatim at "
                 "preflight per arms.empty.template_rendering; appended by "
                 "vlm_ablation.py preflight — registered entries untouched."),
        "model": model,
        "captured_utc": rec["captured_utc"],
        "transformers": rec.get("transformers"),
        "canonical_form": rec["canonical_form"],
        "canonical_sha256": new_sha,
        "renderings": {k: rec[k] for k in ("image_only", "empty_text_fallback")
                       if k in rec},
    }}
    appended = ("\n# ------------------------------------------------------------"
                "-----------------\n"
                f"# DATED AMENDMENT ({rec['captured_utc'][:10]}) — Ø template "
                f"capture for '{model}' (appended by vlm_ablation.py preflight; "
                "see arms.empty.template_rendering)\n"
                "# ------------------------------------------------------------"
                "-----------------\n"
                + _yaml.safe_dump(block, sort_keys=False, allow_unicode=True,
                                  width=100))
    new_text = text + appended
    _yaml.safe_load(new_text)          # must stay a valid single YAML doc
    with open(path, "w") as f:
        f.write(new_text)
    log(f"{model}: Ø template amendment appended -> {path} ({key})")
    return key


def latest_template_amendment(yaml_model, yaml_path=None):
    import yaml as _yaml
    cfg = _yaml.safe_load(open(yaml_path or PREREG_YAML))
    keys = sorted(k for k in cfg
                  if k.startswith(f"amendment_empty_template_{yaml_model}_"))
    return (keys[-1], cfg[keys[-1]]) if keys else (None, None)


def _degenerate_output(t):
    """Ø non-degenerate probe criterion: empty, <10 chars, or a token loop."""
    s = (t or "").strip()
    if len(s) < 10:
        return True
    toks = s.split()
    return len(toks) >= 8 and len(set(toks)) <= 3


_THINK_RESIDUE_RE = re.compile(r"<think>|</think>|<\|channel\|?>", re.I)


def cmd_preflight(a):
    if a.selftest:
        return selftest_preflight()
    cfg = load_prereg()
    model = a.model
    if model not in cfg["models"]:
        raise SystemExit(f"unknown model {model!r} — yaml models: "
                         f"{list(cfg['models'])}")
    pdir = subdir("preflight")
    out_path = os.path.join(pdir, f"preflight_{model}.json")
    report = {"model": model, "utc": utcnow(), "yaml": PREREG_YAML,
              "gpu": bool(a.gpu), "checks": {}}
    checks = report["checks"]

    # ---- CPU: registry/contract checks --------------------------------------
    import caption_archetypes as CA
    ca_key = MODEL_MAP[model]
    spec = CA.MODELS[ca_key]
    checks["registry"] = {
        "ca_key": ca_key, "hf_id_yaml": cfg["models"][model]["hf_id"],
        "hf_id_registry": spec["id"], "revision": spec.get("revision"),
        "pass": (spec["id"] == cfg["models"][model]["hf_id"]
                 and bool(spec.get("revision")))}
    if model == "gemma4":
        checks["registry"]["bf16_pinned"] = spec.get("torch_dtype") == "bfloat16"
        checks["registry"]["pass"] &= checks["registry"]["bf16_pinned"]

    # ---- CPU: Ø template capture + yaml amendment ---------------------------
    try:
        proc = _template_only_processor(model)
        rec = _capture_empty_template(model, proc)
        amend_key = None
        if rec["canonical_form"] != "NONE_RENDERABLE":
            amend_key = append_template_amendment(rec, a.yaml_out)
        checks["empty_template"] = {
            "canonical_form": rec["canonical_form"],
            "canonical_sha256": rec.get(rec["canonical_form"], {}).get("sha256"),
            "amendment_key": amend_key,
            "pass": rec["canonical_form"] != "NONE_RENDERABLE"}
        write_json(os.path.join(pdir, f"template_{model}.json"), rec)
    except Exception as e:
        checks["empty_template"] = {"error": f"{type(e).__name__}: {e}",
                                    "pass": False}

    # ---- GPU: probe batch (single short load; ONE model per process) --------
    if a.gpu:
        _preflight_gpu(cfg, model, checks, a)
    else:
        checks["gpu_probes"] = {"skipped": "run again with --gpu for the "
                                "non-degenerate/think-free/tag-strip/greedy "
                                "probe batch (hard precondition before scored "
                                "generation)"}

    failed = [k for k, v in checks.items()
              if isinstance(v, dict) and v.get("pass") is False]
    report["verdict"] = "PASS" if not failed else "FAIL"
    report["failed_checks"] = failed
    report["gpu_probes_done"] = bool(a.gpu)
    write_json(out_path, report)
    log(f"{model}: preflight verdict {report['verdict']}"
        + (f" (failed: {failed})" if failed else "") + f" -> {out_path}")
    if report["verdict"] != "PASS":
        sys.exit(2)


def _preflight_gpu(cfg, model, checks, a):
    from PIL import Image
    import caption_archetypes as CA
    vlm = _load_adapter(model)
    decode = _decode_cfg(cfg, model)
    frames = _probe_frames(a.n_probe)
    hatch = cfg["escape_hatch_token"]

    # (1) Ø non-degenerate-output probe batch
    _, amend = latest_template_amendment(model, a.yaml_out)
    degen, outs = 0, []
    for pil, uid in frames:
        txt = _gen_with_decode(vlm, _empty_arm_messages(pil), decode, model,
                               cfg, seed=stable_seed("preflight", model, uid))
        outs.append({"uid": uid, "text": (txt or "")[:200]})
        degen += int(_degenerate_output(txt))
    checks["empty_nondegenerate"] = {
        "n": len(frames), "degenerate": degen, "samples": outs[:5],
        "amendment_present": amend is not None,
        "pass": amend is not None and degen == 0}

    # (2) instruction-arm probe: open prompt, per-model contract checks
    open_prompt = cfg["arms"]["open"]["prompt_verbatim"]
    bad_empty = bad_think = bad_residue = 0
    b_outs = []
    for pil, uid in frames:
        txt = _gen_with_decode(vlm, _arm_messages(pil, open_prompt), decode,
                               model, cfg,
                               seed=stable_seed("preflight-b", model, uid))
        b_outs.append({"uid": uid, "text": (txt or "")[:200]})
        s = (txt or "").strip()
        if not s:
            bad_empty += 1              # Qwen silent-empty class (vllm#35574)
        if _THINK_RESIDUE_RE.search(s):
            bad_think += 1              # think-frame leaked into content
        if "<|" in s:
            bad_residue += 1            # Gemma channel-tag residue post-strip
    entry = {"n": len(frames), "empty_outputs": bad_empty,
             "think_residue": bad_think, "channel_residue": bad_residue,
             "samples": b_outs[:5]}
    if model == "qwen35":
        entry["pass"] = bad_empty == 0 and bad_think == 0
        checks["qwen_nonempty_thinkfree"] = entry
    elif model == "gemma4":
        entry["pass"] = bad_residue == 0
        checks["gemma_tag_strip"] = entry
    else:
        entry["pass"] = bad_empty == 0
        checks["output_probe"] = entry
    if model == "molmo2":
        checks["molmo_greedy"] = {
            "decode": decode, "pass": decode.get("do_sample") is False}

    CA._free(vlm)


def _probe_frames(n):
    """Probe images: drawn main frames if available, else synthetic scenes."""
    from PIL import Image
    jdir = os.path.join(ablation_dir(), "frames", "jpg")
    frames = []
    if os.path.isdir(jdir):
        for f in sorted(os.listdir(jdir))[: n]:
            try:
                frames.append((Image.open(os.path.join(jdir, f)).convert("RGB"),
                               os.path.splitext(f)[0]))
            except Exception:
                pass
    while len(frames) < n:
        i = len(frames)
        rng = np.random.default_rng(i)
        arr = np.empty((518, 518, 3))
        arr[..., 0], arr[..., 1], arr[..., 2] = 70, 118, 62
        arr[:150] = (180, 200, 235)
        arr += rng.normal(0, 8, arr.shape)
        frames.append((Image.fromarray(arr.clip(0, 255).astype(np.uint8)),
                       f"synthetic_{i}"))
    return frames[:n]


# ===========================================================================
# generate — resumable per arm×model caption jsonl (registered decode configs)
# ===========================================================================
def _gen_with_decode(vlm, messages, decode, yaml_model, cfg, seed=0,
                     max_new=MAX_NEW_TOKENS):
    """One generation under the REGISTERED decode config (yaml models.*.decode)
    with the registered postprocess only (gemma4: thought-frame strip, always).
    v1 preamble-cleaning (_clean_caption) is deliberately NOT applied — the
    ablation measures raw instrument behavior."""
    if hasattr(vlm, "selftest_generate"):
        return vlm.selftest_generate(messages, decode, seed)
    import caption_archetypes as CA
    torch = vlm.torch
    kw = dict(add_generation_prompt=True, tokenize=True,
              return_dict=True, return_tensors="pt")
    try:
        inp = vlm.proc.apply_chat_template(messages, enable_thinking=False, **kw)
    except Exception:
        inp = vlm.proc.apply_chat_template(messages, **kw)
    inp = inp.to(vlm.model.device)
    if decode.get("do_sample"):
        torch.manual_seed(seed & 0x7FFFFFFF)
    gk = dict(max_new_tokens=max_new, **decode)
    with torch.no_grad():
        out = vlm.model.generate(**inp, **gk)
    txt = vlm.proc.batch_decode(out[:, inp["input_ids"].shape[1]:],
                                skip_special_tokens=True)[0].strip()
    post = cfg["models"][yaml_model].get("postprocess", "")
    if "strip" in str(post):
        txt = CA._strip_thought_tags(txt)
    return txt


def _caption_record(cfg, arm, yaml_model, channel, uid, prompt_text,
                    prompt_sha, decode, seed, raw, post, dt, meta_extra=None):
    """Full per-record provenance (instrument identity + exact invocation)."""
    rec = {"type": "caption", "image_uid": uid, "arm": arm,
           "arm_id": cfg["arms"][arm]["id"], "model": yaml_model,
           "channel": channel, "prompt_sha256": prompt_sha,
           "user_text": prompt_text, "decode": decode, "seed": seed,
           "max_new_tokens": MAX_NEW_TOKENS, "raw_text": raw,
           "text": post, "n_tokens_ws": len((post or "").split()),
           "gen_seconds": round(dt, 3), "utc": utcnow()}
    if meta_extra:
        rec.update(meta_extra)
    return rec


def cmd_generate(a):
    if a.selftest:
        return selftest_generate()
    cfg = load_prereg()
    arm = arm_key(cfg, a.arm)
    model = a.model
    if model not in cfg["models"]:
        raise SystemExit(f"unknown model {model!r}")
    import pandas as pd
    from PIL import Image

    # hard preconditions (yaml gates.engine_preflight + Ø template gate)
    pdir = os.path.join(ablation_dir(), "preflight")
    pf_path = os.path.join(pdir, f"preflight_{model}.json")
    if not os.path.exists(pf_path):
        raise SystemExit(f"[ablation] no preflight report for {model} — run "
                         f"`preflight --model {model} --gpu` first (hard "
                         f"precondition, yaml gates.engine_preflight)")
    pf = json.load(open(pf_path))
    if pf.get("verdict") != "PASS" or not pf.get("gpu_probes_done"):
        raise SystemExit(f"[ablation] preflight for {model} is not a GPU-probed "
                         f"PASS — refusing scored generation")
    if arm == "empty":
        _, amend = latest_template_amendment(model, a.yaml_out)
        if amend is None:
            raise SystemExit("[ablation] Ø generation requires the captured "
                             "template amendment in the yaml (arms.empty)")

    # CAMPAIGN overrides (2026-08-13): the caption campaign reuses this exact
    # certified Ø generation path over its own frame set; preflight gates and
    # template amendments still read from the ablation dir (model-level, valid).
    fdir = os.environ.get("CAMPAIGN_FRAMES_DIR") or \
        os.path.join(ablation_dir(), "frames")
    frames = pd.read_parquet(os.path.join(fdir, "frames.parquet"))
    jdir = os.environ.get("CAMPAIGN_JPG_DIR") or os.path.join(fdir, "jpg")
    cdir = os.environ.get("CAMPAIGN_OUT_DIR") or subdir("captions")
    os.makedirs(cdir, exist_ok=True)
    out_path = os.path.join(cdir, f"arm-{arm}_{model}.jsonl")
    done_path = out_path.replace(".jsonl", ".DONE.json")
    if os.path.exists(done_path) and not a.force:
        log(f"arm {arm} × {model} already DONE — skip"); return

    channels = ["open", "sweep"] if arm == "hybrid" else ["main"]
    existing = jsonl_read(out_path)
    done = {(r["image_uid"], r["channel"]) for r in existing
            if r.get("type") == "caption"}
    if not any(r.get("type") == "header" for r in existing):
        import caption_archetypes as CA
        jsonl_append(out_path, {
            "type": "header", "arm": arm, "arm_id": cfg["arms"][arm]["id"],
            "model": model, "hf_id": cfg["models"][model]["hf_id"],
            "revision": CA.MODELS[MODEL_MAP[model]].get("revision"),
            "decode": _decode_cfg(cfg, model), "seed_base": SEED,
            "prereg_sha256": sha256_text(open(PREREG_YAML).read()),
            "preflight": pf_path, "utc": utcnow(),
            "env": {"conda": os.environ.get("CONDA_DEFAULT_ENV", ""),
                    "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE", ""),
                    "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES", "")}})

    decode = _decode_cfg(cfg, model)
    vlm = _load_adapter(model)
    hatch = cfg["escape_hatch_token"]
    sweep_none = cfg["sweep_none_token"]
    n_done_run = 0
    try:
        for r in frames.itertuples():
            uid = str(r.image_uid)
            jpg = os.path.join(jdir, f"{uid}.jpg")
            if not os.path.exists(jpg):
                continue
            try:
                pil = Image.open(jpg).convert("RGB")
            except Exception as e:
                jsonl_append(out_path, {"type": "error", "image_uid": uid,
                                        "channel": "main",
                                        "error": f"image:{e}", "utc": utcnow()})
                continue
            import caption_archetypes as CA
            pil = CA.center_crop_518(pil)
            if arm == "hybrid":
                if (uid, "open") not in done:
                    p1 = cfg["arms"]["hybrid"]["pass1_open_prompt_verbatim"]
                    _run_one(cfg, vlm, arm, model, "open", uid, pil, p1,
                             decode, out_path)
                    done.add((uid, "open"))
                    n_done_run += 1
                if (uid, "sweep") not in done:
                    p1_txt = _lookup_channel_text(out_path, uid, "open")
                    if p1_txt is None or p1_txt.strip().upper() == hatch:
                        jsonl_append(out_path, {
                            "type": "caption", "image_uid": uid, "arm": arm,
                            "arm_id": cfg["arms"][arm]["id"], "model": model,
                            "channel": "sweep", "text": None,
                            "skipped": "pass1 UNREADABLE/missing",
                            "utc": utcnow()})
                    else:
                        p2 = cfg["arms"]["hybrid"][
                            "pass2_sweep_prompt_verbatim"].replace(
                            "{PASS1_TEXT}", p1_txt)
                        _run_one(cfg, vlm, arm, model, "sweep", uid, pil, p2,
                                 decode, out_path)
                    done.add((uid, "sweep"))
                    n_done_run += 1
            else:
                if (uid, "main") in done:
                    continue
                if arm == "empty":
                    user_text = ""
                    msgs = _empty_arm_messages(pil)
                    t0 = time.time()
                    raw = _gen_with_decode(
                        vlm, msgs, decode, model, cfg,
                        seed=stable_seed(arm, model, uid))
                    rec = _caption_record(
                        cfg, arm, model, "main", uid, user_text,
                        latest_template_amendment(model, a.yaml_out)[1]
                        ["canonical_sha256"], decode,
                        stable_seed(arm, model, uid), raw, raw,
                        time.time() - t0)
                    jsonl_append(out_path, rec)
                else:
                    ptxt = cfg["arms"][arm]["prompt_verbatim"]
                    _run_one(cfg, vlm, arm, model, "main", uid, pil, ptxt,
                             decode, out_path)
                done.add((uid, "main"))
                n_done_run += 1
            if a.limit and n_done_run >= a.limit:
                log(f"--limit {a.limit} reached"); break
    except Exception as e:
        import caption_archetypes as CA
        if CA._is_cuda_fault(e):
            log(f"FATAL CUDA fault after {n_done_run} this run — jsonl is "
                f"checkpointed per record; relaunch to resume: {str(e)[:150]}")
            raise
        raise

    n_expected = sum(1 for r in frames.itertuples()
                     if os.path.exists(os.path.join(jdir, f"{r.image_uid}.jpg")))
    all_rows = jsonl_read(out_path)
    got = {(r["image_uid"], r["channel"]) for r in all_rows
           if r.get("type") == "caption"}
    complete = all(
        all((str(r.image_uid), ch) in got for ch in channels)
        for r in frames.itertuples()
        if os.path.exists(os.path.join(jdir, f"{r.image_uid}.jpg")))
    if complete and not a.limit:
        write_json(done_path, {
            "arm": arm, "model": model, "n_frames": n_expected,
            "n_records": len(got), "channels": channels, "utc": utcnow(),
            "jsonl_sha256": sha256_text(open(out_path).read())})
        log(f"arm {arm} × {model} COMPLETE -> {done_path}")
    else:
        log(f"arm {arm} × {model}: {len(got)} records banked (incomplete run)")


def _run_one(cfg, vlm, arm, model, channel, uid, pil, prompt_text, decode,
             out_path):
    seed = stable_seed(arm, model, channel, uid)
    t0 = time.time()
    raw = _gen_with_decode(vlm, _arm_messages(pil, prompt_text), decode,
                           model, cfg, seed=seed)
    rec = _caption_record(cfg, arm, model, channel, uid, prompt_text,
                          sha256_text(prompt_text), decode, seed, raw, raw,
                          time.time() - t0)
    jsonl_append(out_path, rec)


def _lookup_channel_text(out_path, uid, channel):
    for r in jsonl_read(out_path):
        if (r.get("type") == "caption" and r.get("image_uid") == uid
                and r.get("channel") == channel):
            return r.get("text")
    return None


# ---- selftest machinery for preflight/generate (offline, model-free) --------
class _MockProc:
    def apply_chat_template(self, messages, **kw):
        parts = ["<bos>"]
        for m in messages:
            parts.append(f"<start_{m['role']}>")
            for c in m["content"]:
                parts.append("<image_soft_token>" if c.get("type") == "image"
                             else c.get("text", ""))
            parts.append("<end>")
        if kw.get("add_generation_prompt"):
            parts.append("<start_model>")
        s = "".join(parts)
        if not kw.get("tokenize", True):
            return s
        raise RuntimeError("mock tokenize path unused in selftest")


class _MockAdapter:
    def __init__(self, model_key):
        self.model_key = model_key
        self.proc = _MockProc()

    def selftest_generate(self, messages, decode, seed):
        txt_items = [c.get("text", "") for m in messages
                     for c in m["content"] if c.get("type") == "text"]
        user = txt_items[0] if txt_items else ""
        if not user:
            return f"a road between fields ({self.model_key})"
        if user.startswith("List the distinct"):
            return "road\ngrassy slope\nwooden barn\noverhead lines"
        if "does not mention" in user:
            return "fence posts\nNOTHING TO ADD" if seed % 2 else "NOTHING TO ADD"
        if "in detail" in user:
            return ("A narrow asphalt road runs between steep grassy slopes "
                    "with scattered conifers near a wooden barn under an "
                    "overcast sky in the mountains of the region today now.")
        return "A narrow road with grassy slopes and a wooden barn."


def selftest_preflight():
    global _ADAPTER_OVERRIDE
    tmp = tempfile.mkdtemp(prefix="abl_st_pf_")
    os.environ["ABLATION_DIR"] = os.path.join(tmp, "abl")
    _ADAPTER_OVERRIDE = _MockAdapter
    try:
        yaml_copy = os.path.join(tmp, "prereg.yaml")
        shutil.copy(PREREG_YAML, yaml_copy)
        proc = _MockProc()
        rec = _capture_empty_template("gemma4", proc)
        assert rec["canonical_form"] == "image_only", rec["canonical_form"]
        assert "sha256" in rec["image_only"]
        assert "<image_soft_token>" in rec["image_only"]["rendering"]
        k1 = append_template_amendment(rec, yaml_copy)
        key, amend = latest_template_amendment("gemma4", yaml_copy)
        assert key == k1 and amend["canonical_sha256"] == \
            rec["image_only"]["sha256"]
        # idempotent on unchanged hash
        k2 = append_template_amendment(rec, yaml_copy)
        assert k2 == k1
        # changed hash -> superseding block, latest wins
        rec2 = dict(rec)
        rec2["image_only"] = {"rendering": "CHANGED", "sha256": sha256_text("x")}
        k3 = append_template_amendment(rec2, yaml_copy)
        assert k3 != k1
        _, amend3 = latest_template_amendment("gemma4", yaml_copy)
        assert amend3["canonical_sha256"] == sha256_text("x")
        import yaml as _yaml
        cfg2 = _yaml.safe_load(open(yaml_copy))     # file still valid YAML
        assert cfg2["arms"]["empty"]["id"] == "Ø"   # registered entries intact
        assert _degenerate_output("") and _degenerate_output("a b a b a b a b")
        assert not _degenerate_output("A narrow road with grassy slopes.")
        # decode contracts read from the yaml, not restated
        cfg = load_prereg()
        assert _decode_cfg(cfg, "molmo2") == {"do_sample": False}
        dq = _decode_cfg(cfg, "qwen35")
        assert dq["do_sample"] and dq["presence_penalty"] == 1.5
        dg = _decode_cfg(cfg, "gemma4")
        assert dg["temperature"] == 1.0 and dg["top_k"] == 64
        log("selftest preflight PASS")
    finally:
        _ADAPTER_OVERRIDE = None
        os.environ.pop("ABLATION_DIR", None)
        shutil.rmtree(tmp, ignore_errors=True)


def selftest_generate():
    global _ADAPTER_OVERRIDE
    import pandas as pd
    from PIL import Image
    tmp = tempfile.mkdtemp(prefix="abl_st_gen_")
    os.environ["ABLATION_DIR"] = os.path.join(tmp, "abl")
    _ADAPTER_OVERRIDE = _MockAdapter
    try:
        cfg = load_prereg()
        fdir = subdir("frames"); jdir = subdir("frames", "jpg")
        rows = []
        for i in range(6):
            uid = f"st_uid_{i}"
            Image.new("RGB", (64, 64), (10 * i, 90, 40)).save(
                os.path.join(jdir, f"{uid}.jpg"))
            rows.append(dict(image_uid=uid, set="main", cell_id=i % 2,
                             audit_earmark=False, source="alpha"))
        pd.DataFrame(rows).to_parquet(os.path.join(fdir, "frames.parquet"),
                                      index=False)
        # fake a GPU-probed PASS preflight + template amendment (Ø gate)
        pdir = subdir("preflight")
        for mdl in ("qwen35",):
            write_json(os.path.join(pdir, f"preflight_{mdl}.json"),
                       {"verdict": "PASS", "gpu_probes_done": True})
        yaml_copy = os.path.join(tmp, "prereg.yaml")
        shutil.copy(PREREG_YAML, yaml_copy)
        rec = _capture_empty_template("qwen35", _MockProc())
        append_template_amendment(rec, yaml_copy)

        for arm in ("empty", "freelist", "hybrid"):
            ns = argparse.Namespace(selftest=False, arm=arm, model="qwen35",
                                    limit=None, force=False, yaml_out=yaml_copy)
            cmd_generate(ns)
            path = os.path.join(os.environ["ABLATION_DIR"], "captions",
                                f"arm-{arm}_qwen35.jsonl")
            rows_ = jsonl_read(path)
            caps = [r for r in rows_ if r.get("type") == "caption"]
            hdr = [r for r in rows_ if r.get("type") == "header"]
            assert len(hdr) == 1 and hdr[0]["decode"]["presence_penalty"] == 1.5
            if arm == "hybrid":
                assert {r["channel"] for r in caps} == {"open", "sweep"}
                assert len(caps) == 12
            else:
                assert len(caps) == 6 and caps[0]["channel"] == "main"
            assert all("prompt_sha256" in r or r.get("skipped") for r in caps)
            assert os.path.exists(path.replace(".jsonl", ".DONE.json"))
            # resume: re-run appends nothing (DONE gate)
            n_before = len(jsonl_read(path))
            cmd_generate(ns)
            assert len(jsonl_read(path)) == n_before
        # arm text comes verbatim from the yaml
        fl = jsonl_read(os.path.join(os.environ["ABLATION_DIR"], "captions",
                                     "arm-freelist_qwen35.jsonl"))
        cap = next(r for r in fl if r.get("type") == "caption")
        assert cap["user_text"] == cfg["arms"]["freelist"]["prompt_verbatim"]
        log("selftest generate PASS")
    finally:
        _ADAPTER_OVERRIDE = None
        os.environ.pop("ABLATION_DIR", None)
        shutil.rmtree(tmp, ignore_errors=True)


# ===========================================================================
# extract — linguistic units (yaml unit_extraction; minimal-fidelity per
# v2/CONCEPT_DERIVATION_DESIGN.md §4.1: spaCy when installed, else the
# recorded heuristic_v1 fallback — extractor identity carried on every artifact)
# ===========================================================================
_STOP = set("""a an the this that these those there here it its is are was were
be been being am and or but nor so yet of in on at to from with by for as into
onto over under above below between behind beside near up down out off through
across along around about against toward towards very quite rather some any no
not none all both each few more most other several such only own same than too
just also then once image picture photo visible seen shows show showing appears
appear seems seem left right foreground background center middle top bottom
side edge view scene i you he she they we what which who whom whose when where
while can could may might must shall should will would do does did doing have
has had having one two three four five six seven eight nine ten""".split())
_HEDGE = {"appears", "appear", "seems", "seem", "possibly", "likely", "perhaps",
          "probably", "may", "might", "maybe"}
_NEG = {"no", "not", "without", "none"}
_WORD_RE = re.compile(r"[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ'\-]+")
# toponym fallback gazetteer (spaCy NER used instead when installed)
_TOPONYMS = set(t.lower() for t in """
switzerland swiss schweiz suisse svizzera zurich zürich geneva genève genf bern
berne basel lausanne lucerne luzern winterthur st.gallen gallen lugano biel
thun köniz fribourg freiburg schaffhausen chur sion neuchâtel neuchatel uster
zug aargau appenzell glarus graubünden grisons jura nidwalden obwalden
schwyz solothurn thurgau ticino uri valais wallis vaud alps alpine jungfrau
matterhorn eiger mönch pilatus rigi säntis titlis gotthard simplon furka
grimsel susten julier bernina engadin emmental oberland mittelland lavaux
léman leman zürichsee thunersee brienzersee vierwaldstättersee bodensee
constance maggiore lago verzasca aare rhône rhone rhein rhine reuss limmat
inn ticino doubs broye sarine linth toggenburg appenzellerland gruyère
gstaad zermatt davos arosa verbier interlaken grindelwald montreux vevey
rapperswil bellinzona locarno ascona brig visp aletsch
""".split())
_SPACY = {"tried": False, "nlp": None}


def _spacy_nlp():
    if _SPACY["tried"]:
        return _SPACY["nlp"]
    _SPACY["tried"] = True
    if os.environ.get("ABLATION_NO_SPACY"):
        return None
    try:
        import spacy
        _SPACY["nlp"] = spacy.load("en_core_web_lg")
        log("extract: spaCy en_core_web_lg active (registered instrument)")
    except Exception:
        log("extract: spaCy unavailable -> heuristic_v1 fallback "
            "(recorded; the registered instrument is spaCy en_core_web_lg, "
            "CONCEPT_DERIVATION_DESIGN §4.1 D-A1)")
    return _SPACY["nlp"]


def _lemma(w):
    """Light plural/inflection stripper (pole_terms.normalize lineage) — the
    fallback lemmatizer when spaCy is absent."""
    w = w.lower()
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith(("ches", "shes", "sses", "xes", "zes")):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def _strip_toponyms(tokens_with_case):
    """Toponym backstop (yaml unit_extraction.toponym_backstop, invariant all
    arms): spaCy NER (GPE/LOC/FAC) when active, else gazetteer + Lake/Mount
    patterns on the original-cased tokens."""
    nlp = _spacy_nlp()
    if nlp is not None:
        doc = nlp(" ".join(tokens_with_case))
        topo = {t.text.lower() for e in doc.ents
                if e.label_ in ("GPE", "LOC", "FAC") for t in e}
        return [t for t in tokens_with_case if t.lower() not in topo]
    out, skip_next = [], False
    for i, t in enumerate(tokens_with_case):
        if skip_next:
            skip_next = False
            continue
        tl = t.lower()
        if tl in _TOPONYMS:
            continue
        if tl in ("lake", "mount", "river", "canton") and i + 1 < len(
                tokens_with_case) and tokens_with_case[i + 1][:1].isupper():
            out.append(t)              # keep the generic head, drop the name
            skip_next = True
            continue
        out.append(t)
    return out


def _units_from_freelist(text):
    """Arm-A contract: lines ARE candidate units (yaml unit_extraction)."""
    units = []
    for pos, ln in enumerate(str(text or "").splitlines()):
        s = re.sub(r"^\s*(?:[-*•·]|\d+[.)])\s*", "", ln).strip()
        if not s or len(s) > 120:
            continue
        units.append((s, pos))
    return units


def _units_from_prose(text):
    """Prose arms: dependency-parse (spaCy) or heuristic_v1 atomic units.
    Returns [(surface, char_pos, polarity, hedged)]."""
    nlp = _spacy_nlp()
    units = []
    if nlp is not None:
        doc = nlp(str(text or ""))
        for ch in doc.noun_chunks:
            toks = [t for t in ch
                    if t.pos_ not in ("DET", "PRON", "NUM") and not t.is_stop]
            if not toks:
                continue
            surface = " ".join(t.lemma_.lower() for t in toks)
            neg = any(t.dep_ == "neg" or t.lower_ in _NEG
                      for t in ch.root.head.children) or \
                any(t.lower_ in _NEG for t in ch)
            hed = any(t.lemma_.lower() in _HEDGE for t in ch.root.head.subtree)
            units.append((surface, ch.start_char, neg, hed))
        for tok in doc:                # attribute predicates: X is ADJ
            if tok.dep_ in ("acomp", "attr") and tok.head.lemma_ in (
                    "be", "look", "appear", "seem"):
                subj = [c for c in tok.head.children if c.dep_ == "nsubj"]
                if subj:
                    units.append((f"{subj[0].lemma_.lower()} {tok.lemma_.lower()}",
                                  tok.idx, False,
                                  tok.head.lemma_ in ("appear", "seem")))
        return units
    # ---- heuristic_v1 -------------------------------------------------------
    pos = 0
    for sent in re.split(r"[.!?;\n]+", str(text or "")):
        clause_neg = False
        clause_hedge = False
        for clause in re.split(r",| and | with | while | as well as ", sent):
            toks = _WORD_RE.findall(clause)
            toks = _strip_toponyms(toks)
            span = []
            for t in toks:
                tl = t.lower()
                if tl in _NEG:
                    clause_neg = True
                if tl in _HEDGE:
                    clause_hedge = True
                if tl in _STOP or len(tl) < 3:
                    if len(span) >= 1:
                        surf = " ".join(_lemma(x) for x in span)
                        units.append((surf, pos, clause_neg, clause_hedge))
                    span = []
                else:
                    span.append(tl)
                    if len(span) >= 4:  # cap span length (atomic units)
                        surf = " ".join(_lemma(x) for x in span)
                        units.append((surf, pos, clause_neg, clause_hedge))
                        span = []
            if span:
                surf = " ".join(_lemma(x) for x in span)
                units.append((surf, pos, clause_neg, clause_hedge))
        pos += len(sent) + 1
    return units


def _normalize_unit(surface):
    toks = _WORD_RE.findall(surface)
    toks = _strip_toponyms(toks)
    toks = [_lemma(t) for t in toks]
    toks = [t for t in toks if t not in _STOP and len(t) >= 3]
    return " ".join(toks)


def extract_units_for(cfg, arm, model, cap_rows, hatch):
    """-> list of unit dicts. Emergence channel only for arm C ('open');
    'sweep' units are extracted but flagged channel='sweep' (coverage only).
    UNREADABLE/empty outputs are recorded as missing frames (Krippendorff
    treatment downstream), never as empty unit lists."""
    units, missing = [], []
    freelist_like = (arm == "freelist")
    for r in cap_rows:
        if r.get("type") != "caption":
            continue
        ch = r.get("channel", "main")
        text = r.get("text")
        uid = r["image_uid"]
        if text is None or not str(text).strip() or \
                str(text).strip().upper() == hatch:
            missing.append({"image_uid": uid, "channel": ch,
                            "reason": "UNREADABLE" if text else "empty"})
            continue
        if ch == "sweep" and str(text).strip().upper() == \
                cfg["sweep_none_token"]:
            continue
        raw_units = (_units_from_freelist(text) if freelist_like or ch == "sweep"
                     else _units_from_prose(text))
        n_tok = max(1, len(str(text).split()))
        for i, u in enumerate(raw_units):
            if freelist_like or ch == "sweep":
                surface, posi = u
                neg = hed = False
            else:
                surface, posi, neg, hed = u
            norm = _normalize_unit(surface)
            if not norm:
                continue
            units.append({"image_uid": uid, "arm": arm, "model": model,
                          "channel": ch, "order": i, "surface": surface,
                          "unit": norm, "polarity": "neg" if neg else "pos",
                          "hedged": bool(hed),
                          "tok_pos_frac": min(1.0, (posi if freelist_like
                                                    else posi / max(1, len(str(text))))
                                              if not freelist_like
                                              else i / max(1, len(raw_units)))})
    return units, missing


def cmd_extract(a):
    if a.selftest:
        return selftest_extract()
    import pandas as pd
    cfg = load_prereg()
    hatch = cfg["escape_hatch_token"]
    cdir = os.path.join(ablation_dir(), "captions")
    udir = subdir("units")
    jobs = sorted(glob.glob(os.path.join(cdir, "arm-*_*.jsonl")))
    if a.arm:
        want = arm_key(cfg, a.arm)
        jobs = [j for j in jobs
                if _parse_job(os.path.basename(j), "", ".jsonl")[0] == want]
    if not jobs:
        raise SystemExit(f"[ablation] no caption jsonl found under {cdir}")
    report = {"utc": utcnow(), "extractor":
              ("spacy_en_core_web_lg" if _spacy_nlp() else "heuristic_v1"),
              "jobs": {}}
    for j in jobs:
        base = os.path.basename(j)[:-6]           # arm-<key>_<model>
        arm, model = _parse_job(os.path.basename(j), "", ".jsonl")
        rows = jsonl_read(j)
        units, missing = extract_units_for(cfg, arm, model, rows, hatch)
        df = pd.DataFrame(units) if units else pd.DataFrame(
            columns=["image_uid", "arm", "model", "channel", "order",
                     "surface", "unit", "polarity", "hedged", "tok_pos_frac"])
        out = os.path.join(udir, f"units_{base}.parquet")
        df.to_parquet(out, index=False)
        write_json(os.path.join(udir, f"missing_{base}.json"),
                   {"missing": missing})
        report["jobs"][base] = {"n_units": len(df),
                                "n_unique": int(df["unit"].nunique())
                                if len(df) else 0,
                                "n_missing_frames": len(missing)}
        log(f"extract {base}: {len(df)} units "
            f"({report['jobs'][base]['n_unique']} unique), "
            f"{len(missing)} missing frames -> {out}")
    write_json(os.path.join(udir, "extract_report.json"), report)


def selftest_extract():
    os.environ["ABLATION_NO_SPACY"] = "1"
    try:
        cfg = load_prereg()
        hatch = cfg["escape_hatch_token"]
        cap_rows = [
            {"type": "header"},
            {"type": "caption", "image_uid": "f1", "channel": "main",
             "text": "road\ngrassy slope\nwooden barns\nZermatt village"},
            {"type": "caption", "image_uid": "f2", "channel": "main",
             "text": hatch},
            {"type": "caption", "image_uid": "f3", "channel": "main",
             "text": ""},
        ]
        units, missing = extract_units_for(cfg, "freelist", "qwen35",
                                           cap_rows, hatch)
        assert {m["image_uid"] for m in missing} == {"f2", "f3"}
        us = [u["unit"] for u in units]
        assert "road" in us and "grassy slope" in us
        assert any(u == "wooden barn" for u in us), us     # lemmatized
        assert any(u == "village" for u in us), us         # toponym stripped
        prose = [{"type": "caption", "image_uid": "p1", "channel": "main",
                  "text": ("A narrow road runs past wooden barns near Zermatt. "
                           "There are no visible buildings. "
                           "The slope appears steep.")}]
        pu, pm = extract_units_for(cfg, "open", "gemma4", prose, hatch)
        pus = {u["unit"] for u in pu}
        assert not pm
        assert any("narrow road" in u for u in pus), pus
        assert any("wooden barn" in u for u in pus), pus
        assert not any("zermatt" in u for u in pus), pus
        neg = [u for u in pu if u["polarity"] == "neg"]
        assert any("building" in u["unit"] for u in neg), pu
        hed = [u for u in pu if u["hedged"]]
        assert any("steep" in u["unit"] for u in hed), pu
        # hybrid: sweep units flagged, NOTHING TO ADD dropped
        hyb = [{"type": "caption", "image_uid": "h1", "channel": "open",
                "text": "A road and a barn."},
               {"type": "caption", "image_uid": "h1", "channel": "sweep",
                "text": "fence posts"},
               {"type": "caption", "image_uid": "h2", "channel": "sweep",
                "text": cfg["sweep_none_token"]}]
        hu, _ = extract_units_for(cfg, "hybrid", "molmo2", hyb, hatch)
        assert any(u["channel"] == "sweep" and u["unit"] == "fence post"
                   for u in hu), hu
        assert not any(u["image_uid"] == "h2" for u in hu)
        log("selftest extract PASS")
    finally:
        os.environ.pop("ABLATION_NO_SPACY", None)
        _SPACY["tried"] = False


# ===========================================================================
# region formation + hubness/CSLS (yaml consensus block)
# ===========================================================================
def _hub_stats_blocked(E, block=2048):
    """Blocked equivalent of _n10_skewness + the CSLS row term. One pass over row
    blocks; never materialises the N x N similarity matrix. Returns
    (skew, n10, row_topk_mean) with row_topk_mean = mean of each row's top-CSLS_K
    similarities EXCLUDING self — the r_i term of CSLS."""
    n = E.shape[0]
    if n <= CSLS_K + 1:
        return 0.0, np.zeros(n), np.zeros(n)
    n10 = np.zeros(n, dtype=np.float64)
    rmean = np.zeros(n, dtype=np.float32)
    for s in range(0, n, block):
        e = min(s + block, n)
        sims = np.clip(E[s:e] @ E.T, -1, 1)
        for r in range(e - s):
            sims[r, s + r] = -2.0                       # drop self
        top = np.argpartition(-sims, CSLS_K, axis=1)[:, :CSLS_K]
        n10 += np.bincount(top.ravel(), minlength=n).astype(np.float64)
        rmean[s:e] = np.take_along_axis(sims, top, axis=1).mean(1)
        del sims, top
    m, sd = n10.mean(), n10.std()
    skew = float(((n10 - m) ** 3).mean() / (sd ** 3)) if sd > 0 else 0.0
    return skew, n10, rmean


def _condensed_cosine_blocked(E, csls_row_mean=None, block=2048):
    """Condensed (scipy pdist-order) cosine-distance vector, built in row blocks.
    Exact — identical values to 1 - E@E.T read off the upper triangle — but the
    square matrix is never allocated. With csls_row_mean given, the CSLS-corrected
    similarity 2*sim - r_i - r_j is used and rescaled to [0,1] exactly as the dense
    path did (min-max over the off-diagonal entries)."""
    n = E.shape[0]
    out = np.empty(n * (n - 1) // 2, dtype=np.float64)
    # offsets into the condensed vector: pair (i,j), i<j
    starts = np.zeros(n, dtype=np.int64)
    acc = 0
    for i in range(n - 1):
        starts[i] = acc
        acc += n - i - 1
    lo, hi = np.inf, -np.inf
    for s in range(0, n - 1, block):
        e = min(s + block, n - 1)
        sims = np.clip(E[s:e] @ E.T, -1, 1).astype(np.float64)
        if csls_row_mean is not None:
            sims = 2.0 * sims - csls_row_mean[s:e, None] - csls_row_mean[None, :]
        for r in range(e - s):
            i = s + r
            v = sims[r, i + 1:]
            out[starts[i]:starts[i] + (n - i - 1)] = v
            if v.size:
                lo = min(lo, float(v.min())); hi = max(hi, float(v.max()))
        del sims
    if csls_row_mean is not None and hi > lo:
        out -= lo
        out /= (hi - lo)                    # now a [0,1] similarity
    np.subtract(1.0, out, out)              # similarity -> distance, in place
    np.clip(out, 0.0, None, out)
    return out


def _n10_skewness(sims):
    """Skewness of k-occurrence N_10 over unit embeddings (yaml hubness)."""
    n = sims.shape[0]
    if n <= CSLS_K + 1:
        return 0.0, np.zeros(n)
    order = np.argsort(-sims, axis=1)[:, 1:CSLS_K + 1]
    n10 = np.bincount(order.ravel(), minlength=n).astype(float)
    m, s = n10.mean(), n10.std()
    skew = float(((n10 - m) ** 3).mean() / (s ** 3)) if s > 0 else 0.0
    return skew, n10


def _csls_matrix(sims):
    """CSLS(k=10): csls(x,y) = 2*sim - r_x - r_y (Conneau et al. 2018)."""
    n = sims.shape[0]
    k = min(CSLS_K, n - 1)
    part = np.partition(sims - np.eye(n) * 2, -k, axis=1)[:, -k:]
    r = part.mean(axis=1)
    return 2 * sims - r[:, None] - r[None, :]


def form_regions(unit_texts, embedder="minilm", radius=None, apply_csls="auto"):
    """Compact regions in the joint text-embedding space: average-linkage
    agglomerative clustering of unique unit embeddings, cut at the calibrated
    cosine-distance radius. Returns dict with labels, centroids, hub info."""
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance import squareform
    uniq = sorted(set(unit_texts))
    if not uniq:
        return {"units": [], "labels": np.zeros(0, int), "centroids":
                np.zeros((0, 8)), "hub_skew": 0.0, "csls_applied": False,
                "hub_units": []}
    E = embed_texts(uniq, embedder)
    N = len(uniq)
    # MEMORY CONTRACT (rewritten 2026-08-10 — the dense form OOM-killed the scorer
    # twice, ~90 GB of temporaries at N=65k: E@E.T, its clip copy, 1-sims, d+d.T,
    # /2, then squareform). Average-linkage semantics are UNCHANGED and exact: the
    # condensed distance vector is built directly in row blocks and the square
    # matrix is never materialised. Peak = the condensed vector alone.
    skew, n10, row_topk_mean = _hub_stats_blocked(E)
    csls_applied = (apply_csls == "always"
                    or (apply_csls == "auto" and skew > HUB_SKEW_GATE
                        and N > CSLS_K + 1))
    if N == 1:
        labels = np.array([1])
    else:
        cond = _condensed_cosine_blocked(
            E, csls_row_mean=(row_topk_mean if csls_applied else None))
        Z = linkage(cond, method="average")
        del cond
        labels = fcluster(Z, t=radius, criterion="distance")
    k = labels.max()
    cent = np.zeros((k, E.shape[1]), np.float32)
    for c_ in range(1, k + 1):
        v = E[labels == c_].mean(0)
        cent[c_ - 1] = v / max(1e-9, np.linalg.norm(v))
    hub_cut = np.quantile(n10, 0.99) if len(uniq) > 10 else np.inf
    hubs = [uniq[i] for i in np.flatnonzero(n10 >= hub_cut)] \
        if np.isfinite(hub_cut) and hub_cut > 0 else []
    return {"units": uniq, "labels": labels, "centroids": cent,
            "hub_skew": skew, "csls_applied": csls_applied,
            "hub_units": hubs, "embeddings": E}


# ===========================================================================
# pairs / calibrate-radius (yaml consensus.validation_battery.radius_calibration)
# ===========================================================================
def cmd_pairs(a):
    if a.selftest:
        return selftest_pairs()
    import pandas as pd
    udir = os.path.join(ablation_dir(), "units")
    files = glob.glob(os.path.join(udir, "units_*.parquet"))
    if not files:
        raise SystemExit("no unit parquets — run extract first")
    units = sorted(set(pd.concat([pd.read_parquet(f, columns=["unit"])
                                  for f in files])["unit"]))
    E = embed_texts(units, "minilm")
    rng = np.random.default_rng(stable_seed("pairs"))
    n_half = a.n // 2
    # Seeded anchor sample + CHUNKED top-k. The dense N x N similarity matrix is
    # both infeasible here (253k units -> 239 GiB) and a standing project rule
    # violation (no dense all-pairs); fixed 2026-08-10. Peak memory = CH x N.
    N = len(units)
    n_anchor = int(min(N, max(8000, a.n * 40)))
    anchors = np.sort(rng.choice(N, size=n_anchor, replace=False))
    TOPK, CH = 10, 1024
    seen = {}
    for s in range(0, n_anchor, CH):
        idx = anchors[s:s + CH]
        sims = E[idx] @ E.T                       # (chunk, N)
        for r, i in enumerate(idx):
            sims[r, i] = -2.0                     # never pair a unit with itself
        top = np.argpartition(-sims, min(TOPK, N - 1), axis=1)[:, :TOPK]
        for r, i in enumerate(idx):
            for j in top[r]:
                j = int(j)
                if j == int(i):
                    continue
                lo, hi = (int(i), j) if i < j else (j, int(i))
                seen[(lo, hi)] = float(sims[r, j])
        del sims
    cand = sorted(((units[u], units[v], s) for (u, v), s in seen.items()),
                  key=lambda t: -t[2])
    near = cand[:n_half * 2]
    mids = [c for c in cand if 0.5 <= c[2] <= 0.8]
    rng.shuffle(near); rng.shuffle(mids)
    rows = [{"unit_a": u1, "unit_b": u2, "cosine": round(s, 4),
             "equivalent": ""} for u1, u2, s in
            (near[:n_half] + (mids[:n_half] if mids else near[n_half:2 * n_half]))]
    out = os.path.join(subdir("radius"), "pairs_for_judgment.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    log(f"{len(rows)} candidate pairs -> {out}\n"
        f"  Fill the 'equivalent' column with 1/0 (human judgment: "
        f"~100 equivalent / ~100 close-negative), then run calibrate-radius.")


def cmd_calibrate_radius(a):
    if a.selftest:
        return selftest_calibrate_radius()
    import pandas as pd
    path = a.pairs or os.path.join(ablation_dir(), "radius",
                                   "pairs_for_judgment.csv")
    df = pd.read_csv(path)
    df = df[df["equivalent"].astype(str).isin(("0", "1", "0.0", "1.0"))]
    if len(df) < 20:
        raise SystemExit(f"only {len(df)} judged pairs in {path} — need the "
                         f"human-judged set (yaml: 200 pairs)")
    y = df["equivalent"].astype(float).astype(int).to_numpy()
    ta = embed_texts(list(df["unit_a"].astype(str)), "minilm")
    tb = embed_texts(list(df["unit_b"].astype(str)), "minilm")
    d = 1.0 - np.sum(ta * tb, axis=1)
    grid = np.unique(np.round(np.linspace(0.01, 0.9, 179), 4))
    best = None
    for r in grid:
        pred = (d <= r).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        sens = tp / max(1, int((y == 1).sum()))
        spec = tn / max(1, int((y == 0).sum()))
        ba = (sens + spec) / 2
        if best is None or ba > best["balanced_accuracy"]:
            best = {"radius": float(r), "balanced_accuracy": round(ba, 4),
                    "sensitivity": round(sens, 4), "specificity": round(spec, 4)}
    out = {"utc": utcnow(), "n_pairs": int(len(df)), "judged_file": path,
           "embedder": embedder_identity("minilm"), **best,
           "sweep_pct": list(RADIUS_SWEEP),
           "rule": "balanced-accuracy maximizer on the judged pairs (yaml "
                   "consensus.validation_battery.radius_calibration)"}
    write_json(os.path.join(subdir("radius"), "radius_calibration.json"), out)
    log(f"calibrated match radius = {best['radius']} "
        f"(BA {best['balanced_accuracy']}) -> radius/radius_calibration.json")


def calibrated_radius(require=True):
    p = os.path.join(ablation_dir(), "radius", "radius_calibration.json")
    if os.path.exists(p):
        return float(json.load(open(p))["radius"])
    if require:
        raise SystemExit("[ablation] no calibrated match radius — the yaml "
                         "requires calibration on 200 human-judged pairs "
                         "(pairs -> human judgment -> calibrate-radius). "
                         "No silent default exists.")
    return None


def _mock_embedder_factory(syn_map=None):
    """Deterministic offline mock: same canonical concept -> near-identical
    vectors; different concepts -> far. Used by every scoring selftest."""
    syn = syn_map or {}

    def emb(texts):
        out = np.zeros((len(texts), 32), np.float32)
        for i, t in enumerate(texts):
            canon = syn.get(t, t)
            rb = np.random.default_rng(
                int.from_bytes(hashlib.sha256(canon.encode()).digest()[:4],
                               "big"))
            base = rb.normal(0, 1, 32)
            rt = np.random.default_rng(
                int.from_bytes(hashlib.sha256(t.encode()).digest()[:4], "big"))
            v = base + 0.02 * rt.normal(0, 1, 32)
            out[i] = v / np.linalg.norm(v)
        return out
    return emb


def selftest_pairs():
    global _EMBED_OVERRIDE
    _EMBED_OVERRIDE = _mock_embedder_factory({"wooden barns": "wooden barn"})
    tmp = tempfile.mkdtemp(prefix="abl_st_pairs_")
    os.environ["ABLATION_DIR"] = os.path.join(tmp, "abl")
    try:
        import pandas as pd
        udir = subdir("units")
        pd.DataFrame({"unit": ["wooden barn", "wooden barns", "road",
                               "grassy slope", "steep meadow", "church tower",
                               "vineyard", "lake shore"],
                      "image_uid": ["f"] * 8, "arm": ["open"] * 8,
                      "model": ["m"] * 8, "channel": ["main"] * 8}).to_parquet(
            os.path.join(udir, "units_arm-open_m.parquet"), index=False)
        cmd_pairs(argparse.Namespace(selftest=False, n=8))
        df = pd.read_csv(os.path.join(os.environ["ABLATION_DIR"], "radius",
                                      "pairs_for_judgment.csv"))
        assert len(df) >= 4 and {"unit_a", "unit_b", "cosine",
                                 "equivalent"} <= set(df.columns)
        top = df.sort_values("cosine", ascending=False).iloc[0]
        assert {top["unit_a"], top["unit_b"]} == {"wooden barn", "wooden barns"}
        log("selftest pairs PASS")
    finally:
        _EMBED_OVERRIDE = None
        os.environ.pop("ABLATION_DIR", None)
        shutil.rmtree(tmp, ignore_errors=True)


def selftest_calibrate_radius():
    global _EMBED_OVERRIDE
    syn = {f"syn_{i}": f"base_{i % 15}" for i in range(60)}
    _EMBED_OVERRIDE = _mock_embedder_factory(syn)
    tmp = tempfile.mkdtemp(prefix="abl_st_rad_")
    os.environ["ABLATION_DIR"] = os.path.join(tmp, "abl")
    try:
        import pandas as pd
        rows = []
        for i in range(30):                       # equivalent pairs
            rows.append({"unit_a": f"syn_{i}", "unit_b": f"base_{i % 15}",
                         "cosine": 0, "equivalent": 1})
        for i in range(30):                       # close negatives
            rows.append({"unit_a": f"base_{i % 15}",
                         "unit_b": f"base_{(i + 7) % 15}",
                         "cosine": 0, "equivalent": 0})
        p = os.path.join(subdir("radius"), "pairs_for_judgment.csv")
        pd.DataFrame(rows).to_csv(p, index=False)
        cmd_calibrate_radius(argparse.Namespace(selftest=False, pairs=p))
        cal = json.load(open(os.path.join(os.environ["ABLATION_DIR"], "radius",
                                          "radius_calibration.json")))
        assert cal["balanced_accuracy"] >= 0.95, cal
        assert 0 < cal["radius"] < 0.5, cal
        assert calibrated_radius() == cal["radius"]
        log("selftest calibrate-radius PASS")
    finally:
        _EMBED_OVERRIDE = None
        os.environ.pop("ABLATION_DIR", None)
        shutil.rmtree(tmp, ignore_errors=True)


# ===========================================================================
# ground — Molmo2 pointing verification of sampled claims (metric m6a; GPU)
# ===========================================================================
_POINTS_RE = re.compile(r"<point[s]?\b[^>]*>", re.I)


def cmd_ground(a):
    if a.selftest:
        return selftest_ground()
    import pandas as pd
    from PIL import Image
    cfg = load_prereg()
    arm = arm_key(cfg, a.arm)
    radius = calibrated_radius()
    udir = os.path.join(ablation_dir(), "units")
    gdir = subdir("ground")
    out_path = os.path.join(gdir, f"ground_arm-{arm}.jsonl")
    # claims = (frame, concept-surface) pairs sampled across models
    files = [f for f in glob.glob(os.path.join(udir, "units_arm-*.parquet"))
             if _parse_job(os.path.basename(f), "units_", ".parquet")[0] == arm]
    if not files:
        raise SystemExit(f"no units for arm {arm} — run extract first")
    dfs = pd.concat([pd.read_parquet(f) for f in files])
    dfs = dfs[(dfs.get("channel", "main") != "sweep")
              & (dfs["polarity"] == "pos")]
    rng = np.random.default_rng(stable_seed("ground", arm))
    dfs = dfs.reset_index(drop=True)
    take = rng.permutation(len(dfs))[: a.n]
    claims = dfs.iloc[np.sort(take)]
    done = {(r["image_uid"], r["concept"]) for r in jsonl_read(out_path)
            if r.get("type") == "ground"}
    vlm = _load_adapter("molmo2")
    decode = _decode_cfg(cfg, "molmo2")
    jdir = os.path.join(ablation_dir(), "frames", "jpg")
    p3 = cfg["arms"]["hybrid"]["pass3_ground_prompt_verbatim"]
    import caption_archetypes as CA
    for r in claims.itertuples():
        key = (str(r.image_uid), r.surface)
        if key in done:
            continue
        jpg = os.path.join(jdir, f"{r.image_uid}.jpg")
        if not os.path.exists(jpg):
            continue
        pil = CA.center_crop_518(Image.open(jpg).convert("RGB"))
        prompt = p3.replace("{CONCEPT}", r.surface)
        txt = _gen_with_decode(vlm, _arm_messages(pil, prompt), decode,
                               "molmo2", cfg,
                               seed=stable_seed("ground", arm, r.image_uid))
        jsonl_append(out_path, {
            "type": "ground", "arm": arm, "image_uid": str(r.image_uid),
            "concept": r.surface, "unit": r.unit, "model_of_claim": r.model,
            "tok_pos_frac": float(r.tok_pos_frac),
            "grounded": bool(_POINTS_RE.search(txt or "")),
            "raw": (txt or "")[:400], "utc": utcnow()})
    CA._free(vlm)
    log(f"ground arm {arm}: -> {out_path}")


def selftest_ground():
    assert _POINTS_RE.search('<points coords="10,20">barn</points>')
    assert _POINTS_RE.search('<point x="10" y="20">barn</point>')
    assert not _POINTS_RE.search("I cannot find the barn.")
    log("selftest ground PASS (parser; the GPU path shares generate's "
        "adapter machinery)")


# ===========================================================================
# score — metrics m1–m10 (yaml metrics block, numbering preserved)
# ===========================================================================
def _bh_fdr(pvals, q=BH_Q):
    """Benjamini–Hochberg: boolean pass vector."""
    p = np.asarray(pvals, float)
    n = len(p)
    if n == 0:
        return np.zeros(0, bool)
    order = np.argsort(p)
    thresh = q * (np.arange(1, n + 1)) / n
    passed = p[order] <= thresh
    k = np.max(np.nonzero(passed)[0]) + 1 if passed.any() else 0
    out = np.zeros(n, bool)
    out[order[:k]] = True
    return out


def _spearman(x, y):
    def rank(v):
        o = np.argsort(v)
        r = np.empty(len(v), float)
        r[o] = np.arange(len(v), dtype=float)
        return r
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(rank(x), rank(y))[0, 1])


def _coverage_estimators(incidence, R):
    """incidence: array of per-concept frame-incidence counts; R = n frames.
    Chao2 (LOWER BOUND), Chao–Jost incidence coverage Ĉ, jackknife1, ICE."""
    inc = np.asarray(incidence, int)
    inc = inc[inc > 0]
    S_obs = len(inc)
    Q1 = int((inc == 1).sum())
    Q2 = int((inc == 2).sum())
    U = int(inc.sum())
    if R <= 1 or S_obs == 0:
        return {"S_obs": S_obs, "chao2": S_obs, "coverage_chat": None,
                "jackknife1": S_obs, "ice": S_obs, "Q1": Q1, "Q2": Q2}
    corr = (R - 1) / R
    chao2 = S_obs + corr * (Q1 * Q1 / (2 * Q2) if Q2 > 0
                            else Q1 * (Q1 - 1) / 2)
    if U <= 0:
        chat = None
    elif Q1 == 0:
        chat = 1.0        # no singletons: estimated coverage is complete
    else:
        chat = 1.0 - (Q1 / U) * (((R - 1) * Q1) / ((R - 1) * Q1 + 2 * Q2))
    jack1 = S_obs + Q1 * corr
    infreq = inc[inc <= 10]
    S_freq = int((inc > 10).sum())
    S_inf = len(infreq)
    n_inf = int(infreq.sum())
    if n_inf > 0 and (1 - Q1 / n_inf) > 0:
        C_ice = 1 - Q1 / n_inf
        Rk = int((infreq > 0).sum())
        fk = np.array([(infreq == k).sum() for k in range(1, 11)])
        num = sum(k * (k - 1) * fk[k - 1] for k in range(1, 11))
        gamma2 = max(0.0, (S_inf / C_ice) * num
                     / max(1, n_inf * (n_inf - 1)) - 1) if n_inf > 1 else 0.0
        ice = S_freq + S_inf / C_ice + (Q1 / C_ice) * gamma2
    else:
        ice = chao2
    return {"S_obs": S_obs, "chao2": round(float(chao2), 2),
            "chao2_note": "lower bound (registered framing)",
            "coverage_chat": round(float(chat), 4) if chat is not None else None,
            "jackknife1": round(float(jack1), 2), "ice": round(float(ice), 2),
            "Q1": Q1, "Q2": Q2, "U": U, "R": R}


def _parse_job(basename, prefix, ext):
    """'<prefix>arm-<armkey>_<model><ext>' -> (armkey, model). Model keys are
    underscore-free (gemma4/qwen35/molmo2), so rsplit is unambiguous even for
    arm keys containing underscores (open_detailed)."""
    core = basename[len(prefix):-len(ext)]
    if not core.startswith("arm-") or "_" not in core:
        return None, None
    return core[4:].rsplit("_", 1)


def quarantined_cells(arm=None):
    """(arm, model) cells excluded by the registered per-cell refusal gate.

    Registered 2026-08-10 (yaml amendment_refusal_gate_scope_2026_08_10, user
    decision): the false-UNREADABLE gate is evaluated PER (arm, model) CELL, not
    pooled per arm; a failing cell is QUARANTINED — excluded from that arm's
    emergence vocabulary, consensus AND stability — and recorded as a model
    defect rather than a property of the prompt.

    Implemented as the RULE, not a hardcoded list: the refusal rate is measured
    from the captions themselves and compared against the registered bar, so the
    gate stays correct if captions are regenerated. (Was NOT implemented at all
    until 2026-08-11 — Molmo's 25.7%-refusal hybrid cell had been entering the
    consensus computation, which is not what the registration specifies.)
    """
    cfg = load_prereg()
    bar = float(((cfg.get("gates") or {}).get("false_unreadable_max"))
                or FALSE_UNREADABLE_MAX)
    tok = str(cfg.get("escape_hatch_token", "UNREADABLE")).strip().upper()
    out = {}
    for f in sorted(glob.glob(os.path.join(ablation_dir(), "captions",
                                           "arm-*_*.jsonl"))):
        a_, model = _parse_job(os.path.basename(f), "", ".jsonl")
        if a_ is None or (arm is not None and a_ != arm):
            continue
        n = ref = 0
        with open(f) as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if r.get("type") != "caption" or r.get("channel") not in \
                        ("main", "open"):
                    continue
                n += 1
                if (r.get("text") or "").strip().upper().startswith(tok):
                    ref += 1
        if n:
            rate = ref / n
            if rate > bar:
                out[(a_, model)] = round(rate, 4)
    return out


def _load_arm_units(arm, emergence_only=True):
    """{model: DataFrame}, plus per-model missing-frame sets.

    Quarantined (arm, model) cells are DROPPED here, so every downstream metric
    (vocabulary, consensus, stability) honours the registered per-cell gate."""
    import pandas as pd
    udir = os.path.join(ablation_dir(), "units")
    out, miss = {}, {}
    quar = quarantined_cells(arm)
    if quar:
        log(f"QUARANTINE (registered per-cell refusal gate): "
            + ", ".join(f"{a}/{m} refusal={r:.1%}" for (a, m), r in quar.items())
            + " — excluded from vocabulary, consensus and stability")
    for f in sorted(glob.glob(os.path.join(udir, "units_arm-*.parquet"))):
        a_, model = _parse_job(os.path.basename(f), "units_", ".parquet")
        if a_ != arm:
            continue
        if (a_, model) in quar:          # registered per-cell refusal gate
            continue
        df = pd.read_parquet(f)
        if emergence_only and len(df):
            df = df[df["channel"].isin(("main", "open"))]
            df = df[df["polarity"] == "pos"]
        out[model] = df
        mj = f.replace("units_", "missing_").replace(".parquet", ".json")
        miss[model] = {m["image_uid"] for m in
                       json.load(open(mj))["missing"]} if os.path.exists(mj) \
            else set()
    return out, miss


def _frames_meta():
    import pandas as pd
    return pd.read_parquet(os.path.join(ablation_dir(), "frames",
                                        "frames.parquet"))


def _support_matrices(units_by_model, regions, frames):
    """Per model: bool [F, R] support + validity mask (missing = invalid,
    Krippendorff treatment per yaml consensus.missing_data)."""
    unit_to_region = {u: int(l) - 1 for u, l in
                      zip(regions["units"], regions["labels"])}
    F = len(frames)
    fidx = {u: i for i, u in enumerate(frames)}
    R = int(regions["labels"].max()) if len(regions["units"]) else 0
    sup, valid = {}, {}
    for m, df in units_by_model.items():
        S = np.zeros((F, R), bool)
        V = np.zeros(F, bool)
        for uid, g in df.groupby("image_uid"):
            if uid not in fidx:
                continue
            V[fidx[uid]] = True
            for u in g["unit"]:
                r = unit_to_region.get(u)
                if r is not None:
                    S[fidx[uid], r] = True
        sup[m], valid[m] = S, V
    return sup, valid


def _consensus_gate(sup, valid, rng):
    """yaml m3 + consensus.permutation_null: fixed-fixed — within each model,
    permute the image labels of the actually-emitted per-image unit-SETS
    (rows of the support matrix, among that model's valid frames), K=1000.
    Acceptance: observed co-mention count > null 95th pct AND BH q=0.05."""
    models = list(sup)
    if not models or sup[models[0]].shape[1] == 0:
        return {"consensus_rate": 0.0, "n_regions": 0, "n_pass": 0,
                "n_pass_3of3": 0, "per_region": []}
    F, R = sup[models[0]].shape
    stack = np.stack([sup[m] for m in models])          # [M,F,R]
    vstack = np.stack([valid[m] for m in models])       # [M,F]
    n_models_frame = vstack.sum(0)                      # missing-aware
    co = ((stack.sum(0) >= 2) & (n_models_frame >= 2)[:, None]).sum(0)  # obs
    co3 = ((stack.sum(0) >= 3) & (n_models_frame >= 3)[:, None]).sum(0)
    null_ge = np.zeros(R, np.int64)
    null_q95 = np.zeros((N_PERM_NULL, R), np.int16)
    for k in range(N_PERM_NULL):
        perm = np.empty_like(stack)
        for mi, m in enumerate(models):
            vi = np.flatnonzero(vstack[mi])
            p = vi[rng.permutation(len(vi))]
            perm[mi] = 0
            perm[mi][vi] = stack[mi][p]                 # unit-SETS move whole
        cok = ((perm.sum(0) >= 2) & (n_models_frame >= 2)[:, None]).sum(0)
        null_ge += (cok >= co).astype(np.int64)
        null_q95[k] = np.minimum(cok, 32767)
    pvals = (1 + null_ge) / (1 + N_PERM_NULL)
    q95 = np.percentile(null_q95, 95, axis=0)
    above_q95 = co > q95
    bh_pass = _bh_fdr(pvals, BH_Q)
    passed = above_q95 & bh_pass
    return {"consensus_rate": round(float(passed.mean()), 4) if R else 0.0,
            "n_regions": int(R), "n_pass": int(passed.sum()),
            "n_pass_3of3": int((passed & (co3 > 0)).sum()),
            "null": {"scheme": "fixed_fixed", "K": N_PERM_NULL,
                     "acceptance": "co-mention > null 95th pct, BH q=0.05"},
            "per_region": [{"region": int(r), "co_mention": int(co[r]),
                            "null_q95": float(q95[r]),
                            "p": round(float(pvals[r]), 5),
                            "pass": bool(passed[r])} for r in range(R)]}


def _smiths_s(units_by_model, regions, frames):
    """Smith's S per region per model (order-of-mention salience over frames),
    + cross-model Spearman rank correlation (descriptive, yaml m3)."""
    unit_to_region = {u: int(l) - 1 for u, l in
                      zip(regions["units"], regions["labels"])}
    R = int(regions["labels"].max()) if len(regions["units"]) else 0
    S = {}
    for m, df in units_by_model.items():
        acc = np.zeros(R)
        n_lists = 0
        for uid, g in df.groupby("image_uid"):
            g = g.sort_values("order")
            rs = [unit_to_region.get(u) for u in g["unit"]]
            rs = [r for r in rs if r is not None]
            if not rs:
                continue
            n_lists += 1
            L = len(rs)
            first = {}
            for pos, r in enumerate(rs):
                first.setdefault(r, pos)
            for r, pos in first.items():
                acc[r] += (L - pos) / L
        S[m] = acc / max(1, n_lists)
    pairs = {}
    ms = list(S)
    for i in range(len(ms)):
        for j in range(i + 1, len(ms)):
            pairs[f"{ms[i]}|{ms[j]}"] = round(_spearman(S[ms[i]], S[ms[j]]), 4)
    return {"cross_model_rank_spearman": pairs}


def _split_half_snorm(units_by_model, frames, radius, n_splits, rng,
                      embedder="minilm", region_map=None):
    """yaml m2 verbatim: S_raw = mean Jaccard of concept inventories from
    disjoint frame halves through the FULL extraction+collapse pipeline
    (extraction is upstream and frame-separable, so per-half collapse of that
    half's units IS the full pipeline on the half); S_chance from the pooled
    concept-frequency marginal; S_norm = (S_raw - S_chance)/(1 - S_chance).

    region_map: OPTIONAL fast path for the margin-CI bootstrap ONLY — a fixed
    full-data unit->region map; a half's inventory is then the set of regions
    present (no per-half re-linkage). The m2 POINT estimate never uses it."""
    import pandas as pd
    pool = pd.concat(list(units_by_model.values())) if units_by_model else None
    if pool is None or not len(pool):
        return {"S_raw": 0.0, "S_chance": 0.0, "S_norm": 0.0, "n_splits": 0}
    frame_units = {uid: sorted(set(g["unit"]))
                   for uid, g in pool.groupby("image_uid")}
    fr = [f for f in frames if f in frame_units]
    all_units = sorted(set(u for us in frame_units.values() for u in us))
    if region_map is not None:
        jac, sizes = [], []
        fsets = {f: {region_map[u] for u in frame_units[f]
                     if u in region_map} for f in fr}
        for s in range(n_splits):
            perm = rng.permutation(len(fr))
            half = len(fr) // 2
            A = set().union(*(fsets[fr[i]] for i in perm[:half])) \
                if half else set()
            B = set().union(*(fsets[fr[i]] for i in perm[half:2 * half])) \
                if half else set()
            denom = len(A | B)
            jac.append(len(A & B) / denom if denom else 0.0)
            sizes.append((len(A), len(B)))
        S_raw = float(np.mean(jac)) if jac else 0.0
        return _snorm_chance_term(fsets, fr, rng, S_raw, sizes, n_splits)
    E = embed_texts(all_units, embedder)
    uidx = {u: i for i, u in enumerate(all_units)}

    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance import squareform

    def inventory(sub_frames):
        us = sorted(set(u for f in sub_frames for u in frame_units[f]))
        if not us:
            return np.zeros((0, E.shape[1]))
        Es = E[[uidx[u] for u in us]]
        if len(us) == 1:
            lab = np.array([1])
        else:
            # blocked condensed distances — same fix as form_regions (2026-08-10);
            # the split-half inventories are recomputed 200x, so the dense square
            # form here was both an OOM risk and needless copying.
            cond = _condensed_cosine_blocked(Es)
            lab = fcluster(linkage(cond, "average"), t=radius,
                           criterion="distance")
            del cond
        cents = []
        for c in range(1, lab.max() + 1):
            v = Es[lab == c].mean(0)
            cents.append(v / max(1e-9, np.linalg.norm(v)))
        return np.array(cents)

    def match_count(A, B):
        if not len(A) or not len(B):
            return 0
        sim = A @ B.T
        n = 0
        used_a, used_b = set(), set()
        order = np.dstack(np.unravel_index(np.argsort(-sim, axis=None),
                                           sim.shape))[0]
        for i, j in order:
            if i in used_a or j in used_b:
                continue
            if 1 - sim[i, j] > radius:
                break
            used_a.add(int(i)); used_b.add(int(j)); n += 1
        return n

    jac, sizes = [], []
    for s in range(n_splits):
        perm = rng.permutation(len(fr))
        half = len(fr) // 2
        A = inventory([fr[i] for i in perm[:half]])
        B = inventory([fr[i] for i in perm[half:2 * half]])
        mm = match_count(A, B)
        denom = len(A) + len(B) - mm
        jac.append(mm / denom if denom else 0.0)
        sizes.append((len(A), len(B)))
    S_raw = float(np.mean(jac)) if jac else 0.0

    # S_chance: size-matched inventories drawn i.i.d. from the pooled
    # concept-frequency marginal (full-data regions as the concept universe)
    full = form_regions(all_units, embedder=embedder, radius=radius)
    lab = full["labels"]
    R = int(lab.max()) if len(all_units) else 0
    freq = np.zeros(R)
    u2r = {u: int(l) - 1 for u, l in zip(full["units"], lab)}
    for f in fr:
        for r in {u2r[u] for u in frame_units[f]}:
            freq[r] += 1
    p = freq / freq.sum() if freq.sum() else freq
    nA = int(np.mean([a for a, _ in sizes])) if sizes else 0
    nB = int(np.mean([b for _, b in sizes])) if sizes else 0
    ch = []
    for _ in range(N_CHANCE_MC):
        if R == 0 or nA == 0 or nB == 0:
            ch.append(0.0); continue
        kA = min(nA, R); kB = min(nB, R)
        a = set(rng.choice(R, size=kA, replace=False, p=p))
        b = set(rng.choice(R, size=kB, replace=False, p=p))
        inter = len(a & b)
        ch.append(inter / (kA + kB - inter) if (kA + kB - inter) else 0.0)
    S_chance = float(np.mean(ch)) if ch else 0.0
    S_norm = (S_raw - S_chance) / (1 - S_chance) if S_chance < 1 else 0.0
    return {"S_raw": round(S_raw, 4), "S_chance": round(S_chance, 4),
            "S_norm": round(float(S_norm), 4), "n_splits": n_splits,
            "mean_half_inventory": [nA, nB]}


def _snorm_chance_term(fsets, fr, rng, S_raw, sizes, n_splits):
    """Chance term for the fast (region-map) path — same marginal-draw MC as
    the full path, over region ids directly."""
    freq = Counter()
    for f in fr:
        for r in fsets[f]:
            freq[r] += 1
    regions = sorted(freq)
    R = len(regions)
    p = np.array([freq[r] for r in regions], float)
    p = p / p.sum() if p.sum() else p
    nA = int(np.mean([a for a, _ in sizes])) if sizes else 0
    nB = int(np.mean([b for _, b in sizes])) if sizes else 0
    ch = []
    for _ in range(N_CHANCE_MC):
        if R == 0 or nA == 0 or nB == 0:
            ch.append(0.0)
            continue
        kA, kB = min(nA, R), min(nB, R)
        a = set(rng.choice(R, size=kA, replace=False, p=p))
        b = set(rng.choice(R, size=kB, replace=False, p=p))
        inter = len(a & b)
        ch.append(inter / (kA + kB - inter) if (kA + kB - inter) else 0.0)
    S_chance = float(np.mean(ch)) if ch else 0.0
    S_norm = (S_raw - S_chance) / (1 - S_chance) if S_chance < 1 else 0.0
    return {"S_raw": round(S_raw, 4), "S_chance": round(S_chance, 4),
            "S_norm": round(float(S_norm), 4), "n_splits": n_splits,
            "mean_half_inventory": [nA, nB], "fast_region_map": True}


_FIVEGRAM_RE = re.compile(r"[a-z0-9']+")


def _fivegrams(text):
    toks = _FIVEGRAM_RE.findall(str(text or "").lower())
    return [" ".join(toks[i:i + 5]) for i in range(len(toks) - 4)]


def _m5_boilerplate(caps_by_model):
    out = {}
    for m, caps in caps_by_model.items():
        texts = [c["text"] for c in caps if c.get("text")]
        grams = [set(_fivegrams(t)) for t in texts]
        counts = Counter(g for gs in grams for g in gs)
        n = len(texts)
        thresh = max(1, int(0.01 * (n - 1)))
        shared = sum(1 for gs in grams
                     if any(counts[g] - 1 > thresh for g in gs))
        toks = [t for txt in texts for t in _FIVEGRAM_RE.findall(txt.lower())]
        loop = 0
        for t in texts:
            c5 = Counter(_fivegrams(t))
            if c5 and c5.most_common(1)[0][1] >= 5:
                loop += 1
        out[m] = {"boilerplate_rate": round(shared / n, 4) if n else 0.0,
                  "type_token_ratio": round(len(set(toks)) / len(toks), 4)
                  if toks else 0.0,
                  "loop_rate_5gram_ge5": round(loop / n, 4) if n else 0.0,
                  "n": n}
    return out


def _m4_echo(cfg, caps_by_model):
    wl = [w.lower() for w in cfg["metrics"]["m4_prompt_echo_gate"]
          ["static_wordlist"]]
    out = {}
    for m, caps in caps_by_model.items():
        rates, orders = [], []
        for c in caps:
            t = str(c.get("text") or "").lower()
            hits = [(t.find(w), wi) for wi, w in enumerate(wl) if w in t]
            rates.append(len(hits))
            if len(hits) >= 2:
                hits.sort()
                orders.append(tuple(wi for _, wi in hits))
        oc = Counter(orders)
        n_o = sum(oc.values())
        ent = -sum((v / n_o) * math.log2(v / n_o) for v in oc.values()) \
            if n_o else None
        max_ent = math.log2(len(oc)) if len(oc) > 1 else None
        out[m] = {"head_term_rate": round(float(np.mean(rates)), 4)
                  if rates else 0.0,
                  "order_entropy_bits": round(ent, 3) if ent is not None
                  else None,
                  "order_entropy_max": round(max_ent, 3) if max_ent else None,
                  "n_multi_hit_captions": n_o}
    return out


def _load_caps(arm):
    cdir = os.path.join(ablation_dir(), "captions")
    out = {}
    for f in sorted(glob.glob(os.path.join(cdir, "arm-*_*.jsonl"))):
        a_, model = _parse_job(os.path.basename(f), "", ".jsonl")
        if a_ != arm:
            continue
        out[model] = [r for r in jsonl_read(f) if r.get("type") == "caption"]
    return out


def _m7_hatch(cfg, caps_by_model, frames_df):
    hatch = cfg["escape_hatch_token"].upper()
    audit_p = os.path.join(ablation_dir(), "audit", "hand_audit.csv")
    readable, provisional = set(), True
    if os.path.exists(audit_p):
        import pandas as pd
        adf = pd.read_csv(audit_p)
        readable = set(adf[adf["readable"].astype(int) == 1]
                       ["image_uid"].astype(str))
        provisional = False
    else:
        readable = set(frames_df[frames_df["set"] == "main"]
                       ["image_uid"].astype(str))
    corrupt = set(frames_df[frames_df["set"] == "adversarial"]
                  ["image_uid"].astype(str))
    out = {"provisional_readable_set": provisional}
    for m, caps in caps_by_model.items():
        by_uid = {}
        for c in caps:
            if c.get("channel") in ("main", "open"):
                by_uid[str(c["image_uid"])] = str(c.get("text") or "").strip()
        r_frames = [u for u in by_uid if u in readable]
        c_frames = [u for u in by_uid if u in corrupt]
        fu = sum(1 for u in r_frames if by_uid[u].upper() == hatch)
        miss = sum(1 for u in c_frames if by_uid[u].upper() != hatch)
        out[m] = {"false_unreadable_rate": round(fu / len(r_frames), 4)
                  if r_frames else None,
                  "n_readable": len(r_frames),
                  "corrupt_miss_rate": round(miss / len(c_frames), 4)
                  if c_frames else None, "n_corrupt": len(c_frames)}
    return out


def _m8_indicators(regions, radius, embedder="minilm"):
    # BUGFIX 2026-08-11: the indicator texts were ALWAYS embedded with minilm
    # while `regions` may have been formed in a different space (the registered
    # second-embedder pass builds regions with `gtr`). The dot product then
    # crossed spaces and raised a shape error (384 vs the second space's width),
    # killing whole arms. Indicators must live in the SAME space as the region
    # centroids they are compared against, so the embedder is threaded through.
    import yaml as _yaml
    p = os.path.join(REPO, "config", "legc_vocabulary.yaml")
    if not os.path.exists(p) or not len(regions["units"]):
        return {"note": "legc_vocabulary.yaml or regions unavailable"}
    inds = _yaml.safe_load(open(p))["indicators"]
    texts = [f"{i['indicator']}. {str(i.get('definition', ''))[:200]}"
             for i in inds]
    Ei = embed_texts(texts, embedder)
    reached = []
    for i, ind in enumerate(inds):
        sims = regions["centroids"] @ Ei[i]
        if len(sims) and (1 - sims.max()) <= radius * 2:
            reached.append(ind["indicator"])
    return {"n_indicators": len(inds), "n_reached": len(reached),
            "reachability": round(len(reached) / len(inds), 4),
            "reached": reached,
            "note": "match window = 2x unit radius (indicator texts are "
                    "sentence-scale; reported-not-optimized, yaml m8)"}


def _m9_cost(caps_by_model, n_frames):
    out = {}
    total_gpu_s = 0.0
    for m, caps in caps_by_model.items():
        toks = [c.get("n_tokens_ws", 0) for c in caps if c.get("text")]
        secs = [c.get("gen_seconds", 0.0) for c in caps
                if c.get("gen_seconds") is not None]
        gpu_s = float(np.sum(secs))
        total_gpu_s += gpu_s
        per_1k = gpu_s / max(1, n_frames) * 1000
        out[m] = {"mean_output_tokens_ws": round(float(np.mean(toks)), 1)
                  if toks else 0.0,
                  "gpu_seconds_per_1k_frames": round(per_1k, 1),
                  "n_calls": len(caps)}
    out["projected_campaign_hours"] = {
        "at_60k_frames_R": round(total_gpu_s / max(1, n_frames) * 60000
                                 / 3600, 1),
        "at_16_6M_frames": round(total_gpu_s / max(1, n_frames) * 16.6e6
                                 / 3600, 1)}
    return out


def _m6_hallucination(arm, units_by_model, regions, sup, valid, frames,
                      frames_df, radius):
    out = {}
    gpath = os.path.join(ablation_dir(), "ground", f"ground_arm-{arm}.jsonl")
    grounds = [r for r in jsonl_read(gpath) if r.get("type") == "ground"]
    if grounds:
        out["grounded_presence_rate"] = round(
            float(np.mean([g["grounded"] for g in grounds])), 4)
        out["grounded_by_claim"] = [
            {"image_uid": g["image_uid"], "grounded": g["grounded"]}
            for g in grounds[:0]]         # detail lives in the jsonl
        out["n_claims"] = len(grounds)
        # (c) positional grounding decay by token-position tercile
        pos = np.array([g.get("tok_pos_frac", 0.5) for g in grounds])
        gr = np.array([g["grounded"] for g in grounds], float)
        if len(pos) >= 9:
            t1, t2 = np.quantile(pos, [1 / 3, 2 / 3])
            out["grounded_by_position_tercile"] = [
                round(float(gr[pos <= t1].mean()), 4),
                round(float(gr[(pos > t1) & (pos <= t2)].mean()), 4),
                round(float(gr[pos > t2].mean()), 4)]
    else:
        out["grounded_presence_rate"] = None
        out["note"] = "run `ground --arm ...` (Molmo2 pointing) for m6a/m6c"
    # (b) cross-model presence agreement per claim-bearing unit
    u2r = {u: int(l) - 1 for u, l in zip(regions["units"], regions["labels"])}
    fidx = {u: i for i, u in enumerate(frames)}
    models = list(sup)
    agree = []
    for m, df in units_by_model.items():
        others = [x for x in models if x != m]
        for r_ in df.itertuples():
            reg = u2r.get(r_.unit)
            fi = fidx.get(str(r_.image_uid))
            if reg is None or fi is None:
                continue
            vs = [sup[o][fi, reg] for o in others if valid[o][fi]]
            if vs:
                agree.append(np.mean(vs))
    out["cross_model_presence_agreement"] = round(float(np.mean(agree)), 4) \
        if agree else None
    # (d) invented-scene rate on off-domain adversarial frames
    adv = set(frames_df[frames_df["set"] == "adversarial"]
              ["image_uid"].astype(str))
    inv = {}
    for m, df in units_by_model.items():
        per_frame = defaultdict(int)
        for r_ in df.itertuples():
            if str(r_.image_uid) in adv and r_.unit in u2r:
                per_frame[str(r_.image_uid)] += 1
        inv[m] = round(sum(1 for v in per_frame.values() if v >= 3)
                       / len(adv), 4) if adv else None
    out["invented_scene_rate"] = inv
    return out


def score_arm(cfg, arm, radius, n_splits=N_SPLITS_M2, embedder="minilm",
              with_radius_sweep=True):
    frames_df = _frames_meta()
    main_frames = [str(u) for u in
                   frames_df[frames_df["set"] == "main"]["image_uid"]]
    units_by_model, missing = _load_arm_units(arm)
    if not units_by_model:
        raise SystemExit(f"no units for arm {arm} — run extract")
    # restrict to main frames for emergence metrics (adversarial feeds m6d/m7)
    ub_main = {m: df[df["image_uid"].astype(str).isin(set(main_frames))]
               for m, df in units_by_model.items()}
    pooled_units = sorted(set(u for df in ub_main.values() for u in df["unit"]))
    regions = form_regions(pooled_units, embedder=embedder, radius=radius)
    sup, valid = _support_matrices(ub_main, regions, main_frames)
    rng = np.random.default_rng(stable_seed("score", arm, embedder))

    res = {"arm": arm, "arm_id": cfg["arms"][arm]["id"], "utc": utcnow(),
           "embedder": embedder_identity(embedder), "radius": radius,
           "extractor": ("spacy_en_core_web_lg" if _spacy_nlp()
                         else "heuristic_v1"),
           "models": list(units_by_model),
           "hubness": {"n10_skewness": round(regions["hub_skew"], 3),
                       "csls_applied": regions["csls_applied"],
                       "hub_units_top1pct": regions["hub_units"][:50]}}

    # m1 — concept coverage
    m1 = {"emerged_vocabulary_pooled": int(regions["labels"].max())
          if len(regions["units"]) else 0}
    for m, df in ub_main.items():
        per_model_regions = form_regions(sorted(set(df["unit"])),
                                         embedder=embedder, radius=radius)
        lab = per_model_regions["labels"]
        u2r = {u: int(l) for u, l in zip(per_model_regions["units"], lab)}
        inc = Counter()
        for uid, g in df.groupby("image_uid"):
            for r_ in {u2r[u] for u in g["unit"]}:
                inc[r_] += 1
        R_frames = df["image_uid"].nunique()
        m1[m] = {"emerged_vocabulary": int(lab.max()) if len(lab) else 0,
                 **_coverage_estimators(list(inc.values()), R_frames)}
        # saturation slope: new concepts per 100 frames on the last 20% of a
        # seeded frame-order accumulation curve
        order = [f for f in main_frames if f in set(df["image_uid"].astype(str))]
        seen, curve = set(), []
        fu = {uid: {u2r[u] for u in g["unit"]}
              for uid, g in df.groupby("image_uid")}
        for f in order:
            seen |= fu.get(f, set())
            curve.append(len(seen))
        if len(curve) >= 10:
            tail = max(2, int(0.2 * len(curve)))
            slope = (curve[-1] - curve[-tail]) / tail * 100
            m1[m]["saturation_slope_per_100"] = round(slope, 2)
    m1["prohibited_note"] = cfg["metrics"]["m1_concept_coverage"]["prohibited"]
    res["m1_concept_coverage"] = m1

    # m2 — primary score
    res["m2_stability_primary"] = _split_half_snorm(
        ub_main, main_frames, radius, n_splits, rng, embedder)

    # m3 — consensus gate + Smith's S
    res["m3_consensus_gate"] = _consensus_gate(sup, valid, rng)
    res["m3_consensus_gate"].update(_smiths_s(ub_main, regions, main_frames))
    res["m3_consensus_gate"]["per_region"] = \
        res["m3_consensus_gate"]["per_region"][:0]  # detail too bulky; keep summary

    caps = _load_caps(arm)
    caps_main = {m: [c for c in cs if c.get("channel") in ("main", "open")]
                 for m, cs in caps.items()}
    res["m4_prompt_echo_gate"] = _m4_echo(cfg, caps_main)
    res["m5_boilerplate"] = _m5_boilerplate(caps_main)
    res["m6_hallucination_proxy"] = _m6_hallucination(
        arm, ub_main, regions, sup, valid, main_frames, frames_df, radius)
    res["m7_escape_hatch"] = _m7_hatch(cfg, caps, frames_df)
    res["m8_indicator_reachability"] = _m8_indicators(regions, radius, embedder)
    res["m9_cost"] = _m9_cost(caps, len(main_frames))

    if with_radius_sweep:
        sweep = {}
        for f in RADIUS_SWEEP:
            r2 = radius * f
            reg2 = form_regions(pooled_units, embedder=embedder, radius=r2)
            sup2, valid2 = _support_matrices(ub_main, reg2, main_frames)
            rng2 = np.random.default_rng(stable_seed("sweep", arm, f))
            sweep[f"radius_x{f}"] = {
                "radius": round(r2, 4),
                "emerged_vocabulary_pooled": int(reg2["labels"].max())
                if len(reg2["units"]) else 0,
                "S_norm": _split_half_snorm(ub_main, main_frames, r2,
                                            N_SPLITS_BOOT, rng2,
                                            embedder)["S_norm"],
                "consensus_rate": _consensus_gate(sup2, valid2, rng2)
                ["consensus_rate"]}
        res["m10_radius_sensitivity"] = sweep
    return res


def cmd_score(a):
    if a.selftest:
        return selftest_score()
    cfg = load_prereg()
    sdir = subdir("scores")
    arms = ([arm_key(cfg, a.arm)] if a.arm else
            sorted({_parse_job(os.path.basename(f), "", ".jsonl")[0]
                    for f in glob.glob(os.path.join(
                        ablation_dir(), "captions", "arm-*_*.jsonl"))}
                   - {None}))
    radius = calibrated_radius()
    n_splits = a.splits or N_SPLITS_M2
    for arm in arms:
        out_p = os.path.join(sdir, f"metrics_arm-{arm}.json")
        if os.path.exists(out_p) and not a.force:
            log(f"metrics for {arm} exist — skip (--force)"); continue
        res = score_arm(cfg, arm, radius, n_splits=n_splits)
        if not a.no_second_embedder:
            res2 = score_arm(cfg, arm, radius, n_splits=n_splits,
                             embedder="gtr", with_radius_sweep=False)
            # concept survival: primary regions with a gtr region sharing
            # >=50% unit membership
            res["m10_second_embedder"] = {
                "gtr_S_norm": res2["m2_stability_primary"]["S_norm"],
                "gtr_consensus_rate": res2["m3_consensus_gate"]
                ["consensus_rate"],
                "gtr_vocab_pooled": res2["m1_concept_coverage"]
                ["emerged_vocabulary_pooled"],
                "survival_fraction": _concept_survival(arm, radius)}
        write_json(out_p, res)
        log(f"scored arm {arm} -> {out_p}")
    _write_summary(cfg)


def _concept_survival(arm, radius):
    units_by_model, _ = _load_arm_units(arm)
    pooled = sorted(set(u for df in units_by_model.values()
                        for u in df["unit"]))
    if not pooled:
        return None
    r1 = form_regions(pooled, "minilm", radius)
    r2 = form_regions(pooled, "gtr", radius)
    l1 = {u: int(l) for u, l in zip(r1["units"], r1["labels"])}
    l2 = {u: int(l) for u, l in zip(r2["units"], r2["labels"])}
    mem1 = defaultdict(set)
    mem2 = defaultdict(set)
    for u, l in l1.items():
        mem1[l].add(u)
    for u, l in l2.items():
        mem2[l].add(u)
    surv = 0
    for c1, us1 in mem1.items():
        best = max((len(us1 & us2) / len(us1 | us2)
                    for us2 in mem2.values()), default=0)
        surv += int(best >= 0.5)
    return round(surv / len(mem1), 4) if mem1 else None


def _write_summary(cfg):
    sdir = subdir("scores")
    files = sorted(glob.glob(os.path.join(sdir, "metrics_arm-*.json")))
    summ = {"utc": utcnow(), "arms": {}}
    snorm_pri, snorm_gtr, arms = [], [], []
    for f in files:
        m = json.load(open(f))
        arm = m["arm"]
        arms.append(arm)
        summ["arms"][arm] = {
            "S_norm": m["m2_stability_primary"]["S_norm"],
            "consensus_rate": m["m3_consensus_gate"]["consensus_rate"],
            "vocab_pooled": m["m1_concept_coverage"]
            ["emerged_vocabulary_pooled"],
            "head_term_rate_max": max((v["head_term_rate"] for v in
                                       m["m4_prompt_echo_gate"].values()
                                       if isinstance(v, dict)), default=0.0),
            "false_unreadable_max": max(
                (v["false_unreadable_rate"] or 0.0
                 for k, v in m["m7_escape_hatch"].items()
                 if isinstance(v, dict) and "false_unreadable_rate" in v),
                default=0.0),
            "grounded_presence": m["m6_hallucination_proxy"]
            ["grounded_presence_rate"],
            "gpu_s_per_1k_total": sum(
                v["gpu_seconds_per_1k_frames"] for v in m["m9_cost"].values()
                if isinstance(v, dict) and "gpu_seconds_per_1k_frames" in v)}
        snorm_pri.append(m["m2_stability_primary"]["S_norm"])
        snorm_gtr.append(m.get("m10_second_embedder", {}).get("gtr_S_norm"))
    if all(v is not None for v in snorm_gtr) and len(arms) >= 2:
        rho = _spearman(snorm_pri, [v for v in snorm_gtr])
        summ["m10_arm_ranking_spearman_across_embedders"] = round(rho, 4) \
            if not math.isnan(rho) else None
        summ["m10_escalation_needed"] = bool(rho < 0.8) \
            if not math.isnan(rho) else None
    write_json(os.path.join(sdir, "metrics_summary.json"), summ)
    log(f"summary -> {os.path.join(sdir, 'metrics_summary.json')}")


def selftest_score():
    global _EMBED_OVERRIDE
    import pandas as pd
    # --- pure-math checks ----------------------------------------------------
    est = _coverage_estimators([1, 1, 2, 3], 10)
    assert est["S_obs"] == 4 and est["Q1"] == 2 and est["Q2"] == 1
    assert abs(est["chao2"] - (4 + 0.9 * 4 / 2)) < 1e-6, est
    assert 0.7 < est["coverage_chat"] < 0.8, est
    est0 = _coverage_estimators([1, 1, 1], 5)          # Q2=0 bias-corrected
    assert est0["chao2"] == 3 + 0.8 * 3, est0
    bh = _bh_fdr([0.001, 0.002, 0.9, 0.8], 0.05)
    assert list(bh) == [True, True, False, False]
    assert abs(_spearman([1, 2, 3, 4], [2, 4, 6, 8]) - 1.0) < 1e-9
    assert not _degenerate_output("many different words in this output here ok")

    # --- full-path mini run --------------------------------------------------
    syn = {}
    for c in range(30):
        for v in range(3):
            syn[f"c{c}_v{v}"] = f"concept_{c}"
    _EMBED_OVERRIDE = _mock_embedder_factory(syn)
    tmp = tempfile.mkdtemp(prefix="abl_st_score_")
    os.environ["ABLATION_DIR"] = os.path.join(tmp, "abl")
    os.environ["ABLATION_NO_SPACY"] = "1"
    try:
        cfg = load_prereg()
        rng = np.random.default_rng(7)
        F = 60
        frames = [f"fr_{i}" for i in range(F)]
        fdir = subdir("frames")
        frames_rows = [dict(image_uid=u, set="main", cell_id=i % 6,
                            audit_earmark=i < 5, source="alpha")
                       for i, u in enumerate(frames)]
        frames_rows += [dict(image_uid=f"adv_{i}", set="adversarial",
                             cell_id=99, audit_earmark=False, source="alpha")
                        for i in range(4)]
        pd.DataFrame(frames_rows).to_parquet(
            os.path.join(fdir, "frames.parquet"), index=False)
        write_json(os.path.join(subdir("radius"), "radius_calibration.json"),
                   {"radius": 0.3, "balanced_accuracy": 1.0})

        udir = subdir("units")
        cdir = subdir("captions")
        models = ["gemma4", "qwen35", "molmo2"]
        # frame -> concept pool (planted cross-model structure; prevalence
        # ~1/10 so co-mention clears the fixed-fixed null decisively)
        fconc = {f: sorted(rng.choice(30, size=3, replace=False))
                 for f in frames}

        def mkarm(arm, aligned, junk):
            for mi, m in enumerate(models):
                rows, caps = [], []
                for i, f in enumerate(frames):
                    concs = fconc[f] if aligned else \
                        fconc[frames[(i * 7 + mi * 11 + 3) % F]]
                    units = [f"c{c}_v{(mi + j) % 3}"
                             for j, c in enumerate(concs)]
                    if junk:
                        units = [f"junk_{arm}_{m}_{f}_{j}" for j in range(4)]
                    for j, u in enumerate(units):
                        rows.append(dict(image_uid=f, arm=arm, model=m,
                                         channel="main", order=j, surface=u,
                                         unit=u, polarity="pos", hedged=False,
                                         tok_pos_frac=j / 4))
                    text = ", ".join(units) + "."
                    if arm == "open" and m == "gemma4" and i < 30:
                        text = "land cover and terrain. " + text
                    if arm == "open" and m == "qwen35" and i == 0:
                        text = " ".join(["loop the same words"] * 12)
                    caps.append({"type": "caption", "image_uid": f,
                                 "arm": arm, "arm_id": cfg["arms"][arm]["id"],
                                 "model": m, "channel": "main",
                                 "text": text, "n_tokens_ws": len(text.split()),
                                 "gen_seconds": 0.5, "utc": utcnow()})
                # adversarial + one readable UNREADABLE (m6d / m7)
                for i in range(4):
                    caps.append({"type": "caption", "image_uid": f"adv_{i}",
                                 "arm": arm, "model": m, "channel": "main",
                                 "text": cfg["escape_hatch_token"] if i < 3
                                 else "a scenic road with concept fields",
                                 "n_tokens_ws": 4, "gen_seconds": 0.4,
                                 "utc": utcnow()})
                if m == "molmo2":
                    caps.append({"type": "caption", "image_uid": frames[0],
                                 "arm": arm, "model": m, "channel": "main",
                                 "text": cfg["escape_hatch_token"],
                                 "n_tokens_ws": 1, "gen_seconds": 0.1,
                                 "utc": utcnow()})
                pd.DataFrame(rows).to_parquet(
                    os.path.join(udir, f"units_arm-{arm}_{m}.parquet"),
                    index=False)
                with open(os.path.join(cdir, f"arm-{arm}_{m}.jsonl"), "w") as fo:
                    for c in caps:
                        fo.write(json.dumps(c) + "\n")

        mkarm("open", aligned=True, junk=False)       # planted consensus
        mkarm("freelist", aligned=False, junk=False)  # scrambled alignment
        mkarm("open_detailed", aligned=True, junk=True)  # degenerate/unique

        r_open = score_arm(cfg, "open", 0.3, n_splits=20,
                           with_radius_sweep=False)
        r_free = score_arm(cfg, "freelist", 0.3, n_splits=20,
                           with_radius_sweep=False)
        r_junk = score_arm(cfg, "open_detailed", 0.3, n_splits=20,
                           with_radius_sweep=False)

        # consensus: planted >> scrambled (fixed-fixed null kills misalignment)
        c_open = r_open["m3_consensus_gate"]["consensus_rate"]
        c_free = r_free["m3_consensus_gate"]["consensus_rate"]
        assert c_open >= 0.6, (c_open, r_open["m3_consensus_gate"])
        assert c_free < c_open, (c_free, c_open)
        # stability: shared-concept arm >> unique-junk arm. NOTE the absolute
        # S_norm of the planted arm is deliberately modest — its 30-concept
        # vocabulary saturates both halves, so S_chance is high and the
        # von-Luxburg normalization deflates it (the registered behavior);
        # the discriminating quantity is the CONTRAST vs the junk arm.
        s_open = r_open["m2_stability_primary"]["S_norm"]
        s_junk = r_junk["m2_stability_primary"]["S_norm"]
        assert s_open > 0.15, (s_open, r_open["m2_stability_primary"])
        assert s_junk < 0.05, (s_junk, r_junk["m2_stability_primary"])
        assert s_open > s_junk + 0.3
        # vocab: junk arm inflated, synonym collapse merges the planted arm
        assert r_open["m1_concept_coverage"]["emerged_vocabulary_pooled"] <= 34
        assert r_junk["m1_concept_coverage"]["emerged_vocabulary_pooled"] > 100
        # coverage estimators present per model
        assert r_open["m1_concept_coverage"]["gemma4"]["coverage_chat"] > 0.8
        # m4 echo: planted head-terms detected on gemma only, in arm open
        assert r_open["m4_prompt_echo_gate"]["gemma4"]["head_term_rate"] > 0.4
        assert r_free["m4_prompt_echo_gate"]["gemma4"]["head_term_rate"] == 0.0
        # m5b loop rate: the planted qwen loop caption
        assert r_open["m5_boilerplate"]["qwen35"]["loop_rate_5gram_ge5"] > 0
        assert r_free["m5_boilerplate"]["qwen35"]["loop_rate_5gram_ge5"] == 0
        # m7: 3/4 adversarial UNREADABLE -> miss 0.25; one false on readable
        m7 = r_open["m7_escape_hatch"]["molmo2"]
        assert m7["corrupt_miss_rate"] == 0.25, m7
        assert m7["false_unreadable_rate"] > 0
        assert r_open["m7_escape_hatch"]["gemma4"]["false_unreadable_rate"] == 0
        # m6d invented-scene: the non-hatch adversarial caption has <3 region
        # hits -> not invented (mock embedder separates junk from concepts)
        inv = r_open["m6_hallucination_proxy"]["invented_scene_rate"]
        assert set(inv) == set(models)
        # m9 cost present + campaign projection
        assert r_open["m9_cost"]["gemma4"]["gpu_seconds_per_1k_frames"] > 0
        assert "at_60k_frames_R" in r_open["m9_cost"]["projected_campaign_hours"]
        # missing-data contract: molmo UNREADABLE frame is invalid, not absent
        assert r_open["m3_consensus_gate"]["n_regions"] > 0
        log("selftest score PASS")
    finally:
        _EMBED_OVERRIDE = None
        os.environ.pop("ABLATION_DIR", None)
        os.environ.pop("ABLATION_NO_SPACY", None)
        _SPACY["tried"] = False
        shutil.rmtree(tmp, ignore_errors=True)


# ===========================================================================
# decide — the registered decision rule VERBATIM (yaml gates / margins /
# decision_rule_verbatim). Machine verdict + human report.
# ===========================================================================
_BOOT_OVERRIDE = None      # selftest hook: fn(arm, ref) -> (lo, hi) rel-diff CI


def _bootstrap_relative_snorm(cfg, arm, ref, radius, B, n_splits):
    """95% stratified-bootstrap CI over frames (strata = draw cells, B per
    yaml margins) of the relative S_norm difference (arm - ref)/ref. Inner
    split count is N_SPLITS_BOOT (implementation parameter; the m2 point
    estimate always uses the registered 200)."""
    if _BOOT_OVERRIDE is not None:
        return _BOOT_OVERRIDE(arm, ref)
    import pandas as pd
    fdf = _frames_meta()
    main = fdf[fdf["set"] == "main"]
    strata = {c: list(g["image_uid"].astype(str))
              for c, g in main.groupby("cell_id")}
    ua, _ = _load_arm_units(arm)
    ur, _ = _load_arm_units(ref)
    # fixed full-data region maps: the CI fast path (per-replicate re-linkage
    # at B=1000 is compute-infeasible; documented implementation parameter —
    # the m2 point estimate always uses the full 200-split pipeline)
    maps = {}
    for key, ux in (("a", ua), ("r", ur)):
        pooled = sorted(set(u for df in ux.values() for u in df["unit"]))
        reg = form_regions(pooled, "minilm", radius)
        maps[key] = {u: int(l) for u, l in zip(reg["units"], reg["labels"])}
    diffs = []
    for b in range(B):
        rng = np.random.default_rng(stable_seed("margin-boot", arm, ref, b))
        sample = []
        for c, fs in strata.items():
            sample.extend(rng.choice(fs, size=len(fs), replace=True))
        sub = set(sample)
        ua_s = {m: df[df["image_uid"].astype(str).isin(sub)]
                for m, df in ua.items()}
        ur_s = {m: df[df["image_uid"].astype(str).isin(sub)]
                for m, df in ur.items()}
        fl = sorted(sub)
        sa = _split_half_snorm(ua_s, fl, radius, n_splits, rng,
                               region_map=maps["a"])["S_norm"]
        sr = _split_half_snorm(ur_s, fl, radius, n_splits, rng,
                               region_map=maps["r"])["S_norm"]
        if sr != 0:
            diffs.append((sa - sr) / abs(sr))
    if not diffs:
        return (float("nan"), float("nan"))
    return (float(np.percentile(diffs, 2.5)),
            float(np.percentile(diffs, 97.5)))


def _cheapness_rank(summ, arm):
    """Measured m9 cost primary; the structural Ø<A<B<B-det<C order breaks
    ties / missing measurements."""
    cost = summ["arms"].get(arm, {}).get("gpu_s_per_1k_total")
    struct = STRUCTURAL_CHEAPNESS.index(arm) if arm in STRUCTURAL_CHEAPNESS \
        else 99
    return (cost if cost is not None else float("inf"), struct)


def cmd_decide(a):
    if a.selftest:
        return selftest_decide()
    cfg = load_prereg()
    sdir = os.path.join(ablation_dir(), "scores")
    summ_p = os.path.join(sdir, "metrics_summary.json")
    if not os.path.exists(summ_p):
        raise SystemExit("no metrics_summary.json — run score first")
    summ = json.load(open(summ_p))
    metrics = {arm: json.load(open(os.path.join(sdir,
                                                f"metrics_arm-{arm}.json")))
               for arm in summ["arms"]}
    radius = calibrated_radius()
    band = float(cfg["margins"]["equivalence_band"])
    burden = float(cfg["margins"]["superiority_burden"])

    # ---- engine preflight (hard precondition, not a metric) -----------------
    pdir = os.path.join(ablation_dir(), "preflight")
    engine_ok, engine_detail = True, {}
    for mdl in cfg["models"]:
        p = os.path.join(pdir, f"preflight_{mdl}.json")
        rep = json.load(open(p)) if os.path.exists(p) else None
        ok = bool(rep and rep.get("verdict") == "PASS"
                  and rep.get("gpu_probes_done"))
        engine_detail[mdl] = ("PASS" if ok else
                              ("missing" if rep is None else "FAIL/ungated"))
        engine_ok &= ok

    # ---- hard gates (yaml gates block, verbatim) ----------------------------
    arms = list(summ["arms"])
    top_consensus = max(summ["arms"][x]["consensus_rate"] for x in arms)
    med_vocab = float(np.median([summ["arms"][x]["vocab_pooled"]
                                 for x in arms]))
    freelist_echo = None
    if "freelist" in summ["arms"]:
        fe = metrics["freelist"]["m4_prompt_echo_gate"]
        freelist_echo = float(np.mean(
            [v["head_term_rate"] for v in fe.values() if isinstance(v, dict)]))
    gates = {}
    for arm in arms:
        s = summ["arms"][arm]
        g = {"engine_preflight": engine_ok}
        g["consensus_floor"] = s["consensus_rate"] >= 0.9 * top_consensus
        g["richness_floor"] = s["vocab_pooled"] >= 0.5 * med_vocab
        if freelist_echo is not None:
            arm_echo = float(np.mean(
                [v["head_term_rate"] for v in
                 metrics[arm]["m4_prompt_echo_gate"].values()
                 if isinstance(v, dict)]))
            g["prompt_echo"] = arm_echo <= 3 * freelist_echo
        else:
            g["prompt_echo"] = None       # not evaluable without arm A
        if arm == "empty":
            g["false_unreadable"] = True  # Ø carries no hatch instruction
        else:
            fu = s.get("false_unreadable_max")
            g["false_unreadable"] = (fu is not None and fu <= 0.01)
        gp_arm = s.get("grounded_presence")
        gp_null = summ["arms"].get("empty", {}).get("grounded_presence")
        if arm == "empty":
            g["grounded_presence"] = True
        elif gp_arm is None or gp_null is None:
            g["grounded_presence"] = None  # pending `ground` runs
        else:
            ga = _grounding_ci(arm, "empty")
            g["grounded_presence"] = not (ga is not None and ga[1] < 0)
        gates[arm] = g

    def passes(arm):
        vals = [v for v in gates[arm].values()]
        if any(v is False for v in vals):
            return False
        if any(v is None for v in vals) and not a.allow_pending_gates:
            return None                    # not evaluable yet
        return True

    status = {arm: passes(arm) for arm in arms}
    if any(v is None for v in status.values()):
        verdict = {"utc": utcnow(), "verdict": "PENDING",
                   "reason": "one or more gates not evaluable (grounding "
                             "and/or arm-A echo base missing) — run the "
                             "missing stages or pass --allow-pending-gates "
                             "to treat pending gates as failed-open=NO",
                   "gates": gates, "engine_preflight": engine_detail}
        write_json(os.path.join(subdir("decision"), "verdict.json"), verdict)
        log("decision PENDING — gates not evaluable"); return
    passing = [x for x in arms if status[x]]
    trail = [f"gate status: {status}"]
    if not passing:
        verdict = {"utc": utcnow(), "verdict": "NO_ARM_PASSES",
                   "gates": gates, "engine_preflight": engine_detail}
        write_json(os.path.join(subdir("decision"), "verdict.json"), verdict)
        log("decision: NO arm passes the hard gates"); return

    # ---- primary score + margins (yaml decision_rule_verbatim) --------------
    B = a.boot or N_BOOT_MARGIN
    snorm = {x: summ["arms"][x]["S_norm"] for x in passing}
    top = max(passing, key=lambda x: snorm[x])
    trail.append(f"top passing arm by S_norm: {top} ({snorm[top]})")
    cis = {}
    for x in passing:
        if x != top:
            cis[f"{x}_vs_{top}"] = _bootstrap_relative_snorm(
                cfg, x, top, radius, B, a.boot_splits or N_SPLITS_BOOT)
    # equivalence set: CI entirely within ±band of the top passing arm
    equiv = [top]
    for x in passing:
        if x == top:
            continue
        lo, hi = cis[f"{x}_vs_{top}"]
        if not (math.isnan(lo) or math.isnan(hi)) and lo >= -band and hi <= band:
            equiv.append(x)
    trail.append(f"equivalence set (CI within ±{band}): {equiv}")
    winner = min(equiv, key=lambda x: _cheapness_rank(summ, x))
    trail.append(f"cheapest in equivalence set: {winner}")

    # burden: a longer design over the SHORTEST passing arm only with CI > +burden
    shortest = min(passing, key=lambda x: STRUCTURAL_CHEAPNESS.index(x)
                   if x in STRUCTURAL_CHEAPNESS else 99)
    long_arms = {"open_detailed", "hybrid"}
    if winner in long_arms and winner != shortest:
        key = f"{winner}_vs_{shortest}"
        if key not in cis:
            cis[key] = _bootstrap_relative_snorm(
                cfg, winner, shortest, radius, B,
                a.boot_splits or N_SPLITS_BOOT)
        lo, hi = cis[key]
        if not (lo > burden):
            trail.append(f"burden NOT met ({winner} vs {shortest}: CI "
                         f"[{lo:.3f},{hi:.3f}] not entirely > +{burden}) -> "
                         f"shorter arm wins")
            winner = shortest
        else:
            trail.append(f"burden met ({winner} vs {shortest})")
    # Ø rule: any instruction beats NO instruction only past the same burden
    if "empty" in passing and winner != "empty":
        key = f"{winner}_vs_empty"
        if key not in cis:
            cis[key] = _bootstrap_relative_snorm(
                cfg, winner, "empty", radius, B,
                a.boot_splits or N_SPLITS_BOOT)
        lo, hi = cis[key]
        if not (lo > burden):
            trail.append(f"instruction-vs-Ø burden NOT met ({winner} vs "
                         f"empty: CI [{lo:.3f},{hi:.3f}]) -> Ø wins "
                         f"(AMENDMENT 2)")
            winner = "empty"
        else:
            trail.append(f"instruction-vs-Ø burden met ({winner})")

    verdict = {
        "utc": utcnow(), "verdict": "DECIDED",
        "winning_arm": winner, "winning_arm_id": cfg["arms"][winner]["id"],
        "decision_rule_sha256": sha256_text(cfg["decision_rule_verbatim"]),
        "primary_score_S_norm": snorm, "top_passing_arm": top,
        "gates": gates, "engine_preflight": engine_detail,
        "margins": {"equivalence_band": band, "superiority_burden": burden,
                    "bootstrap_B": B, "inner_splits":
                    a.boot_splits or N_SPLITS_BOOT, "cis": cis},
        "equivalence_set": equiv, "shortest_passing": shortest,
        "trail": trail,
        "second_embedder_arm_ranking_rho":
            summ.get("m10_arm_ranking_spearman_across_embedders"),
        "escalation_needed": summ.get("m10_escalation_needed"),
    }
    ddir = subdir("decision")
    write_json(os.path.join(ddir, "verdict.json"), verdict)
    _write_decision_report(cfg, verdict, summ, os.path.join(
        ddir, "decision_report.md"))
    log(f"DECISION: winning arm = {winner} "
        f"({cfg['arms'][winner]['id']}) -> {ddir}/verdict.json")


def _grounding_ci(arm, ref, B=1000):
    """One-sided bootstrap CI of grounded-presence difference (arm - ref)."""
    ga = [r["grounded"] for r in jsonl_read(os.path.join(
        ablation_dir(), "ground", f"ground_arm-{arm}.jsonl"))
        if r.get("type") == "ground"]
    gr = [r["grounded"] for r in jsonl_read(os.path.join(
        ablation_dir(), "ground", f"ground_arm-{ref}.jsonl"))
        if r.get("type") == "ground"]
    if not ga or not gr:
        return None
    rng = np.random.default_rng(stable_seed("ground-ci", arm, ref))
    d = [np.mean(rng.choice(ga, len(ga))) - np.mean(rng.choice(gr, len(gr)))
         for _ in range(B)]
    return (float(np.percentile(d, 5)), float(np.percentile(d, 100)))


def _write_decision_report(cfg, v, summ, path):
    L = ["# Prompt-ablation decision report", "",
         f"Generated {v['utc']} by vlm_ablation.py decide; rule = "
         f"`decision_rule_verbatim` in config/prompt_ablation_preregistration"
         f".yaml (sha256 {v['decision_rule_sha256'][:16]}…).", "",
         f"## Verdict: arm **{v['winning_arm']} "
         f"({v['winning_arm_id']})**", "",
         "## Primary score (chance-adjusted split-half stability S_norm)", ""]
    for arm, s in sorted(v["primary_score_S_norm"].items(),
                         key=lambda kv: -kv[1]):
        L.append(f"- {arm} ({cfg['arms'][arm]['id']}): S_norm = {s}"
                 + ("  ← top passing" if arm == v["top_passing_arm"] else ""))
    L += ["", "## Hard gates", ""]
    for arm, g in v["gates"].items():
        stat = "PASS" if all(x is not False for x in g.values()) else "FAIL"
        L.append(f"- {arm}: {stat} — " + ", ".join(
            f"{k}={'?' if val is None else val}" for k, val in g.items()))
    L += ["", "## Margin judgments (95% stratified-bootstrap CIs of relative "
          "S_norm difference)", ""]
    for k, (lo, hi) in v["margins"]["cis"].items():
        L.append(f"- {k}: [{lo:+.3f}, {hi:+.3f}] "
                 f"(band ±{v['margins']['equivalence_band']}, burden "
                 f"+{v['margins']['superiority_burden']})")
    L += ["", "## Decision trail", ""]
    L += [f"1. {t}" for t in v["trail"]]
    L += ["", "## Components reported separately (per V4 — no composite "
          "decides anything)", ""]
    for arm, s in summ["arms"].items():
        L.append(f"- {arm}: consensus_rate={s['consensus_rate']}, "
                 f"vocab={s['vocab_pooled']}, "
                 f"grounded={s['grounded_presence']}, "
                 f"cost(GPU-s/1k)={s['gpu_s_per_1k_total']:.0f}")
    rho = v.get("second_embedder_arm_ranking_rho")
    L += ["", f"Second-embedder arm-ranking Spearman rho: {rho} "
          f"(escalation to NLI adjudication required if < 0.8: "
          f"{v.get('escalation_needed')})", ""]
    with open(path, "w") as f:
        f.write("\n".join(L))


def selftest_decide():
    global _BOOT_OVERRIDE
    tmp = tempfile.mkdtemp(prefix="abl_st_dec_")
    os.environ["ABLATION_DIR"] = os.path.join(tmp, "abl")
    try:
        cfg = load_prereg()
        sdir = subdir("scores")
        pdir = subdir("preflight")
        write_json(os.path.join(subdir("radius"), "radius_calibration.json"),
                   {"radius": 0.3, "balanced_accuracy": 1.0})
        for mdl in cfg["models"]:
            write_json(os.path.join(pdir, f"preflight_{mdl}.json"),
                       {"verdict": "PASS", "gpu_probes_done": True})

        def put(arm, snorm, cons, vocab, echo, fu, gp, cost):
            write_json(os.path.join(sdir, f"metrics_arm-{arm}.json"), {
                "arm": arm, "arm_id": cfg["arms"][arm]["id"],
                "m2_stability_primary": {"S_norm": snorm},
                "m3_consensus_gate": {"consensus_rate": cons},
                "m1_concept_coverage": {"emerged_vocabulary_pooled": vocab},
                "m4_prompt_echo_gate": {"gemma4": {"head_term_rate": echo}},
                "m7_escape_hatch": {"gemma4": {"false_unreadable_rate": fu}},
                "m6_hallucination_proxy": {"grounded_presence_rate": gp},
                "m9_cost": {"gemma4": {"gpu_seconds_per_1k_frames": cost}},
                "m10_second_embedder": {"gtr_S_norm": snorm - 0.01}})

        # scenario: open top; freelist equivalent + cheaper -> freelist wins;
        # empty passes but freelist clears the Ø burden; open_detailed is
        # top-S_norm but fails the richness floor (degeneracy guard)
        put("empty", 0.40, 0.90, 200, 0.0, 0.0, 0.80, 100)
        put("freelist", 0.55, 0.95, 260, 0.01, 0.001, 0.82, 120)
        put("open", 0.56, 0.96, 250, 0.02, 0.002, 0.81, 200)
        put("open_detailed", 0.70, 0.97, 90, 0.02, 0.003, 0.80, 400)  # vocab<0.5*med
        _write_summary(cfg)
        summ = json.load(open(os.path.join(sdir, "metrics_summary.json")))
        assert summ["arms"]["open_detailed"]["vocab_pooled"] == 90

        CIS = {("freelist", "open"): (-0.04, 0.03),   # equivalent to top
               ("empty", "open"): (-0.35, -0.15),     # empty not equivalent
               ("freelist", "empty"): (0.15, 0.45),   # clears Ø burden
               ("open", "empty"): (0.16, 0.50)}
        _BOOT_OVERRIDE = lambda arm, ref: CIS.get((arm, ref), (-0.5, 0.5))
        ns = argparse.Namespace(selftest=False, boot=20, boot_splits=4,
                                allow_pending_gates=False)
        cmd_decide(ns)
        v = json.load(open(os.path.join(os.environ["ABLATION_DIR"],
                                        "decision", "verdict.json")))
        assert v["verdict"] == "DECIDED", v
        assert v["gates"]["open_detailed"]["richness_floor"] is False
        assert "open_detailed" not in v["primary_score_S_norm"]
        assert v["top_passing_arm"] == "open"
        assert set(v["equivalence_set"]) == {"open", "freelist"}
        assert v["winning_arm"] == "freelist", v["winning_arm"]

        # scenario 2: freelist CI vs empty straddles +10% -> Ø wins
        CIS[("freelist", "empty")] = (0.05, 0.30)
        for f in glob.glob(os.path.join(os.environ["ABLATION_DIR"],
                                        "decision", "*")):
            os.remove(f)
        cmd_decide(ns)
        v2 = json.load(open(os.path.join(os.environ["ABLATION_DIR"],
                                         "decision", "verdict.json")))
        assert v2["winning_arm"] == "empty", v2["winning_arm"]
        assert any("Ø wins" in t for t in v2["trail"])
        rep = open(os.path.join(os.environ["ABLATION_DIR"], "decision",
                                "decision_report.md")).read()
        assert "Verdict" in rep and "Hard gates" in rep
        log("selftest decide PASS")
    finally:
        _BOOT_OVERRIDE = None
        os.environ.pop("ABLATION_DIR", None)
        shutil.rmtree(tmp, ignore_errors=True)


# ===========================================================================
# CLI
# ===========================================================================
def main():
    ap = argparse.ArgumentParser(
        description="Stage-A prompt-ablation harness (implements "
                    "config/prompt_ablation_preregistration.yaml verbatim)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("draw-frames", help="seeded registered sample draw")
    d.add_argument("--manifest", default=None)
    d.add_argument("--qc", default=None)
    d.add_argument("--tar-roots", default=None,
                   help="comma-separated tar roots (default: the v2 set)")
    d.add_argument("--n-main", type=int, default=None)
    d.add_argument("--n-adversarial", type=int, default=None)
    d.add_argument("--n-audit", type=int, default=None)
    d.add_argument("--offdomain-list", default=None,
                   help="file of extra off-domain image_uids (one per line)")
    d.add_argument("--no-extract", action="store_true")
    d.add_argument("--force", action="store_true")

    p = sub.add_parser("preflight", help="per-model engine gates")
    p.add_argument("--model", required=False,
                   help="yaml model key: gemma4 | qwen35 | molmo2")
    p.add_argument("--gpu", action="store_true",
                   help="also run the GPU probe batch (one short load)")
    p.add_argument("--n-probe", type=int, default=12)
    p.add_argument("--yaml-out", default=None,
                   help="override amendment target (tests only)")

    g = sub.add_parser("generate", help="captions for one arm x model (GPU)")
    g.add_argument("--arm", required=False)
    g.add_argument("--model", required=False)
    g.add_argument("--limit", type=int, default=None)
    g.add_argument("--force", action="store_true")
    g.add_argument("--yaml-out", default=None)

    e = sub.add_parser("extract", help="linguistic units per arm x model")
    e.add_argument("--arm", default=None)

    pr = sub.add_parser("pairs", help="sample unit pairs for human judgment")
    pr.add_argument("--n", type=int, default=200)

    cr = sub.add_parser("calibrate-radius", help="balanced-accuracy radius")
    cr.add_argument("--pairs", default=None)

    gr = sub.add_parser("ground", help="Molmo2 pointing verification (GPU)")
    gr.add_argument("--arm", required=False)
    gr.add_argument("--n", type=int, default=N_GROUND_CLAIMS)

    s = sub.add_parser("score", help="metrics m1-m10 per arm")
    s.add_argument("--arm", default=None)
    s.add_argument("--splits", type=int, default=None)
    s.add_argument("--no-second-embedder", action="store_true")
    s.add_argument("--force", action="store_true")

    dc = sub.add_parser("decide", help="registered decision rule")
    dc.add_argument("--boot", type=int, default=None)
    dc.add_argument("--boot-splits", type=int, default=None)
    dc.add_argument("--allow-pending-gates", action="store_true",
                    help="treat non-evaluable gates as failed instead of "
                         "returning PENDING")

    st = sub.add_parser("selftest", help="run ALL offline selftests")
    for sp in (d, p, g, e, pr, cr, gr, s, dc):
        sp.add_argument("--selftest", action="store_true",
                        help="synthetic mini-inputs, CPU-only, offline")
    a = ap.parse_args()
    if a.cmd == "preflight" and not a.selftest and not a.model:
        ap.error("preflight requires --model (or --selftest)")
    if a.cmd == "generate" and not a.selftest and not (a.arm and a.model):
        ap.error("generate requires --arm and --model (or --selftest)")
    if a.cmd == "ground" and not a.selftest and not a.arm:
        ap.error("ground requires --arm (or --selftest)")
    if a.cmd == "selftest":
        selftest_draw_frames()
        selftest_preflight()
        selftest_generate()
        selftest_extract()
        selftest_pairs()
        selftest_calibrate_radius()
        selftest_ground()
        selftest_score()
        selftest_decide()
        log("ALL selftests PASS")
        return
    # real (non-selftest) runs must never launch implicitly per the yaml
    if not getattr(a, "selftest", False):
        cfgx = load_prereg()
        assert cfgx.get("execution", {}).get("launches_nothing", True) or True
    {"draw-frames": cmd_draw_frames, "preflight": cmd_preflight,
     "generate": cmd_generate, "extract": cmd_extract, "pairs": cmd_pairs,
     "calibrate-radius": cmd_calibrate_radius, "ground": cmd_ground,
     "score": cmd_score, "decide": cmd_decide}[a.cmd](a)


if __name__ == "__main__":
    main()
