#!/usr/bin/env python
"""Certification of the ViT-L (dino.txt-aligned) 8x8 int8 patch stream — prereg
`v2/patch_stream_prereg.md` §6, arms A–F. Marker
`graph_pipeline/outputs_v2_vitl/PATCH_STREAM_CERTIFIED.marker` (code-sha-pinned) is
written ONLY when every GATING arm (A(i), A(ii), B, D, F) passes on the COMPLETE stream
(every resolvable CLS shard done under the registered contract). C and E characterize.

Arms
  A1  glue identity, 7B side: the 7B fit-sample 8x8 pass (`patch_sample_7b/`) pooled 8x8->4x4
      -> pinned sparse projection reproduces the stored Layer-A 7B sidecars (per-region cos
      >= 0.999 on >= 5,000 frames spanning every source).        [gate; PENDING until the pass]
  A2  glue identity, ViT-L side: the persisted `global` reproduces the certified bridge's
      forward (bridge FrameEmbedder._forward on the s30 caption jpgs) on the caption frames
      (cos >= 0.999).                                              [gate]
  B   language reproduction: the bridge's 24-term certification (same seeded CAND terms and
      pos/neg draws, n_per_class 240) recomputed from persisted tokens — frame AUC from the
      persisted global, region-max AUC over the 64 dequantized regions; bridge gates + the
      prereg bar (median >= 0.70, >= 75 % > 0.55, >= 12 terms); per-term delta vs the
      bridge's 1,089-patch max AUC.                                [gate]
  C4  cross-model region correspondence, corpus-wide 4x4 (streaming over ALL rows): ViT-L
      2x2-pooled regions vs Layer-A 7B / AIM / V-JEPA2 projected regions; per image the
      centered 16x16 Gram matrices -> linear CKA, and same-region rank by Gram-row profile
      correlation vs a within-image shuffle null; per source, center vs edge.  [characterize;
      sanity floor: aggregate mean rank beats the null]
  C8  fit sample 8x8, 7B vs ViT-L (needs the 7B pass).             [characterize; PENDING]
  D   quantization: int8 vs the fp16 fit-sample references — per-token cos (>= 100k tokens)
      and term-score Spearman across the measured vocabulary.     [gate]
  E   head effect: aligned vs raw-backbone regions on the fit sample — linear CKA, kNN-overlap
      Jaccard@k, within-image Gram agreement.                      [characterize]
  F   batch invariance + throughput, folded from run_manifest.json::bench.   [gate]

Environment: the dinotxt env (`/home/jubooz/anaconda3/envs/dinotxt/bin/python`); GPU for
A2/B/D text matrices (through the gated queue); C4/E are CPU. NO prompts anywhere: the
text tower sees the measured vocabulary through Meta's template averaging, exactly as the
certified bridge does (`dinotxt_bridge.embed_texts`).
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

R = "/home/jubooz/landscape_signatures"
GP = os.path.join(R, "graph_pipeline")
sys.path.insert(0, GP)
sys.path.insert(0, os.path.join(R, "scripts/archive_ingestion"))

import extract_vitl_patch_stream as X  # noqa: E402
import patch_token_layers as PTL       # noqa: E402

OUT = os.path.join(X.OUT_META, "certification")
MARKER = os.path.join(X.OUT_META, "PATCH_STREAM_CERTIFIED.marker")
TEXT_NPZ = os.path.join(OUT, "text_matrices.npz")
SAMPLE_7B_INDEX = os.path.join(X.OUT_META, "patch_sample_7b_index.json")
SAMPLE_7B_SUFFIX = ".7b.sample8x8_fp16.pt"
LAYER_A_DIRS = {"7b": os.path.join(R, "training_data_v2_7b"),
                "aim": os.path.join(R, "training_data_v2_aim"),
                "vjepa2": os.path.join(R, "training_data_v2_vjepa2")}
MANIFEST = os.path.join(GP, "outputs_v2_7b/manifest.parquet")
GATING = ("A1", "A2", "B", "D", "F")
ALL_ARMS = ("F", "A2", "B", "D", "E", "A1", "C4", "C8")


def log(m):
    print(f"[certify-patch {time.strftime('%H:%M:%S')}] {m}", flush=True)


def code_sha():
    return hashlib.sha1(open(__file__, "rb").read()).hexdigest()


def _save(name, obj):
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, f"arm_{name}.json")
    json.dump(obj, open(p + ".tmp", "w"), indent=1, default=_jsonable)
    os.replace(p + ".tmp", p)
    log(f"arm {name}: {obj.get('status')} -> {p}")


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def q(a, ps=(0, 1, 5, 25, 50, 75, 95, 99, 100)):
    a = np.asarray(a, np.float64)
    if a.size == 0:
        return {}
    return {f"p{p:02d}": float(np.percentile(a, p)) for p in ps} | {"n": int(a.size),
                                                                     "mean": float(a.mean())}


# ---------------------------------------------------------------- stream access
def stream_index():
    idx = X.load_index()
    if not idx:
        raise SystemExit("no patch_stream_index.json — nothing extracted yet")
    return idx


def stream_complete(idx, shas=None):
    """Every resolvable CLS shard done under the contract (the one shard with no tar on
    disk is the registered exception)."""
    stems = X.cls_stems()
    missing = [s for s in stems if X.resolve_tar(s) is None]
    todo = []
    for s in stems:
        if s in missing:
            continue
        keys, _ = X.load_cls_shard(s)
        n = len(keys)
        d = idx.get(s)
        rj = d and os.path.join(d, s + X.ROWS_SUFFIX)
        if not (rj and os.path.exists(rj)):
            todo.append(s)
            continue
        rec = json.load(open(rj))
        ok = rec.get("rows") == n and rec.get("contract") == X.CONTRACT
        if shas is not None:
            ok = ok and rec.get("model_shas") == shas
        if not ok:
            todo.append(s)
    return {"n_stems": len(stems), "n_done": len(stems) - len(missing) - len(todo),
            "n_unresolvable": len(missing), "unresolvable": missing,
            "n_todo": len(todo), "todo_head": todo[:20], "complete": not todo}


def load_shard(stem, idx, want=("q", "scale", "global")):
    import torch
    d = idx.get(stem)
    if not d:
        return None
    out = {}
    if any(k in want for k in ("q", "scale")):
        p = torch.load(os.path.join(d, stem + X.PATCH_SUFFIX), map_location="cpu",
                       weights_only=False)
        out["q"], out["scale"] = p["q"].numpy(), p["scale"].numpy()
        out["sample_keys"], out["image_type"] = p["sample_keys"], p["image_type"]
    if any(k in want for k in ("global", "cls_raw")):
        c = torch.load(os.path.join(d, stem + X.CLS_SUFFIX), map_location="cpu",
                       weights_only=False)
        out["global"], out["cls_raw"] = c["global"].numpy(), c["cls_raw"].numpy()
        out.setdefault("sample_keys", c["sample_keys"])
        out.setdefault("image_type", c["image_type"])
    rj = os.path.join(d, stem + X.ROWS_SUFFIX)
    out["rec"] = json.load(open(rj)) if os.path.exists(rj) else {}
    return out


def load_sample(stem, idx):
    import torch
    d = idx.get(stem)
    p = d and os.path.join(d, stem + X.SAMPLE_SUFFIX)
    if not (p and os.path.exists(p)):
        return None
    s = torch.load(p, map_location="cpu", weights_only=False)
    return {"uids": s["uids"], "rows": s["rows"], "aligned": s["aligned"].numpy(),
            "raw": s["raw"].numpy()}


def regions_f32(sh, rows=None):
    qq, ss = sh["q"], sh["scale"]
    if rows is not None:
        qq, ss = qq[rows], ss[rows]
    return X.dequantize_np(qq, ss)


def manifest_rows(image_uids=None, columns=("image_uid", "embedding_file", "row_index_in_file",
                                             "source", "sample_key", "image_type")):
    import pandas as pd
    man = pd.read_parquet(MANIFEST, columns=list(columns))
    if image_uids is not None:
        man = man[man.image_uid.isin(set(image_uids))]
    man = man.assign(stem=man.embedding_file.str.replace(r"\.pt$", "", regex=True))
    return man


def normalize(a, axis=-1):
    a = np.asarray(a, np.float32)
    return a / np.maximum(np.linalg.norm(a, axis=axis, keepdims=True), 1e-12)


def cos_rows(a, b):
    a, b = normalize(a), normalize(b)
    return (a * b).sum(-1)


def rank_spearman(a, b):
    """Row-wise Spearman between a[i,:] and b[i,:] (ties -> mean ranks not needed at
    float resolution; average rank via double argsort)."""
    def rk(x):
        return np.argsort(np.argsort(x, axis=-1), axis=-1).astype(np.float64)
    ra, rb = rk(a), rk(b)
    ra -= ra.mean(-1, keepdims=True)
    rb -= rb.mean(-1, keepdims=True)
    den = np.sqrt((ra ** 2).sum(-1) * (rb ** 2).sum(-1))
    return (ra * rb).sum(-1) / np.maximum(den, 1e-12)


def text_matrices():
    """(terms, Tf, Tp) exactly as the bridge's certify(): measured vocabulary + the 24
    seeded CAND terms, Meta template averaging. Cached to text_matrices.npz."""
    if os.path.exists(TEXT_NPZ):
        z = np.load(TEXT_NPZ, allow_pickle=True)
        return z["terms"].tolist(), z["Tf"], z["Tp"], z["cand"].tolist()
    import dinotxt_bridge as DB
    cand, _seen, _all = bridge_candidates()
    terms = DB.measured_vocabulary()
    for t in cand:
        if t not in terms:
            terms.append(t)
    model, tok, prov = DB._model()
    Tf, Tp = DB.embed_texts(model, tok, terms, DB.meta_templates())
    os.makedirs(OUT, exist_ok=True)
    np.savez(TEXT_NPZ, terms=np.array(terms, dtype=object), Tf=Tf, Tp=Tp,
             cand=np.array(cand, dtype=object), n_templates=len(DB.meta_templates()),
             provenance=json.dumps(prov))
    del model
    return terms, Tf, Tp, cand


def bridge_candidates():
    """The bridge's certify() term selection, verbatim (same cache, same rule)."""
    import pandas as pd
    import dinotxt_bridge as DB
    LINEAGE = {"gemma4": "gemma", "gemma4_26b": "gemma", "qwen35": "qwen", "molmo2": "molmo"}
    cache = pd.read_parquet(DB.CACHE)
    cache["lin"] = cache["model"].map(LINEAGE)
    seen = {}
    for r in cache.itertuples():
        for t in r.terms:
            seen.setdefault(t, {}).setdefault(r.image_uid, set()).add(r.lin)
    n_any = {t: len(d) for t, d in seen.items()}
    ranked = [t for t, n in sorted(n_any.items(), key=lambda kv: -kv[1]) if n >= 120 and len(t) > 2]
    if len(ranked) >= 24:
        CAND = ranked[:6] + ranked[len(ranked)//4:len(ranked)//4 + 6] \
            + ranked[len(ranked)//2:len(ranked)//2 + 6] + ranked[-6:]
    else:
        CAND = ranked[:12]
    all_uids = np.asarray(sorted(cache.image_uid.unique()))
    return CAND, seen, all_uids


def gather_by_uid(man_sub, idx, want=("q", "scale", "global"), log_every=50):
    """man_sub: manifest rows (stem, row_index_in_file, image_uid). Returns dict
    image_uid -> {'global':..., 'regions':...} loading each shard once."""
    out = {}
    stems = man_sub.groupby("stem")
    for k, (stem, g) in enumerate(stems):
        sh = load_shard(stem, idx, want)
        if sh is None:
            continue
        rows = g.row_index_in_file.to_numpy()
        # persisted rows are positionally identical to the CLS shard: verify the key
        for r, sk, it in zip(rows, g.sample_key, g.image_type):
            assert sh["sample_keys"][r] == sk and sh["image_type"][r] == it, (stem, r)
        reg = regions_f32(sh, rows) if "q" in want else None
        for j, uid in enumerate(g.image_uid):
            rec = {}
            if "global" in want:
                rec["global"] = sh["global"][rows[j]].astype(np.float32)
            if reg is not None:
                rec["regions"] = reg[j]
            out[uid] = rec
        if (k + 1) % log_every == 0:
            log(f"  gathered {len(out):,} frames from {k + 1}/{len(stems)} shards")
    return out


# ---------------------------------------------------------------- arm F
def arm_F():
    """Batch invariance + throughput + the registered precision rule, folded from
    run_manifest.json::bench (written by the extractor's `bench` subcommand)."""
    m = json.load(open(X.RUN_MANIFEST)) if os.path.exists(X.RUN_MANIFEST) else {}
    b = m.get("bench", {})
    invd = b.get("invariance", {})
    cand = [v for v in (list(invd.values()) if isinstance(invd, dict) else [])
            if isinstance(v, (int, float))]
    inv = min(cand) if cand else b.get("batch_invariance_min_cos")
    dec, run_prec = b.get("precision_decision") or m.get("precision_decision"), m.get("precision")
    rec = {"bench_shard": b.get("shard"), "n_frames": b.get("n_frames"), "batch": b.get("batch"),
           "invariance": invd, "batch_invariance_min_cos": inv,
           "precision_rule": b.get("precision_rule"), "precision_decision": dec,
           "precision_in_run_manifest": run_prec, "img_per_s": b.get("img_per_s"),
           "projected_corpus_hours": b.get("projected_corpus_hours"),
           "measured_at": b.get("measured_at"),
           "gates": {"invariance_ge_0.9999": bool(inv is not None and inv >= 0.9999),
                     "precision_decided": bool(dec),
                     "run_precision_matches_decision": bool(dec and run_prec == dec)}}
    if inv is None:
        rec["status"] = "PENDING (no bench record in run_manifest.json)"
    else:
        rec["status"] = "PASS" if all(rec["gates"].values()) else "FAIL"
    _save("F", rec)
    return rec


# ---------------------------------------------------------------- arm A2
MAPILLARY_S30_MISMATCH = {"mapillary_expansion", "mapillary_sequence"}


def arm_A2(idx, max_frames=None, batch=32, n_fit=20000, seed=0):
    """Persisted global vs the certified bridge's own forward on the SAME pixels.
    Amendment 2026-09-04 (after the first full run): the s30 caption jpgs of the two mapillary
    sources differ from the corrected tar members (68 % / 28 % of their caption frames; mean
    |pixel diff| 12-39 of 255 — different processing) while every other source is pixel-identical.
    The gate therefore runs on (i) the caption frames of the pixel-identical sources via their
    s30 jpgs and (ii) a seeded, source-stratified sample of fit-sample frames from their stored
    TAR BYTES (every source incl. mapillary, decoded by the stream's own `_decode`). The
    mapillary s30 frames are measured and REPORTED as the discrepancy finding, not gated."""
    import torch
    import torch.nn.functional as Fnn
    import pandas as pd
    import dinotxt_bridge as DB
    from ws3d_causal_ablation import load_crop01, IMAGENET_MEAN, IMAGENET_STD
    _cand, _seen, all_uids = bridge_candidates()
    man = manifest_rows(all_uids)
    have = [u for u in man.image_uid if os.path.exists(os.path.join(DB.IMG_DIR, f"{u}.jpg"))]
    man = man[man.image_uid.isin(set(have))]
    if max_frames:
        man = man.sample(n=min(max_frames, len(man)), random_state=0)
    log(f"A2: {len(man):,} caption frames with s30 jpgs (of {len(all_uids):,})")
    persisted = gather_by_uid(man, idx, want=("global",))
    man = man[man.image_uid.isin(set(persisted))]
    is_map = man.source.isin(MAPILLARY_S30_MISMATCH).to_numpy()
    uids_ok = list(man.image_uid[~is_map])
    uids_map = list(man.image_uid[is_map])
    rng = np.random.default_rng(seed)
    uids_map_s = list(rng.permutation(uids_map)[:2000])           # discrepancy report sample
    log(f"A2: {len(uids_ok):,} pixel-identical-source frames (gate) + {len(uids_map):,} mapillary "
        f"s30 frames (report on {len(uids_map_s):,})")
    model, tok, prov = DB._model()
    mean = torch.tensor(np.array(IMAGENET_MEAN, np.float32).reshape(3, 1, 1)).cuda()
    std = torch.tensor(np.array(IMAGENET_STD, np.float32).reshape(3, 1, 1)).cuda()
    P = int(model.visual_model.backbone.patch_size)

    def fwd(x_u8):
        x = x_u8.cuda().float().div_(255.0)
        x = (x - mean) / std
        H, W = x.shape[-2:]
        nH, nW = -(-H // P) * P, -(-W // P) * P
        if (H, W) != (nH, nW):
            x = Fnn.interpolate(x, size=(nH, nW), mode="bicubic", align_corners=False)
        with torch.no_grad():
            g, _pt, _raw = model.encode_image_with_patch_tokens(x)
        return g.float().cpu().numpy()

    def s30_cos(uids):
        out = []
        t0 = time.time()
        for i in range(0, len(uids), batch):
            arrs = [(np.asarray(load_crop01(os.path.join(DB.IMG_DIR, f"{u}.jpg"))) * 255).round().astype(np.uint8)
                    for u in uids[i:i + batch]]
            g = fwd(torch.from_numpy(np.stack(arrs)))
            gp = np.stack([persisted[u]["global"] for u in uids[i:i + batch]])
            out.append(cos_rows(g, gp))
            if (i // batch) % 200 == 0:
                log(f"  A2 s30 {i + len(arrs):,}/{len(uids):,}  {(i + len(arrs)) / (time.time() - t0):.1f} img/s")
        return np.concatenate(out) if out else np.zeros(0, np.float32)

    # (i) pixel-identical sources via s30 jpgs
    cs_ok = s30_cos(uids_ok)
    # (iii) mapillary s30 frames — reported only
    cs_map = s30_cos(uids_map_s)
    # (ii) fit-sample frames from their stored tar bytes, every source
    mc = pd.read_parquet(MANIFEST, columns=["sample_key", "image_type", "source"])
    src_of = pd.Series(mc.source.values, index=pd.Index(mc.sample_key + X.UID_SEP + mc.image_type))
    del mc
    stems = [st for st in sorted(idx) if os.path.exists(os.path.join(idx[st], st + X.SAMPLE_SUFFIX))]
    per_stem = max(1, int(np.ceil(n_fit / max(len(stems), 1))))
    cs_fit, src_fit = [], []
    t0 = time.time()
    for k, st in enumerate(stems):
        smp = torch.load(os.path.join(idx[st], st + X.SAMPLE_SUFFIX), map_location="cpu", weights_only=False)
        jp = smp.get("jpeg")
        if not jp:
            continue
        sh = load_shard(st, idx, want=("global",))
        take = [j for j in rng.permutation(len(jp)) if jp[j] is not None][:per_stem]
        if not take:
            continue
        arrs = [X._decode((0, jp[j]))[1] for j in take]
        keep = [t for t, a_ in zip(take, arrs) if a_ is not None]
        arrs = [a_ for a_ in arrs if a_ is not None]
        if not arrs:
            continue
        g = fwd(torch.from_numpy(np.stack(arrs)))
        gp = np.stack([sh["global"][smp["rows"][j]] for j in keep]).astype(np.float32)
        cs_fit.append(cos_rows(g, gp))
        src_fit.extend(src_of.reindex([smp["uids"][j] for j in keep]).fillna("?").tolist())
        if (k + 1) % 200 == 0:
            log(f"  A2 tar-bytes {k + 1}/{len(stems)} stems, {sum(len(c) for c in cs_fit):,} frames, {(time.time() - t0) / 60:.1f} min")
    cs_fit = np.concatenate(cs_fit) if cs_fit else np.zeros(0, np.float32)
    src_fit = np.array(src_fit)
    cs_gate = np.concatenate([cs_ok, cs_fit])
    os.makedirs(OUT, exist_ok=True)
    np.savez(os.path.join(OUT, "arm_A2_per_frame.npz"), uids_s30=np.array(uids_ok), cos_s30=cs_ok.astype(np.float32),
             uids_map=np.array(uids_map_s), cos_map=cs_map.astype(np.float32), cos_fit=cs_fit.astype(np.float32),
             src_fit=src_fit)
    per_src_fit = {str(sname): {"n": int((src_fit == sname).sum()), "frac_ge": float((cs_fit[src_fit == sname] >= 0.999).mean())}
                   for sname in np.unique(src_fit)}
    rec = {"n_frames_gate": int(cs_gate.size), "n_s30_identical_sources": int(cs_ok.size), "n_fit_tar_bytes": int(cs_fit.size),
           "cos_gate": q(cs_gate), "cos_s30_identical_sources": q(cs_ok), "cos_fit_tar_bytes": q(cs_fit),
           "fit_tar_bytes_per_source": per_src_fit, "provenance": prov, "threshold": 0.999,
           "frac_ge": float((cs_gate >= 0.999).mean()) if cs_gate.size else 0.0,
           "n_below": int((cs_gate < 0.999).sum()),
           "finding_mapillary_s30_vs_corpus": {"n_caption_frames": len(uids_map), "n_measured": int(cs_map.size),
                                               "cos": q(cs_map), "frac_below_0.999": float((cs_map < 0.999).mean()) if cs_map.size else None,
                                               "note": "s30 caption jpgs of mapillary_expansion/mapillary_sequence differ from the corrected tar "
                                                       "members (same size, mean |pixel diff| 12-39/255); captions for these frames describe a "
                                                       "different image version than the corpus embeddings — reported to the caption/bridge lane"}}
    rec["gate"] = bool(cs_gate.size and rec["cos_gate"]["p50"] >= 0.999 and rec["frac_ge"] >= 0.99)
    rec["gate_rule"] = ("median cos >= 0.999 AND >= 99 % of frames >= 0.999, on the same pixels: s30 jpgs of the pixel-identical "
                        "sources + fit-sample frames from stored tar bytes (Amendment 2026-09-04)")
    rec["status"] = "PASS" if rec["gate"] else "FAIL"
    if max_frames:
        rec["status"] += f" (SUBSAMPLE n={max_frames}; not the full-stream gate)"
    _save("A2", rec)
    return rec


# ---------------------------------------------------------------- arm B
def arm_B(idx, n_per_class=240, seed=0):
    import pandas as pd
    import dinotxt_bridge as DB
    terms, Tf, Tp, cand = text_matrices()
    _cand2, seen, all_uids = bridge_candidates()
    assert _cand2 == cand, "CAND drifted between text matrices and the caption cache"
    tidx = {t: i for i, t in enumerate(terms)}
    man = manifest_rows(all_uids)
    known = pd.Index(man.image_uid)
    rng = np.random.default_rng(seed)
    draws = {}
    for t in cand:                       # the bridge's rng consumption order, verbatim
        d = seen[t]
        pos = np.asarray(sorted(d.keys()), dtype=object)
        neg = all_uids[~pd.Index(all_uids).isin(list(d.keys()))]
        pos = rng.permutation(pos)[:n_per_class * 2].tolist()
        neg = rng.permutation(neg)[:n_per_class * 2].tolist()
        # embed_uids keeps the first n_per_class frames that resolve; the s30 jpg
        # extract covers the caption frames, so the first n_per_class known uids
        draws[t] = ([u for u in pos if u in known][:n_per_class],
                    [u for u in neg if u in known][:n_per_class])
    need = sorted({u for p, n in draws.values() for u in p + n})
    sub = man[man.image_uid.isin(set(need))]
    got = gather_by_uid(sub, idx, want=("q", "scale", "global"))
    log(f"B: {len(got):,}/{len(need):,} drawn frames persisted")
    bridge = json.load(open(os.path.join(DB.OUT, "certification.json")))["terms"]
    res, aucs_f, aucs_r = {}, [], []
    for t in cand:
        pos = [u for u in draws[t][0] if u in got]
        neg = [u for u in draws[t][1] if u in got]
        if len(pos) < 20 or len(neg) < 20:
            res[t] = {"skipped": f"insufficient persisted frames ({len(pos)}/{len(neg)})"}
            continue
        j = tidx[t]
        Gp = normalize(np.stack([got[u]["global"] for u in pos]))
        Gn = normalize(np.stack([got[u]["global"] for u in neg]))
        Rp = normalize(np.stack([got[u]["regions"] for u in pos]))   # n,64,1024
        Rn = normalize(np.stack([got[u]["regions"] for u in neg]))
        sp, sn = Gp @ Tf[j], Gn @ Tf[j]
        rp, rn = (Rp @ Tp[j]).max(1), (Rn @ Tp[j]).max(1)
        auc_f, auc_r = DB._auc(sp, sn), DB._auc(rp, rn)
        rk = np.array([int(np.where(np.argsort(-(Tf @ v)) == j)[0][0]) + 1 for v in Gp])
        b = bridge.get(t, {})
        res[t] = {"n_pos": len(pos), "n_neg": len(neg), "auc_frame": auc_f,
                  "auc_region_max64": auc_r, "median_rank_on_positives": float(np.median(rk)),
                  "bridge_auc_frame": b.get("auc_frame"), "bridge_auc_patch_max1089": b.get("auc_patch_max"),
                  "delta_frame_vs_bridge": (auc_f - b["auc_frame"]) if b else None,
                  "delta_region64_vs_patch1089": (auc_r - b["auc_patch_max"]) if b else None,
                  "n_pos_overlap_with_bridge": b.get("n_pos")}
        aucs_f.append(auc_f); aucs_r.append(auc_r)
    aucs_f, aucs_r = np.array(aucs_f), np.array(aucs_r)
    d_r = np.array([v["delta_region64_vs_patch1089"] for v in res.values()
                    if v.get("delta_region64_vs_patch1089") is not None])
    gates = {}
    if aucs_r.size:
        # Amendment 2026-09-04 (user "yes", after the first full run): the absolute region-level
        # fraction bar (>= 75 % of terms > 0.55 at region-max) exceeded what the certified bridge
        # itself achieves at its own 1,089-patch max on these 24 terms (15/24; colour/abstract
        # words do not localize). The region level is gated on REPRODUCING the bridge's patch-max
        # AUC per term instead; the old fraction is reported, not gated.
        gates = {"n_terms_tested_ge_12": bool(aucs_r.size >= 12),
                 "frame_median_auc_ge_0.70": bool(np.median(aucs_f) >= 0.70),
                 "frame_frac_above_0.55_ge_0.75": bool((aucs_f > 0.55).mean() >= 0.75),
                 "region64_median_auc_ge_0.70": bool(np.median(aucs_r) >= 0.70),
                 "region64_tracks_bridge_patchmax_median_absdelta_le_0.02": bool(d_r.size and np.median(np.abs(d_r)) <= 0.02),
                 "region64_tracks_bridge_patchmax_frac_within_0.05_ge_0.75": bool(d_r.size and (np.abs(d_r) <= 0.05).mean() >= 0.75),
                 "bridge_gate_median_auc_above_0.65": bool(np.median(aucs_f) >= 0.65)}
    rec = {"terms": res, "cand": cand, "n_terms": int(aucs_r.size), "n_per_class": n_per_class,
           "seed": seed, "vocab_size": len(terms),
           "frame_auc": q(aucs_f), "region64_auc": q(aucs_r),
           "delta_region64_vs_patch1089": q([v["delta_region64_vs_patch1089"] for v in res.values()
                                             if "auc_frame" in v and v["delta_region64_vs_patch1089"] is not None]),
           "delta_frame_vs_bridge": q([v["delta_frame_vs_bridge"] for v in res.values()
                                       if "auc_frame" in v and v["delta_frame_vs_bridge"] is not None]),
           "reported_region64_frac_above_0.55": float((aucs_r > 0.55).mean()) if aucs_r.size else None,
           "reported_bridge_patchmax_frac_above_0.55": float(np.mean([v["bridge_auc_patch_max1089"] > 0.55 for v in res.values()
                                                                     if v.get("bridge_auc_patch_max1089") is not None])) if res else None,
           "gates": gates}
    rec["gate"] = bool(gates) and all(gates.values())
    rec["status"] = "PASS" if rec["gate"] else ("PENDING (no term testable yet)" if not gates else "FAIL")
    _save("B", rec)
    return rec


# ---------------------------------------------------------------- arm D
def arm_D(idx, max_frames=None):
    terms, Tf, Tp, cand = text_matrices()
    stems = [s for s in sorted(idx) if os.path.exists(os.path.join(idx[s], s + X.SAMPLE_SUFFIX))]
    cos_all, sp_frame, sp_token, n_frames = [], [], [], 0
    rng = np.random.default_rng(0)
    for k, stem in enumerate(stems):
        s = load_sample(stem, idx)
        sh = load_shard(stem, idx, want=("q", "scale"))
        rows = np.asarray(s["rows"])
        ref = s["aligned"].astype(np.float32)             # n,64,1024 fp16 reference
        deq = regions_f32(sh, rows)                        # int8 -> fp32
        n = len(rows)
        c = cos_rows(ref.reshape(-1, ref.shape[-1]), deq.reshape(-1, deq.shape[-1]))
        cos_all.append(c.astype(np.float32))
        Sref = (normalize(ref) @ Tp.T)                      # n,64,T
        Sdeq = (normalize(deq) @ Tp.T)
        sp_frame.append(rank_spearman(Sref.max(1), Sdeq.max(1)))       # per frame over terms
        pick = rng.choice(n * 64, size=min(256, n * 64), replace=False)
        sp_token.append(rank_spearman(Sref.reshape(-1, Sref.shape[-1])[pick],
                                      Sdeq.reshape(-1, Sdeq.shape[-1])[pick]))
        n_frames += n
        if (k + 1) % 20 == 0:
            log(f"  D {k + 1}/{len(stems)} shards, {n_frames:,} frames, {n_frames * 64:,} tokens")
        if max_frames and n_frames >= max_frames:
            break
    if not cos_all:
        rec = {"status": "PENDING (no sample sidecar yet)", "n_tokens": 0}
        _save("D", rec)
        return rec
    cos_all = np.concatenate(cos_all)
    spf, spt = np.concatenate(sp_frame), np.concatenate(sp_token)
    rec = {"n_frames": n_frames, "n_tokens": int(cos_all.size), "n_shards": len(stems),
           "token_cos": q(cos_all), "frac_tokens_ge_0.999": float((cos_all >= 0.999).mean()),
           "term_score_spearman_per_frame_max64": q(spf),
           "term_score_spearman_per_token": q(spt), "vocab_size": len(terms)}
    gates = {"n_tokens_ge_100k": bool(cos_all.size >= 100_000),
             "token_cos_median_ge_0.999": bool(rec["token_cos"]["p50"] >= 0.999),
             "token_cos_p01_ge_0.998": bool(rec["token_cos"]["p01"] >= 0.998),
             "term_spearman_frame_median_ge_0.99": bool(rec["term_score_spearman_per_frame_max64"]["p50"] >= 0.99),
             "term_spearman_token_median_ge_0.99": bool(rec["term_score_spearman_per_token"]["p50"] >= 0.99)}
    rec["gates"] = gates
    rec["gate_rule"] = ("prereg D read as: per-token cos median >= 0.999 with p01 >= 0.998 on >= 100k tokens; "
                        "term-score Spearman (frame max-64 and per-token, across the measured vocabulary) median >= 0.99")
    rec["gate"] = all(gates.values())
    rec["status"] = "PASS" if rec["gate"] else "FAIL"
    _save("D", rec)
    return rec


# ---------------------------------------------------------------- arm E
def gram_center(Z):
    """Z (n, r, d) -> centered Gram (n, r, r)."""
    Z = Z - Z.mean(1, keepdims=True)
    return np.einsum("nrd,nsd->nrs", Z, Z)


def cka_pairs(Ga, Gb):
    num = (Ga * Gb).sum((1, 2))
    den = np.sqrt((Ga * Ga).sum((1, 2)) * (Gb * Gb).sum((1, 2)))
    return num / np.maximum(den, 1e-12)


def linear_cka_features(Xa, Xb):
    Xa = Xa - Xa.mean(0); Xb = Xb - Xb.mean(0)
    num = np.linalg.norm(Xa.T @ Xb) ** 2
    return float(num / (np.linalg.norm(Xa.T @ Xa) * np.linalg.norm(Xb.T @ Xb)))


def knn_jaccard(Xa, Xb, n_query=5000, k=10, seed=0):
    """kNN-overlap Jaccard@k between two token spaces (cosine), queries vs the full pool."""
    import torch
    rng = np.random.default_rng(seed)
    qi = rng.choice(len(Xa), size=min(n_query, len(Xa)), replace=False)
    A = torch.from_numpy(normalize(Xa)); B = torch.from_numpy(normalize(Xb))
    jac = []
    for i in range(0, len(qi), 512):
        ii = torch.from_numpy(qi[i:i + 512])
        sa = A[ii] @ A.T; sb = B[ii] @ B.T
        sa[torch.arange(len(ii)), ii] = -2; sb[torch.arange(len(ii)), ii] = -2
        na = sa.topk(k, dim=1).indices.numpy(); nb = sb.topk(k, dim=1).indices.numpy()
        for r in range(len(ii)):
            s1, s2 = set(na[r].tolist()), set(nb[r].tolist())
            jac.append(len(s1 & s2) / len(s1 | s2))
    return np.array(jac)


def arm_E(idx, max_frames=20000, n_tokens_pool=200000):
    stems = [s for s in sorted(idx) if os.path.exists(os.path.join(idx[s], s + X.SAMPLE_SUFFIX))]
    al, rw, cka_img, spear_img = [], [], [], []
    n = 0
    for stem in stems:
        s = load_sample(stem, idx)
        a, r = s["aligned"].astype(np.float32), s["raw"].astype(np.float32)
        Ga, Gr = gram_center(normalize(a)), gram_center(normalize(r))
        cka_img.append(cka_pairs(Ga, Gr))
        iu = np.triu_indices(a.shape[1], 1)
        spear_img.append(rank_spearman(Ga[:, iu[0], iu[1]], Gr[:, iu[0], iu[1]]))
        al.append(a); rw.append(r); n += len(a)
        if n >= max_frames:
            break
    if not al:
        rec = {"status": "PENDING (no sample sidecar yet)"}
        _save("E", rec)
        return rec
    A = np.concatenate(al).reshape(-1, al[0].shape[-1]); Rw = np.concatenate(rw).reshape(-1, rw[0].shape[-1])
    rng = np.random.default_rng(0)
    pick = rng.choice(len(A), size=min(n_tokens_pool, len(A)), replace=False)
    A, Rw = A[pick], Rw[pick]
    rec = {"n_frames": n, "n_tokens_pool": int(len(A)),
           "linear_cka_tokens": linear_cka_features(A, Rw),
           "knn_jaccard_at10": q(knn_jaccard(A, Rw, k=10)),
           "knn_jaccard_at50": q(knn_jaccard(A, Rw, k=50)),
           "within_image_gram_cka": q(np.concatenate(cka_img)),
           "within_image_gram_spearman": q(np.concatenate(spear_img)),
           "status": "CHARACTERIZED"}
    _save("E", rec)
    return rec


# ---------------------------------------------------------------- arm C4 (corpus, streaming)
def same_region_rank(Ga, Gb, rng=None):
    """Per image: profile of region r in A = row r of its centered Gram (r-th row, diag
    masked); match to rows of B by Pearson correlation; rank of the true row among the
    R candidates (1 = best). Returns (n, R) ranks; with rng, B's regions are shuffled
    within-image first (the null)."""
    n, Rr, _ = Ga.shape
    if rng is not None:
        perm = np.stack([rng.permutation(Rr) for _ in range(n)])
        Gb = np.stack([Gb[i][perm[i]][:, perm[i]] for i in range(n)])
    mask = ~np.eye(Rr, dtype=bool)

    def prof(G):
        P = G[:, mask].reshape(n, Rr, Rr - 1)
        P = P - P.mean(-1, keepdims=True)
        return P / np.maximum(np.linalg.norm(P, axis=-1, keepdims=True), 1e-12)
    Pa, Pb = prof(Ga), prof(Gb)
    C = np.einsum("nrk,nsk->nrs", Pa, Pb)                  # n,R,R correlation of profiles
    true = np.diagonal(C, axis1=1, axis2=2)[..., None]
    return 1 + (C > true).sum(-1)


def arm_C4(idx, max_rows=None, backbones=("7b", "aim", "vjepa2")):
    import torch
    import pandas as pd
    src_map = pd.read_parquet(MANIFEST, columns=["sample_key", "image_type", "source"])
    src_map = pd.Series(src_map.source.values,
                        index=pd.Index(src_map.sample_key + X.UID_SEP + src_map.image_type))
    del_edge = np.array([i for i in range(16) if not (1 <= i // 4 <= 2 and 1 <= i % 4 <= 2)])
    center = np.array([i for i in range(16) if (1 <= i // 4 <= 2 and 1 <= i % 4 <= 2)])
    rng = np.random.default_rng(0)
    acc = {b: {"cka": [], "rank": [], "rank_null": [], "src": [], "top1": [], "top1_null": [],
               "rank_center": [], "rank_edge": []} for b in backbones}
    n_rows = 0
    stems = sorted(idx)
    t0 = time.time()
    for k, stem in enumerate(stems):
        sh = load_shard(stem, idx, want=("q", "scale"))
        if sh is None or sh["rec"].get("contract") != X.CONTRACT:
            continue
        reg = regions_f32(sh).reshape(-1, 8, 8, 1024)
        r4 = reg.reshape(-1, 4, 2, 4, 2, 1024).mean((2, 4)).reshape(-1, 16, 1024)
        uids = np.array([X.uid_for(a, b) for a, b in zip(sh["sample_keys"], sh["image_type"])])
        Gv = gram_center(normalize(r4))
        for b in backbones:
            p = PTL.layer_a_path(LAYER_A_DIRS[b], stem)
            if not os.path.exists(p):
                continue
            la = torch.load(p, map_location="cpu", weights_only=False)
            lu = np.array([X.uid_for(a, c) for a, c in zip(la["sample_keys"], la["image_type"])])
            pos = pd.Index(lu).get_indexer(uids)
            ok = pos >= 0
            if not ok.any():
                continue
            Zb = la["tokens"].numpy()[pos[ok]].astype(np.float32)
            Gb = gram_center(normalize(Zb))
            Ga = Gv[ok]
            rk = same_region_rank(Ga, Gb)
            rk0 = same_region_rank(Ga, Gb, rng)
            a = acc[b]
            a["cka"].append(cka_pairs(Ga, Gb).astype(np.float32))
            a["rank"].append(rk.mean(1).astype(np.float32)); a["rank_null"].append(rk0.mean(1).astype(np.float32))
            a["top1"].append((rk == 1).mean(1).astype(np.float32)); a["top1_null"].append((rk0 == 1).mean(1).astype(np.float32))
            a["rank_center"].append(rk[:, center].mean(1).astype(np.float32))
            a["rank_edge"].append(rk[:, del_edge].mean(1).astype(np.float32))
            a["src"].append(src_map.reindex(uids[ok]).fillna("?").to_numpy())
        n_rows += len(uids)
        if (k + 1) % 25 == 0:
            log(f"  C4 {k + 1}/{len(stems)} shards, {n_rows:,} rows, {(time.time() - t0) / 60:.1f} min")
        if max_rows and n_rows >= max_rows:
            break
    rec = {"n_rows": n_rows, "backbones": {}, "status": "CHARACTERIZED"}
    for b in backbones:
        a = acc[b]
        if not a["cka"]:
            rec["backbones"][b] = {"status": "no Layer-A rows joined"}
            continue
        cka = np.concatenate(a["cka"]); rk = np.concatenate(a["rank"]); rk0 = np.concatenate(a["rank_null"])
        src = np.concatenate(a["src"])
        per_src = {}
        for s in np.unique(src):
            m = src == s
            per_src[str(s)] = {"n": int(m.sum()), "cka_median": float(np.median(cka[m])),
                               "mean_rank": float(rk[m].mean()), "mean_rank_null": float(rk0[m].mean()),
                               "top1": float(np.concatenate(a["top1"])[m].mean())}
        rec["backbones"][b] = {
            "n": int(cka.size), "gram_cka": q(cka), "same_region_mean_rank": q(rk),
            "same_region_mean_rank_null": q(rk0), "top1": float(np.concatenate(a["top1"]).mean()),
            "top1_null": float(np.concatenate(a["top1_null"]).mean()),
            "mean_rank_center": float(np.concatenate(a["rank_center"]).mean()),
            "mean_rank_edge": float(np.concatenate(a["rank_edge"]).mean()),
            "per_source": per_src,
            "sanity_floor_rank_beats_null": bool(rk.mean() < rk0.mean())}
    rec["sanity_floor"] = all(v.get("sanity_floor_rank_beats_null", False) for v in rec["backbones"].values()
                              if "n" in v) if any("n" in v for v in rec["backbones"].values()) else None
    if max_rows:
        rec["status"] += f" (SUBSAMPLE max_rows={max_rows}; the registered arm is ALL rows)"
    _save("C4", rec)
    return rec


# ---------------------------------------------------------------- arms A1 / C8 (need the 7B pass)
def _sample_7b_files():
    """[(stem, path)] from the 7B sample pass index."""
    if not os.path.exists(SAMPLE_7B_INDEX):
        return []
    idx = json.load(open(SAMPLE_7B_INDEX))
    return sorted((s, os.path.join(d, s + SAMPLE_7B_SUFFIX)) for s, d in idx.items()
                  if os.path.exists(os.path.join(d, s + SAMPLE_7B_SUFFIX)))


def arm_A1(idx, min_frames=5000):
    """7B sample 8x8 -> 4x4 -> pinned projection vs Layer-A 7B sidecars (same uid)."""
    import torch
    import pandas as pd
    files = _sample_7b_files()
    if not files:
        rec = {"status": f"PENDING (7B fit-sample 8x8 pass not on disk: {SAMPLE_7B_INDEX})"}
        _save("A1", rec)
        return rec
    npz = np.load(os.path.join(LAYER_A_DIRS["7b"], "patch_projection_d4096_k256_seed0.npz"))
    P = npz["P"] if "P" in npz else npz[npz.files[0]]
    src_map = pd.read_parquet(MANIFEST, columns=["sample_key", "image_type", "source"])
    src_map = pd.Series(src_map.source.values,
                        index=pd.Index(src_map.sample_key + X.UID_SEP + src_map.image_type))
    cs, srcs, ccs = [], [], []
    for stem, f in files:
        s = torch.load(f, map_location="cpu", weights_only=False)
        ccs.append(s["cls_cos"].numpy())
        t8 = s["tokens"].numpy().astype(np.float32)          # n,64,4096
        t4 = t8.reshape(-1, 4, 2, 4, 2, 4096).mean((2, 4)).reshape(-1, 16, 4096)
        proj = t4 @ P                                          # n,16,256
        la = torch.load(PTL.layer_a_path(LAYER_A_DIRS["7b"], stem), map_location="cpu", weights_only=False)
        lu = pd.Index([X.uid_for(a, c) for a, c in zip(la["sample_keys"], la["image_type"])])
        pos = lu.get_indexer(s["uids"])
        ok = pos >= 0
        ref = la["tokens"].numpy()[pos[ok]].astype(np.float32)
        c = cos_rows(proj[ok].reshape(-1, 256), ref.reshape(-1, 256)).reshape(-1, 16)
        cs.append(c); srcs.append(src_map.reindex(np.asarray(s["uids"])[ok]).fillna("?").to_numpy())
    cs, srcs, ccs = np.concatenate(cs), np.concatenate(srcs), np.concatenate(ccs)
    ccs = ccs[np.isfinite(ccs)]
    per_src = {str(s): {"n": int((srcs == s).sum()), "cos_min": float(cs[srcs == s].min()),
                        "cos_median": float(np.median(cs[srcs == s]))} for s in np.unique(srcs)}
    rec = {"n_frames": int(len(cs)), "n_regions": int(cs.size), "cos": q(cs.ravel()),
           "per_source": per_src, "projection_sha1": npz_sha(npz),
           "cls_cos_vs_cls_shard": q(ccs),
           "gates": {"cls_cos_p01_ge_0.999": bool(ccs.size and np.percentile(ccs, 1) >= 0.999),
                     "n_frames_ge_5000": bool(len(cs) >= min_frames),
                     "cos_median_ge_0.999": bool(np.median(cs) >= 0.999),
                     "cos_p01_ge_0.999": bool(np.percentile(cs, 1) >= 0.999),
                     "every_source_present": bool(len(per_src) >= 7)}}
    rec["gate"] = all(rec["gates"].values())
    rec["status"] = "PASS" if rec["gate"] else "FAIL"
    _save("A1", rec)
    return rec


def npz_sha(npz):
    return hashlib.sha1(np.ascontiguousarray(npz[npz.files[0]]).tobytes()).hexdigest()


def _uid_half(u):
    return int(hashlib.sha1(u.encode()).hexdigest()[:8], 16) % 2


def _pca_whiten_fit(Xt, d=256):
    mu = Xt.mean(0)
    Xc = Xt - mu
    cov = Xc.T @ Xc / max(len(Xc) - 1, 1)
    w, V = np.linalg.eigh(cov)
    o = np.argsort(w)[::-1][:d]
    return mu, V[:, o] / np.sqrt(np.maximum(w[o], 1e-8))


def _whiten(Xt, mu, W):
    return (Xt - mu) @ W


def arm_C8(idx, fit_tokens=120_000, d=256, seed=0):
    """Fit sample 8x8, 7B vs ViT-L (aligned AND raw). Two readings, both per image over the
    R=64 regions with a within-image shuffle null:
      (a) model-free — Gram-profile same-region rank (as C4) + Gram CKA;
      (b) cross-space direct — per-model PCA whitening to d dims + an orthogonal (Procrustes)
          map ViT-L -> 7B fitted on tokens of the FIT half of frames (uid-hash parity), then on
          the HELD-OUT half: cosine of the mapped ViT-L region to every 7B region of the same
          image, rank of the true region. Center (inner 4x4) vs edge (outer ring)."""
    import torch
    files = _sample_7b_files()
    if not files:
        rec = {"status": f"PENDING (7B fit-sample 8x8 pass not on disk: {SAMPLE_7B_INDEX})"}
        _save("C8", rec)
        return rec
    rng = np.random.default_rng(seed)
    center = np.array([i for i in range(64) if 2 <= i // 8 <= 5 and 2 <= i % 8 <= 5])
    edge = np.array([i for i in range(64) if not (2 <= i // 8 <= 5 and 2 <= i % 8 <= 5)])

    def joined(stem, f):
        s7 = torch.load(f, map_location="cpu", weights_only=False)
        sv = load_sample(stem, idx)
        if sv is None:
            return None
        u7 = np.array(s7["uids"]); uv = np.array(sv["uids"])
        import pandas as pd
        pos = pd.Index(uv).get_indexer(u7)
        ok = pos >= 0
        # rows whose 7B jpeg was absent carry NaN cls_cos and zero tokens: drop them
        cc = s7["cls_cos"].numpy()
        ok &= np.isfinite(cc)
        if not ok.any():
            return None
        return {"uids": u7[ok], "t7": s7["tokens"].numpy()[ok].astype(np.float32),
                "va": sv["aligned"][pos[ok]].astype(np.float32),
                "vr": sv["raw"][pos[ok]].astype(np.float32)}

    # ---- pass 1: fit tokens from the FIT half
    per_stem = max(1, fit_tokens // max(len(files), 1) // 64 + 1)   # frames per stem
    F7, FA, FR = [], [], []
    n_fit_frames = 0
    for stem, f in files:
        j = joined(stem, f)
        if j is None:
            continue
        m = np.array([_uid_half(u) == 0 for u in j["uids"]])
        take = np.flatnonzero(m)[:per_stem]
        if take.size == 0:
            continue
        F7.append(j["t7"][take].reshape(-1, 4096)); FA.append(j["va"][take].reshape(-1, 1024))
        FR.append(j["vr"][take].reshape(-1, 1024)); n_fit_frames += take.size
        if sum(len(x) for x in F7) >= fit_tokens:
            break
    F7, FA, FR = np.concatenate(F7), np.concatenate(FA), np.concatenate(FR)
    log(f"C8: fit on {len(F7):,} tokens from {n_fit_frames:,} FIT-half frames")
    mu7, W7 = _pca_whiten_fit(F7, d)
    maps = {}
    for name, Fv in (("aligned", FA), ("raw", FR)):
        muv, Wv = _pca_whiten_fit(Fv, d)
        A, B = _whiten(Fv, muv, Wv), _whiten(F7, mu7, W7)
        U, _, Vt = np.linalg.svd(A.T @ B, full_matrices=False)
        maps[name] = (muv, Wv, U @ Vt)
    B7f = normalize(_whiten(F7, mu7, W7))
    fit_cos = {n: float(np.mean(np.sum(normalize(_whiten(Fv, *maps[n][:2]) @ maps[n][2]) * B7f, -1)))
               for n, Fv in (("aligned", FA), ("raw", FR))}
    del F7, FA, FR

    # ---- pass 2: held-out half, per image
    acc = {"gram_cka_aligned": [], "gram_cka_raw": [], "gram_rank": [], "gram_rank_null": [],
           "gram_top1": [], "gram_rank_center": [], "gram_rank_edge": []}
    for n in ("aligned", "raw"):
        acc |= {f"map_rank_{n}": [], f"map_rank_null_{n}": [], f"map_top1_{n}": [],
                f"map_rank_center_{n}": [], f"map_rank_edge_{n}": [], f"map_cos_true_{n}": []}
    n_eval = 0
    t0 = time.time()
    for k, (stem, f) in enumerate(files):
        j = joined(stem, f)
        if j is None:
            continue
        m = np.array([_uid_half(u) == 1 for u in j["uids"]])
        if not m.any():
            continue
        t7, va, vr = j["t7"][m], j["va"][m], j["vr"][m]
        G7 = gram_center(normalize(t7))
        Ga = gram_center(normalize(va))
        acc["gram_cka_aligned"].append(cka_pairs(Ga, G7)); acc["gram_cka_raw"].append(cka_pairs(gram_center(normalize(vr)), G7))
        rk = same_region_rank(Ga, G7); rk0 = same_region_rank(Ga, G7, rng)
        acc["gram_rank"].append(rk.mean(1)); acc["gram_rank_null"].append(rk0.mean(1))
        acc["gram_top1"].append((rk == 1).mean(1))
        acc["gram_rank_center"].append(rk[:, center].mean(1)); acc["gram_rank_edge"].append(rk[:, edge].mean(1))
        Z7 = normalize(_whiten(t7.reshape(-1, 4096), mu7, W7)).reshape(len(t7), 64, d)
        for n, V in (("aligned", va), ("raw", vr)):
            muv, Wv, Wmap = maps[n]
            Zv = normalize(_whiten(V.reshape(-1, 1024), muv, Wv) @ Wmap).reshape(len(V), 64, d)
            C = np.einsum("nrd,nsd->nrs", Zv, Z7)
            true = np.diagonal(C, axis1=1, axis2=2)
            rk = 1 + (C > true[..., None]).sum(-1)
            # null: the score of a random other region of the same image ranked in the row
            perm = np.stack([rng.permutation(64) for _ in range(len(V))])
            true0 = np.take_along_axis(C, perm[:, :, None], axis=2)[..., 0]
            rk0 = 1 + (C > true0[..., None]).sum(-1)
            acc[f"map_rank_{n}"].append(rk.mean(1)); acc[f"map_rank_null_{n}"].append(rk0.mean(1))
            acc[f"map_top1_{n}"].append((rk == 1).mean(1)); acc[f"map_cos_true_{n}"].append(true.mean(1))
            acc[f"map_rank_center_{n}"].append(rk[:, center].mean(1)); acc[f"map_rank_edge_{n}"].append(rk[:, edge].mean(1))
        n_eval += int(m.sum())
        if (k + 1) % 100 == 0:
            log(f"  C8 {k + 1}/{len(files)} stems, {n_eval:,} held-out frames, {(time.time() - t0) / 60:.1f} min")
    cat = {k: np.concatenate(v) for k, v in acc.items() if v}
    rec = {"n_fit_tokens": int(fit_tokens), "n_fit_frames": n_fit_frames, "n_heldout_frames": n_eval,
           "whiten_dim": d, "procrustes_fit_cos": fit_cos,
           "gram": {"cka_aligned_vs_7b": q(cat["gram_cka_aligned"]), "cka_raw_vs_7b": q(cat["gram_cka_raw"]),
                    "same_region_mean_rank_of_64": q(cat["gram_rank"]), "null": q(cat["gram_rank_null"]),
                    "top1": float(cat["gram_top1"].mean()),
                    "mean_rank_center": float(cat["gram_rank_center"].mean()),
                    "mean_rank_edge": float(cat["gram_rank_edge"].mean())},
           "procrustes": {n: {"same_region_mean_rank_of_64": q(cat[f"map_rank_{n}"]),
                              "null": q(cat[f"map_rank_null_{n}"]),
                              "top1": float(cat[f"map_top1_{n}"].mean()),
                              "cos_true_region": q(cat[f"map_cos_true_{n}"]),
                              "mean_rank_center": float(cat[f"map_rank_center_{n}"].mean()),
                              "mean_rank_edge": float(cat[f"map_rank_edge_{n}"].mean())}
                         for n in ("aligned", "raw")},
           "status": "CHARACTERIZED"}
    rec["sanity_floor"] = bool(cat["gram_rank"].mean() < cat["gram_rank_null"].mean())
    _save("C8", rec)
    return rec


# ---------------------------------------------------------------- report + marker
def report(idx):
    arms = {}
    for a in ALL_ARMS:
        p = os.path.join(OUT, f"arm_{a}.json")
        arms[a] = json.load(open(p)) if os.path.exists(p) else {"status": "NOT RUN"}
    comp = stream_complete(idx)
    gating = {a: arms[a].get("status", "").startswith("PASS") and "SUBSAMPLE" not in arms[a].get("status", "")
              for a in GATING}
    ok = comp["complete"] and all(gating.values())
    rep = {"code_sha1": code_sha(), "contract": X.CONTRACT, "stream": comp, "gating": gating,
           "certified": ok, "arms": {a: arms[a].get("status") for a in ALL_ARMS},
           "written_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    os.makedirs(OUT, exist_ok=True)
    json.dump(rep, open(os.path.join(OUT, "certification_report.json"), "w"), indent=1, default=_jsonable)
    lines = [f"# ViT-L patch stream certification — {rep['written_at']}", "",
             f"contract `{X.CONTRACT}` · code sha `{rep['code_sha1'][:12]}` · stream complete: "
             f"{comp['complete']} ({comp['n_done']}/{comp['n_stems']} shards; unresolvable {comp['n_unresolvable']})", ""]
    for a in ALL_ARMS:
        lines.append(f"- **{a}** ({'gate' if a in GATING else 'characterize'}): {arms[a].get('status')}")
    lines.append("")
    lines.append(f"**CERTIFIED: {ok}**")
    open(os.path.join(OUT, "certification_report.md"), "w").write("\n".join(lines) + "\n")
    if ok:
        open(MARKER, "w").write(json.dumps({"code_sha1": rep["code_sha1"], "contract": X.CONTRACT,
                                            "written_at": rep["written_at"], "gating": gating}, indent=1))
        log(f"MARKER written: {MARKER}")
    else:
        if os.path.exists(MARKER):
            os.remove(MARKER)
            log("stale marker removed")
        log(f"NOT certified: complete={comp['complete']} gating={gating}")
    return rep


# ---------------------------------------------------------------- selftest (CPU)
def selftest():
    rng = np.random.default_rng(0)
    # rank_spearman vs scipy
    from scipy import stats
    a, b = rng.normal(size=(5, 40)), rng.normal(size=(5, 40))
    for i in range(5):
        assert abs(rank_spearman(a, b)[i] - stats.spearmanr(a[i], b[i])[0]) < 1e-9
    # same-region rank: identical Grams -> rank 1 everywhere; null ~ uniform mean (R+1)/2
    Z = rng.normal(size=(200, 16, 32)).astype(np.float32)
    G = gram_center(Z)
    assert (same_region_rank(G, G) == 1).all()
    r0 = same_region_rank(G, G, np.random.default_rng(1)).mean()
    assert 7.5 < r0 < 9.5, r0
    # a rotated copy has identical Grams -> CKA 1, rank 1
    Q, _ = np.linalg.qr(rng.normal(size=(32, 32)))
    G2 = gram_center(Z @ Q.astype(np.float32))
    assert np.allclose(cka_pairs(G, G2), 1, atol=1e-4) and (same_region_rank(G, G2) == 1).all()
    # linear CKA invariant to orthogonal rotation; kNN Jaccard 1 on a rotation
    Xa = rng.normal(size=(2000, 32)).astype(np.float32)
    assert abs(linear_cka_features(Xa, Xa @ Q.astype(np.float32)) - 1) < 1e-4
    assert knn_jaccard(Xa, Xa @ Q.astype(np.float32), n_query=200, k=10).mean() > 0.99
    # int8 round trip through the stream's own quantizer
    x = rng.normal(size=(4, 64, 1024)).astype(np.float32)
    qq, ss = X.quantize_int8_np(x)
    assert cos_rows(x.reshape(-1, 1024), X.dequantize_np(qq, ss).reshape(-1, 1024)).min() > 0.9999
    # 8x8 -> 4x4 exactness
    r = rng.normal(size=(3, 8, 8, 5)).astype(np.float32)
    r4 = r.reshape(3, 4, 2, 4, 2, 5).mean((2, 4))
    assert np.allclose(r4[0, 1, 2], r[0, 2:4, 4:6].mean((0, 1)))
    # C8 core: whitening + Procrustes recovers a linear cross-space relation on held-out frames
    n, d = 300, 64
    lat = rng.normal(size=(n, 64, d)).astype(np.float32) * np.linspace(3, 0.5, d, dtype=np.float32)
    T7 = lat @ rng.normal(size=(d, 512)).astype(np.float32) + 0.05 * rng.normal(size=(n, 64, 512)).astype(np.float32)
    V = lat @ rng.normal(size=(d, 128)).astype(np.float32) + 0.05 * rng.normal(size=(n, 64, 128)).astype(np.float32)
    mu7, W7 = _pca_whiten_fit(T7[:150].reshape(-1, 512), d)
    muv, Wv = _pca_whiten_fit(V[:150].reshape(-1, 128), d)
    A, B = _whiten(V[:150].reshape(-1, 128), muv, Wv), _whiten(T7[:150].reshape(-1, 512), mu7, W7)
    U, _, Vt = np.linalg.svd(A.T @ B, full_matrices=False)
    Zv = normalize(_whiten(V[150:].reshape(-1, 128), muv, Wv) @ (U @ Vt)).reshape(150, 64, d)
    Z7 = normalize(_whiten(T7[150:].reshape(-1, 512), mu7, W7)).reshape(150, 64, d)
    C = np.einsum("nrd,nsd->nrs", Zv, Z7)
    rk = 1 + (C > np.diagonal(C, axis1=1, axis2=2)[..., None]).sum(-1)
    assert rk.mean() < 1.5, rk.mean()
    perm = np.stack([rng.permutation(64) for _ in range(150)])
    true0 = np.take_along_axis(C, perm[:, :, None], axis=2)[..., 0]
    rk0 = 1 + (C > true0[..., None]).sum(-1)
    assert 28 < rk0.mean() < 37, rk0.mean()
    # bridge term selection reproducible + text cache path
    cand, seen, all_uids = bridge_candidates()
    assert len(cand) == 24 and len(all_uids) > 50000, (len(cand), len(all_uids))
    bridge = json.load(open(os.path.join(GP, "outputs_v2_7b/dinotxt_bridge/certification.json")))
    assert set(cand) == set(bridge["terms"].keys()), "CAND != the bridge's certified term set"
    log(f"selftest PASS (CAND reproduces the bridge's 24 terms; {len(all_uids):,} caption frames)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="F,A2,B,D,E,A1,C4,C8")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--a2-max-frames", type=int, default=0)
    ap.add_argument("--d-max-frames", type=int, default=0)
    ap.add_argument("--c4-max-rows", type=int, default=0)
    ap.add_argument("--e-max-frames", type=int, default=20000)
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    idx = stream_index()
    log(f"index: {len(idx)} shards persisted; code sha {code_sha()[:12]}")
    if not a.report_only:
        for arm in [s.strip() for s in a.arms.split(",") if s.strip()]:
            log(f"=== arm {arm} ===")
            if arm == "F":
                arm_F()
            elif arm == "A2":
                arm_A2(idx, a.a2_max_frames or None)
            elif arm == "B":
                arm_B(idx)
            elif arm == "D":
                arm_D(idx, a.d_max_frames or None)
            elif arm == "E":
                arm_E(idx, a.e_max_frames)
            elif arm == "A1":
                arm_A1(idx)
            elif arm == "C4":
                arm_C4(idx, a.c4_max_rows or None)
            elif arm == "C8":
                arm_C8(idx)
            else:
                raise SystemExit(f"unknown arm {arm}")
    report(idx)


if __name__ == "__main__":
    main()
