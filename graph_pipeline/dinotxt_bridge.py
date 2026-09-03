#!/usr/bin/env python
"""dinotxt_bridge — CLIP-style text-alignment COMPARATOR for element language
bindings (prereg: v2/dinotxt_bridge_prereg.md, user-approved 2026-08-27;
deviations logged in the prereg's dated annex).

Comparator, NEVER source of truth: the certified Ø-caption chain remains the
primary naming channel. This instrument carries web-alt-text priors, so its
role is independent corroboration, badged per element, never a filter.

`certify` runs the ground-truth battery BEFORE any annotation — ground truth
is PHOTOGRAPH CONTENT ONLY (what caption models saw, uninstructed; user
directive 2026-09-01; no geodata / location proxy). Marker-gated, sha-pinned:
`annotate` REFUSES without a valid marker.

REWRITE 2026-09-02 after the adversarial audit of the 09-01 runs (all voided):
  * pole frames are indexed through the anchor-sample row map (`rows[pos]`),
    with a pos/neg axis-score separation self-check that refuses a side whose
    embedded frames are not separated (the 09-01 bug embedded random frames);
  * patch tokens = the text-aligned HEAD tokens (2nd return of
    get_class_and_patch_tokens; verified: global[1024:] == mean(2nd return));
    Meta's notebook unpacks the 3rd (raw backbone) — recorded deviation from
    the notebook TOWARDS the model's own training geometry;
  * Meta's inference geometry otherwise followed exactly: bicubic stretch to a
    multiple of the patch size (518 -> 528, 33x33 grid), the 80 CLIP prompt
    templates averaged (half -> normalize -> mean -> normalize for the patch
    space; full -> normalize -> mean -> normalize for the frame space);
  * the fixed 0.15 cosine "hit" is gone: patch-level term evidence is the
    CONTRASTIVE Welch z of per-frame max-patch cosine, pole vs opposite pole,
    with a word -> patch index (axis_patch_index.parquet) for the Element Atlas;
  * frame- and patch-level statistics come from ONE forward per frame, batched.
"""
import argparse
import ast
import glob
import hashlib
import json
import os
import sys
import tarfile

import numpy as np
import pandas as pd
from scipy import stats

R = "/home/jubooz/landscape_signatures"
OUT = os.path.join(R, "graph_pipeline", "outputs_v2_7b", "dinotxt_bridge")
MARKER = os.path.join(OUT, "DINOTXT_BRIDGE_CERTIFIED.marker")
CANON_EXP = "/media/jubooz/Data_1/v2_expansion_corrected/native_corrected"
IMG_DIR = os.path.join(R, "v2_data/caption_campaign/images")   # s30 strict extract
CACHE = os.path.join(R, "v2_data/caption_campaign/caption_terms_cache.parquet")
NB = os.path.join(R, "tools/dinov3/notebooks/dinotxt_segmentation_inference.ipynb")
BATCH = 32


def log(m):
    print(f"[dinotxt] {m}", flush=True)


def _module_sha():
    return hashlib.sha1(open(__file__, "rb").read()).hexdigest()


def _model():
    sys.path.insert(0, os.path.join(R, "tools", "dinov3"))
    snap = glob.glob("/media/jubooz/DISK_2/hf_cache/hub/"
                     "models--PIA-SPACE-LAB--*/snapshots/*")[0]
    head = glob.glob(snap + "/*dinotxt_vision_head_and_text_encoder*.pth")[0]
    bb = glob.glob(snap + "/*pretrain_lvd1689m*.pth")[0]
    bpe = glob.glob(snap + "/bpe_simple_vocab*.gz")[0]
    from dinov3.hub.dinotxt import dinov3_vitl16_dinotxt_tet1280d20h24l as build
    model, tok = build(pretrained=True, weights=head, backbone_weights=bb,
                       bpe_path_or_url=bpe)
    return model.eval().cuda(), tok, {"head": os.path.basename(head),
                                      "backbone": os.path.basename(bb),
                                      "module_sha1": _module_sha()}


def meta_templates():
    """The 80 CLIP prompt templates exactly as Meta's reference notebook
    defines them (parsed from the notebook, not retyped)."""
    nb = json.load(open(NB))
    for c in nb["cells"]:
        src = "".join(c["source"])
        if c["cell_type"] == "code" and "PROMPT_TEMPLATES = (" in src:
            body = src[src.index("PROMPT_TEMPLATES = (") + len("PROMPT_TEMPLATES = "):]
            body = body[:body.rindex(")") + 1]
            t = list(ast.literal_eval(body))
            assert all("{0}" in x for x in t) and len(t) >= 60, len(t)
            return t
    raise RuntimeError("PROMPT_TEMPLATES not found in Meta notebook")


def measured_vocabulary(top_n=400):
    """Query vocabulary = the MEASURED corpus terms (prereg rule 2): no
    open-web vocabulary in the primary path. ALL terms from ALL caption models
    (user directive 2026-09-01) — the inventory's counts already sum over the
    four caption families; no lineage-unanimity filter."""
    inv = json.load(open(os.path.join(
        R, "v2_data/curation/a2_vocab_inventory.json")))
    terms = [t for t, _ in inv["top500"] if " " not in t][:top_n]
    return terms


def embed_texts(model, tok, terms, templates=None, chunk=2048):
    """Meta cell 14, both spaces at once. Returns (T_full 2048-d, T_patch
    1024-d), each L2-normed, template-averaged as Meta does:
    encode -> [half] -> normalize -> mean over templates -> normalize."""
    import torch
    import torch.nn.functional as F
    templates = templates or meta_templates()
    texts = [tp.format(t) for t in terms for tp in templates]
    outs = []
    with torch.no_grad():
        for i in range(0, len(texts), chunk):
            outs.append(model.encode_text(tok.tokenize(texts[i:i + chunk]).cuda()).float())
    E = torch.cat(outs).reshape(len(terms), len(templates), -1)
    half = E.shape[-1] // 2
    Tf = F.normalize(F.normalize(E, dim=-1).mean(1), dim=-1)
    Tp = F.normalize(F.normalize(E[..., half:], dim=-1).mean(1), dim=-1)
    return Tf.cpu().numpy(), Tp.cpu().numpy()


def _tar_index():
    """basename -> path; the CANONICAL expansion root wins every collision
    (v2_data/corrected_crops/mapillary_expansion/native is NOT canonical)."""
    sys.path.insert(0, os.path.join(R, "graph_pipeline"))
    from s30_extract_images import TAR_ROOTS
    idx = {}
    for root in [CANON_EXP] + [r for r in TAR_ROOTS if r != CANON_EXP]:
        for p_ in glob.glob(os.path.join(root, "**", "*.tar"), recursive=True):
            idx.setdefault(os.path.basename(p_), p_)
    return idx


class FrameEmbedder:
    """One forward per frame -> (global 2048-d L2-normed, per-term max-patch
    cosine, argmax patch) for a fixed term matrix. Batched on the GPU.
    Geometry = Meta's encode_image: the 518 crop bicubic-stretched to 528
    (ceil to a multiple of the 16-px patch), 33x33 = 1089 patches."""

    def __init__(self, model, Tf, Tp, man, idx):
        import torch
        from ws3d_causal_ablation import IMAGENET_MEAN, IMAGENET_STD
        self.model, self.torch = model, torch
        self.Tf = torch.from_numpy(Tf).cuda()
        self.Tp = torch.from_numpy(Tp).cuda()
        self.mean = torch.tensor(np.array(IMAGENET_MEAN, np.float32).reshape(3, 1, 1)).cuda()
        self.std = torch.tensor(np.array(IMAGENET_STD, np.float32).reshape(3, 1, 1)).cuda()
        self.mi = man.set_index("image_uid")
        self.known = pd.Index(self.mi.index)
        self.idx = idx
        self.P = int(model.visual_model.backbone.patch_size)
        self.n_patch = None
        self.grid = None

    def _forward(self, arrs):
        torch, F = self.torch, self.torch.nn.functional
        x = torch.from_numpy(np.stack(arrs)).cuda()
        x = (x - self.mean) / self.std
        H, W = x.shape[-2:]
        nH, nW = -(-H // self.P) * self.P, -(-W // self.P) * self.P
        if (H, W) != (nH, nW):
            x = F.interpolate(x, size=(nH, nW), mode="bicubic", align_corners=False)
        with torch.no_grad():
            g, pt, _raw = self.model.encode_image_with_patch_tokens(x)
            g = F.normalize(g.float(), dim=-1)
            pt = F.normalize(pt.float(), dim=-1)                # B x N x 1024
            sims = torch.einsum("td,bnd->btn", self.Tp, pt)     # B x T x N
            mx, am = sims.max(-1)
        if self.n_patch is None:
            self.n_patch = int(pt.shape[1])
            self.grid = (nH // self.P, nW // self.P)
        return g.cpu().numpy(), mx.cpu().numpy(), am.cpu().numpy().astype(np.int32)

    def embed_uids(self, uids, n_max, seed=0):
        """Embed up to n_max frames, in the given (already random) order.
        PILOT SCOPE (prereg rule 3): frames are the caption-campaign frames,
        strictly extracted by s30 to IMG_DIR/{uid}.jpg — read from disk. Any
        uid without a disk image falls back to the strict tar member
        ({sample_key}.{image_type}.jpg; canonical root first). Returns dict
        with G (n x 2048), M (n x T max-patch cos), A (n x T argmax patch),
        uids (n,), n_missing (resolved-but-absent), n_unresolved (no tar)."""
        from s30_extract_images import tar_basename
        from ws3d_causal_ablation import load_crop01
        rng = np.random.default_rng(seed)
        uids = [u for u in uids if u in self.known]
        G, M, A, U = [], [], [], []
        buf, buf_u = [], []

        def flush():
            if buf:
                g, m, a = self._forward(buf)
                G.append(g); M.append(m); A.append(a); U.extend(buf_u)
                buf.clear(); buf_u.clear()
        rest = []
        for u in uids:
            if len(U) + len(buf) >= n_max:
                break
            fp = os.path.join(IMG_DIR, f"{u}.jpg")
            if os.path.exists(fp):
                buf.append(load_crop01(fp)); buf_u.append(u)
                if len(buf) >= BATCH:
                    flush()
            else:
                rest.append(u)
        flush()
        n_missing = n_unres = 0
        if len(U) < n_max and rest:
            g2, m2, a2, u2, n_missing, n_unres = self._embed_from_tars(
                rest, n_max - len(U), rng, tar_basename, load_crop01)
            if len(u2):
                G.append(g2); M.append(m2); A.append(a2); U.extend(u2)
        if not U:
            T = self.Tf.shape[0]
            return {"G": np.zeros((0, self.Tf.shape[1]), np.float32),
                    "M": np.zeros((0, T), np.float32), "A": np.zeros((0, T), np.int32),
                    "uids": np.array([], dtype=object), "n_missing": n_missing,
                    "n_unresolved": n_unres}
        return {"G": np.concatenate(G)[:n_max], "M": np.concatenate(M)[:n_max],
                "A": np.concatenate(A)[:n_max], "uids": np.asarray(U[:n_max], dtype=object),
                "n_missing": n_missing, "n_unresolved": n_unres}

    def _embed_from_tars(self, uids, n_max, rng, tar_basename, load_crop01):
        sub = self.mi.loc[uids]
        by_tar, n_unres = {}, 0
        for uid, r in sub.iterrows():
            tp = self.idx.get(tar_basename(r.embedding_file))
            if tp:
                by_tar.setdefault(tp, {})[f"{r.sample_key}.{r.image_type}.jpg"] = uid
            else:
                n_unres += 1
        G, M, A, U = [], [], [], []
        buf, buf_u = [], []
        n_missing = 0

        def flush():
            if buf:
                g, m, a = self._forward(buf)
                G.append(g); M.append(m); A.append(a); U.extend(buf_u)
                buf.clear(); buf_u.clear()
        tars = list(by_tar)
        rng.shuffle(tars)
        for tp in tars:
            if len(U) + len(buf) >= n_max:
                break
            want = by_tar[tp]
            found = 0
            try:
                with tarfile.open(tp) as tf:
                    for mem in tf:
                        if mem.name not in want:
                            continue
                        found += 1
                        tmp = f"/dev/shm/dtx_{os.getpid()}.jpg"
                        open(tmp, "wb").write(tf.extractfile(mem).read())
                        try:
                            arr = load_crop01(tmp)
                        finally:
                            os.unlink(tmp)
                        buf.append(arr); buf_u.append(want[mem.name])
                        if len(buf) >= BATCH:
                            flush()
                        if len(U) + len(buf) >= n_max or found >= len(want):
                            break
            except Exception as e:
                log(f"  tar {os.path.basename(tp)}: {str(e)[:60]}")
            n_missing += len(want) - found
        flush()
        if not U:
            T = self.Tf.shape[0]
            return (np.zeros((0, self.Tf.shape[1]), np.float32), np.zeros((0, T), np.float32),
                    np.zeros((0, T), np.int32), [], n_missing, n_unres)
        return (np.concatenate(G)[:n_max], np.concatenate(M)[:n_max],
                np.concatenate(A)[:n_max], U[:n_max], n_missing, n_unres)


def _auc(sp, sn):
    return float((sp[:, None] > sn[None, :]).mean()
                 + 0.5 * (sp[:, None] == sn[None, :]).mean())


def _welch_z(Mp, Mn):
    d = Mp.mean(0) - Mn.mean(0)
    se = np.sqrt(Mp.var(0, ddof=1) / len(Mp) + Mn.var(0, ddof=1) / len(Mn))
    return d, d / np.maximum(se, 1e-9)


# ---------------------------------------------------------------------------
# certification
# ---------------------------------------------------------------------------
def certify(n_per_class=120, seed=0):
    """Certification through PHOTOGRAPH CONTENT ONLY (user directive
    2026-09-01). No geodata, no proximity, no location proxy of any kind.

    Ground truth = what independent observers SAW in the image: a frame
    contains term X when ANY caption model named X while describing it under
    NO instruction (all terms from all models — user directive 2026-09-01;
    unanimity across lineages restricted the testable vocabulary to generic
    words). Negatives = frames where NO model named X. The instrument must
    score X higher on the frames that contain X: frame-level AUC (gated, as
    registered in the dated prereg annex) and patch-level max-patch AUC
    (reported), plus the rank of X within the measured vocabulary."""
    os.makedirs(OUT, exist_ok=True)
    sys.path.insert(0, os.path.join(R, "graph_pipeline"))
    LINEAGE = {"gemma4": "gemma", "gemma4_26b": "gemma",
               "qwen35": "qwen", "molmo2": "molmo"}
    cache = pd.read_parquet(CACHE)
    cache["lin"] = cache["model"].map(LINEAGE)
    log(f"caption cache: {len(cache):,} rows, "
        f"{cache.image_uid.nunique():,} frames, {cache.lin.nunique()} lineages")
    seen = {}
    for r in cache.itertuples():
        for t in r.terms:
            seen.setdefault(t, {}).setdefault(r.image_uid, set()).add(r.lin)
    n_any = {t: len(d) for t, d in seen.items()}
    # a SPREAD of frequencies, not just the head: the diagnostic question is
    # whether specific terms resolve, not whether "sky" does
    ranked = [t for t, n in sorted(n_any.items(), key=lambda kv: -kv[1])
              if n >= 120 and len(t) > 2]
    if len(ranked) >= 24:
        CAND = ranked[:6] + ranked[len(ranked)//4:len(ranked)//4 + 6] \
            + ranked[len(ranked)//2:len(ranked)//2 + 6] + ranked[-6:]
    else:
        CAND = ranked[:12]
    log(f"{len(n_any):,} distinct terms; {len(ranked):,} with >=120 frames")
    log(f"test terms (ANY model named it; frequency spread): {CAND}")
    terms = measured_vocabulary()
    for t in CAND:
        if t not in terms:
            terms.append(t)
    tidx = {t: i for i, t in enumerate(terms)}
    all_uids = np.asarray(sorted(cache.image_uid.unique()))
    man = pd.read_parquet(
        os.path.join(R, "graph_pipeline/outputs_v2_7b/manifest.parquet"),
        columns=["image_uid", "embedding_file", "sample_key", "image_type"])
    man = man[man.image_uid.isin(set(all_uids.tolist()))]
    model, tok, prov = _model()
    templates = meta_templates()
    Tf, Tp = embed_texts(model, tok, terms, templates)
    emb = FrameEmbedder(model, Tf, Tp, man, _tar_index())
    rng = np.random.default_rng(seed)
    res = {}
    for t in CAND:
        d = seen[t]
        pos = np.asarray(sorted(d.keys()), dtype=object)
        neg = all_uids[~pd.Index(all_uids).isin(list(d.keys()))]
        pos = rng.permutation(pos)[:n_per_class * 2].tolist()
        neg = rng.permutation(neg)[:n_per_class * 2].tolist()
        Ep = emb.embed_uids(pos, n_per_class, seed=seed)
        En = emb.embed_uids(neg, n_per_class, seed=seed + 1)
        if len(Ep["G"]) < 20 or len(En["G"]) < 20:
            log(f"{t}: insufficient frames resolved ({len(Ep['G'])}/{len(En['G'])}) — skip")
            continue
        j = tidx[t]
        sp, sn = Ep["G"] @ Tf[j], En["G"] @ Tf[j]
        auc = _auc(sp, sn)
        auc_patch = _auc(Ep["M"][:, j], En["M"][:, j])
        rk = np.array([int(np.where(np.argsort(-(Tf @ v)) == j)[0][0]) + 1
                       for v in Ep["G"]])
        res[t] = {"n_pos": int(len(Ep["G"])), "n_neg": int(len(En["G"])),
                  "auc_frame": auc, "auc_patch_max": auc_patch,
                  "median_rank_on_positives": float(np.median(rk)),
                  "vocab_size": len(terms), "n_frames_named_by_any_model": int(n_any[t])}
        log(f"{t}: AUC frame {auc:.3f} / patch-max {auc_patch:.3f} "
            f"(n={len(Ep['G'])}/{len(En['G'])}), median rank {np.median(rk):.0f}/{len(terms)}")
    aucs = [v["auc_frame"] for v in res.values()]
    gates = {"median_auc_above_0_65": bool(np.median(aucs) >= 0.65) if aucs else False,
             "most_terms_above_chance": bool(np.mean([a > 0.55 for a in aucs]) >= 0.75)
             if aucs else False,
             "n_terms_tested": len(res) >= 12}
    out = {"terms": res, "gates": gates, "provenance": prov,
           "n_templates": len(templates), "patch_grid": emb.grid,
           "ground_truth": "photograph content only: ANY caption model named "
                           "the term while describing the image under NO "
                           "instruction; negatives = no model named it. "
                           "Terms span the frequency range. No geodata, no "
                           "location proxy.",
           "verdict": "PASS" if all(gates.values()) else "FAIL"}
    for k, v in gates.items():
        log(f"gate {k}: {'PASS' if v else 'FAIL'}")
    log(f"verdict: {out['verdict']}")
    with open(os.path.join(OUT, "certification.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)
    if out["verdict"] == "PASS":
        with open(MARKER, "w") as f:
            json.dump({"verdict": "PASS", "module_sha1": _module_sha(),
                       "certification": "certification.json"}, f)
        log("marker written")
    elif os.path.exists(MARKER):
        os.remove(MARKER)
    return 0 if out["verdict"] == "PASS" else 1


def marker_valid():
    if not os.path.exists(MARKER):
        return False, "no marker"
    rec = json.load(open(MARKER))
    if rec.get("module_sha1") != _module_sha():
        return False, "module sha changed since certification"
    return rec.get("verdict") == "PASS", "ok"


# ---------------------------------------------------------------------------
# annotation (frame-level + patch-level, one pass)
# ---------------------------------------------------------------------------
def annotate(n_frames=500, top_k=15, top_k_patch=12, seed=0):
    """THE DELIVERABLE: independent dino.txt concepts for each discovered axis
    pole, beside the certified caption-channel concepts for the same poles,
    at FRAME level (cross-channel overlap) and PATCH level (contrastive
    max-patch z + a word -> patch index). No gate on the result; the output
    is a per-axis comparison — agreement = robust to elicitation, divergence
    = a finding about the web-alt-text prior or our vocabulary.

    SCOPE, stated: pilot scope = the 55,971 caption frames (prereg rule 3),
    poles = the same top/bottom decile the caption channel uses; n_frames per
    pole embedded. Patches are ViT-L/16 on the canonical 518 crop stretched
    to 528 (33x33). SAE atoms live in 7B space; linking runs through IMAGE
    COORDINATES (pixel centres recorded in the 518 frame), never through a
    shared embedding. That transfer is characterized, not identity."""
    ok, why = marker_valid()
    if not ok:
        log(f"REFUSED: bridge not certified ({why}) — run `certify` first")
        return 2
    os.makedirs(OUT, exist_ok=True)
    sys.path.insert(0, os.path.join(R, "graph_pipeline"))
    sys.path.insert(0, os.path.join(R, "graph_pipeline", "interrogation"))
    from interrogation import io as iio

    ax_dir = os.path.join(R, "graph_pipeline/outputs_v2_7b/axis_discovery")
    rep = json.load(open(os.path.join(ax_dir, "discovery_report.json")))
    K = int(rep["K"])
    axes = np.load(os.path.join(ax_dir, "axes_7b_v2.npy"))[:, :K]
    caps = json.load(open(os.path.join(ax_dir, "axis_concepts", "axis_concepts.json")))
    log(f"{K} axes; caption-channel concepts loaded")
    man = pd.read_parquet(
        os.path.join(R, "graph_pipeline/outputs_v2_7b/manifest.parquet"),
        columns=["image_uid", "embedding_file", "sample_key", "image_type"])
    # PILOT SCOPE (prereg rule 3) = the caption frames: the SAME frame set and
    # the SAME pole decile the caption channel's concepts are computed on
    # (legc_axis_concepts.py), so the cross-channel comparison is
    # frame-identical. (The 09-01 run used the 1M anchor sample — an
    # unrecorded deviation, and the source of the tar-scan cost.)
    cache_uids = pd.read_parquet(CACHE, columns=["image_uid"]).image_uid.unique()
    uids_all = np.asarray(sorted(cache_uids), dtype=object)
    ridx = pd.Index(man.image_uid).get_indexer(pd.Index(uids_all))
    keep = ridx >= 0
    uids_all, rows = uids_all[keep], ridx[keep]
    srt = np.argsort(rows); inv = np.empty_like(srt); inv[srt] = np.arange(len(srt))
    X = iio.load_rows("7b_v2", rows[srt])[inv]
    scores = X @ axes
    del X
    assert scores.shape[0] == len(rows) == len(uids_all)
    sd = scores.std(0)
    log(f"axis scores for {len(rows):,} caption frames (pilot scope)")

    terms = measured_vocabulary(top_n=400)
    model, tok, prov = _model()
    templates = meta_templates()
    Tf, Tp = embed_texts(model, tok, terms, templates)
    emb = FrameEmbedder(model, Tf, Tp, man, _tar_index())
    uid2pos = None
    rng = np.random.default_rng(seed)
    out_frame, out_patch, index_rows, score_rows = {}, {}, [], []
    term_idx = {t: i for i, t in enumerate(terms)}
    n_skipped = 0
    for a in range(K):
        name = f"axis{a+1:02d}"
        order = np.argsort(scores[:, a])
        n_p = max(200, int(0.10 * len(order)))          # legc_axis_concepts Q=0.10
        E = {}
        for side, sel in (("pos", order[-n_p:]), ("neg", order[:n_p])):
            pos_pick = rng.permutation(sel)[:n_frames * 2]
            # INDEX (audit 2026-09-02): sel are POSITIONS in the scored frame
            # list; the uid is uids_all[pos] (the 09-01 run indexed the
            # manifest by position and embedded random frames for every pole).
            uids = uids_all[pos_pick].tolist()
            e = emb.embed_uids(uids, n_frames, seed=seed + a)
            if len(e["G"]) < 20:
                log(f"{name} {side}: only {len(e['G'])} frames — skip"); n_skipped += 1
                continue
            # separation self-check: the embedded frames must actually sit on
            # the pole (in axis-score units); refuses the 09-01 failure mode
            if uid2pos is None:
                uid2pos = pd.Series(np.arange(len(rows)), index=uids_all)
            s_emb = scores[uid2pos.loc[e["uids"]].to_numpy(), a]
            e["score_mean"] = float(s_emb.mean())
            E[side] = e
        if {"pos", "neg"} <= set(E):
            sep = (E["pos"]["score_mean"] - E["neg"]["score_mean"]) / max(sd[a], 1e-9)
            if sep < 1.0:
                log(f"{name}: embedded pole separation {sep:.2f} sd < 1 — REFUSED (index/selection fault)")
                n_skipped += 2
                continue
            mp, mn = E["pos"]["G"].mean(0), E["neg"]["G"].mean(0)
            d_pos = (Tf @ mp) - (Tf @ mn)               # contrastive, frame level
            d_patch, z_patch = _welch_z(E["pos"]["M"], E["neg"]["M"])
            of, op = {}, {}
            for side, sign in (("pos", 1.0), ("neg", -1.0)):
                top = [terms[i] for i in np.argsort(-sign * d_pos)[:top_k]]
                capt_all = caps["axes"][name][side]["T1"]
                capt = [d["term"] for d in capt_all[:top_k]]
                # prereg rule 5: overlap@10 + rank correlation (Spearman between
                # the caption channel's Z and the bridge's contrastive score,
                # over the caption T1 terms present in the bridge vocabulary)
                cz = [(term_idx[d["term"]], d["Z"]) for d in capt_all if d["term"] in term_idx]
                if len(cz) >= 5:
                    ci, zc = zip(*cz)
                    rho = float(stats.spearmanr(zc, sign * d_pos[list(ci)]).statistic)
                else:
                    rho = float("nan")
                of[side] = {"dinotxt_top": top, "caption_top": capt,
                            "overlap_at_k": len(set(top) & set(capt)),
                            "overlap_at_10": len(set(top[:10]) & set(capt[:10])),
                            "rank_corr_spearman_captionT1": rho,
                            "n_captionT1_in_vocab": len(cz),
                            "n_frames": int(len(E[side]["G"])),
                            "n_missing_members": int(E[side]["n_missing"]),
                            "pole_score_mean_sd": float(E[side]["score_mean"] / max(sd[a], 1e-9))}
                rank = np.argsort(-sign * z_patch)[:top_k_patch]
                e = E[side]
                op[side] = {"n_frames": int(len(e["G"])),
                            "top_terms_by_contrastive_patch_z": [
                                {"term": terms[i], "z": float(sign * z_patch[i]),
                                 "delta_maxpatch_cos": float(sign * d_patch[i]),
                                 "mean_maxpatch_cos_this_pole": float(e["M"][:, i].mean())}
                                for i in rank]}
                for i in rank:
                    for f in range(len(e["G"])):
                        pidx = int(e["A"][f, i])
                        r_, c_ = divmod(pidx, emb.grid[1])
                        index_rows.append((name, side, e["uids"][f], terms[i], pidx, r_, c_,
                                           float(e["M"][f, i]),
                                           # pixel centre in the ORIGINAL 518 frame
                                           float((c_ + 0.5) * emb.P * 518.0 / (emb.grid[1] * emb.P)),
                                           float((r_ + 0.5) * emb.P * 518.0 / (emb.grid[0] * emb.P))))
                log(f"{name} {side}: sep {sep:.1f}sd | frame overlap {of[side]['overlap_at_k']}/{top_k}"
                    f" | frame: {', '.join(of[side]['dinotxt_top'][:5])}"
                    f" | patch-z: {', '.join(terms[i] for i in rank[:5])}")
            out_frame[name] = of
            out_patch[name] = {**op, "pole_separation_sd": float(sep)}
            score_rows.append(pd.DataFrame({"axis": name, "term": terms,
                                            "d_frame_pos_minus_neg": d_pos,
                                            "z_patch_pos_minus_neg": z_patch,
                                            "delta_maxpatch_cos": d_patch}))
        with open(os.path.join(OUT, "axis_cross_channel.json"), "w") as f:
            json.dump({"provenance": prov, "k": top_k, "n_templates": len(templates),
                       "statistic": "contrastive: cos(term, mean pole frame) minus the "
                                    "opposite pole; frame space = full 2048-d",
                       "axes": out_frame}, f, indent=1, default=float)
        with open(os.path.join(OUT, "axis_patch_terms.json"), "w") as f:
            json.dump({"provenance": prov, "n_templates": len(templates),
                       "patch_grid": emb.grid, "n_patches": emb.n_patch,
                       "statistic": "Welch z of per-frame max-patch cosine (text half-space, "
                                    "head patch tokens), this pole minus the opposite pole; "
                                    "a fixed cosine threshold is NOT used (noise floor ~0.17-0.20)",
                       "scope": "ViT-L/16 head patches on the canonical 518 crop stretched to "
                                "528 (Meta geometry); linking to 7B SAE atoms runs through image "
                                "coordinates (pixel centres in the 518 frame), not a shared embedding",
                       "axes": out_patch}, f, indent=1, default=float)
        if index_rows:
            pd.DataFrame(index_rows, columns=[
                "axis", "side", "image_uid", "term", "patch_index", "row", "col",
                "maxpatch_cos", "px_x_518", "px_y_518"]).to_parquet(
                os.path.join(OUT, "axis_patch_index.parquet"), index=False)
        if score_rows:
            pd.concat(score_rows, ignore_index=True).to_parquet(
                os.path.join(OUT, "axis_term_scores.parquet"), index=False)
    ovs = [v[s]["overlap_at_k"] for v in out_frame.values() for s in v]
    rhos = [v[s]["rank_corr_spearman_captionT1"] for v in out_frame.values() for s in v]
    log(f"DONE: {len(out_frame)}/{K} axes annotated, mean frame overlap@{top_k} = "
        f"{np.mean(ovs) if ovs else float('nan'):.2f}, median rank-corr vs caption T1 = "
        f"{np.nanmedian(rhos) if rhos else float('nan'):.2f}; {len(index_rows):,} patch-index rows; "
        f"{n_skipped} sides skipped/refused")
    return 0 if (n_skipped == 0 and len(out_frame) == K) else 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["certify", "annotate", "annotate-axes", "annotate-patches"])
    ap.add_argument("--n-per-class", type=int, default=120)
    ap.add_argument("--n-frames", type=int, default=500)
    a = ap.parse_args()
    if a.cmd in ("annotate", "annotate-axes", "annotate-patches"):
        return annotate(n_frames=a.n_frames)
    return certify(a.n_per_class)


if __name__ == "__main__":
    raise SystemExit(main())
