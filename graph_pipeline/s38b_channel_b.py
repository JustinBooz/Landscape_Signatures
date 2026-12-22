#!/usr/bin/env python
"""s38b_channel_b — ViT-L patch-level term evidence for the frame-level environment axes
(prereg `v2/environment_axes_prereg.md` §4b + Amendment 2 item 4). Ø prompts; terms verbatim.

For every axis of a frame (F3 / FD) and each pole (top / bottom decile of the axis score over
the 200,000 fit-sample frames): the DINO.txt region × term similarity of the pole's 64-cell
region tokens (`region_axes/gather/fit8_aligned.npy`, patch session) against the measured
vocabulary (`region_terms/vocabulary.parquet`, text tower `text_patch_matrix.npy`) —
(i) pole term profile = mean similarity over the pole's regions minus the corpus mean, ranked;
(ii) per-cell localization of the pole's top terms (8×8 map of the WITHIN-FRAME relative
similarity — cell minus frame mean — pole vs all, z vs a 5 km block-permutation of the pole
labels; row 0 = top of the image); (iii) environment share of the top-15 (capture list of s38); (iv) agreement
with channel A (overlap@10 of the verbatim lists; `language_agree` as in s37).
Separate module so the running s38 lane (marker sha-pinned) is untouched; own battery + marker.
CLI:  battery | run --frame F3|FD [--device cuda]
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "interrogation"))
import s38_environment_axes as S38      # noqa: E402  (paths, frame loader, capture partition)
import s37_region_terms as S37          # noqa: E402  (overlap_at, o_audit, OUT paths)
import s32_axis_discovery as S32        # noqa: E402  (block permutation)

GATHER = os.path.join(S38.VITL_OUT, "region_axes", "gather")
FIT8 = os.path.join(GATHER, "fit8_aligned.npy")
FRAMES = os.path.join(GATHER, "frames.parquet")
TEXT = os.path.join(S37.OUT, "text_patch_matrix.npy")
VOCAB = os.path.join(S37.OUT, "vocabulary.parquet")
CELLS, D = 64, 1024
TOP, TOP_LOC, N_PERM_LOC = 20, 10, 50
BATTERY_DIR = os.path.join(HERE, "outputs_synthetic", "env_axes_channel_b")
MARKER = os.path.join(BATTERY_DIR, "CHANNEL_B_CERTIFIED.marker")
SEED = 20260904


def log(m):
    print(f"[s38b] {m}", flush=True)


def _sha():
    return hashlib.sha1(open(__file__, "rb").read()).hexdigest()


# =============================================================================
# statistics (shared by battery and real data)
# =============================================================================
def vocab_sha1(terms):
    return hashlib.sha1("\n".join(str(t) for t in terms).encode()).hexdigest()


def check_vocab_alignment(matrix_path, terms):
    """F17 guard (2026-09-06): a text matrix is only valid for the vocabulary ROW ORDER it was built
    for. Refuse when the matrix meta's vocab_sha1 differs from the sha1 of the vocabulary in use;
    warn (and record) when the meta carries no sha (pre-F17 build)."""
    meta_p = matrix_path.replace(".npy", "_meta.json")
    want = vocab_sha1(terms)
    have = json.load(open(meta_p)).get("vocab_sha1") if os.path.exists(meta_p) else None
    if have is None:
        log(f"WARNING: {os.path.basename(matrix_path)} carries no vocab_sha1 (pre-F17 build); vocabulary sha {want[:8]}")
        return {"vocab_sha1": want, "matrix_vocab_sha1": None, "checked": False}
    if have != want:
        raise RuntimeError(f"F17: {os.path.basename(matrix_path)} was built for vocabulary {have[:8]}, current is {want[:8]} — rebuild the matrix")
    return {"vocab_sha1": want, "matrix_vocab_sha1": have, "checked": True}


def frame_term_profile(tokens, Tp, device, chunk=131072):
    """tokens: (n_frames*CELLS, D) memmap/array (frame-major, cell fastest); Tp: (V, D) normed.
    Returns (n_frames, V) float16 = per-frame mean over its cells of region·term cosine."""
    import torch
    n_tok = tokens.shape[0]
    n_fr = n_tok // CELLS
    V = Tp.shape[0]
    T = torch.from_numpy(np.asarray(Tp, np.float32)).to(device)
    out = np.empty((n_fr, V), np.float16)
    chunk -= chunk % CELLS
    t0 = time.time()
    s = 0
    while s < n_tok:                       # shared GPU: halve the chunk on CUDA OOM and retry
        try:
            X = torch.from_numpy(np.asarray(tokens[s:s + chunk], np.float32)).to(device)
            X = X / torch.clamp(X.norm(dim=1, keepdim=True), min=1e-6)
            sims = (X @ T.T).view(-1, CELLS, V).mean(1)
        except torch.OutOfMemoryError:
            del X
            torch.cuda.empty_cache()
            if chunk <= CELLS * 64:
                raise
            chunk = (chunk // 2) - (chunk // 2) % CELLS
            log(f"  CUDA OOM — chunk halved to {chunk} tokens")
            continue
        out[s // CELLS:s // CELLS + sims.shape[0]] = sims.half().cpu().numpy()
        del X, sims
        s += chunk
        if (s // chunk) % 20 == 0:
            log(f"  profiles {min(s, n_tok) // CELLS:,}/{n_fr:,} frames ({time.time() - t0:.0f}s)")
    return out


def pole_profile(F, pole_mask):
    """Contrast of the pole's mean term profile against the corpus mean; ranked term ids."""
    mp = F[pole_mask].astype(np.float32).mean(0)
    ma = F.astype(np.float32).mean(0) if F.shape[0] < 400000 else None
    if ma is None:
        ma = np.zeros(F.shape[1], np.float32)
        for s in range(0, F.shape[0], 20000):
            ma += F[s:s + 20000].astype(np.float32).sum(0)
        ma /= F.shape[0]
    c = mp - ma
    return c, np.argsort(-c)


STOP = {"a", "an", "the", "of", "in", "on", "at", "and", "with", "to", "day", "setting", "scene", "view"}


def word_overlap(a_terms, b_terms):
    """Agreement across channels at WORD level: channel A ranks single words / short terms,
    channel B (DINO.txt text tower) ranks multi-word phrases, so exact-string overlap is
    uninformative. Returns the number of channel-A top terms whose every content word occurs
    among the content words of the channel-B top terms (Amendment, 2026-09-05)."""
    bw = set(w for t in b_terms for w in str(t).lower().replace("-", " ").split()) - STOP
    n = 0
    for t in a_terms:
        ws = [w for w in str(t).lower().replace("-", " ").split() if w not in STOP]
        if ws and all(w in bw for w in ws):
            n += 1
    return n


def cell_localization(tokens, frame_idx_pole, frame_idx_all, T_top, blocks_all, pole_mask, rng,
                      device, n_perm=N_PERM_LOC):
    """Per-cell mean similarity to the pole's top terms: pole frames minus all frames, z against
    a block permutation of the pole labels. Returns (z (CELLS,), pole_mean (CELLS,))."""
    import torch
    T = torch.from_numpy(np.asarray(T_top, np.float32)).to(device)
    # per-frame per-cell aggregate over the top terms, for ALL frames (needed for the null)
    n_fr = len(frame_idx_all)
    agg = np.empty((n_fr, CELLS), np.float32)
    chunk = 4096
    for s in range(0, n_fr, chunk):
        fi = frame_idx_all[s:s + chunk]
        rows = (fi[:, None] * CELLS + np.arange(CELLS)[None, :]).ravel()
        X = torch.from_numpy(np.asarray(tokens[rows], np.float32)).to(device)
        X = X / torch.clamp(X.norm(dim=1, keepdim=True), min=1e-6)
        agg[s:s + len(fi)] = (X @ T.T).mean(1).view(len(fi), CELLS).cpu().numpy()
    agg -= agg.mean(1, keepdims=True)      # within-frame relative profile: WHERE in the image,
    d = agg[pole_mask].mean(0) - agg.mean(0)  # not how much overall (2026-09-05 refinement)
    order_of, by_size = S32._blocks_index(blocks_all)
    null = np.empty((n_perm, CELLS))
    for p in range(n_perm):
        pm = pole_mask[S32._block_perm(order_of, by_size, rng, len(blocks_all))]
        null[p] = agg[pm].mean(0) - agg.mean(0)
    return d / np.maximum(null.std(0), 1e-9), agg[pole_mask].mean(0)


# =============================================================================
# battery
# =============================================================================
def run_battery(device):
    os.makedirs(BATTERY_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)
    V, n_fr = 300, 2000
    Tp = rng.standard_normal((V, D)).astype(np.float32); Tp /= np.linalg.norm(Tp, axis=1, keepdims=True)
    planted_term, planted_cells = 7, np.array([18, 19, 26, 27])
    present = rng.random(n_fr) < 0.3
    tokens = 0.5 * rng.standard_normal((n_fr * CELLS, D)).astype(np.float32)
    for f in np.flatnonzero(present):
        tokens[f * CELLS + planted_cells] += 2.0 * Tp[planted_term]
    score = present.astype(np.float32) + 0.3 * rng.standard_normal(n_fr)
    blocks = np.arange(n_fr) // 20
    F = frame_term_profile(tokens, Tp, device, chunk=CELLS * 256)
    k_pole = n_fr // 10
    order = np.argsort(score)
    pos = np.zeros(n_fr, bool); pos[order[-k_pole:]] = True
    neg = np.zeros(n_fr, bool); neg[order[:k_pole]] = True
    c_pos, r_pos = pole_profile(F, pos)
    c_neg, r_neg = pole_profile(F, neg)
    gates = {"top_term_recovered": int(r_pos[0]) == planted_term,
             "absent_from_negative_top10": planted_term not in set(r_pos[-1:]) and planted_term not in set(r_neg[:10])}
    z, _ = cell_localization(tokens, np.flatnonzero(pos), np.arange(n_fr), Tp[[planted_term]], blocks, pos, rng, device, n_perm=30)
    top4 = set(np.argsort(-z)[:4].tolist())
    gates["localization_cells_exact"] = top4 == set(planted_cells.tolist())
    gates["localization_z_strong"] = bool(z[planted_cells].min() > 5.0 and np.delete(z, planted_cells).max() < 3.0)
    gates["word_overlap"] = (word_overlap(["forest", "snowy", "road"], ["dense forest", "snowy road", "a sunlit meadow"]) == 3
                             and word_overlap(["forest"], ["quiet residential street"]) == 0)
    aud = S37.o_audit(__file__, ["forest"], {"forest"})
    gates["o_audit_static"] = bool(aud["static_ok"])
    rep = {"gates": gates, "top_term_pos": int(r_pos[0]), "z_planted_cells": z[planted_cells].round(2).tolist(),
           "z_max_other": float(np.delete(z, planted_cells).max()), "sha": _sha(), "device": device,
           "verdict": "PASS" if all(gates.values()) else "FAIL", "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    json.dump(rep, open(os.path.join(BATTERY_DIR, "battery_report.json"), "w"), indent=1)
    for k, v in gates.items():
        log(f"gate {k}: {'PASS' if v else 'FAIL'}")
    log(f"battery verdict: {rep['verdict']}")
    if rep["verdict"] == "PASS":
        json.dump({"verdict": "PASS", "sha": _sha(), "at": rep["at"]}, open(MARKER, "w"))
        return 0
    if os.path.exists(MARKER):
        os.remove(MARKER)
    return 1


def marker_valid():
    return os.path.exists(MARKER) and json.load(open(MARKER)).get("sha") == _sha()


# =============================================================================
# real data
# =============================================================================
def cmd_run(a):
    import pandas as pd
    from interrogation import io as iio
    if not marker_valid():
        log("REFUSED: channel-B battery marker missing/stale"); return 2
    for p, what in ((FIT8, "fit8 gather"), (FRAMES, "frames table"), (TEXT, "text-term matrix"), (VOCAB, "vocabulary")):
        if not os.path.exists(p):
            log(f"REFUSED: {what} missing ({p})"); return 2
    d, rep, K, variants, axes, mu, sd = S38._load_frame(a.frame)
    out = os.path.join(d, "channel_b"); os.makedirs(out, exist_ok=True)
    voc = pd.read_parquet(VOCAB); terms = voc.term.to_numpy()
    vchk = check_vocab_alignment(TEXT, terms)
    Tp = np.load(TEXT).astype(np.float32); Tp /= np.maximum(np.linalg.norm(Tp, axis=1, keepdims=True), 1e-6)
    assert len(terms) == Tp.shape[0]
    cap_list, cap_status = S38._capture_list()
    is_cap = S38.capture_partition(terms, cap_list)
    fr = pd.read_parquet(FRAMES, columns=["uid", "stem", "row", "image_type", "block5km"])
    n_fr = len(fr)
    tokens = np.load(FIT8, mmap_mode="r")
    assert tokens.shape == (n_fr * CELLS, D), tokens.shape
    # frames → 7B rows via (embedding_file, sample_key, image_type); scores on the 7B view
    man = iio.manifest_cols(("embedding_file", "sample_key", "image_type"), S38.ANCHOR)
    key_m = pd.Index(man.embedding_file.str.replace(r"\.pt$", "", regex=True) + "|" + man.sample_key + "|" + man.image_type)
    sk = fr.uid.str.split("::").str[0]
    ridx = key_m.get_indexer(pd.Index(fr.stem + "|" + sk + "|" + fr.image_type))
    ok = ridx >= 0
    log(f"frames mapped to 7B rows: {int(ok.sum()):,}/{n_fr:,}")
    X = S38.load_view(S38.ANCHOR, ridx[ok])
    S = S38.scores_of(X, axes[S38.ANCHOR], mu[S38.ANCHOR]); del X
    fidx = np.flatnonzero(ok)                      # frame indices (into the gather) with scores
    blocks = fr.block5km.to_numpy()[fidx]
    # per-frame term profiles (cached; shared by F3 and FD)
    # F17b (2026-09-09): the cache is a derivative of the vocabulary ROW ORDER and of the text
    # matrix — key it by the vocabulary sha so a re-sorted vocabulary can never be read through a
    # stale cache (the un-keyed cache scrambled F3's channel B on 2026-09-09 02:22).
    cache = os.path.join(S38.out_root(), "_cache", f"fit8_frame_term_profile_{vchk['vocab_sha1'][:12]}.f16.npy")
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    if os.path.exists(cache) and np.load(cache, mmap_mode="r").shape == (n_fr, len(terms)):
        F = np.load(cache, mmap_mode="r")
        log("frame term profiles: cached")
    else:
        t0 = time.time()
        F = frame_term_profile(tokens, Tp, a.device)
        np.save(cache, F); F = np.load(cache, mmap_mode="r")
        log(f"frame term profiles: {F.shape} ({time.time() - t0:.0f}s)")
    Fs = F[fidx]                                   # frames with scores
    k_pole = max(S38.POLE_MIN, int(S38.POLE_Q * len(fidx)))
    chanA = json.load(open(os.path.join(d, "pole_terms.json")))["poles"] if os.path.exists(
        os.path.join(d, "pole_terms.json")) else {}
    rng = np.random.default_rng(SEED)
    recs, poles_out, heat = [], {}, {}
    fullc = np.zeros((K, 2, len(terms)), np.float32)     # full contrast vectors (user 2026-09-08)
    t0 = time.time()
    for k in range(K):
        order = np.argsort(S[:, k])
        poles_out[k] = {}
        for name, idx in (("neg", order[:k_pole]), ("pos", order[-k_pole:])):
            pm = np.zeros(len(fidx), bool); pm[idx] = True
            c, rank = pole_profile(Fs, pm)
            fullc[k, 0 if name == "pos" else 1] = c
            top = [int(i) for i in rank[:TOP]]
            z, pole_mean = cell_localization(tokens, fidx[pm], fidx, Tp[rank[:TOP_LOC]], blocks, pm, rng, a.device)
            top_terms = [str(terms[i]) for i in top]
            env_share = float(1.0 - is_cap[rank[:15]].mean())
            a_terms = [x["term"] for x in chanA.get(str(k), {}).get(name, {}).get("top", [])[:10]] if chanA else []
            ov = word_overlap(a_terms, top_terms[:10]) if a_terms else None
            ov_exact = S37.overlap_at(a_terms, top_terms[:10], 10) if a_terms else None
            poles_out[k][name] = {"top": [{"term": t, "contrast": round(float(c[i]), 4),
                                           "class": "capture" if is_cap[i] else "environment"} for t, i in zip(top_terms, top)],
                                  "env_share_b": env_share, "overlap10_with_channel_a": ov,
                                  "overlap10_exact_string": ov_exact,
                                  "cell_z": z.round(2).tolist(), "cell_peak": int(np.argmax(z)),
                                  "cell_z_max": float(z.max())}
            heat[f"{k}_{name}"] = z
            recs.append({"axis": k, "pole": name, "top5_b": " · ".join(top_terms[:5]), "env_share_b": env_share,
                         "overlap10_ab": ov, "overlap10_exact": ov_exact,
                         "language_agree": bool(ov is not None and ov >= S37.AGREE_OVERLAP),
                         "cell_peak": int(np.argmax(z)), "cell_z_max": float(z.max()),
                         "cell_row_peak": int(np.argmax(z) // 8), "cell_col_peak": int(np.argmax(z) % 8)})
        if (k + 1) % 5 == 0:
            log(f"  axes {k + 1}/{K} ({time.time() - t0:.0f}s)")
    tab = pd.DataFrame(recs)
    tab.to_parquet(os.path.join(out, "channel_b.parquet"), index=False)
    np.savez_compressed(os.path.join(out, "channel_b_full.npz"), contrast=fullc, poles=np.array(["pos", "neg"]),
                        terms=terms.astype(str))
    np.savez(os.path.join(out, "cell_heat.npz"), **{k_: v for k_, v in heat.items()})
    emitted = [x["term"] for k in poles_out for pole in poles_out[k].values() for x in pole["top"]]
    aud = S37.o_audit(__file__, emitted, set(terms))
    json.dump({"frame": a.frame, "K": K, "k_pole": k_pole, "n_frames": int(len(fidx)), "capture_list": cap_status,
               "vocab_alignment": vchk,
               "poles": {str(k): v for k, v in poles_out.items()}, "o_audit": aud, "sha": _sha(),
               "spearman": "not computed (channel A persists top-20 only for frame axes; overlap@10 is the agreement statistic)",
               "at": time.strftime("%Y-%m-%dT%H:%M:%S")}, open(os.path.join(out, "pole_terms_b.json"), "w"), indent=1)
    lines = [f"# {a.frame} channel B — ViT-L region × term evidence per pole (verbatim terms)",
             f"\n{K} axes; poles = top/bottom decile of {len(fidx):,} fit frames; capture list {cap_status}; "
             f"language_agree = WORD-level overlap@10 with channel A ≥ {S37.AGREE_OVERLAP} (exact-string overlap reported beside it)",
             "\n| axis | pole | top-5 (channel B) | env share | word overlap@10 A | exact | agree | peak cell (row,col) | z |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in recs:
        lines.append(f"| {r['axis']} | {r['pole']} | {r['top5_b']} | {r['env_share_b']:.2f} | "
                     f"{'' if r['overlap10_ab'] is None else r['overlap10_ab']} | {'' if r['overlap10_exact'] is None else r['overlap10_exact']} | {'✓' if r['language_agree'] else ''} | "
                     f"({r['cell_row_peak']},{r['cell_col_peak']}) | {r['cell_z_max']:.1f} |")
    open(os.path.join(out, "channel_b_report.md"), "w").write("\n".join(lines) + "\n")
    n_ag = int(tab.language_agree.sum())
    log(f"DONE channel B {a.frame}: {K} axes × 2 poles; language_agree {n_ag}/{len(tab)}; env share median "
        f"{tab.env_share_b.median():.2f}; Ø audit {aud}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["battery", "run"])
    ap.add_argument("--frame", choices=list(S38.FRAMES), default="F3")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    return run_battery(a.device) if a.cmd == "battery" else cmd_run(a)


if __name__ == "__main__":
    raise SystemExit(main())
