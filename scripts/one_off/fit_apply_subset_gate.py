#!/usr/bin/env python
"""fit_apply_subset_gate.py — fit the EXCLUSION-BURDEN content gate on the Flickr/Commons core
subset and apply it to every subset row.

Policy (user-registered, ANALYSIS_REFRAME §5.1): exclude ONLY what the gate is confidently
NOT-landscape; keep the ambiguous middle; carry a continuous landscape_score on every row;
badge, never delete. Labels come from the VLM pass (vlm_labels.jsonl), verified by montage
audit 2026-08-04 (landscape class 30/30 clean; exclusion class = flora/fauna macros, vehicle
portraits, documents — correctly not places).

Discipline carried over from s_content_gate.py: the calibration split is DISJOINT from the
threshold-tuning split, and the reported precision is measured only on the held-out certify
half (the winner's-curse fix from the 2026-07-31 review). Emits the exact schema the dedup
selector consumes: row_key / landscape_score / gate_exclude / gate_reason.
"""
import glob
import hashlib
import io
import json
import os
import sys
import tarfile

import numpy as np
import torch

REPO = "/home/jubooz/landscape_signatures"
sys.path.insert(0, f"{REPO}/scripts/archive_ingestion")
from reproject_fix import image_uid

PT = f"{REPO}/training_data_v2_7b"
CUR = f"{REPO}/v2_data/curation"
OUT = f"{REPO}/v2_data/curation/subset_content_gate.parquet"
REPORT = f"{REPO}/v2_data/curation/subset_content_gate_report.md"
LANES = {"flickr": "native__corrected-flickrcore-", "commons": "native__corrected-commonscore-"}
NEG = ["portrait_group", "indoor", "document_artwork", "screenshot_render", "other_nonlandscape"]
PRECISION_BAR = 0.98
MIN_SUPPORT = 20


def load_subset():
    keys, vecs, lanes = [], [], []
    for lane, prefix in LANES.items():
        for p in sorted(glob.glob(f"{PT}/{prefix}*.pt")):
            if p.endswith((".patch16x256.pt", ".patchfull256.pt")):
                continue
            d = torch.load(p, map_location="cpu", weights_only=False)
            e = torch.nn.functional.normalize(d["embeddings"].to(torch.float32), dim=1)
            vecs.append(e.numpy()); ks = list(d["sample_keys"])
            keys.extend(ks); lanes.extend([lane] * len(ks))
    if not vecs:
        sys.exit("no core-subset shards found")
    return np.vstack(vecs), np.array(keys), np.array(lanes)


def half(key):
    """Stable hash split — tune vs certify, disjoint by construction."""
    return int(hashlib.sha1(str(key).encode()).hexdigest()[:8], 16) % 2


def main():
    X, keys, lanes = load_subset()
    print(f"subset rows: {len(keys):,}", flush=True)

    lab = {}
    for line in open(f"{CUR}/vlm_labels.jsonl"):
        d = json.loads(line)
        if d["label"] != "unparsed":
            lab[d["sample_key"]] = d["label"]
    idx = np.array([i for i, k in enumerate(keys) if k in lab])
    y = np.array([1 if lab[keys[i]] == "landscape_scene" else 0 for i in idx])
    if len(idx) < 500:
        sys.exit(f"only {len(idx)} labelled rows resolved against the shards — expected thousands")
    print(f"labelled rows usable: {len(idx):,}  (landscape {int(y.sum()):,} / "
          f"non-landscape {int((1-y).sum()):,})", flush=True)

    h = np.array([half(keys[i]) for i in idx])
    from sklearn.linear_model import LogisticRegression

    # PER-CLASS one-vs-rest heads with PER-CLASS precision-first thresholds (2026-08-04, after
    # the user found flora/fauna macros surviving a single binary head). A pooled head must set
    # one threshold for visually unrelated reject classes; macros are a TIGHT class (shallow DoF,
    # single subject filling the frame) and separate at far higher recall on their own head.
    cls_lab = np.array([lab[keys[i]] for i in idx])

    # MACRO head from the DEDICATED binary pass (vlm_macro_labels.jsonl) unioned with the
    # first pass's other_nonlandscape (montage-verified as predominantly flora/fauna macros).
    # Separate labels because "other" was not one visual class — see vlm_label_macros.py.
    macro = {}
    mp = f"{CUR}/vlm_macro_labels.jsonl"
    if os.path.exists(mp):
        for line in open(mp):
            d = json.loads(line)
            if d["label"] in ("macro_closeup", "has_place"):
                macro[d["sample_key"]] = 1 if d["label"] == "macro_closeup" else 0
    m_idx, m_y = [], []
    for i, k in enumerate(keys):
        if k in macro:
            m_idx.append(i); m_y.append(macro[k])
        elif k in lab:
            m_idx.append(i); m_y.append(1 if lab[k] == "other_nonlandscape" else 0)
    m_idx, m_y = np.array(m_idx), np.array(m_y)
    m_h = np.array([half(keys[i]) for i in m_idx])
    print(f"macro head labels: {len(m_idx):,} ({int(m_y.sum()):,} positive)", flush=True)
    macro_head = None
    if m_y[m_h == 0].sum() >= MIN_SUPPORT:
        mh = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced")
        mh.fit(X[m_idx[m_h == 0]], m_y[m_h == 0])
        pt, yt = mh.predict_proba(X[m_idx[m_h == 0]])[:, 1], m_y[m_h == 0]
        tau_m, rec_m = None, 0.0
        for tau in np.unique(np.round(pt, 3)):
            sel = pt >= tau
            if sel.sum() < MIN_SUPPORT:
                continue
            if yt[sel].mean() >= PRECISION_BAR and yt[sel].sum()/max(1, yt.sum()) > rec_m:
                tau_m, rec_m = float(tau), yt[sel].sum()/max(1, yt.sum())
        if tau_m is not None:
            pc, yc = mh.predict_proba(X[m_idx[m_h == 1]])[:, 1], m_y[m_h == 1]
            sc = pc >= tau_m
            print(f"  MACRO head: tau={tau_m:.3f} certify precision "
                  f"{(yc[sc].mean() if sc.sum() else float('nan')):.3f} "
                  f"recall {yc[sc].sum()/max(1, yc.sum()):.3f} (n={int(sc.sum())})", flush=True)
            macro_head = (mh, tau_m)
        else:
            print("  MACRO head: no threshold reaches the precision bar — SKIPPED", flush=True)

    heads = {}
    for cname in NEG:
        yc = (cls_lab == cname).astype(int)
        if yc[h == 0].sum() < MIN_SUPPORT:
            print(f"  head {cname}: only {int(yc[h==0].sum())} tune positives — SKIPPED", flush=True)
            continue
        hc = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
        hc.fit(X[idx[h == 0]], yc[h == 0])
        pt, yt = hc.predict_proba(X[idx[h == 0]])[:, 1], yc[h == 0]
        tau_c, rec_c0 = None, 0.0
        for tau in np.unique(np.round(pt, 3)):
            sel = pt >= tau
            if sel.sum() < MIN_SUPPORT:
                continue
            if yt[sel].mean() >= PRECISION_BAR and yt[sel].sum() / max(1, yt.sum()) > rec_c0:
                tau_c, rec_c0 = float(tau), yt[sel].sum() / max(1, yt.sum())
        if tau_c is None:
            print(f"  head {cname}: no threshold reaches precision {PRECISION_BAR} — SKIPPED", flush=True)
            continue
        pc, yc_c = hc.predict_proba(X[idx[h == 1]])[:, 1], yc[h == 1]
        sc = pc >= tau_c
        print(f"  head {cname}: tau={tau_c:.3f} certify precision "
              f"{(yc_c[sc].mean() if sc.sum() else float('nan')):.3f} "
              f"recall {yc_c[sc].sum()/max(1,yc_c.sum()):.3f} (n={int(sc.sum())})", flush=True)
        heads[cname] = (hc, tau_c)

    clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
    clf.fit(X[idx[h == 0]], y[h == 0])

    # threshold on the TUNE half, precision measured on the disjoint CERTIFY half
    p_tune = clf.predict_proba(X[idx[h == 0]])[:, 0]        # P(non-landscape)
    y_tune = 1 - y[h == 0]
    best_tau, best_rec = None, 0.0
    for tau in np.unique(np.round(p_tune, 3)):
        sel = p_tune >= tau
        if sel.sum() < MIN_SUPPORT:
            continue
        prec = y_tune[sel].mean()
        if prec >= PRECISION_BAR and y_tune[sel].sum() / max(1, y_tune.sum()) > best_rec:
            best_tau, best_rec = float(tau), y_tune[sel].sum() / max(1, y_tune.sum())
    if best_tau is None:
        sys.exit(f"no threshold reaches precision {PRECISION_BAR} on the tune half — "
                 f"gate NOT written (more labels needed)")
    p_cert = clf.predict_proba(X[idx[h == 1]])[:, 0]
    y_cert = 1 - y[h == 1]
    sel_c = p_cert >= best_tau
    prec_c = float(y_cert[sel_c].mean()) if sel_c.sum() else float("nan")
    rec_c = float(y_cert[sel_c].sum() / max(1, y_cert.sum()))
    print(f"tau={best_tau:.3f} | CERTIFY-half precision {prec_c:.3f} recall {rec_c:.3f} "
          f"(n_flagged {int(sel_c.sum())})", flush=True)

    p_all = clf.predict_proba(X)[:, 0]
    excl = p_all >= best_tau
    reason = np.where(excl, "content_gate_nonlandscape", None).astype(object)
    if macro_head is not None:
        mh, tau_m = macro_head
        hit = (mh.predict_proba(X)[:, 1] >= tau_m) & ~excl
        reason[hit] = "content_gate_macro_closeup"
        excl = excl | hit
        print(f"  applied MACRO head: +{int(hit.sum()):,} excluded", flush=True)
    for cname, (hc, tau_c) in heads.items():          # per-class heads add their confident rejects
        hit = (hc.predict_proba(X)[:, 1] >= tau_c) & ~excl
        reason[hit] = f"content_gate_{cname}"
        excl = excl | hit
        print(f"  applied head {cname}: +{int(hit.sum()):,} excluded", flush=True)
    import pandas as pd
    uids = [image_uid(lane, str(k), "", "img", "native", crop_version=0)
            for k, lane in zip(keys, lanes)]
    df = pd.DataFrame({"row_key": uids, "sample_key": keys, "lane": lanes,
                       "landscape_score": (1.0 - p_all).astype(np.float32),
                       "gate_exclude": excl,
                       "gate_reason": reason})
    df.to_parquet(OUT, index=False)
    by_lane = df.groupby("lane")["gate_exclude"].agg(["sum", "count"])
    with open(REPORT, "w") as f:
        f.write("# Flickr/Commons core-subset content gate\n\n")
        f.write(f"- labels: {len(idx):,} VLM-labelled rows (montage-audited 2026-08-04)\n")
        f.write(f"- threshold tau = {best_tau:.3f} chosen on the TUNE half\n")
        f.write(f"- **certify-half precision {prec_c:.3f}** (bar {PRECISION_BAR}), recall {rec_c:.3f}\n")
        f.write(f"- applied to {len(df):,} subset rows -> **excluded {int(excl.sum()):,} "
                f"({excl.mean():.1%})**, kept {int((~excl).sum()):,}\n\n")
        f.write(by_lane.to_string() + "\n")
    print(f"wrote {OUT}: excluded {int(excl.sum()):,} of {len(df):,} ({excl.mean():.1%})")
    print("GATE_APPLIED")


if __name__ == "__main__":
    main()
