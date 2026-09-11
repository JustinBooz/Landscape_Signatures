#!/usr/bin/env python
"""s39h — naming join for the ViT-L region arm of the regional-feature test: attach the measured terms to every
member row and write the reading that is safe to publish.

Inputs (read-only): the arm's `membership.parquet` + `elements.parquet` (carrying the region-SAE badges
seed_stable / consensus_mutual_best / consensus_transitive / layout / nuisance_suspect), the arm's channel-A
`terms.parquet` + `language.parquet`, and the patch lane's amended channel-B `atom_terms_channel_b.parquet`.

Two rules from the patch lane, enforced here rather than remembered:
  * channel B is read through `ranked_terms` / `z_top` ONLY — never `n_sig` / `sig_terms`, whose bar clears every
    atom (median ~3,600 terms) because the null draws random region sets while an atom's regions are
    co-activation-selected (a selection-aware null is registered, unrun);
  * the publishable reading is restricted to the reproducible core (`consensus_mutual_best` or `seed_stable`):
    outside it the rankings decay into generic caption vocabulary.
Channel A is joined where a family-wise association exists (it is power-limited at the region level) and the
capture badge (`nuisance_suspect`, `layout`) travels with every row.

Outputs: `membership_named.parquet` (every member row + terms + badges) and `naming_report.md` (the reproducible
core by layer, with the strongest atoms per class and their terms verbatim). No names are invented anywhere.
"""
from __future__ import annotations
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
STEP = "s39h"


def log(m):
    print(f"[{STEP} {time.strftime('%m-%d %H:%M:%S')}] {m}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(_HERE, "outputs_v2_vitl", "regional_atoms"))
    ap.add_argument("--region-terms", default=os.path.join(_HERE, "outputs_v2_vitl", "region_terms"))
    ap.add_argument("--top-per-class", type=int, default=6)
    a = ap.parse_args()
    t0 = time.time()
    mem = pd.read_parquet(os.path.join(a.out, "membership.parquet"))
    el = pd.read_parquet(os.path.join(a.out, "elements.parquet"))
    cb_p = os.path.join(a.region_terms, "atom_terms_channel_b.parquet")
    if not os.path.exists(cb_p):
        raise SystemExit(f"[{STEP}] REFUSED: channel-B table missing ({cb_p})")
    cb = pd.read_parquet(cb_p)
    cb["channel_B_top5"] = [" · ".join(map(str, list(t)[:5])) for t in cb.ranked_terms]
    keep_b = ["atom", "channel_B_top5"] + [c for c in ("z_top", "n_regions") if c in cb.columns]
    m = mem[mem.member & (mem.log2_lift >= 0.5)].merge(cb[keep_b], on="atom", how="left")
    # channel A where a family-wise association exists
    lp, tp = os.path.join(a.out, "language.parquet"), os.path.join(a.out, "terms.parquet")
    if os.path.exists(lp) and os.path.exists(tp):
        lang = pd.read_parquet(lp); terms = pd.read_parquet(tp)
        q = pd.to_numeric(lang.get("q", pd.Series(index=lang.index, dtype=float)), errors="coerce")
        assoc = set(lang.atom[(q <= 0.01).fillna(False)]) if q.notna().any() else set(lang.atom[lang.p <= 0.01])
        ta = {at: " · ".join(g.sort_values("z_consensus", ascending=False).term.head(5).astype(str))
              for at, g in terms.groupby("atom") if at in assoc}
        m["channel_A_top5"] = m.atom.map(ta).fillna("")
    else:
        m["channel_A_top5"] = ""
    for c in ("seed_stable", "consensus_mutual_best", "consensus_transitive", "layout", "nuisance_suspect"):
        if c in el.columns:
            m[c] = pd.Series(el[c]).reindex(m.atom).to_numpy()
    core = np.zeros(len(m), bool)
    for c in ("consensus_mutual_best", "seed_stable"):
        if c in m.columns:
            core |= pd.Series(m[c]).fillna(False).astype(bool).to_numpy()
    m["reproducible_core"] = core
    m.to_parquet(os.path.join(a.out, "membership_named.parquet"), index=False)
    cfg = ""
    sm = os.path.join(a.out, "registration.json")
    if os.path.exists(sm):
        cfg = str(json.load(open(sm)).get("codes_override", {}).get("path", ""))[-60:]
    # which vocabulary named these atoms (it was re-scored on the union caption set 2026-09-11) — recorded, not assumed
    vocab = {}
    for mp in ("channel_b_meta.json", "vocabulary_meta.json", "text_full_matrix_meta.json"):
        fp = os.path.join(a.region_terms, mp)
        if os.path.exists(fp):
            try:
                j = json.load(open(fp))
                for k in ("vocab_sha1", "n_terms", "n_vocab", "n_caption_frames", "config"):
                    if k in j and k not in vocab:
                        vocab[k] = j[k]
            except Exception:  # noqa: BLE001
                pass
    lines = [f"# ViT-L region atoms — naming reading ({time.strftime('%F %H:%M')})", "",
             "Channel B = the amended (centered, hub-corrected) region↔term table, read by RANK (`ranked_terms` / `z_top`); "
             "its `n_sig` / `sig_terms` are NOT used — that bar clears every atom because the null draws random region sets "
             "while an atom's regions are co-activation-selected. Channel A is power-limited at region level and appears only "
             "where a family-wise association exists. **Only the reproducible core (mutual-best consensus or seed-stable) is "
             "published**; outside it the rankings decay into generic caption vocabulary. Capture badges travel with each row. "
             f"No name is invented. {('Codes: ' + cfg) if cfg else ''}"
             + (f" · Vocabulary: {json.dumps(vocab)}" if vocab else ""), ""]
    nb = int(pd.Series(m.get("nuisance_suspect", False)).fillna(False).astype(bool).sum())
    lines.append(f"Member rows {len(m):,} over {m.atom.nunique():,} atoms; reproducible core {int(core.sum()):,} rows "
                 f"over {m[core].atom.nunique():,} atoms; capture-suspect rows {nb:,}.\n")
    for layer, gl in m[core].groupby("layer"):
        lines.append(f"## {layer}")
        for cls, gc in gl.sort_values("z", ascending=False).groupby("class_label", sort=False):
            g = gc.drop_duplicates("atom").head(a.top_per_class)
            if not len(g):
                continue
            lines.append(f"- class {int(cls)} ({int(g.n_cells.iloc[0])} cells):")
            for r in g.itertuples():
                flags = "".join(x for x, on in (("N", bool(getattr(r, "nuisance_suspect", False))),
                                                ("L", bool(getattr(r, "layout", False)))) if on)
                lines.append(f"    - a{int(r.atom)}{(' [' + flags + ']') if flags else ''} · lift {r.log2_lift:.1f} · z {r.z:.0f}"
                             f" · B: {r.channel_B_top5}" + (f" · A: {r.channel_A_top5}" if r.channel_A_top5 else ""))
        lines.append("")
    open(os.path.join(a.out, "naming_report.md"), "w").write("\n".join(lines) + "\n")
    log(f"named {len(m):,} member rows ({int(core.sum()):,} in the reproducible core) -> membership_named.parquet, naming_report.md "
        f"({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
