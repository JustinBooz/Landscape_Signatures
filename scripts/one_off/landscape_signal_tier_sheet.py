#!/usr/bin/env python
"""landscape_signal_tier_sheet — illustrated review sheet of the per-atom landscape-evidence synthesis (a reading aid; it computes
nothing new). For each tier it shows atoms with their two rendered review photographs (global_atom_landscape_20260923/review),
the synthesis quantities and the measured caption terms verbatim. Photographic review interprets evidence; nothing here is a
label. Usage: python landscape_signal_tier_sheet.py [--n 60] [--out v2/review_2026-09-23/landscape_signal_tiers.html]
"""
import argparse, html, json, os, time
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path("/home/jubooz/landscape_signatures")
SYN = REPO / "graph_pipeline/outputs_v2_7b/landscape_content_separation_20260923/evidence_synthesis"
GLOB = REPO / "graph_pipeline/outputs_v2_7b/global_atom_landscape_20260923"
REVIEW = GLOB / "review"


def terms(row, fam, k=6):
    try:
        t = json.loads(row[f"terms_pos_{fam}_mapillary_expansion"])
    except Exception:
        t = []
    return " · ".join(f"{html.escape(x[0])} ({x[1]:+.2f})" for x in t[:k]) or "—"


def fmt(v):
    return "" if v is None or (isinstance(v, float) and not np.isfinite(v)) else (f"{v:.3f}" if isinstance(v, float) else str(v))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--out", default=str(REPO / "v2/review_2026-09-23/landscape_signal_tiers.html")); a = ap.parse_args()
    atoms = pd.read_parquet(SYN / "atoms.parquet"); summary = json.load(open(SYN / "summary.json"))
    sel = pd.read_parquet(REVIEW / "selected.parquet")
    imgs = {}
    for r in sel.itertuples():
        p = REVIEW / "images" / f"{int(r.global_index)}.jpg"
        if p.exists():
            imgs.setdefault(int(r.atom), []).append((int(r.global_index), str(r.source), float(r.activation), str(getattr(r, "arm", ""))))
    rel = os.path.relpath(REVIEW, Path(a.out).parent)
    rng = np.random.default_rng(20260923)
    sections = []
    order = {"landscape-consistent": (["L_count", "geo_agreement_median"], False), "mixed": (["L_count", "K_count"], False),
             "capture-consistent": (["K_count", "bottom_rows_share"], False)}
    for tier in ("landscape-consistent", "mixed", "capture-consistent", "weak or uncertain", "insufficient support"):
        sub = atoms[atoms.tier == tier]
        if tier in order:
            cols, asc = order[tier]; sub = sub.sort_values(cols, ascending=asc).head(a.n); how = "strongest first"
        else:
            sub = sub.iloc[rng.choice(len(sub), size=min(a.n // 2, len(sub)), replace=False)] if len(sub) else sub; how = "random sample"
        cards = []
        for _, r in sub.iterrows():
            at = int(r.atom); pics = "".join(
                f'<a href="{rel}/images/{g}.jpg"><img src="{rel}/images/{g}.jpg" title="{html.escape(src)} · activation {act:.3f} · {html.escape(arm)}"></a>'
                for g, src, act, arm in imgs.get(at, [])[:2]) or "<i>no rendered photograph</i>"
            nums = (f"L {int(r.L_count)} · K {int(r.K_count)} · frames {int(r.frames_present):,} · places {int(r.adaptive_places_present):,} · sources {int(r.n_sources_present)} | "
                    f"geo agreement {fmt(float(r.geo_agreement_median))} ({int(r.geo_seasons_positive)}/{int(r.geo_seasons_supported)} seasons +) · hotspot {fmt(float(r.geo_concentration))} | "
                    f"transfer {fmt(float(r.cross_source_transfer))} · place repeat {int(r.place_repeatability_folds_positive)}/3 · provider gap {fmt(float(r.provider_gap))} | "
                    f"source gain {fmt(float(r.source_gain))} · bottom rows {fmt(float(r.bottom_rows_share))}")
            for c, lab in (("screen_fixed_excess", "screen-fixed excess"), ("transfer_same_sign_share", "caption transfer same-sign")):
                if c in r and isinstance(r[c], float) and np.isfinite(r[c]):
                    nums += f" · {lab} {r[c]:.3f}"
                    if c == "screen_fixed_excess" and "screen_fixed_pairs" in r:
                        nums += f" ({int(r['screen_fixed_pairs']):,} turning pairs)"
            cards.append(f'<article><div class="pics">{pics}</div><div class="txt"><h3>Atom {at} <span class="tier">{html.escape(r.tier)}</span> '
                         f'<a class="lnk" href="{rel}/pages/{at // 64:04d}.html#a{at}">all photographs</a></h3><p class="nums">{html.escape(nums)}</p>'
                         f'<p><b>gemma4:</b> {terms(r, "gemma4")}<br><b>molmo2:</b> {terms(r, "molmo2")}</p>'
                         f'<p class="badge">{html.escape(str(r.badges))}</p></div></article>')
        sections.append(f'<h2 id="{tier.replace(" ", "-")}">{html.escape(tier)} — {len(atoms[atoms.tier == tier]):,} atoms ({how}, {len(sub)} shown)</h2>' + "".join(cards))
    doc = f"""<!doctype html><meta charset="utf-8"><title>Landscape-signal tiers, illustrated</title>
<style>body{{font:14px system-ui;margin:20px;max-width:1400px}}article{{display:flex;gap:14px;border-top:1px solid #ddd;padding:10px 0}}.pics img{{height:150px;margin-right:4px}}.txt{{flex:1}}
h3{{margin:0 0 4px}}.tier{{font-weight:normal;color:#555;font-size:13px;margin-left:8px}}.nums{{color:#333;font-size:12px}}.badge{{color:#8a4b00;font-size:12px}}.lnk{{font-size:12px;margin-left:10px}}nav a{{margin-right:14px}}</style>
<h1>Landscape-signal tiers, illustrated ({summary['generation']} generation; arms present: {', '.join(summary['arms_present']) or 'none'}; {time.strftime('%F %H:%M')})</h1>
<p>Registration <code>v2/atom_landscape_evidence_synthesis_prereg.md</code>. Tiers are descriptive relative standings of separate evidence arms, not labels and not probabilities: L counts landscape-consistent arms (replicated geography, cross-source transfer, same-place repeatability, provider-level repeatability, not screen-fixed), K counts capture-consistent arms (screen-fixed, source-bound, bottom-row peak, capture caption terms). Caption terms are measured words, verbatim. Photographs: two rendered review examples per atom (strongest and hash-sampled, distinct places); the link opens every rendered example. Tier counts: {html.escape(json.dumps(summary['tiers']))}.</p>
<nav>{"".join(f'<a href="#{t.replace(" ", "-")}">{html.escape(t)}</a>' for t in ("landscape-consistent", "mixed", "capture-consistent", "weak or uncertain", "insufficient support"))}</nav>
{"".join(sections)}"""
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(doc)
    print("wrote", a.out, "atoms with photos:", len(imgs))


if __name__ == "__main__":
    main()
