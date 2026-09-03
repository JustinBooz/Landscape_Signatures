#!/usr/bin/env python
"""Merge WS3d causal-ablation verdicts into pole_terms.json (+ preview appendix).

One-off (2026-07-08, task: wire WS3d verdicts into the name deliverables).
Reads  graph_pipeline/outputs/ws3d/ws3d_causal.json
Writes graph_pipeline/outputs/vlm_characterization/pole_terms.json  (in place:
       adds meta["ws3d"], per-part "causal" rollup, per-concept causal_* fields)
       and appends a "WS3d causal validation" section to pole_terms_preview.md
       (idempotent: skips if the section header is already present).

Matching: ws3d arm2 concepts carry (part, concept_idx=index into the top-5 by
weight, label). Primary match = label within the part's concepts; fallback =
weight-rank index. Parts without a ws3d entry (aa/communities/skipped poles)
are untouched.
"""
import json
import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WS3D = os.path.join(ROOT, "graph_pipeline/outputs/ws3d/ws3d_causal.json")
PT = os.path.join(ROOT, "graph_pipeline/outputs/vlm_characterization/pole_terms.json")
PREV = os.path.join(ROOT, "graph_pipeline/outputs/vlm_characterization/pole_terms_preview.md")
HDR = "## WS3d causal validation"

ws = json.load(open(WS3D))
pt = json.load(open(PT))

arm2 = {}
for bat, parts in ws["arm2"].items():
    for pid, p in parts.items():
        arm2[pid] = (bat, p)

merged, concept_hits = 0, 0
verdicts = Counter()
for pid, (bat, p) in arm2.items():
    part = pt["parts"].get(pid)
    if part is None:
        continue
    rollup = dict(part_verdict=p["part_verdict"], n_planned=p["n_concepts_planned"],
                  n_localizable=p["n_localizable"], n_tested=p["n_tested"],
                  n_confirmed=p["n_confirmed"],
                  confirmed=[c["label"] for c in p["concepts"]
                             if c["verdict"] == "CAUSAL_CONFIRMED"])
    part["causal"] = rollup
    merged += 1
    by_label = {c["label"]: c for c in p["concepts"]}
    ranked = sorted(part.get("concepts", []), key=lambda c: -c.get("weight", 0))
    for c in p["concepts"]:
        verdicts[c["verdict"]] += 1
        tgt = None
        for pc in part.get("concepts", []):
            if pc.get("label") == c["label"]:
                tgt = pc
                break
        if tgt is None and c["concept_idx"] < len(ranked):
            tgt = ranked[c["concept_idx"]]
        if tgt is None:
            continue
        tgt["causal_verdict"] = c["verdict"]
        if c["verdict"] in ("CAUSAL_CONFIRMED", "NOT_CONFIRMED"):
            tgt["causal_effect_sigma"] = c["effect"]
            tgt["causal_q"] = c["q"]
            tgt["causal_n"] = c["n"]
            tgt["causal_specificity"] = c["specificity"]
        concept_hits += 1

pt.setdefault("meta", {})
pt["ws3d"] = dict(
    date=ws["meta"]["date"], source="graph_pipeline/outputs/ws3d/ws3d_causal.json",
    parts_annotated=merged, concept_verdicts=dict(verdicts),
    arm1_axes_confirmed=sum(1 for e in ws["arm1"]["per_axis"]
                            if e["verdict"] == "SALIENCY_CONFIRMED"),
    operator=ws["meta"]["operator"]["primary"],
)
json.dump(pt, open(PT, "w"), indent=1)
print(f"pole_terms.json: {merged} parts annotated, {concept_hits} concept matches, "
      f"verdicts {dict(verdicts)}")

prev = open(PREV).read()
if HDR in prev:
    print("preview already has the WS3d section — skipped")
    sys.exit(0)
lines = [
    "", "---", "", f"{HDR} ({ws['meta']['date'][:10]})", "",
    "Ablation gate on the pole concepts (SAM3-localized mask vs matched-area random-",
    "translated control, pre-registered ImageNet-mean fill, Wilcoxon + one BH family;",
    "`graph_pipeline/outputs/ws3d/ws3d_report.md` for the full tables).",
    "A concept is **CAUSAL_CONFIRMED** when masking it moves the pole's axis score toward",
    "the opposite pole significantly more than the control (q<=0.05, effect >= 0.05 sigma).",
    "`NOT_LOCALIZABLE` = the detector finds no maskable region (global-form terms — outside",
    "this gate by design); `NOT_PROBED` = beyond the top-3 localizable concepts.", "",
]
for bat, title in (("mcca", "MCCA axis poles"), ("ica", "ICA poles")):
    sup = {pid: p for pid, (b, p) in arm2.items() if b == bat and p["n_confirmed"] > 0}
    lines.append(f"**{title}** — {len(sup)}/{len(ws['arm2'][bat])} poles with >=1 causally "
                 f"confirmed concept:")
    lines.append("")
    for pid in sorted(sup):
        p = sup[pid]
        cs = [f"{c['label']} ({c['effect']:.2f}σ)" for c in p["concepts"]
              if c["verdict"] == "CAUSAL_CONFIRMED"]
        lines.append(f"- `{pid}`: " + ", ".join(cs))
    lines.append("")
open(PREV, "a").write("\n".join(lines) + "\n")
print(f"preview appendix written ({sum(1 for pid,(b,p) in arm2.items() if p['n_confirmed']>0)} supported poles listed)")
