#!/usr/bin/env python
"""s30_refusal_readout — the registered per-(zone, model) refusal-gate readout
for the caption campaign (caption_allocation_criteria.yaml: refusal rates per
zone; a zone-model cell exceeding the 1% bar is quarantined, never silently
included). Ø-arm refusal = degenerate output (registered _degenerate_output
semantics) OR refusal-prose OR the literal UNREADABLE hatch.
Outputs: refusal_readout.json (+ per-cell quarantine list) + stdout summary.
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vlm_ablation import _degenerate_output, jsonl_read, utcnow

import pandas as pd

R = "/home/jubooz/landscape_signatures"
C = f"{R}/v2_data/caption_campaign"
BAR = 0.01
REFUSAL_RE = re.compile(
    r"\b(i can'?t|i cannot|i'?m unable|unable to (see|view|describe|identify)"
    r"|i'?m sorry|cannot assist|can'?t assist|not able to (see|view)"
    r"|no image (is )?(provided|visible|attached))\b", re.I)


def classify(text):
    """TRUE refusal = refusal-pattern AND no substantial description. A long
    caption that ALSO carries a disclaimer sentence ("I cannot provide a
    specific location...") is measured as `disclaimer`, never quarantined —
    2026-08-15 sample read of 6 flagged gemma4 cases: all were full scene
    descriptions + appended geolocation/safety disclaimers (the Molmo
    false-refusal lesson applied: read the flagged cases before gating)."""
    if text is None or _degenerate_output(text):
        return "degenerate"
    if "UNREADABLE" in text[:80]:
        return "unreadable"
    if REFUSAL_RE.search(text[:250]):
        return ("refusal_prose" if len(text.split()) < 30 else "disclaimer")
    return "ok"


def main():
    frames = pd.read_parquet(f"{C}/frames.parquet")
    zone = dict(zip(frames.image_uid.astype(str), frames.zone_k193))
    out = {"bar": BAR, "utc": utcnow(), "models": {}, "quarantine": []}
    for m in ("gemma4", "qwen35", "molmo2", "gemma4_26b"):
        recs = [r for r in jsonl_read(f"{C}/captions/arm-empty_{m}.jsonl")
                if r.get("type") == "caption"]
        # amendment_2026_08_15_refusal_reroll: one record per frame, the
        # refusal_retry record superseding the original where present.
        by_uid = {}
        for r in recs:
            u = str(r["image_uid"])
            if u not in by_uid or r.get("refusal_retry"):
                by_uid[u] = r
        recs = list(by_uid.values())
        df = pd.DataFrame({
            "uid": [str(r["image_uid"]) for r in recs],
            "cls": [classify(r.get("text")) for r in recs]})
        df["zone"] = df.uid.map(zone)
        df = df.dropna(subset=["zone"])
        overall = df.cls.value_counts().to_dict()
        per_zone = (df.assign(bad=~df.cls.isin(["ok", "disclaimer"]))
                    .groupby("zone")["bad"].agg(["sum", "count"]))
        per_zone["rate"] = per_zone["sum"] / per_zone["count"]
        hot = per_zone[per_zone.rate > BAR]
        out["models"][m] = {
            "n": len(df), "overall": overall,
            "overall_rate": round(
                float((~df.cls.isin(["ok", "disclaimer"])).mean()), 5),
            "disclaimer_rate": round(
                float((df.cls == "disclaimer").mean()), 5),
            "n_zones_over_bar": int(len(hot)),
            "worst": [
                {"zone": int(z), "rate": round(float(r.rate), 4),
                 "n_bad": int(r["sum"]), "n": int(r["count"])}
                for z, r in hot.sort_values("rate", ascending=False)
                .head(10).iterrows()],
        }
        for z, r in hot.iterrows():
            out["quarantine"].append({"model": m, "zone": int(z),
                                      "rate": round(float(r.rate), 4),
                                      "n_bad": int(r["sum"]),
                                      "n": int(r["count"])})
    with open(f"{C}/refusal_readout.json", "w") as f:
        json.dump(out, f, indent=1)
    for m, s in out["models"].items():
        print(f"{m}: n={s['n']} overall_bad={s['overall_rate']:.3%} "
              f"zones_over_1%={s['n_zones_over_bar']} breakdown={s['overall']}")
    print(f"quarantine cells: {len(out['quarantine'])}")


if __name__ == "__main__":
    main()
