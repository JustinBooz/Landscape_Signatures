#!/usr/bin/env python
"""legc_corpus_extract — one-time corpus term-extraction cache: EVERY campaign
caption through the CERTIFIED A5 extractor (marker-gated), cached to parquet
for all downstream language consumers (axis pole concepts, §18 zone profiles,
SAE name-prep). Consumers of the cache never re-run spaCy.

Retry-record supersession honored: the LAST record per (image_uid, model)
wins (refusal re-rolls are appended, never overwrite — criteria yaml)."""
import json
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import legc_caption_concept as CC  # noqa: E402

# 2026-09-06: store-aware — CAPTION_STORE points a targeted pass at its own
# captions/ and cache; absent arm files are skipped (logged), never fatal.
STORE = os.environ.get("CAPTION_STORE", "/home/jubooz/landscape_signatures/v2_data/caption_campaign")
CAPTION_DIR = os.path.join(STORE, "captions")
OUT = os.path.join(STORE, "caption_terms_cache.parquet")


def log(m):
    print(f"[corpus-extract] {m}", flush=True)


def main():
    if not CC.marker_valid():
        log("REFUSED: caption-concept battery marker invalid — run battery")
        return 1
    rows = []
    for fam in CC.FAMILIES:
        path = os.path.join(CAPTION_DIR, f"arm-empty_{fam}.jsonl")
        if not os.path.exists(path):
            log(f"{fam}: no arm file in {CAPTION_DIR} — skipped")
            continue
        last = {}
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                if r.get("type") != "caption":
                    continue
                last[r["image_uid"]] = r.get("text", "")
        log(f"{fam}: {len(last):,} captions (retry-superseded)")
        # language routing, then batched nlp.pipe per language
        by_lang = defaultdict(list)
        for uid, t in last.items():
            if len(t) < 3:
                continue
            lang = CC.route_lang(t[:400])
            by_lang[lang].append((uid, t[:2000]))
        for lang, items in by_lang.items():
            nlp = CC._nlp(lang)
            texts = [t for _, t in items]
            for (uid, _), doc in zip(items, nlp.pipe(
                    texts, batch_size=64, n_process=6)):
                terms = CC.terms_from_doc(doc)
                rows.append({"image_uid": uid, "model": fam, "lang": lang,
                             "terms": sorted(terms)})
            log(f"{fam}/{lang}: {len(items):,} extracted")
    df = pd.DataFrame(rows)
    df.to_parquet(OUT + ".tmp", index=False)
    os.replace(OUT + ".tmp", OUT)
    meta = {"n_rows": len(df), "extractor_sha1": json.load(
        open(CC.MARKER))["module_sha1"], "config": CC.CONFIG}
    with open(OUT.replace(".parquet", ".provenance.json"), "w") as f:
        json.dump(meta, f, indent=1)
    log(f"wrote {OUT}: {len(df):,} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
