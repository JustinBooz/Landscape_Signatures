#!/usr/bin/env python3
"""Re-check the expansion lane's `dropped_not_returned` ids against the live Mapillary
Graph API and write status/verified_dead.json for v2_reconcile's suspect-drop gate.

Background: pre-2026-07-16 the scraper's 429 handling could misfile throttle victims as
`dropped_not_returned` ("deleted since census"). The reconcile therefore refuses to attest
while any such drop is unverified. This script asks the API about each id:
  HTTP 200 with the id      -> ALIVE  = a real throttle victim (must be re-downloaded; loud exit)
  404 / "does not exist"    -> DEAD   = genuinely deleted since the census (legit permanent drop)
Writes {"verified_dead": [...], "alive": [...], "errors": [...]} — the reconcile subtracts
verified_dead from the suspect count. Exits non-zero if anything is alive or unresolvable.
"""
import glob
import json
import re
import sys
import time
import urllib.error
import urllib.request

import pandas as pd

REPO = "/home/jubooz/landscape_signatures"
EXP = f"{REPO}/v2_data/expansion_crops/mapillary_expansion"
STATUS = f"{EXP}/status"
OUT = f"{STATUS}/verified_dead.json"

tok_src = open(f"{REPO}/scripts/archive_ingestion/reconstruct_missing_shards.py").read()
TOKEN = re.search(r'MAPILLARY_TOKEN\s*=\s*"([^"]+)"', tok_src).group(1)


def check(iid: str):
    url = f"https://graph.mapillary.com/{iid}?access_token={TOKEN}&fields=id"
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                body = json.load(r)
            return "alive" if str(body.get("id")) == str(iid) else "dead"
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(2 ** attempt)
                continue
            # 400/404: Graph API answers "does not exist" for deleted/never-existed ids
            return "dead"
        except Exception:
            time.sleep(2 ** attempt)
    return "error"


def main():
    dfs = [pd.read_parquet(p) for p in sorted(glob.glob(f"{STATUS}/*.parquet"))]
    df = pd.concat(dfs, ignore_index=True)
    ids = sorted(df.loc[df["resolve"] == "dropped_not_returned", "image_id"].astype(str).unique())
    print(f"{len(ids)} dropped_not_returned ids to verify")
    dead, alive, errors = [], [], []
    for i, iid in enumerate(ids, 1):
        verdict = check(iid)
        {"dead": dead, "alive": alive, "error": errors}[verdict].append(iid)
        if i % 10 == 0 or i == len(ids):
            print(f"  {i}/{len(ids)}: dead={len(dead)} alive={len(alive)} err={len(errors)}")
        time.sleep(0.2)
    payload = {"verified_dead": dead, "alive": alive, "errors": errors,
               "checked_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(OUT, "w") as f:
        json.dump(payload, f, indent=1)
    print(f"wrote {OUT}")
    if alive:
        print(f"LOUD: {len(alive)} ids are ALIVE on the API — throttle victims, re-download "
              f"before attesting: {alive}")
        return 1
    if errors:
        print(f"LOUD: {len(errors)} ids unresolvable after retries: {errors}")
        return 1
    print("all verified genuinely dead — reconcile suspect gate will clear")
    return 0


if __name__ == "__main__":
    sys.exit(main())
