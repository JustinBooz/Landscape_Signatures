#!/usr/bin/env python
"""s30_refusal_retry — the amendment_2026_08_15_refusal_reroll pass: ONE
re-roll per refused frame at seed+1_000_000, appended with refusal_retry
markers (never overwriting). Assumes a healthy vLLM server for the model.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s30_refusal_readout import classify
from s30_serve_lane import _append_lock, _one_request
from vlm_ablation import (_caption_record, _decode_cfg, jsonl_append,
                         jsonl_read, latest_template_amendment, load_prereg,
                         stable_seed, utcnow)

R = "/home/jubooz/landscape_signatures"
C = f"{R}/v2_data/caption_campaign"
SEED_OFFSET = 1_000_000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--served-model", required=True)
    ap.add_argument("--port", type=int, required=True)
    a = ap.parse_args()
    cfg = load_prereg()
    decode = _decode_cfg(cfg, a.model)
    prompt_sha = latest_template_amendment(a.model)[1]["canonical_sha256"]
    out_path = f"{C}/captions/arm-empty_{a.model}.jsonl"
    recs = [r for r in jsonl_read(out_path) if r.get("type") == "caption"]
    retried = {r["image_uid"] for r in recs if r.get("refusal_retry")}
    refused = [r["image_uid"] for r in recs
               if classify(r.get("text")) == "refusal_prose"
               and not r.get("refusal_retry") and r["image_uid"] not in retried]
    url = f"http://127.0.0.1:{a.port}/v1/chat/completions"
    print(f"{len(refused)} refused frames to re-roll", flush=True)
    n_ok = n_still = n_err = 0
    for uid in refused:
        jpg = f"{C}/images/{uid}.jpg"
        try:
            base_seed = stable_seed("empty", a.model, uid)
            import s30_serve_lane as SL
            orig = SL.stable_seed
            SL.stable_seed = lambda *p, _b=base_seed: _b + SEED_OFFSET
            try:
                raw, post, seed, dt = _one_request(
                    url, a.served_model, a.model, cfg, decode, uid, jpg)
            finally:
                SL.stable_seed = orig
            rec = _caption_record(cfg, "empty", a.model, "main", uid, "",
                                  prompt_sha, decode, seed, raw, post, dt,
                                  meta_extra={"refusal_retry": True,
                                              "engine": "vllm-0.27.1"})
            with _append_lock:
                jsonl_append(out_path, rec)
            if classify(post) == "refusal_prose":
                n_still += 1
            else:
                n_ok += 1
        except Exception as e:
            n_err += 1
            with _append_lock:
                jsonl_append(out_path, {
                    "type": "error", "image_uid": uid, "channel": "main",
                    "error": f"retry:{str(e)[:200]}", "utc": utcnow()})
    print(f"re-rolled: {n_ok} recovered, {n_still} still refusing, "
          f"{n_err} errors", flush=True)


if __name__ == "__main__":
    main()
