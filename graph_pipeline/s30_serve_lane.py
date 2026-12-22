#!/usr/bin/env python
"""s30_serve_lane — campaign caption lane over a vLLM bf16 server (engine
throughput upgrade, user-directed 2026-08-14). Same pinned weights/revisions,
same registered decode configs, same Ø elicitation, same record schema — every
schema/seed/postprocess helper is IMPORTED from vlm_ablation so only the
generation transport changes. Per-request `seed` preserves the per-UID
reproducibility semantics that in-client batching cannot (sampled decodes).

Engine-build gate (registered: prompt_ablation yaml, qwen35.known_risks —
probe batch mandatory PER ENGINE BUILD): `--probe` regenerates 32 frames the
transformers lane already captioned and checks non-empty / think-free /
length-distribution parity. Full generation REFUSES without a PASS probe
artifact for (model, engine version).
"""
import argparse
import base64
import concurrent.futures as cf
import io
import json
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vlm_ablation import (MAX_NEW_TOKENS, _caption_record, _decode_cfg,
                          arm_key, jsonl_append, jsonl_read,
                          latest_template_amendment, load_prereg, stable_seed,
                          utcnow)
import caption_archetypes as CA

import pandas as pd
import requests
from PIL import Image

R = "/home/jubooz/landscape_signatures"
MAINC = f"{R}/v2_data/caption_campaign"
# 2026-09-06: store-aware. CAPTION_STORE selects the frame list / images /
# captions (a targeted pass lives in its own store); the engine-build probe is
# per (model, engine) and always read from / written to the MAIN store, whose
# serial captions it compares against.
C = os.environ.get("CAPTION_STORE", MAINC)
PROBE_N = 32
_append_lock = threading.Lock()


def log(m):
    print(f"[serve-lane] {m}", flush=True)


def _decode_to_request(decode, seed):
    """Registered decode config -> vLLM OpenAI request params."""
    if not decode.get("do_sample"):
        return {"temperature": 0.0}
    out = {"seed": int(seed)}
    if "temperature" in decode:
        out["temperature"] = decode["temperature"]
    if "top_p" in decode:
        out["top_p"] = decode["top_p"]
    if "top_k" in decode:
        out["top_k"] = decode["top_k"]  # vLLM accepts top_k natively
    return out


# 2026-09-27 (release registration v2/release_20260927_registration.md §1): SERVE_LANE_PREPROCESS=whole sends a
# prepared view's bytes unchanged, so a retained-only rectangle is captioned whole; the default keeps the
# campaign's centre-crop geometry. Every record carries its preprocess value (absent = center518).
PREPROCESS = os.environ.get("SERVE_LANE_PREPROCESS", "center518")
assert PREPROCESS in ("center518", "whole"), PREPROCESS


def _image_b64(jpg_path):
    """SAME pixels as the serial path: center_crop_518 before the model (or the prepared bytes unchanged)."""
    if PREPROCESS == "whole":
        with open(jpg_path, "rb") as fh:
            return base64.b64encode(fh.read()).decode()
    pil = Image.open(jpg_path).convert("RGB")
    pil = CA.center_crop_518(pil)
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=95)
    return base64.b64encode(buf.getvalue()).decode()


def _postprocess(cfg, yaml_model, txt):
    post = cfg["models"][yaml_model].get("postprocess", "")
    if "strip" in str(post):
        txt = CA._strip_thought_tags(txt)
    return txt


def _one_request(url, served_model, yaml_model, cfg, decode, uid, jpg,
                 timeout=300):
    b64 = _image_b64(jpg)
    seed = stable_seed("empty", yaml_model, uid)
    body = {
        "model": served_model,
        "messages": [{"role": "user", "content": [
            {"type": "image_url",
             "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}]}],
        "max_tokens": MAX_NEW_TOKENS,
        **_decode_to_request(decode, seed),
    }
    if yaml_model == "qwen35":
        body["chat_template_kwargs"] = {"enable_thinking": False}
    t0 = time.time()
    resp = requests.post(url, json=body, timeout=timeout)
    resp.raise_for_status()
    raw = resp.json()["choices"][0]["message"]["content"] or ""
    return raw, _postprocess(cfg, yaml_model, raw), seed, time.time() - t0


def _engine_version(port):
    try:
        return "vllm-" + requests.get(
            f"http://127.0.0.1:{port}/version", timeout=10).json()["version"]
    except Exception:
        return "vllm-unknown"


def probe_path(model, engine):
    return f"{MAINC}/probes/engine_probe_{model}_{engine}.json"


def cmd_probe(a, cfg, url, engine):
    """Engine-build gate: regenerate PROBE_N already-captioned frames, compare."""
    decode = _decode_cfg(cfg, a.model)
    out_path = f"{MAINC}/captions/arm-empty_{a.model}.jsonl"
    serial = [r for r in jsonl_read(out_path)
              if r.get("type") == "caption" and r.get("text")
              and "engine" not in r]
    if len(serial) < PROBE_N:
        raise SystemExit(f"probe needs {PROBE_N} serial captions, "
                         f"found {len(serial)}")
    import random
    random.seed(20260814)
    picks = random.sample(serial, PROBE_N)
    jdir = f"{MAINC}/images"   # serial captions live in the main store
    pairs, fails = [], []
    for r in picks:
        uid = r["image_uid"]
        jpg = f"{jdir}/{uid}.jpg"
        if not os.path.exists(jpg):
            continue
        try:
            raw, post, seed, dt = _one_request(
                url, a.served_model, a.model, cfg, decode, uid, jpg)
            pairs.append({"uid": uid, "serial_words": len(r["text"].split()),
                          "vllm_words": len(post.split()),
                          "vllm_dt": round(dt, 2),
                          "empty": len(post.strip()) < 10,
                          "think_leak": ("<think" in post.lower()
                                         or "thought" in post[:60].lower())})
        except Exception as e:
            fails.append({"uid": uid, "error": str(e)[:200]})
    n = len(pairs)
    n_empty = sum(p["empty"] for p in pairs)
    n_leak = sum(p["think_leak"] for p in pairs)
    med = lambda xs: sorted(xs)[len(xs) // 2] if xs else 0
    med_serial = med([p["serial_words"] for p in pairs])
    med_vllm = med([p["vllm_words"] for p in pairs])
    ratio = (med_vllm / med_serial) if med_serial else 0
    med_dt = med([p["vllm_dt"] for p in pairs])
    verdict = ("PASS" if n >= PROBE_N - 2 and n_empty == 0 and n_leak == 0
               and 0.5 <= ratio <= 2.0 and not fails else "FAIL")
    rep = {"model": a.model, "engine": engine, "verdict": verdict,
           "n": n, "n_empty": n_empty, "n_think_leak": n_leak,
           "median_words_serial": med_serial, "median_words_vllm": med_vllm,
           "length_ratio": round(ratio, 3), "median_seconds": med_dt,
           "request_failures": fails, "pairs": pairs[:6], "utc": utcnow()}
    os.makedirs(f"{MAINC}/probes", exist_ok=True)
    with open(probe_path(a.model, engine), "w") as f:
        json.dump(rep, f, indent=1)
    log(f"PROBE {verdict}: n={n} empty={n_empty} leak={n_leak} "
        f"len_ratio={ratio:.2f} med_dt={med_dt:.2f}s")
    return verdict


def cmd_generate(a, cfg, url, engine):
    pp = probe_path(a.model, engine)
    if not os.path.exists(pp) or json.load(open(pp)).get("verdict") != "PASS":
        raise SystemExit(f"no PASS probe artifact for ({a.model}, {engine}) "
                         f"— run --probe first (registered engine-build gate)")
    decode = _decode_cfg(cfg, a.model)
    arm_key(cfg, "empty")
    prompt_sha = latest_template_amendment(a.model)[1]["canonical_sha256"]
    frames = pd.read_parquet(f"{C}/frames.parquet")
    out_path = f"{C}/captions/arm-empty_{a.model}.jsonl"
    done_path = out_path.replace(".jsonl", ".DONE.json")
    if os.path.exists(done_path):
        log("already DONE"); return
    existing = jsonl_read(out_path)
    done = {r["image_uid"] for r in existing if r.get("type") == "caption"}
    # 2026-09-21 (user: finish the caption backfill as fast as possible; a second lane of the same family may run on the
    # other card): before every 64-uid chunk the lane re-reads the records appended since its last read and skips uids
    # another lane has captioned meanwhile. Per-uid seeds make a rare double caption identical; readers keep the last.
    seen_off = os.path.getsize(out_path) if os.path.exists(out_path) else 0
    if not any(r.get("type") == "engine_change" and r.get("engine") == engine
               for r in existing):
        jsonl_append(out_path, {"type": "engine_change", "engine": engine,
                                "probe": pp, "concurrency": a.concurrency,
                                "utc": utcnow()})
    todo = frames[~frames.image_uid.astype(str).isin(done)]
    if a.limit:
        todo = todo.head(a.limit)
    log(f"{len(frames)} frames, {len(done)} done, {len(todo)} to caption "
        f"(K={a.concurrency})")
    jdir = f"{C}/images"
    t0, n = time.time(), 0

    def work(uid):
        jpg = f"{jdir}/{uid}.jpg"
        if not os.path.exists(jpg):
            return {"type": "error", "image_uid": uid, "channel": "main",
                    "error": "image missing", "utc": utcnow()}
        try:
            raw, post, seed, dt = _one_request(
                url, a.served_model, a.model, cfg, decode, uid, jpg)
            return _caption_record(cfg, "empty", a.model, "main", uid, "",
                                   prompt_sha, decode, seed, raw, post, dt,
                                   meta_extra={"engine": engine, "preprocess": PREPROCESS})
        except Exception as e:
            return {"type": "error", "image_uid": uid, "channel": "main",
                    "error": str(e)[:300], "utc": utcnow()}

    uids = [str(r.image_uid) for r in todo.itertuples()]
    if a.reverse:                                  # a second lane works from the other end of the same list
        uids = uids[::-1]
    skipped = 0
    # Chunked submission + circuit breaker (2026-08-14: a mid-run server death
    # previously let ex.map() burn the whole todo list into ~100/s connection
    # errors — map() enqueues EVERY future up front and cannot stop early).
    ABORT_AFTER = 20
    consec_conn_fail = 0
    with cf.ThreadPoolExecutor(max_workers=a.concurrency) as ex:
        for i in range(0, len(uids), 64):
            new, seen_off = _new_caption_uids(out_path, seen_off)
            done |= new
            chunk = [u for u in uids[i:i + 64] if u not in done]
            skipped += min(64, len(uids) - i) - len(chunk)
            if not chunk:
                continue
            for rec in ex.map(work, chunk):
                with _append_lock:
                    jsonl_append(out_path, rec)
                n += 1
                if (rec.get("type") == "error"
                        and "connection" in rec.get("error", "").lower()
                        or "HTTPConnectionPool" in rec.get("error", "")):
                    consec_conn_fail += 1
                else:
                    consec_conn_fail = 0
                if n % 200 == 0:
                    rate = n / max(time.time() - t0, 1)
                    log(f"{n}/{len(uids)} ({rate:.2f}/s, "
                        f"ETA {((len(uids) - n - skipped) / max(rate, 1e-9)) / 3600:.1f} h"
                        f"{f'; {skipped} done by another lane' if skipped else ''})")
            if consec_conn_fail >= ABORT_AFTER:
                log(f"ABORT: {consec_conn_fail} consecutive connection "
                    f"failures — server presumed dead; exiting for driver retry")
                raise SystemExit(3)
    if not a.limit:
        jsonl_append(out_path, {"type": "footer", "completed": True,
                                "utc": utcnow()})
        with open(done_path, "w") as f:
            json.dump({"model": a.model, "engine": engine,
                       "n_captions": len([r for r in jsonl_read(out_path)
                                          if r.get("type") == "caption"])}, f)
        log("lane complete")


def _new_caption_uids(path, off):
    """uids of caption records appended to `path` after byte offset `off` (complete lines only) -> (set, new offset)."""
    out = set()
    if not os.path.exists(path) or os.path.getsize(path) <= off:
        return out, off
    with open(path, "rb") as f:
        f.seek(off)
        buf = f.read()
    end = buf.rfind(b"\n") + 1                     # a line still being written is left for the next read
    for line in buf[:end].splitlines():
        if b'"caption"' not in line:
            continue
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("type") == "caption":
            out.add(r["image_uid"])
    return out, off + end


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    choices=["gemma4", "qwen35", "molmo2", "gemma4_26b"])
    ap.add_argument("--served-model", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--reverse", action="store_true",
                    help="process the to-do list from the end (a second lane of the same family on another card)")
    a = ap.parse_args()
    cfg = load_prereg()
    url = f"http://127.0.0.1:{a.port}/v1/chat/completions"
    engine = _engine_version(a.port)
    if a.probe:
        cmd_probe(a, cfg, url, engine)
    else:
        cmd_generate(a, cfg, url, engine)


if __name__ == "__main__":
    main()
