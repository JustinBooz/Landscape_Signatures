#!/usr/bin/env python
"""s38d_fd_name_sheet: the FD-76 triangulated name sheet with channel A refreshed on every
frame-level caption store (user 2026-09-21 ~20:30, "rebuild with caption refresh assuming it is
done"; channels as registered in `v2/environment_axes_prereg.md` Amendment 3, 2026-09-05).
Names are the top-5 measured terms per pole, verbatim; nothing is removed; no prompts anywhere.

Channels per FD axis pole:
  A  caption terms enriched in the pole frames: the s38 channel-A statistic (s37 Fightin'-Words z,
     5 km block-shuffle maxT null) run by the PINNED s38/s37 functions on a refreshed frame x term
     presence (all frame-level caption stores, the fixed 13,460-term vocabulary);
  B  DINO.txt region-token terms of the pole frames (FD/channel_b, caption-independent, as on disk);
  C  direction terms of the matched FDt axis (FDt/direction_terms.json, joined by term string;
     FDt axis matched to the FD axis by the correlation of their 7B scores over the shared rows).
Model-matched sensitivity arm (next to the registered A, never replacing it): the same frames and
poles with only the caption families every store has (gemma4, molmo2), before (the original 125,936
frames) and after (the refreshed pool), so a change of the caption-model mix is not read as content.
Nothing in s37/s38/s38b/s38c is modified; outputs go to env_axes/FD/capref/ only.

Subcommands (all CPU):
  battery    synthetic, deterministic checks; writes the marker every real subcommand requires
  status     one line: this battery marker, the s38 marker, changed peer pins (the waiter's drift check)
  presence   --pool {all,current-selection} (required): the refreshed presence over the explicit
             frame-level store list (region_crops excluded) + the two model-matched presences
  certify    wrapper identity arm: on the ORIGINAL presence the wrapper must reproduce
             FD/channel_a_full.npz (z, p) and FD/pole_terms.json exactly
  channel-a  --arm {primary,mm-previous,mm-refreshed}: channel A for FD (per-axis checkpoints, resumable)
  match      FD-76 <-> FDt-67 axis correlation over the shared 1,000,000 anchor rows (streamed)
  sheet      the triangulated sheet (parquet + md) and a copy of the md under v2/review_2026-09-21/
channel-a --dense densifies P as s38 does: it needs about 2.2 x rows x 13,460 x 4 B + 8 GB available
(about 90 GB at 800k rows) and is refused below that; run it only as `_gated_run.sh 90 ...`. The
waiter never uses it.
Store precedence (mirrors s37 cmd_vocab, DECISIONS 2026-09-11): main, regional_atoms, fd_lineages,
fd_atoms; a frame (image_uid) keeps ALL its captions from the FIRST store that holds it and is
ignored in later stores; a frame's row is the union of its terms over that store's caption models.
"""
import argparse
import hashlib
import inspect
import json
import os
import re
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "interrogation"))
import s37_region_terms as S37          # noqa: E402  (channel_a_one / fw_matrix / block_null_max / o_audit, OUT)
import s38_environment_axes as S38      # noqa: E402  (pole_terms_channel_a, scores_of, blocks5, capture list, frames)
import s38b_channel_b as S38B           # noqa: E402  (STOP, word_overlap, vocab_sha1)
import s38c_direction_naming as S38C    # noqa: E402  (the word rule of the triangulation lives in cmd_direction)
import s32_axis_discovery as S32        # noqa: E402  (block permutation used inside the pinned null)

PT = S37.PT
ANCHOR = S38.ANCHOR
FRAME, FRAME_C = "FD", "FDt"
VOCAB_SHA1 = "42d4ae94d68d6687b59e85cac90c4a0816f65701"      # the fixed vocabulary (13,460 terms, 2026-09-11)
S37_OUT_EXPECTED = os.path.join(HERE, "outputs_v2_vitl", "region_terms")
CC = os.path.join(R, "v2_data", "caption_campaign")
# explicit allow-list, in precedence order (first store wins for the whole frame)
STORES = (("main", CC),
          ("regional_atoms", os.path.join(CC, "targeted", "regional_atoms")),
          ("fd_lineages", os.path.join(CC, "targeted", "fd_lineages")),
          ("fd_atoms", os.path.join(CC, "targeted", "fd_atoms")))
STORE_NAMES = tuple(n for n, _ in STORES)
EXCLUDED = {"region_crops": "crop-level square-crop captions: image_uid is a crop ('r<row>'), not a frame"}
# caption families each store must have COMPLETE (a DONE.json no newer than the cache)
REQUIRED_FAMILIES = {"main": ("gemma4", "gemma4_26b", "molmo2", "qwen35"), "regional_atoms": ("gemma4", "molmo2"),
                     "fd_lineages": ("gemma4", "molmo2"), "fd_atoms": ("gemma4", "molmo2")}
# the term extractors the fixed vocabulary was built from (main 2026-08; the targeted stores)
ALLOWED_EXTRACTORS = {"e143b2aed0350f6d0379988961fa7db4b3ee9a2e": "main store (2026-08)",
                      "fb4905d75d1c2f144a7ea7b862b520e88065c405": "targeted stores (legc_caption_concept.py)"}
MM_MODELS = ("gemma4", "molmo2")             # the caption families every store has (model-matched arm)
MAIN_ONLY_MODELS = ("gemma4_26b", "qwen35")  # families only the main store has
ALL_MODELS = ("gemma4", "gemma4_26b", "molmo2", "qwen35")
POOLS = ("all", "current-selection")
ARMS = ("primary", "mm-previous", "mm-refreshed")
MM_DIR = "model_matched"
TOP_N = 5                   # names = top-5 measured terms per pole (user 2026-09-05)
DEPTHS_PRIMARY = {"A": TOP_N, "B": TOP_N, "C": TOP_N}          # Amendment 3 §5 + the top-5 rule
DEPTHS_S38C = {"A": 10, "B": 5, "C": 20}                       # s38c cmd_direction's list depths (comparison only)
CH_LABEL = {"A": "captions", "B": "regions", "C": "direction"}
MATCH_BAR = S38.COS_BAR     # 0.8: an FD axis whose FDt partner correlates below this is 'unmatched'
LANE_QUIET_S = 900          # a caption jsonl written in the last 15 min = a lane is still writing
MIN_MAP_RATE = 0.99         # a store whose uids do not map to the 7B manifest is not frame-level
SCORE_ONE_BATCH_MAX = 200_000
SCORE_CHUNK = 50_000
MATCH_CHUNK = 50_000
MAX_ROWS_DEFAULT = 1_500_000
DENSE_FACTOR, DENSE_SLACK = 2.2, 8e9
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
BSEED = 20260921
BATTERY_DIR = os.path.join(HERE, "outputs_synthetic", "fd_name_sheet_battery")
MARKER = os.path.join(BATTERY_DIR, "FD_NAME_SHEET_CERTIFIED.marker")
REVIEW_MD = os.path.join(R, "v2", "review_2026-09-21", "fd76_name_sheet.md")
SERVE_SCRIPT = os.path.join(R, "scripts", "one_off", "_serve_vllm.sh")
SERVE_LOGS = tuple(os.path.join(R, "v2_data", "logs", f) for f in
                   ("serve_{fam}_targeted.log", "serve_{fam}_server.log", "campaign_serve_{fam}.log"))
NULL_NOTE = ("sig, n_sig and env_share are not comparable across presence versions: the 5 km block-shuffle null only "
             "swaps blocks of equal size, so its strength depends on the pool (movable frame share {prev} in the "
             "original 125,936-frame pool, {now} here). Names use the top-5 by z only.")


class Refused(RuntimeError):
    pass


def log(m):
    print(f"[s38d {time.strftime('%H:%M:%S')}] {m}", flush=True)


def file_sha1(path, chunk=1 << 24):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def arr_sha1(a):
    return hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()


def uids_sha1(uids):
    return hashlib.sha1("\n".join(str(u) for u in uids).encode()).hexdigest()


def code_sha():
    return file_sha1(os.path.abspath(__file__))


def thread_env():
    return {k: os.environ.get(k) for k in THREAD_VARS}


def _src_sha(obj):
    return hashlib.sha1(inspect.getsource(obj).encode()).hexdigest()


def _mean(x):
    x = np.asarray(x)
    return float(x.mean()) if len(x) else None


def pins():
    """sha1 of the SOURCE of every peer function this module calls (s38's marker convention), plus
    the constants the statistic depends on. Any edit to one of them invalidates the marker."""
    funcs = {"S37.channel_a_one": S37.channel_a_one, "S37.fw_matrix": S37.fw_matrix,
             "S37.block_null_max": S37.block_null_max, "S37.o_audit": S37.o_audit, "S37.vocab_sha": S37.vocab_sha,
             "S32._blocks_index": S32._blocks_index, "S32._block_perm": S32._block_perm, "PT.fw_z": PT.fw_z,
             "S38.pole_terms_channel_a": S38.pole_terms_channel_a, "S38.scores_of": S38.scores_of,
             "S38.blocks5": S38.blocks5, "S38.capture_partition": S38.capture_partition,
             "S38._capture_list": S38._capture_list, "S38._load_frame": S38._load_frame,
             "S38.load_view": S38.load_view, "S38.axis_bar": S38.axis_bar,
             "S38B.word_overlap": S38B.word_overlap, "S38B.vocab_sha1": S38B.vocab_sha1,
             "S38C.cmd_direction": S38C.cmd_direction}
    out = {k: _src_sha(f) for k, f in funcs.items()}
    const = {"N_PERM_TERMS": S38.N_PERM_TERMS, "SEED": S38.SEED, "POLE_Q": S38.POLE_Q, "POLE_MIN": S38.POLE_MIN,
             "VOCAB_FLOOR": S37.VOCAB_FLOOR, "A0": PT.A0, "STOP": sorted(S38B.STOP), "COS_BAR": S38.COS_BAR,
             "ANCHOR": ANCHOR, "TERM_CACHES": [os.path.relpath(p, R) for p in S37.TERM_CACHES]}
    out["constants"] = hashlib.sha1(json.dumps(const, sort_keys=True).encode()).hexdigest()
    return out


def pins_changed(old, new):
    """Names of the pins that differ between a marker's pins and the current ones."""
    old, new = old or {}, new or {}
    return sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))


def marker_valid():
    if not os.path.exists(MARKER):
        return False
    mk = json.load(open(MARKER))
    return mk.get("verdict") == "PASS" and mk.get("code_sha") == code_sha() and mk.get("pins") == pins()


def marker_status():
    have = json.load(open(MARKER)) if os.path.exists(MARKER) else None
    return {"marker_exists": have is not None,
            "code_same": bool(have) and have.get("code_sha") == code_sha(),
            "changed_pins": pins_changed((have or {}).get("pins"), pins()) if have else [],
            "s38d_marker_valid": marker_valid(), "s38_marker_valid": bool(S38.marker_valid())}


def require_marker():
    if not marker_valid():
        raise Refused("battery marker missing or stale (this module or a pinned peer function changed); run `battery`")


def _atomic_json(obj, path, **kw):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, **kw)
    os.replace(tmp, path)


def _atomic_npz(path, compressed=True, **arrays):
    tmp = path[:-4] + ".tmp.npz"
    (np.savez_compressed if compressed else np.savez)(tmp, **arrays)
    os.replace(tmp, path)


def _read_json(path):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None


def out_dir():
    return os.path.join(S38.out_root(), FRAME, "capref")


def frame_path(frame, *parts):
    return os.path.join(S38.out_root(), frame, *parts)


def frame_K(frame, rep=None):
    """K exactly as S38._load_frame reads it (all axes down to the floor bar 0.5)."""
    rep = rep or json.load(open(frame_path(frame, "discovery_report.json")))
    return int(rep.get("K_curve", {}).get("0.5", rep["K"]))


# =============================================================================
# guards around pinned peer calls with latent writes, dense memory, identities
# =============================================================================
def guard_peer_writes(K, sd_path=None, capture_path=None):
    """S38._load_frame writes FD/score_sd_7b.npy when it holds fewer than K entries, and S38._capture_list
    writes env_axes/capture_terms_DRAFT.txt when the approved list is absent. Neither may write into the
    protected directories: refuse before either is called."""
    sd_path = sd_path or frame_path(FRAME, "score_sd_7b.npy")
    capture_path = capture_path or os.path.join(S38.out_root(), "capture_terms.txt")
    if not os.path.exists(sd_path):
        raise Refused(f"{sd_path} missing: S38._load_frame would write it")
    n_sd = len(np.load(sd_path, mmap_mode="r"))
    if n_sd < K:
        raise Refused(f"{sd_path} holds {n_sd} < K {K} entries: S38._load_frame would rewrite it")
    if not os.path.exists(capture_path):
        raise Refused(f"{capture_path} missing: S38._capture_list would write the DRAFT list")
    return {"score_sd_entries": int(n_sd), "capture_list": capture_path}


def mem_available_bytes():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    return 0


def dense_guard(n, V, avail=None):
    """The dense path holds P (n x V float32) and fw_matrix materialises P[~w] on every call."""
    need = DENSE_FACTOR * n * V * 4 + DENSE_SLACK
    avail = mem_available_bytes() if avail is None else avail
    if avail < need:
        raise Refused(f"--dense needs {need / 1e9:.0f} GB available, MemAvailable is {avail / 1e9:.0f} GB: run it only as "
                      f"`_gated_run.sh {int(np.ceil(need / 1e9))} <name> ... s38d_fd_name_sheet.py channel-a --dense`")
    return need


def check_k(K_a, K_b, K_fd, K_c, n_c_names, K_fdt, K_match_fd=None, K_match_fdt=None, K_mm=()):
    """Every input of the sheet must describe the same axes: FD (captions refreshed, model-matched arms,
    regions, discovery) and FDt (direction terms, discovery, match)."""
    bad = []
    fd = [K_a, K_b, K_fd] + list(K_mm) + ([K_match_fd] if K_match_fd is not None else [])
    if len(set(int(x) for x in fd)) != 1:
        bad.append(f"FD axis counts differ (captions {K_a}, regions {K_b}, discovery {K_fd}, model-matched {list(K_mm)}, "
                   f"match {K_match_fd})")
    fdt = [K_c, n_c_names, K_fdt] + ([K_match_fdt] if K_match_fdt is not None else [])
    if len(set(int(x) for x in fdt)) != 1:
        bad.append(f"FDt axis counts differ (direction {K_c}, direction names {n_c_names}, discovery {K_fdt}, match {K_match_fdt})")
    if bad:
        raise Refused("; ".join(bad))


def check_match_identity(have, now):
    if have != now:
        diff = sorted(k for k in set(have or {}) | set(now) if (have or {}).get(k) != now.get(k))
        raise Refused(f"fd_fdt_match.json was built from other FD/FDt axes or code ({diff}): rerun `match`")


# =============================================================================
# fixed vocabulary (audit F17: ordered-vocabulary derivatives carry vocab_sha1)
# =============================================================================
def load_fixed_vocab(vocab_path, meta_path, pinned=VOCAB_SHA1):
    """The measured vocabulary, verbatim and in its registered order. Refuses unless the sha1 of
    the ordered term list equals both the pinned sha and the sha recorded beside it."""
    import pandas as pd
    voc = pd.read_parquet(vocab_path)
    terms = voc.term.to_numpy()
    sha = S38B.vocab_sha1(terms)
    have = json.load(open(meta_path)).get("vocab_sha1") if os.path.exists(meta_path) else None
    if sha != have:
        raise Refused(f"vocabulary order changed: sha1 of {os.path.basename(vocab_path)} is {sha[:8]}, its meta records {str(have)[:8]}")
    if sha != pinned:
        raise Refused(f"vocabulary is {sha[:8]}, the name sheet is pinned to {pinned[:8]} (fixed vocabulary)")
    if "term_id" in voc and not np.array_equal(voc.term_id.to_numpy(), np.arange(len(voc))):
        raise Refused("vocabulary term_id is not 0..V-1 in file order")
    return terms, sha


def main_only_model_share(voc):
    """Per term: share of its vocabulary frame counts that come from the two main-store-only caption
    families (gemma4_26b + qwen35). Shown next to each term; never used to drop one."""
    cols = [f"n_{m}" for m in ALL_MODELS]
    if not all(c in voc for c in cols):
        return {}
    tot = voc[cols].to_numpy(np.float64).sum(1)
    mo = voc[[f"n_{m}" for m in MAIN_ONLY_MODELS]].to_numpy(np.float64).sum(1)
    sh = np.where(tot > 0, mo / np.maximum(tot, 1), np.nan)
    return {str(t): (None if not np.isfinite(s) else round(float(s), 3)) for t, s in zip(voc.term.to_numpy(), sh)}


def require_s37_out():
    if os.path.realpath(S37.OUT) != os.path.realpath(S37_OUT_EXPECTED):
        raise Refused(f"S37.OUT is {S37.OUT} (S37_ALLOW_PARTIAL set?); expected {S37_OUT_EXPECTED}")


# =============================================================================
# caption stores
# =============================================================================
def _caption_files(sdir):
    cap_dir = os.path.join(sdir, "captions")
    names = sorted(os.listdir(cap_dir)) if os.path.isdir(cap_dir) else []
    jsonl = {f[len("arm-empty_"):-len(".jsonl")]: os.path.join(cap_dir, f)
             for f in names if f.startswith("arm-empty_") and f.endswith(".jsonl")}
    done = {f[len("arm-empty_"):-len(".DONE.json")]: os.path.join(cap_dir, f)
            for f in names if f.startswith("arm-empty_") and f.endswith(".DONE.json")}
    return jsonl, done


def check_store(name, sdir, allow_stale=False, now=None, quiet_s=LANE_QUIET_S, required=None, allow_extractors=()):
    """A frame-level caption store ready to be read. Refuses: names outside the allow-list, the
    crop-level square-crop store (by name, by resolved path, or by a crop-level frames table), a
    missing cache, a provenance that does not describe the cache, a term extractor the fixed
    vocabulary was not built with (unless listed in `allow_extractors`, recorded); and unless
    allow_stale (recorded): a cache older than any caption jsonl or DONE.json, a caption jsonl
    written within `quiet_s`, a caption family with a jsonl but no non-empty DONE.json, a required
    family without one, and for a targeted store a missing or older TARGETED_CAPTIONS_DONE.marker."""
    import pyarrow.parquet as pq
    now = time.time() if now is None else now
    if name in EXCLUDED:
        raise Refused(f"store '{name}' excluded: {EXCLUDED[name]}")
    if name not in STORE_NAMES:
        raise Refused(f"store '{name}' is not in the frame-level allow-list {STORE_NAMES}")
    real = os.path.realpath(sdir)
    if any(part in EXCLUDED for part in real.split(os.sep)):
        raise Refused(f"store '{name}' resolves to {real}: {EXCLUDED['region_crops']}")
    fr = os.path.join(sdir, "frames.parquet")
    if os.path.exists(fr) and "frame_uid" in pq.ParquetFile(fr).schema_arrow.names:
        raise Refused(f"store '{name}' has a crop-level frames table (frame_uid column): not frame-level")
    cache = os.path.join(sdir, "caption_terms_cache.parquet")
    if not (os.path.exists(cache) and os.path.getsize(cache) > 0):
        raise Refused(f"store '{name}': caption_terms_cache.parquet missing")
    prov_p = cache.replace(".parquet", ".provenance.json")
    if not os.path.exists(prov_p):
        raise Refused(f"store '{name}': cache provenance missing")
    prov = json.load(open(prov_p))
    n_rows = pq.ParquetFile(cache).metadata.num_rows
    if int(prov.get("n_rows", -1)) != n_rows:
        raise Refused(f"store '{name}': provenance n_rows {prov.get('n_rows')} != cache rows {n_rows} (provenance of another build)")
    ext = prov.get("extractor_sha1")
    ext_override = None
    if ext not in ALLOWED_EXTRACTORS:
        if ext in set(allow_extractors or ()):
            ext_override = ext
        else:
            raise Refused(f"store '{name}': term extractor {str(ext)[:8]} is not one the fixed vocabulary was built with "
                          f"({', '.join(s[:8] for s in sorted(ALLOWED_EXTRACTORS))}); --allow-extractor {ext} overrides (recorded)")
    jsonl, done = _caption_files(sdir)
    required = REQUIRED_FAMILIES.get(name, ()) if required is None else tuple(required)
    c_m = os.path.getmtime(cache)
    newest = max([os.path.getmtime(p) for p in list(jsonl.values()) + list(done.values())], default=0.0)
    problems = []
    if newest > c_m:
        problems.append(f"cache ({time.strftime('%m-%d %H:%M', time.localtime(c_m))}) older than its newest caption file "
                        f"({time.strftime('%m-%d %H:%M', time.localtime(newest))}): stale")
    if jsonl and now - max(os.path.getmtime(p) for p in jsonl.values()) < quiet_s:
        problems.append(f"a caption jsonl was written in the last {quiet_s // 60} min: a lane is still writing")
    for fam in sorted(jsonl):
        if fam not in done or os.path.getsize(done[fam]) == 0:
            problems.append(f"caption family {fam} has a jsonl but no non-empty DONE.json (lane incomplete)")
    for fam in required:
        if fam not in done or os.path.getsize(done[fam]) == 0:
            problems.append(f"required caption family {fam} has no non-empty DONE.json")
    for fam, p in sorted(done.items()):
        if os.path.getmtime(p) > c_m:
            problems.append(f"DONE.json of {fam} is newer than the cache (the cache predates that family's completion)")
    mk = os.path.join(sdir, "TARGETED_CAPTIONS_DONE.marker")
    if name != "main" and not (os.path.exists(mk) and os.path.getmtime(mk) >= c_m):
        problems.append("TARGETED_CAPTIONS_DONE.marker missing or older than the cache")
    if problems and not allow_stale:
        raise Refused(f"store '{name}': " + "; ".join(problems) + " (use --allow-stale to override, recorded)")
    done_rec = {fam: {"sha1": file_sha1(p), "mtime": os.path.getmtime(p), "content": _read_json(p)}
                for fam, p in sorted(done.items())}
    return {"name": name, "dir": sdir, "realpath": real, "cache": cache, "cache_sha1": file_sha1(cache),
            "cache_mtime": c_m, "n_rows": int(n_rows), "extractor_sha1": ext, "extractor_override": ext_override,
            "newest_caption_file_mtime": newest, "marker_mtime": os.path.getmtime(mk) if os.path.exists(mk) else None,
            "families_jsonl": sorted(jsonl), "required_families": list(required), "done": done_rec,
            "stale_overridden": problems if problems else None,
            "frames": fr if os.path.exists(fr) else None}


def verify_caches_unchanged(infos):
    """The caches must be byte-identical to the ones check_store hashed (both build passes read them)."""
    changed = [i["name"] for i in infos if file_sha1(i["cache"]) != i["cache_sha1"]]
    if changed:
        raise Refused(f"caption cache(s) {changed} changed while the presence was built: nothing written, rerun `presence`")


_RX_INPUT_HASH = re.compile(rb'"prompt_sha256": "([0-9a-f]+)"')
_RX_DECODE = re.compile(rb'"decode": (\{[^{}]*\})')
_RX_SERVE_PIN = re.compile(r"^\s*([A-Za-z0-9_]+)\)\s+HF=(\S+?);\s+REV=([0-9a-f]{40});", re.M)
_RX_REV = re.compile(r"(?:rev=|revision=|'revision': ')([0-9a-f]{40})")


def scan_family_jsonl(path):
    """Header checkpoints (the main store writes a header record; the targeted lanes do not) and the
    distinct caption input hash / decoding settings over every caption record of one family."""
    headers, inputs, decodes, n = set(), {}, {}, 0
    with open(path, "rb") as f:
        for line in f:
            if line.startswith(b'{"type": "header"'):
                d = json.loads(line)
                headers.add((d.get("hf_id"), d.get("revision")))
            elif line.startswith(b'{"type": "caption"'):
                n += 1
                m = _RX_INPUT_HASH.search(line)
                k = m.group(1).decode() if m else "missing"
                inputs[k] = inputs.get(k, 0) + 1
                m = _RX_DECODE.search(line)
                k = m.group(1).decode() if m else "missing"
                decodes[k] = decodes.get(k, 0) + 1
    return {"n_caption_records": n, "headers": sorted([list(h) for h in headers]),
            "input_hash": inputs, "decode": decodes}


def caption_family_identity(store_dirs, families=MM_MODELS, serve_script=SERVE_SCRIPT, serve_logs=SERVE_LOGS):
    """Evidence that each family in `families` is the same checkpoint, caption input and decoding in
    every store: the revision pinned in the vLLM serve script, every revision the serve logs record,
    the header records of the stores that write one, and the distinct input hash / decode settings
    of all caption records. A missing log is recorded as unverified; any mismatch is a problem."""
    txt = open(serve_script).read() if os.path.exists(serve_script) else ""
    pinned = {m.group(1): (m.group(2), m.group(3)) for m in _RX_SERVE_PIN.finditer(txt)}
    out, problems = {"serve_script": serve_script, "families": {}}, []
    for fam in families:
        pin = pinned.get(fam)
        rec = {"serve_pin": list(pin) if pin else None, "logs": {}, "stores": {}}
        if pin is None:
            problems.append(f"{fam}: no pinned revision in {os.path.basename(serve_script)}")
        for fmt in serve_logs:
            lp = fmt.format(fam=fam)
            if not os.path.exists(lp):
                rec["logs"][os.path.basename(lp)] = None
                continue
            revs = sorted(set(_RX_REV.findall(open(lp, errors="replace").read())))
            rec["logs"][os.path.basename(lp)] = revs
            bad = [r for r in revs if pin is None or r != pin[1]]
            if bad:
                problems.append(f"{fam}: {os.path.basename(lp)} records other revisions {[b[:8] for b in bad]}")
        inputs, decodes = set(), set()
        for name, sdir in store_dirs:
            p = os.path.join(sdir, "captions", f"arm-empty_{fam}.jsonl")
            if not os.path.exists(p):
                problems.append(f"{fam}: store {name} has no caption jsonl")
                continue
            s = scan_family_jsonl(p)
            rec["stores"][name] = s
            for h in s["headers"]:
                if pin is None or tuple(h) != tuple(pin):
                    problems.append(f"{fam}: store {name} header records {h}, the serve pin is {pin}")
            inputs |= set(s["input_hash"])
            decodes |= set(s["decode"])
        rec["input_hash_all_stores"], rec["decode_all_stores"] = sorted(inputs), sorted(decodes)
        if len(inputs) != 1 or "missing" in inputs:
            problems.append(f"{fam}: {len(inputs)} distinct caption input hashes across stores")
        if len(decodes) != 1 or "missing" in decodes:
            problems.append(f"{fam}: {len(decodes)} distinct decoding settings across stores")
        out["families"][fam] = rec
    out["problems"] = problems
    out["verdict"] = "same checkpoint, input hash and decoding in every store" if not problems else "MISMATCH"
    return out


def build_presence(specs, terms, man_index, selections=None, old_uids=None, floor=S37.VOCAB_FLOOR,
                   batch_rows=65536, min_map_rate=MIN_MAP_RATE, models=None, pool="all", count_oov=True):
    """Frame x term presence over the caption stores `specs` (list of {'name', 'cache', optional
    'require_models'} in precedence order) on the FIXED vocabulary `terms`. s37 cmd_vocab's rules:
    a uid already held by an earlier store is dropped from later stores (whole frame); a frame's row
    = union of its terms over the caption rows (models) of its store; rows = uids sorted; a frame
    with no in-vocabulary term keeps an empty row. Added here: only uids present in the 7B manifest
    (`man_index`); terms outside the vocabulary are COUNTED per frame (reported, never added).
    `models`: keep only the caption rows of these families; store precedence is still decided on
    ALL of a store's uids, so the frame set is the one the unfiltered build gives.
    `pool`: 'all' (s37: every captioned frame) or 'current-selection' (only frames in the store's
    frames.parquet; precedence among those). One open ParquetFile per store serves both passes."""
    import pandas as pd
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from scipy import sparse
    if pool not in POOLS:
        raise Refused(f"pool must be one of {POOLS}")
    V = len(terms)
    vocab_arr = pa.array([str(t) for t in terms], type=pa.large_string())
    seen = set()
    parts, per_store = [], {}
    oov_code, oov_all, oov_new = {}, [], []
    n_pairs_in, n_pairs_oov = 0, 0
    for si, sp in enumerate(specs):
        name, cache = sp["name"], sp["cache"]
        pf = pq.ParquetFile(cache)
        t = pf.read(columns=["image_uid", "model"])
        su = np.asarray(t.column("image_uid").to_numpy(zero_copy_only=False), dtype=object)
        sm = np.asarray(t.column("model").to_numpy(zero_copy_only=False), dtype=object)
        del t
        models_in_cache = sorted(set(sm.tolist()))
        missing = sorted(set(sp.get("require_models") or ()) - set(models_in_cache))
        if missing:
            raise Refused(f"store '{name}': cache lacks caption famil{'y' if len(missing) == 1 else 'ies'} {missing}")
        mrow = np.isin(sm, list(models)) if models else np.ones(len(sm), bool)
        uniq = pd.unique(su)
        in_man = man_index.get_indexer(uniq) >= 0 if len(uniq) else np.zeros(0, bool)
        rate = float(in_man.mean()) if len(uniq) else 1.0
        if rate < min_map_rate:
            raise Refused(f"store '{name}': only {rate:.1%} of its uids are 7B manifest frames (crop-level or foreign uids)")
        sel = selections.get(name) if selections else None
        in_sel_u = (sel.get_indexer(uniq) >= 0) if sel is not None else np.ones(len(uniq), bool)
        if pool == "current-selection":
            if sel is None:
                raise Refused(f"store '{name}' has no frames.parquet: the current-selection pool is undefined")
            eligible = in_man & in_sel_u
        else:
            eligible = in_man
        earlier = np.fromiter((u in seen for u in uniq), bool, len(uniq))
        new = np.sort(uniq[eligible & ~earlier])
        seen.update((uniq[in_sel_u] if pool == "current-selection" else uniq).tolist())
        dropped_sel = int((in_man & ~in_sel_u & ~earlier).sum()) if pool == "current-selection" else 0
        local = pd.Index(new)
        n = len(new)
        pm = pd.DataFrame({"u": su[mrow], "m": sm[mrow]}).drop_duplicates()
        nmod = pm.groupby("u").size().reindex(new).fillna(0).to_numpy(np.int64)
        models_used = sorted(set(sm[mrow].tolist()))
        del su, sm, pm, mrow
        is_new_row = (np.array([u not in old_uids for u in new], bool) if old_uids is not None else np.ones(n, bool))
        pairs, opairs = [], []
        cols = ["image_uid", "model", "terms"] if models else ["image_uid", "terms"]
        for batch in pf.iter_batches(batch_size=batch_rows, columns=cols):
            bu = batch.column("image_uid").to_numpy(zero_copy_only=False)
            rl = local.get_indexer(bu)
            if models:
                rl = np.where(np.isin(batch.column("model").to_numpy(zero_copy_only=False), list(models)), rl, -1)
            tl = batch.column("terms")
            flat = pc.list_flatten(tl)
            if len(flat) == 0:
                continue
            par = pc.list_parent_indices(tl).to_numpy()
            rows_v = rl[par]
            keep = rows_v >= 0
            if flat.type != vocab_arr.type:
                flat = flat.cast(vocab_arr.type)
            ids = pc.fill_null(pc.index_in(flat, value_set=vocab_arr), -1).to_numpy(zero_copy_only=False).astype(np.int64)
            inv = keep & (ids >= 0)
            pairs.append(rows_v[inv].astype(np.int64) * V + ids[inv])
            om = keep & (ids < 0)
            if count_oov and om.any():
                enc = pc.dictionary_encode(pc.filter(flat, pa.array(om)))
                gc = np.array([oov_code.setdefault(x, len(oov_code)) for x in enc.dictionary.to_pylist()], np.int64)
                opairs.append(gc[enc.indices.to_numpy(zero_copy_only=False)] * max(n, 1) + rows_v[om].astype(np.int64))
        keys = np.unique(np.concatenate(pairs)) if pairs else np.zeros(0, np.int64)
        del pairs
        r_, c_ = keys // V, keys % V
        indptr = np.zeros(n + 1, np.int64)
        np.cumsum(np.bincount(r_, minlength=n), out=indptr[1:])
        parts.append(sparse.csr_matrix((np.ones(len(keys), np.float32), c_.astype(np.int32), indptr), shape=(n, V)))
        n_pairs_in += int(len(keys))
        if opairs:
            ok_ = np.unique(np.concatenate(opairs))
            codes, orow = ok_ // max(n, 1), ok_ % max(n, 1)
            oov_all.append(codes)
            oov_new.append(codes[is_new_row[orow]])
            n_pairs_oov += int(len(ok_))
        in_sel = (sel.get_indexer(new) >= 0) if sel is not None else np.ones(n, bool)
        combo = {}
        for nm_, s_ in zip(nmod.tolist(), in_sel.tolist()):
            key = f"{nm_} caption models, {'in' if s_ else 'outside'} selection"
            combo[key] = combo.get(key, 0) + 1
        per_store[name] = {"order": si, "cache_rows": int(pf.metadata.num_rows), "uids": int(len(uniq)),
                           "rows_added": int(n), "held_by_earlier_store": int(earlier.sum()),
                           "not_in_7b_manifest": int((~in_man).sum()), "manifest_map_rate": rate, "pool": pool,
                           "rows_dropped_outside_selection": dropped_sel,
                           "rows_in_store_selection": int(in_sel.sum()), "rows_outside_store_selection": int((~in_sel).sum()),
                           "rows_by_caption_models_and_selection": dict(sorted(combo.items())),
                           "rows_new_vs_old_presence": int(is_new_row.sum()), "models_in_cache": models_in_cache,
                           "models_used": models_used, "frame_term_pairs_in_vocab": int(len(keys))}
        sp["_uids"], sp["_nmod"], sp["_insel"], sp["_code"], sp["_new"] = new, nmod, in_sel, si, is_new_row
        log(f"  store {name}{' (' + '+'.join(models) + ' only)' if models else ''}: {per_store[name]['cache_rows']:,} caption rows, "
            f"{len(uniq):,} uids -> {n:,} rows added ({int(earlier.sum()):,} held by an earlier store, "
            f"{int((~in_man).sum()):,} not in the 7B manifest, {dropped_sel:,} outside the selection dropped)")
    uids_all = np.concatenate([sp["_uids"] for sp in specs]) if specs else np.zeros(0, object)
    order = np.argsort(uids_all, kind="stable")
    P = sparse.vstack(parts, format="csr")[order] if parts else sparse.csr_matrix((0, V), dtype=np.float32)
    P.sort_indices()
    row_store = np.concatenate([np.full(len(sp["_uids"]), sp["_code"], np.int8) for sp in specs])[order]
    row_nmod = np.concatenate([sp["_nmod"] for sp in specs])[order].astype(np.int8)
    row_insel = np.concatenate([sp["_insel"] for sp in specs])[order]
    row_new = np.concatenate([sp["_new"] for sp in specs])[order]
    for sp in specs:
        for k in ("_uids", "_nmod", "_insel", "_code", "_new"):
            sp.pop(k, None)
    oov = None
    if count_oov:
        n_codes = len(oov_code)
        cnt_all = np.bincount(np.concatenate(oov_all), minlength=n_codes) if oov_all else np.zeros(n_codes, np.int64)
        cnt_new = np.bincount(np.concatenate(oov_new), minlength=n_codes) if oov_new else np.zeros(n_codes, np.int64)
        inv_code = np.empty(n_codes, object)
        for tt, c in oov_code.items():
            inv_code[c] = tt
        base = cnt_new if cnt_new.sum() else cnt_all
        cand = np.flatnonzero(base > 0)
        cand = cand[np.argsort(-base[cand], kind="stable")[:2000]]
        o = sorted(cand.tolist(), key=lambda c: (-int(base[c]), str(inv_code[c])))[:40]
        oov = {"n_distinct_terms_outside_vocabulary": int(n_codes),
               "n_outside_terms_on_ge_floor_frames_all_rows": int((cnt_all >= floor).sum()),
               "n_outside_terms_on_ge_floor_frames_new_rows": int((cnt_new >= floor).sum()),
               "floor": int(floor), "frame_term_pairs_in_vocab": n_pairs_in, "frame_term_pairs_outside_vocab": n_pairs_oov,
               "outside_share_of_frame_term_pairs": n_pairs_oov / max(n_pairs_in + n_pairs_oov, 1),
               "top_outside_terms": [[str(inv_code[c]), int(base[c])] for c in o],
               "top_outside_terms_basis": "new rows" if cnt_new.sum() else "all rows",
               "note": "reported, not added: the vocabulary stays fixed so every text matrix and channel C stay valid"}
    return {"P": P, "uids": uids_all[order], "row_store": row_store, "row_n_models": row_nmod,
            "row_in_selection": row_insel, "row_new": row_new, "per_store": per_store, "oov": oov,
            "models": list(models) if models else None, "pool": pool}


def check_old_rows(P_new, uids_new, P_old, uids_old):
    """The frames of the existing presence must keep bit-identical rows (same stores, same order, same
    vocabulary); refuses otherwise."""
    import pandas as pd
    idx = pd.Index(uids_new).get_indexer(pd.Index(list(uids_old)))
    if (idx < 0).any():
        raise Refused(f"{int((idx < 0).sum()):,} frames of the existing presence are missing from the refreshed one")
    a = P_new[idx].tocsr()
    b = P_old.tocsr().copy()
    a.sort_indices(); b.sort_indices()
    same = (a.shape == b.shape and np.array_equal(a.indptr, b.indptr) and np.array_equal(a.indices, b.indices)
            and np.array_equal(a.data.astype(np.float32), b.data.astype(np.float32)))
    if not same:
        raise Refused("the refreshed presence changes rows of the existing presence (caches changed since 2026-09-19?)")
    return {"n_rows_checked": int(len(idx)), "identical": True}


def presence_content_sha1(P):
    h = hashlib.sha1(json.dumps(list(P.shape)).encode())
    for arr in (P.indptr.astype(np.int64), P.indices.astype(np.int32), P.data.astype(np.float32)):
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


# =============================================================================
# channel A: an exact sparse stand-in for the dense presence inside the pinned code
# =============================================================================
class SparseRows:
    """Exact stand-in for the dense 0/1 float32 presence s38 passes to S37.channel_a_one. The pinned
    code touches P only as P[mask].sum(0) (fw_matrix): that returns here the exact integer column
    counts of the masked rows as a 1-D float32 vector, i.e. the same values the dense sum returns
    (every count < 2**24 is exact in float32). Counts of the larger side are taken as total minus
    the smaller side (exact integer arithmetic)."""

    def __init__(self, csr):
        from scipy import sparse
        csr = sparse.csr_matrix(csr, dtype=np.float32)
        csr.sum_duplicates()
        if csr.shape[0] >= 2 ** 24:
            raise Refused("more than 2**24 frames: float32 counts would not be exact")
        if csr.nnz and not np.all(csr.data == 1.0):
            raise Refused("presence must be binary (0/1)")
        self.csr = csr
        self.shape = csr.shape
        self.tot = np.bincount(csr.indices, minlength=csr.shape[1]).astype(np.int64)
        self._last = None

    def colsum(self, mask):
        mask = np.asarray(mask)
        if mask.dtype != np.bool_ or mask.shape != (self.shape[0],):
            raise TypeError("SparseRows supports boolean row masks only")
        V = self.shape[1]
        if self._last is not None and np.array_equal(mask, ~self._last[0]):
            c = self.tot - self._last[1]                    # fw_matrix asks for P[w] then P[~w]
        else:
            idx = np.flatnonzero(mask)
            if 2 * len(idx) <= self.shape[0]:
                c = np.bincount(self.csr[idx].indices, minlength=V)
            else:
                c = self.tot - np.bincount(self.csr[np.flatnonzero(~mask)].indices, minlength=V)
        self._last = (mask.copy(), c)
        return c.astype(np.float32)

    def __getitem__(self, mask):
        return _MaskedRows(self, mask)


class _MaskedRows:
    def __init__(self, P, mask):
        self.P, self.mask = P, mask

    def sum(self, axis=None):
        if axis != 0:
            raise TypeError("only column sums (axis 0) are defined")
        return self.P.colsum(self.mask)


def prior_rule(P):
    """s38 cmd_attribute: prior_p = max(P.mean(0), 1e-5) renormalised, P dense float32. For the
    adapter: exact counts / n in float32 (bit-identical to the dense float32 mean; battery arm a)."""
    if isinstance(P, SparseRows):
        m = P.tot.astype(np.float32) / np.float32(P.shape[0])
    else:
        m = np.asarray(P.mean(0)).ravel()
    prior_p = np.maximum(m, 1e-5)
    prior_p /= prior_p.sum()
    return prior_p


def run_axes(P, Sc, blocks, prior_p, vocab, is_cap, k_pole, K, ckpt_dir, identity, stop_after=None):
    """s38 cmd_attribute's channel-A loop (lines 990-1010) with per-axis checkpoints: one generator
    default_rng(S38.SEED) consumed over axes 0..K-1 (neg pole then pos pole inside the pinned
    pole_terms_channel_a); the generator state after each axis is checkpointed with the axis, so a
    resumed run continues the same stream. `identity` pins the inputs; a checkpoint directory built
    for other inputs is refused."""
    os.makedirs(ckpt_dir, exist_ok=True)
    idp = os.path.join(ckpt_dir, "identity.json")
    if os.path.exists(idp):
        have = json.load(open(idp))
        if have != identity:
            diff = sorted(k for k in set(have) | set(identity) if have.get(k) != identity.get(k))
            raise Refused(f"checkpoints in {ckpt_dir} were built for other inputs ({diff}); move them away or pass --restart")
    else:
        _atomic_json(identity, idp, indent=1, sort_keys=True)
    rng = np.random.default_rng(S38.SEED)
    poles, t0, n_new = {}, time.time(), 0
    for k in range(K):
        cj, cz = (os.path.join(ckpt_dir, f"axis_{k:03d}.{e}") for e in ("json", "npz"))
        if os.path.exists(cj) and os.path.exists(cz):
            rec = json.load(open(cj))
            f = np.load(cz)
            poles[k] = rec["poles"]
            for j, name in enumerate(("pos", "neg")):
                poles[k][name]["_full"] = (f["z"][j], f["p"][j])
            rng.bit_generator.state = rec["rng_state_after"]
            continue
        poles[k] = S38.pole_terms_channel_a(P, Sc[:, k], blocks, prior_p, rng, k_pole, vocab=vocab, is_capture=is_cap)
        z = np.stack([poles[k]["pos"]["_full"][0], poles[k]["neg"]["_full"][0]])
        p = np.stack([poles[k]["pos"]["_full"][1], poles[k]["neg"]["_full"][1]])
        _atomic_npz(cz, z=z, p=p)
        rec = {"axis": k, "poles": {nm: {kk: v for kk, v in poles[k][nm].items() if kk != "_full"} for nm in ("neg", "pos")},
               "rng_state_after": rng.bit_generator.state, "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        _atomic_json(rec, cj)
        n_new += 1
        if (k + 1) % 5 == 0 or k + 1 == K:
            log(f"  channel A: {k + 1}/{K} axes ({n_new} computed this run, {time.time() - t0:.0f}s)")
        if stop_after is not None and n_new >= stop_after:
            return None
    return poles


def assemble(poles, K, V):
    fullz = np.full((K, 2, V), np.nan, np.float32)
    fullp = np.full((K, 2, V), np.nan, np.float32)
    for k in range(K):
        for j, name in enumerate(("pos", "neg")):
            fz, fp = poles[k][name]["_full"]
            fullz[k, j], fullp[k, j] = fz, fp
    clean = {str(k): {nm: {kk: v for kk, v in poles[k][nm].items() if kk != "_full"} for nm in ("neg", "pos")}
             for k in range(K)}
    return fullz, fullp, clean


def scores_for_rows(ridx, A, mu, loader=None, one_batch_max=SCORE_ONE_BATCH_MAX, chunk=SCORE_CHUNK):
    """7B scores of the caption frames exactly as s38 (scores_of(load_view(ANCHOR, ridx), A, mu)); in
    one batch up to `one_batch_max` rows (the certified identity arm), else in row-sorted chunks."""
    loader = loader or (lambda idx: S38.load_view(ANCHOR, idx))
    n = len(ridx)
    if n <= one_batch_max:
        return S38.scores_of(loader(ridx), A, mu), 1
    srt = np.argsort(ridx, kind="stable")
    out = np.empty((n, A.shape[1]), np.float32)
    nc = 0
    for s in range(0, n, chunk):
        sel = srt[s:s + chunk]
        out[sel] = S38.scores_of(loader(ridx[sel]), A, mu)
        nc += 1
    return out, nc


def score_paths(ridx, K):
    """Scores depend only on the frames (manifest rows), the FD axes and mu: one shared cache per
    frame set, so the arms over the same frames use the SAME array (identical poles by construction)."""
    ident = {"axes_sha1": file_sha1(frame_path(FRAME, f"axes_{ANCHOR}.npy")),
             "mu_sha1": file_sha1(frame_path(FRAME, f"mu_{ANCHOR}.npy")), "K": int(K), "n": int(len(ridx)),
             "ridx_sha1": arr_sha1(np.asarray(ridx, np.int64))}
    key = hashlib.sha1(json.dumps(ident, sort_keys=True).encode()).hexdigest()[:16]
    d = os.path.join(out_dir(), "scores")
    return os.path.join(d, f"scores_{key}.npy"), os.path.join(d, f"scores_{key}.json"), ident


def cached_scores(ridx, K, A7=None, mu7=None, compute=True):
    sp, sm, ident = score_paths(ridx, K)
    if os.path.exists(sp) and os.path.exists(sm):
        m = json.load(open(sm))
        if m.get("identity") == ident:
            Sc = np.load(sp)
            if arr_sha1(Sc) != m["scores_sha1"]:
                raise Refused(f"{sp} does not match its recorded sha")
            return Sc, m, True
    if not compute:
        return None, None, False
    os.makedirs(os.path.dirname(sp), exist_ok=True)
    t0 = time.time()
    Sc, nch = scores_for_rows(ridx, A7, mu7)
    np.save(sp + ".tmp.npy", Sc)
    os.replace(sp + ".tmp.npy", sp)
    m = {"identity": ident, "scores_sha1": arr_sha1(Sc), "n_chunks": nch, "threads": thread_env(),
         "seconds": round(time.time() - t0), "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    _atomic_json(m, sm, indent=1)
    log(f"scores {Sc.shape} in {nch} batch(es) ({time.time() - t0:.0f}s)")
    return Sc, m, False


def _manifest_ridx(uids):
    import pandas as pd
    from interrogation import io as iio
    man = iio.manifest_cols(("image_uid",), ANCHOR)["image_uid"].to_numpy()
    return pd.Index(man).get_indexer(pd.Index(list(uids)))


def null_movable_frame_share(blocks):
    """Share of frames the 5 km block-shuffle null can move: S32._block_perm only swaps blocks within
    equal-size classes, so frames in a size class with a single block never move."""
    order_of, by_size = S32._blocks_index(blocks)
    n = len(blocks)
    mv = sum(size * len(bs) for size, bs in by_size.items() if len(bs) >= 2)
    return {"null_movable_frame_share": mv / max(n, 1), "n_frames": int(n), "n_blocks": int(len(order_of)),
            "n_blocks_movable": int(sum(len(bs) for bs in by_size.values() if len(bs) >= 2))}


def boundary_scores(Sc, k_pole):
    """Per axis the pole edges exactly as the pinned pole rule cuts them (np.argsort of the scores):
    [:, 0] pos = the lowest score inside the top k_pole; [:, 1] neg = the highest inside the bottom k_pole."""
    K = Sc.shape[1]
    out = np.empty((K, 2), np.float64)
    for k in range(K):
        o = np.argsort(Sc[:, k])
        out[k, 0], out[k, 1] = float(Sc[o[-k_pole], k]), float(Sc[o[k_pole - 1], k])
    return out


def pole_composition(Sc, k_pole, row_store, nterms, store_names, nmod=None, insel=None, rownew=None, prev_edge=None):
    """Per axis and pole, for the pole AND the rest of the pool: frames per store, main-store share,
    mean in-vocabulary terms per frame (np.diff(indptr)), mean caption models, outside-selection
    share, old-frame share, and the pole edge score (next to the previous run's edge, if given)."""
    n, K = Sc.shape
    store_names = list(store_names)
    is_main = np.asarray(row_store) == store_names.index("main")
    out = {}
    for k in range(K):
        order = np.argsort(Sc[:, k])
        out[k] = {}
        for j, (pole, idx) in enumerate((("pos", order[-k_pole:]), ("neg", order[:k_pole]))):
            m = np.zeros(n, bool)
            m[idx] = True
            edge = float(Sc[order[-k_pole], k]) if pole == "pos" else float(Sc[order[k_pole - 1], k])
            cnt = np.bincount(np.asarray(row_store)[idx], minlength=len(store_names))
            rec = {"k_pole": int(k_pole), "n_pool": int(n), "edge_score": edge,
                   "edge_score_previous": None if prev_edge is None else float(prev_edge[k, j]),
                   "by_store": {s: int(c) for s, c in zip(store_names, cnt)},
                   "main_share_pole": _mean(is_main[m]), "main_share_rest": _mean(is_main[~m]),
                   "mean_terms_pole": _mean(nterms[m]), "mean_terms_rest": _mean(nterms[~m])}
            if nmod is not None:
                rec["mean_caption_models_pole"], rec["mean_caption_models_rest"] = _mean(nmod[m]), _mean(nmod[~m])
            if insel is not None:
                rec["outside_store_selection"] = int((~insel[m]).sum())
                rec["outside_selection_share_rest"] = _mean(~insel[~m])
            if rownew is not None:
                rec["old_frame_share_pole"] = _mean(~rownew[m])
            out[k][pole] = rec
    return out


def channel_a_core(csr, uids, terms, vsha, work, dense=False, max_rows=MAX_ROWS_DEFAULT, restart=False, tag=""):
    """s38 cmd_attribute lines 974-1022 for frame FD on a given presence, writes nothing outside
    `work` and the shared score cache. Returns everything the callers persist."""
    from interrogation import io as iio
    n0, V = csr.shape
    if len(terms) != V:
        raise Refused(f"presence has {V} columns, vocabulary {len(terms)}")
    guard_peer_writes(frame_K(FRAME))
    ridx = _manifest_ridx(uids)
    ok = ridx >= 0
    if (~ok).any():
        log(f"{int((~ok).sum()):,} presence frames not in the 7B manifest: dropped (s38 drops them silently; counted here)")
    csr = csr[np.flatnonzero(ok)]
    ridx = ridx[ok]
    n = len(ridx)
    if n > max_rows:
        raise Refused(f"{n:,} caption frames > --max-rows {max_rows:,}")
    if dense:
        dense_guard(n, V)
    nnz_gb = csr.nnz * 8 / 1e9
    log(f"presence {n:,} x {V:,} (nnz {csr.nnz:,}); a dense P would be {n * V * 4 / 1e9:.1f} GB (peak ~2x inside "
        f"fw_matrix); path: {'DENSE (as s38)' if dense else 'exact sparse row-sum adapter'}; expected peak ~"
        f"{(2 * n * V * 4 / 1e9 if dense else 2 * nnz_gb) + min(n, SCORE_ONE_BATCH_MAX if n <= SCORE_ONE_BATCH_MAX else SCORE_CHUNK) * 4096 * 20 / 1e9 + 4:.0f} GB")
    d, rep, K, variants, axes, mu, sd = S38._load_frame(FRAME)
    A7, mu7 = axes[ANCHOR], mu[ANCHOR]
    pres_csha = presence_content_sha1(csr)
    Sc, sc_meta, reused = cached_scores(ridx, K, A7, mu7)
    if reused:
        log("scores reused from the shared score cache")
    xy = iio.lv95(ANCHOR)[ridx]
    blocks = S38.blocks5(xy)
    movable = null_movable_frame_share(blocks)
    P = csr.toarray().astype(np.float32) if dense else SparseRows(csr)
    prior_p = prior_rule(P)
    cap_list, cap_status = S38._capture_list()
    is_cap = S38.capture_partition(terms, cap_list)
    k_pole = max(S38.POLE_MIN, int(S38.POLE_Q * n))
    identity = {"frame": FRAME, "K": int(K), "k_pole": int(k_pole), "n_frames": int(n), "vocab_sha1": vsha,
                "presence_content_sha1": pres_csha, "scores_sha1": sc_meta["scores_sha1"],
                "blocks_sha1": arr_sha1(blocks), "prior_sha1": arr_sha1(prior_p),
                "capture_list_sha1": hashlib.sha1("\n".join(cap_list).encode()).hexdigest(),
                "seed": S38.SEED, "n_perm": S38.N_PERM_TERMS, "pins": pins(), "code_sha": code_sha(), "dense": bool(dense)}
    ck = os.path.join(work, "ckpt")
    if restart and os.path.isdir(ck):
        shutil.rmtree(ck)
        log(f"--restart: removed {ck}")
    log(f"channel A{tag}: K {K}, k_pole {k_pole:,} of {n:,} frames, {S38.N_PERM_TERMS} block permutations per pole, "
        f"{movable['n_blocks']:,} blocks of 5 km ({movable['null_movable_frame_share']:.1%} of frames movable by the null)")
    poles = run_axes(P, Sc, blocks, prior_p, terms, is_cap, k_pole, K, ck, identity)
    fullz, fullp, clean = assemble(poles, K, V)
    pole_rows = np.empty((K, 2, k_pole), np.int32)
    for k in range(K):
        order = np.argsort(Sc[:, k])
        pole_rows[k, 0], pole_rows[k, 1] = order[-k_pole:], order[:k_pole]
    emitted = [x["term"] for k in clean for pl in clean[k].values() for x in pl["top"]]
    aud = S37.o_audit(os.path.abspath(__file__), emitted, set(terms))
    return {"K": K, "rep": rep, "k_pole": k_pole, "n": n, "ridx": ridx, "ok": ok, "fullz": fullz, "fullp": fullp,
            "poles": clean, "pole_rows": pole_rows, "cap_status": cap_status, "n_cap": int(is_cap.sum()),
            "o_audit": aud, "identity": identity, "n_dropped_not_in_manifest": int((~ok).sum()), "Sc": Sc,
            "movable": movable, "scores_meta": sc_meta}


# =============================================================================
# FD <-> FDt axis matching
# =============================================================================
class CorrAcc:
    """Streaming correlation of two score blocks (float64 moments)."""

    def __init__(self, k1, k2):
        self.n = 0
        self.s1, self.s2, self.q1 = np.zeros(k1), np.zeros(k2), np.zeros(k1)
        self.c22, self.c12 = np.zeros((k2, k2)), np.zeros((k1, k2))

    def add(self, S1, S2):
        S1 = np.asarray(S1, np.float64); S2 = np.asarray(S2, np.float64)
        self.n += len(S1)
        self.s1 += S1.sum(0); self.s2 += S2.sum(0); self.q1 += (S1 * S1).sum(0)
        self.c22 += S2.T @ S2; self.c12 += S1.T @ S2

    def finish(self):
        n = float(self.n)
        m1, m2 = self.s1 / n, self.s2 / n
        cov12 = self.c12 / n - np.outer(m1, m2)
        cov22 = self.c22 / n - np.outer(m2, m2)
        v1 = self.q1 / n - m1 ** 2
        v2 = np.diag(cov22).copy()
        Rm = cov12 / np.sqrt(np.outer(v1, v2))
        Rtt = cov22 / np.sqrt(np.outer(v2, v2))
        X = np.linalg.solve(Rtt, Rm.T)
        mult = np.einsum("kj,jk->k", Rm, X)
        return Rm, Rtt, np.sqrt(np.clip(mult, 0, 1))


def assign_axes(Rm, bar=MATCH_BAR):
    """1:1 assignment (Hungarian on |r|, deterministic). An FD axis with no partner (76 > 67) is 'no
    partner'; a partner with |r| < bar is 'below bar' (its channel C is shown, never used to
    triangulate). Sign: r > 0 maps FD pos to FDt pos, r < 0 maps FD pos to FDt neg."""
    from scipy.optimize import linear_sum_assignment
    A = np.abs(Rm)
    ri, ci = linear_sum_assignment(-A)
    partner = dict(zip(ri.tolist(), ci.tolist()))
    out = {}
    for k in range(Rm.shape[0]):
        o = np.argsort(-A[k], kind="stable")
        j = partner.get(k)
        r = float(Rm[k, j]) if j is not None else None
        rec = {"partner": j, "r": r, "sign": (None if r is None else (1 if r >= 0 else -1)),
               "status": "no partner" if j is None else ("matched" if abs(r) >= bar else "below bar"),
               "best": int(o[0]), "best_r": float(Rm[k, o[0]])}
        if len(o) > 1:
            rec.update({"second": int(o[1]), "second_r": float(Rm[k, o[1]]), "gap": float(A[k, o[0]] - A[k, o[1]])})
        out[k] = rec
    return out


def pole_map(pole, sign):
    return pole if sign is None or sign > 0 else ("neg" if pole == "pos" else "pos")


def match_identity():
    """The inputs of `match`: FD and FDt 7B axes, mu and anchor rows, the K of both frames, this code."""
    k1, k2 = frame_K(FRAME), frame_K(FRAME_C)
    files = {f"{fr}/{f}": frame_path(fr, f) for fr in (FRAME, FRAME_C) for f in (f"axes_{ANCHOR}.npy", f"mu_{ANCHOR}.npy", "rows_7b.npy")}
    return {"files_sha1": {k: file_sha1(p) for k, p in files.items()}, "K": [k1, k2], "code_sha": code_sha()}, files


# =============================================================================
# sheet
# =============================================================================
def words(ts):
    """s38c cmd_direction's tokenizer, verbatim: lower-case, '-' -> ' ', whitespace split, minus S38B.STOP."""
    return set(w for t in ts for w in str(t).lower().replace("-", " ").split()) - S38B.STOP


def tokens(t):
    return words([t])


def shared_words(lists):
    """lists: {channel label: [verbatim terms]}. Every word token (s38c tokenizer) present in two or more
    channels, with its verbatim carrier terms per channel. An agreement count only, never a name."""
    toks = {ch: [(t, tokens(t)) for t in ts] for ch, ts in lists.items()}
    allw = sorted(set().union(*[words(ts) for ts in lists.values()])) if lists else []
    out = []
    for w in allw:
        car = {ch: [t for t, tk in toks[ch] if w in tk] for ch in lists}
        car = {ch: v for ch, v in car.items() if v}
        if len(car) >= 2:
            out.append({"word": w, "channels": car})
    return out


def audit_shared_words(rows):
    """Every shown word must be a token of an emitted verbatim term in each channel it is attributed to."""
    bad = []
    for r in rows:
        lists = {CH_LABEL["A"]: r["A_refreshed"], CH_LABEL["B"]: r["B"], CH_LABEL["C"]: r["C"] if r["C_used"] else []}
        for sw in r["shared_words"]:
            if len(sw["channels"]) < 2:
                bad.append([r["axis"], r["pole"], sw["word"], "fewer than two channels"])
            for ch, car in sw["channels"].items():
                for t in car:
                    if t not in lists.get(ch, []) or sw["word"] not in tokens(t):
                        bad.append([r["axis"], r["pole"], sw["word"], ch, t])
    return bad


def _flat_comp(c, sfx):
    if not c:
        return {}
    kp = c.get("k_pole") or 1
    out = {f"main_share_pole{sfx}": c.get("main_share_pole"), f"main_share_rest{sfx}": c.get("main_share_rest"),
           f"mean_terms_pole{sfx}": c.get("mean_terms_pole"), f"mean_terms_rest{sfx}": c.get("mean_terms_rest"),
           f"edge_score{sfx}": c.get("edge_score")}
    if "mean_caption_models_pole" in c:
        out[f"mean_caption_models_pole{sfx}"] = c["mean_caption_models_pole"]
        out[f"mean_caption_models_rest{sfx}"] = c["mean_caption_models_rest"]
    if "outside_store_selection" in c:
        out[f"outside_selection_share_pole{sfx}"] = c["outside_store_selection"] / kp
    if "old_frame_share_pole" in c:
        out[f"old_frame_share_pole{sfx}"] = c["old_frame_share_pole"]
    if "by_store" in c:
        out[f"fd_atoms_share_pole{sfx}"] = c["by_store"].get("fd_atoms", 0) / kp
    return out


def sheet_rows(K, A_new, A_prev, B, C, match, cap_list, bar_fd=None, bar_fdt=None, comp=None, top=TOP_N,
               A_new_mm=None, A_prev_mm=None, share=None, comp_prev=None, comp_mm_new=None, comp_mm_prev=None):
    """One row per FD axis pole. A_*/B: {k: {pole: [terms]}}; C: {j: {pole: [terms]}} of FDt;
    match: {k: assign_axes record}. Terms verbatim; nothing dropped; the capture class and the
    main-only-model share are columns."""
    rows = []
    share = share or {}
    for k in range(K):
        m = match.get(k, {"partner": None, "r": None, "sign": None, "status": "no partner"})
        for pole in ("pos", "neg"):
            a = list(A_new.get(k, {}).get(pole, []))[:top]
            ap = list(A_prev.get(k, {}).get(pole, []))[:top]
            b = list(B.get(k, {}).get(pole, []))[:top]
            j = m.get("partner")
            cp = pole_map(pole, m.get("sign")) if j is not None else None
            c = list(C.get(j, {}).get(cp, []))[:top] if j is not None else []
            used = m.get("status") == "matched"
            wa, wap, wb, wc = words(a), words(ap), words(b), words(c)
            ab, ac, bc = sorted(wa & wb), sorted(wa & wc), sorted(wb & wc)
            ab_p, ac_p = sorted(wap & wb), sorted(wap & wc)
            tri = sorted(wa & wb & wc) if used else []
            tri_p = sorted(wap & wb & wc) if used else []
            n_pairs = int(bool(ab)) + (int(bool(ac)) + int(bool(bc)) if used else 0)
            n_pairs_p = int(bool(ab_p)) + (int(bool(ac_p)) + int(bool(bc)) if used else 0)
            lists = {CH_LABEL["A"]: a, CH_LABEL["B"]: b}
            if used:
                lists[CH_LABEL["C"]] = c
            amm = list((A_new_mm or {}).get(k, {}).get(pole, []))[:top]
            apm = list((A_prev_mm or {}).get(k, {}).get(pole, []))[:top]
            capt = sorted(set(t for t in a + ap + b + c + amm + apm if S38.capture_partition([t], cap_list)[0]))
            row = {
                "axis": k, "pole": pole, "bar": (bar_fd or {}).get(k, float("nan")),
                "A_refreshed": a, "A_previous": ap, "A_kept": len(set(a) & set(ap)),
                "A_refreshed_mm": amm, "A_previous_mm": apm,
                "A_kept_mm": len(set(amm) & set(apm)) if (amm or apm) else None,
                "A_refreshed_main_only_model_share": [share.get(t) for t in a],
                "A_previous_main_only_model_share": [share.get(t) for t in ap],
                "B": b, "fdt_axis": j, "fdt_pole": cp, "match_r": m.get("r"), "match_status": m.get("status"),
                "fdt_bar": (bar_fdt or {}).get(j, float("nan")) if j is not None else float("nan"),
                "C": c, "C_used": used,
                "shared_words": shared_words(lists),
                "words_AB": ab, "words_AC": ac if used else [], "words_BC": bc if used else [],
                "words_AC_any_partner": ac, "words_BC_any_partner": bc,
                "triangulated": tri, "triangulated_any_partner": sorted(wa & wb & wc),
                "n_channel_pairs_agreeing": n_pairs, "two_plus_channels_agree": n_pairs >= 1,
                "triangulated_previous_A": tri_p, "two_plus_channels_agree_previous_A": n_pairs_p >= 1,
                "overlap_ab": S38B.word_overlap(a, b), "overlap_ac": S38B.word_overlap(a, c) if used else None,
                "overlap_bc": S38B.word_overlap(b, c) if used else None,
                "capture_class_terms": capt}
            for src, sfx in ((comp, ""), (comp_prev, "_previous"), (comp_mm_new, "_mm_refreshed"), (comp_mm_prev, "_mm_previous")):
                if src and k in src and src[k].get(pole):
                    row.update(_flat_comp(src[k][pole], sfx))
            if comp and k in comp and comp[k].get(pole) is not None:
                row["composition"] = comp[k][pole]
            rows.append(row)
    return rows


def headline(rows, K):
    un_axes = [k for k in range(K) if any(r["axis"] == k and r["match_status"] != "matched" for r in rows)]
    mm = [r for r in rows if r.get("A_kept_mm") is not None]
    return {"poles": len(rows), "list_depths": dict(DEPTHS_PRIMARY),
            "poles_with_triangulated_word": sum(bool(r["triangulated"]) for r in rows),
            "poles_with_two_plus_channels_agreeing": sum(r["two_plus_channels_agree"] for r in rows),
            "poles_with_triangulated_word_previous_A": sum(bool(r["triangulated_previous_A"]) for r in rows),
            "poles_with_two_plus_channels_agreeing_previous_A": sum(r["two_plus_channels_agree_previous_A"] for r in rows),
            "fd_axes_unmatched_to_fdt": len(un_axes),
            "fd_axes_no_partner": len(set(r["axis"] for r in rows if r["match_status"] == "no partner")),
            "fd_axes_below_bar": len(set(r["axis"] for r in rows if r["match_status"] == "below bar")),
            "poles_unmatched_to_fdt": sum(r["match_status"] != "matched" for r in rows),
            "poles_with_A_top5_changed": sum(r["A_kept"] < TOP_N for r in rows),
            "mean_A_top5_kept": _mean([r["A_kept"] for r in rows]),
            "poles_with_A_top5_changed_model_matched": (sum(r["A_kept_mm"] < TOP_N for r in mm) if mm else None),
            "mean_A_top5_kept_model_matched": (_mean([r["A_kept_mm"] for r in mm]) if mm else None),
            "poles_model_matched": len(mm)}


def depth_counts(K, A_new, A_prev, B, C, match, depths=DEPTHS_S38C):
    """Poles with a word in all three channels at the given list depths (matched FDt partners only)."""
    n_new = n_prev = 0
    for k in range(K):
        m = match.get(k, {})
        if m.get("status") != "matched":
            continue
        j = m["partner"]
        for pole in ("pos", "neg"):
            cp = pole_map(pole, m.get("sign"))
            wb = words(list(B.get(k, {}).get(pole, []))[:depths["B"]])
            wc = words(list(C.get(j, {}).get(cp, []))[:depths["C"]])
            n_new += bool(words(list(A_new.get(k, {}).get(pole, []))[:depths["A"]]) & wb & wc)
            n_prev += bool(words(list(A_prev.get(k, {}).get(pole, []))[:depths["A"]]) & wb & wc)
    return {"depths": dict(depths), "poles_with_triangulated_word": n_new, "poles_with_triangulated_word_previous_A": n_prev}


def sheet_paths(cap, preview):
    sfx = "_PREVIEW" if preview else ""
    return (os.path.join(cap, f"fd76_name_sheet{sfx}.parquet"), os.path.join(cap, f"fd76_name_sheet{sfx}.md"),
            os.path.join(cap, f"fd76_name_sheet{sfx}_meta.json"), None if preview else REVIEW_MD)


def _md_cell(ts, sep=" · "):
    return sep.join(str(t).replace("|", "\\|") for t in ts)


def _f(x, fmt="{:.2f}"):
    return "" if x is None or (isinstance(x, float) and not np.isfinite(x)) else fmt.format(x)


def _shares_cell(xs):
    return " · ".join(_f(x) if x is not None else "?" for x in xs)


def _sw_cell(sws, max_words=4):
    """Words in all three channels first; per channel the first verbatim carrier, '(+n)' = n more carriers;
    every carrier and every word stays in the parquet column `shared_words`."""
    srt = sorted(sws, key=lambda s: (-len(s["channels"]), s["word"]))
    out = []
    for s in srt[:max_words]:
        car = "; ".join(f"{ch}: {v[0]}" + (f" (+{len(v) - 1})" if len(v) > 1 else "") for ch, v in s["channels"].items())
        out.append(f"{s['word']} ({len(s['channels'])}) <- {car}")
    if len(srt) > max_words:
        out.append(f"+{len(srt) - max_words} more words (parquet)")
    return _md_cell(out, sep=" / ")


def sheet_md(rows, head, info, depth_head=None):
    pv = info.get("preview")
    title = ("PREVIEW (raw loading cosine match) " if pv else "") + "FD-76 name sheet: three channels per pole, captions refreshed"
    oov = info.get("oov") or {}
    L = [f"# {title} ({info['date']})", "",
         "Names are the top-5 measured terms of each pole, verbatim. No term is removed; capture-class terms are listed "
         "in their own column and never used to drop a term.", "",
         "## How to read it", "",
         f"- **captions, refreshed**: caption terms enriched in the pole frames over {info['n_frames']:,} captioned frames "
         f"(pool: {info['pool']}; {info['stores']}); pole = top or bottom 10 % of the FD 7B score ({info['k_pole']:,} frames). "
         f"Frames dropped as not in the 7B manifest: {info['n_dropped']:,}. Identity arm (the wrapper reproduces the "
         f"2026-09-14 channel A exactly on the original presence): {info['certify']}. Path: {info['path']}.",
         f"- **captions, before**: the same statistic over the original {info['n_prev']:,} frames (FD/pole_terms.json, {info['prev_at']}).",
         "- **captions, model-matched**: a sensitivity arm next to the registered captions channel. Only the gemma4 and "
         "molmo2 captions of every store (the main store's gemma4_26b and qwen35 captions left out); the same frames and "
         "the same poles; before = the original frames, refreshed = this pool. Term extraction still differs: main store "
         f"{info['extractors'].get('main', '?')[:8]}, the other stores {info['extractors'].get('other', '?')[:8]}.",
         "- **regions**: DINO.txt region-token terms of the pole frames (200,000 fit frames; does not use captions).",
         f"- **direction**: direction terms of the matched FDt axis (FDt-67; ranked within its {info['c_terms']:,}-term "
         f"vocabulary, joined here by term string). Match = {info['match_method']}. A partner below {MATCH_BAR} is shown "
         "but not counted; FD axes beyond the 67 FDt axes have no partner.",
         "- **shared word**: a lower-case word token (s38c tokenizer, top-5 per channel: captions 5, regions 5, direction 5) "
         "found in two or more channels, shown as `word (number of channels) <- one verbatim carrier term per channel`; "
         "'(+n)' = n more carriers; at most 4 words per pole here, every word and carrier is in the parquet. It is an "
         "agreement count only, not a name.",
         "- **bar**: the highest containment bar at which the axis is inside the discovered prefix (higher = more stable; "
         "0.95 is the highest bar tested, 0.5 the floor).",
         "- **main-only-model share**: per captions term, the share of its vocabulary frame counts that come from the two "
         "caption families only the main store has (gemma4_26b, qwen35). Shown, never used to drop a term.",
         "- " + NULL_NOTE.format(prev=_f(info.get("movable_prev"), "{:.1%}"), now=_f(info.get("movable_now"), "{:.1%}")), "",
         "## Headline", "",
         f"- Poles with a word shared by all three channels: **{head['poles_with_triangulated_word']}** of {head['poles']} "
         f"(captions before: {head['poles_with_triangulated_word_previous_A']}).",
         f"- Poles where at least two channels share a word: **{head['poles_with_two_plus_channels_agreeing']}** "
         f"(captions before: {head['poles_with_two_plus_channels_agreeing_previous_A']})."]
    if depth_head:
        dd = depth_head["depths"]
        L.append(f"- At s38c's list depths (captions top-{dd['A']}, regions top-{dd['B']}, direction top-{dd['C']}): "
                 f"{depth_head['poles_with_triangulated_word']} poles with a word in all three (captions before: "
                 f"{depth_head['poles_with_triangulated_word_previous_A']}). For comparison with triangulation_FDt only; "
                 "the top-5 counts above are the sheet's rule.")
    L += [f"- FD axes unmatched to FDt: **{head['fd_axes_unmatched_to_fdt']}** of {info['K']} "
          f"({head['fd_axes_no_partner']} without a partner, {head['fd_axes_below_bar']} below {MATCH_BAR}).",
          f"- Poles whose captions top-5 changed with the refresh: {head['poles_with_A_top5_changed']} "
          f"(mean kept {_f(head['mean_A_top5_kept'])} of 5); model-matched: "
          f"{head['poles_with_A_top5_changed_model_matched']} (mean kept {_f(head['mean_A_top5_kept_model_matched'])} of 5).",
          f"- Terms in the captions outside the fixed vocabulary (reported, not added): "
          f"{oov.get('n_distinct_terms_outside_vocabulary', 0):,} distinct; "
          f"{oov.get('n_outside_terms_on_ge_floor_frames_new_rows', 0):,} reach {oov.get('floor', 50)} frames in the new rows; "
          f"{_f(oov.get('outside_share_of_frame_term_pairs'), '{:.1%}')} of frame-term pairs.", "",
          "## Names", "",
          "| FD axis | pole | captions, refreshed | regions | direction (FDt axis, pole, r) | shared word (agreement count only; not a name) |",
          "|---|---|---|---|---|---|"]
    for r in rows:
        if r["fdt_axis"] is None:
            mt = "no partner"
        else:
            mt = (f"{_md_cell(r['C'])} (FDt-{r['fdt_axis']} {r['fdt_pole']}, r {r['match_r']:+.2f}"
                  + (")" if r["C_used"] else f", below {MATCH_BAR}: not counted)"))
        L.append(f"| {r['axis']} | {r['pole']} | {_md_cell(r['A_refreshed'])} | {_md_cell(r['B'])} | {mt} | "
                 f"{_sw_cell(r['shared_words'])} |")
    L += ["", "## Detail", "",
          "| FD axis | pole | bar | captions, before | kept of 5 | main-only-model share (refreshed top-5) | "
          "capture-class terms | pole frames: main · regional · lineages · lineage-atoms | outside selection | "
          "caption models, pole / rest | terms per frame, pole / rest | pole edge score, before → refreshed |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        c = r.get("composition") or {}
        bs = c.get("by_store", {})
        L.append(f"| {r['axis']} | {r['pole']} | {_f(r['bar'])} | {_md_cell(r['A_previous'])} | {r['A_kept']} | "
                 f"{_shares_cell(r['A_refreshed_main_only_model_share'])} | {_md_cell(r['capture_class_terms'])} | "
                 f"{' · '.join(f'{bs.get(s, 0):,}' for s in STORE_NAMES)} ({_f(r.get('fd_atoms_share_pole'), '{:.0%}')} lineage-atoms) | "
                 f"{_f(r.get('outside_selection_share_pole'), '{:.1%}')} | "
                 f"{_f(r.get('mean_caption_models_pole'))} / {_f(r.get('mean_caption_models_rest'))} | "
                 f"{_f(r.get('mean_terms_pole'), '{:.1f}')} / {_f(r.get('mean_terms_rest'), '{:.1f}')} | "
                 f"{_f(r.get('edge_score_previous'), '{:+.3f}')} → {_f(r.get('edge_score'), '{:+.3f}')} |")
    L += ["", "## Captions, model-matched (gemma4 + molmo2 in every store)", "",
          "| FD axis | pole | before | refreshed | kept of 5 | terms per frame pole / rest, before → refreshed |",
          "|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['axis']} | {r['pole']} | {_md_cell(r['A_previous_mm'])} | {_md_cell(r['A_refreshed_mm'])} | "
                 f"{'' if r['A_kept_mm'] is None else r['A_kept_mm']} | "
                 f"{_f(r.get('mean_terms_pole_mm_previous'), '{:.1f}')} / {_f(r.get('mean_terms_rest_mm_previous'), '{:.1f}')} → "
                 f"{_f(r.get('mean_terms_pole_mm_refreshed'), '{:.1f}')} / {_f(r.get('mean_terms_rest_mm_refreshed'), '{:.1f}')} |")
    L += ["", f"Sources and checksums: {info['meta_path']}."]
    return "\n".join(L) + "\n"


# =============================================================================
# battery
# =============================================================================
TOY_EXTRACTOR = "fb4905d75d1c2f144a7ea7b862b520e88065c405"


def _toy_store(root, name, rows, frames_cols=("image_uid",), ages=None, families=("gemma4", "molmo2"),
               extractor=TOY_EXTRACTOR, frames_uids=None):
    """rows: list of (uid, model, [terms]). Writes cache + provenance + captions (jsonl and DONE.json per
    family) + marker with mtimes in the past (ages in seconds: cache, jsonl/DONE, marker)."""
    import pandas as pd
    d = os.path.join(root, name)
    os.makedirs(os.path.join(d, "captions"), exist_ok=True)
    df = pd.DataFrame({"image_uid": [r[0] for r in rows], "model": [r[1] for r in rows], "lang": "en",
                       "terms": [sorted(r[2]) for r in rows]})
    df.to_parquet(os.path.join(d, "caption_terms_cache.parquet"), index=False)
    json.dump({"n_rows": len(df), "extractor_sha1": extractor}, open(os.path.join(d, "caption_terms_cache.provenance.json"), "w"))
    fu = sorted(set(df.image_uid)) if frames_uids is None else sorted(frames_uids)
    fr = pd.DataFrame({c: fu for c in frames_cols})
    fr.to_parquet(os.path.join(d, "frames.parquet"), index=False)
    now = time.time()
    a_cache, a_jsonl, a_mk = ages or (7200, 9000, 7000)
    for fam in families:
        for suf, body in ((".jsonl", "{}\n"), (".DONE.json", json.dumps({"model": fam, "n_captions": 1}))):
            p = os.path.join(d, "captions", f"arm-empty_{fam}{suf}")
            open(p, "w").write(body)
            os.utime(p, (now - a_jsonl, now - a_jsonl))
    open(os.path.join(d, "TARGETED_CAPTIONS_DONE.marker"), "w").close()
    os.utime(os.path.join(d, "caption_terms_cache.parquet"), (now - a_cache, now - a_cache))
    os.utime(os.path.join(d, "TARGETED_CAPTIONS_DONE.marker"), (now - a_mk, now - a_mk))
    return d


def _expect_refusal(fn):
    try:
        fn()
    except Refused as e:
        return str(e)
    return None


def run_battery():
    import pandas as pd
    from scipy import sparse
    t_start = time.time()
    os.makedirs(BATTERY_DIR, exist_ok=True)
    toy = os.path.join(BATTERY_DIR, "toy")
    if os.path.isdir(toy):
        shutil.rmtree(toy)
    os.makedirs(toy)
    gates, res = {}, {}
    rng = np.random.default_rng(BSEED)

    # (a) channel-A path: planted pole terms recovered; exact identity with the dense s38 path; resume
    F, V, K, per_block = 3000, 250, 3, 30
    b_of = np.arange(F) // per_block
    xy = np.stack([(b_of % 10) * 5000.0 + 2500 + rng.uniform(-2000, 2000, F),
                   (b_of // 10) * 5000.0 + 2500 + rng.uniform(-2000, 2000, F)], 1)
    blocks = S38.blocks5(xy)
    zipf = 1.0 / np.arange(1, V + 1) ** 0.8
    Pd = (rng.random((F, V)) < (0.3 * zipf / zipf.max() + 0.01)[None, :]).astype(np.float32)
    Sc = rng.standard_normal((F, K)).astype(np.float32)
    k_pole = max(S38.POLE_MIN, int(S38.POLE_Q * F))
    t_pos, t_neg = 137, 211
    top0 = np.argsort(Sc[:, 0])[-k_pole:]
    bot1 = np.argsort(Sc[:, 1])[:k_pole]
    Pd[top0, t_pos] = (rng.random(k_pole) < 0.8)
    Pd[bot1, t_neg] = (rng.random(k_pole) < 0.8)
    vocab = np.array([f"term{i:03d}" for i in range(V)], dtype=object)
    is_cap = np.zeros(V, bool); is_cap[[3, 5]] = True
    Ps = SparseRows(sparse.csr_matrix(Pd))
    prior_s = prior_rule(Ps)
    prior_d = np.maximum(np.asarray(Pd.mean(0)).ravel(), 1e-5); prior_d /= prior_d.sum()
    gates["a_prior_bit_identical"] = bool(prior_s.dtype == prior_d.dtype and np.array_equal(prior_s, prior_d))
    w = rng.random(F) < 0.1
    gates["a_adapter_rowsum_exact"] = bool(np.array_equal(Ps[w].sum(0), Pd[w].sum(0)) and np.array_equal(Ps[~w].sum(0), Pd[~w].sum(0))
                                           and Ps[w].sum(0).dtype == np.float32 and Ps[w].sum(0).ndim == 1)
    ident = {"toy": 1}
    ref = {}
    rng_d = np.random.default_rng(S38.SEED)
    for k in range(K):                                   # the pinned s38 function on the DENSE presence
        ref[k] = S38.pole_terms_channel_a(Pd, Sc[:, k], blocks, prior_d, rng_d, k_pole, vocab=vocab, is_capture=is_cap)
    got = run_axes(Ps, Sc, blocks, prior_s, vocab, is_cap, k_pole, K, os.path.join(toy, "ck_full"), ident)
    same = all(np.array_equal(got[k][p]["_full"][0], ref[k][p]["_full"][0]) and np.array_equal(got[k][p]["_full"][1], ref[k][p]["_full"][1])
               and got[k][p]["top"] == ref[k][p]["top"] and got[k][p]["n_sig"] == ref[k][p]["n_sig"]
               for k in range(K) for p in ("pos", "neg"))
    gates["a_adapter_equals_dense_s38_path"] = bool(same)
    tp = got[0]["pos"]["top"][0]; tn = got[1]["neg"]["top"][0]
    gates["a_planted_pos_term_top_and_sig"] = bool(tp["term"] == vocab[t_pos] and tp["sig"])
    gates["a_planted_neg_term_top_and_sig"] = bool(tn["term"] == vocab[t_neg] and tn["sig"])
    null_sig = sum(x["sig"] for k in (2,) for p in ("pos", "neg") for x in got[k][p]["top"])
    gates["a_unplanted_axis_quiet"] = bool(null_sig <= 1)
    res["a"] = {"planted_pos": tp, "planted_neg": tn, "sig_on_unplanted_axis": int(null_sig), "k_pole": k_pole}
    part = run_axes(Ps, Sc, blocks, prior_s, vocab, is_cap, k_pole, K, os.path.join(toy, "ck_resume"), ident, stop_after=1)
    resumed = run_axes(Ps, Sc, blocks, prior_s, vocab, is_cap, k_pole, K, os.path.join(toy, "ck_resume"), ident)
    gates["a_resume_bit_identical"] = bool(part is None and all(
        np.array_equal(resumed[k][p]["_full"][0], got[k][p]["_full"][0]) and np.array_equal(resumed[k][p]["_full"][1], got[k][p]["_full"][1])
        for k in range(K) for p in ("pos", "neg")))
    gates["a_checkpoint_identity_refused"] = _expect_refusal(lambda: run_axes(
        Ps, Sc, blocks, prior_s, vocab, is_cap, k_pole, K, os.path.join(toy, "ck_resume"), {"toy": 2})) is not None
    log(f"(a) channel A: planted {tp['term']} (z {tp['z']}) / {tn['term']} (z {tn['z']}); adapter == dense s38 path: {same}")

    # (b) fixed vocabulary: refusal on any sha mismatch; main-only-model share per term
    vp, mp = os.path.join(toy, "vocabulary.parquet"), os.path.join(toy, "vocabulary_meta.json")
    tv = ["sky", "road", "tree", "mountain lake"]
    pd.DataFrame({"term": tv, "n_frames": [9, 8, 7, 6], "term_id": np.arange(4)}).to_parquet(vp, index=False)
    sha = S38B.vocab_sha1(tv)
    json.dump({"vocab_sha1": sha}, open(mp, "w"))
    ok_terms, _ = load_fixed_vocab(vp, mp, pinned=sha)
    gates["b_fixed_vocab_accepts_pinned"] = list(ok_terms) == tv and sha == S37.vocab_sha(pd.DataFrame({"term": tv}))
    gates["b_refuses_other_pinned_sha"] = _expect_refusal(lambda: load_fixed_vocab(vp, mp, pinned=VOCAB_SHA1)) is not None
    pd.DataFrame({"term": ["road", "sky", "tree", "mountain lake"], "n_frames": [9, 8, 7, 6], "term_id": np.arange(4)}).to_parquet(vp, index=False)
    gates["b_refuses_resorted_vocabulary"] = _expect_refusal(lambda: load_fixed_vocab(vp, mp, pinned=sha)) is not None
    pd.DataFrame({"term": tv, "n_frames": [9, 8, 7, 6], "term_id": np.arange(4)}).to_parquet(vp, index=False)
    json.dump({"vocab_sha1": "0" * 40}, open(mp, "w"))
    gates["b_refuses_meta_mismatch"] = _expect_refusal(lambda: load_fixed_vocab(vp, mp, pinned=sha)) is not None
    vsh = main_only_model_share(pd.DataFrame({"term": ["fir", "road"], "n_gemma4": [1, 5], "n_gemma4_26b": [4, 5],
                                              "n_molmo2": [1, 5], "n_qwen35": [4, 5]}))
    gates["b_main_only_model_share"] = vsh == {"fir": 0.8, "road": 0.5}

    # (c) store precedence + dedup, model filter, pools, manifest filter, out-of-vocabulary counting, old-row identity
    terms_c = np.array(["a", "b", "c", "d"], dtype=object)
    man = pd.Index(["u1", "u2", "u3", "u4", "u5"])
    s1 = _toy_store(toy, "main", [("u1", "gemma4", ["a", "b", "zz"]), ("u1", "molmo2", ["b", "c"]),
                                  ("u2", "gemma4", ["a"]), ("u3", "molmo2", ["c", "oov1"])])
    s2 = _toy_store(toy, "regional_atoms", [("u2", "gemma4", ["d", "oov2"]), ("u3", "gemma4", ["d"]),
                                            ("u4", "gemma4", ["a", "d", "oov1"]), ("u4", "molmo2", ["a"]), ("u9", "gemma4", ["a"])])
    # u9 is not a manifest frame: 1 of 4 uids fails the map -> a permissive map rate for this toy only
    specs = [{"name": "main", "cache": os.path.join(s1, "caption_terms_cache.parquet")},
             {"name": "regional_atoms", "cache": os.path.join(s2, "caption_terms_cache.parquet")}]
    bp = build_presence(specs, terms_c, man, old_uids={"u1", "u2", "u3"}, floor=2, batch_rows=2, min_map_rate=0.5)
    Pc = bp["P"].toarray()
    want = {"u1": [1, 1, 1, 0], "u2": [1, 0, 0, 0], "u3": [0, 0, 1, 0], "u4": [1, 0, 0, 1]}
    gates["c_first_store_wins_dedup"] = bool(list(bp["uids"]) == ["u1", "u2", "u3", "u4"]
                                             and all(list(Pc[i]) == want[u] for i, u in enumerate(bp["uids"])))
    ps = bp["per_store"]
    gates["c_counts"] = bool(ps["main"]["rows_added"] == 3 and ps["regional_atoms"]["rows_added"] == 1
                             and ps["regional_atoms"]["held_by_earlier_store"] == 2 and ps["regional_atoms"]["not_in_7b_manifest"] == 1
                             and list(bp["row_store"]) == [0, 0, 0, 1] and list(bp["row_n_models"]) == [2, 1, 1, 2])
    gates["c_outside_terms_counted_not_added"] = bool(bp["P"].shape[1] == 4 and bp["oov"]["n_distinct_terms_outside_vocabulary"] == 2
                                                      and bp["oov"]["n_outside_terms_on_ge_floor_frames_all_rows"] == 1
                                                      and bp["oov"]["n_outside_terms_on_ge_floor_frames_new_rows"] == 0)
    gates["c_crop_uids_refused_by_manifest_map"] = _expect_refusal(lambda: build_presence(
        specs, terms_c, man, floor=2)) is not None                              # u9 -> 75 % mapped < 99 %
    # model filter: same frames (precedence on ALL uids), rows = the kept families only
    bm = build_presence(specs, terms_c, man, old_uids={"u1", "u2", "u3"}, floor=2, batch_rows=2, min_map_rate=0.5,
                        models=("gemma4",), count_oov=False)
    Pm = bm["P"].toarray()
    want_m = {"u1": [1, 1, 0, 0], "u2": [1, 0, 0, 0], "u3": [0, 0, 0, 0], "u4": [1, 0, 0, 1]}
    gates["c_model_filter_same_frames"] = bool(list(bm["uids"]) == list(bp["uids"]) and list(bm["row_store"]) == list(bp["row_store"]))
    gates["c_model_filter_rows_and_precedence"] = bool(all(list(Pm[i]) == want_m[u] for i, u in enumerate(bm["uids"]))
                                                       and list(bm["row_n_models"]) == [1, 1, 0, 1]
                                                       and bm["per_store"]["main"]["models_used"] == ["gemma4"])
    # pools: current-selection keeps only frames in the store's frames.parquet; precedence among those
    sels = {"main": pd.Index(["u1", "u2"]), "regional_atoms": pd.Index(["u3", "u4"])}
    bs_ = build_presence(specs, terms_c, man, selections=sels, old_uids={"u1", "u2", "u3"}, floor=2, batch_rows=2,
                         min_map_rate=0.5, pool="current-selection")
    Pcs = bs_["P"].toarray()
    want_s = {"u1": [1, 1, 1, 0], "u2": [1, 0, 0, 0], "u3": [0, 0, 0, 1], "u4": [1, 0, 0, 1]}
    gates["c_pool_current_selection"] = bool(list(bs_["uids"]) == ["u1", "u2", "u3", "u4"]
                                             and all(list(Pcs[i]) == want_s[u] for i, u in enumerate(bs_["uids"]))
                                             and list(bs_["row_store"]) == [0, 0, 1, 1]
                                             and bs_["per_store"]["main"]["rows_dropped_outside_selection"] == 1)
    ba_ = build_presence(specs, terms_c, man, selections=sels, old_uids={"u1", "u2", "u3"}, floor=2, batch_rows=2, min_map_rate=0.5)
    gates["c_counts_by_models_and_selection"] = bool(
        ba_["per_store"]["main"]["rows_by_caption_models_and_selection"] == {"1 caption models, in selection": 1,
                                                                              "1 caption models, outside selection": 1,
                                                                              "2 caption models, in selection": 1}
        and list(ba_["row_in_selection"]) == [True, True, False, True])
    gates["c_pool_needs_selection"] = _expect_refusal(lambda: build_presence(
        specs, terms_c, man, pool="current-selection", min_map_rate=0.5)) is not None
    gates["c_required_family_missing_refused"] = _expect_refusal(lambda: build_presence(
        [dict(specs[0], require_models=("gemma4", "qwen35"))], terms_c, man, min_map_rate=0.5)) is not None
    old = build_presence(specs[:1], terms_c, man, floor=2)
    chk = check_old_rows(bp["P"], bp["uids"], old["P"], old["uids"])
    bad = old["P"].tolil(); bad[0, 3] = 1.0
    gates["c_old_rows_identical_and_tamper_refused"] = bool(chk["identical"] and _expect_refusal(
        lambda: check_old_rows(bp["P"], bp["uids"], bad.tocsr(), old["uids"])) is not None)
    info_c = check_store("regional_atoms", s2, allow_stale=True)
    pd.read_parquet(info_c["cache"]).assign(lang="xx").to_parquet(info_c["cache"], index=False)
    gates["c_cache_replaced_during_build_refused"] = _expect_refusal(lambda: verify_caches_unchanged([info_c])) is not None
    res["c"] = {"per_store": ps, "oov": bp["oov"], "model_filtered_per_store": bm["per_store"],
                "current_selection_per_store": bs_["per_store"]}

    # (d) the square-crop store is refused (name, resolved path, crop-level frames table)
    rc_real = _toy_store(os.path.join(toy, "stores_ntfs"), "region_crops", [("r1", "gemma4", ["a"])])
    os.symlink(rc_real, os.path.join(toy, "fd_atoms_link"))
    cropish = _toy_store(toy, "fd_lineages", [("u5", "gemma4", ["a"])], frames_cols=("image_uid", "frame_uid"))
    gates["d_square_crop_refused_by_name"] = _expect_refusal(lambda: check_store("region_crops", rc_real)) is not None
    gates["d_square_crop_refused_by_path"] = _expect_refusal(lambda: check_store("fd_atoms", os.path.join(toy, "fd_atoms_link"))) is not None
    gates["d_crop_level_frames_table_refused"] = _expect_refusal(lambda: check_store("fd_lineages", cropish)) is not None
    gates["d_unknown_store_refused"] = _expect_refusal(lambda: check_store("somewhere", s1)) is not None
    gates["d_region_crops_not_in_allow_list"] = "region_crops" not in STORE_NAMES and all("region_crops" not in p for _, p in STORES)

    # (e) stale / active / incomplete / unmarked caches refused unless --allow-stale; extractor allow-list
    fresh = _toy_store(toy, "fd_atoms", [("u5", "gemma4", ["a"]), ("u5", "molmo2", ["a"])])
    inf = check_store("fd_atoms", fresh) if _expect_refusal(lambda: check_store("fd_atoms", fresh)) is None else None
    gates["e_fresh_store_accepted"] = inf is not None
    gates["e_done_recorded"] = bool(inf and set(inf["done"]) == {"gemma4", "molmo2"}
                                    and all(len(v["sha1"]) == 40 and v["content"]["model"] == f for f, v in inf["done"].items()))
    stale = _toy_store(os.path.join(toy, "stale"), "fd_atoms", [("u5", "gemma4", ["a"])], ages=(9000, 7200, 8000))
    gates["e_stale_cache_refused"] = _expect_refusal(lambda: check_store("fd_atoms", stale)) is not None
    gates["e_allow_stale_overrides"] = _expect_refusal(lambda: check_store("fd_atoms", stale, allow_stale=True)) is None
    active = _toy_store(os.path.join(toy, "active"), "fd_atoms", [("u5", "gemma4", ["a"])], ages=(60, 120, 30))
    gates["e_active_lane_refused"] = _expect_refusal(lambda: check_store("fd_atoms", active)) is not None
    nomk = _toy_store(os.path.join(toy, "nomarker"), "fd_atoms", [("u5", "gemma4", ["a"])])
    os.remove(os.path.join(nomk, "TARGETED_CAPTIONS_DONE.marker"))
    gates["e_missing_done_marker_refused"] = _expect_refusal(lambda: check_store("fd_atoms", nomk)) is not None
    nodone = _toy_store(os.path.join(toy, "nodone"), "fd_atoms", [("u5", "gemma4", ["a"])])
    os.remove(os.path.join(nodone, "captions", "arm-empty_gemma4.DONE.json"))
    gates["e_jsonl_without_done_refused"] = _expect_refusal(lambda: check_store("fd_atoms", nodone)) is not None
    onefam = _toy_store(os.path.join(toy, "onefam"), "fd_atoms", [("u5", "molmo2", ["a"])], families=("molmo2",))
    gates["e_required_family_missing_refused"] = _expect_refusal(lambda: check_store("fd_atoms", onefam)) is not None
    donenew = _toy_store(os.path.join(toy, "donenew"), "fd_atoms", [("u5", "gemma4", ["a"])], ages=(7200, 9000, 7000))
    dp = os.path.join(donenew, "captions", "arm-empty_gemma4.DONE.json")
    os.utime(dp, (time.time() - 3600, time.time() - 3600))
    gates["e_done_newer_than_cache_refused"] = _expect_refusal(lambda: check_store("fd_atoms", donenew)) is not None
    oddext = _toy_store(os.path.join(toy, "oddext"), "fd_atoms", [("u5", "gemma4", ["a"])], extractor="1" * 40)
    gates["e_extractor_not_allowed_refused"] = _expect_refusal(lambda: check_store("fd_atoms", oddext)) is not None
    ovr = check_store("fd_atoms", oddext, allow_extractors=("1" * 40,))
    gates["e_extractor_override_recorded"] = ovr["extractor_override"] == "1" * 40
    json.dump({"n_rows": 999, "extractor_sha1": TOY_EXTRACTOR}, open(os.path.join(fresh, "caption_terms_cache.provenance.json"), "w"))
    gates["e_provenance_mismatch_refused"] = _expect_refusal(lambda: check_store("fd_atoms", fresh)) is not None

    # (f) FD <-> FDt matching recovers a planted permutation with sign flips (streamed == one batch)
    d_, n_, k2, k1 = 48, 20000, 10, 12
    L = rng.standard_normal((d_, d_)) * (0.93 ** np.arange(d_))[None, :] * 3
    X = rng.standard_normal((n_, d_)) @ L.T
    mu_ = X.mean(0)
    B2 = rng.standard_normal((d_, k2))
    perm = rng.permutation(k2); sgn = rng.choice([-1.0, 1.0], k2)
    A1 = np.concatenate([B2[:, perm] * sgn[None, :] + 0.02 * rng.standard_normal((d_, k2)),
                         rng.standard_normal((d_, k1 - k2))], 1)
    # one weak pair, built in the covariance metric: corr(FD 3, FDt perm[3]) = 0.6 exactly (below the bar)
    wv, U = np.linalg.eigh(np.cov(X.T))
    Sh, Shi = (U * np.sqrt(wv)) @ U.T, (U / np.sqrt(wv)) @ U.T
    bw = Sh @ B2[:, perm[3]]; bw /= np.linalg.norm(bw)
    Qw = np.linalg.qr(Sh @ B2)[0]
    e = rng.standard_normal(d_); e -= Qw @ (Qw.T @ e); e /= np.linalg.norm(e)
    A1[:, 3] = sgn[3] * (Shi @ (0.6 * bw + 0.8 * e))
    acc = CorrAcc(k1, k2)
    for s in range(0, n_, 3000):
        acc.add(S38.scores_of(X[s:s + 3000].astype(np.float32), A1.astype(np.float32), mu_),
                S38.scores_of(X[s:s + 3000].astype(np.float32), B2.astype(np.float32), mu_))
    Rm, Rtt, mult = acc.finish()
    S1 = S38.scores_of(X.astype(np.float32), A1.astype(np.float32), mu_)
    S2 = S38.scores_of(X.astype(np.float32), B2.astype(np.float32), mu_)
    Rref = np.corrcoef(np.concatenate([S1, S2], 1).T.astype(np.float64))[:k1, k1:]
    gates["f_streamed_equals_one_batch"] = bool(np.abs(Rm - Rref).max() < 1e-8)
    mt = assign_axes(Rm)
    strong = [i for i in range(k2) if i != 3]
    gates["f_permutation_recovered"] = all(mt[i]["partner"] == int(perm[i]) for i in range(k2))
    gates["f_sign_flips_recovered"] = all(mt[i]["sign"] == int(sgn[i]) for i in range(k2))
    gates["f_strong_pairs_matched"] = all(mt[i]["status"] == "matched" for i in strong)
    gates["f_weak_pair_below_bar"] = mt[3]["status"] == "below bar"
    gates["f_extra_axes_no_partner"] = all(mt[i]["status"] == "no partner" for i in range(k2, k1))
    gates["f_sign_maps_pole"] = pole_map("pos", -1) == "neg" and pole_map("neg", -1) == "pos" and pole_map("pos", 1) == "pos"
    gates["f_match_identity_mismatch_refused"] = (
        _expect_refusal(lambda: check_match_identity({"K": [76, 67], "code_sha": "x"}, {"K": [76, 67], "code_sha": "y"})) is not None
        and _expect_refusal(lambda: check_match_identity({"K": [76, 67]}, {"K": [76, 67]})) is None)
    res["f"] = {"r_matched_min": float(min(abs(mt[i]["r"]) for i in strong)), "r_weak": mt[3]["r"]}

    # (g) sheet logic: s38c tokenizer, carriers, audit, depths, model-matched columns, main-only share
    rule = 'str(t).lower().replace("-", " ").split()) - S38B.STOP'
    gates["g_word_tokenizer_identical_to_s38c"] = (rule in inspect.getsource(S38C.cmd_direction) and rule in inspect.getsource(words)
                                                   and words(["Multi-lane road", "the view"]) == {"multi", "lane", "road"})
    A_new = {0: {"pos": ["snowy mountain", "ski", "glacier", "rock", "car", "piste", "lift"], "neg": ["lake", "shore", "boat", "water", "pier"]},
             1: {"pos": ["forest", "tree", "path", "moss", "fern"], "neg": ["street", "house", "facade", "window", "door"]},
             2: {"pos": ["vineyard", "slope", "terrace", "vine", "wall"], "neg": ["field", "crop", "farm", "barn", "hay"]}}
    A_prev = {0: {"pos": ["ski", "piste", "snow", "lift", "car", "cable"], "neg": ["lake", "shore", "boat", "water", "pier"]}}
    A_new_mm = {0: {"pos": ["ski", "piste", "glacier", "rock", "car"], "neg": ["lake", "shore", "boat", "water", "pier"]}}
    A_prev_mm = {0: {"pos": ["ski", "piste", "snow", "lift", "car"], "neg": ["lake", "shore", "boat", "water", "pier"]}}
    B_ = {0: {"pos": ["snow-covered mountain peak", "ski slope"], "neg": ["calm lake"]},
          1: {"pos": ["dense forest"], "neg": ["old town street"]},
          2: {"pos": ["terraced vineyard"], "neg": ["open farmland"]}}
    C_ = {7: {"pos": ["busy highway"], "neg": ["alpine mountain", "ski resort", "x", "y", "z", "cable car"]},
          8: {"pos": ["forest path"], "neg": ["street"]},
          9: {"pos": ["vineyard terrace"], "neg": ["farm field"]}}
    match = {0: {"partner": 7, "r": -0.9, "sign": -1, "status": "matched"},
             1: {"partner": 8, "r": 0.85, "sign": 1, "status": "matched"},
             2: {"partner": 9, "r": 0.5, "sign": 1, "status": "below bar"}}
    share = {"ski": 0.1, "glacier": 0.9}
    comp_t = {0: {"pos": {"k_pole": 10, "by_store": {"main": 2, "fd_atoms": 5}, "main_share_pole": 0.2, "main_share_rest": 0.1,
                          "mean_terms_pole": 50.0, "mean_terms_rest": 60.0, "edge_score": 1.5, "outside_store_selection": 3,
                          "old_frame_share_pole": 0.3, "mean_caption_models_pole": 2.5, "mean_caption_models_rest": 2.2}}}
    rows = sheet_rows(4, A_new, A_prev, B_, C_, match, ["car"], A_new_mm=A_new_mm, A_prev_mm=A_prev_mm, share=share, comp=comp_t)
    by = {(r["axis"], r["pole"]): r for r in rows}
    gates["g_triangulated_word"] = by[(0, "pos")]["triangulated"] == ["mountain", "ski"] and by[(1, "pos")]["triangulated"] == ["forest"]
    gates["g_sign_flip_takes_other_fdt_pole"] = (by[(0, "pos")]["fdt_pole"] == "neg"
                                                 and by[(0, "pos")]["C"] == ["alpine mountain", "ski resort", "x", "y", "z"])
    gates["g_below_bar_shown_not_triangulated"] = (by[(2, "pos")]["C"] == ["vineyard terrace"] and by[(2, "pos")]["triangulated"] == []
                                                   and by[(2, "pos")]["triangulated_any_partner"] == ["vineyard"]
                                                   and by[(2, "pos")]["n_channel_pairs_agreeing"] == 1)
    gates["g_no_partner_empty_c"] = by[(3, "pos")]["C"] == [] and by[(3, "pos")]["match_status"] == "no partner"
    gates["g_capture_shown_nothing_dropped"] = (by[(0, "pos")]["capture_class_terms"] == ["car"]
                                                and by[(0, "pos")]["A_refreshed"] == A_new[0]["pos"][:TOP_N])
    gates["g_previous_A_side_by_side"] = (by[(0, "pos")]["A_kept"] == 2 and by[(0, "pos")]["triangulated_previous_A"] == ["ski"])
    sw = {s["word"]: s["channels"] for s in by[(0, "pos")]["shared_words"]}
    gates["g_shared_words_verbatim_carriers"] = (
        sw.get("ski") == {"captions": ["ski"], "regions": ["ski slope"], "direction": ["ski resort"]}
        and sw.get("mountain") == {"captions": ["snowy mountain"], "regions": ["snow-covered mountain peak"], "direction": ["alpine mountain"]}
        and all(len(v) >= 2 for v in sw.values())
        and {s["word"] for s in by[(2, "pos")]["shared_words"]} == {"vineyard"}
        and set(by[(2, "pos")]["shared_words"][0]["channels"]) == {"captions", "regions"})
    gates["g_shared_words_audit"] = not audit_shared_words(rows)
    tam = json.loads(json.dumps(rows))
    tam[0]["shared_words"].append({"word": "multi", "channels": {"captions": ["ski"], "regions": ["ski slope"]}})
    gates["g_shared_words_audit_catches_fragment"] = bool(audit_shared_words(tam))
    gates["g_model_matched_columns"] = (by[(0, "pos")]["A_kept_mm"] == 3 and by[(0, "pos")]["A_refreshed_mm"] == A_new_mm[0]["pos"]
                                        and by[(1, "pos")]["A_kept_mm"] is None)
    gates["g_main_only_share_aligned"] = by[(0, "pos")]["A_refreshed_main_only_model_share"] == [None, 0.1, 0.9, None, None]
    gates["g_composition_flattened"] = (by[(0, "pos")]["fd_atoms_share_pole"] == 0.5 and by[(0, "pos")]["outside_selection_share_pole"] == 0.3
                                        and by[(0, "pos")]["edge_score"] == 1.5 and by[(0, "neg")].get("edge_score") is None)
    hd = headline(rows, 4)
    gates["g_headline_counts"] = (hd["poles"] == 8 and hd["poles_with_triangulated_word"] == 3
                                  and hd["fd_axes_unmatched_to_fdt"] == 2 and hd["fd_axes_no_partner"] == 1
                                  and hd["fd_axes_below_bar"] == 1 and hd["poles_with_two_plus_channels_agreeing"] == 5
                                  and hd["poles_with_A_top5_changed_model_matched"] == 1 and hd["poles_model_matched"] == 2
                                  and hd["list_depths"] == {"A": 5, "B": 5, "C": 5})
    dc = depth_counts(4, A_new, A_prev, B_, C_, match, depths={"A": 7, "B": 5, "C": 6})
    dc5 = depth_counts(4, A_new, A_prev, B_, C_, match, depths=DEPTHS_PRIMARY)
    gates["g_depth_counts"] = (dc5["poles_with_triangulated_word"] == hd["poles_with_triangulated_word"]
                               and dc["poles_with_triangulated_word"] == 3 and dc["poles_with_triangulated_word_previous_A"] == 1
                               and depth_counts(4, {0: {"pos": ["lift"]}}, A_prev, B_, C_, match,
                                                depths={"A": 7, "B": 5, "C": 6})["poles_with_triangulated_word"] == 0)
    info_t = {"date": "toy", "n_frames": 10, "pool": "all", "stores": "main 1", "k_pole": 1, "n_dropped": 0, "certify": "PASS",
              "path": "sparse", "n_prev": 5, "prev_at": "x", "extractors": {"main": "e143b2ae", "other": "fb4905d7"}, "c_terms": 3,
              "match_method": "toy", "K": 4, "meta_path": "x", "oov": {}, "movable_prev": 0.5, "movable_now": 0.25, "preview": True}
    md_t = sheet_md(rows, hd, info_t, depth_head=dc)
    gates["g_md_preview_title_and_legend"] = (md_t.startswith("# PREVIEW (raw loading cosine match)") and "**bar**" in md_t
                                              and "## Names" in md_t and "## Detail" in md_t and "A·B" not in md_t
                                              and "ski (3) <- captions: ski; regions: ski slope; direction: ski resort" in md_t)
    p_real, p_prev = sheet_paths("/x", False), sheet_paths("/x", True)
    gates["g_preview_outputs_separate"] = (p_prev[0].endswith("fd76_name_sheet_PREVIEW.parquet") and p_prev[2].endswith("fd76_name_sheet_PREVIEW_meta.json")
                                           and p_prev[3] is None and p_real[3] == REVIEW_MD and "PREVIEW" not in p_real[1])
    res["g"] = {"headline": hd, "depths": dc}

    # (h) chunked scores reproduce the one-batch pole sets on synthetic rows
    Xs = rng.standard_normal((7000, 64)).astype(np.float32)
    As = rng.standard_normal((64, 4)).astype(np.float32); mus = Xs.mean(0, dtype=np.float64)
    rid = rng.permutation(7000)
    s_one, _ = scores_for_rows(rid, As, mus, loader=lambda i: Xs[i])
    s_ch, nch = scores_for_rows(rid, As, mus, loader=lambda i: Xs[i], one_batch_max=1000, chunk=900)
    kp = 700
    gates["h_chunked_scores_same_poles"] = bool(nch > 1 and np.abs(s_one - s_ch).max() < 1e-4 and all(
        set(np.argsort(s_one[:, k])[-kp:]) == set(np.argsort(s_ch[:, k])[-kp:]) for k in range(4)))

    # (i) static audit of this module; emitted terms outside the vocabulary are caught
    aud = S37.o_audit(os.path.abspath(__file__), ["term000"], set(vocab))
    aud_bad = S37.o_audit(os.path.abspath(__file__), ["invented label"], set(vocab))
    gates["i_static_audit_clean"] = bool(aud["static_ok"] and aud["terms_ok"])
    gates["i_outside_term_caught"] = not aud_bad["terms_ok"]

    # (j) caption family identity: same checkpoint / input hash / decoding in every store
    jd = os.path.join(toy, "famid")
    os.makedirs(os.path.join(jd, "logs"), exist_ok=True)
    rv_g, rv_m = "a" * 40, "b" * 40
    open(os.path.join(jd, "serve.sh"), "w").write(f"case x in\n  gemma4)  HF=g/g4;  REV={rv_g}; SEQS=12 ;;\n"
                                                  f"  molmo2)  HF=a/m2;    REV={rv_m}; SEQS=4 ;;\nesac\n")
    open(os.path.join(jd, "logs", "serve_gemma4_targeted.log"), "w").write(f"[x] model=g/g4 rev={rv_g} gpu=0\n")
    dec = '{"do_sample": false}'

    def _fam_store(nm, hdr, inp, fams=("gemma4", "molmo2")):
        sd = os.path.join(jd, nm)
        os.makedirs(os.path.join(sd, "captions"), exist_ok=True)
        for fam in fams:
            with open(os.path.join(sd, "captions", f"arm-empty_{fam}.jsonl"), "w") as f:
                if hdr:
                    f.write(json.dumps({"type": "header", "model": fam, "hf_id": hdr[fam][0], "revision": hdr[fam][1]}) + "\n")
                for i in range(3):
                    f.write('{"type": "caption", "image_uid": "u%d", "model": "%s", "prompt_sha256": "%s", "decode": %s, '
                            '"raw_text": "x \\"prompt_sha256\\": \\"ff\\""}\n' % (i, fam, inp[fam], dec))
        return sd
    good_h = {"gemma4": ("g/g4", rv_g), "molmo2": ("a/m2", rv_m)}
    inp = {"gemma4": "41e2", "molmo2": "c3a5"}
    st_ok = [("main", _fam_store("main", good_h, inp)), ("regional_atoms", _fam_store("ra", None, inp))]
    logs_fmt = (os.path.join(jd, "logs", "serve_{fam}_targeted.log"),)
    fi = caption_family_identity(st_ok, serve_script=os.path.join(jd, "serve.sh"), serve_logs=logs_fmt)
    gates["j_family_identity_consistent"] = (not fi["problems"] and fi["families"]["gemma4"]["input_hash_all_stores"] == ["41e2"]
                                             and fi["families"]["molmo2"]["logs"]["serve_molmo2_targeted.log"] is None)
    st_bad_rev = [("main", _fam_store("main_badrev", {"gemma4": ("g/g4", "c" * 40), "molmo2": good_h["molmo2"]}, inp)),
                  ("regional_atoms", st_ok[1][1])]
    gates["j_other_checkpoint_caught"] = bool(caption_family_identity(st_bad_rev, serve_script=os.path.join(jd, "serve.sh"),
                                                                      serve_logs=logs_fmt)["problems"])
    st_bad_in = [st_ok[0], ("regional_atoms", _fam_store("ra_badin", None, {"gemma4": "41e2", "molmo2": "dddd"}))]
    gates["j_other_input_hash_caught"] = bool(caption_family_identity(st_bad_in, serve_script=os.path.join(jd, "serve.sh"),
                                                                      serve_logs=logs_fmt)["problems"])
    open(os.path.join(jd, "logs", "serve_gemma4_targeted.log"), "a").write(f"[y] model=g/g4 rev={'e' * 40}\n")
    gates["j_other_served_revision_caught"] = bool(caption_family_identity(st_ok, serve_script=os.path.join(jd, "serve.sh"),
                                                                           serve_logs=logs_fmt)["problems"])

    # (k) composition, pole edges and the null's movable share
    Sk = np.array([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0], [6.0], [7.0], [8.0], [9.0]], np.float32)
    rs_k = np.array([0, 0, 0, 1, 1, 3, 3, 3, 0, 3], np.int8)
    nt_k = np.array([10, 10, 10, 20, 20, 30, 30, 30, 10, 30])
    rn_k = np.array([0, 0, 0, 0, 0, 1, 1, 1, 0, 1], bool)
    ins_k = np.array([1, 1, 1, 1, 1, 1, 0, 1, 1, 0], bool)
    cp = pole_composition(Sk, 3, rs_k, nt_k, STORE_NAMES, nmod=np.full(10, 2), insel=ins_k, rownew=rn_k,
                          prev_edge=np.array([[6.5, 2.5]]))
    pk, nk = cp[0]["pos"], cp[0]["neg"]
    gates["k_edges_and_shares"] = (pk["edge_score"] == 7.0 and nk["edge_score"] == 2.0 and pk["edge_score_previous"] == 6.5
                                   and pk["by_store"] == {"main": 1, "regional_atoms": 0, "fd_lineages": 0, "fd_atoms": 2}
                                   and abs(pk["main_share_pole"] - 1 / 3) < 1e-12 and abs(pk["main_share_rest"] - 3 / 7) < 1e-12
                                   and abs(pk["mean_terms_pole"] - 70 / 3) < 1e-12 and pk["outside_store_selection"] == 1
                                   and abs(pk["old_frame_share_pole"] - 1 / 3) < 1e-12 and nk["main_share_pole"] == 1.0
                                   and np.allclose(boundary_scores(Sk, 3), [[7.0, 2.0]]))
    bl = np.array([1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 3])
    mv = null_movable_frame_share(bl)
    gates["k_null_movable_share"] = abs(mv["null_movable_frame_share"] - 6 / 11) < 1e-12 and mv["n_blocks_movable"] == 2

    # (l) guards: dense memory, protected-directory writes, axis counts, pin drift
    gates["l_dense_guard"] = (_expect_refusal(lambda: dense_guard(800_000, 13460, avail=50e9)) is not None
                              and _expect_refusal(lambda: dense_guard(1000, 13460, avail=50e9)) is None)
    sdp = os.path.join(toy, "score_sd.npy")
    np.save(sdp, np.ones(10))
    capp = os.path.join(toy, "capture_terms.txt")
    gates["l_peer_write_guard"] = (_expect_refusal(lambda: guard_peer_writes(12, sd_path=sdp, capture_path=capp)) is not None
                                   and _expect_refusal(lambda: guard_peer_writes(8, sd_path=sdp, capture_path=capp)) is not None)
    open(capp, "w").write("car\n")
    gates["l_peer_write_guard"] = gates["l_peer_write_guard"] and _expect_refusal(lambda: guard_peer_writes(8, sd_path=sdp, capture_path=capp)) is None
    gates["l_axis_counts_checked"] = (_expect_refusal(lambda: check_k(76, 76, 76, 67, 67, 67, 76, 67, (76, 76))) is None
                                      and _expect_refusal(lambda: check_k(76, 75, 76, 67, 67, 67)) is not None
                                      and _expect_refusal(lambda: check_k(76, 76, 76, 67, 66, 67)) is not None
                                      and _expect_refusal(lambda: check_k(76, 76, 76, 67, 67, 67, K_mm=(76, 70))) is not None)
    gates["l_pin_drift_named"] = pins_changed({"a": 1, "b": 2}, {"a": 1, "b": 3, "c": 4}) == ["b", "c"] and pins_changed(pins(), pins()) == []

    shutil.rmtree(toy, ignore_errors=True)
    rep = {"gates": {k: bool(v) for k, v in gates.items()}, "results": res,
           "verdict": "PASS" if all(gates.values()) else "FAIL", "seconds": round(time.time() - t_start, 1),
           "code_sha": code_sha(), "pins": pins(), "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    _atomic_json(rep, os.path.join(BATTERY_DIR, "battery_report.json"), indent=1, default=str)
    for k, v in gates.items():
        log(f"gate {k}: {'PASS' if v else 'FAIL'}")
    log(f"battery verdict: {rep['verdict']} ({sum(gates.values())}/{len(gates)} gates, {rep['seconds']}s)")
    if rep["verdict"] == "PASS":
        _atomic_json({"verdict": "PASS", "code_sha": rep["code_sha"], "pins": rep["pins"], "at": rep["at"]}, MARKER)
        log(f"marker written: {MARKER}")
        return 0
    if os.path.exists(MARKER):
        os.remove(MARKER)
    return 1


# =============================================================================
# real subcommands
# =============================================================================
def _presence_paths(d, stem="presence_capref"):
    return (os.path.join(d, f"{stem}.npz"), os.path.join(d, f"{stem}_rows.npz"), os.path.join(d, f"{stem}_meta.json"))


def mm_presence_paths(cap, which):
    return _presence_paths(os.path.join(cap, MM_DIR), f"presence_{which}_mm")


def cmd_status(a):
    st = marker_status()
    code = "no-marker" if not st["marker_exists"] else ("same" if st["code_same"] else "changed")
    print(f"STATUS s38d_marker={'valid' if st['s38d_marker_valid'] else 'STALE'} "
          f"s38_marker={'valid' if st['s38_marker_valid'] else 'STALE'} code={code} "
          f"peers_changed={','.join(st['changed_pins']) or 'none'}", flush=True)
    return 0


def _write_presence(paths, bp, vsha, meta_extra):
    from scipy import sparse
    pp, rp, mp = paths
    os.makedirs(os.path.dirname(pp), exist_ok=True)
    tmp = pp[:-4] + ".tmp.npz"
    sparse.save_npz(tmp, bp["P"])
    os.replace(tmp, pp)
    _atomic_npz(rp, uids=np.array(bp["uids"], dtype=str), row_store=bp["row_store"], row_n_models=bp["row_n_models"],
                row_in_selection=bp["row_in_selection"], row_new=bp["row_new"], ridx=bp["ridx"].astype(np.int64),
                store_names=np.array(STORE_NAMES))
    meta = {"frame": FRAME, "n_frames": int(bp["P"].shape[0]), "n_terms": int(bp["P"].shape[1]), "nnz": int(bp["P"].nnz),
            "vocab_sha1": vsha, "models": bp["models"], "pool": bp["pool"], "per_store": bp["per_store"],
            "presence_file_sha1": file_sha1(pp), "presence_content_sha1": presence_content_sha1(bp["P"]),
            "rows_file_sha1": file_sha1(rp), "uids_sha1": uids_sha1(bp["uids"]), "code_sha": code_sha(),
            "at": time.strftime("%Y-%m-%dT%H:%M:%S"), **meta_extra}
    _atomic_json(meta, mp, indent=1)
    return meta


def cmd_presence(a):
    import pandas as pd
    import pyarrow.parquet as pq
    from scipy import sparse
    from interrogation import io as iio
    require_marker()
    require_s37_out()
    if a.pool not in POOLS:
        raise Refused("presence needs an explicit --pool all (every captioned frame, s37's rule) or --pool current-selection "
                      "(only frames in each store's current frames.parquet)")
    cap = out_dir()
    terms, vsha = load_fixed_vocab(os.path.join(S37.OUT, "vocabulary.parquet"), os.path.join(S37.OUT, "vocabulary_meta.json"))
    infos = [check_store(n, d, allow_stale=a.allow_stale, allow_extractors=a.allow_extractor or ()) for n, d in STORES]
    if [i["cache"] for i in infos[:2]] != list(S37.TERM_CACHES):
        raise Refused("the first two stores must be S37.TERM_CACHES in order (keeps the existing rows identical)")
    man_p = iio.manifest_path(ANCHOR)
    identity = {"vocab_sha1": vsha, "code_sha": code_sha(), "pool": a.pool, "manifest_sha1": file_sha1(man_p),
                "allowed_extractor_overrides": sorted(a.allow_extractor or []),
                "stores": [{"name": i["name"], "cache_sha1": i["cache_sha1"], "n_rows": i["n_rows"], "cache_mtime": i["cache_mtime"],
                            "extractor_sha1": i["extractor_sha1"],
                            "frames_sha1": file_sha1(i["frames"]) if i["frames"] else None,
                            "done_sha1": {f: v["sha1"] for f, v in i["done"].items()},
                            "stale_overridden": bool(i["stale_overridden"])} for i in infos]}
    paths = {"primary": _presence_paths(cap), "mm-refreshed": mm_presence_paths(cap, "refreshed"),
             "mm-previous": mm_presence_paths(cap, "previous")}
    present = {k: all(os.path.exists(p) for p in v) for k, v in paths.items()}
    if all(present.values()) and all(_read_json(v[2]) and _read_json(v[2]).get("input_identity") == identity for v in paths.values()):
        log(f"presence (primary + model-matched) present for these inputs: {paths['primary'][0]} (skip)")
        return 0
    if any(os.path.exists(v[2]) for v in paths.values()) and not a.rebuild:
        raise Refused("a presence built from other inputs (or another --pool) exists; pass --rebuild to replace it "
                      "(channel-A checkpoints then refuse until --restart)")
    t0 = time.time()
    fam_id = caption_family_identity(STORES)
    if fam_id["problems"]:
        raise Refused("caption families differ between stores: " + "; ".join(fam_id["problems"]))
    log(f"caption families: {fam_id['verdict']}")
    old_meta = json.load(open(os.path.join(S37.OUT, "vocabulary_meta.json")))
    old_uids = old_meta["uids"]
    man = pd.Index(iio.manifest_cols(("image_uid",), ANCHOR)["image_uid"].to_numpy())
    sels = {i["name"]: pd.Index(pq.read_table(i["frames"], columns=["image_uid"]).column(0).to_numpy(zero_copy_only=False))
            for i in infos if i["frames"]}
    log(f"building the refreshed presence (pool {a.pool}) over {[i['name'] for i in infos]} on the fixed vocabulary "
        f"{vsha[:8]} ({len(terms):,} terms)")
    specs = [{"name": i["name"], "cache": i["cache"], "require_models": REQUIRED_FAMILIES[i["name"]]} for i in infos]
    bp = build_presence(specs, terms, man, selections=sels, old_uids=set(old_uids), pool=a.pool)
    old_path = os.path.join(S37.OUT, "presence.npz")
    chk = check_old_rows(bp["P"], bp["uids"], sparse.load_npz(old_path), old_uids)
    log("building the model-matched presences (gemma4 + molmo2 in every store; same frames)")
    mm_new = build_presence([dict(s) for s in specs], terms, man, selections=sels, old_uids=set(old_uids), pool=a.pool,
                            models=MM_MODELS, count_oov=False)
    mm_prev = build_presence([dict(s) for s in specs[:2]], terms, man, selections=sels, old_uids=set(old_uids), pool="all",
                             models=MM_MODELS, count_oov=False)
    if list(mm_new["uids"]) != list(bp["uids"]):
        raise Refused("internal: the model-matched refreshed presence has other frames than the primary one")
    if list(mm_prev["uids"]) != list(old_uids):
        raise Refused("internal: the model-matched previous presence is not the original frame set")
    chk_mm = check_old_rows(mm_new["P"], mm_new["uids"], mm_prev["P"], mm_prev["uids"])
    verify_caches_unchanged(infos)
    for b_ in (bp, mm_new, mm_prev):
        b_["ridx"] = man.get_indexer(pd.Index(b_["uids"]))
        if (b_["ridx"] < 0).any():
            raise Refused("internal: a presence frame is not in the manifest")
    extractors = {i["name"]: i["extractor_sha1"] for i in infos}
    common = {"input_identity": identity, "manifest": {"path": man_p, "sha1": identity["manifest_sha1"]},
              "extractor_sha1_by_store": extractors,
              "extractor_note": ("term extraction differs between stores and is not matched by any arm: main "
                                 f"{extractors['main'][:8]}, the other stores {extractors['regional_atoms'][:8]}"),
              "caption_family_identity": fam_id,
              "stores": [{k: v for k, v in i.items() if k != "frames"} for i in infos], "excluded_stores": EXCLUDED}
    m_prev = _write_presence(paths["mm-previous"], mm_prev, vsha, {
        **common, "arm": "mm-previous", "old_presence_frames": True,
        "precedence": "main then regional_atoms (the original 125,936 frames); rows = gemma4 + molmo2 captions only"})
    m_new = _write_presence(paths["mm-refreshed"], mm_new, vsha, {
        **common, "arm": "mm-refreshed", "rows_of_original_frames_equal_mm_previous": chk_mm,
        "frames_equal_primary_uids_sha1": uids_sha1(bp["uids"]),
        "precedence": "as the primary presence (decided on ALL captions); rows = gemma4 + molmo2 captions only"})
    meta = _write_presence(paths["primary"], bp, vsha, {
        **common, "arm": "primary",
        "precedence": "stores in the listed order; a frame keeps all its captions from the first store holding it "
                      "(s37 cmd_vocab rule); row = union of its terms over that store's caption models; rows = uids sorted",
        "outside_vocabulary": bp["oov"],
        "old_presence": {"path": old_path, "file_sha1": file_sha1(old_path), "n_rows": len(old_uids), **chk},
        "model_matched_meta_sha1": {"mm-previous": file_sha1(paths["mm-previous"][2]), "mm-refreshed": file_sha1(paths["mm-refreshed"][2])}})
    ps = bp["per_store"]
    log(f"DONE presence (pool {a.pool}): {meta['n_frames']:,} frames x {meta['n_terms']:,} terms (nnz {meta['nnz']:,}); rows added "
        f"per store { {k: v['rows_added'] for k, v in ps.items()} }; outside the vocabulary: "
        f"{bp['oov']['n_distinct_terms_outside_vocabulary']:,} distinct terms, "
        f"{bp['oov']['n_outside_terms_on_ge_floor_frames_new_rows']:,} on >= {bp['oov']['floor']} new frames (reported, not added); "
        f"existing {chk['n_rows_checked']:,} rows identical; model-matched {m_new['n_frames']:,} / {m_prev['n_frames']:,} frames "
        f"({time.time() - t0:.0f}s)")
    return 0


def load_presence(paths):
    from scipy import sparse
    pp, rp, mp = paths
    for p in (pp, rp, mp):
        if not os.path.exists(p):
            raise Refused(f"{p} missing: run `presence` first")
    meta = json.load(open(mp))
    if meta.get("vocab_sha1") != VOCAB_SHA1:
        raise Refused(f"presence built for vocabulary {str(meta.get('vocab_sha1'))[:8]}, pinned {VOCAB_SHA1[:8]}")
    if file_sha1(pp) != meta["presence_file_sha1"] or file_sha1(rp) != meta["rows_file_sha1"]:
        raise Refused("presence files do not match the checksums in their meta")
    P = sparse.load_npz(pp).tocsr()
    rows = dict(np.load(rp))
    if P.shape != (meta["n_frames"], meta["n_terms"]) or uids_sha1(rows["uids"]) != meta["uids_sha1"]:
        raise Refused("presence shape or uid order does not match its meta")
    return P, rows, meta


def _certify_marker():
    return os.path.join(out_dir(), "certify", "WRAPPER_IDENTITY_CERTIFIED.marker")


def certify_valid():
    mk = _certify_marker()
    if not os.path.exists(mk):
        return False
    m = json.load(open(mk))
    return m.get("verdict") == "PASS" and m.get("code_sha") == code_sha() and m.get("pins") == pins()


def _original_pool():
    """The original 125,936-frame pool: uids, manifest rows (ok only) and its old presence."""
    old_uids = json.load(open(os.path.join(S37.OUT, "vocabulary_meta.json")))["uids"]
    ridx = _manifest_ridx(old_uids)
    return old_uids, ridx, ridx >= 0


def cmd_certify(a):
    """Identity arm: the wrapper on the ORIGINAL presence (S37.OUT/presence.npz, 125,936 frames) must
    reproduce FD/channel_a_full.npz (z and p, every pole, every term) and FD/pole_terms.json exactly."""
    from scipy import sparse
    require_marker()
    require_s37_out()
    if not S38.marker_valid():
        raise Refused("s38 battery marker missing/stale (the pinned channel-A statistic is not certified)")
    if certify_valid():
        log(f"wrapper identity already certified for this code: {_certify_marker()} (skip)")
        return 0
    work = os.path.join(out_dir(), "certify")
    os.makedirs(work, exist_ok=True)
    terms, vsha = load_fixed_vocab(os.path.join(S37.OUT, "vocabulary.parquet"), os.path.join(S37.OUT, "vocabulary_meta.json"))
    csr = sparse.load_npz(os.path.join(S37.OUT, "presence.npz")).tocsr()
    uids = json.load(open(os.path.join(S37.OUT, "vocabulary_meta.json")))["uids"]
    t0 = time.time()
    r = channel_a_core(csr, uids, terms, vsha, work, restart=a.restart, tag=" (identity arm, original presence)")
    ref = np.load(frame_path(FRAME, "channel_a_full.npz"), allow_pickle=False)
    ref_pt = json.load(open(frame_path(FRAME, "pole_terms.json")))
    z_same = [[bool(np.array_equal(r["fullz"][k, j], ref["z"][k, j], equal_nan=True)) for j in range(2)] for k in range(r["K"])]
    p_same = [[bool(np.array_equal(r["fullp"][k, j], ref["p"][k, j], equal_nan=True)) for j in range(2)] for k in range(r["K"])]
    dz = float(np.nanmax(np.abs(r["fullz"].astype(np.float64) - ref["z"].astype(np.float64))))
    top_same, rec_same = [], []
    for k in range(r["K"]):
        for pole in ("pos", "neg"):
            mine, theirs = r["poles"][str(k)][pole], ref_pt["poles"][str(k)][pole]
            top_same.append(mine["top"] == theirs["top"])
            rec_same.append(mine["n_sig"] == theirs["n_sig"] and mine["env_share"] == theirs["env_share"])
    gates = {"terms_order_identical": bool(np.array_equal(ref["terms"].astype(str), np.asarray(terms).astype(str))),
             "k_pole_identical": r["k_pole"] == ref_pt["k_pole"], "n_frames_identical": r["n"] == ref_pt["n_caption_frames"],
             "z_bit_identical_all_poles": all(all(x) for x in z_same), "p_bit_identical_all_poles": all(all(x) for x in p_same),
             "top20_identical_all_poles": all(top_same), "n_sig_env_share_identical": all(rec_same)}
    rep = {"gates": gates, "verdict": "PASS" if all(gates.values()) else "FAIL", "max_abs_dz": dz,
           "poles_z_differ": [[k, p] for k in range(r["K"]) for j, p in enumerate(("pos", "neg")) if not z_same[k][j]],
           "poles_p_differ": [[k, p] for k in range(r["K"]) for j, p in enumerate(("pos", "neg")) if not p_same[k][j]],
           "n_top20_differ": int(sum(not x for x in top_same)), "seconds": round(time.time() - t0),
           "null_movable": r["movable"], "scores_file_meta": r["scores_meta"],
           "reference": {"channel_a_full_sha1": file_sha1(frame_path(FRAME, "channel_a_full.npz")),
                         "pole_terms_sha1": file_sha1(frame_path(FRAME, "pole_terms.json")), "pole_terms_at": ref_pt.get("at")},
           "identity": r["identity"], "threads": thread_env(),
           "code_sha": code_sha(), "pins": pins(), "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    _atomic_json(rep, os.path.join(work, "certify_report.json"), indent=1)
    for g, v in gates.items():
        log(f"certify gate {g}: {'PASS' if v else 'FAIL'}")
    if rep["verdict"] == "PASS":
        _atomic_json({"verdict": "PASS", "code_sha": code_sha(), "pins": pins(), "at": rep["at"],
                      "reference": rep["reference"]}, _certify_marker())
        log(f"DONE certify: the wrapper reproduces FD channel A exactly ({rep['seconds']}s); marker {_certify_marker()}")
        return 0
    if os.path.exists(_certify_marker()):
        os.remove(_certify_marker())
    log(f"certify FAILED: max |dz| {dz:.3g}; {len(rep['poles_z_differ'])} poles with z differences, "
        f"{rep['n_top20_differ']} with a different top-20; report {os.path.join(work, 'certify_report.json')}")
    return 1


def arm_spec(arm, cap=None):
    cap = cap or out_dir()
    if arm == "primary":
        return {"presence": _presence_paths(cap), "work": os.path.join(cap, "channel_a_work"), "out": cap, "sfx": "capref"}
    sub = "previous" if arm == "mm-previous" else "refreshed"
    d = os.path.join(cap, MM_DIR, sub)
    return {"presence": mm_presence_paths(cap, sub), "work": os.path.join(d, "work"), "out": d, "sfx": "mm"}


def _certify_pool_scores(K):
    """Scores and movable share of the original pool from the shared score cache (the certify run), or None."""
    from interrogation import io as iio
    old_uids, ridx, ok = _original_pool()
    Sc, _, _ = cached_scores(ridx[ok], K, compute=False)
    mv = null_movable_frame_share(S38.blocks5(iio.lv95(ANCHOR)[ridx[ok]]))
    return (np.asarray(old_uids)[ok], Sc, mv)


def cmd_channel_a(a):
    import pandas as pd
    require_marker()
    require_s37_out()
    if not S38.marker_valid():
        raise Refused("s38 battery marker missing/stale (the pinned channel-A statistic is not certified)")
    if not certify_valid() and not a.without_certify:
        raise Refused("wrapper identity not certified for this code: run `certify` (or pass --without-certify, recorded)")
    cap = out_dir()
    spec = arm_spec(a.arm, cap)
    P, rows, pmeta = load_presence(spec["presence"])
    terms, vsha = load_fixed_vocab(os.path.join(S37.OUT, "vocabulary.parquet"), os.path.join(S37.OUT, "vocabulary_meta.json"))
    if not np.array_equal(_manifest_ridx(rows["uids"]), rows["ridx"]):
        raise Refused("manifest rows of the presence frames changed since `presence`")
    os.makedirs(spec["work"], exist_ok=True)
    t0 = time.time()
    r = channel_a_core(P, rows["uids"], terms, vsha, spec["work"], dense=a.dense, max_rows=a.max_rows, restart=a.restart,
                       tag=f" ({a.arm})")
    ok_rows = np.flatnonzero(r["ok"])
    store_names = [str(s) for s in rows["store_names"]]
    nterms = np.diff(P.indptr)
    rs, rsel, rnm, rnew = (rows["row_store"][ok_rows], rows["row_in_selection"][ok_rows],
                           rows["row_n_models"][ok_rows], rows["row_new"][ok_rows])
    cert_uids, Sc_cert, mv_cert = _certify_pool_scores(r["K"])
    k_pole_cert = max(S38.POLE_MIN, int(S38.POLE_Q * len(cert_uids)))
    prev_edge = boundary_scores(Sc_cert, k_pole_cert) if Sc_cert is not None else None
    comp = pole_composition(r["Sc"], r["k_pole"], rs, nterms[ok_rows], store_names, nmod=rnm, insel=rsel,
                            rownew=rnew, prev_edge=prev_edge)
    comp_prev = None
    if a.arm == "primary" and Sc_cert is not None:
        idx = pd.Index(np.asarray(rows["uids"])).get_indexer(pd.Index(cert_uids))
        if (idx >= 0).all():
            comp_prev = pole_composition(Sc_cert, k_pole_cert, rows["row_store"][idx], nterms[idx], store_names,
                                         nmod=rows["row_n_models"][idx])
    for k in range(r["K"]):
        for pole in ("pos", "neg"):
            r["poles"][str(k)][pole]["composition"] = comp[k][pole]
            if comp_prev is not None:
                r["poles"][str(k)][pole]["composition_previous"] = comp_prev[k][pole]
    mv = {"this_pool": r["movable"], "original_pool": mv_cert}
    note = NULL_NOTE.format(prev=f"{mv_cert['null_movable_frame_share']:.1%}", now=f"{r['movable']['null_movable_frame_share']:.1%}")
    prov = {"arm": a.arm, "presence_meta_sha1": file_sha1(spec["presence"][2]), "presence_file_sha1": pmeta["presence_file_sha1"],
            "presence_content_sha1": pmeta["presence_content_sha1"], "vocab_sha1": vsha, "pool": pmeta.get("pool"),
            "models": pmeta.get("models"),
            "stores": [{k: s[k] for k in ("name", "cache_sha1", "n_rows", "extractor_sha1")} for s in pmeta["stores"]],
            "per_store_rows": {k: v["rows_added"] for k, v in pmeta["per_store"].items()},
            "extractor_note": pmeta.get("extractor_note"),
            "certify": "PASS" if certify_valid() else "bypassed (--without-certify)",
            "s38_marker_valid": True, "path": "dense" if a.dense else "exact sparse row-sum adapter",
            "n_dropped_not_in_manifest": r["n_dropped_not_in_manifest"],
            "null_movable_frame_share": mv, "null_note": note, "edge_previous_from": "certify-run scores (original pool)"
            if prev_edge is not None else "unavailable (certify scores not cached)",
            "code_sha": code_sha(), "pins": pins(), "threads": thread_env()}
    out, sfx = spec["out"], spec["sfx"]
    f_full, f_pt, f_rows, f_meta = (os.path.join(out, f) for f in (f"channel_a_full_{sfx}.npz", f"pole_terms_{sfx}.json",
                                                                   f"pole_rows_{sfx}.npz", f"channel_a_{sfx}_meta.json"))
    _atomic_npz(f_full, z=r["fullz"], p=r["fullp"], poles=np.array(["pos", "neg"]),
                terms=np.asarray(terms).astype(str), vocab_sha1=np.array(vsha), presence_content_sha1=np.array(pmeta["presence_content_sha1"]))
    _atomic_npz(f_rows, rows=r["pole_rows"], poles=np.array(["pos", "neg"]),
                uids=np.asarray(rows["uids"])[ok_rows], presence_content_sha1=np.array(pmeta["presence_content_sha1"]))
    pt = {"frame": FRAME, "K": r["K"], "k_pole": r["k_pole"], "n_caption_frames": r["n"], "n_perm": S38.N_PERM_TERMS,
          "capture_list_status": r["cap_status"], "n_capture_terms_in_vocab": r["n_cap"], "o_audit": r["o_audit"],
          "poles": r["poles"], "provenance": prov, "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    _atomic_json(pt, f_pt, indent=1)
    outs = [f_full, f_pt, f_rows]
    aud = r["o_audit"]
    if a.arm == "primary":
        names = {str(k): {"pos_terms": [x["term"] for x in r["poles"][str(k)]["pos"]["top"][:TOP_N]],
                          "neg_terms": [x["term"] for x in r["poles"][str(k)]["neg"]["top"][:TOP_N]],
                          "pos_z": [x["z"] for x in r["poles"][str(k)]["pos"]["top"][:TOP_N]],
                          "neg_z": [x["z"] for x in r["poles"][str(k)]["neg"]["top"][:TOP_N]], "concepts": None}
                 for k in range(r["K"])}
        emitted = [t for n in names.values() for t in n["pos_terms"] + n["neg_terms"]]
        aud = S37.o_audit(os.path.abspath(__file__), emitted, set(terms))
        f_names = os.path.join(out, "names_capref.json")
        _atomic_json({"frame": FRAME, "K": r["K"], "names": names, "o_audit": aud, "status": "AWAITING USER APPROVAL (prereg §9.3)",
                      "note": note, "source": "pole_terms_capref.json", "vocab_sha1": vsha, "at": time.strftime("%Y-%m-%dT%H:%M:%S")},
                     f_names, indent=1)
        outs.append(f_names)
    _atomic_json({**prov, "identity": r["identity"], "scores_file_meta": r["scores_meta"],
                  "outputs_sha1": {os.path.basename(f): file_sha1(f) for f in outs},
                  "seconds": round(time.time() - t0), "at": time.strftime("%Y-%m-%dT%H:%M:%S")}, f_meta, indent=1)
    log(f"DONE channel-a ({a.arm}): {r['K']} axes x 2 poles on {r['n']:,} frames (k_pole {r['k_pole']:,}); "
        f"null movable share {r['movable']['null_movable_frame_share']:.1%} (original pool {mv_cert['null_movable_frame_share']:.1%}); "
        f"audit {aud} ({time.time() - t0:.0f}s)")
    return 0


def cmd_match(a):
    from interrogation import io as iio
    require_marker()
    cap = out_dir()
    os.makedirs(cap, exist_ok=True)
    rep1 = json.load(open(frame_path(FRAME, "discovery_report.json")))
    rep2 = json.load(open(frame_path(FRAME_C, "discovery_report.json")))
    identity, files = match_identity()
    k1, k2 = identity["K"]
    jp, npp = os.path.join(cap, "fd_fdt_match.json"), os.path.join(cap, "fd_fdt_match.npz")
    if os.path.exists(jp) and os.path.exists(npp) and json.load(open(jp)).get("identity") == identity:
        log(f"match present for these inputs: {jp} (skip)")
        return 0
    rows1, rows2 = np.load(files[f"{FRAME}/rows_7b.npy"]), np.load(files[f"{FRAME_C}/rows_7b.npy"])
    if not np.array_equal(rows1, rows2):
        raise Refused("FD and FDt were derived on different anchor rows: scores are not comparable")
    A1 = np.load(files[f"{FRAME}/axes_{ANCHOR}.npy"])[:, :k1]; mu1 = np.load(files[f"{FRAME}/mu_{ANCHOR}.npy"])
    A2 = np.load(files[f"{FRAME_C}/axes_{ANCHOR}.npy"])[:, :k2]; mu2 = np.load(files[f"{FRAME_C}/mu_{ANCHOR}.npy"])
    srt = np.sort(rows1)
    acc = CorrAcc(k1, k2)
    t0 = time.time()
    for i, s in enumerate(range(0, len(srt), MATCH_CHUNK)):
        X = iio.load_rows(ANCHOR, srt[s:s + MATCH_CHUNK])
        acc.add(S38.scores_of(X, A1, mu1), S38.scores_of(X, A2, mu2))
        if (i + 1) % 5 == 0:
            log(f"  match: {min(s + MATCH_CHUNK, len(srt)):,}/{len(srt):,} rows ({time.time() - t0:.0f}s)")
    Rm, Rtt, mult = acc.finish()
    u1, u2 = A1 / np.linalg.norm(A1, axis=0), A2 / np.linalg.norm(A2, axis=0)
    Rraw = u1.T @ u2
    mt = assign_axes(Rm)
    mt_raw = assign_axes(Rraw)
    for k in mt:
        mt[k]["multiple_r_on_all_fdt"] = float(mult[k])
        mt[k]["bar_fd"] = S38.axis_bar(rep1, k)
        mt[k]["bar_fdt"] = S38.axis_bar(rep2, mt[k]["partner"]) if mt[k]["partner"] is not None else None
        mt[k]["raw_cosine_partner"] = mt_raw[k]["partner"]
        mt[k]["raw_cosine_r"] = mt_raw[k]["r"]
    _atomic_npz(npp, R=Rm, Rtt=Rtt, R_raw_cosine=Rraw, multiple_r=mult)
    st = [mt[k]["status"] for k in mt]
    summ = {"matched": st.count("matched"), "below bar": st.count("below bar"), "no partner": st.count("no partner"),
            "median_abs_r_assigned": float(np.median([abs(mt[k]["r"]) for k in mt if mt[k]["r"] is not None])),
            "same_partner_as_raw_cosine": int(sum(mt[k]["partner"] == mt[k]["raw_cosine_partner"] for k in mt if mt[k]["partner"] is not None))}
    _atomic_json({"method": "correlation of the FD and FDt 7B scores over the shared anchor rows (the cosine of the "
                            "loadings in the 7B data covariance); Hungarian on |r|",
                  "bar": MATCH_BAR, "n_rows": int(acc.n), "K_fd": k1, "K_fdt": k2, "summary": summ,
                  "axes": {str(k): v for k, v in mt.items()}, "identity": identity, "seconds": round(time.time() - t0),
                  "threads": thread_env(), "at": time.strftime("%Y-%m-%dT%H:%M:%S")}, jp, indent=1)
    log(f"DONE match: {summ} ({time.time() - t0:.0f}s)")
    return 0


def _raw_cosine_match():
    k1, k2 = frame_K(FRAME), frame_K(FRAME_C)
    A1 = np.load(frame_path(FRAME, f"axes_{ANCHOR}.npy"))[:, :k1]
    A2 = np.load(frame_path(FRAME_C, f"axes_{ANCHOR}.npy"))[:, :k2]
    Rraw = (A1 / np.linalg.norm(A1, axis=0)).T @ (A2 / np.linalg.norm(A2, axis=0))
    return assign_axes(Rraw)


def _load_arm_terms(path, presence_meta_path, K_expect=None):
    if not os.path.exists(path):
        raise Refused(f"{path} missing: run the corresponding `channel-a --arm`")
    pt = json.load(open(path))
    if pt["provenance"]["vocab_sha1"] != VOCAB_SHA1:
        raise Refused(f"{os.path.basename(path)} was built on another vocabulary")
    if pt["provenance"]["presence_meta_sha1"] != file_sha1(presence_meta_path):
        raise Refused(f"{os.path.basename(path)} was built from another presence than the one on disk")
    return pt


def cmd_sheet(a):
    import pandas as pd
    require_marker()
    preview = a.match_method == "raw-cosine"
    cap = out_dir()
    K_fd, K_fdt = frame_K(FRAME), frame_K(FRAME_C)
    guard_peer_writes(K_fd)
    pt_p = os.path.join(cap, "pole_terms_capref.json")
    pt = _load_arm_terms(pt_p, _presence_paths(cap)[2])
    mm_p = {w: os.path.join(cap, MM_DIR, w, "pole_terms_mm.json") for w in ("previous", "refreshed")}
    mm = {w: _load_arm_terms(mm_p[w], mm_presence_paths(cap, w)[2]) for w in ("previous", "refreshed")}
    pmeta_p = _presence_paths(cap)[2]
    prev = json.load(open(frame_path(FRAME, "pole_terms.json")))
    bj = json.load(open(frame_path(FRAME, "channel_b", "pole_terms_b.json")))
    if bj.get("vocab_alignment", {}).get("vocab_sha1") != VOCAB_SHA1:
        raise Refused("channel B was built on another vocabulary")
    cj = json.load(open(frame_path(FRAME_C, "direction_terms.json")))
    mj = None
    if not preview:
        mp = os.path.join(cap, "fd_fdt_match.json")
        if not os.path.exists(mp):
            raise Refused(f"{mp} missing: run `match` first (or --match-method raw-cosine for a preview)")
        mj = json.load(open(mp))
        check_match_identity(mj.get("identity"), match_identity()[0])
        match = {int(k): v for k, v in mj["axes"].items()}
        method = "correlation of the two axes' 7B scores over the 1,000,000 shared anchor rows"
    else:
        match = _raw_cosine_match()
        method = "raw 7B loading cosine (PREVIEW: not the axis correlation)"
    check_k(pt["K"], bj["K"], K_fd, cj.get("K", -1), len(cj["names"]), K_fdt,
            K_match_fd=mj["K_fd"] if mj else None, K_match_fdt=mj["K_fdt"] if mj else None,
            K_mm=(mm["previous"]["K"], mm["refreshed"]["K"]))
    rep1 = json.load(open(frame_path(FRAME, "discovery_report.json")))
    rep2 = json.load(open(frame_path(FRAME_C, "discovery_report.json")))
    K = int(pt["K"])

    def _terms(src):
        return {k: {p: [x["term"] for x in src["poles"][str(k)][p]["top"]] for p in ("pos", "neg")} for k in range(K)}
    A_new, A_prev, B = _terms(pt), _terms(prev), _terms(bj)
    A_new_mm, A_prev_mm = _terms(mm["refreshed"]), _terms(mm["previous"])
    C = {int(j): {p: [x["term"] for x in cj["names"][j][p]["top"]] for p in ("pos", "neg")} for j in cj["names"]}

    def _comp(src, key="composition"):
        return {k: {p: src["poles"][str(k)][p].get(key) for p in ("pos", "neg")} for k in range(K)}
    comp, comp_prev = _comp(pt), _comp(pt, "composition_previous")
    comp_mm_new, comp_mm_prev = _comp(mm["refreshed"]), _comp(mm["previous"])
    cap_list, _ = S38._capture_list()
    voc = pd.read_parquet(os.path.join(S37.OUT, "vocabulary.parquet"))
    share = main_only_model_share(voc)
    bar_fd = {k: S38.axis_bar(rep1, k) for k in range(K)}
    bar_fdt = {j: S38.axis_bar(rep2, j) for j in C}
    rows = sheet_rows(K, A_new, A_prev, B, C, match, cap_list, bar_fd, bar_fdt, comp, A_new_mm=A_new_mm, A_prev_mm=A_prev_mm,
                      share=share, comp_prev=comp_prev, comp_mm_new=comp_mm_new, comp_mm_prev=comp_mm_prev)
    head = headline(rows, K)
    dhead = depth_counts(K, A_new, A_prev, B, C, match, DEPTHS_S38C)
    bad_words = audit_shared_words(rows)
    if bad_words:
        raise Refused(f"shown shared words not carried by their channels' verbatim terms: {bad_words[:5]}")
    pm = json.load(open(pmeta_p))
    vocab_now = set(voc.term)
    emitted = [t for r in rows for t in r["A_refreshed"] + r["A_previous"] + r["A_refreshed_mm"] + r["A_previous_mm"] + r["B"] + r["C"]]
    aud = S37.o_audit(os.path.abspath(__file__), emitted, vocab_now)
    df = pd.DataFrame(rows)
    for c in ("composition", "shared_words"):
        if c in df:
            df[c] = df[c].map(lambda v: json.dumps(v) if v is not None else None)
    for c in ("A_refreshed", "A_previous", "A_refreshed_mm", "A_previous_mm", "B", "C", "words_AB", "words_AC", "words_BC",
              "words_AC_any_partner", "words_BC_any_partner", "triangulated", "triangulated_any_partner",
              "triangulated_previous_A", "capture_class_terms"):
        df[c] = df[c].map(list)
    for c in ("A_refreshed_main_only_model_share", "A_previous_main_only_model_share"):
        df[c] = df[c].map(lambda v: [np.nan if x is None else float(x) for x in v])
    pq_p, md_p, meta_p, review = sheet_paths(cap, preview)
    if a.no_review_copy:
        review = None
    df.to_parquet(pq_p + ".tmp", index=False)
    os.replace(pq_p + ".tmp", pq_p)
    cm = _read_json(os.path.join(cap, "channel_a_capref_meta.json")) or {}
    mv = pt["provenance"].get("null_movable_frame_share", {})
    ex = pm.get("extractor_sha1_by_store", {})
    info = {"date": time.strftime("%Y-%m-%d"), "n_frames": pt["n_caption_frames"], "k_pole": pt["k_pole"], "K": K,
            "stores": ", ".join(f"{k} {v:,}" for k, v in pt["provenance"]["per_store_rows"].items()),
            "pool": pt["provenance"].get("pool"), "n_dropped": int(cm.get("n_dropped_not_in_manifest", pt["provenance"].get("n_dropped_not_in_manifest", 0))),
            "certify": pt["provenance"]["certify"], "path": pt["provenance"]["path"],
            "n_prev": prev["n_caption_frames"], "prev_at": prev.get("at", "")[:10], "c_terms": cj.get("n_terms", 0),
            "extractors": {"main": ex.get("main", "?"), "other": ex.get("regional_atoms", "?")},
            "match_method": method, "meta_path": os.path.relpath(meta_p, R), "oov": pm.get("outside_vocabulary"),
            "movable_prev": (mv.get("original_pool") or {}).get("null_movable_frame_share"),
            "movable_now": (mv.get("this_pool") or {}).get("null_movable_frame_share"), "preview": preview}
    md = sheet_md(rows, head, info, depth_head=dhead)
    with open(md_p + ".tmp", "w") as f:
        f.write(md)
    os.replace(md_p + ".tmp", md_p)
    meta = {"headline": head, "headline_at_s38c_depths": dhead, "list_depths": {"primary": DEPTHS_PRIMARY, "s38c_comparison": DEPTHS_S38C},
            "word_rule": "s38c tokenizer (lower-case, '-' -> ' ', whitespace split, minus S38B.STOP), top-5 per channel",
            "match_method": method, "preview": preview, "top_n": TOP_N, "o_audit": aud, "shared_words_audit": bad_words,
            "inputs_sha1": {"pole_terms_capref.json": file_sha1(pt_p), "presence_capref_meta.json": file_sha1(pmeta_p),
                            "model_matched/previous/pole_terms_mm.json": file_sha1(mm_p["previous"]),
                            "model_matched/refreshed/pole_terms_mm.json": file_sha1(mm_p["refreshed"]),
                            "FD/pole_terms.json": file_sha1(frame_path(FRAME, "pole_terms.json")),
                            "FD/channel_b/pole_terms_b.json": file_sha1(frame_path(FRAME, "channel_b", "pole_terms_b.json")),
                            "FDt/direction_terms.json": file_sha1(frame_path(FRAME_C, "direction_terms.json")),
                            "vocabulary.parquet": file_sha1(os.path.join(S37.OUT, "vocabulary.parquet")),
                            **({"fd_fdt_match.json": file_sha1(os.path.join(cap, "fd_fdt_match.json"))} if mj else {})},
            "vocab_sha1": {"A_refreshed": pt["provenance"]["vocab_sha1"], "B": bj["vocab_alignment"]["vocab_sha1"],
                           "C (joined by term string)": cj.get("vocab_alignment", {}).get("vocab_sha1")},
            "C_module_sha_then_now": [cj.get("sha"), S38C._sha()], "A_previous_names_json_not_used": "FD/names.json predates the 2026-09-14 channel A (stale)",
            "extractor_note": pm.get("extractor_note"), "null_note": pt["provenance"].get("null_note"),
            "run": {k: info[k] for k in ("pool", "certify", "path", "n_dropped")},
            "outside_vocabulary": pm.get("outside_vocabulary"), "code_sha": code_sha(), "pins": pins(),
            "outputs": {"parquet": os.path.relpath(pq_p, R), "md": os.path.relpath(md_p, R)},
            "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if review:
        os.makedirs(os.path.dirname(review), exist_ok=True)
        with open(review + ".tmp", "w") as f:
            f.write(md)
        os.replace(review + ".tmp", review)
        meta["outputs"]["review_copy"] = os.path.relpath(review, R)
    _atomic_json(meta, meta_p, indent=1)
    log(f"DONE sheet{' (PREVIEW)' if preview else ''}: {head}; at s38c depths {dhead}; {md_p}" + (f" (copy: {review})" if review else ""))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["battery", "status", "presence", "certify", "channel-a", "match", "sheet"])
    ap.add_argument("--pool", choices=list(POOLS), default=None,
                    help="presence (required): 'all' = every captioned frame (s37's rule); 'current-selection' = only frames in "
                         "each store's current frames.parquet. Switching needs --rebuild.")
    ap.add_argument("--allow-stale", action="store_true", help="presence: accept a stale/incomplete store (recorded)")
    ap.add_argument("--allow-extractor", action="append", default=[], metavar="SHA1",
                    help="presence: accept a store whose term extractor is not one the vocabulary was built with (recorded)")
    ap.add_argument("--rebuild", action="store_true", help="presence: replace a presence built from other inputs")
    ap.add_argument("--arm", choices=list(ARMS), default="primary",
                    help="channel-a: primary (registered channel A, refreshed pool), mm-previous / mm-refreshed (model-matched arm)")
    ap.add_argument("--max-rows", type=int, default=MAX_ROWS_DEFAULT, help="channel-a: refuse above this many caption frames")
    ap.add_argument("--dense", action="store_true",
                    help="channel-a: densify P exactly as s38 (rows x 13,460 float32); needs ~2.2 x that + 8 GB available, "
                         "refused below; run only as `_gated_run.sh 90 ...`")
    ap.add_argument("--restart", action="store_true", help="certify/channel-a: discard checkpoints built for other inputs")
    ap.add_argument("--without-certify", action="store_true", help="channel-a: run without the identity arm (recorded)")
    ap.add_argument("--match-method", choices=["score-corr", "raw-cosine"], default="score-corr",
                    help="sheet: raw-cosine writes a separate *_PREVIEW sheet and never the review copy")
    ap.add_argument("--no-review-copy", action="store_true", help="sheet: do not copy the md to v2/review_2026-09-21/")
    a = ap.parse_args()
    fn = {"battery": lambda a: run_battery(), "status": cmd_status, "presence": cmd_presence, "certify": cmd_certify,
          "channel-a": cmd_channel_a, "match": cmd_match, "sheet": cmd_sheet}[a.cmd]
    try:
        return fn(a)
    except Refused as e:
        log(f"REFUSED: {e}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
