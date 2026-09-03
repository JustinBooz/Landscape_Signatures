#!/bin/bash
#
# V2_MILESTONE support (VERIFY-2 (d)2): this driver inherits V2_MILESTONE from
# the environment (exported by _run_wsf_v2.sh for M2/M3; M1 = unsuffixed). All
# python steps route dirs through graph_pipeline.config + interp_common, which
# are milestone-aware — the driver itself only needs to PRESERVE the variable
# (never unset it) and surface it in logs.
if [ -n "${V2_MILESTONE:-}" ]; then
  case "$V2_MILESTONE" in M1|M2|M3) echo "[driver] V2_MILESTONE=$V2_MILESTONE (milestone-scoped outputs)";; *) echo "FATAL: invalid V2_MILESTONE=$V2_MILESTONE (M1|M2|M3)"; exit 1;; esac
fi
# WS3d CAUSAL-ABLATION battery driver — **v2 GENERATION CLONE** (WP6, 2026-07-16;
# clone of _run_ws3d.sh with every path/gate generation-scoped to outputs_v2_7b).
# LANDSCAPE_VARIANT=7b_v2 is exported for EVERY stage; ws3d_causal_ablation.py
# itself routes all artifacts through interp_common (v1 verdicts can never be
# re-emitted as v2 results — the v2 ws3d dir starts empty). v2 pole_terms.json
# must exist BEFORE this battery (preflight-gated); v2 causal verdicts are
# merged into the v2 pole_terms.json ONLY (never the v1 file).
# Strict-sequential runner for graph_pipeline/ws3d_causal_ablation.py —
#   [0] selftest+compile (CPU, baukultur_vpr)
#   [1] plan             (CPU, baukultur_vpr)
#   [2] probe-concepts   (GPU SAM3, vlm_gemma4)
#   [3] localize         (GPU SAM3, vlm_gemma4)
#   [4] embed            (GPU, baukultur_vpr)
#   [5] stats            (CPU, baukultur_vpr)
# Final artifacts: outputs_v2_7b/ws3d/ws3d_causal.json + ws3d_report.md.
#
# QUEUED BEHIND the bidirectional-model chain: launched by _ws3d_waiter.sh
# (unit ws3d-waiter) only when no bidir-* user unit is active and the GPU is
# quiet; every GPU stage additionally gpu_free_wait()s on entry. ONE GPU JOB
# AT A TIME (the 2026-06-08 lesson: parallel GPU lanes caused CUDA-702/OOM).
#
# IDEMPOTENT: every stage re-verifies its ARTIFACT on entry (marker !=
# validated completion) and skips only when the artifact gate passes; a crash
# + systemd relaunch resumes from the last verified artifact. Sub-markers
# outputs_v2_7b/ws3d/.ws3d_NN_<name>.done are informational (the artifact decides).
# Final marker outputs_v2_7b/ws3d/WS3D_DONE.marker is written ONLY after all gates.
#
# Launch (done by the waiter; a manual relaunch uses the same command):
#   systemd-run --user --unit=ws3d-causal-v2 \
#     --working-directory=/home/jubooz/landscape_signatures/graph_pipeline \
#     -p Restart=on-failure -p RestartSec=60 \
#     -p StartLimitIntervalSec=3600 -p StartLimitBurst=4 \
#     -p ManagedOOMPreference=avoid \
#     /usr/bin/bash /home/jubooz/landscape_signatures/graph_pipeline/_run_ws3d_v2.sh
set -u
REPO=/home/jubooz/landscape_signatures
PIPE=$REPO/graph_pipeline
OUT=$PIPE/outputs_v2_7b/ws3d
export LANDSCAPE_VARIANT=7b_v2
export REDUCTION_TAG=native4096
cd "$PIPE" || exit 1
mkdir -p "$OUT"
exec >>"$OUT/ws3d_driver.log" 2>&1
export PYTHONUNBUFFERED=1

# ABSOLUTE conda pythons — never `conda run` inside systemd units.
PY_BAUK=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
PY_VLM=/home/jubooz/anaconda3/envs/vlm_gemma4/bin/python
WS3D=ws3d_causal_ablation.py
NI="ionice -c2 -n7 nice -n10"
THREADS="OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8"
# /usr/bin/grep pinned everywhere: the interactive profile aliases grep to
# ugrep, whose -q/-c exit semantics differ on empty input.
WEBHOOK_URL=$(/usr/bin/grep -E '^WEBHOOK_URL=' "$REPO/.env" 2>/dev/null | head -1 | cut -d= -f2- | tr -d '"' | tr -d "'")

mark(){ echo "[$(date '+%F %T')] $*"; }
post(){ [ -n "${WEBHOOK_URL:-}" ] || return 0; local p
  p=$(python3 -c 'import json,sys;print(json.dumps({"text":sys.argv[1]}))' "$1")
  [ -n "$p" ] || return 0
  curl -s -m 12 -X POST -H 'Content-type: application/json' -d "$p" "$WEBHOOK_URL" >/dev/null 2>&1
  return 0; }
step(){ local n="$1" nm="$2" lf="$3"; shift 3; local t=0 rc=1
  while [ $t -lt "$n" ]; do t=$((t+1)); mark "  START $nm (try $t/$n) -> $lf"
    "$@" >"$lf" 2>&1; rc=$?; mark "  END $nm try $t rc=$rc"
    [ $rc -eq 0 ] && return 0; sleep 60; done; return $rc; }
die(){ mark "FATAL: $1"
  post ":x: ws3d-causal ABORTED at: $1 (see graph_pipeline/outputs_v2_7b/ws3d/ws3d_driver.log + the stage log). systemd Restart resumes from the last verified artifact."
  exit 1; }

# GPU gate: no compute apps besides gnome-remote-desktop AND no active bidir-*
# user unit. Transient nvidia-smi/systemctl failures count as busy (never
# proceed on an unknown state). Debounced: 2 consecutive free checks.
gpu_free_wait(){ local w=0 ok=0 napps nunits aout arc uout urc
  mark "  gpu_free_wait: need 0 compute apps (minus gnome-remote-desktop) + no active bidir-* unit"
  while true; do
    aout=$(/usr/bin/nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null); arc=$?
    if [ $arc -eq 0 ]; then napps=$(printf '%s\n' "$aout" | /usr/bin/grep -vi gnome-remote-desktop | /usr/bin/grep -c '[^[:space:]]')
    else napps="nvidia-smi-error"; fi
    uout=$(systemctl --user list-units 'bidir-*' --state=active,activating --plain --no-legend 2>/dev/null); urc=$?
    if [ $urc -eq 0 ]; then nunits=$(printf '%s\n' "$uout" | /usr/bin/grep -c '[^[:space:]]')
    else nunits="systemctl-error"; fi
    if [ "$napps" = "0" ] && [ "$nunits" = "0" ]; then
      ok=$((ok + 1))
      [ $ok -ge 2 ] && { mark "  gpu_free_wait: GPU free + bidir units quiet (debounced x2) — proceeding"; return 0; }
    else
      ok=0
    fi
    [ $((w % 600)) -eq 0 ] && mark "  …waiting for GPU (compute apps=$napps, active bidir units=$nunits)"
    sleep 60; w=$((w + 60))
  done; }

# ---------------- artifact gates (ABSOLUTE conda python: gates need ---------
# ---------------- pandas/pyarrow; system python3 lacks them) ----------------
plan_ok(){ "$PY_BAUK" - <<'PY'
import json, os, sys
base = "outputs_v2_7b/ws3d"
need = ["plan_arm1.parquet", "plan_arm2.parquet", "plan_meta.json", "sigma.json"]
missing = [f for f in need
           if not os.path.isfile(os.path.join(base, f)) or os.path.getsize(os.path.join(base, f)) == 0]
if missing:
    print(f"[gate] plan: missing/empty {missing}"); sys.exit(1)
try:
    meta = json.load(open(os.path.join(base, "plan_meta.json")))
    json.load(open(os.path.join(base, "sigma.json")))
except Exception as e:
    print(f"[gate] plan: json parse failed: {e}"); sys.exit(1)
n2 = None
if isinstance(meta, dict):
    for k in ("n_arm2_tests", "n_arm2", "arm2_n_tests", "n_tests_arm2"):
        if isinstance(meta.get(k), int):
            n2 = meta[k]; break
    if n2 is None and isinstance(meta.get("arm2"), dict):
        for k in ("n_tests", "n", "count"):
            if isinstance(meta["arm2"].get(k), int):
                n2 = meta["arm2"][k]; break
    if n2 is None and isinstance(meta.get("arm2"), list):
        n2 = len(meta["arm2"])
if n2 is None:  # schema-agnostic fallback: the plan itself
    import pandas as pd
    n2 = len(pd.read_parquet(os.path.join(base, "plan_arm2.parquet")))
    print(f"[gate] plan: arm2 test count taken from plan_arm2.parquet rows = {n2}")
print(f"[gate] plan: arm2 tests = {n2}")
sys.exit(0 if isinstance(n2, int) and n2 > 0 else 1)
PY
}

kept_concepts(){ "$PY_BAUK" - <<'PY' 2>/dev/null
import json
try:
    d = json.load(open("outputs_v2_7b/ws3d/concept_prompts.json"))
except Exception:
    print(0); raise SystemExit
def kept(d):
    if isinstance(d, list):
        return sum(1 for c in d if not isinstance(c, dict) or c.get("kept", True))
    if isinstance(d, dict):
        for k in ("kept", "kept_concepts"):
            if isinstance(d.get(k), list):
                return len(d[k])
        for k in ("concepts", "prompts"):
            v = d.get(k)
            if isinstance(v, list):
                return sum(1 for c in v if not isinstance(c, dict) or c.get("kept", True))
            if isinstance(v, dict):
                return sum(1 for c in v.values() if not isinstance(c, dict) or c.get("kept", True))
        return sum(1 for v in d.values() if not isinstance(v, dict) or v.get("kept", True))
    return 0
print(kept(d))
PY
}
concepts_ok(){ local n; n=$(kept_concepts); n=${n:-0}
  mark "  [gate] concept_prompts.json kept concepts = $n (need >=1)"
  [ "$n" -ge 1 ]; }

masks_ok(){ local nk nm pct
  nk=$(kept_concepts); nk=${nk:-0}
  [ -d "$OUT/masks" ] || { mark "  [gate] localize: masks/ missing"; return 1; }
  nm=$(find "$OUT/masks" -type f -name '*.npz' 2>/dev/null | wc -l)
  [ "$nm" -gt 0 ] || { mark "  [gate] localize: masks/ has no .npz"; return 1; }
  [ "$nk" -ge 1 ] || { mark "  [gate] localize: no kept concepts to compare against"; return 1; }
  pct=$((100 * nm / nk))
  mark "  [gate] localize: $nm mask npz for $nk kept concepts — coverage ${pct}% (need >=50%; never silently thin)"
  [ "$pct" -ge 50 ]; }

embed_ok(){ "$PY_BAUK" - <<'PY'
import glob, json, os, sys
base = "outputs_v2_7b/ws3d"
try:
    m = json.load(open(os.path.join(base, "embed_meta.json")))
except Exception as e:
    print(f"[gate] embed: embed_meta.json parse failed: {e}"); sys.exit(1)
exp = None
if isinstance(m, dict):
    for k in ("n_chunks", "num_chunks", "expected_chunks", "chunks_expected", "n_shards"):
        if isinstance(m.get(k), int):
            exp = m[k]; break
    if exp is None and isinstance(m.get("n_items"), int) and isinstance(m.get("chunk"), int) \
            and m["chunk"] > 0:
        exp = -(-m["n_items"] // m["chunk"])  # ceil(n_items/chunk) — the instrument's schema
files = None
if isinstance(m, dict):
    for k in ("chunk_files", "chunks", "files", "shards"):
        v = m.get(k)
        if isinstance(v, list) and v and all(isinstance(x, str) for x in v):
            files = v; break
        if isinstance(v, list) and v and exp is None:
            exp = len(v)
if files is not None:
    if exp is None:
        exp = len(files)
    missing = [f for f in files
               if not os.path.isfile(os.path.join(base, f)) and not os.path.isfile(f)]
    print(f"[gate] embed: {len(files) - len(missing)}/{exp} listed chunk files present"
          + (f", missing e.g. {missing[:3]}" if missing else ""))
    sys.exit(0 if not missing and len(files) == exp else 1)
if exp is None:
    print("[gate] embed: no chunk count/list found in embed_meta.json — cannot verify"); sys.exit(1)
got, pat = 0, None
for p in ("embed_chunks/*.parquet", "embed_chunks/*.np*", "embeds/*.np*", "chunks/*.np*",
          "embed_chunk_*.np*", "embed_*.np*"):
    g = glob.glob(os.path.join(base, p))
    if g:
        got, pat = len(g), p; break
print(f"[gate] embed: expected {exp} chunks, found {got}"
      + (f" ({pat})" if pat else " (no chunk files matched known patterns)"))
sys.exit(0 if got == exp else 1)
PY
}

stats_ok(){ "$PY_BAUK" - <<'PY'
import json, os, sys
base = "outputs_v2_7b/ws3d"
try:
    d = json.load(open(os.path.join(base, "ws3d_causal.json")))
except Exception as e:
    print(f"[gate] stats: ws3d_causal.json parse failed: {e}"); sys.exit(1)
def entries(x):
    if isinstance(x, dict): return list(x.values())
    if isinstance(x, list): return list(x)
    return []
def a1_entries(d):
    a = d.get("arm1")
    if isinstance(a, dict) and isinstance(a.get("per_axis"), list):
        return a["per_axis"]
    return entries(a)
def a2_concepts(d):
    out = []
    for bat in entries(d.get("arm2")):
        for part in entries(bat):
            if isinstance(part, dict) and isinstance(part.get("concepts"), list):
                out.extend(c for c in part["concepts"] if isinstance(c, dict))
            elif isinstance(part, dict):
                out.append(part)
    return out
a1 = a1_entries(d) if isinstance(d, dict) else []
a2 = a2_concepts(d) if isinstance(d, dict) else []
nv = sum(1 for e in a2 if isinstance(e, dict) and (e.get("verdict") or e.get("result") or e.get("status")))
if nv == 0:
    nv = len(a2)
rep = os.path.join(base, "ws3d_report.md")
rep_ok = os.path.isfile(rep) and os.path.getsize(rep) > 0
print(f"[gate] stats: arm1 entries={len(a1)} (need 32), arm2 verdicts={nv} (need >0), report non-empty={rep_ok}")
sys.exit(0 if len(a1) == 32 and nv > 0 and rep_ok else 1)
PY
}

digest_line(){ "$PY_BAUK" - <<'PY' 2>/dev/null
import json, re
from collections import Counter
d = json.load(open("outputs_v2_7b/ws3d/ws3d_causal.json"))
def entries(x):
    if isinstance(x, dict): return list(x.values())
    if isinstance(x, list): return list(x)
    return []
def verdict(e):
    if not isinstance(e, dict): return ""
    return str(e.get("verdict") or e.get("result") or e.get("status") or "").strip().lower()
def bucket(v):
    v = re.sub(r"[\s\-]+", "_", v)
    if "underpower" in v: return "underpowered"
    if "localiz" in v or "localis" in v: return "not_localizable"
    if "not_confirm" in v or "unconfirm" in v: return "not_confirmed"
    if "confirm" in v: return "confirmed"
    return "other"
def a2_concepts(d):
    out = []
    for bat in entries(d.get("arm2")):
        for part in entries(bat):
            if isinstance(part, dict) and isinstance(part.get("concepts"), list):
                out.extend(c for c in part["concepts"] if isinstance(c, dict))
            elif isinstance(part, dict):
                out.append(part)
    return out
a2 = Counter(bucket(verdict(e)) for e in a2_concepts(d))
a1 = d["arm1"]["per_axis"] if isinstance(d.get("arm1"), dict) \
    and isinstance(d["arm1"].get("per_axis"), list) else entries(d.get("arm1"))
a1c = sum(1 for e in a1 if bucket(verdict(e)) == "confirmed")
extra = f" / {a2.get('other', 0)} other" if a2.get("other") else ""
print(f"arm2: {a2.get('confirmed', 0)} confirmed / {a2.get('not_confirmed', 0)} not-confirmed / "
      f"{a2.get('underpowered', 0)} underpowered / {a2.get('not_localizable', 0)} not-localizable"
      f"{extra} (n={sum(a2.values())}); arm1: {a1c}/{len(a1)} axes confirmed")
PY
}

ws3d_sha(){ sha256sum "$WS3D" 2>/dev/null | cut -d' ' -f1; }

# ---------------------------------------------------------------------------
[ -f "$OUT/WS3D_DONE.marker" ] && { mark "WS3D_DONE.marker present — nothing to do"; exit 0; }
mark "================ WS3D CAUSAL BATTERY (PID $$) ================"
post ":test_tube: WS3d causal-ablation battery started (resume-safe): selftest -> plan -> probe-concepts -> localize -> embed -> stats. One GPU job at a time; GPU stages gate on a free GPU + no bidir-* unit."

# preflight
[ -s "$WS3D" ] || die "preflight: $PIPE/$WS3D missing"
[ -x "$PY_BAUK" ] || die "preflight: $PY_BAUK missing"
[ -x "$PY_VLM" ] || die "preflight: $PY_VLM missing"
# v2 input gates (artifacts, never markers alone): the battery consumes the v2
# VLM layer — refuse to start against a missing/foreign-generation input set.
[ -f "$PIPE/outputs_v2_7b/V2_ALIGNMENT_ATTESTED.marker" ] \
  || die "preflight: outputs_v2_7b/V2_ALIGNMENT_ATTESTED.marker missing (B19 attestation)"
[ -s "$PIPE/outputs_v2_7b/vlm_characterization/pole_terms.json" ] \
  || die "preflight: v2 pole_terms.json missing — run the v2 VLM driver (_run_vlm_v2.sh) first"
"$PY_BAUK" - <<'PYGEN' || die "preflight: pole_terms.json is not generation=v2 (v1 leak?)"
import json, sys
d = json.load(open("outputs_v2_7b/vlm_characterization/pole_terms.json"))
gen = d.get("generation")
print(f"[gate] pole_terms generation = {gen!r}")
sys.exit(0 if gen == "v2" else 1)
PYGEN
[ -d "$PIPE/outputs_v2_7b/archetype_regions" ] \
  || die "preflight: v2 archetype_regions/ missing — run stage_b regions first"

################## STAGE 0 — SELFTEST + COMPILE (CPU) #######################
# No output artifact: the marker records a PASS for this exact instrument
# build (sha-pinned) — an edited instrument re-runs the selftest.
if [ -f "$OUT/.ws3d_00_selftest.done" ] && [ "$(cat "$OUT/.ws3d_00_selftest.done" 2>/dev/null)" = "$(ws3d_sha)" ]; then
  mark "[0] selftest already passed for this instrument build — skip"
else
  step 1 "py_compile(baukultur_vpr)" "$OUT/ws3d_00_compile_bauk.log" \
    env CUDA_VISIBLE_DEVICES="" $THREADS $NI "$PY_BAUK" -m py_compile "$WS3D" \
    || die "stage 0: py_compile under baukultur_vpr"
  step 1 "py_compile(vlm_gemma4)" "$OUT/ws3d_00_compile_vlm.log" \
    env CUDA_VISIBLE_DEVICES="" $THREADS $NI "$PY_VLM" -m py_compile "$WS3D" \
    || die "stage 0: py_compile under vlm_gemma4"
  step 1 "selftest" "$OUT/ws3d_00_selftest.log" \
    env CUDA_VISIBLE_DEVICES="" $THREADS $NI "$PY_BAUK" "$WS3D" selftest \
    || die "stage 0: selftest failed (see ws3d_00_selftest.log)"
  ws3d_sha > "$OUT/.ws3d_00_selftest.done"
  mark "[0] compile + selftest OK"
fi

################## STAGE 1 — PLAN (CPU) #####################################
if plan_ok; then
  mark "[1] plan artifacts verified — skip"
  touch "$OUT/.ws3d_01_plan.done"
else
  mark "[1] plan artifacts missing/incomplete — running plan"
  step 2 "plan" "$OUT/ws3d_01_plan.log" \
    env CUDA_VISIBLE_DEVICES="" $THREADS $NI "$PY_BAUK" "$WS3D" plan \
    || die "stage 1: plan failed"
  plan_ok || die "stage 1: plan gate failed after run (need plan_arm1/plan_arm2 parquet + plan_meta.json/sigma.json, >0 arm2 tests)"
  touch "$OUT/.ws3d_01_plan.done"
  mark "[1] plan complete + gated"
  post ":clipboard: WS3d plan built (arm1 + arm2 + sigma) — GPU stages queue next behind a free GPU."
fi

################## STAGE 2 — PROBE-CONCEPTS (GPU SAM3, vlm_gemma4) ##########
if concepts_ok; then
  mark "[2] concept_prompts.json verified — skip"
  touch "$OUT/.ws3d_02_probe_concepts.done"
else
  gpu_free_wait
  step 2 "probe-concepts" "$OUT/ws3d_02_probe_concepts.log" \
    env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$PY_VLM" "$WS3D" probe-concepts \
    || die "stage 2: probe-concepts failed"
  concepts_ok || die "stage 2: concept gate failed (concept_prompts.json missing/unparseable/0 kept concepts)"
  touch "$OUT/.ws3d_02_probe_concepts.done"
  mark "[2] probe-concepts complete + gated"
fi

################## STAGE 3 — LOCALIZE (GPU SAM3, vlm_gemma4) ################
if masks_ok; then
  mark "[3] masks verified — skip"
  touch "$OUT/.ws3d_03_localize.done"
else
  gpu_free_wait
  step 2 "localize" "$OUT/ws3d_03_localize.log" \
    env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$PY_VLM" "$WS3D" localize \
    || die "stage 3: localize failed"
  masks_ok || die "stage 3: mask coverage below 50% of kept concepts (exact fraction logged above — never silently thin)"
  touch "$OUT/.ws3d_03_localize.done"
  mark "[3] localize complete + gated"
fi

################## STAGE 4 — EMBED (GPU, baukultur_vpr) #####################
if embed_ok; then
  mark "[4] embed chunks verified — skip"
  touch "$OUT/.ws3d_04_embed.done"
else
  gpu_free_wait
  step 2 "embed" "$OUT/ws3d_04_embed.log" \
    env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$PY_BAUK" "$WS3D" embed \
    || die "stage 4: embed failed"
  embed_ok || die "stage 4: embed gate failed (embed_meta.json unparseable or chunk count != expected)"
  touch "$OUT/.ws3d_04_embed.done"
  mark "[4] embed complete + gated"
fi

################## STAGE 5 — STATS (CPU) ####################################
if stats_ok; then
  mark "[5] stats artifacts verified — skip"
  touch "$OUT/.ws3d_05_stats.done"
else
  step 2 "stats" "$OUT/ws3d_05_stats.log" \
    env CUDA_VISIBLE_DEVICES="" $THREADS $NI "$PY_BAUK" "$WS3D" stats \
    || die "stage 5: stats failed"
  stats_ok || die "stage 5: stats gate failed (need parseable ws3d_causal.json with 32 arm1 entries + >0 arm2 verdicts, non-empty ws3d_report.md)"
  touch "$OUT/.ws3d_05_stats.done"
  mark "[5] stats complete + gated"
fi

################## FINISH — MARKER + DIGEST (only after all gates) ##########
DIGEST=$(digest_line); DIGEST=${DIGEST:-"digest unavailable (see outputs_v2_7b/ws3d/ws3d_causal.json)"}
NK=$(kept_concepts); NK=${NK:-0}
NM=$(find "$OUT/masks" -type f -name '*.npz' 2>/dev/null | wc -l)
{ echo "WS3d causal-ablation battery complete: $(date '+%F %T')"
  echo "$DIGEST"
  echo "kept_concepts=$NK mask_npz=$NM"
} > "$OUT/WS3D_DONE.marker"
mark "DONE — $DIGEST (kept_concepts=$NK, mask_npz=$NM)"
post ":checkered_flag: WS3d causal battery COMPLETE — $DIGEST. Artifacts: graph_pipeline/outputs_v2_7b/ws3d/ws3d_causal.json + ws3d_report.md."
mark "================ WS3D BATTERY COMPLETE ================"
