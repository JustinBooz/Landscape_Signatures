"""
Status reporter — periodic Slack heartbeat for the running lanes.
==================================================================
Complements the chains' event-driven milestone webhooks with a REGULAR digest:
extraction progress + ETA, V-JEPA chain stage, WS1/WS2 launcher state, the
cross-model geometry result, machine load/disk/GPU, and light anomaly flags
(disk low, extraction stalled, a lane process that should be alive but isn't).

Posts to the same WEBHOOK_URL the chains use (.env). Zero GPU, negligible CPU.

  conda run -n baukultur_vpr python scripts/one_off/status_reporter.py --once
  conda run -n baukultur_vpr python scripts/one_off/status_reporter.py --loop 1800
Detached daemon (survives session/IDE exit):
  setsid nohup conda run -n baukultur_vpr python scripts/one_off/status_reporter.py \
      --loop 1800 > graph_pipeline/status_reporter.log 2>&1 &
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import time
import urllib.request

BASE = "/home/jubooz/landscape_signatures"
GP = os.path.join(BASE, "graph_pipeline")
PT_VJ = os.path.join(BASE, "training_data_vjepa2")
STATE = os.path.join(GP, ".status_reporter_state.json")
TARGET_SHARDS = 4989
TARGET_IMAGES = 7_215_142


def webhook_url():
    p = os.path.join(BASE, ".env")
    if os.path.exists(p):
        for line in open(p):
            m = re.match(r"\s*(?:export\s+)?WEBHOOK_URL\s*=\s*(.+)", line)
            if m:
                return m.group(1).strip().strip('"').strip("'")
    return os.environ.get("WEBHOOK_URL")


def post(text):
    url = webhook_url()
    if not url:
        print("[status] no WEBHOOK_URL — printing only\n" + text)
        return False
    data = json.dumps({"text": text}).encode()
    try:
        req = urllib.request.Request(url, data=data,
                                     headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=12).read()
        return True
    except Exception as e:
        print(f"[status] post failed: {e}")
        return False


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True,
                              text=True, timeout=20).stdout.strip()
    except Exception:
        return ""


def alive(pattern):
    # pgrep -af, then drop the pgrep/sh wrapper (its OWN cmdline contains the
    # pattern string -> classic self-match) and this reporter.
    import shlex
    out = sh(f"pgrep -af {shlex.quote(pattern)}")
    for ln in out.splitlines():
        if "pgrep" in ln or "status_reporter" in ln:
            continue
        if ln.strip():
            return True
    return False


def tail(path, n=1):
    if not os.path.exists(path):
        return ""
    out = sh(f"tail -n {n} {path!r}")
    return out


def marker(name):
    return os.path.exists(os.path.join(GP, f"{name}.marker"))


def load_state():
    if os.path.exists(STATE):
        try:
            return json.load(open(STATE))
        except Exception:
            return {}
    return {}


def save_state(s):
    try:
        json.dump(s, open(STATE, "w"))
    except Exception:
        pass


# ---------------------------------------------------------------------------
def gather():
    s = {}
    flags = []

    # ---- extraction ----
    pts = len(glob.glob(os.path.join(PT_VJ, "*.pt")))
    s["pt"] = pts
    chunk = tail(os.path.join(GP, "vjepa2_extract.log"), 30)
    cm = None
    for ln in reversed(chunk.splitlines()):
        m = re.search(r"chunk (\d+)/(\d+): (\d+) shards, \d+ imgs in (\d+)s "
                      r"\(([\d.]+) img/s\)", ln)
        if m:
            cm = m
            break
    s["chunk"] = f"{cm.group(1)}/{cm.group(2)}" if cm else None
    s["rate"] = float(cm.group(5)) if cm else None
    # shards/sec from THIS chunk's own timing (shards vary ~1300 imgs each, so
    # img/s is a poor ETA basis) -> ETA over the remaining target shards
    s["shards_per_s"] = (int(cm.group(3)) / max(int(cm.group(4)), 1)) if cm else None

    chain_tail = tail(os.path.join(GP, "vjepa2_chain.log"), 6)
    last_status = ""
    for ln in reversed(chain_tail.splitlines()):
        m = re.search(r"(targets=\d+ done=\d+ missing=\d+.*)", ln)
        if m:
            last_status = m.group(1)
            break
    s["chain_status"] = last_status

    # ---- chain stage ----
    chain_done = marker("VJEPA2_CHAIN_DONE")
    extracting = alive("extract_vjepa2_embeddings.py")
    pipe_step = None
    for ln in reversed(chain_tail.splitlines()):
        m = re.search(r"START (s\d\w*)", ln)
        if m:
            pipe_step = m.group(1)
            break
    chain_proc = alive("_run_vjepa2_chain.sh")
    if chain_done:
        s["chain_stage"] = "✅ complete"
    elif extracting:
        s["chain_stage"] = "extracting (GATE 2)"
    elif chain_proc and pipe_step:
        s["chain_stage"] = f"pipeline (last: {pipe_step})"
    elif chain_proc:
        s["chain_stage"] = "running (between stages)"
    else:
        s["chain_stage"] = "⚠️ chain process NOT FOUND"
        flags.append("V-JEPA chain process is not alive and no DONE marker — check vjepa2_chain.log")

    # ---- WS1/WS2 launcher ----
    if marker("WS12_TIER1_DONE"):
        s["ws12"] = "✅ complete"
    elif alive("s1[5-9]_|s20_|s15_localizability|s16_gradient|s17_admin|s18_global|s19_unit"):
        s["ws12"] = "running"
    elif alive("_run_ws12_after_vjepa.sh"):
        s["ws12"] = "armed (waiting for V-JEPA chain)"
    else:
        s["ws12"] = "⚠️ launcher not armed"
        if not chain_done:
            flags.append("WS1/WS2 launcher not running — it won't auto-fire after the chain")

    # ---- cross geometry result ----
    gj = os.path.join(GP, "outputs",
                      "geometry_concordance_7b-native4096_vs_vith16plus-native1280.json")
    if os.path.exists(gj):
        try:
            r = json.load(open(gj))
            p = r.get("partition", {})
            s["geom"] = (f"CKA {r.get('cka_linear_debiased', float('nan')):.2f}, "
                         f"kNN-J {r.get('knn_jaccard_mean_twinfree', float('nan')):.2f}, "
                         f"AMI {p.get('ami_corrected', float('nan')):.2f}")
        except Exception:
            s["geom"] = None

    # ---- machine ----
    gpu = sh("nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total "
             "--format=csv,noheader,nounits")
    s["gpu"] = gpu.replace("\n", " | ")
    s["load"] = (open("/proc/loadavg").read().split()[0]
                 if os.path.exists("/proc/loadavg") else "?")
    df = sh("df -BG --output=avail / | tail -1").strip().rstrip("G")
    s["disk_gb"] = int(df) if df.isdigit() else None
    free = sh("free -g | awk 'NR==2{print $7}'")
    s["ram_gb"] = int(free) if free.isdigit() else None

    # ---- anomalies ----
    if s["disk_gb"] is not None and s["disk_gb"] < 30:
        flags.append(f"DISK LOW: {s['disk_gb']}GB free")
    st = load_state()
    if extracting and "pt" in st and pts <= st.get("pt", -1) \
            and (time.time() - st.get("t", 0)) > 3000:
        flags.append(f"extraction STALLED: {pts} .pt unchanged since last digest")
    s["flags"] = flags
    save_state({"pt": pts, "t": time.time()})
    return s


def render(s):
    L = [f":bar_chart: *Status digest* — {time.strftime('%F %H:%M')}"]
    pts = s["pt"]
    if s["chain_stage"].startswith("✅") or marker("VJEPA2_CHAIN_DONE"):
        L.append(f"• *Extraction*: ✅ {pts}/{TARGET_SHARDS} shards")
    else:
        pct = 100 * pts / TARGET_SHARDS
        ex = f"*Extraction*: {pts}/{TARGET_SHARDS} shards ({pct:.0f}%)"
        if s["chunk"]:
            ex += f", chunk {s['chunk']}"
        if s.get("shards_per_s"):
            eta_h = (TARGET_SHARDS - pts) / s["shards_per_s"] / 3600
            ex += f", {s['rate']:.0f} img/s (~{eta_h:.0f}h to all 4989, incl. drive swaps)"
        L.append("• " + ex)
    L.append(f"• *V-JEPA chain*: {s['chain_stage']}")
    L.append(f"• *WS1/WS2 launcher*: {s['ws12']}")
    if s.get("geom"):
        L.append(f"• *Geometry 7B↔ViT-H*: ✅ {s['geom']} (continuum, model-shared)")
    # GPU: "util, used_mb, total_mb" -> "util% used/totalGB"
    gpu_str = s["gpu"]
    try:
        u, used, tot = [x.strip() for x in s["gpu"].split(",")]
        gpu_str = f"{u}% {int(used)/1024:.0f}/{int(tot)/1024:.0f}GB"
    except Exception:
        pass
    L.append(f"• *Machine*: GPU {gpu_str} · load {s['load']} · "
             f"disk {s.get('disk_gb','?')}GB · RAM {s.get('ram_gb','?')}GB free")
    for f in s["flags"]:
        L.append(f":warning: {f}")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--loop", type=int, metavar="SECONDS", default=0)
    args = ap.parse_args()
    if args.loop:
        post(f":satellite: Status reporter online — heartbeat every "
             f"{args.loop // 60} min (until the V-JEPA + WS1/WS2 lanes finish).")
        while True:
            try:
                post(render(gather()))
            except Exception as e:
                print(f"[status] iteration error: {e}")
            # stop posting once everything terminal is done (one final digest sent)
            if marker("WS12_TIER1_DONE"):
                post(":checkered_flag: All lanes complete (WS1/WS2 Tier-1 done) — "
                     "status reporter going quiet.")
                break
            time.sleep(args.loop)
    else:
        print(render(gather()))
        if not args.once:
            return
        post(render(gather()))


if __name__ == "__main__":
    main()
