"""Userland host-RAM pattern test (user 2026-09-05: "cheap check" before any memtest86+ downtime).

Allocates --gb of anonymous memory in 1 GB numpy chunks, writes deterministic patterns (all-zeros,
all-ones, 0x55/0xAA, a per-chunk LCG sequence), sleeps --dwell seconds so the pages sit resident,
reads every chunk back and reports any mismatching 64-bit word with its bit positions — the same
signature the s35 null guard logs (host_bitflip_events.jsonl). Runs niced; no downtime; tests only
whatever physical pages the kernel hands this process (a negative result is evidence, not proof).
Report: outputs_v2_7b/ram_pattern_test_<stamp>.json. Exit 0 clean, 2 if any mismatch.
"""
import argparse, json, os, sys, time
import numpy as np

R = "/home/jubooz/landscape_signatures"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gb", type=int, default=32)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--dwell", type=int, default=120, help="seconds pages stay resident before verify")
    a = ap.parse_args()
    os.nice(19)
    n_words = (1 << 30) // 8
    chunks = []
    t0 = time.time()
    for i in range(a.gb):
        chunks.append(np.empty(n_words, dtype=np.uint64))
    print(f"[ramtest] allocated {a.gb} GB in {time.time()-t0:.0f}s", flush=True)
    patterns = [np.uint64(0), np.uint64(0xFFFFFFFFFFFFFFFF), np.uint64(0x5555555555555555), np.uint64(0xAAAAAAAAAAAAAAAA)]
    events = []
    for p in range(a.passes):
        for pi, pat in enumerate(patterns + ["lcg"]):
            for ci, c in enumerate(chunks):
                if pat == "lcg":
                    seed = np.uint64((0x9E3779B97F4A7C15 * (ci + 1) + p) & 0xFFFFFFFFFFFFFFFF)
                    idx = np.arange(n_words, dtype=np.uint64)
                    np.multiply(idx, np.uint64(6364136223846793005), out=idx); np.add(idx, seed, out=idx)
                    c[:] = idx
                else:
                    c.fill(pat)
            time.sleep(a.dwell)
            for ci, c in enumerate(chunks):
                if pat == "lcg":
                    seed = np.uint64((0x9E3779B97F4A7C15 * (ci + 1) + p) & 0xFFFFFFFFFFFFFFFF)
                    idx = np.arange(n_words, dtype=np.uint64)
                    np.multiply(idx, np.uint64(6364136223846793005), out=idx); np.add(idx, seed, out=idx)
                    bad = np.nonzero(c != idx)[0]
                    exp = idx
                else:
                    bad = np.nonzero(c != pat)[0]
                    exp = None
                for b in bad[:50]:
                    got = int(c[b]); want = int(exp[b]) if exp is not None else int(pat)
                    flipped = [k for k in range(64) if ((got ^ want) >> k) & 1]
                    events.append(dict(pass_=p, pattern=str(pat) if pat != "lcg" else "lcg", chunk=ci, word=int(b),
                                       got=got, want=want, bits=flipped, t=time.strftime("%H:%M:%S")))
                if len(bad):
                    print(f"[ramtest] MISMATCH pass {p} pattern {pi} chunk {ci}: {len(bad)} words", flush=True)
            print(f"[ramtest] pass {p} pattern {pi} verified ({time.time()-t0:.0f}s, {len(events)} events so far)", flush=True)
    rep = dict(gb=a.gb, passes=a.passes, dwell_s=a.dwell, n_events=len(events), events=events[:500],
               finished=time.strftime("%Y-%m-%dT%H:%M:%S"), seconds=int(time.time() - t0))
    out = f"{R}/graph_pipeline/outputs_v2_7b/ram_pattern_test_{time.strftime('%Y%m%d_%H%M')}.json"
    json.dump(rep, open(out, "w"), indent=1)
    print(f"[ramtest] DONE: {len(events)} mismatching words over {a.gb} GB x {a.passes} passes x 5 patterns -> {out}", flush=True)
    return 0 if not events else 2


if __name__ == "__main__":
    sys.exit(main())
