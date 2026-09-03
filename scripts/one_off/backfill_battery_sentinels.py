#!/usr/bin/env python
"""backfill_battery_sentinels.py — one-off crash-resume aid (2026-08-06, v2 ARTIFACT-PROOF).

The A1 operating-dimension battery (v2-geom-a1) always regenerates datasets by
design; the reboot at 11:52 would cost ~12 h of redundant recompute.
synthetic_validation.py now writes a steps_done.json sentinel on all-steps-ok
and honors --resume. This backfills sentinels for datasets whose CURRENT dir
state proves completion.

v1 of this script proved completion from the unit log; that failed two ways:
the overnight D=4096 process died with its stdout buffer unflushed (no log
evidence at all), and log proof describes the run that PRINTED it, not the dir
now on disk (it wrongly certified a dataset whose redo was killed mid-flight).

v2 proof is artifact-based, resting on run_steps' sequential-break contract
(steps run in order; the first failure stops the chain), so:
  complete  <=>  truth.json matches (n, D)  AND  every step with a direct
  harvest artifact loads cleanly (json parses, parquet/csv opens) — in
  particular the LAST step's — via synthetic_validation.harvest().
A dataset killed mid-step has absent or truncated artifacts and stays
unproven. Removes sentinels that contradict the probe; never certifies on
mtime or logs.
"""
import json
import os
import sys

BASE = "/home/jubooz/landscape_signatures/graph_pipeline"
N = 150_000
NAMES = ["blobs12", "continuum1d", "humpedcontinuum", "rampcontinuum",
         "bridged3", "overlap_s10", "overlap_s18", "overlap_s30",
         "overlap_s55", "overlap_s80"]

# step -> harvest keys that must be non-None (steps without a direct harvest
# artifact — knn, graph* — are proven by any later step under sequential-break)
STEP_KEYS = {
    "leiden": ["ref_leiden", "leiden_meta"],
    "hdbscan": ["noise", "hdb"],
    "softmix": ["softmix_summary", "softmix"],
    "h0": ["h0"],
    "idcheck": ["idcheck"],
    "clusterability": ["clusterability"],
    "clusterability_vmf": ["clusterability_vmf"],
    "clusterability_manifold": ["clusterability_manifold"],
    "clusterability_modes": ["clusterability_modes"],
}

sys.path.insert(0, BASE)
os.environ.setdefault("LANDSCAPE_VARIANT", "synthetic")


def probe(root, nm, d, sv):
    dset = os.path.join(root, nm)
    truth_p = os.path.join(dset, "truth.json")
    if not os.path.exists(truth_p):
        return False, "no truth.json"
    truth = json.load(open(truth_p))
    if int(truth.get("n", -1)) != N or int(truth.get("D", -1)) != d:
        return False, f"truth mismatch n={truth.get('n')} D={truth.get('D')}"
    steps = list(sv.DATASETS[nm]["steps"])
    try:
        h = sv.harvest(nm, d)
    except Exception as e:                       # truncated parquet/csv/json
        return False, f"harvest raised: {type(e).__name__}: {str(e)[:60]}"
    missing = [s for s in steps
               for k in STEP_KEYS.get(s, [])
               if h.get(k) is None]
    if missing:
        return False, f"absent artifacts for: {sorted(set(missing))}"
    return steps, "ok"


def main():
    wrote, removed, kept, skipped = [], [], [], []
    for d in (512, 4096):
        root = os.path.join(BASE, f"outputs_synthetic_opdim{d}")
        os.environ["SYNTH_ROOT"] = root
        # fresh import per root (module caches SYNTH_ROOT at import)
        for m in [k for k in sys.modules if k == "synthetic_validation"]:
            del sys.modules[m]
        import synthetic_validation as sv
        for nm in NAMES:
            dset = os.path.join(root, nm)
            sent = os.path.join(dset, "steps_done.json")
            res, why = probe(root, nm, d, sv)
            if res is False:
                if os.path.exists(sent):
                    os.remove(sent)
                    removed.append((d, nm, why))
                else:
                    skipped.append((d, nm, why))
                continue
            if os.path.exists(sent):
                kept.append((d, nm))
                continue
            with open(sent, "w") as f:
                json.dump({"D": d, "steps": res,
                           "backfilled_artifact_proof": True}, f)
            wrote.append((d, nm))

    for d, nm in wrote:
        print(f"WROTE   D={d} {nm}")
    for d, nm in kept:
        print(f"kept    D={d} {nm} (probe ok)")
    for d, nm, r in removed:
        print(f"REMOVED D={d} {nm}: {r}")
    for d, nm, r in skipped:
        print(f"skip    D={d} {nm}: {r}")
    print(f"\n{len(wrote)} written, {len(kept)} kept, "
          f"{len(removed)} removed, {len(skipped)} unproven")


if __name__ == "__main__":
    main()
