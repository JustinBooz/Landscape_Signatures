#!/usr/bin/env python
"""v2_gates.decision_table — the registered D15 decision layer (PREREGISTRATION.md §4).

Consumes the machine-readable gate outcomes and emits the registered decision table —
each gate's pass/fail/partial/unscorable status mapped to its REGISTERED ACTION (never a
narrative), plus the program-GO verdict, with the HALT row machine-enforced:

    Any of G1/G4/G5 fail (or unscorable — a prereg-process FAIL, never a silent skip)
      => HALT WS-F interpretation: write <gates>/WSF_HALT.json and exit 3.
         The WS-F orchestrator (WP7) must gate every interpretation stage (Phase 6+)
         on the ABSENCE of that file; only the §3 attribution probes may run
         (matched-FOV seq probe, M1-vs-M2, LEACE provider-erasure).

Inputs
------
  --gates-report   gates_report_*.json written by score_gates.py score (G1–G5).
  --g6-verdict     JSON carrying the G6 continuum verdict. Accepted forms:
                     {"delivered": true, "verdict": "continuum"|"archipelago", ...}
                   or a mapping {"populations": {name: {"n_persistent_modes": int}}}
                   (delivered iff the deduped M1-pooled + per-corrected-source deduped
                   populations are all present). Absent file => G6 not delivered.
  --g7-report      o3b_paired_arms.json (Apple A0->A1 paired dID + Arm-2). Optional:
                   G7 informs attribution, it never blocks the rebuild.
  --amendments-attested   operator attestation that PREREG_AMENDMENTS.md contains no
                   post-outcome threshold change (part of the registered program-GO
                   conjunction; recorded verbatim in the output).

Program GO (registered): G6 delivered AND G1, G4, G5 pass AND G3 holds AND the amendment
log contains no post-outcome threshold change.

Exit codes: 0 = no HALT (decision table emitted); 3 = HALT (WSF_HALT.json written).
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np  # noqa: F401  (kept for parity with the package; not heavy)

from . import gates_out_dir

HALT_NAME = "WSF_HALT.json"
PASS_STATUSES = ("pass", "strong_pass")

# The registered outcome -> action rows (PREREGISTRATION.md §4, verbatim mapping).
REGISTERED_ACTIONS = {
    "g6_delivered": "Report as the headline; proceed to M3 merge only after M1 gates scored",
    "g145_pass": "Full WS-F interpretation rebuild proceeds",
    "g145_fail": ("HALT WS-F interpretation; run the attribution probes (§3 matched-FOV; "
                  "M1-vs-M2; LEACE provider-erasure once built); amend only via the log"),
    "g3_fov_fail": "Adopt fov90 production framing (dual emission makes this free); log amendment",
    "g7_contradicted": "Report; reopen O5/capture-mode investigation; rebuild proceeds",
    "unscorable": ("Treated as a prereg-process FAIL -> logged amendment required; "
                   "never silently skipped"),
}


def _status(gates: dict, name: str) -> str:
    g = gates.get(name)
    if g is None:
        return "unscorable"
    return str(g.get("status", "unscorable"))


def _g6_delivered(g6: dict | None) -> tuple[bool, str]:
    if not g6:
        return False, "no G6 verdict file"
    if "delivered" in g6:
        return bool(g6["delivered"]), str(g6.get("verdict", "?"))
    pops = g6.get("populations") or {}
    required = [p for p in pops if p.endswith("_deduped") or "dedup" in p]
    if pops and required:
        modes = [pops[p].get("n_persistent_modes") for p in required]
        if any(m is None for m in modes):
            return False, "deduped populations present but missing n_persistent_modes"
        verdict = "continuum" if all(int(m) == 0 for m in modes) else "modes_present"
        return True, verdict
    return False, "no deduped populations in the G6 file"


def _g7_outcome(g7: dict | None) -> dict:
    """G7 predictions (registered): (i) PRIMARY apple A0->A1 paired dID < 0;
    (ii) corrected-google < 19.0 and corrected-apple < 20.0. Never blocking."""
    if not g7:
        return {"scored": False}
    out = {"scored": True}
    paired = g7.get("paired_apple") or g7.get("arm1") or {}
    d = paired.get("delta_id")
    out["primary_delta_id"] = d
    out["primary_pass"] = (d is not None and float(d) < 0)
    groups = g7.get("groups") or {}
    gg = groups.get("google", {}).get("lb_id")
    ga = groups.get("apple", {}).get("lb_id")
    out["google_lb_id"] = gg
    out["apple_lb_id"] = ga
    out["secondary_pass"] = (gg is not None and ga is not None
                             and float(gg) < 19.0 and float(ga) < 20.0)
    out["contradicted"] = (out["primary_pass"] is False and d is not None)
    return out


def build_decision(gates_report: dict, g6: dict | None, g7: dict | None,
                   amendments_attested: bool) -> dict:
    gates = gates_report.get("gates", {})
    s = {g: _status(gates, g) for g in ("G1", "G2", "G3", "G4", "G5")}
    g6_delivered, g6_verdict = _g6_delivered(g6)
    g7_out = _g7_outcome(g7)

    # G6 delivery is judged from the verdict file, not the gates report; G2 is
    # registered report-only, so it can never be "unscorable" in the HALT sense.
    unscorable = [g for g in ("G1", "G3", "G4", "G5") if s[g] == "unscorable"]
    g145_pass = all(s[g] in PASS_STATUSES for g in ("G1", "G4", "G5"))
    g145_fail = any(s[g] == "fail" for g in ("G1", "G4", "G5"))
    g3_holds = s["G3"] in PASS_STATUSES

    halt = g145_fail or bool(unscorable)
    rows = []
    rows.append({"outcome": "G6 verdict delivered (either direction, deduped runs)",
                 "observed": f"delivered={g6_delivered} verdict={g6_verdict}",
                 "triggered": g6_delivered,
                 "action": REGISTERED_ACTIONS["g6_delivered"]})
    rows.append({"outcome": "G1 ∧ G4 ∧ G5 pass",
                 "observed": {g: s[g] for g in ("G1", "G4", "G5")},
                 "triggered": g145_pass,
                 "action": REGISTERED_ACTIONS["g145_pass"]})
    rows.append({"outcome": "Any of G1/G4/G5 fail (locking persists at M1)",
                 "observed": {g: s[g] for g in ("G1", "G4", "G5")},
                 "triggered": g145_fail,
                 "action": REGISTERED_ACTIONS["g145_fail"],
                 "machine_enforced": True})
    g3_fov = bool(gates.get("G3", {}).get("leg") == "M2"
                  and s["G3"] == "fail")
    rows.append({"outcome": "G3 fails via FOV (M2 leg)",
                 "observed": {"G3": s["G3"], "leg": gates.get("G3", {}).get("leg")},
                 "triggered": g3_fov,
                 "action": REGISTERED_ACTIONS["g3_fov_fail"]})
    rows.append({"outcome": "G7 predictions contradicted",
                 "observed": g7_out,
                 "triggered": bool(g7_out.get("contradicted")),
                 "action": REGISTERED_ACTIONS["g7_contradicted"]})
    rows.append({"outcome": "Any gate unscorable at scoring time",
                 "observed": {"unscorable": unscorable},
                 "triggered": bool(unscorable),
                 "action": REGISTERED_ACTIONS["unscorable"],
                 "machine_enforced": True})

    program_go = bool(g6_delivered and g145_pass and g3_holds and amendments_attested)
    return {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "milestone": gates_report.get("milestone"),
        "variant": gates_report.get("variant"),
        "holdout_mode": gates_report.get("holdout_mode"),
        "gate_statuses": {**s, "G6_delivered": g6_delivered, "G6_verdict": g6_verdict,
                          "G7": g7_out},
        "rows": rows,
        "halt": halt,
        "halt_reasons": ((["G1/G4/G5 fail"] if g145_fail else [])
                         + ([f"unscorable: {unscorable}"] if unscorable else [])),
        "program_go": program_go,
        "program_go_conjunction": {
            "g6_delivered": g6_delivered, "g1_g4_g5_pass": g145_pass,
            "g3_holds": g3_holds, "amendments_attested": amendments_attested,
        },
    }


def write_outputs(decision: dict, gd: str) -> str:
    out_json = os.path.join(gd, "decision_table.json")
    with open(out_json, "w") as f:
        json.dump(decision, f, indent=1)
    lines = [f"# D15 decision table — {decision.get('variant')} "
             f"{decision.get('milestone')} (holdout={decision.get('holdout_mode')})", "",
             f"Gate statuses: `{json.dumps(decision['gate_statuses'], default=str)}`", "",
             "| outcome | observed | triggered | registered action |", "|---|---|---|---|"]
    for r in decision["rows"]:
        lines.append(f"| {r['outcome']} | `{json.dumps(r['observed'], default=str)}` | "
                     f"{'**YES**' if r['triggered'] else 'no'} | {r['action']} |")
    lines += ["", f"**HALT: {decision['halt']}**"
              + (f" — {'; '.join(decision['halt_reasons'])}" if decision["halt"] else ""),
              f"**PROGRAM GO: {decision['program_go']}** "
              f"(conjunction: `{json.dumps(decision['program_go_conjunction'])}`)"]
    with open(os.path.join(gd, "decision_table.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    halt_path = os.path.join(gd, HALT_NAME)
    if decision["halt"]:
        with open(halt_path, "w") as f:
            json.dump({"halt": True, "reasons": decision["halt_reasons"],
                       "generated_utc": decision["generated_utc"],
                       "action": REGISTERED_ACTIONS["g145_fail"]}, f, indent=1)
    elif os.path.exists(halt_path):
        # a previous HALT is only lifted by an explicit re-run that no longer halts —
        # remove the marker so the orchestrator gate reopens, and record that we did.
        os.remove(halt_path)
    return out_json


def _selftest() -> int:
    import tempfile
    print("[selftest] decision_table.py")
    ok_gates = {"milestone": "M1", "variant": "7b_v2", "holdout_mode": "exclude",
                "gates": {"G1": {"status": "pass"}, "G2": {"status": "report"},
                          "G3": {"status": "pass", "leg": "M1"},
                          "G4": {"status": "pass"}, "G5": {"status": "strong_pass"}}}
    g6 = {"delivered": True, "verdict": "continuum"}
    g7 = {"paired_apple": {"delta_id": -3.2},
          "groups": {"google": {"lb_id": 17.0}, "apple": {"lb_id": 18.5}}}

    d = build_decision(ok_gates, g6, g7, amendments_attested=True)
    assert d["halt"] is False and d["program_go"] is True, d
    assert d["gate_statuses"]["G7"]["primary_pass"] is True

    # HALT on a G5 fail
    bad = json.loads(json.dumps(ok_gates))
    bad["gates"]["G5"]["status"] = "fail"
    d2 = build_decision(bad, g6, g7, amendments_attested=True)
    assert d2["halt"] is True and d2["program_go"] is False
    assert any(r.get("machine_enforced") and r["triggered"] for r in d2["rows"])

    # HALT on an unscorable gate (prereg-process FAIL)
    uns = json.loads(json.dumps(ok_gates))
    del uns["gates"]["G4"]
    d3 = build_decision(uns, g6, g7, amendments_attested=True)
    assert d3["halt"] is True and "unscorable" in " ".join(d3["halt_reasons"])

    # no GO without G6 delivery or without the amendment attestation
    d4 = build_decision(ok_gates, None, g7, amendments_attested=True)
    assert d4["program_go"] is False and d4["halt"] is False
    d5 = build_decision(ok_gates, g6, g7, amendments_attested=False)
    assert d5["program_go"] is False

    # G7 contradiction triggers its row but never HALTs
    g7_bad = {"paired_apple": {"delta_id": +1.0}, "groups": {}}
    d6 = build_decision(ok_gates, g6, g7_bad, amendments_attested=True)
    assert d6["halt"] is False
    assert any(r["outcome"].startswith("G7") and r["triggered"] for r in d6["rows"])

    # file emission: HALT marker written on halt, removed when lifted
    with tempfile.TemporaryDirectory() as td:
        write_outputs(d2, td)
        assert os.path.exists(os.path.join(td, HALT_NAME))
        write_outputs(d, td)
        assert not os.path.exists(os.path.join(td, HALT_NAME))
        assert os.path.exists(os.path.join(td, "decision_table.md"))
    print("[selftest] decision_table.py OK")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gates-report", default=None,
                    help="gates_report_*.json from score_gates score")
    ap.add_argument("--g6-verdict", default=None)
    ap.add_argument("--g7-report", default=None)
    ap.add_argument("--amendments-attested", action="store_true",
                    help="operator attests PREREG_AMENDMENTS.md has no post-outcome "
                         "threshold change (required for program GO)")
    ap.add_argument("--variant", default="7b_v2")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        return _selftest()
    if not args.gates_report:
        ap.error("--gates-report is required (or --selftest)")
    with open(args.gates_report) as f:
        gates_report = json.load(f)
    g6 = g7 = None
    if args.g6_verdict and os.path.exists(args.g6_verdict):
        with open(args.g6_verdict) as f:
            g6 = json.load(f)
    if args.g7_report and os.path.exists(args.g7_report):
        with open(args.g7_report) as f:
            g7 = json.load(f)
    gd = gates_out_dir(args.variant, args.out_dir)
    decision = build_decision(gates_report, g6, g7, args.amendments_attested)
    out = write_outputs(decision, gd)
    print(f"[decision_table] wrote {out}; HALT={decision['halt']} "
          f"PROGRAM_GO={decision['program_go']}")
    return 3 if decision["halt"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
