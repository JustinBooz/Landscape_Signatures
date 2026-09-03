"""
Step 21 — equivalence / minimum-detectable-effect bound for the continuum claim.
================================================================================
The continuum verdict is a stack of NON-rejections (0 persistent density modes,
dip n.s., tiny H0 gap, EOM collapse). Absence of evidence is not evidence of
absence — UNLESS the instruments' detection floor is measured. This step turns
the certified synthetic battery's overlap sweep (K=8 equal-mass orthogonal
modes, D=64, n=150k, noise sigma sweep) into a formal detection bracket per
instrument, then states the real-data result as a BOUNDED equivalence claim:

    "All instruments read continuum on all three backbones; on the registered
     battery the suite detects K=8 equal-mass modes down to separation
     >= s_hi (bracket [s_lo, s_hi]); therefore any comparable discrete
     structure in the real corpus, if present, has separation below s_hi."

Detection definitions, the sweep grid, and the optional refinement grid are
REGISTERED in config/stats_extension_preregistration.yaml (mde_equivalence) —
no post-hoc choices. Battery n=150k <= real n=7.2M, so detection power on the
real corpus is >= battery power: the bound is conservative. Scope limits
(equal-mass, isotropic) are stated in the report body, not fine print.

Pure harvest — reads ONLY existing battery + real-run artifacts; computes
nothing heavy. NOT in run_pipeline.STEPS. CPU-only, seconds.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import glob
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rigor
import config

HERE = os.path.dirname(os.path.abspath(__file__))
PREREG_PATH = os.path.join(os.path.dirname(HERE), "config",
                           "stats_extension_preregistration.yaml")
BATTERY_DIR = os.path.join(HERE, "outputs_synthetic")
K_TRUE = 8


def _is_one_directional(variant):
    """AIM-7B is a deliberately-weaker robustness control whose G6 evidence is
    registered ONE-DIRECTIONAL (PREREG_AMENDMENTS #4): continuum on AIM is weak
    evidence FOR generality and may NOT be cited as confirmation; persistent
    modes on AIM are STRONG evidence AGAINST."""
    return str(variant).startswith("aim")


def _corpus_n(vdir):
    p = os.path.join(vdir, "embeddings_normed_shape.json")
    if os.path.exists(p):
        try:
            return int(json.load(open(p))["shape"][0])
        except Exception:
            return None
    return None


def _pick_s07g_report(vdir):
    """Prefer the D5 scene-deduped s07g report when one exists (WSF_READINESS
    B16: 'prefer the deduped s07g reports once they exist'); fall back to the
    plain full-row report, recording which was used."""
    dedup = sorted(glob.glob(os.path.join(vdir, "clusterability_report*dedup*.json")))
    if dedup:
        return dedup[0], True
    return os.path.join(vdir, "clusterability_report.json"), False


def _load_prereg():
    import yaml
    with open(PREREG_PATH) as f:
        full = yaml.safe_load(f)
    return full["mde_equivalence"]


def _harvest_battery(prereg):
    """Per-sigma instrument outcomes from the existing battery artifacts."""
    rows = []
    factor = float(prereg["h0_sane_mode_factor"])
    for sigma in prereg["overlap_sigmas"]:
        name = f"overlap_s{int(round(sigma * 100)):02d}"
        d = os.path.join(BATTERY_DIR, name)
        rep_p = os.path.join(d, "clusterability_report.json")
        if not os.path.exists(rep_p):
            rows.append({"dataset": name, "sigma": sigma, "missing": True})
            continue
        rep = json.load(open(rep_p))
        truth = json.load(open(os.path.join(d, "truth.json"))) \
            if os.path.exists(os.path.join(d, "truth.json")) else {}
        sep = math.sqrt(2.0) / sigma          # orthonormal centers, chord sqrt(2)
        h0_n = rep.get("h0_n_persistent")
        rows.append({
            "dataset": name, "sigma": float(truth.get("sigma", sigma)),
            "separation": sep,
            "verdict": rep.get("verdict"),
            "h0_n_persistent": h0_n,
            "h0_gap_ratio": rep.get("h0_gap_ratio"),
            "detect_suite": bool(str(rep.get("verdict", "")).startswith("archipelago")),
            "detect_h0": bool(h0_n is not None and 2 <= h0_n <= factor * K_TRUE),
        })
    return rows


def _brackets(rows):
    ok = [r for r in rows if not r.get("missing")]
    seps = [r["separation"] for r in ok]
    out = {}
    for inst in ("suite", "h0"):
        det = [r[f"detect_{inst}"] for r in ok]
        out[inst] = rigor.detection_bracket(seps, det)
    return out


def _harvest_real():
    """Per-variant instrument outcomes, GENERATION-SCOPED (WSF_READINESS B16):
    the variant->dir map comes from config.all_variant_output_dirs(), so a v1
    run harvests only the canonical dirs and a *_v2 run only outputs_v2_* —
    never a mix, and never v1 state written from a v2 invocation."""
    real = {}
    for v, d in config.all_variant_output_dirs().items():
        entry = {"one_directional": _is_one_directional(v)}
        rep_p, dedup = _pick_s07g_report(d)
        if os.path.exists(rep_p):
            rep = json.load(open(rep_p))
            entry["verdict"] = rep.get("verdict")
            entry["h0_n_persistent"] = rep.get("h0_n_persistent")
            entry["h0_gap_ratio"] = rep.get("h0_gap_ratio")
            entry["continuum"] = not str(rep.get("verdict", "")).startswith("archipelago")
            entry["s07g_report"] = os.path.basename(rep_p)
            entry["scene_deduped"] = dedup
        dim = config._VARIANT_CONFIG[v]["embedding_dim"]
        entry["tag"] = f"native{dim}"
        ts_p = os.path.join(d, f"tooling_sensitivity_native{dim}.json")
        if os.path.exists(ts_p):
            ts = json.load(open(ts_p))
            modes = (ts.get("gap_null_axis", {}).get("by_null", {})
                       .get("modes_k100", {}))
            entry["gapV2_n_modes"] = modes.get("n_modes")
            entry["gapV2_gap"] = modes.get("gap")
            entry["gapV2_fires"] = modes.get("fires")
        n = _corpus_n(d)
        if n:
            entry["n"] = n
        real[v] = entry
    return real


def _statement(brackets, real, prereg):
    # ANY backbone reading discrete structure — including the one-directional
    # AIM control (modes on AIM are STRONG evidence against, amendment #4) —
    # blocks the equivalence claim.
    any_discrete = any((e.get("continuum") is False) or e.get("gapV2_fires", False)
                       for e in real.values() if e)
    # The claim itself is CARRIED only by the verdict-carrier backbones: AIM's
    # continuum reading is one-directional and may not be cited as confirmation.
    carriers = {v: e for v, e in real.items()
                if e and not e.get("one_directional")}
    controls = {v: e for v, e in real.items()
                if e and e.get("one_directional")}
    carriers_cont = bool(carriers) and all(
        e.get("continuum") and not e.get("gapV2_fires", False)
        for e in carriers.values())
    su = brackets["suite"]
    lo, hi = su["bracket"]
    if any_discrete or not carriers_cont:
        return ("EQUIVALENCE CLAIM NOT ISSUED: at least one backbone/instrument "
                "reads discrete structure (or a verdict-carrier backbone is "
                "missing its continuum reading) — the MDE bound is moot; report "
                "the detection instead.")
    ns = [e["n"] for e in real.values() if e.get("n")]
    n_txt = f"real n≈{min(ns):,}" if ns else "the full real corpus n"
    aim_txt = ""
    if controls:
        cn = ", ".join(sorted(controls))
        aim_txt = (f" NOTE {cn}: a deliberately-weaker ONE-DIRECTIONAL control "
                   f"(registered, PREREG_AMENDMENTS #4) — its continuum reading "
                   f"is recorded as a non-falsification only and is NOT cited "
                   f"as confirmation; the claim is carried by "
                   f"{', '.join(sorted(carriers))}.")
    return (
        f"All verdict-carrier backbones ({', '.join(sorted(carriers))}) read "
        f"continuum (0 persistent density modes; verdict strings "
        f"non-archipelago), and no backbone reads discrete structure. On the "
        f"registered battery sweep the full verdict suite detects K={K_TRUE} "
        f"equal-mass orthogonal modes down to separation (center distance / "
        f"noise sd) >= {hi:.1f} (bracket [{lo:.1f}, {hi:.1f}]"
        f"{'' if su['monotone'] else '; NON-MONOTONE — inspect'}). "
        f"Equivalence statement: any comparable discrete structure in the "
        f"real corpus, if present, has separation < {hi:.1f} noise-sd — "
        f"i.e. modes blurred at least ~{hi:.0f}x less separated than the "
        f"battery's clearly-detected regime. Battery n=150k <= {n_txt}, "
        f"so real-corpus detection power is at least battery power: the "
        f"bound is conservative. SCOPE: equal-mass K={K_TRUE}, isotropic "
        f"noise; unequal-mass or anisotropic structure is NOT covered. The "
        f"registered refinement grid (sigma={prereg['refinement_sigmas']}) "
        f"can narrow the bracket when budget allows." + aim_txt)


def run(args):
    prereg = _load_prereg()
    # GENERATION-SCOPED hub output (WSF_READINESS B16): v2 runs write into the
    # v2 hub (outputs_v2_7b/stats_ext, milestone-suffixed under V2_MILESTONE),
    # never into the registered v1 state.
    if config.VARIANT.endswith("_v2"):
        hub_dir = config.all_variant_output_dirs().get("7b_v2")
        if hub_dir is None:
            sfx = f"_{config.V2_MILESTONE}" if getattr(config, "V2_MILESTONE", "") else ""
            hub_dir = os.path.join(HERE, f"outputs_v2_7b{sfx}")
    else:
        hub_dir = os.path.join(HERE, "outputs")
    out_dir = os.path.join(hub_dir, "stats_ext")
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, "mde_equivalence.json")
    if os.path.exists(out_json) and not args.force:
        print(f"checkpoint present, skipping: {out_json}")
        return 0

    rows = _harvest_battery(prereg)
    missing = [r["dataset"] for r in rows if r.get("missing")]
    if missing:
        print(f"WARNING: battery datasets missing: {missing}")
    brackets = _brackets(rows)
    real = _harvest_real()
    statement = _statement(brackets, real, prereg)

    report = {"step": "s21_equivalence_mde", "prereg": prereg,
              "generation": "v2" if config.VARIANT.endswith("_v2") else "v1",
              "variants": sorted(real),
              "battery_sweep": rows, "brackets": brackets,
              "real_data": real, "equivalence_statement": statement,
              "separation_def": prereg["separation_def"], "K_true": K_TRUE}
    with open(out_json + ".tmp", "w") as f:
        json.dump(report, f, indent=2)
    os.replace(out_json + ".tmp", out_json)

    md = ["# s21 equivalence / minimum-detectable-effect", "",
          "| sigma | separation | suite | h0 (n_persistent) | verdict |",
          "|---|---|---|---|---|"]
    for r in rows:
        if r.get("missing"):
            md.append(f"| {r['sigma']} | — | MISSING | — | — |")
            continue
        md.append(f"| {r['sigma']} | {r['separation']:.1f} | "
                  f"{'DET' if r['detect_suite'] else 'miss'} | "
                  f"{'DET' if r['detect_h0'] else 'miss'} ({r['h0_n_persistent']}) | "
                  f"{str(r['verdict'])[:42]}... |")
    md += ["", "## Brackets (separation = center distance / noise sd)", ""]
    for inst, br in brackets.items():
        md.append(f"- **{inst}**: bracket {br['bracket']}, monotone={br['monotone']}")
    md += ["", "## Real data", ""]
    for v, e in real.items():
        od = " (ONE-DIRECTIONAL control)" if e.get("one_directional") else ""
        md.append(f"- **{v}/{e.get('tag', '?')}**{od}: continuum={e.get('continuum')}, "
                  f"gapV2 n_modes={e.get('gapV2_n_modes')}, gap={e.get('gapV2_gap')}, "
                  f"s07g_report={e.get('s07g_report')} "
                  f"(scene_deduped={e.get('scene_deduped')})")
    md += ["", "## Statement", "", statement, ""]
    with open(out_json.replace(".json", ".md"), "w") as f:
        f.write("\n".join(md))
    print(f"wrote {out_json}")
    print(statement)
    return 0


def selftest():
    """Bracket + statement logic on synthetic harvests (no IO)."""
    rows = [{"dataset": f"s{i}", "sigma": s, "separation": math.sqrt(2) / s,
             "detect_suite": s <= 0.10, "detect_h0": s <= 0.18,
             "h0_n_persistent": 3 if s <= 0.18 else 149_999, "verdict": "x"}
            for i, s in enumerate([0.10, 0.18, 0.30, 0.55, 0.80])]
    br = _brackets(rows)
    assert br["suite"]["bracket"][1] == rows[0]["separation"]
    assert br["h0"]["bracket"][1] == rows[1]["separation"]
    assert br["suite"]["monotone"] and br["h0"]["monotone"]
    real_cont = {"7b": {"continuum": True, "gapV2_fires": False},
                 "vith16plus": {"continuum": True, "gapV2_fires": False}}
    st = _statement(br, real_cont, {"refinement_sigmas": [0.12]})
    assert "Equivalence statement" in st and "conservative" in st
    real_det = {"7b": {"continuum": False}}
    st2 = _statement(br, real_det, {"refinement_sigmas": []})
    assert "NOT ISSUED" in st2
    # one-directional AIM semantics (PREREG_AMENDMENTS #4):
    v2_cont = {"7b_v2": {"continuum": True, "gapV2_fires": False, "n": 13_800_000},
               "vjepa2_v2": {"continuum": True, "gapV2_fires": False},
               "aim_v2": {"continuum": True, "gapV2_fires": False,
                          "one_directional": True}}
    st3 = _statement(br, v2_cont, {"refinement_sigmas": [0.12]})
    assert "Equivalence statement" in st3 and "NOT cited as confirmation" in st3
    assert "aim_v2" in st3 and "7b_v2" in st3
    # modes on AIM = strong evidence AGAINST -> claim blocked:
    v2_aim_det = dict(v2_cont, aim_v2={"continuum": False, "one_directional": True})
    assert "NOT ISSUED" in _statement(br, v2_aim_det, {"refinement_sigmas": []})
    # only the control present (no verdict carrier) -> never issued:
    only_aim = {"aim_v2": {"continuum": True, "one_directional": True}}
    assert "NOT ISSUED" in _statement(br, only_aim, {"refinement_sigmas": []})
    print("s21 SELFTEST PASS  (brackets + statement logic + AIM one-directional)")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    sys.exit(selftest() if a.selftest else run(a))
