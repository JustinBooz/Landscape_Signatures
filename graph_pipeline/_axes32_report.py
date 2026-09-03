"""Compare the axes32 signal-subspace battery against the registered
native4096 verdicts (T1 drowning test). Reads the tag-suffixed axes32 stashes
written by _run_axes32_battery.sh plus the live (restored) native artifacts.
Writes outputs/axes32_battery_report.{json,md}."""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402

OUT = config.OUTPUT_DIR


def _j(p):
    p = os.path.join(OUT, p)
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    rep = {"question": "Do discrete types appear when the battery runs purely "
                       "in the 32-axis SIGNAL subspace? (drowning test T1)"}

    la = np.load(os.path.join(OUT, "leiden_axes32_k100_snn_jaccard_res100_seed0.npy"))
    ln = np.load(os.path.join(OUT, "leiden_native4096_k100_snn_jaccard_res100_seed0.npy"))
    from sklearn.metrics import adjusted_mutual_info_score
    rng = np.random.default_rng(0)
    ss = rng.choice(len(la), 1_000_000, replace=False)
    rep["leiden"] = {"K_axes32": int(len(np.unique(la))),
                     "K_native": int(len(np.unique(ln))),
                     "ami_axes32_vs_native_1M": round(float(
                         adjusted_mutual_info_score(la[ss], ln[ss])), 4)}

    h_a, h_n = _j("persistent_homology_axes32.json"), _j("persistent_homology_native4096.json")
    rep["h0"] = {k: {"components": h.get("raw_connected_components"),
                     "largest": h.get("largest_component_fraction"),
                     "verdict": h.get("verdict", "")[:90]}
                 for k, h in (("axes32", h_a), ("native", h_n)) if h}

    c_a, c_n = _j("clusterability_report_axes32.json"), _j("clusterability_report.json")
    def _cslice(c):
        if not c:
            return None
        out = {"verdict": c.get("verdict", "")[:90]}
        for key in ("twonn", "twonn_id", "dip_nn_distance", "hdbscan_noise",
                    "gap_statistic"):
            if key in c:
                v = c[key]
                out[key] = {kk: v[kk] for kk in v if isinstance(v[kk], (int, float, str))} \
                    if isinstance(v, dict) else v
        return out
    rep["s07g_sphere"] = {"axes32": _cslice(c_a), "native": _cslice(c_n)}

    m_a = _j("clusterability_report_manifoldnull_axes32.json")
    m_n = _j("clusterability_report_manifoldnull.json")
    def _v2(m):
        g = (m or {}).get("gap_statistic") or {}
        return {"gap": g.get("gap"), "s_k": g.get("s_k"),
                "n_modes": g.get("n_modes_above_flat_max_mean")}
    rep["v2_modes"] = {"axes32": _v2(m_a), "native": _v2(m_n)}

    def _noise(p):
        p = os.path.join(OUT, p)
        if not os.path.exists(p):
            return None
        df = pd.read_csv(p)
        return [{"setting": r["setting"], "n_clusters": int(r["n_clusters"]),
                 "pct_noise": round(float(r["pct_noise"]), 1)}
                for _, r in df.iterrows()]
    rep["hdbscan"] = {"axes32": _noise("hdbscan_noise_summary_axes32.csv"),
                      "native": _noise("hdbscan_noise_summary.csv")}

    arch_flags = []
    if h_a:
        arch_flags.append(("h0", "archipelago" in h_a.get("verdict", "")))
    if c_a:
        arch_flags.append(("s07g", "archipelago" in c_a.get("verdict", "")))
    v2a = _v2(m_a)
    if v2a["gap"] is not None:
        arch_flags.append(("v2_modes", bool(v2a["n_modes"] and v2a["n_modes"] > 0)))
    n_arch = sum(1 for _, f in arch_flags if f)
    rep["verdict"] = (
        f"{n_arch}/{len(arch_flags)} instruments read discreteness in the signal "
        f"subspace ({dict(arch_flags)}). "
        + ("SIGNAL-SUBSPACE ARCHIPELAGO — the raw-space continuum verdict was "
           "hiding drowned structure; major caveat." if n_arch >= 2 else
           "The continuum survives in the signal-only subspace — the drowning "
           "explanation is not supported at the representation level."))

    jp = os.path.join(OUT, "axes32_battery_report.json")
    json.dump(rep, open(jp, "w"), indent=1)
    md = ["# axes32 signal-subspace battery — drowning test (T1)", "",
          rep["question"], "", f"**Verdict:** {rep['verdict']}", "",
          "```json", json.dumps({k: v for k, v in rep.items()
                                 if k not in ("question", "verdict")}, indent=1),
          "```", ""]
    open(os.path.join(OUT, "axes32_battery_report.md"), "w").write("\n".join(md))
    print(f"[axes32-report] {rep['verdict']}")
    print(f"[axes32-report] wrote {jp} + .md")


if __name__ == "__main__":
    main()
