#!/usr/bin/env python
"""Run the certified s39 (or its FD-lineage wrapper) against the CONVERGED scene dictionary without editing either
module or the committed registration: `element_atlas.ea_common.load_registration` is patched at runtime so
`dictionary.tag` reads `native4096conv` (the cooled 7B fit, `v2/sae_fit_to_convergence_prereg.md`), which makes s39
resolve `sae_native4096conv_m32768_k64_codes.npz` through its normal stem rule. Everything else — units, nulls, BH
family, badges, caption stores — is the registered path.

Usage:  python s39_conv_run.py s39 <step> [args…]          # e.g. s39 fields --force
        python s39_conv_run.py s39fd build|run|montages     # the FD-lineage arm (45-lineage map)
"""
import os
import sys

REPO = "/home/jubooz/landscape_signatures"
sys.path.insert(0, os.path.join(REPO, "graph_pipeline"))
sys.path.insert(0, os.path.join(REPO, "graph_pipeline", "element_atlas"))
TAG = os.environ.get("SCENE_TAG", "native4096conv")

from element_atlas import ea_common as EA  # noqa: E402

_orig = EA.load_registration


def _patched(path=EA.REG_PATH):
    reg = _orig(path)
    reg["dictionary"] = dict(reg["dictionary"]); reg["dictionary"]["tag"] = TAG
    return reg


EA.load_registration = _patched
import s39_regional_atoms as S39  # noqa: E402
S39.load_registration = _patched if hasattr(S39, "load_registration") else getattr(S39, "load_registration", None)
try:
    from element_atlas import ea02_fields as EA02
    EA02.load_registration = _patched
except Exception:
    pass


def main():
    which = sys.argv[1]
    codes = os.path.join(REPO, "graph_pipeline", "outputs_v2_7b", "interrogation", f"sae_{TAG}_m32768_k64_codes.npz")
    if not os.path.exists(codes):
        raise SystemExit(f"[s39-conv] REFUSE: converged scene codes absent: {codes}")
    print(f"[s39-conv] dictionary tag -> {TAG} ({codes})", flush=True)
    if which == "s39":
        sys.argv = ["s39_regional_atoms.py"] + sys.argv[2:]
        return S39.main()
    if which == "s39fd":
        import s39_fd_lineages as FD
        return {"build": FD.build, "run": FD.run, "montages": FD.montages}[sys.argv[2]]() or 0
    raise SystemExit("usage: s39_conv_run.py s39 <step> … | s39fd build|run|montages")


if __name__ == "__main__":
    sys.exit(main())
