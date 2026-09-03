"""Element-atlas driver: ea00 -> ea01 -> ea03 -> ea02 -> ea04 -> ea05 -> ea06.

Checkpoint-driven (every step skips when its output exists; --force re-runs),
resumable (--start / --only), and REGISTRATION-GATED: ea04+ (the verdict
tables) refuse while config/element_atlas_registration.yaml is `status: DRAFT`
unless --allow-draft is given (dry runs only), and always refuse without the
sha-pinned battery PASS marker (ea_common.require_battery). The heavy steps
(ea02 loads the full SAE code matrix; ea04 holds n_cells x M fields) run only
through the memory-gated queue: scripts/one_off/_run_element_atlas.sh.

Order rationale: ea03 (units) precedes ea02 (fields) so the frame -> cell /
zone / cluster assignment exists when the codes are in RAM and the
descriptive cluster composition + caption-frame codes are cut in one pass.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ea_common import atlas_dir, load_registration, log, require_battery  # noqa: E402

STEP = "run_atlas"
# (name, module, done-artifact relative to the atlas dir)
STEPS = [
    ("ea00", "ea00_registry", "registration.json"),
    ("ea01", "ea01_elements", "elements.parquet"),
    ("ea03", "ea03_units", "units/units_meta.json"),
    ("ea02", "ea02_fields", "fields/fields_meta.json"),
    ("ea04", "ea04_membership", "membership.parquet"),
    ("ea05", "ea05_language", "language.parquet"),
    ("ea06", "ea06_synthesis", "element_atlas.parquet"),
]
VERDICT_STEPS = {"ea04", "ea05", "ea06"}


def _run_step(name, module, variant, reg, force, extra):
    import importlib
    mod = importlib.import_module(module)
    if name == "ea00":
        import json
        res = mod.resolve(variant, reg)
        res["registration"] = reg
        out = os.path.join(atlas_dir(variant), "registration.json")
        with open(out, "w") as f:
            json.dump(res, f, indent=1, default=str)
        return 0
    if name == "ea01":
        out = os.path.join(atlas_dir(variant), "elements.parquet")
        el, landed = mod.build(variant, reg)
        el.to_parquet(out, index=False)
        log(name, f"{len(el):,} elements; pairs landed {landed} -> {out}")
        return 0
    kw = {"force": force}
    if name == "ea04" and extra.get("n_perm"):
        kw["n_perm"] = extra["n_perm"]
    if name == "ea05":
        if extra.get("n_perm_lang"):
            kw["n_perm"] = extra["n_perm_lang"]
        if extra.get("limit"):
            kw["limit"] = extra["limit"]
    if name == "ea06":
        kw["no_rasters"] = bool(extra.get("no_rasters"))
        if extra.get("n_sheets"):
            kw["n_sheets"] = extra["n_sheets"]
    return mod.run(variant, reg, **kw) or 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default=None)
    ap.add_argument("--start", default=None, help="first step name (ea00..ea06) in pipeline order")
    ap.add_argument("--only", default=None, help="run exactly this step")
    ap.add_argument("--force", action="store_true", help="re-run steps whose output exists")
    ap.add_argument("--allow-draft", action="store_true",
                    help="permit ea04+ while the registration is DRAFT (dry runs only; "
                         "outputs are NOT a deliverable)")
    ap.add_argument("--n-perm", type=int, default=None, help="ea04 torus draws override (dry runs)")
    ap.add_argument("--n-perm-lang", type=int, default=None, help="ea05 redraws override (dry runs)")
    ap.add_argument("--limit", type=int, default=None, help="ea05: first N eligible elements (dry runs)")
    ap.add_argument("--n-sheets", type=int, default=None)
    ap.add_argument("--no-rasters", action="store_true")
    a = ap.parse_args()
    reg = load_registration()
    variant = a.variant or reg["anchor_variant"]
    names = [s[0] for s in STEPS]
    if a.only:
        todo = [s for s in STEPS if s[0] == a.only]
    else:
        i0 = names.index(a.start) if a.start else 0
        todo = STEPS[i0:]
    if not todo:
        raise SystemExit(f"[{STEP}] unknown step; choose from {names}")
    if any(s[0] in VERDICT_STEPS for s in todo):
        if str(reg.get("status", "DRAFT")).upper() != "REGISTERED" and not a.allow_draft:
            raise SystemExit(f"[{STEP}] REFUSED: registration status is {reg.get('status')!r}; "
                             f"ea04+ produce verdict tables only under status REGISTERED "
                             f"(use --allow-draft for a dry run, whose outputs are not deliverables)")
        require_battery(STEP)
    extra = {"n_perm": a.n_perm, "n_perm_lang": a.n_perm_lang, "limit": a.limit,
             "n_sheets": a.n_sheets, "no_rasters": a.no_rasters}
    adir = atlas_dir(variant)
    log(STEP, f"variant {variant}; registration {reg.get('status')} v{reg.get('version')}; "
              f"steps {[s[0] for s in todo]}; atlas dir {adir}")
    for name, module, done in todo:
        art = os.path.join(adir, done)
        if os.path.exists(art) and not a.force and name not in ("ea00",):
            log(STEP, f"{name} SKIP (exists) {art}")
            continue
        t0 = time.time()
        log(STEP, f"{name} START")
        try:
            rc = _run_step(name, module, variant, reg, a.force, extra)
        except SystemExit as e:
            log(STEP, f"{name} REFUSED/EXIT: {e}")
            return 2
        if rc not in (0, None) or not os.path.exists(art):
            log(STEP, f"{name} FAILED rc={rc} (artifact {art} missing) -> resume with --start {name}")
            return 1
        log(STEP, f"{name} DONE ({time.time() - t0:.0f}s)")
    log(STEP, "all requested steps done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
