"""CLI of the acquisition phase stages (graph_pipeline/attention_lane/acquisition; handoff v2/predictive_landscape_targeted_acquisition_20261028.md).

  run_acquisition.py --recipe R --out OUT STAGE      # STAGE: native_panel | native_camera | settings_plan | provider_screen | exact_refresh | image_pilot (scope / fetch per recipe)
                                                    #        | pilot_teacher (bind / camera_diagnostic / preflight per recipe; parity / extract only when released) | gap_plan (a10 CPU planning) | native_te (a11: preflight; the run only when released)
Every stage authenticates its inputs before completed reuse (changed input / code / output refuses). Network is used only by provider_screen / exact_refresh (metadata, through
the authorization ledger) and image_pilot fetch (reviewed assets only, through its own ledger), each only when its recipe authorizes it."""
import argparse, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from metadata_intake import common as MC


def log(m): print(f'[acq {time.strftime("%m-%d %H:%M:%S")}] {m}', flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--recipe', required=True); ap.add_argument('--out', required=True); ap.add_argument('stage', choices=['native_panel', 'native_camera', 'settings_plan', 'provider_screen', 'exact_refresh', 'image_pilot', 'pilot_teacher', 'gap_plan', 'native_te', 'prep_a13', 'prep_a14', 't1b_front', 'p4_refresh', 'prep_a18', 'prep_a19', 'g2_refresh', 'prep_a20', 'prep_a21', 'g2_dev', 'g2_parity', 'g2_dev_v2', 'g2_parity_v2', 'g2_parity_v3', 'g2_parity_jpeg', 'prep_a27', 'g2d2_refresh', 'g2d2_refresh_v2', 'g2_dev2', 'g2_dev3', 'prep_a34', 'prep_a35', 'pano_tranche', 'pano_tranche_v2']); a = ap.parse_args()
    recipe, rsha = MC.load_recipe(a.recipe); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    import importlib; mod = importlib.import_module(f'acquisition.{a.stage}'); mod.run(recipe, rsha, out, log)


if __name__ == '__main__': main()
