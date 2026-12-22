"""CLI of the m4 Apple crop-camera provenance stage (graph_pipeline/attention_lane/crop_provenance; handoff
v2_data/predictive_landscape_metadata_recovery_20261027/reviews/m4/handoff.md). CPU, single process, metadata and synthetic arrays only: no network,
no real image pixels, no teacher / GPU work, no fitting.

  run_crop_provenance.py --recipe R --out OUT          # run, or authenticated reuse of a completed stage (changed input refuses)"""
import argparse, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from metadata_intake import common as MC


def log(m): print(f'[cp {time.strftime("%m-%d %H:%M:%S")}] {m}', flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--recipe', required=True); ap.add_argument('--out', required=True); a = ap.parse_args()
    recipe, rsha = MC.load_recipe(a.recipe); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    from crop_provenance import stage as ST
    ST.run(recipe, rsha, out, log)


if __name__ == '__main__': main()
