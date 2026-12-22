"""CLI of the m6 consumer bridge (graph_pipeline/attention_lane/consumer_bridge; handoff
v2_data/predictive_landscape_metadata_recovery_20261027/reviews/m6/handoff.md). CPU, single process; bounded feature reads of the principal captures
through the accepted readers; no fitting, selection or prediction evaluation; no new features, pixels, network or sealed rows.

  run_consumer_bridge.py --recipe R --out OUT      # run, or authenticated reuse of a completed stage (changed input / code / output refuses)"""
import argparse, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from metadata_intake import common as MC


def log(m): print(f'[cb {time.strftime("%m-%d %H:%M:%S")}] {m}', flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--recipe', required=True); ap.add_argument('--out', required=True); a = ap.parse_args()
    recipe, rsha = MC.load_recipe(a.recipe); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    from consumer_bridge import stage as ST
    ST.run(recipe, rsha, out, log)


if __name__ == '__main__': main()
