"""CLI of the m5 source-integration stage (graph_pipeline/attention_lane/source_integration; handoff
v2_data/predictive_landscape_metadata_recovery_20261027/reviews/sidecar_recheck_20261027/m5_handoff.md). CPU, single process, metadata and synthetic
arrays only: no network, no pixels, no teacher / GPU work, no fitting, no sealed rows.

  run_source_integration.py --recipe R --out OUT                 # run, or authenticated reuse of a completed stage (changed input refuses)
  run_source_integration.py --recipe R --build-native-index P    # header scan of the admitted native-Apple archives -> selected meta.json member
                                                                 # index (no image payloads); refuses to overwrite a different existing index"""
import argparse, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from metadata_intake import common as MC


def log(m): print(f'[si {time.strftime("%m-%d %H:%M:%S")}] {m}', flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--recipe', required=True); g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--out'); g.add_argument('--build-native-index'); a = ap.parse_args()
    recipe, rsha = MC.load_recipe(a.recipe)
    from source_integration import stage as ST
    if a.build_native_index:
        p = Path(a.build_native_index); _, _, ctx = ST.authenticate(recipe, with_index=False, log=log)
        I = ST.build_native_index(ctx['nat']); tmp = p.with_name(p.name + '.built')
        MC.save_parquet(I, tmp); ST.read_native_index(I, ctx['nat'])   # immediate bounded-seek re-read of every indexed member
        if p.exists():
            same = MC.sha_file(p) == MC.sha_file(tmp); tmp.unlink()
            if not same: raise SystemExit(f'{p} exists and differs from the rebuilt index: refused')
            log(f'{p} exists and equals the rebuilt index'); return
        tmp.replace(p); log(f'native sidecar index: {len(I)} members over {I.archive.nunique()} archives -> {p} sha256 {MC.sha_file(p)}'); return
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); ST.run(recipe, rsha, out, log)


if __name__ == '__main__': main()
