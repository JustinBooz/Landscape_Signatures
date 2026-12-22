"""CLI of the metadata intake and the bounded provider metadata recovery (graph_pipeline/attention_lane/metadata_intake; handoffs
v2_data/predictive_landscape_metadata_recovery_20261027/handoff.md and provider_metadata_handoff.md). CPU, single process; nothing reads images,
features or outer-test rows, fits or deploys. Only the provider stages make network requests: the pinned Apple coverage-metadata endpoint and the
Mapillary /images metadata endpoint, inside the persistent request / byte ledger, and only when the recipe declares network use. The ledger is the
provider authorization's ONE ledger, obtained through its registered binding (register_ledger, once): --out chooses where stage outputs are written,
never which ledger (budget) is used.

  run_metadata_intake.py --recipe R --out OUT register_ledger
  run_metadata_intake.py --recipe R --out OUT intake
  run_metadata_intake.py --recipe R --out OUT provider_apple --phase pilot|rest
  run_metadata_intake.py --recipe R --out OUT provider_mapillary --phase probe|refresh|skip
  run_metadata_intake.py --recipe R --out OUT provider_join"""
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from metadata_intake import common as MC


def log(m): print(f'[mi {time.strftime("%m-%d %H:%M:%S")}] {m}', flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--recipe', required=True); ap.add_argument('--out', required=True); ap.add_argument('stage', choices=['register_ledger', 'intake', 'provider_apple', 'provider_mapillary', 'provider_join']); ap.add_argument('--phase'); a = ap.parse_args()
    recipe, rsha = MC.load_recipe(a.recipe); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    phases = dict(provider_apple=('pilot', 'rest'), provider_mapillary=('probe', 'refresh', 'skip'))
    if a.stage in phases and a.phase not in phases[a.stage]: ap.error(f'{a.stage} needs --phase in {phases[a.stage]}')
    if a.stage not in phases and a.phase: ap.error(f'{a.stage} takes no --phase')
    if a.stage == 'register_ledger':
        from metadata_intake import dispatch as DS; DS.register(recipe, log); return
    if a.stage == 'intake':
        from metadata_intake import intake as IN; IN.run(recipe, rsha, out, log); return
    if a.stage == 'provider_join':
        from metadata_intake import join as JN; JN.run(recipe, rsha, out, log); return
    from metadata_intake import provider as PV
    r = (PV.apple if a.stage == 'provider_apple' else PV.mapillary)(recipe, rsha, out, a.phase, log)
    if isinstance(r, dict) and r.get('deferred'): log(f'DEFERRED: {r["provider"]} may not request before {time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(r["until"]))} (persisted); rerun the same command then'); sys.exit(3)


if __name__ == '__main__': main()
