"""Seconds per optimisation step at production token counts on the bounded cohort (CPU): a measurement for the runtime forecast, no artefact kept.
  timing_probe.py --recipe R --out OUT --protocol P --tokens 1089 --steps 5 --budget 64"""
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
import numpy as np, torch
from encounter_field import stages as ST, arms as A, model as MD, fit as FT, common as CO


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--recipe', required=True); ap.add_argument('--out', required=True); ap.add_argument('--protocol', required=True); ap.add_argument('--tokens', type=int, default=1089); ap.add_argument('--steps', type=int, default=5); ap.add_argument('--budget', type=int, default=64); ap.add_argument('--batch', type=int, default=4); ap.add_argument('--write', required=True); a = ap.parse_args()
    cfg, rsha = ST.load_recipe(a.recipe); d, rec, fit, ev, cache = ST._cohort(a.out, a.protocol); c2 = ST.model_cfg(cfg, a.budget); CO.deterministic(0); torch.set_num_threads(cfg['fit']['threads'])
    items = A.items_from_pairs(fit, cache, fit.pair_id.tolist(), cfg['cohort'].get('qualified_query_sources', [])); out = {}
    for arm in ('spatial', 'pooled'):
        m = MD.build(c2['model'], arm); opt = torch.optim.AdamW(m.parameters(), lr=1e-4); rng = np.random.default_rng(0); times = []
        for i in range(a.steps + 1):
            b = A.collate(items[(i * a.batch) % len(items):(i * a.batch) % len(items) + a.batch], cache, a.tokens, rng); t0 = time.time(); loss = MD.feature_loss(m(b['ctx'], b['qry']), b['obs'], b['scored']); opt.zero_grad(); loss.backward(); opt.step(); times.append(time.time() - t0)
        out[arm] = dict(seconds_per_step_median=float(np.median(times[1:])), seconds_per_step_max=float(max(times[1:])), tokens_per_view=a.tokens, batch=a.batch, context_tokens_max=int(b['ctx']['mask'].sum(1).max()), threads=cfg['fit']['threads'], steps_timed=a.steps)
    out['note'] = 'CPU, bounded cohort; a production forecast scales these by steps x epochs x arms x budgets and must be re-measured on the production device'; CO.save_json(a.write, out); print(json.dumps(out))


if __name__ == '__main__': main()
