"""Bounded probe of the ADMISSION contract on the real established pairs (review r2 F1, r3 F1a / F1b): materialise the captures of the principal protocol lists
into the run's cache (authenticated shards; about twenty captures, CPU, seconds), build the items, admit them under the recipe rules and report the
observation qualification, the recorded query provenance and qualification, the conjunctive admission and the physical-copy eligibility per item. Reads eligible rows only; nothing is fitted.

  principal_admission_probe.py --recipe R --out OUT --json REPORT.json"""
import argparse, json, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from encounter_field import stages as ST, manifest as MF, features as FE, arms as A, common as CO


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--recipe', required=True); ap.add_argument('--out', required=True); ap.add_argument('--json', required=True); a = ap.parse_args()
    cfg, rsha = ST.load_recipe(a.recipe); out = Path(a.out); M = ST._manifest(cfg, rsha, out); O = M['ordered']; rep = dict(written=CO.now(), recipe_sha256=rsha, manifest_sha256=M['ident']['manifest_sha256'], protocols={})
    cache = FE.TokenCache(out / 'cache'); bf = FE.BundleFeatures(); rules = cfg['cohort'].get('admission_rules') or A.ADMISSION_RULES
    for name in cfg['protocols']:
        pr = M['protocols'][name]; rows = {}
        for which in ('principal_fit', 'principal_eval'):
            ids = list(pr.get(which, [])); sub = O[O.pair_id.isin(set(ids))]; caps = sorted(set(sub.context) | set(sub.target))
            written, verified = cache.materialise(caps, M['views'], bf, lambda s: None) if caps else (0, 0)
            items = A.admit(A.items_from_pairs(sub, cache, ids, cfg['cohort'].get('qualified_query_sources', [])), 'principal', rules) if len(sub) else []; pr_ = A.PositionalPrior().fit(cache, caps) if caps else None; per = []
            for it in items:
                elig, why = A.copy_eligibility(it, cfg['evaluate'].get('copy_rules')); mp = A.pinhole_rotation_mapping(cache.read(it['context']), cache.read(it['target']), it['target_view'])[3] if elig else dict(status='unavailable', reason='; '.join(why))
                per.append(dict(pair_id=it['pair_id'], target_view=it['target_view'], item_qualification=it['item_qualification'], relative_query=it['relative_query'], query_sources=it['query_sources'], query_qualification=it['query_qualification'], observation_admissible=it['observation_admissible'], query_admissible=it['query_admissible'], admitted=it['admitted'], admission_reason=it['admission_reason'], providers=it['providers'], dist_m=it['dist_m'], physical_copy=mp['status'] + (': ' + mp['reason'] if mp.get('reason') else '')))
            vc = lambda k: pd.Series([it[k] for it in items]).value_counts().to_dict() if items else {}
            rows[which] = dict(pairs=len(ids), captures=len(caps), cache_written=written, cache_verified=verified, items=len(items), admitted=sum(1 for it in items if it['admitted']), observation_admissible=sum(1 for it in items if it['observation_admissible']), query_admissible=sum(1 for it in items if it['query_admissible']),
                               by_item_qualification=vc('item_qualification'), by_relative_query=vc('relative_query'), by_query_qualification=vc('query_qualification'), by_query_sources=vc('query_sources'),
                               physical_copy_status=pd.Series([p['physical_copy'] for p in per]).value_counts().to_dict() if per else {}, items_detail=per)
        rep['protocols'][name] = rows
    CO.save_json(Path(a.json), rep); print(json.dumps({n: {w: {k: v for k, v in r.items() if k != 'items_detail'} for w, r in rows.items()} for n, rows in rep['protocols'].items()}, indent=1))


if __name__ == '__main__': main()
