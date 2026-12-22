#!/usr/bin/env python3
"""Write the a26 preflight-only G2-PJ base recipe (Codex a25 review). It pins, all by absolute path and digest:
  - the a23 G2-P base recipe, the a23 plan record and the a24 fetch / compare records (the SAME 8 panoramas / 32 crops / 240 cached tiles);
  - the expected view / tile identities;
  - the exposure history at its live state;
  - the resource forecast (a24 compare basis);
  - the development entry, built from the a23 G2-P entry's units / parents / closure with this recipe's identity.
Nothing is read beyond metadata, and nothing is registered or requested.

  make_g2pj_recipe.py --out acquisition_recipe_a26_g2pj.json"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO, exposure as EX, exposure_dev_v2 as XD2, g2_parity_jpeg as GPJ

W, B = CO.WORK, CO.BULK


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args(); out = W / a.out
    if out.exists(): sys.exit(f'refused: {out} exists')
    pin = lambda p: dict(path=str(Path(p).resolve()), sha256=CO.sha(p))
    base_p = W / 'acquisition_recipe_a23_g2p.json'; base = CO.load_json(base_p); bg = base['g2p']
    views = [dict(v, capture=c) for c, vs in sorted(bg['views'].items()) for v in vs]; import pandas as pd; T = pd.read_parquet(B / 'a23_g2p/g2p_plan/tiles.parquet')
    h = base['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__()
    try: H.load(); hs = H.state()
    finally: H.__exit__()
    g = dict(stage='preflight', pixels_released=False, g2p_base=pin(base_p), g2p_plan_record=pin(B / 'a23_g2p/g2p_plan/g2p_plan.json'), g2p_fetch_record=pin(B / 'a24_g2p/g2p_fetch/g2p_fetch.json'), g2p_compare_record=pin(B / 'a24_g2p/g2p_compare/g2p_compare.json'),
             expected=dict(views=len(views), views_digest=CO.digest(sorted(v['observation_id'] for v in views)), tiles=len(T), tiles_digest=CO.digest(T.key.tolist())), lock_timeout_s=60.0,
             resources=dict(bulk_root=str(B), min_free_gib=150, forecast_bytes=50 * 2 ** 20, ram_gate=dict(need_gib=8), cost=dict(seconds_per_view=2.0, ram_peak_gib=1.0, basis='a24 G2-P compare (32 views ~20 s compute, peak RSS 0.87 GiB) x ~3 for the extra encode / decode and the two added comparisons; a forecast, never a threshold')))
    r = dict(schema='a26-g2pj-recipe-v1', revision='a26', written=CO.now(), executor='acquisition/g2_parity_jpeg.py', exposure_history=dict(root=h['root'], anchors=h['anchors'], expected=hs), g2pj=g,
             statement='preflight-only base for review (Codex a25 review): G2-PJ reads no pixel and registers nothing until a reviewed execution recipe (release fields only) is run; the original G2-P verdict stays NOT recovered')
    e0 = bg['development_entry']; r['g2pj']['development_entry'] = dict(GPJ.entry_identity(r, views), reuses=e0['reuses'], units=e0['units'], closure=e0['closure'])
    H = EX.History(h['root'], h['anchors']); H.__enter__()
    try: H.load(); XD2.check(H, r['g2pj']['development_entry'])
    finally: H.__exit__()
    GPJ.check_entry(r, views); CO.save_json(out, r); print(out, CO.sha(out), r['g2pj']['development_entry']['name'], hs)


if __name__ == '__main__': main()
