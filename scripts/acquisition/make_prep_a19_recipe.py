#!/usr/bin/env python3
"""Write the a19 prep recipe (Codex a18 review; CPU integration + the G2 proposal).

The recipe binds:
  * every a18 binding (settings plan, provider screen, a14 prep, the a17 P4 plan / run, native and T1b qualification pins, m6, d3, the images
    ledger, the pinned producer, the P4 execution recipe, the post-a17 history and authorization states);
  * the reviewer-accepted extension artifact by its EXACT digest (refuses any other bytes);
  * the G2 planning parameters.
Yield evidence is read from the frozen T1 / T1b tilt records, never typed. The planning floor of the frozen G2-V cap is the Wilson 95 % lower bound
of the LOWEST observed Apple estimator-ok rate (native T1 back + front). Caps: per-attempt 256 KiB (11x the largest measured Google photometa
answer, 22.7 kB decoded), 32 KiB mean, 10 % retry slack, the accepted timeouts and pacing.

  make_prep_a19_recipe.py --out acquisition_recipe_a19_prep.json"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
import pandas as pd
from acquisition import common as CO, g2_plan as G2

W = CO.WORK; ACCEPTED = 'reviews/a18/accepted_front_archive_extension.json'; ACCEPTED_SHA = '1bfabc44af8d94db6d2389044d85eacebaa7e64bcf85ab4f2ea4d640ec9617de'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args(); out = Path(a.out) if Path(a.out).is_absolute() else W / a.out
    if out.exists(): sys.exit(f'refused: {out} exists')
    r18 = CO.load_json(W / 'generations/a18/config/acquisition_recipe_a18_prep.json')
    if CO.sha(W / 'generations/a18/config/acquisition_recipe_a18_prep.json') != CO.load_json(W / 'generations/a18/source_manifest.json')['files']['config/acquisition_recipe_a18_prep.json']: sys.exit('refused: the a18 recipe is not its frozen copy')
    if CO.sha(W / ACCEPTED) != ACCEPTED_SHA: sys.exit('refused: the accepted artifact is not the reviewed bytes')
    p18 = r18['prep18']; p4 = CO.load_json(p18['p4_recipe']['path'])
    t1 = pd.read_parquet(W / 'generations/a12/outputs/native_te/tilt.parquet'); t1b = pd.read_parquet(W / 'generations/a17/outputs/t1b_front/tilt.parquet')
    y1 = (int(t1.est_ok.sum()), int(len(t1))); y1b = (int(t1b.est_ok.sum()), int(len(t1b))); floor = round(G2.wilson_low(*y1), 4)
    prep19 = dict(p18, accepted_extension=dict(path=str(W / ACCEPTED), sha256=ACCEPTED_SHA, reviews_root=str(W / 'reviews')), handoff_sha256=p4['provider_screen']['authorization']['handoff_sha256'],
                  g2=dict(seed=20261028, confidence=0.95, p_floor=floor, pair_min_m=r18['prep18']['google']['pair_min_m'], pair_max_m=r18['prep18']['google']['pair_max_m'], yield_evidence=dict(t1=list(y1), t1b=list(y1b), statement='Apple estimator-ok counts from the frozen a12 / a17 tilt records; Google yields are unmeasured until G2-DX'),
                          caps=dict(per_attempt_bytes=262144, mean_bytes_cap=32768, retry_share=0.10, deadline_s=p4['provider_screen']['timeouts']['deadline_s'], interval_s=p4['provider_screen']['caps']['providers']['google']['interval_s'], max_wait_s=p4['provider_screen']['caps']['max_wait_s']),
                          parity=dict(panoramas=8, max_tiles_per_panorama=32, max_tile_bytes=2097152, max_total_bytes=67108864)))
    prep19.pop('candidate_faces', None)
    r = dict(schema='a19-prep-recipe-v1', revision='a19', written=CO.now(), review=dict(path=str(W / 'reviews/a18/review.md'), sha256=CO.sha(W / 'reviews/a18/review.md')), m6=r18['m6'], d3=r18['d3'], exposure_history=r18['exposure_history'], prep19=prep19,
             statement='CPU integration / planning only (Codex a18 review): no pixel, no request, no GPU / teacher, no exposure or authorization registration')
    CO.save_json(out, r); print(out, CO.sha(out), 'p_floor', floor, y1, y1b)


if __name__ == '__main__': main()
