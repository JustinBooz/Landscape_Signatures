#!/usr/bin/env python3
"""Independent metadata-only replay of the frozen repeat/control population."""
from pathlib import Path
import hashlib
import json
import math
import time

ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_repeat_validation_20261230')


def main():
    started = time.monotonic()
    path = ROOT/'analysis/plan.json'
    plan = json.loads(path.read_text())
    raw = [json.loads(line) for line in (ROOT/'discovery/candidate_quartets.jsonl').read_text().splitlines()]
    expected = {tuple(sorted((tuple(q['place_a_pair']),tuple(q['place_b_pair']))))
                for q in raw if q['provider'] == 'google' and q['matching_policy'] == 'source_precision'
                and q['band'] == 'primary_100_500m'}
    actual = set()
    draws = retained_count = 0
    for s in plan['strata']:
        pairs = {p['pair_id']: p for p in s['repeat_pairs']}
        places = {p['place_id']: p for p in s['repeat_pairs']}
        for q in s['all_quartets']:
            actual.add(tuple(sorted((pairs[q[k]]['early_key'],pairs[q[k]]['late_key'])
                                    for k in ('pair_a','pair_b'))))
        used = [pairs[k][visit] for k in s['greedy_pair_ids'] for visit in ('early_key','late_key')]
        assert len(used) == len(set(used))
        control = s['control']
        if control['status'] != 'frozen':
            continue
        assert len(control['draws']) == 99
        seen = set()
        for draw in control['draws']:
            sigma = draw['assignment_place_ids']
            assert tuple(sigma) not in seen
            seen.add(tuple(sigma))
            assert set(sigma) == set(control['place_ids'])
            mapping = dict(zip(control['place_ids'],sigma))
            for a,b in mapping.items():
                assert 100 <= math.dist(places[a]['midpoint_EN'],places[b]['midpoint_EN']) <= 500
            expected_mask = set()
            for q in s['greedy_quartets']:
                a,b = q['place_a'],q['place_b']
                aa,bb = mapping[a],mapping[b]
                if (aa not in (a,b) and bb not in (a,b)
                    and 100 <= math.dist(places[aa]['midpoint_EN'],places[bb]['midpoint_EN']) <= 500):
                    expected_mask.add((q['pair_a'],q['pair_b']))
            retained = set(map(tuple,draw['retained_pair_id_pairs']))
            assert retained == expected_mask and len(retained) == draw['retained_count']
            draws += 1
            retained_count += len(retained)
    assert actual == expected
    result = {'status':'passed','plan_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
              'checker_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'all_quartets_exact_to_independently_checked_census':len(actual),
              'constrained_assignments_checked':draws,'retained_control_quartet_masks_checked':retained_count,
              'elapsed_seconds':time.monotonic()-started,'new_feature_outcomes_read':False}
    (ROOT/'population/analysis_plan_independent_check.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
