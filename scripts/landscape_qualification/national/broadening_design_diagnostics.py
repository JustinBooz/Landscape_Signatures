"""Metadata checks and explicitly hypothetical precision scenarios for Package A."""
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import json
import math
import resource
import time

import numpy as np
from scipy.stats import t as student_t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/broadening_A_20261230')


def dt(value):
    return datetime.fromisoformat(value.replace('Z', '+00:00'))


def main():
    start = time.monotonic()
    matrix = json.loads((ROOT/'panorama_matrix/matrix.json').read_text())
    caps = {c['key']: c for c in matrix['captures']}
    max_err, short = 0.0, []
    for p in matrix['pairs']:
        a, b = caps[p['a']], caps[p['b']]
        actual = math.hypot(a['E']-b['E'], a['N']-b['N'])
        assert actual <= 10.000001
        max_err = max(max_err, abs(actual-p['distance_m']))
        aa, ab = dt(a['capture_date']['start']), dt(a['capture_date']['end'])
        ba, bb = dt(b['capture_date']['start']), dt(b['capture_date']['end'])
        minimum = max(0.0, (aa-bb).total_seconds()/86400, (ba-ab).total_seconds()/86400)
        maximum = max(abs((aa-bb).total_seconds()), abs((ba-ab).total_seconds()))/86400
        if minimum >= 1 and maximum <= 30:
            short.append({'a':p['a'], 'b':p['b'], 'minimum_gap_days':minimum, 'maximum_gap_days':maximum,
                          'visit_status':'Distinct recorded dates; independent acquisition requires source provenance.'})
    place_diameter_max = 0.0
    three_dates = []
    for p in matrix['places']:
        g = [caps[k] for k in p['capture_keys']]
        for i, a in enumerate(g):
            for b in g[i+1:]:
                diameter = math.hypot(a['E']-b['E'], a['N']-b['N'])
                assert diameter <= 10.000001
                place_diameter_max = max(place_diameter_max,diameter)
        last, count = None, 0
        for c in sorted(g, key=lambda c:dt(c['capture_date']['end'])):
            lo, hi = dt(c['capture_date']['start']), dt(c['capture_date']['end'])
            if last is None or (lo-last).total_seconds() >= 86400:
                count += 1
                last = hi
        if count >= 3:
            three_dates.append(p['place_id'])
    national = [json.loads(l) for l in (ROOT/'national_matrix/candidates.jsonl').read_text().splitlines()]
    joined = {}
    for cell in [500,1000,5000,20000]:
        parent = {}
        def find(x):
            parent.setdefault(x,x)
            if parent[x] != x:
                parent[x] = find(parent[x])
            return parent[x]
        for r in national:
            a = 's:'+r['known_sequence_component']
            b = 'g:'+':'.join(str(math.floor(x/cell)) for x in r['midpoint_EN'])
            parent[find(a)] = find(b)
        sizes = Counter(find('s:'+r['known_sequence_component']) for r in national)
        joined[str(cell)] = {'connected_components':len(sizes), 'pair_counts':sorted(sizes.values(),reverse=True),
                             'meaning':'Known sequence links plus shared grid cell; grid alignment/radius diagnostic, not certified independence.'}
    audit = {'selected_capture_count':len(caps),'selected_pair_count':len(matrix['pairs']),
             'max_independent_distance_error_m':max_err, 'max_complete_link_group_diameter_m':place_diameter_max,
             'certain_1_to_30day_pairs':short, 'places_with_3_date_intervals_separated_by_at_least_1day':three_dates,
             'national_known_sequence_plus_geographic_components':joined,
             'exposure_rule':'No absence-of-listed-exposure is promoted to fresh confirmation; selected and prior scored pools are development/unknown.',
             'short_gap_rule':'Recorded intervals separated by >=1d and no more than30d; samevisit provenance still not guaranteed. Same-day acquisitions require explicit provenance separately.'}
    (ROOT/'metadata_independent_checks.json').write_text(json.dumps(audit,indent=2)+'\n')
    # Standardized Gaussian design sensitivity, NOT estimated power for real family outcomes.
    rng = np.random.default_rng(20261230)
    scenarios = []
    repetitions = 5000
    for G in [5,8,12,24,48]:
        for m in [4,8,16]:
            for rho in [.1,.3,.6]:
                variance = rho + (1-rho)/m
                draws = rng.normal(0, math.sqrt(variance), size=(repetitions,G))
                means = draws.mean(axis=1)
                standard_errors = draws.std(axis=1,ddof=1)/math.sqrt(G)
                critical = float(student_t.ppf(.975,G-1))
                halfwidths = critical*standard_errors
                scenarios.append({'independent_blocks':G,'disjoint_quartet_contrasts_per_block':m,
                                  'within_block_correlation':rho,'panorama_count_if_all_disjoint':4*G*m,
                                  'sd_of_block_mean':math.sqrt(variance),
                                  'analytical_halfwidth_at_population_sd':critical*math.sqrt(variance/G),
                                  'simulated_median_halfwidth':float(np.median(halfwidths)),
                                  'null_coverage':float(np.mean(np.abs(means)<=halfwidths)),
                                  'rejection_by_true_standardized_effect':{str(delta):float(np.mean(np.abs(means+delta)>halfwidths)) for delta in [0,.2,.4]}})
    precision = {'seed':20261230,'repetitions':repetitions,'units':'Standard deviations of an individual contrast; not native feature units or actual effect estimates.',
                 'assumptions':'Independent equal-weight blocks; m disjoint contrasts conditionally independent given Gaussian block effect; total individual variance1; correlation rho. No cross-block geography/campaign overlap.',
                 'primary_output':'Analytical interval half-widths; simulated coverage is a synthetic check. Effect-size rejection rates are hypothetical, not adopted scientific thresholds.',
                 'not_claimed':['No actual independent block availability or sample-size adequacy','No calibrated power for nonlinear family recurrence or incremental prediction','No scientific negligible-effect threshold','No inference from simulated measurements about Swiss landscapes'],
                 'scenarios':scenarios}
    (ROOT/'precision_scenarios.json').write_text(json.dumps(precision,indent=2)+'\n')
    fig, axes = plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    colors = {'google':'#0072B2','apple':'#009E73','mapillary':'#CC79A7','bing':'#E69F00'}
    for provider,color in colors.items():
        values = [c for c in caps.values() if c['provider']==provider]
        axes[0].scatter([c['E']/1000 for c in values],[c['N']/1000 for c in values],s=14,c=color,alpha=.65,label=f'{provider} ({len(values)})')
    axes[0].scatter([r['midpoint_EN'][0]/1000 for r in national],[r['midpoint_EN'][1]/1000 for r in national],s=16,facecolors='none',edgecolors='#333333',linewidths=.6,label='National repeat candidates')
    axes[0].set(xlabel='LV95 easting (km)',ylabel='LV95 northing (km)',title='Retained candidate geography, not national coverage')
    axes[0].set_aspect('equal');axes[0].legend(fontsize=8)
    for rho,color in zip([.1,.3,.6],['#0072B2','#009E73','#D55E00']):
        selected=[r for r in scenarios if r['disjoint_quartet_contrasts_per_block']==8 and r['within_block_correlation']==rho]
        axes[1].plot([r['independent_blocks'] for r in selected],[r['analytical_halfwidth_at_population_sd'] for r in selected],'o-',c=color,label=f'Within-block correlation {rho}')
    axes[1].set(xlabel='Hypothetical independent blocks',ylabel='95% interval half-width (individual-contrast SD)',title='Design scenarios: 8 disjoint quartets per block',xticks=[5,8,12,24,48])
    axes[1].legend(fontsize=8);axes[1].grid(alpha=.2)
    fig.savefig(ROOT/'coverage_precision.png',dpi=170)
    fig.savefig(ROOT/'coverage_precision.svg')
    plt.close(fig)
    cost={'wall_seconds':time.monotonic()-start,'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
          'real_features_or_outcomes_read':False,'new_provider_requests':0,'checks_scope':'Independent metadata distance/diameter/date computations; synthetic precision scenarios only.'}
    (ROOT/'design_diagnostics_receipt.json').write_text(json.dumps(cost,indent=2)+'\n')
    print(json.dumps({'shortgap_1_30d':len(short),'places_3_separated_dates':len(three_dates),'joined_components':{k:v['connected_components'] for k,v in joined.items()},'checks_maxerror_m':max_err,'cost':cost}))


if __name__ == '__main__':
    main()
