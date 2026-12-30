#!/usr/bin/env python3
"""Independently check scalar aggregation and render the finite repeat report.

The numerical replay has already checked source kernels and stratum means.
This separate stage reconstructs nesting and reference summaries without
importing the analysis implementation or reopening feature arrays.
"""
from pathlib import Path
from collections import defaultdict, Counter
import hashlib
import json
import math
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_repeat_validation_20261230')
REPO = Path(__file__).resolve().parents[3]


def mean(values):
    return math.fsum(values)/len(values)


def nested(rows, field):
    areas = defaultdict(lambda: defaultdict(list))
    for row in rows:
        areas[row['area_id']][row['ordered_datepair']].append(row[field])
    return {area: mean([mean(v) for v in dates.values()]) for area,dates in areas.items()}


def main():
    started = time.monotonic()
    result_path = ROOT/'analysis/results.json'
    data = json.loads(result_path.read_text())
    replay = json.loads((ROOT/'independent/numerical_check.json').read_text())
    assert replay['status'] == 'pass' and replay['primary_coverage']['primary_rows'] == 60624
    plan = json.loads((ROOT/'analysis/plan.json').read_text())
    strata = {s['stratum_id']:s for s in plan['strata']}
    checked = 0
    def check(actual, expected):
        nonlocal checked
        assert math.isfinite(actual) and math.isfinite(expected)
        assert abs(actual-expected) <= 1e-10*max(abs(actual),abs(expected),1e-30), (actual,expected)
        checked += 1
    fields = ('arm','width','family','metric','representation','unitnorm','collection')
    for agg in data['area_aggregates']:
        rows = []
        for s in data['stratum_summaries']:
            if all(s[k] == agg[k] for k in fields):
                value = s['summary']['quartet_mean']['C'] if s['collection']=='all' else s['summary']['place_equal']['value']
                rows.append({**s,'value':value})
        calculated = nested(rows,'value')
        assert set(calculated) == set(agg['area_means'])
        for area,value in calculated.items(): check(value,agg['area_means'][area])
        check(mean(list(calculated.values())),agg['equal_datepair_then_equal_area_C'])
        for area,value in agg['leave_one_area_out_C'].items():
            check(mean([v for a,v in calculated.items() if a!=area]),value)
    controls = []
    for agg in data['wrong_place_area_aggregates']:
        entries = [x for x in data['wrong_place_controls']
                   if x['status']=='descriptive_generated_reference'
                   and x['family']==agg['family'] and x['metric']==agg['metric']
                   and strata[x['stratum_id']]['arm']==agg['arm']]
        observed,wrong = [],[]
        for index,draw in enumerate(agg['draws']):
            members = [{**strata[e['stratum_id']],**e['draws'][index]} for e in entries]
            o = mean(list(nested(members,'observed_same_mask_place_equal_C').values()))
            w = mean(list(nested(members,'wrong_place_place_equal_C').values()))
            retention = mean(list(nested(members,'retained_fraction').values()))
            check(o,draw['observed_same_mask_equal_datepair_then_area_C'])
            check(w,draw['wrong_place_equal_datepair_then_area_C'])
            check(retention,draw['mean_retained_fraction_equal_datepair_then_area'])
            observed.append(o);wrong.append(w)
        for name,q in [('minimum',0),('q25',.25),('median',.5),('q75',.75),('maximum',1)]:
            check(float(np.quantile(wrong,q)),agg['wrong_place_spread'][name])
        controls.append({'arm':agg['arm'],'metric':agg['metric'],
                         'supported_strata':agg['strata_supported'],'total_strata':agg['strata_total'],
                         'observed_mean':mean(observed),'observed_range':[min(observed),max(observed)],
                         'wrong_mean':mean(wrong),'wrong_range':[min(wrong),max(wrong)]})
    distance_rows = []
    for arm in ('primary_season_matched','other_month'):
        for metric in ('content','K2'):
            members = [{**s,**s['summary']['quartet_mean']} for s in data['stratum_summaries']
                       if s['arm']==arm and s['family']=='dense' and s['metric']==metric
                       and s['representation']=='positioned_mean' and not s['unitnorm'] and s['collection']=='all']
            values = {field:mean(list(nested(members,field).values()))
                      for field in members[0]['summary']['quartet_mean']}
            check(values['C'],values['cross_visit_between_place_distance']-values['same_place_cross_visit_distance'])
            values['same_place_distance_reduction_fraction'] = values['C']/values['cross_visit_between_place_distance']
            distance_rows.append({'arm':arm,'metric':metric,**values})
    graph = data['graph_support']
    assert len({(g['capture_key'],g['width'],g['phase']) for g in graph}) == len(graph)
    by_capture = defaultdict(list)
    for row in graph: by_capture[row['capture_key']].append(row['ring_status'])
    graph_counts = {'four_view_rings':dict(Counter(x['ring_status'] for x in graph)),
                    'face_statuses':dict(Counter(s for x in graph for s in x['face_statuses'])),
                    'captures_with_both_complete_rings':sum(len(v)==2 and all(s=='complete_four_view_ring' for s in v) for v in by_capture.values()),
                    'cross_face_relations':'unmeasured'}
    report = ROOT/'report'
    report.mkdir(exist_ok=True)
    payload = {'distance_rows':distance_rows,'control_display':controls,'graph_support':graph_counts}
    (report/'values.json').write_text(json.dumps(payload,indent=2)+'\n')
    receipt = {'status':'passed','scalar_aggregation_checks':checked,
               'source_results_sha256':hashlib.sha256(result_path.read_bytes()).hexdigest(),
               'checker_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'elapsed_seconds_before_plot':time.monotonic()-started,
               'scope':'All area/date-pair aggregates and leave-area-out values, all aggregate reference draws, and distance displays; source kernels checked separately'}
    (ROOT/'independent/aggregation_check.json').write_text(json.dumps(receipt,indent=2)+'\n')
    fig,axes = plt.subplots(2,2,figsize=(10,6),layout='constrained')
    for ri,arm in enumerate(('primary_season_matched','other_month')):
        for ci,metric in enumerate(('content','K2')):
            ax=axes[ri,ci]
            row=next(x for x in controls if x['arm']==arm and x['metric']==metric)
            for y,prefix,color in [(1,'observed','#176b87'),(0,'wrong','#9b6a46')]:
                lo,hi=row[prefix+'_range'];mid=row[prefix+'_mean']
                ax.plot([lo,hi],[y,y],color=color,lw=7,alpha=.55,solid_capstyle='round')
                ax.plot(mid,y,'o',color=color,ms=7)
            ax.axvline(0,color='#aaa',ls=':',lw=1)
            ax.set_yticks([0,1],['Wrong-place\nreference','Observed\nrepeat'])
            ax.set_ylim(-.5,1.5)
            ax.set_title(('Same-month area' if ri==0 else 'Other-month areas')+' | '+('Content' if ci==0 else 'Positional K2'),loc='left',fontsize=11)
            ax.set_xlabel('Repeat-place contrast C (descriptor-specific units)')
            ax.spines[['top','right']].set_visible(False)
            ax.text(.01,.02,f"Control support: {row['supported_strata']}/{row['total_strata']} date-pair strata",transform=ax.transAxes,fontsize=8)
    fig.suptitle('Place differences recur across visits in the sampled areas',fontsize=15)
    fig.supxlabel('Bars show ranges across 99 constrained assignments, not confidence intervals.\nObserved values use each assignment’s identical retained comparisons; negative references are not a null baseline.',fontsize=9)
    assets=REPO/'v2/assets'
    assets.mkdir(exist_ok=True)
    for extension in ('png','svg'):
        fig.savefig(assets/f'step9_repeat_validation_20261230.{extension}',dpi=180)
    plt.close(fig)
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
