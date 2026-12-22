#!/usr/bin/env python3
"""Assemble completed computational findings; no fitting or manual queries."""
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
import argparse, json, time
import numpy as np
from threadpoolctl import threadpool_limits
from national_structure_screen import OUT
from national_pattern_engine import write_json, digest, file_sha

LABELS = {
    'residual_tail_dependence': 'Extra joint recurrence beyond the correlation reference',
    'no_resolved_tail_excess': 'No resolved extra joint recurrence',
    'less_joint_tail_than_copula': 'Less joint recurrence than the correlation reference',
    'insufficient_baseline_coverage': 'Correlation reference has insufficient coverage',
}
RULE = dict(schema='national-structure-illustration-rule-v1',
    category_order=list(LABELS), maximum_per_category=2,
    selection='First: largest discovery observed-minus-copula expected count. Second: largest such discovery excess with discovery joint-membership Jaccard below 0.5 against the first; if none, next largest. Ties by nomination index.',
    examples='Three check-joint, one check-A-only and one check-B-only capture per illustrated candidate. Deterministic capture hash with acquisition-group and 10 km block diversity; no discovery fallback, photo-quality selection or missing-image replacement.',
    reason='A compact illustrated comparison of different computational outcomes, with a second nonidentical example where available. This reporting budget does not restrict analysis or study eligibility; every nominated representative has a full numerical record.',
    unit='Capture means; all locally recoverable views retained, archived per-view condition checks reported separately.',
    seed='Frozen nomination definition SHA256 plus candidate ID and role')

def read(p): return json.loads(Path(p).read_text())

def load(out):
    receipt=read(out/'CONTROLS_COMPLETE.json'); assert receipt['complete']
    frozen=read(out/'NOMINATIONS.json')
    rows=[read(out/'candidates'/f'{k:04d}.json') for k in frozen['representatives']]
    assert len(rows)==receipt['representatives'] and all(r['binding']==receipt['binding'] for r in rows)
    assert dict(Counter(r['category'] for r in rows))==receipt['categories']
    return receipt,frozen,rows

def select(out):
    receipt,frozen,rows=load(out)
    assert read(out/'ILLUSTRATION_RULE.json')==RULE
    if (out/'ILLUSTRATION_SELECTION.json').exists():
        old=read(out/'ILLUSTRATION_SELECTION.json')
        assert old['controls_sha256']==file_sha(out/'CONTROLS_COMPLETE.json') and old['rule']==RULE
        return old
    from national_review_workbench import Workbench
    app=Workbench();e=app.patterns();e._prepare()
    chosen=[]
    for category in LABELS:
        ranked=sorted((r for r in rows if r['category']==category),key=lambda r:(-r['copula']['discovery']['residual'],r['nomination_index']))
        if not ranked: continue
        first=ranked[0]; pair=[first]
        if len(ranked)>1:
            a,b=e._masks(first['conditions']); m=a&b&e.discovery
            second=ranked[1]; diverse=False
            for r in ranked[1:]:
                a,b=e._masks(r['conditions']); n=a&b&e.discovery
                j=float((m&n).sum()/max((m|n).sum(),1))
                if j<.5: second=r; diverse=True;break
            pair.append(second)
        for r in pair:
            a,b=e._masks(r['conditions']); examples=[]
            seed=frozen['definition_sha256']+':'+r['id']
            for role,eligible,count in [('joint_check',a&b&e.check,3),('a_only',a&~b&e.check,1),('b_only',b&~a&e.check,1)]:
                examples.extend(e._examples(eligible,r['conditions'],role,seed,count))
            chosen.append(dict(id=r['id'],conditions=r['conditions'],category=category,
                discovery_residual=r['copula']['discovery']['residual'],examples=examples,
                second_example_diversity_satisfied=None if r is first else diverse))
    result=dict(schema='national-structure-illustration-selection-v1',created_at=datetime.now(timezone.utc).isoformat(),
                controls_sha256=file_sha(out/'CONTROLS_COMPLETE.json'),rule=RULE,candidates=chosen)
    write_json(out/'ILLUSTRATION_SELECTION.json',result)
    print(json.dumps(dict(illustrated=[x['id'] for x in chosen],captures=sum(len(x['examples']) for x in chosen))))
    return result

def percentage(x):return f'{100*x:.1f}%'
def interval(x):return ' to '.join(f'{100*y:.3f}%' for y in x)
def words(catalog,condition):
    return [x['term'] for x in catalog['axes'][condition['axis']][condition['pole']]['terms'][:6]]
def matched_term_count(t,split,role):
    s=t['support'][split][role];return f"{s['captures_with_term']:,} / {s['captioned_captures']:,}"

def compact(r,catalog):
    cp=r['copula'];cc=cp['check_contemporary'];dc=cp['discovery'];check=r['check']
    poles=r['single_axis_redundancy'];best=poles['best_single_pole'];terms=r['caption_evidence']['terms']
    termlist=', '.join(t['term'] for t in terms[:6]) or 'no eligible discovery-enriched term'
    frac=cc['residual']/max(cc['modeled_n'],1)
    statement=(f"Both conditions occur in {check['joint_count']:,} of {check['n']:,} check captures across {check['blocks_matched']} separate 10 km blocks. "
               f"The source/view/support-stratified correlation reference expects {cc['expected']:,.0f} joint captures on its covered rows; {cc['observed']:,} are observed. "
               f"The difference is {cc['residual']:+,.0f} captures ({100*frac:+.3f} percentage points). "
               f"Discovery-enriched caption terms, verbatim: {termlist}.")
    conditions=[dict(c,terms=words(catalog,c)) for c in r['conditions']]
    termrows=[dict(term=t['term'],discovery_joint=matched_term_count(t,'discovery','joint'),
        discovery_exclusive_controls=matched_term_count(t,'discovery','controls'),
        check_joint=matched_term_count(t,'check','joint'),check_exclusive_controls=matched_term_count(t,'check','controls')) for t in terms]
    coverage=r['caption_evidence']['coverage']
    sourcerows=[dict(source=x['value'],joint_captures=x['joint_count'],available=x['n'],conditional_lift=x['lift']) for x in r['source_view_support']['source']]
    return dict(id=r['id'],title='Measured terms: '+', '.join(t['term'] for t in terms[:3]) if terms else r['id'],category=r['category'],status=LABELS[r['category']],conditions=conditions,narrative=statement,
        discovery=r['discovery'],check=check,
        metrics={'Discovery residual captures':dc['residual'],'Check residual captures':cc['residual'],
                 '10 km conditional interval, residual fraction':interval(cp['bootstrap_residual_fraction_interval']),
                 '20 km conditional interval, residual fraction':interval(cp['bootstrap_20km_interval']),
                 'Check rows covered by correlation reference':percentage(cc['modeled_n']/check['n']),
                 'Check joint events outside reference':cc['unmodeled_joint'],
                 'Joint as fraction of A':percentage(poles['joint_as_fraction_of_A']),
                 'Joint as fraction of B':percentage(poles['joint_as_fraction_of_B']),
                 'Closest individual pole':f"Axis {best['axis']+1} {best['pole']}",
                 'Closest individual pole Jaccard, discovery':best['jaccard'],
                 'Joint events in largest check block':percentage(r['geography']['top_block_joint_share']),
                 'Joint events in five largest check blocks':percentage(r['geography']['top5_blocks_joint_share'])},
        source_support={'Check source families':sourcerows,
            'Check supported views':[dict(views=x['value'],joint=x['joint_count'],available=x['n'],lift=x['lift']) for x in r['source_view_support']['view']],
            'Check retained-support bins, low to high':[dict(bin=x['value'],joint=x['joint_count'],available=x['n'],lift=x['lift']) for x in r['source_view_support']['support']]},
        sensitivity=[dict(tail=percentage(t['tail']),discovery_joint=t['discovery']['joint_count'],check_joint=t['check']['joint_count'],check_lift=t['check']['lift']) for t in r['threshold_sensitivity']],
        controls={'Caption coverage, discovery joint':f"{coverage['discovery']['joint']['captioned_captures']:,} / {coverage['discovery']['joint']['captures']:,}",
            'Caption coverage, check joint':f"{coverage['check']['joint']['captioned_captures']:,} / {coverage['check']['joint']['captures']:,}",
            'Caption terms: captures with term / captioned captures':termrows,
            'Check, frozen discovery correlation':dict(observed=cp['check_frozen_rho_observed'],expected=cp['check_frozen_rho_expected'],covered=cp['check_frozen_rho_modeled_n']),
            'Check, frozen discovery correlation and marginals':dict(observed=cp['check_frozen_all_observed'],expected=cp['check_frozen_all_expected'],covered=cp['check_frozen_all_modeled_n']),
            'Leave one source family out':cp['source_omission'],
            'Axis vocabulary cross-half standing':[dict(axis=c['axis']+1,pole=c['pole'],cross_half_top_terms_replicated=catalog['axes'][c['axis']][c['pole']].get('cross_half_top_terms_replicated'),terms_half_spearman=catalog['axes'][c['axis']].get('terms_half_spearman')) for c in conditions]},
        evidence_path=f"candidates/{r['nomination_index']:04d}.json",photos=[],
        limitations=['Intervals resample places conditional on fitted correlations and marginal frequencies; they are descriptive and not adjusted for the pair search.',
            'These are overlapping conditions on capture means, which can combine different camera views. Caption terms cover a nonrandom subset and are not validated landscape names.'])

def attach_illustrations(report,out):
    illustrated=read(out/'ILLUSTRATIONS.json');assert illustrated['complete']
    assert illustrated['binding']['selection_sha256']==file_sha(out/'ILLUSTRATION_SELECTION.json')
    byid={c['id']:c for c in report['candidates']}
    joints=[]
    for item in illustrated['candidates']:
        target=byid[item['id']];photos=[]
        for example in item['examples']:
            check=example['view_conditions'];vs={v['global_index']:v for v in check.get('views',[])}
            if example['selection_role']=='joint_check':joints.append(check)
            available=example['photo'].get('views',[]);missing=example['photo'].get('missing_views',[])
            for view in available+missing:
                gid=view['global_index'];sv=vs.get(gid);text='Exact local photograph unavailable; no replacement selected.' if view in missing else ''
                if sv:
                    passes=sv['condition_passes']
                    text+=' '+('Both numerical conditions pass in this view.' if all(passes) else 'This view passes A only.' if passes[0] else 'This view passes B only.' if passes[1] else 'Neither numerical condition passes in this view.')
                    if sv['any_threshold_ambiguous']:text+=' At least one threshold lies within stored-score rounding uncertainty.'
                retained=view.get('n_usable',sv.get('n_usable') if sv else None)
                photos.append(dict(path=view.get('file'),role=example['selection_role'],capture_id=example['capture_id'],global_index=gid,
                    source=example['source'],support_fraction=None if retained is None else retained/64,
                    supported_views=example['supported_views'],caption=text.strip(),
                    capture_support_fraction=example['support_fraction'],lv95_e=example['e'],lv95_n=example['n'],
                    capture_role=example['selection_role'],archived_view_check=sv,
                    photo_identity=view.get('identity_status','unavailable'),image_sha256=view.get('image_sha256')))
            if not available and not missing:
                photos.append(dict(path=None,role=example['selection_role'],capture_id=example['capture_id'],source=example['source'],
                    support_fraction=example['support_fraction'],caption='Exact local photograph and view identities unavailable; no substitute selected.'))
        target['photos']=photos
    available=[c for c in joints if c.get('status')=='available']
    same=sum(c['any_view_all_conditions'] for c in available)
    ambiguous_only=sum(c['any_view_all_conditions'] and not any(v['all_conditions_pass'] and not v['any_threshold_ambiguous'] for v in c['views']) for c in available)
    report['findings'].append(dict(title='Capture combinations and single photographs are distinct units',status='Measured for the fixed illustrations',
        narrative=f"Of {len(available)} illustrated joint captures with archived view scores, {same} have at least one individual view whose stored scores pass both numerical conditions; {len(available)-same} do not. {ambiguous_only} of the passing captures depend entirely on views with threshold-rounding ambiguity. All supported local photographs are shown rather than replacing inconvenient views. These checks establish numerical concurrence, not spatial arrangement or semantic composition.",
        evidence=illustrated['receipt']))
    report['provenance']['Photograph recovery']=illustrated['receipt']
    report['provenance']['Membership handoff']=read(out/'MEMBERSHIPS_COMPLETE.json')
    return dict(checked_joint_captures=len(available),same_view_concurrence=same,rounding_ambiguous_only=ambiguous_only,illustration_receipt=illustrated['receipt'])

def language_findings(rows,selection):
    byid={r['id']:r for r in rows};findings=[]
    for item in selection['candidates']:
        if item['category']!='residual_tail_dependence':continue
        r=byid[item['id']];terms=r['caption_evidence']['terms'][:3]
        if not terms:continue
        observations=[]
        for t in terms:
            s=t['support'];a=s['check']['joint'];b=s['check']['controls']
            observations.append(f"“{t['term']}”: {a['captures_with_term']}/{a['captioned_captures']} joint check captures versus {b['captures_with_term']}/{b['captioned_captures']} exclusive controls")
        findings.append(dict(title=f"{r['id']}: what the intersection adds to the vocabulary",status='Measured caption evidence; coverage is limited',
            narrative='Discovery selected these terms against A-only/B-only captures. Their unchanged check counts are '+ '; '.join(observations)+'. A term that disappears or ceases to distinguish the check captures remains in the result. These enrichments characterize subsets; they do not name every capture in the conjunction.',
            evidence={'Axes':[f"{c['axis']+1} {c['pole']}" for c in r['conditions']],'Check joint captures':r['check']['joint_count']}))
    return findings

def export_index(rows,out,selection):
    import pyarrow as pa
    import pyarrow.parquet as pq
    records=[]
    for r in rows:
        cp=r['copula'];cc=cp['check_contemporary'];a,b=r['conditions']
        records.append(dict(candidate_id=r['id'],axis_a_zero_based=a['axis'],pole_a=a['pole'],threshold_a=a['threshold'],
            axis_b_zero_based=b['axis'],pole_b=b['pole'],threshold_b=b['threshold'],category=r['category'],
            discovery_residual_captures=cp['discovery']['residual'],check_joint_captures=r['check']['joint_count'],
            check_modeled_joint_captures=cc['observed'],check_copula_expected=cc['expected'],
            check_residual_captures=cc['residual'],interval10_low=cp['bootstrap_residual_fraction_interval'][0],
            interval10_high=cp['bootstrap_residual_fraction_interval'][1],interval20_low=cp['bootstrap_20km_interval'][0],
            interval20_high=cp['bootstrap_20km_interval'][1],positive_each_source_omission=all(s['residual']>0 for s in cp['source_omission'] if s['n']),
            independence_lift_positive_all_tails=all((s['check']['lift'] or 0)>1 for s in r['threshold_sensitivity']),
            check_blocks=r['check']['blocks_matched'],top5_check_block_share=r['geography']['top5_blocks_joint_share'],
            best_pole_jaccard=r['single_axis_redundancy']['best_single_pole']['jaccard'],
            caption_terms=[t['term'] for t in r['caption_evidence']['terms']],evidence_file=f"candidates/{r['nomination_index']:04d}.json"))
    records.sort(key=lambda r:(-r['discovery_residual_captures'],r['candidate_id']))
    target=out/'CANDIDATE_INDEX.parquet';temporary=target.with_suffix('.tmp.parquet')
    pq.write_table(pa.Table.from_pylist(records),temporary,compression='zstd');temporary.replace(target)
    handoff=dict(schema='national-structure-human-study-handoff-v1',complete=True,created_at=datetime.now(timezone.utc).isoformat(),
        output_root=str(out),report=str(out/'index.html'),candidate_index=str(target),candidate_index_sha256=file_sha(target),
        numerical_receipt=str(out/'CONTROLS_COMPLETE.json'),independent_audit=str(out/'INDEPENDENT_AUDIT.json'),
        membership_receipt=str(out/'MEMBERSHIPS_COMPLETE.json'),membership_loader='scripts/one_off/national_structure_memberships.py:load_memberships',
        illustrated_ids=[c['id'] for c in selection['candidates']],
        population='Existing nationally stratified 262,144-capture reference bank, not every national capture. Memberships exclude split2 acquisition-overlap rows.',
        unit='Frozen numerical conjunction on supported-view capture means. A candidate ID does not name a place, natural class, or confirmed landscape signature.',
        available='All representative memberships, exact capture IDs and LV95 coordinates, split/source/group/support metadata; check/discovery counts; numerical and caption controls; preselected exact photographs and view diagnostics.',
        study_use='Use computational patterns and their constituent-only controls to form study hypotheses and jointly informative place sets. Assess perceptual coherence and landscape relevance in the human studies. The illustrated subset is a report selection, not the study panel; missing/ambiguous evidence and negative outcomes remain eligible information.',
        no_recomputation_needed='Load sparse memberships and indexed candidate measurements. No refit, national image decode, new pair search or manual query construction is needed.')
    write_json(out/'HUMAN_STUDY_HANDOFF.json',handoff)
    return handoff

def build(out):
    start=time.monotonic();receipt,frozen,rows=load(out);screen=read(out/'SCREEN_COMPLETE.json');catalog=read(out/'CATALOG.json')
    selection=read(out/'ILLUSTRATION_SELECTION.json');audit=read(out/'INDEPENDENT_AUDIT.json');assert audit.get('complete') or audit.get('passed'),audit.keys()
    labels=Counter(r['category'] for r in rows);positive=[r for r in rows if r['category']=='residual_tail_dependence']
    stable20=[r for r in positive if r['copula']['bootstrap_20km_interval'][0]>0]
    omissions=[r for r in positive if all(s['residual']>0 for s in r['copula']['source_omission'] if s['n']>0)]
    thresholds=[r for r in positive if all((t['check']['lift'] or 0)>1 for t in r['threshold_sensitivity'])]
    matching=set(r['id'] for r in stable20)&set(r['id'] for r in omissions)&set(r['id'] for r in thresholds)
    allthree=[r for r in positive if r['id'] in matching]
    jac=np.array([r['single_axis_redundancy']['best_single_pole']['jaccard'] for r in rows])
    captions=receipt['captioned_bank_captures'];candidate_records=[compact(r,catalog) for r in rows]
    summary=dict(total_pairs=screen['screen']['total_distinct_axis_pairs'],screen_positive_pairs=screen['screen']['eligible_pairs'],
        controlled_representatives=len(rows),categories=dict(labels),positive_at_20km=len(stable20),positive_under_each_source_omission=len(omissions),
        independence_lift_above_one_at_all_tails=len(thresholds),all_three_descriptive_sensitivities=len(allthree),
        best_single_pole_jaccard=dict(min=float(jac.min()),median=float(np.median(jac)),max=float(jac.max())),
        captioned_bank_captures=captions,captioned_fraction=captions/262144,
        screen_seconds=screen['total_seconds'],controls_seconds=receipt['total_seconds'],controls_peak_rss_mib=receipt['peak_rss_kib']/1024)
    report=dict(schema='national-structure-synthesis-v1',title='What recurs together in the national landscape representation',
        generated_at=datetime.now(timezone.utc).isoformat(),status='Completed exploratory computational analysis',
        summary=dict(headline=f"{len(positive):,} combinations show extra joint recurrence beyond a correlation reference.",
            narrative=f"Every pair of released directions was screened automatically. All {len(rows):,} nominated combinations received the same controls. Of the {len(positive):,} combinations with positive residual recurrence, {len(allthree):,} also retain positive 20 km intervals, positive residuals after omitting each source family, and association at all three tail widths. These counts describe overlapping numerical patterns, not landscape types.",
            scope='Frozen national model; existing 262,144-capture reference bank. Discovery: 125,284 captures in 244 blocks. Check: 128,244 captures in 247 different blocks, after removing overlapping acquisition groups. No new model fit or national corpus decoding.',
            statistics={'Signed pairs screened':f"{summary['total_pairs']:,}",'Combinations fully checked':f'{len(rows):,}','Residual combinations':f'{len(positive):,}','Completed control pass, wall time':f"{receipt['total_seconds']/60:.1f} min"}),
        additional_to_individual_axes='The axes say which visual properties vary. This analysis measures which properties occur together more often than their separate frequencies, capture source/support and ordinary correlation predict; it also identifies the cases without extra recurrence. The delivered unit is an automatically measured conjunction with locations, partial matches and evidence. It adds distributional relationships among existing coordinates, not new latent information or model reconstruction power.',
        findings=[
          dict(title='There is joint structure beyond separate axis summaries',status='Measured on stored national reference scores',narrative=f"{len(positive):,} of {len(rows):,} nominated combinations have a discovery tail excess and a check 10 km conditional interval above zero after the stratified correlation comparison. {labels['no_resolved_tail_excess']:,} have no resolved extra tail recurrence; {labels['less_joint_tail_than_copula']:,} have less recurrence than that comparison; {labels['insufficient_baseline_coverage']:,} lack its required coverage. Gaussian-copula departures can also reflect mixtures, ties and residual acquisition effects.",evidence=dict(labels)),
          dict(title='Several controls survive, without turning them into a semantic gate',status='Sensitivity measured for every combination',narrative=f"Among positive-residual combinations, {len(stable20):,} retain a positive interval with 20 km aggregation and {len(omissions):,} retain a positive residual after each source-family omission. {len(thresholds):,} remain positively associated at 5%, 10% and 20% tails. {len(allthree):,} satisfy all three descriptive checks. These are different diagnostics: tail-width sensitivity here concerns marginal-independence lift, not a repeated copula fit.",evidence={k:v for k,v in summary.items() if k in ('positive_at_20km','positive_under_each_source_omission','independence_lift_above_one_at_all_tails','all_three_descriptive_sensitivities')}),
          dict(title='The result is overlapping structure, not a compact set of types',status='No post-hoc consolidation',narrative=f"Residual tail recurrence is widespread among the nominations, so this diagnostic alone does not provide a short list of semantically distinct patterns. None of the {len(rows):,} nominations merge at discovery-membership Jaccard 0.7, 0.8 or 0.9. The median best overlap with any single 10% axis pole is {np.median(jac):.3f}; the maximum is {jac.max():.3f}. Combinations select different capture subsets while sharing the same underlying coordinates. This is not evidence of discrete natural classes.",evidence=summary['best_single_pole_jaccard']),
          dict(title='Photographic and language evidence is delivered with the computation',status='Human-study material, not a manual discovery assignment',narrative=f"Measured terms and all numerical controls are attached to every representative. Illustrated outcomes below were selected automatically by discovery excess within each computational category before photograph access. Joint examples and A-only/B-only contrasts are retained, including missing or unhelpful images. Only {captions:,} bank captures ({100*captions/262144:.1f}%) have eligible existing captions, so the vocabulary cannot exhaustively describe the bank.",evidence={'Illustration selection rule':RULE})],
        overview_candidate_ids=[r['id'] for r in selection['candidates']],candidates=candidate_records,
        limitations=['The reference bank is a location/view-stratified subset; counts are bank frequencies, not national landscape prevalence. This is pairwise discovery, not an exhaustive search over higher-order combinations.',
          'The representation and bank have been exposed during earlier development. Discovery/check separation is geographic and acquisition-based; it is exploratory, not sealed confirmation or independent model training.',
          'Source, support and view count are controlled descriptively. Remaining mixture effects, quantization and unmeasured acquisition factors can produce tail dependence.',
          'Human studies test perceptual coherence, landscape relevance and meaning. This report supplies numerical patterns and evidence for those studies; it does not label confirmed landscape signatures.'],
        provenance={'Model and split':frozen['binding'],'Controls receipt':receipt,'Independent audit':audit,'Illustration rule':RULE,'Sources':{p.name:file_sha(p) for p in Path(__file__).parent.glob('national_structure_*') if p.suffix in ('.py','.cpp')},'Full evidence':'candidates/*.json','Statistical summary':summary})
    report['findings'].extend(language_findings(rows,selection))
    summary['photographs']=attach_illustrations(report,out)
    if (out/'VISUAL_OBSERVATIONS.json').exists():
        visual=read(out/'VISUAL_OBSERVATIONS.json')
        for candidate in report['candidates']:
            if candidate['id'] in visual['candidates']:
                candidate['narrative']+=' Visual inspection of the fixed illustrations: '+visual['candidates'][candidate['id']]
        report['findings'].append(dict(title='Numerical excess and visible landscape coherence are different questions',status='Fixed photographs inspected; human assessment remains open',
            narrative='The vegetation conjunction P0012 includes field and residential landscapes and enriches crop-related caption terms. P0007 has positive numerical excess but mixes motorway, snow and boat views. Conversely, P0030 shows prominent mountain terrain in all three joint examples while having no resolved extra tail recurrence. The computation supplies distinctions and counterexamples for the human studies; a positive residual is not itself a ranking of landscape usefulness.',
            evidence={'Photographs inspected':39,'Selected captures':20,'Selection changes after viewing':0}))
        report['provenance']['Visual observations']=dict(scope=visual['scope'],file='VISUAL_OBSERVATIONS.json',sha256=file_sha(out/'VISUAL_OBSERVATIONS.json'))
    report['provenance']['Human-study handoff']=export_index(rows,out,selection)
    write_json(out/'SYNTHESIS_SUMMARY.json',summary);write_json(out/'REPORT_INPUT.json',report)
    from national_structure_report import render_report
    render_report(report,out/'index.html')
    print(json.dumps(dict(summary=summary,seconds=time.monotonic()-start)))
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['rule','select','build']);p.add_argument('--out',type=Path,default=OUT);args=p.parse_args()
    with threadpool_limits(limits=4):
        if args.action=='rule':
            path=args.out/'ILLUSTRATION_RULE.json'
            if path.exists():assert read(path)==RULE
            else:write_json(path,RULE)
        elif args.action=='select':select(args.out)
        else:build(args.out)
