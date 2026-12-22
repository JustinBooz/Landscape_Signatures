#!/usr/bin/env python3
"""Completed whole-population findings, exact-image illustrations and study handoff."""
from pathlib import Path
from datetime import datetime,timezone
from collections import Counter
import argparse,html,json,time
import numpy as np
import pandas as pd
import national_image_structure_20261014 as core
from national_image_structure_memberships import member_rows
from national_pattern_engine import splitmix
from national_structure_report import CSS,JS,_evidence,_photos,_condition_cards

JS = r"""
(() => {
  const search = document.getElementById('candidate-search');
  const status = document.getElementById('candidate-status');
  const rows = [...document.querySelectorAll('tr[data-candidate-index]')];
  let page = 0;
  if (search && status) {
    const count = document.getElementById('candidate-count');
    const controls = document.createElement('div');
    controls.className = 'filterbar';
    const prev = document.createElement('button'), next = document.createElement('button');
    prev.textContent = 'Previous 50'; next.textContent = 'Next 50';
    controls.append(prev, next); count.after(controls);
    function render() {
      const query = search.value.trim().toLowerCase();
      const matches = rows.filter(r => (!query || r.dataset.search.includes(query)) && (!status.value || r.dataset.status === status.value));
      page = Math.min(page, Math.max(0, Math.ceil(matches.length / 50) - 1));
      rows.forEach(r => r.hidden = true);
      matches.slice(page * 50, (page + 1) * 50).forEach(r => r.hidden = false);
      count.textContent = `${matches.length.toLocaleString()} of ${rows.length.toLocaleString()} combinations match. Showing ${matches.length ? page * 50 + 1 : 0}–${Math.min((page + 1) * 50, matches.length)}. Search covers the entire inventory; pagination is display only.`;
      prev.disabled = page === 0; next.disabled = (page + 1) * 50 >= matches.length;
      document.getElementById('no-filter-matches').hidden = matches.length > 0;
    }
    search.addEventListener('input', () => {page = 0; render();});
    status.addEventListener('change', () => {page = 0; render();});
    document.getElementById('reset-filter').addEventListener('click', () => {search.value = ''; status.value = ''; page = 0; render();});
    prev.addEventListener('click', () => {page--; render();});
    next.addEventListener('click', () => {page++; render();});
    render();
  }
  document.querySelectorAll('.photo img').forEach(img => {
    const failed = () => {const stage = img.closest('.photo-stage'); stage.querySelector('a').hidden = true; stage.querySelector('.missing').hidden = false;};
    img.addEventListener('error', failed); if (img.complete && !img.naturalWidth) failed();
  });
})();
"""

CATEGORIES={'residual_tail_dependence':'Extra recurrence beyond the correlation reference','no_resolved_tail_excess':'No resolved extra recurrence','less_joint_tail_than_copula':'Less recurrence than the correlation reference','insufficient_baseline_coverage':'Insufficient reference coverage','interval_not_available':'Interval not available'}
RULE=dict(schema='full-image-illustration-rule-v1',selection='For each computational outcome, illustrate the newly nominated pair absent from prior bank nominations with largest absolute full-population residual count; ties by candidate ID. Add the largest-residual prior pair as a comparator if distinct. No photograph or name enters selection.',examples='Three joint images, one A-only and one B-only. Hash order on exact global image IDs; prefer distinct captures, known acquisition groups and10km blocks within each role. Every example is one explicitly identified image, not a capture mean. No photographic replacement.',maximum_per_category=1,scope='Reporting budget only: every candidate, every pair count and any pair membership remains available to the study workflow.',seed=2026101421)

def esc(x):return html.escape(str(x),quote=True)
def write(p,s):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s)
def conditions(r,catalog):
    assert catalog['provenance']['model']==core.MODEL and len(catalog['axes'])==core.D
    return [dict(axis=a,axis_number=a+1,pole=p,threshold=t,terms=[v['term'] for v in catalog['axes'][a][p]['terms'][:6]]) for a,p,t in zip(r['axes'],r['poles'],r['thresholds'])]
def select(out):
    assert core.read(out/'ILLUSTRATION_RULE.json')==RULE
    if (out/'ILLUSTRATION_SELECTION.json').exists():return core.read(out/'ILLUSTRATION_SELECTION.json')
    assert core.read(out/'CONTROLS_COMPLETE.json')['complete'];table=pd.read_parquet(out/'CANDIDATE_INDEX.parquet');chosen=[]
    for cat in CATEGORIES:
        pool=table[(table.category==cat)&table.new_nomination&~table.prior_pair].copy()
        if len(pool):
            pool['order']=pool.residual.abs();chosen.append(pool.sort_values(['order','id'],ascending=[False,True]).iloc[0].id)
    prior=table[table.prior_pair].copy()
    if len(prior):
        prior['order']=prior.residual.abs();cid=prior.sort_values(['order','id'],ascending=[False,True]).iloc[0].id
        if cid not in chosen:chosen.append(cid)
    m=pd.read_parquet(out/'metadata.parquet');catalog=core.read(Path.home()/'.cache/landscape-signatures/national-structure-20261013/CATALOG.json');results=[]
    for cid in chosen:
        r=core.read(out/'candidates'/f'{cid}.json');ex=[]
        for role,wanted in [('joint',3),('a_only',1),('b_only',1)]:
            rows=member_rows(r['features'],out=out,role=role);ids=m.global_index.to_numpy()[rows];order=np.argsort(splitmix(ids.astype(np.uint64)^np.uint64(RULE['seed'])),kind='stable')
            caps=set();groups=set();blocks=set();selected=[]
            for relax in (False,True):
                for k in order:
                    i=int(rows[k]);v=m.iloc[i]
                    if i in selected or int(v.capture_id) in caps or int(v.group_id) in groups:continue
                    if not relax and int(v.block) in blocks:continue
                    selected.append(i);caps.add(int(v.capture_id));groups.add(int(v.group_id));blocks.add(int(v.block))
                    if len(selected)>=wanted:break
                if len(selected)>=wanted:break
            for i in selected:
                v=m.iloc[i];ex.append(dict(capture_id=int(v.capture_id),global_index=int(v.global_index),selection_role=role,source=core.FAMILIES[int(v.source_code)],source_code=int(v.source_code),e=float(v.capture_e),n=float(v.capture_n),supported_views=int(v.n_views_capture),support_fraction=float(v.n_usable/64),group_id=int(v.group_id),block=int(v.block),membership_row=i))
        results.append(dict(id=cid,category=r['category'],conditions=conditions(r,catalog),examples=ex))
    result=dict(schema='national-structure-illustration-selection-v1',controls_sha256=core.file_sha(out/'CONTROLS_COMPLETE.json'),rule=RULE,candidates=results)
    core.write_json(out/'ILLUSTRATION_SELECTION.json',result);return result

def photo_map(out):
    if not (out/'ILLUSTRATIONS.json').exists():return {}
    result={}
    for c in core.read(out/'ILLUSTRATIONS.json')['candidates']:
        photos=[]
        for e in c['examples']:
            gid=e['global_index'];views=e['photo'].get('views',[])+e['photo'].get('missing_views',[])
            view=next((v for v in views if v['global_index']==gid),{})
            score=next((v for v in e['view_conditions'].get('views',[]) if v['global_index']==gid),{})
            role={'joint':'same_image_joint','a_only':'image_A_only','b_only':'image_B_only'}[e['selection_role']]
            caption={'joint':'Both conditions pass in this exact photograph.','a_only':'Only condition A passes in this exact photograph.','b_only':'Only condition B passes in this exact photograph.'}[e['selection_role']]
            if score:
                expected={'joint':[True,True],'a_only':[True,False],'b_only':[False,True]}[e['selection_role']]
                assert score['condition_passes']==expected, 'Archived photograph scores contradict selected exact membership'
            else:caption='Selected by the whole-image index; the independent archived-score check is unavailable.'
            if score.get('any_threshold_ambiguous'):caption+=' At least one threshold lies within stored-score rounding uncertainty.'
            photos.append(dict(path=view.get('file'),role=role,capture_id=e['capture_id'],global_index=gid,source=e['source'],support_fraction=e['support_fraction'],caption=caption,lv95_e=e['e'],lv95_n=e['n'],photo_identity=view.get('identity_status','unavailable'),score_check=score))
        result[c['id']]=photos
    return result

def narrative(r):
    t=r['tails'][1];new=('Newly nominated from the full image population; this axis/pole pair was absent from the reference-bank nominations.' if r['new_nomination'] and not r['prior_pair'] else 'This axis/pole pair was present in the earlier bank inventory. Thresholds are now recomputed on individual photographs, so this is not an identical-membership replication.' if r['prior_pair'] else '')
    return (f"Both conditions occur in {t['joint']:,} individual photographs, representing {r['unique_captures']:,} captures and {r['unique_acquisition_groups']:,} acquisition groups across {r['blocks_with_matches']} separate 10 km blocks. "
            f"Within the covered source/support strata, the correlation reference expects {t['copula_expected']:,.0f} joint events; {t['copula_observed']:,.0f} are observed. "
            f"The difference is {t['residual']:+,.0f} photographs. {new}")

def composition(r,meta):
    strata=r['tails'][1]['strata'];joint=r['tails'][1]['joint'];rows=[]
    for fi,name in enumerate(meta['family_names']):
        sub=[s for s in strata if meta['strata_raw_values'][s['stratum']]//4==fi]
        n=sum(s['n'] for s in sub);observed=sum(s['joint'] for s in sub)
        rows.append(f'<tr><td>{esc(name)}</td><td>{observed:,}</td><td>{100*observed/max(joint,1):.1f}%</td><td>{100*observed/max(n,1):.2f}%</td></tr>')
    return '<h3>Where the matches come from</h3><div class="table-wrap"><table><thead><tr><th>Source</th><th>Matching images</th><th>Share of matches</th><th>Within-source frequency</th></tr></thead><tbody>'+''.join(rows)+'</tbody></table></div>'+f'<p class="small">Largest single acquisition group: {r["largest_group_views"]:,} images ({100*r["largest_group_fraction"]:.2f}% of matches). Frequencies describe the photographed corpus, not land-area prevalence.</p>'

def geography(counts,totals,blocks):
    rates=np.divide(counts,totals,out=np.zeros(len(counts),float),where=totals>0);maximum=float(rates.max());lo=blocks.min(axis=0);hi=blocks.max(axis=0);size=12;rects=[]
    for b,n,den,rate in zip(blocks,counts,totals,rates):
        x=int(b[0]-lo[0])*size;y=int(hi[1]-b[1])*size;opacity=.08+.92*(rate/maximum if maximum else 0)
        rects.append(f'<rect x="{x}" y="{y}" width="11" height="11" fill="#19595b" fill-opacity="{opacity:.3f}"><title>LV95 block {b[0]*10000:,}, {b[1]*10000:,}: {int(n):,} of {int(den):,} images ({100*rate:.2f}%)</title></rect>')
    width=int(hi[0]-lo[0]+1)*size;height=int(hi[1]-lo[1]+1)*size
    return f'<figure><svg role="img" aria-label="Frequency among observed photographs in each 10 km block" viewBox="0 0 {width} {height}" style="max-width:650px;width:100%;background:#faf9f4">'+''.join(rects)+f'</svg><figcaption>Geographic recurrence: share of supported images satisfying both conditions in each 10 km block, from 0% (pale) to {100*maximum:.1f}% (dark). Hover for counts. Empty areas were not observed; this is not land-area prevalence.</figcaption></figure>'

VISUAL_NOTES = {
    'I0010': 'The three fixed joint examples show road infrastructure: beneath an overpass, beside a retaining wall and overhead railway, and on a divided highway with bare wooded slopes. The constituent-only examples show a sunny divided road and a leafy parking area. Individual pole word lists are not literal captions for these joint photographs.',
    'I0013': 'The three fixed joint examples show snow-covered mountain recreation, including a chairlift and skiers. The constituent-only examples show a road in low evening light and a road junction beside green fields. Apparent coherence in these examples does not resolve the geographic interval crossing zero.',
    'I0000': 'The fixed joint examples include a snowy wooded road, snow near a ski facility, and a plain concrete retaining wall with no visible snow. The constituent-only examples show a road junction beside green fields and a leafy parking area. The wall remains visible: numerical recurrence and snow-related pole words do not guarantee that every member depicts snow.',
}

def build(out):
    done=core.read(out/'CONTROLS_COMPLETE.json');assert done['complete'];screen=core.read(out/'SCREEN_COMPLETE.json');meta=core.read(out/'METADATA.json');red=core.read(out/'REDUNDANCY.json')
    table=pd.read_parquet(out/'CANDIDATE_INDEX.parquet');catalog=core.read(Path.home()/'.cache/landscape-signatures/national-structure-20261013/CATALOG.json')
    photos=photo_map(out);selection=core.read(out/'ILLUSTRATION_SELECTION.json');illustrated=[r['id'] for r in selection['candidates']]
    block_counts=np.load(out/'primary_block_counts.npy');blocks=np.load(out/'blocks.npy');block_totals=np.bincount(pd.read_parquet(out/'metadata.parquet',columns=['block']).block,minlength=len(blocks))
    (out/'report_assets').mkdir(exist_ok=True);(out/'report_candidates').mkdir(exist_ok=True);write(out/'report_assets/report.css',CSS);write(out/'report_assets/report.js',JS)
    base=f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Whole-image national pattern discovery · Landscape Signatures</title><link rel="stylesheet" href="{{prefix}}report_assets/report.css"><script defer src="{{prefix}}report_assets/report.js"></script></head><body><header class="masthead"><div class="brand"><b>LS</b><div><strong>Landscape Signatures</strong><small>Whole supported-image population · frozen national model</small></div></div><div>Completed exploratory analysis</div></header><main class="layout">'
    cards={};inventory=[];export=[]
    for j,row in table.iterrows():
        r=core.read(out/'candidates'/f'{row.id}.json');cond=conditions(r,catalog);terms=[' / '.join(c['terms'][:3]) for c in cond]
        title=f"{r['id']} · Direction {r['axes'][0]+1} {r['poles'][0]} + direction {r['axes'][1]+1} {r['poles'][1]}"
        common=f'<h2>{esc(title)}</h2><span class="status">{esc(CATEGORIES[r["category"]])}</span><p class="narrative">{esc(narrative(r))}</p>{_condition_cards(cond)}<p class="small">Measured words belong to the individual poles. They are not a new joint caption enrichment or an accepted name for this combination.</p>'
        common+=composition(r,meta)
        if r['id'] in illustrated:common+=geography(block_counts[j],block_totals,blocks)
        if r['id'] in VISUAL_NOTES:common+='<h3>What the fixed photographs show</h3><p>'+esc(VISUAL_NOTES[r['id']])+'</p><p class="small">Observation limited to these five selected image occurrences, after numerical selection. This is not a population-wide semantic assessment.</p>'
        detail=base.format(prefix='../')+f'<nav class="nav"><a href="../index.html">Completed findings</a><a href="../index.html#candidate-index">All controlled combinations</a></nav><article class="candidate">'+common
        detail+=_photos(photos.get(r['id'],[]),path_prefix='../') if r['id'] in photos else '<p class="small">This combination has full numerical evidence and exact membership lookup. It was not selected for the compact illustrated overview.</p>'
        detail+=f'<h3>Counts and sensitivity</h3>{_evidence(r["tails"])}<h3>Geographic and source controls</h3>{_evidence(r["controls"])}<p><a href="../candidates/{r["id"]}.json">Complete numerical record</a></p></article></main></body></html>'
        write(out/'report_candidates'/f'{r["id"]}.html',detail)
        if r['id'] in illustrated:cards[r['id']]=f'<article class="candidate" id="{r["id"]}">'+common+_photos(photos.get(r['id'],[]))+f'<a href="report_candidates/{r["id"]}.html">Full measurements and controls</a></article>'
        search=' '.join([title,*terms,CATEGORIES[r['category']]]).lower()
        inventory.append(f'<tr data-candidate-index="{j}" data-search="{esc(search)}" data-status="{r["category"]}"><td><a href="report_candidates/{r["id"]}.html">{r["id"]}</a></td><td>{esc(" + ".join(terms))}<br><small>{esc(title.split(" · ",1)[1])}</small></td><td>{r["joint_count"]:,}</td><td>{r["unique_captures"]:,}</td><td>{r["unique_acquisition_groups"]:,}</td><td>{r["blocks_with_matches"]}</td><td>{esc(CATEGORIES[r["category"]])}</td><td>{"New" if r["new_nomination"] and not r["prior_pair"] else "Prior pair comparator"}</td></tr>')
        export.append(dict(id=r['id'],conditions=cond,category=r['category'],narrative=narrative(r),evidence=f'candidates/{r["id"]}.json',photos=photos.get(r['id'],[]),fixed_example_observation=VISUAL_NOTES.get(r['id'])))
    counts=done['categories'];positive_new=(table.new_nomination)&(~table.prior_pair)&(table.category=='residual_tail_dependence');newpositive=int(positive_new.sum())
    flagcols=['positive_residual_all_three_tails','positive_residual_every_source_omission','positive_residual_both_geographic_halves']
    stable_new=int((positive_new&table[flagcols].all(axis=1)).sum())
    summary=dict(population=meta,screen=screen,categories=counts,new_only_positive_residual=newpositive,new_only_positive_residual_with_all_descriptive_sensitivities=stable_new,redundancy=red['representatives'],illustrated=illustrated)
    intro=f'''<section class="hero"><p class="eyebrow">Completed discovery across all supported photographs</p><h1>What recurs together across the image dataset</h1><p class="lede">{meta['rows']:,} photographs. {screen['distinct_axis_signed_pairs']:,} signed pairs searched. {screen['new_only']:,} newly nominated pairs absent from the reference-bank inventory.</p><p>Every original supported-image score contributed to the search. Both conditions must occur in the same photograph. The results reuse the frozen national model; no new visual model was trained.</p><p class="scope">These are overlapping numerical combinations, not {screen['new_nominations']:,} landscape types. Full-population selection and the following stability checks are exploratory; human studies assess perceptual coherence and landscape relevance.</p></section><nav class="nav"><a href="#findings">Findings</a><a href="#illustrations">Illustrated comparisons</a><a href="#candidate-index">All controlled combinations</a><a href="#data">Study data and full search</a></nav>'''
    findings=f'''<section class="section" id="findings"><h2>What the full search adds</h2><div class="finding-grid"><article class="finding"><h3>New combinations can emerge outside the reference bank</h3><p>The exhaustive full-image screen nominates {screen['new_nominations']:,} pairs through coverage of every signed direction. {screen['new_only']:,} were absent from the previous bank nominations; {screen['overlap']:,} share the same axis/pole orientation. All previous pairs are retained as comparators, giving {screen['controls']:,} controlled records.</p><p>Thresholds and unit changed from bank capture means to full-population photographs. A shared pair is therefore a comparator, not an identical-pattern replication.</p></article><article class="finding"><h3>Recurring together is different from ordinary association</h3><p>{counts.get('residual_tail_dependence',0):,} controlled combinations show positive residual recurrence with a positive conditional 10 km interval; {newpositive:,} are newly nominated orientations absent from the old inventory. Other outcomes are retained below. These intervals condition on the fitted reference and full-population selection; they are not independent confirmation or multiplicity-adjusted significance.</p>{_evidence(counts)}</article><article class="finding"><h3>Photographs, captures and repeated acquisitions stay distinct</h3><p>The population contains {meta['rows']:,} supported images from {meta['captures']:,} captures and {meta['known_groups']:,} known acquisition groups. Every record carries separate counts of these units, source/support strata and geographic blocks. Multiple views cannot create a conjunction absent from all individual images.</p></article><article class="finding"><h3>Overlap is measured, not renamed as separate types</h3><p>Exact overlap checks give {red['representatives']['0.7']:,}, {red['representatives']['0.8']:,} and {red['representatives']['0.9']:,} representatives under Jaccard consolidation at 0.7, 0.8 and 0.9. Every original numerical record remains available. These operating resolutions are not natural landscape boundaries.</p></article></div></section>'''
    findings+=f'<section class="section"><h2>How much survives the sensitivity checks?</h2><p>Among the newly nominated positive-residual combinations, {stable_new:,} retain a positive residual at all three thresholds (5%, 10%, 20%), after each source-family omission, and in both geographic halves. These are descriptive consistency checks on the same exposed population, not independent validation. Every record retains the actual counts and effects, including failures.</p><p>The initial association screen admits {screen["eligible_pairs"]:,} pairs. The controlled inventory takes the strongest eligible partner of every signed direction and retains prior comparators; it does not claim that only these combinations recur. Exact counts and memberships remain available for every pair.</p></section>'
    findings+=f'<section class="section"><h2>What this evidence does not decide</h2><p>{counts.get("residual_tail_dependence",0):,} of {len(table):,} selected combinations exceed the Gaussian correlation reference with a positive conditional interval. That high rate means this reference supplies little selectivity on its own. It diagnoses departures in the joint tails of the selected coordinates; it does not identify which combinations have coherent landscape meaning.</p><p>The additional contribution beyond individual axes is the measured same-image concurrence, its constituent-only contrasts, geographic and acquisition recurrence, and exact study-ready image memberships. Human studies can test those combinations directly. No computational count here certifies a landscape signature.</p></section>'
    options=''.join(f'<option value="{k}">{esc(v)}</option>' for k,v in CATEGORIES.items() if k in counts)
    listing=f'''<section class="section" id="candidate-index"><h2>All controlled combinations</h2><p>The inventory includes new nominations and every prior pair comparator. Full counts for every 8.9 million signed pair are also retained.</p><div class="filterbar"><label>Find a direction, term or ID<input id="candidate-search" type="search" placeholder="Search completed results"></label><label>Outcome<select id="candidate-status"><option value="">All outcomes</option>{options}</select></label><button id="reset-filter">Show all candidates</button></div><p id="candidate-count">{len(table):,} of {len(table):,} controlled combinations shown.</p><p id="no-filter-matches" hidden>No matching records.</p><div class="table-wrap"><table class="overview-table"><thead><tr><th>ID</th><th>Measured pole words and definition</th><th>Images</th><th>Captures</th><th>Acquisitions</th><th>10km blocks</th><th>Outcome</th><th>Comparison</th></tr></thead><tbody>{''.join(inventory)}</tbody></table></div></section>'''
    limitations='''<section class="section"><h2>Scope and limitations</h2><p>The search covers every stored supported canonical photograph in this national release. Unsupported or unscored imagery has no fabricated representation. This is exhaustive over the registered pair-of-tail-events family, not over all possible higher-order compositions or every kind of visual pattern.</p><p>Street-level imagery, repeated routes, seasons, source families and retained support are unevenly distributed. Counts describe this observed corpus, not the proportion of Switzerland occupied by a landscape. Source/support conditioning and acquisition counts expose some effects but do not eliminate every confound.</p><p>Quantiles include tied stored float16 values. Numerical concurrence does not establish a physical element relationship or a landscape signature. Measured axis vocabulary is contextual; new joint semantic labels have not been validated. The illustrated subset is a reporting selection, not a human-study eligibility boundary.</p></section>'''
    data='''<section class="section" id="data"><h2>Ready for the human studies</h2><p><a href="HUMAN_STUDY_HANDOFF.json">Complete data handoff</a> · <a href="CANDIDATE_INDEX.parquet">Candidate table</a> · <a href="REPORT.json">Machine-readable findings</a></p><p>The compact membership index supports exact image retrieval for any signed pair, including pairs outside this illustrated or controlled inventory. It supplies image/capture/acquisition IDs, coordinates, source and support without another model run.</p><details><summary>Reproducible evidence and full pair tables</summary><p><a href="SCREEN_COMPLETE.json">Full screen receipt</a> · <a href="CONTROLS_COMPLETE.json">Controls</a> · <a href="AUDIT.json">Verification</a> · <a href="REDUNDANCY.json">Exact redundancy</a> · <a href="pair_counts.npy">Every pair count</a> · <a href="pair_expected.npy">Every stratified expectation</a> · <a href="thresholds.npy">Frozen thresholds</a></p></details></section>'''
    write(out/'index.html',base.format(prefix='')+intro+findings+'<section class="section" id="illustrations"><h2>Illustrated comparisons</h2><p>Fixed numerical selection, followed by exact image recovery. Constituent-only controls and weak examples are retained.</p>'+''.join(cards[cid] for cid in illustrated)+'</section>'+listing+limitations+data+'</main></body></html>')
    core.write_json(out/'REPORT.json',dict(complete=True,created_utc=datetime.now(timezone.utc).isoformat(),summary=summary,candidates=export))
    core.write_json(out/'HUMAN_STUDY_HANDOFF.json',dict(complete=True,unit='individual supported canonical photograph; same-image conjunction',population_views=meta['rows'],population_captures=meta['captures'],model=core.MODEL,report=str(out/'index.html'),candidate_index=str(out/'CANDIDATE_INDEX.parquet'),full_pair_counts=str(out/'pair_counts.npy'),full_pair_expected=str(out/'pair_expected.npy'),thresholds=str(out/'thresholds.npy'),metadata=str(out/'metadata.parquet'),membership_loader=str(core.ROOT/'scripts/one_off/national_image_structure_memberships.py'),membership_api='load_memberships(candidate="I0000", out=...); or features=[2*zero_based_axis+pole, ...], role=joint/a_only/b_only; tail=0/1/2 for5/10/20%',representation='Existing frozen national scores; no new visual model fitted',reference_bank_restriction=False,previous_pairs='Prior-pair flag compares axis/pole identities only; thresholds and observation unit differ.',all_signed_pairs_accessible=True,batch_membership_api='with MembershipIndex(out, columns=[...]) as index: index.images(candidate=...); index.iter_candidate_rows(...) streams rows with metadata loaded once and reusable memory maps',semantic_validation='Human studies; no computational signature certification',study_example_budget_is_not_eligibility_limit=True))
    core.write_json(out/'REPORT_COMPLETE.json',dict(complete=True,candidates=len(table),illustrated=illustrated,index=core.artifact(out/'index.html'),producer=core.file_sha(__file__),handoff=core.artifact(out/'HUMAN_STUDY_HANDOFF.json')))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['rule','select','build']);p.add_argument('--out',type=Path,default=core.OUT);a=p.parse_args()
    if a.phase=='rule':
        path=a.out/'ILLUSTRATION_RULE.json'
        if path.exists():assert core.read(path)==RULE
        else:core.write_json(path,RULE)
    elif a.phase=='select':select(a.out)
    else:build(a.out)
