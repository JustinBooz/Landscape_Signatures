#!/usr/bin/env python3
"""Render LOCAL ONLY direct-profile recurrence results; never fit or deploy.

Required input: DIRECTORY/SUMMARY.json, with the schema produced by
summarize_direct_recurrence_20261013.py. Optional: diagnostics.png,
matches_map.png, PHOTO_SELECTION.json, photo_review/REVIEW.json and
assessment.json. Missing optional evidence is displayed as pending, not passed.

An editable assessment.template.json records review criteria and the allowed
assessment schema. Copy it to assessment.json after actually reviewing evidence.
`status` may be provisional, needs_revision, reviewed, or accepted_bounded.
Acceptance is never inferred from a complete numerical run or a pretty plot.
No reviewed status implies a national map or human-perception validation.
"""
from __future__ import annotations
import argparse
import datetime
import hashlib
import html
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
DEFAULT=Path('/media/jubooz/DISK_4/direct_recurrence_20261013')
SCHEMA='direct-recurrence-local-report-v1'
ASSESSMENT_SCHEMA='direct-recurrence-assessment-v1'
LABELS={
 'half0':('Reference half A','Only one fixed half of recorded acquisition groups supplies alternatives.'),
 'half1':('Reference half B','The other fixed half of recorded acquisition groups supplies alternatives.'),
 'quarter0':('One-quarter reference','A fixed quarter of recorded acquisition groups supplies alternatives, testing how reference density changes the result.'),
 'fit_track':('Fit-track reference','Only captures assigned to the model’s fitting track supply alternatives.'),
 'different_family':('Different camera-source family','An alternative must come from a different source family, testing dependence on source appearance.'),
 'verified_reference':('Reference with verified support','Only reference captures passing the recorded independent-support eligibility rule supply alternatives.')}
SOURCES=['Google','Mapillary panoramas','Mapillary Swiss panoramas','Apple','Wikimedia Commons','Flickr','Mapillary sequences','Mapillary expansion']
CRITERIA=[
 ('profile_identity','Are the released full profiles and capture identities correctly bound?'),
 ('search_accuracy','Do independently recomputed distances reproduce the selected matches?'),
 ('photograph_identity','Do the displayed photographs and their supported views correspond to the scored capture IDs?'),
 ('photographic_meaning','Do numerically close profiles show discernible visual resemblance in the supplied photographic review, including weak matches?'),
 ('sampling_and_source','What changes when reference density, acquisition-source family and retained image support change?'),
 ('interpretive_scope','Does the interpretation distinguish a strong individual analogue from widespread recurrence, without claiming human-perceived equivalence?')]


def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def esc(value):return html.escape(str(value),quote=True)
def finite(value):return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)
def num(value,digits=3):return f'{value:,.{digits}g}' if finite(value) else 'Unavailable'
def count(value):return f'{int(value):,}' if finite(value) else 'Unavailable'
def percent(value):return f'{100*value:.1f}%' if finite(value) else 'Unavailable'
def stat(record):
    if not record or not record.get('n'):return 'No supported values'
    return f'{num(record.get("median"))} <small>5th–95th: {num(record.get("q05"))}–{num(record.get("q95"))}; n={count(record.get("n"))}</small>'
def link(directory,relative,label):
    return f'<a href="{esc(relative)}">{esc(label)}</a>' if (directory/relative).is_file() else f'<span class="pending">{esc(label)} pending</span>'
def table(headers,rows):return '<div class="table-wrap"><table><thead><tr>'+''.join(f'<th>{esc(h)}</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{cell}</td>' for cell in row)+'</tr>' for row in rows)+'</tbody></table></div>'


def assessment(directory):
    template={'schema':ASSESSMENT_SCHEMA,'status':'provisional','headline':'Photographic interpretation awaits review.','scope':'Bounded query panel searched against the full eligible Swiss reference. No national query map or human-perceptual equivalence is established.','findings':[],'checks':[{'id':key,'criterion':text,'status':'pending','evidence':''} for key,text in CRITERIA],'next_steps':['Inspect exact matched photographs across the fixed query panel.','Assess whether support, source and reference-density effects limit the interpretation.'],'reviewed_by':None,'reviewed_at':None}
    template_path=directory/'assessment.template.json'
    if not template_path.exists():template_path.write_text(json.dumps(template,indent=2)+'\n')
    p=directory/'assessment.json'
    a=read(p) if p.exists() else template
    if a.get('schema')!=ASSESSMENT_SCHEMA or a.get('status') not in ('provisional','needs_revision','reviewed','accepted_bounded'):raise ValueError('Unrecognized assessment schema or status')
    if a['status']=='accepted_bounded' and not (a.get('scope') and a.get('reviewed_by') and a.get('reviewed_at')):raise ValueError('Bounded acceptance requires explicit scope and reviewer record')
    checks=a.get('checks',[])
    for c in checks:
        if c.get('status') not in ('pending','pass','fail','qualified'):raise ValueError('Review check status must be pending/pass/fail/qualified')
    status={'provisional':'Provisional interpretation','needs_revision':'Interpretation needs revision','reviewed':'Evidence reviewed','accepted_bounded':'Accepted within the stated scope'}[a['status']]
    findings=''.join(f'<li><strong>{esc(f.get("claim",""))}</strong><p>{esc(f.get("evidence",""))}</p>'+ (f'<p class="muted">{esc(f["qualification"])}</p>' if f.get('qualification') else '')+'</li>' for f in a.get('findings',[]))
    body=f'<div class="assessment {esc(a["status"])}"><p class="eyebrow">{status}</p><h2>{esc(a.get("headline",status))}</h2><p>{esc(a.get("scope",template["scope"]))}</p></div>'
    if findings:body+='<ul class="findings">'+findings+'</ul>'
    body+='<details><summary>Review criteria and evidence</summary>'+table(['Criterion','Status','Recorded evidence'],[(esc(c.get('criterion',c.get('id',''))),esc(c['status']),esc(c.get('evidence') or 'Not yet recorded')) for c in checks])+'<p class="muted">These checks document scientific review; no numerical cutoff or acceptance decision is inferred by this page.</p></details>'
    if a.get('next_steps'):body+='<p><strong>Next:</strong> '+esc(' '.join(a['next_steps']))+'</p>'
    return a,body


def figure(directory,name,title,caption):
    if not (directory/name).is_file():return f'<div class="placeholder"><h3>{esc(title)}</h3><p>Figure pending.</p></div>'
    return f'<figure><a href="{esc(name)}"><img src="{esc(name)}" alt="{esc(title)}" loading="lazy"></a><figcaption><strong>{esc(title)}.</strong> {esc(caption)}</figcaption></figure>'


def support_section(directory):
    path=directory/'SUPPORT_AUDIT.json'
    if not path.is_file():return ''
    s=read(path);r=s['random'];c=r['correlations'];dist=r['distributions']
    pairs=s['random_supported_view_count_pairs']['all']
    rows=[]
    for p in pairs:
        rows.append((str(p['query_n_views']),str(p['counterpart_n_views']),count(p['captures'])))
    paired_table=table(['Query views','Closest alternative views','Queries'],rows)
    return f'''<section id="support"><h2>The photographs being compared matter</h2><p>A capture may describe one view or several directions averaged together. It may also retain only part of the original photograph. These differences are preserved in the main model’s released profiles, and the closest alternatives often have similar capture support.</p>{table(['Observed relationship in the 256-query panel','Value'],[
      ('Retained image support of query versus closest alternative',num(c['query_support__counterpart_support']['rho'])+' rank correlation'),
      ('Number of query views versus distance to the closest alternative',num(c['query_n_views__native_D50']['rho'])+' rank correlation'),
      ('Median distance increase after restricting to another source family',percent(dist['different_family_D50_ratio']['quantiles']['p50']-1)),
      ('Median fraction of references retained by that source restriction',percent(dist['different_family_reference_fraction']['quantiles']['p50']))
    ])}{paired_table}<p>These associations do not isolate a cause: source coverage, photographed content, view count and masks change together. They do mean that a smaller raw distance cannot yet be treated as an equally calibrated homogeneity score for every capture format.</p><p>{link(directory,'SUPPORT_AUDIT.json','Full support audit')} · {link(directory,'QUERY_SUPPORT.json','Exact query masks')} · {link(directory,'COUNTERPART_SUPPORT.json','Exact alternative masks')}</p></section>'''


def breadth_section(directory):
    b=directory.parent/'direct_recurrence_breadth_20261013'
    if not (b/'RESULTS.json').is_file():return ''
    return f'''<section id="breadth"><h2>How widely do similar profiles recur?</h2><p>The companion calculation samples geographic area uniformly, then finds the closest eligible profile near each sampled location. The curve shows how much photographed geographic support offers a match as the permitted visual distance increases. This counts spatial coverage rather than repeated photographs at one place.</p><p>The 48-query comparison searches the same full Swiss reference and excludes the query’s known acquisition group and the first 50 km. Geographic footprints of 0.5, 2 and 5 km describe alternative observation scales; they are not landscape boundaries. Unphotographed locations remain unsupported.</p><p><a href="../direct_recurrence_breadth_20261013/index.html">Inspect geographic coverage curves and their checks</a></p><p class="muted">The distance tolerance stays visible as a continuous curve. No selected threshold is called perceptual sameness, and this calculation inherits the capture-format limitations shown above.</p></section>'''


def expected_section(directory):
    p=directory/'EXPECTED_PLACE_PAIR_AUDIT.json'
    if not p.is_file():return ''
    s=read(p);rho=s['random_native50']['ordering_agreement']['rho']
    return f'''<details><summary>Could the main model’s geographic predictions replace the photographed profiles?</summary><p>The existing geographic component predicts expected appearance using eight fitted geographic factors and a 2,048 m spatial kernel. It removes the individual capture’s view count and mask from the prediction, but it also compresses and smooths appearance.</p><p>On the same already selected pairs, its distances agree only weakly with photographed-profile distances (rank correlation {num(rho)} across the 256 random queries). This is a distinct description of expected place structure, not an established correction of photographed resemblance. No new model or new nearest-neighbour search was fitted for this comparison.</p><p>{link(directory,'EXPECTED_PLACE_PAIR_AUDIT.json','Read the complete paired comparison')}</p></details>'''


CSS='''*{box-sizing:border-box}html{color-scheme:dark;scroll-behavior:smooth}body{margin:0;background:#080808;color:#ececec;font:16px/1.55 Arial,sans-serif}main{max-width:1280px;margin:auto;padding:48px 32px 70px}h1{font-size:clamp(32px,5vw,60px);line-height:1.05;font-weight:500;letter-spacing:-1px;max-width:980px}h2{font-size:27px;font-weight:500;line-height:1.2}h3{font-size:21px;font-weight:500}p{max-width:1020px}.eyebrow{text-transform:uppercase;letter-spacing:1.5px;font-size:12px;color:#a8c7ba}.lead{font-size:19px;color:#ccc}a{color:#c3e5d6;text-underline-offset:3px}.button{display:inline-block;padding:10px 17px;border:1px solid #9dbaad;border-radius:3px;margin:0 10px 8px 0;text-decoration:none;background:#15231c}nav{display:flex;gap:18px;flex-wrap:wrap;margin:24px 0}.facts{display:grid;grid-template-columns:repeat(4,1fr);gap:20px;border-block:1px solid #444;padding:20px 0;margin:30px 0}.fact strong{display:block;font-size:26px;font-weight:500}.fact span{font-size:12px;color:#b7b7b7}.notice,.assessment,.placeholder{padding:20px 24px;background:#131917;border:1px solid #526257;margin:24px 0}.notice{border-left:4px solid #b7c8a2}.muted,small,figcaption{color:#aaa}small{display:block;font-size:12px}.pending{color:#d7b991}section{margin-top:54px}.table-wrap{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:left;padding:12px 10px;border-bottom:1px solid #343434;vertical-align:top}th{font-weight:400;color:#aaa}td:first-child{min-width:125px}figure{margin:24px 0}figure img{display:block;width:100%;height:auto;border:1px solid #333}figcaption{font-size:13px;margin-top:10px}details{border-block:1px solid #333;padding:15px 0;margin:24px 0}summary{cursor:pointer}code{font:13px/1.4 monospace;overflow-wrap:anywhere}.method{display:grid;grid-template-columns:repeat(3,1fr);gap:25px}.method strong{display:block;margin-bottom:7px}.method p{font-size:14px;color:#bbb}.findings{padding-left:23px}.findings li{margin:20px 0}.findings p{margin:5px 0}footer{border-top:1px solid #333;margin-top:50px;padding-top:20px;font-size:13px;color:#aaa}@media(max-width:720px){main{padding:26px 18px}.facts{grid-template-columns:1fr 1fr}.method{grid-template-columns:1fr;gap:5px}h1{letter-spacing:-.5px}}'''


def render(directory):
    d=Path(directory).resolve()
    if d.is_relative_to(ROOT/'webapp') or d.is_relative_to(ROOT/'webapp_v2') or 'cloudflare_' in str(d):raise ValueError('Local report only; not a public staging directory')
    s=read(d/'SUMMARY.json');p=s.get('population',{});inputs=read(d/'INPUTS.json') if (d/'INPUTS.json').exists() else {}
    selected=read(d/'PHOTO_SELECTION.json') if (d/'PHOTO_SELECTION.json').exists() else None
    review=read(d/'photo_review/REVIEW.json') if (d/'photo_review/REVIEW.json').exists() else None
    a,assessment_html=assessment(d)
    qcount=p.get('queries');random=s.get('primary_random_queries',p.get('random_queries'));gallery=p.get('gallery_queries')
    complete=p.get('complete') is True
    facts=[(count(qcount),'tested query captures'),(count(random),'fixed-hash confirmation queries'),(count(p.get('inside_captures')),'Swiss reference captures searched'),(count(inputs.get('axes',2112)),'full visual-profile coordinates')]
    fact_html='<div class="facts">'+''.join(f'<div class="fact"><strong>{v}</strong><span>{label}</span></div>' for v,label in facts)+'</div>'
    rows=[(f'{num(c.get("radius_km"))} km',stat(c.get('nearest_native_distance'))) for c in s.get('curve',[])]
    comparisons=[]
    for c in s.get('comparisons',[]):
        title,description=LABELS.get(c.get('comparison'),(c.get('comparison','Comparison'),'See supplied measurements.'))
        comparisons.append((f'{esc(title)}<small>{esc(description)}</small>',num(c.get('rank_correlation')),stat(c.get('relative_distance_increase')),percent(c.get('same_counterpart_fraction'))))
    diagnostic=s.get('diagnostics',{})
    diagnostic_rows=[('Mask coverage ↔ nearest distance',num(diagnostic.get('support_distance_rho'))),('Profile magnitude ↔ nearest distance',num(diagnostic.get('profile_norm_distance_rho'))),('Mask coverage ↔ profile magnitude',num(diagnostic.get('support_profile_norm_rho'))),('Reference half A ↔ reference half B',num(diagnostic.get('reference_halves_distance_rho')))]
    source_rows=[]
    for src in s.get('by_source',[]):
        code=src.get('source_code');name=SOURCES[code] if isinstance(code,int) and 0<=code<len(SOURCES) else f'Source {code}'
        source_rows.append((esc(name),count(src.get('n')),stat(src.get('distance50'))))
    photos_text=esc(selected.get('selection','Selection rule unavailable.')) if selected else 'Fixed numerical photo selection is pending.'
    photo_count=len(selected.get('queries',[])) if selected else None
    if review:
        photos_text+=f' Illustrated: {count(review.get("captures_with_photos"))}/{count(review.get("unique_captures"))} exact captures, {count(review.get("resolved_views"))} constituent photographs; {count(review.get("unavailable_views"))} missing constituent views.'
    files=['SUMMARY.json','RESULTS.json','RESULTS.npz','PHOTO_SELECTION.json','PHOTOGRAPHIC_OBSERVATIONS.json','PHOTO_REVIEW_QA.json','REVIEW_INPUT.json','INPUTS.json','QUERY.json','QUERY_SUPPORT_REVIEW.json','SUPPORT_AUDIT.json','EXPECTED_PLACE_PAIR_AUDIT.json','review/INDEPENDENT_RESULTS_CHECK.json','assessment.json','assessment.template.json']
    provenance=' · '.join(link(d,f,f) for f in files if (d/f).exists())
    page=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Direct visual recurrence · local research review</title><style>{CSS}</style></head><body><main>
<header><p class="eyebrow">Local research review · full-profile comparison</p><h1>How closely does appearance recur farther away?</h1><p class="lead">For each tested location, find the closest photographed visual profile at increasingly distant places. This compares the existing model’s profiles directly, without training another model.</p>{fact_html}<nav><a href="#curves">Measured distances</a><a href="#photographs">Photographs</a><a href="#sensitivity">Sensitivity</a><a href="#support">Capture differences</a><a href="#breadth">Geographic coverage</a><a href="#assessment">Assessment</a></nav><p>{'The numerical search is complete.' if complete else 'Numerical completion has not been established.'} A capture is one recorded position with one or several photographed directions. The {count(gallery)} existing gallery queries illustrate results separately; the {count(random)} fixed-hash queries supply the summary statistics. Searching every eligible reference capture does not make this a national query map.</p></header>
<div class="notice"><strong>Strength is not breadth.</strong> A small distance identifies one close analogue in the model. It does not show that many places share that appearance. A large distance indicates no closer alternative in the searched reference under this rule; it is not proof of perceptual uniqueness.</div>
<section id="curves"><h2>Closest analogue at each geographic separation</h2><p>Smaller values mean more similar full visual profiles. Increasing the minimum separation removes nearby candidates, so the closest remaining distance can stay unchanged or increase. The distances have the model’s own units, not a probability or a sameness threshold.</p>{table(['Alternative must be at least','Distance across confirmation queries'],rows)}<p class="muted">Intervals summarize the 5th–95th percentiles of tested query distances; they are not confidence intervals or population prevalence estimates.</p>{figure(d,'matches_map.png','The nearest alternatives beyond 50 km','Each line connects a confirmation query to its closest eligible counterpart. A line alone does not imply that the match is visually close; colour represents measured profile distance.')}</section>
<section id="photographs"><h2>Inspect the actual matched views</h2><p>{photos_text}</p><p>{link(d,'photo_review/index.html','Open photographic review')} · {link(d,'PHOTO_SELECTION.json','Read the numerical selection')}</p><p class="muted">{f'{count(photo_count)} query groups selected for inspection.' if photo_count is not None else 'The photo selection has not been supplied yet.'} Full images retain context, including image parts omitted analytically. Exact capture and frame IDs distinguish image availability from the search population.</p>{figure(d,'contact_50km/preview_extremes.jpg','The closest and weakest 50-km matches in the random query panel','Selected by the minimum and maximum measured distances before inspecting the photographs. The first query finds related open farmland and farm routes. The last is a dark, partly retained view with no convincing close exterior-scene analogue. It cannot establish distinctive landscape character. Each small grid shows which image parts were retained.')}<p>{link(d,'contact_50km/PREVIEW.json','Selection and photographic observations')}</p></section>
<section id="sensitivity"><h2>What changes when the reference changes?</h2><p>These comparisons use the same query profiles at 50 km. Rank agreement describes whether queries keep a similar ordering; the relative distance change records how much harder it becomes to find a close match.</p>{table(['Reference comparison','Rank agreement','Relative distance increase','Same closest capture'],comparisons)}<p class="muted">Relative increases are fractions: 0.10 means 10%. Agreement is descriptive, not an automatic acceptance rule. Removing references can only preserve or increase the nearest distance.</p>{figure(d,'diagnostics.png','Reference, source and image-support checks','The curves show individual confirmation queries. The other panels compare independent reference halves, retained image support and source-family removal. These checks may reveal dependence that limits the interpretation.')}<details><summary>Supporting diagnostic values</summary>{table(['Rank association at 50 km','Spearman correlation'],diagnostic_rows)}<p>Retained usable image support: {stat(diagnostic.get('usable_fraction'))}. Support differences may affect a profile; a correlation does not identify a cause.</p>{table(['Query source','Tested queries','Nearest distance beyond 50 km'],source_rows)}</details></section>
{support_section(d)}{breadth_section(d)}{expected_section(d)}
<section id="assessment"><h2>What the evidence supports</h2>{assessment_html}</section>
<section id="method"><h2>The calculation, briefly</h2><div class="method"><div><strong>1. Preserve the visual instrument</strong><p>Use every coordinate of each released observed capture profile. No new embedding, predictor, whitening or semantic category is fitted here.</p></div><div><strong>2. Search recorded alternatives</strong><p>Compare against eligible Swiss captures. Exclude the query itself and its known acquisition group; require at least 1, 5, 20, 50 or 100 km geographic separation.</p></div><div><strong>3. Inspect the closest profiles</strong><p>Retain the numerical matches and show their exact constituent photographs. Missing photography does not change which candidate won.</p></div></div><details><summary>Reproduction and review record</summary><p>{provenance}</p><p>Search scope: {esc(p.get('scope','Not supplied.'))}</p><p>All source captures accounted for: {count(p.get('source_captures'))}. Unique matched reference captures: {count(p.get('unique_counterparts'))}. Largest selected-pair squared-distance recomputation difference: {num(p.get('maximum_selected_pair_squared_distance_error'),6)}.</p><p>Review judgments are supplied through <code>assessment.json</code>; <code>assessment.template.json</code> defines the pending checks and editable structure. This renderer makes no scientific acceptance decision.</p></details></section>
<footer>Local analysis report. No public deployment, national map, or human-perceptual equivalence claim is made by this page.</footer></main></body></html>'''
    (d/'index.html').write_text(page)
    receipt={'schema':SCHEMA,'local_only':True,'summary_sha256':sha(d/'SUMMARY.json'),'producer_sha256':sha(__file__),'index_sha256':sha(d/'index.html'),'assessment_status':a['status'],'numerical_complete':complete,'figure_files':{f:sha(d/f) for f in ['diagnostics.png','matches_map.png','contact_50km/preview_extremes.jpg'] if (d/f).is_file()},'photo_review_available':(d/'photo_review/index.html').is_file(),'rendered_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
    (d/'REPORT.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({'report':str(d/'index.html'),'assessment':a['status'],'photographs_available':receipt['photo_review_available']},indent=2))
    return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter);p.add_argument('directory',nargs='?',type=Path,default=DEFAULT);args=p.parse_args();render(args.directory)
