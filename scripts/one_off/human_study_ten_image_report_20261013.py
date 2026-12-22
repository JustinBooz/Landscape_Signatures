#!/usr/bin/env python3
"""Assemble the computed whole-set options and bound photographic evidence.

No scoring, fitting, image alteration, network service, or publication. Copies
original photographs byte-for-byte into a portable local HTML evidence report.
"""
from pathlib import Path
import hashlib
import html
import json
import shutil
from datetime import datetime, timezone
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/human_study_20261001/set_design_10_20261013'
MEDIA = OUT / 'media'
MEDIA.mkdir(exist_ok=True)


def read(path):
    return json.loads(Path(path).read_text())


def esc(x):
    return html.escape(str(x))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


copied = {}


def photo(path, caption, expected=None, cls=''):
    path = Path(path)
    digest = sha(path)
    if expected:
        assert digest == expected, f'Photograph changed: {path}'
    dest = MEDIA / (digest[:20] + path.suffix.lower())
    if not dest.exists():
        shutil.copyfile(path, dest)
    assert sha(dest) == digest
    copied[str(path)] = {'path': str(dest.relative_to(OUT)), 'sha256': digest}
    rel = dest.relative_to(OUT).as_posix()
    return f'<figure class="{cls}"><a href="{esc(rel)}"><img loading="lazy" src="{esc(rel)}" alt="{esc(caption)}"></a><figcaption>{esc(caption)}</figcaption></figure>'


def para(x, cls=''):
    return f'<p class="{cls}">{esc(x)}</p>'


def bullets(items):
    return '<ul>' + ''.join(f'<li>{esc(x)}</li>' for x in items) + '</ul>'


def table(headers, rows):
    return '<div class="scroll"><table><thead><tr>' + ''.join(f'<th>{esc(x)}</th>' for x in headers) + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join(f'<td>{x}</td>' for x in row) + '</tr>' for row in rows) + '</tbody></table></div>'


def coord(e, n):
    return f'{e:,.1f} / {n:,.1f}'


def link(url, label):
    return f'<a href="{esc(url)}">{esc(label)}</a>'


def maplink(e, n):
    return link(f'https://map.geo.admin.ch/?lang=en&E={e:.2f}&N={n:.2f}&zoom=11&crosshair=marker', 'Swiss map')


complete = read(OUT / 'sets/COMPLETE_SETS.json')
sets = [read(s['path']) for s in complete['sets']]
audit = read(OUT / 'temporal/CONSTRUCTION_PHOTO_AUDIT.json')
approved = {r['pair_id']: r for r in audit['records'] if r.get('approved_for_main_temporal_arm')}
geo = read(OUT / 'temporal/GEOSPATIAL_RANKED_TEMPORAL_POOL.json')
georec = {r['pair_id']: r for r in geo['records']}
assets = read(ROOT / 'outputs/human_study_20261001/reselection_20261013/sets_10images/ASSETS.json')
all_singles = {s['id']: s for s in assets['singles']}
all_pairs = {s['pair_id']: s for s in assets['temporal_pairs']}
joint_path = OUT / 'NATIONAL_CONJUNCTION_CONTEXT.json'
joint = read(joint_path) if joint_path.exists() else None

TITLES = {'SET01': 'Balanced representation contrasts', 'SET02': 'Configuration emphasis',
          'SET03': 'Environmental range', 'SET04': 'Compact geography',
          'SET05': 'Alternative balanced set', 'SET06': 'Documented construction + balanced contrasts'}
PURPOSE = {
    'SET01': 'The strongest balanced distance-design result found in this reviewed pool. Mols remains a conditional temporal option because its exact construction start is unverified.',
    'SET02': 'Prioritizes separating configuration from content, environment and geographic prediction. This sacrifices balanced separation of the other dimensions.',
    'SET03': 'Covers the widest environmental range of the proposed options and uses the two best independently dated construction projects. It accepts more correlation between model dimensions.',
    'SET04': 'Reduces geographic spread while retaining explicit information and environmental-coverage floors. Its tree length is a straight-line proxy, not driving distance or a field itinerary.',
    'SET05': 'A different combination of single sites with a competitive balanced score. This is an alternative whole set, not six interchangeable replacements.',
    'SET06': 'The recommended starting set: balanced contrasts with Hombrechtikon and Worben, whose documented construction periods fall between the panorama dates. This recommendation combines documentary confidence with the computed design, rather than selecting the largest numerical score alone.'}

parts = ['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Human study | Complete ten-image set options</title><style>
:root{--ink:#202b29;--muted:#5e6b65;--paper:#f7f6f1;--line:#d6ddd5;--green:#244e40}*{box-sizing:border-box}body{font:16px/1.55 system-ui,sans-serif;color:var(--ink);background:var(--paper);margin:0}main{max-width:1400px;margin:auto;padding:38px 32px 90px}h1{font-size:clamp(30px,4vw,54px);line-height:1.08;max-width:920px}h2{font-size:29px;margin:36px 0 12px}h3{font-size:21px;margin:18px 0 9px}p{max-width:1050px}a{color:var(--green);text-underline-offset:3px}.eyebrow{letter-spacing:.13em;text-transform:uppercase;font-size:12px}.note,.lead{padding:16px 20px;background:#e5ede5;border-left:4px solid var(--green)}.caution{background:#f4ebda;padding:12px 16px;border-left:3px solid #946b2c}nav{display:flex;flex-wrap:wrap;gap:10px}nav a{padding:7px 12px;border:1px solid var(--line);text-decoration:none;border-radius:3px}section{scroll-margin-top:20px;border-top:2px solid var(--line);margin-top:34px;padding-top:12px}.card{background:white;border:1px solid var(--line);padding:20px;margin:18px 0}figure{margin:0}img{display:block;width:100%;height:auto;max-height:330px;object-fit:contain;background:#edf0ec}figcaption{color:var(--muted);font-size:12px;padding:5px 0 12px}.photos{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}.pano img{max-height:430px}.small{font-size:13px;color:var(--muted)}table{border-collapse:collapse;width:100%;font-size:14px;margin:12px 0 22px}th,td{border-bottom:1px solid var(--line);padding:10px 12px;vertical-align:top;text-align:left}th{background:#e7ece5}tr:hover td{background:#f2f5ef}.scroll{overflow-x:auto}details{margin:12px 0}summary{cursor:pointer;font-weight:600}svg{width:100%;height:auto;max-height:330px;background:#edf1eb}code{font-size:12px}li{margin:5px 0}.pill{background:#e6ede5;border-radius:20px;padding:3px 9px;font-size:12px}footer{border-top:1px solid var(--line);margin-top:40px;font-size:13px;color:var(--muted)}@media(max-width:650px){main{padding:20px 14px}.photos{grid-template-columns:1fr}.card{padding:14px}}@media print{nav,details{display:none}section{break-before:page}img{max-height:200px}body{background:white}}
</style><main><div class="eyebrow">Swiss Landscape Signatures · human study · 13 October 2026</div><h1>Complete sets for spatial contrasts and construction change</h1>''']
parts += [para(f'{len(sets)} computed alternatives. Every set contains six single exposures plus two before/after panorama pairs: ten exposures at eight places. The two temporal places also contribute to the spatial comparison.', 'lead'),
          para('These are candidate acquisition and exposure sets, not participant-ready stimulus packages. The six single locations are represented by exact archived photographs for field recapture; their multiple preview directions do not add experimental exposures. The temporal endpoints are held full panoramas. Presentation, EEG, attention, affect and familiarity measures remain part of the existing protocol.'),
          '<nav>' + ''.join(link('#'+s['set_id'], s['set_id']+' · '+TITLES.get(s['set_id'],s['objective'])) for s in sets) + link('#temporal','Construction evidence') + link('#methods','Methods and precedents') + '</nav>']
parts += [ '<h2>Choose a whole set</h2>', para('Start with SET06 if independently documented before/after construction timing is the priority; SET03 is the alternative with broader environmental coverage using the same two temporal projects. SET01 provides stronger balanced numerical separation but depends on the less precisely dated Mols project. None of these scores measures expected EEG effects or guarantees human-subject information gain.')]
summary_rows=[]
for s in sets:
    m=s['metrics']; pair_names=[approved[p]['name'].split(' — ')[0] for p in s['pair_ids']]
    summary_rows.append([link('#'+s['set_id'],s['set_id']+' · '+TITLES.get(s['set_id'],s['objective'])),
                         esc(' + '.join(pair_names)),f"{m['balanced']:.3f}",f"{m['configuration']:.3f}",f"{100*m['coverage']:.1f}%",f"{m['field_mst_km']:.0f} km"])
parts.append(table(['Option','Temporal places','Balanced proxy ↑','Configuration proxy ↑','Environment rank span ↑','Straight-line tree ↓'],summary_rows))
parts.append(para('Proxy units are fixed across the candidate pool. Environmental span is the mean max–min range of ten reference-bank-ranked context variables. A 300 km tree is not a 300 km travel route. These are distinct trade-offs, not a league table of landscape quality.', 'small'))

derived={}
for s in sets:
    sid=s['set_id']; singles=s['singles']; pairs=s['temporal_pairs']; m=s['metrics']
    labels=[x['label'] for x in singles]
    labels += [approved[p['pair_id']]['name']+' · '+phase for p in pairs for phase in ['before','after']]
    short=[(' / '.join(x['municipality']) if isinstance(x['municipality'],list) else x['municipality']) for x in singles]
    short += [approved[p['pair_id']]['name'].split(' — ')[0]+' '+phase for p in pairs for phase in ['before','after']]
    parts += [f'<section id="{sid}"><div class="eyebrow">{sid} · 6 + 2 × 2 = 10 exposures</div><h2>{esc(TITLES.get(sid,s["objective"]))}</h2>',para(PURPOSE.get(sid,''),'note')]
    roster=[]
    for i,x in enumerate(singles):
        roster.append([f'{i+1:02}',esc(x['label']),esc(coord(x['e'],x['n'])),esc(x['source']),esc(x['description'])])
    for j,p in enumerate(pairs):
        a=approved[p['pair_id']]
        roster.append([f'{7+j*2:02} / {8+j*2:02}',link('#T'+str(a['review_index']),a['name']),esc(coord(*a['before_lv95'])),'Apple / Apple',esc(a['visible_change'])])
    parts.append(table(['Exposure','Place','EPSG:2056 E / N','Archive source','Visible landscape / study contrast'],roster))
    core=[0,1,2,3,4,5,7,9]
    edges=[e for e in m['pair_design'] if e['a'] in core and e['b'] in core]
    names=complete['distance_columns']; arr=np.array([[e['distances'][k] for k in names] for e in edges])
    ranks=np.argsort(np.argsort(arr,axis=0),axis=0)/(len(arr)-1)
    rules=[('Closest content with more configuration difference',ranks[:,1]-ranks[:,0]),
           ('Closer environment with more visual-content difference',ranks[:,0]-ranks[:,2]),
           ('Closer visual content with more environment difference',ranks[:,2]-ranks[:,0])]
    contrast=[]; used=set()
    for title,score in rules:
        for idx in np.argsort(-score):
            if int(idx) not in used: used.add(int(idx));break
        e=edges[int(idx)]; contrast.append({'purpose':title,'a':e['a'],'b':e['b'],'distances':e['distances']})
    derived[sid]={'comparison_partners':contrast,'row_labels':labels}
    parts += ['<h3>What this combination tests</h3>',para('The following are the strongest relative comparison opportunities inside this set, selected from its eight-place core. “Closer” is relative to this set, not a claim that photographs are perceptually matched. Temporal before/after differences are considered separately.')]
    parts.append(table(['Comparison role','Two exposures','Content','Configuration','Current environment','Geographic prediction'],[[esc(e['purpose']),esc(short[e['a']]+' ↔ '+short[e['b']])]+[f"{e['distances'][k]:.3f}" for k in names] for e in contrast]))
    cr=s['conditional_random_singles_same_two_pairs']
    parts.append(para(f"Holding the same two temporal projects fixed, this set's balanced, configuration and environmental-coverage proxies exceed {cr['percentiles']['balanced']:.1f}%, {cr['percentiles']['configuration']:.1f}% and {cr['percentiles']['coverage']:.1f}% of {cr['count']} random feasible six-site selections. These are descriptive search benchmarks, not significance tests or validation on human outcomes.",'small'))
    if 'temporal_recipe_sensitivity' in s:
        recipe_rows=[['Original camera crops',f"{m['balanced']:.3f}",f"{m['configuration']:.3f}"]]
        for recipe, rm in s['temporal_recipe_sensitivity'].items():
            recipe_rows.append([esc(recipe.replace('_',' ')),f"{rm['balanced']:.3f}",f"{rm['configuration']:.3f}"])
        parts += ['<details><summary>Panorama sampling sensitivity</summary>',table(['Temporal scoring recipe','Balanced proxy','Configuration proxy'],recipe_rows),para('Only temporal endpoint profiles change in this sensitivity check; the six single profiles remain fixed. Small differences between whole-set rankings are not robust evidence of superiority. These recipes do not standardize or certify eventual field stimuli.'),'</details>']
    if joint:
        jr={r['profile_row']:r for r in joint['records']}
        rows=[]
        for lead, lr in joint['leads'].items():
            states={k:[] for k in ['joint','a_only','b_only','neither']}
            for exposure, row in enumerate(s['profile_rows']):
                states[jr[row]['leads'][lead]['state']].append(f'{exposure+1:02}')
            rows.append([esc(lead),esc(' / '.join(lr['caption_terms'][:3])),
                         esc('No resolved residual excess' if lr['category']=='no_resolved_tail_excess' else 'Residual-supported in reference bank')]+
                        [esc(', '.join(states[k])) or '—' for k in states])
        parts += ['<details><summary>Exact connection to the national conjunction findings</summary>',
                  para('Entries are exposure numbers. Joint means both frozen numerical conditions pass; A-only and B-only mean one passes. Caption terms are measured associations, not class names. Membership was computed on exact endpoint profiles, not inferred from photographs. This table is descriptive and was not a quota in the optimizer.'),
                  table(['Lead','Measured caption terms','National evidence','Joint','A only','B only','Neither'],rows),
                  para('Missing states are real gaps in this ten-image set. It cannot test every national conjunction. The human analysis must select a small primary comparison family rather than claim seven independent factorial tests.'),'</details>']
    parts.append('<h3>The six single-image locations</h3>')
    for i,x in enumerate(singles):
        partners=[short[e['b'] if e['a']==i else e['a']] for e in contrast if i in (e['a'],e['b'])]
        parts += [f'<article class="card"><span class="pill">Exposure {i+1:02}</span><h3>{esc(x["label"])}</h3>',para(x['description']),para('Comparison partner(s): '+('; '.join(partners) if partners else 'Contributes to the whole-set spread; see all-pair distances below.')+' Model nomination: '+x['nomination']['pattern_id']+' / '+x['nomination']['role']+'. This is a capture-average diagnostic, not a perceptual category.'),'<div class="photos">']
        for j,p in enumerate(x['photos']):
            parts.append(photo(p['path'],f"Archive context direction {j+1}; {x['source']}; {p.get('capture_date','')[:10]}; retained cells {p.get('n_usable','unknown')}",p.get('image_sha256')))
        parts += ['</div>',para(f"LV95 {coord(x['e'],x['n'])}. Retained support {100*x['retained_support_fraction']:.1f}%.",'small'),para(x['access_summary']),bullets(x['cautions']),'<p>'+maplink(x['e'],x['n'])+' · '+' · '.join(link(v['url'],v['label']) for v in x['access_evidence'])+'</p></article>']
    parts += ['<h3>The two temporal places in this set</h3>']
    for p in pairs:
        a=approved[p['pair_id']]
        parts.append('<p>'+link('#T'+str(a['review_index']),a['name']+' · view exact before/after panoramas and construction records')+'</p>')
    parts += ['<details><summary>All 45 dependent comparison rows</summary>',para('Ten exposures generate 45 pairwise distances; they do not generate 45 independent subjects or sites. The design calculation includes shared-image and shared-place covariance sensitivity.'),table(['A','B']+names,[[esc(short[e['a']]),esc(short[e['b']])]+[f"{e['distances'][k]:.5f}" for k in names] for e in m['pair_design']]),'</details>']
    replacements=[]
    for r in s['conditional_replacements']:
        slot=r['slot']; original=labels[slot] if slot<6 else approved[pairs[slot-6]['pair_id']]['name']
        for v in r['alternatives'][:2]:
            rid=v['replacement_id']; alt=all_singles.get(rid)
            name=alt['label'] if alt else approved.get(rid,{}).get('name',rid)
            replacements.append([esc(original),esc(name),f"{v['metrics']['balanced']:.3f}",f"{v['balanced_delta']:+.3f}"])
    parts += ['<details><summary>Conditional replacement options</summary>',para('Each replacement was evaluated with the other seven places fixed. Changing several slots requires a new whole-set calculation; the individual deltas cannot be added. For SET06, temporal swaps to Mols relax the fixed Hombrechtikon/Worben documentary-timing preference and are sensitivity alternatives, not replacements within that constraint.'),table(['Replace','With','New balanced proxy','Change'],replacements),'</details>', '<p>'+link(f'sets/{sid}.json','Complete numerical record, identities and sensitivity outputs')+'</p></section>']

parts += ['<section id="temporal"><div class="eyebrow">Geospatial evidence before visual confirmation</div><h2>Construction pairs</h2>',para('The geospatial screen evaluated 296 repaired same-provider panorama pairs at 81 places against 68,108 recent building-register records. A qualifying building point had to lie within 100 m of both camera positions, with its registered construction year strictly between the capture years. The main ranking sums known non-garage registered ground area, with count and camera displacement as tie-breaks. Results at 50 and 200 m test radius sensitivity.'),para('Garage records are separated: Hombrechtikon’s gross total includes an 1,888 m² underground garage, and Mols includes a 992 m² ancillary garage/parking record. Register point proximity and GAREA do not measure visible changed surface or net development. Project dates and exact panorama inspection supply separate evidence. One candidate pair per place was visually screened, ten reviewed in detail, and the three below inspected as full panoramas.','caution')]
for pid,a in approved.items():
    g=georec[pid]
    parts += [f'<article class="card" id="T{a["review_index"]}"><h3>{esc(a["name"])}</h3>',para(a['visible_change'],'note'),para(a['phase_confidence']),'<div class="photos">']
    for phase in ['before','after']:
        e=a['endpoints'][phase]
        parts.append(photo(e['panorama_path'],phase.upper()+' · '+e['date'][:10]+' · original full 4096 × 2048 panorama',e['panorama_sha256'],'pano'))
    parts += ['</div>',para(f"Before LV95 {coord(*a['before_lv95'])}; after {coord(*a['after_lv95'])}. Camera displacement {a['separation_m']:.2f} m. Same provider and camera category.",'small')]
    rows=[]
    for radius in ['50','100','200']:
        v=g['radius_metrics'][radius]['classification_groups']['known_non_garage']
        rows.append([radius+' m',str(v['shared_qualifying_egid_count']),f"{v['registered_ground_area_sum_m2']:,.0f} m²",f"{v['registered_dwellings_sum']:.0f}",esc(', '.join(map(str,v['registered_years'])))])
    parts.append(table(['Shared camera radius','Known non-garage records','Registered ground-area sum','Registered dwellings','Registered years'],rows))
    parts.append(para(a['extent_interpretation']))
    parts.append(table(['Independent evidence','What it establishes'],[[link(e['url'],e['publisher_role']),esc(e['finding'])+' '+esc(e['scope'])] for e in a['independent_project_evidence']]))
    parts += [bullets(a['confounds']),'<details><summary>Aligned horizontal views for visual inspection</summary><div class="photos">']
    for j in range(4):
        for phase in ['before','after']:
            p=a['endpoints'][phase]['horizontal_faces'][j]
            parts.append(photo(p['path'],f"{phase.capitalize()} · yaw {p['yaw']}° · fixed 90° horizontal face",p['sha256']))
    parts += ['</div></details>',para('Field constraint: these archive cameras were on roads. A safe legal stationary recapture position has not been certified; the exact scene is bound, but moving the recording point requires a new framing check. Historical exposure permits construction comparison; it cannot isolate construction from seasonal, lighting, traffic and other temporal changes.'),'<p>'+maplink(*a['before_lv95'])+'</p></article>']

parts += ['<section id="methods"><h2>What was optimized, and why</h2>',para('All ten endpoints are used jointly. Four distance columns describe visual content, visual configuration, current environmental context and the frozen geographic prediction. Content/configuration are recovered in the correct inverse-rotation basis; the last 64 released coordinates are not treated as the configuration block. Environmental ranks use a fixed reference bank. Exact geographic predictions were recovered from the frozen model for these places only, without fitting a new model or rescanning the national image corpus.'),para('The balanced criterion maximizes the weakest nuisance-adjusted direction of this four-column distance design, using the worse result across all ten endpoints and the eight-place after-endpoint core. This prevents a set from looking informative only because two old/new pairs duplicate location context. Covariance scenarios account for shared images and shared places; source mismatch and capture-year gap are additional nuisance terms. The configuration objective isolates configuration information conditional on the other columns. Environment and compactness options impose explicit floors rather than promising every objective can be maximized at once.'),para('The completed search used 58 visually reviewed single locations after five explicit exclusions, and three exact construction pairs. The universe of possible Swiss coordinates remains the canonical corpus; this bounded pool is not a national optimum. Sequential whole-slot exchanges and multiple starts find competitive sets without proving a global optimum. All 45 comparisons are reported, with fixed-pair random benchmarks and conditional replacements.'),para('This design supports tests of whether human similarity, attention, gaze, affect and familiarity correspond to different measured structures. It does not assume that high model separation predicts a large EEG response, desirable landscape quality, or a validated signature. Actual information gain and participant/sample-size planning require a response model and variance estimates; those have not been invented here. Two construction projects also cannot estimate a general population effect of construction.','caution'),'<h3>Connection to the latest national analysis</h3>',para('The single-site pool was nominated from seven recent national conjunction leads, including residual-supported recurrence and a no-resolved-residual comparison. They supply hypotheses and counterexamples; no conjunction was reclassified as human meaning. The full exact endpoint context is supplied in NATIONAL_CONJUNCTION_CONTEXT.json. A site’s nomination is a capture-average role; individual viewing directions can have different states. The set design uses continuous distances, so it does not promise factorial coverage of every conjunction.'),'<h3>Literature and design precedents</h3>']
refs=[('https://pubmed.ncbi.nlm.nih.gov/20028226/','Cavagnaro et al. (2010)','Expected-information design depends on specified competing models and likelihoods. Here, design-matrix separation is a transparent proxy, not a claim to compute expected human information.'),
      ('https://pubmed.ncbi.nlm.nih.gov/25111580/','Westfall et al. (2014)','Participants and stimuli both limit precision. Ten exposures and repeated comparisons must not be treated as independent stimulus replication.'),
      ('https://elifesciences.org/articles/82566','Schütt et al. (2023)','Representational comparisons require inference that respects both subject and stimulus sampling. This motivates reporting dependent distance rows and covariance sensitivity.'),
      ('https://arxiv.org/html/2211.15053v1','Golan et al. (2022)','Stimulus sets can be designed to distinguish competing representations. This is a methodological precedent, not empirical validation of these Swiss sites.'),
      ('https://www.frontiersin.org/journals/psychiatry/articles/10.3389/fpsyt.2018.00317/full','Olszewska-Guizzo et al. (2018)','Landscape-video EEG precedent; its fixed-gaze protocol does not validate free exploration of panoramas.'),
      ('https://www.frontiersin.org/journals/human-neuroscience/articles/10.3389/fnhum.2012.00278/full','Plöchl et al. (2012)','Eye movements contribute both artifacts and neural responses, so free-viewing attention and EEG cannot be interpreted as if gaze were fixed.'),
      ('https://www.sciencedirect.com/science/article/pii/S0169204622002997','Bazrafshan et al. (2023)','Swiss 360° park-exposure precedent supports retaining person–place familiarity and affect; its exposure duration and physiological measures do not supply power for this study.')]
parts.append(table(['Source','Consequence for this selection'],[[link(u,l),esc(t)] for u,l,t in refs]))
parts += ['<h3>What remains before participant use</h3>',bullets(['Choose among complete sets; independent alternatives are retained with their full trade-offs.', 'Reconnoitre a safe stationary position for each selected single site, especially roads, steep mountain paths and private entrances. Exact coordinate nomination is not recording permission.', 'Recapture the six single exposures consistently and bind the actual stimulus files. Re-evaluate their coordinates in the frozen model before freezing presentation; archive means do not score an unseen new panorama.', 'Retain the two archival construction pairs with their dates and source identities. Mols needs stronger construction-phase confirmation if a strict independently verified pre-groundbreak condition is required.', 'Counterbalance image order and temporal order, and preserve planned attention, EEG, perception, affect and familiarity measurements. Avoid presenting construction histories before uninformed perceptual judgements.', 'Preregister primary human comparisons and uncertainty analysis after the acquisition/quality pilot. A pilot can check recordings and nuisance variance without requiring the expected perceptual result to justify a site.']),'<p>'+link('sets/COMPLETE_SETS.json','Bound whole-set calculation')+' · '+link('temporal/GEOSPATIAL_RANKED_TEMPORAL_POOL.json','All geospatial candidate scores')+' · '+link('temporal/CONSTRUCTION_PHOTO_AUDIT.json','Photographic and construction audit')+' · '+link('geography/DONE.json','Exact frozen geographic prediction receipt')+' · '+link('NATIONAL_CONJUNCTION_CONTEXT.json','National conjunction context')+'</p></section>']
parts.append('<footer>Local evidence report. Original photographs copied without alteration. No public deployment, new representation fit, cloud spend, or geometry job. Browser rendering was not certified; local paths, hashes, counts and numerical outputs are checked separately.</footer></main></html>')
out=OUT/'SET_OPTIONS.html'
out.write_text('\n'.join(parts))
record={'schema':'human-study-set-report-v1','created_at':datetime.now(timezone.utc).isoformat(),
        'report':str(out),'report_sha256':sha(out),'sets':[s['set_id'] for s in sets],
        'comparison_interpretations':derived,'copied_original_photographs':copied,
        'inputs':{str(p.relative_to(OUT)):sha(p) for p in [OUT/'sets/COMPLETE_SETS.json',OUT/'temporal/CONSTRUCTION_PHOTO_AUDIT.json',OUT/'temporal/GEOSPATIAL_RANKED_TEMPORAL_POOL.json']},
        'render_verified':False,'no_image_modification':True}
(OUT/'REPORT_RECEIPT.json').write_text(json.dumps(record,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
print(json.dumps({'report':str(out),'sets':len(sets),'original_images':len(copied),'bytes':out.stat().st_size}))
