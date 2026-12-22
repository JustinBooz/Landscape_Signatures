#!/usr/bin/env python3
"""Illustrate audited SET06 coverage revisions; never changes the original set."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import html
import json
import shutil
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'outputs/human_study_20261001'
OUT=BASE/'urban_revision_20261014'
OLD=BASE/'set_design_10_20261013'
MEDIA=OUT/'media'; MEDIA.mkdir(exist_ok=True)
read=lambda p:json.loads(Path(p).read_text())
esc=lambda x:html.escape(str(x))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
copied={}

def link(url,label):return f'<a href="{esc(url)}">{esc(label)}</a>'
def para(text,cls=''):return f'<p class="{cls}">{esc(text)}</p>'
def table(headers,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join(f'<th>{esc(x)}</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{x}</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def photo(p,caption,expected=None):
    p=Path(p); digest=sha(p)
    if expected:assert digest==expected
    dest=MEDIA/(digest[:20]+p.suffix.lower())
    if not dest.exists():shutil.copyfile(p,dest)
    assert sha(dest)==digest
    rel=dest.relative_to(OUT).as_posix();copied[str(p)]={'path':rel,'sha256':digest}
    return f'<figure><a href="{rel}"><img src="{rel}" loading="lazy" alt="{esc(caption)}"></a><figcaption>{esc(caption)}</figcaption></figure>'
def city(s):return ' / '.join(s['municipality']) if isinstance(s['municipality'],list) else s['municipality']

def main():
    base=read(OLD/'sets/SET06.json')
    comparison=read(OUT/'sets/URBAN_REVISION_COMPARISON.json')
    assets=read(OUT/'assets/ASSETS.json')
    profiles=np.load(assets['arrays']['profiles.npy']['path'])
    env=np.load(assets['arrays']['environment_raw10.npy']['path'])
    audit=read(OUT/'CANDIDATE_COVERAGE_AUDIT.json')
    audits={r['capture_id']:r for r in audit['records']}
    audits.update({r['capture_id']:r for r in read(OUT/'URBAN_PHOTO_AUDIT.json')['records']})
    streets=read(OUT/'STREET_ACCESS.json') if (OUT/'STREET_ACCESS.json').exists() else {}
    # Exact road labels remain separately sourced; immutable asset labels are retained.
    street_records={r['capture_id']:r for r in streets.get('records',[])}
    bfs=read(OUT/'BFS_EDGE_CONTEXT.json')
    assert bfs['complete'] and sha(bfs['source']['path'])==bfs['source']['sha256']
    names=['ROBUST_URBAN_EDGE_KEEP_LAKE_FOREST','TWO_URBAN_EDGE_KEEP_LAKE_FOREST','ZURICH_EDGE_KEEP_LAKE_FOREST']
    variants=[]; seen=set()
    for name in names:
        p=OUT/'sets'/f'{name}.json'
        if not p.exists():continue
        s=read(p);key=tuple(s['single_capture_ids'])
        if key in seen:continue
        seen.add(key);s['display_id']='SET06'+chr(65+len(variants));s['record_path']=p;variants.append(s)
    assert variants
    temporal_audit=read(OLD/'temporal/CONSTRUCTION_PHOTO_AUDIT.json')
    temporal={r['pair_id']:r for r in temporal_audit['records']}
    national=read(OLD/'NATIONAL_CONJUNCTION_CONTEXT.json')
    for lead in national['leads'].values():assert sha(lead['evidence']['path'])==lead['evidence']['sha256']
    parts=['''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SET06 | Urban and peri-urban revisions</title><style>
    :root{--ink:#21352d;--muted:#5e6b65;--paper:#f7f6f1;--line:#d6ddd5;--green:#244e40}*{box-sizing:border-box}body{font:16px/1.55 system-ui,sans-serif;color:var(--ink);background:var(--paper);margin:0}main{max-width:1400px;margin:auto;padding:40px 32px 90px}h1{font-size:clamp(30px,4vw,52px);line-height:1.12;max-width:1000px}h2{font-size:29px;margin:32px 0 12px}h3{font-size:21px}a{color:var(--green);text-underline-offset:3px}.eyebrow{text-transform:uppercase;font-size:12px;letter-spacing:.12em}.lead,.note{padding:16px 20px;background:#e4ede5;border-left:4px solid var(--green)}.caution{padding:15px;background:#f2e8d6;border-left:4px solid #9a7138}.small{font-size:13px;color:var(--muted)}nav{display:flex;flex-wrap:wrap;gap:10px}nav a{border:1px solid var(--line);padding:8px 14px;text-decoration:none}section{border-top:2px solid var(--line);margin-top:30px;padding-top:12px;scroll-margin-top:20px}article{background:white;border:1px solid var(--line);padding:20px;margin:20px 0}table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:left;vertical-align:top;border-bottom:1px solid var(--line);padding:11px}th{background:#e7ece5}.scroll{overflow-x:auto}.photos{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}figure{margin:0}img{width:100%;height:auto;max-height:340px;object-fit:contain;background:#edf1eb;display:block}figcaption{font-size:12px;color:var(--muted);padding:5px 0 12px}summary{cursor:pointer;font-weight:600}details{margin:18px 0}.pill{display:inline-block;padding:3px 10px;background:#e7ece5;border-radius:20px;font-size:12px}li{margin:5px 0}@media(max-width:650px){main{padding:22px 14px}.photos{grid-template-columns:1fr}article{padding:13px}}@media print{nav{display:none}section{break-before:page}img{max-height:220px}}
    </style></head><body><main><div class="eyebrow">Swiss Landscape Signatures · 14 October 2026</div><h1>Keep the temporal pairs. Add the missing city and settlement-edge conditions.</h1>''']
    parts += [para('SET06 remains the baseline you endorsed. These revisions keep its exact Hombrechtikon and Worben temporal pairs, its lake and wooded hillside, and the ten-image budget. Each changes two of the six single locations.','lead'),para('The added sites are selected as parts of complete sets. City streets supply dense built enclosure; the settlement–farmland edge supplies mixed built/open conditions independently of the construction-change arm. Those are environmental and photographic sampling roles, not predictions of attention, affect or preference.'),'<nav>'+''.join(link('#'+s['display_id'],s['display_id']+' · '+' + '.join(city(x) for x in s['changes_from_SET06']['added'])) for s in variants)+link('#temporal','Unchanged temporal pairs')+link('#methods','Evidence and limitations')+'</nav>']
    parts += ['<h2>Choose the trade-off</h2>',para('The first option maximizes the worst balanced proxy across the three existing temporal-image scoring recipes, subject to keeping the lake, forest and two new setting types. The other options show primary-score and Zürich-specific alternatives when distinct. This is an exploratory design revision prompted by your coverage concern; it is not a preregistered hypothesis test or estimated human statistical power.')]
    metric_rows=[]
    for label,s in [('Original SET06',base)]+[(s['display_id'],s) for s in variants]:
        m=s['metrics']; recipes=s['temporal_recipe_sensitivity']; worst=min(m['balanced'],*(v['balanced'] for v in recipes.values()))
        metric_rows.append([esc(label),f"{m['balanced']:.3f}",f"{worst:.3f}",f"{m['configuration']:.3f}",f"{100*m['coverage']:.1f}%",f"{m['field_mst_km']:.0f} km"])
    parts.append(table(['Set','Balanced proxy ↑','Worst of 3 recipes ↑','Configuration proxy ↑','Environment rank span ↑','Straight-line tree ↓'],metric_rows))
    parts.append(para('All scores use the original fixed distance scales. Environment span is the average range of ten reference-bank-ranked variables, not percentage of Switzerland represented. The straight-line tree measures spatial spread, not a fieldwork route. Recipe sensitivity changes only the four temporal endpoint profiles; it does not certify the six future single panoramas.','small'))
    baseline_ids=set(base['single_capture_ids']); baseline_pairs=base['pair_ids'];membership={}
    for s in variants:
        sid=s['display_id'];assert s['pair_ids']==baseline_pairs and len(s['single_ids'])==6 and s['exposure_count']==10
        assert {84876,125063}<=set(s['single_capture_ids'])
        parts += [f'<section id="{sid}"><div class="eyebrow">{sid} · six singles + two temporal pairs</div><h2>'+esc(' + '.join(city(x) for x in s['changes_from_SET06']['added']))+'</h2>',para('Replace '+', '.join(city(x) for x in s['changes_from_SET06']['removed'])+' with '+', '.join(city(x) for x in s['changes_from_SET06']['added'])+'. Retain '+', '.join(city(x) for x in s['singles'] if x['capture_id'] in baseline_ids)+'. Both temporal pairs stay exactly the same.','note')]
        if 197716 in s['single_capture_ids']:
            parts.append(para('La Chaux-de-Fonds gives continuous multi-storey street fronts, ground-floor commerce, traffic and trees. Its Jura elevation is an additional context difference, so the set does not isolate an urban-versus-rural causal effect.'))
        if 90751 in s['single_capture_ids']:
            parts.append(para('Zürich offers a lowland city street with multi-storey housing and a more enclosed streetscape. Its proximity to Rifferswil is useful for geographic comparison, but it is not a controlled match for familiarity, sound, traffic or architecture.'))
            parts.append(para('The Zürich archive is May 2022, whereas the other singles are late-summer 2021. The calculation includes acquisition-year nuisance terms, but this does not remove seasonal or year-specific visual differences. Comparable field acquisition remains necessary.','small'))
        parts.append(para('Rifferswil is a photographed village–farmland interface within a municipality officially classified as low-density periurban and in Zürich’s agglomeration belt (BFS 2020 typology, municipal state January 2026). Its separate three-category urban/rural label is rural. These compatible classifications are kept explicit; this site does not represent every suburban or industrial-fringe condition.'))
        rows=[]
        for i,x in enumerate(s['singles']):
            added=x['capture_id'] not in baseline_ids
            rows.append([f'{i+1:02}',esc(city(x)),esc('Added' if added else 'Retained'),esc(x['description'])])
        for j,p in enumerate(s['temporal_pairs']):
            rows.append([f'{7+2*j:02} / {8+2*j:02}',link('#temporal',p['municipality']),'Unchanged pair',esc(temporal[p['pair_id']]['visible_change'])])
        parts.append(table(['Exposure','Place','Status','Landscape / study role'],rows))
        labels=[city(x) for x in s['singles']]+[p['municipality']+' '+phase for p in s['temporal_pairs'] for phase in ['before','after']]
        core={0,1,2,3,4,5,7,9}; edges=[e for e in s['metrics']['pair_design'] if e['a'] in core and e['b'] in core]
        names4=list(edges[0]['distances'])
        matrix=np.array([[e['distances'][k] for k in names4] for e in edges])
        ranks=np.argsort(np.argsort(matrix,axis=0),axis=0)/(len(edges)-1)
        contrast=[];used=set()
        for title,score in [('Closer content / more different configuration',ranks[:,1]-ranks[:,0]),('Closer environment / more different visual content',ranks[:,0]-ranks[:,2]),('Closer content / more different environment',ranks[:,2]-ranks[:,0])]:
            selected=next(int(j) for j in np.argsort(-score) if int(j) not in used);used.add(selected);e=edges[selected]
            contrast.append([esc(title),esc(labels[e['a']]+' ↔ '+labels[e['b']])]+[f"{e['distances'][k]:.3f}" for k in names4])
        parts += ['<details><summary>Comparison opportunities within this complete set</summary>',para('Relative comparisons among the eight distinct places using the after endpoints. These are descriptive rank contrasts within this set; they do not establish perceptual equivalence or causal matching.'),table(['Role','Places']+names4,contrast),'</details>']
        parts.append('<details><summary>Full recipe sensitivity and numerical cost</summary>')
        rrows=[]
        for recipe,m in [('Original camera crops',s['metrics'])]+list(s['temporal_recipe_sensitivity'].items()):
            old=base['metrics'] if recipe=='Original camera crops' else base['temporal_recipe_sensitivity'][recipe]
            rrows.append([esc(recipe),f"{m['balanced']:.3f}",f"{100*(m['balanced']/old['balanced']-1):+.1f}%",f"{m['configuration']:.3f}"])
        parts += [table(['Temporal score recipe','Balanced proxy','Change vs original SET06','Configuration proxy'],rrows),para('The loss in balanced separation is a real trade-off. Broader photographic coverage does not improve every numerical criterion; neither criterion estimates human benefit.'),'</details>']
        # Reapply already frozen conjunction definitions to exact existing scores.
        states={}; nrows=[]
        for name,lead in national['leads'].items():
            bins={k:[] for k in ['joint','a_only','b_only','neither']}
            for i,row in enumerate(s['profile_rows']):
                passed=[bool(profiles[row,c['axis']] >= c['threshold']) if c['comparison']=='>=' else bool(profiles[row,c['axis']]<=c['threshold']) for c in lead['conditions']]
                state='joint' if all(passed) else 'a_only' if passed[0] else 'b_only' if passed[1] else 'neither'
                bins[state].append(f'{i+1:02}')
            states[name]=bins
            nrows.append([esc(name),esc(' / '.join(lead['caption_terms'][:3]))]+[', '.join(bins[k]) or 'None' for k in bins])
        membership[sid]=states
        parts += ['<details><summary>Connection to the existing national findings</summary>',para('Exact capture-mean membership in the seven previously bound numerical conjunctions. These are exposure numbers, not semantic classes. Urban candidates were added to correct setting coverage, not because a conjunction certified urban landscape meaning.'),table(['Lead','Measured associated caption terms','Joint','A only','B only','Neither'],nrows),'</details>']
        for i,x in enumerate(s['singles']):
            cid=x['capture_id'];isnew=cid not in baseline_ids
            if not isnew:parts.append('<details><summary>'+esc(f'Retained exposure {i+1:02} · {city(x)}')+'</summary>')
            street=street_records.get(cid)
            label=street['location_description'] if street else x['label']
            parts += [f'<article><span class="pill">Exposure {i+1:02} · '+('Added' if isnew else 'Retained')+'</span><h3>'+esc(label)+'</h3>',para(x['description']),'<div class="photos">']
            for j,p in enumerate(x['photos']):parts.append(photo(p['path'],f"Archive direction {j+1} · {x['source']} · {x['capture_dates'][0][:10]} · retained {p.get('n_usable','?')}/64 cells",p.get('image_sha256')))
            parts += ['</div>',para(f"EPSG:2056 E {x['e']:.1f}, N {x['n']:.1f}. Retained model support {100*x['retained_support_fraction']:.1f}%. Multiple preview directions still represent one planned exposure.",'small')]
            if isnew:
                v=env[x['profile_row']]
                parts.append(para(f"Measured 1,024 m context: building cover {100*v[0]:.1f}%; forest {100*v[5]:.1f}%; water {100*v[6]:.1f}%; population {v[9]:.1f} residents/ha; mean elevation {v[8]:.0f} m. Current prepared measurements do not establish historical change.",'small'))
            if street:
                parts += [para(street['access_interpretation'],'small'),'<p>'+link(street['query']['url'],'Official mapped street / road query at this exact point')+'</p>']
            parts += ['<ul>'+''.join('<li>'+esc(t)+'</li>' for t in x['cautions'])+'</ul>','<p>'+link(x['map_url'],'Exact Swiss map position')+'</p>','</article>']
            if not isnew:parts.append('</details>')
        parts += ['<p>'+link('sets/'+s['record_path'].name,'Complete computed set and all dependent distances')+'</p></section>']
    parts += ['<section id="temporal"><h2>The temporal pairs remain unchanged</h2>',para('The same exact before/after panorama identities, dates, camera coordinates and documented construction evidence from the accepted SET06 are preserved. These four exposures also contribute to the spatial comparison.')]
    for pid in base['pair_ids']:
        a=temporal[pid];parts += ['<article><h3>'+esc(a['name'])+'</h3>',para(a['visible_change']),'<div class="photos">']
        for phase in ['before','after']:
            p=a['endpoints'][phase];parts.append(photo(p['panorama_path'],phase.upper()+' · '+p['date'][:10]+' · original full panorama',p['panorama_sha256']))
        parts += ['</div>',para(a['phase_confidence']),'<p>'+link('../set_design_10_20261013/SET_OPTIONS.html#T'+str(a['review_index']),'Original geospatial construction evidence, project dates and aligned views')+'</p></article>']
    parts += ['</section><section id="methods"><h2>What changed in the selection</h2>',para('The original pool did not provide a clear dense-city streetscape. A bounded expansion nominated twelve additional locations from the existing 262,144-capture reference bank using high building-cover and population midranks, exact Swiss-window eligibility and geographic spacing. Eight were selected across providers; four additional Apple captures supplied source-matched alternatives. Exact supported photographs were then checked: seven show dense urban street fabric. These are not the only eligible urban sites in Switzerland.'),para(f"The frozen model supplied existing profiles for the twelve captures. Only their frozen geographic predictions were evaluated, once on CPU; no model was fitted. The search evaluated {comparison['exhaustive_attempted']['1']:,} one-single and {comparison['exhaustive_attempted']['2']:,} two-single replacements, with {comparison['categories']['TWO_URBAN_PERIURBAN']['feasible_substitutions']} feasible urban-plus-edge combinations. The lake-and-forest requirement was added after inspecting the first results, and the recipe-robust alternative after observing recipe sensitivity. These choices are explicitly exploratory."),para('The photographs establish visible morphology; municipality-level urban or peri-urban classifications describe a different scale. The Federal Statistical Office uses both settlement density and functional commuting relationships. A village-edge photograph alone does not prove peri-urban functional status.'),'<p>'+link('https://www.swissstats.bfs.admin.ch/data/webviewer/appId/ch.admin.bfs.swissstat/article/issue242122972000-04/package','Federal Statistical Office: urban character, agglomerations and statistical cities 2020')+'</p>']
    if streets:parts.append('<p>'+link('STREET_ACCESS.json','Exact-point official road evidence')+' · '+link('BFS_EDGE_CONTEXT.json','Verified periurban classifications and source rows')+' · '+link(bfs['source']['url'],'Official BFS typology table')+'</p>')
    parts += [para('Six spatial scenes and two changed places cannot support general causal estimates for every landscape type or separate urbanity from every source of variation. Ten exposures produce 45 dependent distances, not 45 independent observations; the eight-place after-endpoint core has 28. Shared-image/place covariance and source/year nuisances remain in the existing calculation. Field panoramas need their own scoring and acquisition checks. Environmental structure, attention, perception, EEG, affect and familiarity remain the study scope.','caution'),'<p>'+link('sets/URBAN_REVISION_COMPARISON.json','Full search comparison')+' · '+link('CANDIDATE_COVERAGE_AUDIT.json','Photographic coverage audit')+' · '+link('assets/ASSETS.json','Bound measurement inputs')+' · '+link('../set_design_10_20261013/SET_OPTIONS.html#SET06','Original SET06 preserved')+'</p></section></main></body></html>']
    output=OUT/'SET06_URBAN_OPTIONS.html';output.write_text('\n'.join(parts))
    receipt={'complete':True,'created_at':datetime.now(timezone.utc).isoformat(),'report':str(output),'report_sha256':sha(output),'code_sha256':sha(__file__),'variant_display_ids':{s['display_id']:s['variant_id'] for s in variants},'variant_bindings':{s['variant_id']:sha(s['record_path']) for s in variants},'baseline_sha256':sha(OLD/'sets/SET06.json'),'unchanged_pair_ids':base['pair_ids'],'national_membership':membership,'national_evidence_sha256':sha(OLD/'NATIONAL_CONJUNCTION_CONTEXT.json'),'photographs':copied,'counts':{'unique_photographs':len(copied),'variants':len(variants)},'limitations':['Static local report; browser rendering not verified','Candidate acquisition sets, not participant-ready stimuli','Search expansion is restricted and exploratory; no human-response optimum claim']}
    (OUT/'REPORT.json').write_text(json.dumps(receipt,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({'report':str(output),'variants':len(variants),'photos':len(copied)}))

if __name__=='__main__':main()
