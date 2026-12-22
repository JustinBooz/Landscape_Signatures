#!/usr/bin/env python3
"""Build a compact public page from the completed, fixed photographic review.

This generator copies only rendered contact sheets and an existing site font.
Public records are built from an explicit field allowlist, never by serializing
the private recovery report. It neither scores profiles nor publishes a site.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import html
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path('/media/jubooz/DISK_4/visual_analogue_dispersion_20261013')
RADII = [1, 5, 20, 50, 100]
SOURCES = ['Google', 'Mapillary', 'Mapillary', 'Apple', 'Wikimedia Commons',
           'Flickr', 'Mapillary', 'Mapillary']


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def esc(value):
    return html.escape(str(value), quote=True)


def capture(item, photos):
    cid = item.get('capture_id')
    if cid is None:
        return dict(capture_id=None, status='No counterpart at least 20 km from the query among its 32 nearest matches.')
    photo = photos[int(cid)]
    result = dict(capture_id=int(cid), e=float(item['capture_e']), n=float(item['capture_n']),
                  crs='EPSG:2056', source=SOURCES[int(item['source_code'])],
                  source_code=int(item['source_code']), supported_views=int(item['n_supported_views']),
                  canonical_views=int(item['n_canonical_views']),
                  retained_fraction=float(item['support_fraction']),
                  intact_view_fraction=float(item['intact_fraction']),
                  supported_cell_count=int(item['supported_cell_count']),
                  views=[dict(frame_id=int(v['global_index']), retained_patches=int(v['retained_patches']),
                              usable_bits_hex=v['usable_bits_hex'],
                              image_representation='original' if v['identity_status']=='identical' else 'equivalent corrected image')
                         for v in photo['views']])
    if 'rank' in item:
        result.update(rank=int(item['rank']), profile_distance=float(item['profile_distance']),
                      profile_distance_squared=float(item['profile_distance_squared']),
                      geographic_distance_km=float(item['geographic_distance_km']))
    return result


def public_data(source):
    review_dir = source / 'photo_review'
    receipt = read(review_dir / 'PHOTO_REVIEW.json')
    report = read(review_dir / 'REVIEW.json')
    raw = read(review_dir / 'REVIEW_INPUT.json')
    panel = read(source / 'PANEL.json')
    prepared = read(source / 'prepared/PREPARED.json')
    if not receipt.get('complete') or receipt['queries'] != 12 or panel['queries'] != 279:
        raise ValueError('Completed fixed12-query review and279-query panel required')
    if receipt['input_sha256'] != sha(review_dir / 'REVIEW_INPUT.json') or report['input_sha256'] != receipt['input_sha256']:
        raise ValueError('Review selection binding changed')
    if not prepared.get('complete') or panel['preparation_sha256'] != sha(source / 'prepared/PREPARED.json'):
        raise ValueError('Panel does not bind the completed reference preparation')
    for name, bound in raw['provenance'].items():
        if sha(source / name) != bound['sha256']:
            raise ValueError(f'Completed panel input changed: {name}')
    photos = {p['capture_id']: p for p in report['photos']}
    examples = []
    for index, query in enumerate(report['queries']):
        record = capture(query, photos)
        record.update(example=index+1, selection_group='lowest' if index < 3 else 'highest' if index < 6 else 'hash-selected',
                      score=float(query['dispersion_gt_20_km']),
                      separation_curve=[dict(distance_km=r, probability=float(query[f'dispersion_gt_{r}_km'])) for r in RADII],
                      mean_match_profile_distance=float(query['mean_match_distance']),
                      mean_pair_distance_km=float(query['mean_pair_distance_km']),
                      match_gain=float(query['match_gain']),
                      effective_reference_groups=float(query['effective_groups']),
                      matched_retained_fraction=float(query['reference_support_fraction']),
                      score_with16_matches=float(query['k16_dispersion_gt_20_km']),
                      score_with64_matches=float(query['k64_dispersion_gt_20_km']),
                      contact_sheet=f'images/example-{index+1:02d}.jpg')
        roles = ['Nearest match', 'Match 16', 'Match 32', 'First top 32 match at least 20 km from the query']
        record['counterparts'] = []
        for role, item in zip(roles, query['comparisons'][0]['candidates']):
            counterpart = capture(item, photos)
            counterpart['role'] = role
            record['counterparts'].append(counterpart)
        if len(record['counterparts']) != 4:
            raise ValueError('A selected counterpart role is missing')
        examples.append(record)
    if len({e['capture_id'] for e in examples}) != 12 or [e['capture_id'] for e in examples] != [q['capture_id'] for q in raw['queries']]:
        raise ValueError('Public examples differ from preselected review')
    return dict(schema='visual-analogue-public-examples-v1',
                measure='Geographic dispersion of 32 nearest observed full-profile matches, with equal total weight per recorded reference group and matched supported-view count.',
                score_definition='Probability that two weighted reference matches are more than 20 km apart. This concerns separation between the matches, not distance from the query.',
                selection='All twelve predetermined examples: three lowest and three highest 20 km scores among the 279-capture check, then six selected by a fixed capture-ID hash from the remainder. Image support did not filter selection.',
                limitations='A descriptive landscape-resemblance heuristic. Remaining masks sometimes admit non-exterior content or only one patch. The scalar alone cannot establish landscape meaning. Camera source, season, retained support and reference availability can affect matches.',
                panel=dict(captures=279, hash_selected_captures=256, existing_gallery_captures=23,
                           reviewed_queries=12, reference_captures=panel['reference_count'],
                           reference_half_rank_correlation=panel['reference_half_rank_correlation'],
                           reference_half_absolute_gap_median=panel['reference_half_absolute_gap_quantiles'][0],
                           reference_half_absolute_gap_p90=panel['reference_half_absolute_gap_quantiles'][1],
                           match_count_change_median=panel['k_sensitivity_quantiles'][1],
                           match_count_change_p90=panel['k_sensitivity_quantiles'][2]),
                photographs=dict(distinct_captures=receipt['unique_captures'], views=receipt['resolved_views'],
                                 unavailable_views=receipt['unavailable_views']),
                binding_hashes=dict(model=prepared['model'], prepared=sha(source/'prepared/PREPARED.json'),
                                    selected_review=receipt['input_sha256']), examples=examples)


CSS = '''@font-face{font-family:Areal;src:url("Areal.woff2") format("woff2");font-display:swap}*{box-sizing:border-box}html{color-scheme:dark;scroll-behavior:smooth}body{margin:0;background:#080808;color:#eae9e5;font-family:Areal,Arial,sans-serif;font-size:17px;line-height:1.5}main{max-width:1500px;margin:auto;padding:28px clamp(18px,4vw,60px) 80px}a{color:#b7d9cb;text-underline-offset:4px}a:focus-visible,summary:focus-visible{outline:3px solid #e8bb73;outline-offset:5px}header{max-width:980px;margin:38px 0 40px}h1{font-weight:400;font-size:clamp(34px,5vw,62px);line-height:1.08;letter-spacing:-.025em;margin:20px 0}h2{font-weight:400;font-size:clamp(25px,3vw,38px);line-height:1.15}h3{font-weight:400;font-size:23px;margin:0}p{max-width:880px}small,.muted{color:#aaa}.eyebrow{font-size:14px;color:#a4caba;letter-spacing:.06em;text-transform:uppercase}.notice{padding:16px 20px;background:#17130e;border-left:3px solid #c7a373;font-size:16px}.lead{border-top:1px solid #444;border-bottom:1px solid #444;padding:28px 0 32px;margin-bottom:38px}figure{margin:20px 0}img{width:100%;height:auto;display:block;background:#090909}figcaption{font-size:14px;color:#aaa;margin-top:8px}.score{font-size:42px;line-height:1;color:#badcca;font-variant-numeric:tabular-nums}.heading{display:flex;align-items:center;justify-content:space-between;gap:18px}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:30px 24px}.example {border-top:1px solid #444;padding-top:22px;min-width:0;scroll-margin-top:20px}.example p{font-size:15px;margin:8px 0}.example .score{font-size:32px}.group{font-size:13px;color:#aaa;letter-spacing:.04em;text-transform:uppercase}.support{color:#e7d3b4}.example figure{margin:16px 0}.example figcaption{font-size:13px}.method{margin-top:42px;border-top:1px solid #444;padding-top:20px}details{padding:14px 0}summary{cursor:pointer;font-size:18px}dl{display:grid;grid-template-columns:1fr 1fr;gap:8px 20px;max-width:800px}dt{color:#aaa}dd{margin:0;font-variant-numeric:tabular-nums}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:left;border-bottom:1px solid #333;padding:8px}th{font-weight:400;color:#bbb}footer{margin-top:44px;color:#999;font-size:14px}nav{display:flex;gap:16px;flex-wrap:wrap;font-size:15px}.skip{position:absolute;left:-9999px}.skip:focus{left:12px;top:12px;background:#111;padding:12px}@media(max-width:820px){.grid{grid-template-columns:1fr}.score{font-size:34px}main{padding-top:20px}dl{grid-template-columns:1fr}dd{margin-bottom:8px}}'''


def table(record):
    rows = []
    for item in record['counterparts']:
        if item['capture_id'] is None:
            rows.append(f'<tr><td>{esc(item["role"])}</td><td colspan="3">None among the 32 nearest matches</td></tr>')
        else:
            rows.append(f'<tr><td>{esc(item["role"])}</td><td>{item["capture_id"]}</td><td>{item["profile_distance"]:.3f}</td><td>{item["geographic_distance_km"]:.1f}km</td></tr>')
    return '<div class="scroll"><table><caption class="muted">The four predetermined counterpart roles</caption><thead><tr><th scope="col">Role</th><th scope="col">Capture</th><th scope="col">Profile distance</th><th scope="col">From query</th></tr></thead><tbody>'+''.join(rows)+'</tbody></table></div>'


def figure(record, lead=False):
    label=f'All supported photographic views for example {record["example"]}, capture {record["capture_id"]}, and its four selected counterpart roles; retained patch grids appear below each view.'
    eager='eager' if lead else 'lazy'
    return f'<figure><a href="{record["contact_sheet"]}" aria-label="Enlarge photographs for capture {record["capture_id"]}"><img src="{record["contact_sheet"]}" loading="{eager}" width="2100" height="710" alt="{label}"></a><figcaption>Select the image to enlarge it. All supported views are shown; small grids mark the retained locations in the model crop. Full context photographs can include excluded content.</figcaption></figure>'


def page(data):
    lead=next(x for x in data['examples'] if x['capture_id']==302663)
    examples=[]
    for item in data['examples']:
        group={'lowest':'Three lowest scores','highest':'Three highest scores','hash-selected':'Six fixed-hash examples'}[item['selection_group']]
        support=f'{100*item["retained_fraction"]:.1f}% of patches retained across {item["supported_views"]} supported view'+('s' if item['supported_views']!=1 else '')
        if item['supported_cell_count']==1:
            support='Only one image patch contributes to this profile. Its high score cannot be read as whole-landscape similarity.'
        examples.append(f'<article class="example" id="example-{item["example"]}"><p class="group">{group}</p><div class="heading"><h3>Example {item["example"]}</h3><span class="score" aria-label="20 km dispersion score {item["score"]:.3f}">{item["score"]:.3f}</span></div><p class="muted">Capture {item["capture_id"]} · {esc(item["source"])}</p><p class="support">{support}</p>{figure(item)}<details><summary>Match distances and image support</summary>{table(item)}<p>Lower profile distance means closer in the existing landscape representation. The four roles can include the same capture. Score with 16 matches: {item["score_with16_matches"]:.3f}; with 64: {item["score_with64_matches"]:.3f}.</p></details></article>')
    p=data['panel']
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>See what the map compares · Landscape Signatures</title><meta name="description" content="Twelve predetermined photographic examples show where the model finds similar visual profiles and how widely those matches are distributed."><style>{CSS}</style></head><body><a class="skip" href="#all-examples">Skip to all twelve examples</a><main><nav aria-label="Page navigation"><a href="https://landscape-signatures.com/#/atlas?layers=current-resemblance">Back to the Atlas</a><a href="#all-examples">All twelve examples</a><a href="#calculation">How the score is calculated</a><a href="examples.json">Measurements</a></nav><header><p class="eyebrow">Photographs behind the map</p><h1>See what the map compares.</h1><p>The model finds photographs with similar visual profiles, then measures how widely their locations are spread. A higher score means that the selected matches are distributed across more distant places.</p><p class="notice">Some remaining masks admit non-exterior content or only a single patch. Those records can produce misleadingly high scores. The number alone cannot establish landscape meaning; inspect the photographs and their retained support.</p></header><section class="lead" aria-labelledby="lead-heading"><div class="heading"><h2 id="lead-heading">An example with complete image support</h2><span class="score">{lead['score']:.3f}</span></div><p>Capture 302663 and the illustrated matches each contribute four fully retained views. Its matches at ranks 1, 16 and 32 lie {lead['counterparts'][0]['geographic_distance_km']:.1f}, {lead['counterparts'][1]['geographic_distance_km']:.1f} and {lead['counterparts'][2]['geographic_distance_km']:.1f} km away. All are Apple captures; this example does not establish agreement across camera sources.</p>{figure(lead,True)}<p class="muted">This is example 11 in the complete predetermined selection below. Its score 0.883 concerns separation between the 32 matched locations, not the three distances from this photograph.</p></section><section id="all-examples" aria-labelledby="examples-heading"><h2 id="examples-heading">All twelve selected examples</h2><p>From a fixed check of 279 captures: the three lowest scores, the three highest, and six more selected by a fixed ID-based rule before viewing images. No example was removed because of poor image support. Every selected counterpart was recovered: {data['photographs']['distinct_captures']} distinct captures and {data['photographs']['views']} constituent views.</p><div class="grid">{''.join(examples)}</div></section><section class="method" id="calculation"><h2>What the score means</h2><p>Each photograph is compared in all 2,112 coordinates of the existing landscape model. Its 32 nearest reference captures must have the same number of supported views; the photograph itself and its known acquisition group are excluded. Repeated matches from the same recorded group share one group’s weight.</p><p>The score is the chance that two draws from these weighted matches are more than 20 km apart. A value near zero means those matches lie close together. A high value means they are geographically dispersed. This is a practical indicator of visual recurrence, not proof that people experience the places as interchangeable.</p><p>The reference contains {p['reference_captures']:,} actual captures sampled geographically. A 250 m grid helps select reference photographs; it does not average their profiles or define the points displayed on the map. Mask coverage, camera source, season and the available reference photographs can still affect the result.</p><details><summary>How sensitive was the fixed check?</summary><p>These checks describe the 279 selected captures, not a representative estimate of national accuracy.</p><dl><dt>Ranking agreement between two reference halves</dt><dd>{p['reference_half_rank_correlation']:.3f} Spearman correlation</dd><dt>Median score difference between reference halves</dt><dd>{p['reference_half_absolute_gap_median']:.3f}</dd><dt>90th-percentile difference between reference halves</dt><dd>{p['reference_half_absolute_gap_p90']:.3f}</dd><dt>Median largest change when using 16 or 64 matches instead of 32</dt><dd>{p['match_count_change_median']:.3f}</dd><dt>90th-percentile largest change</dt><dd>{p['match_count_change_p90']:.3f}</dd></dl><p>These variations are sensitivity diagnostics, not confidence intervals. The photographs remain necessary for interpretation.</p></details></section><footer><a href="overview.jpg">View the full contact-sheet overview</a> · <a href="examples.json">Download the selected measurements</a><p>Photographs retain their original provider attribution. Retained-cell diagrams describe the model crop and are shown separately from the full context images.</p></footer></main></body></html>'''


def build(source=SOURCE, output=None):
    source=Path(source)
    output=Path(output) if output else source/'public_examples'
    data=public_data(source)
    output.mkdir(parents=True,exist_ok=True)
    (output/'images').mkdir(exist_ok=True)
    review=read(source/'photo_review/PHOTO_REVIEW.json')
    for item, rel in zip(data['examples'],review['contacts']):
        origin=source/'photo_review'/rel
        destination=output/item['contact_sheet']
        shutil.copyfile(origin,destination)
        item['contact_sha256']=sha(destination)
    shutil.copyfile(source/'photo_review/contact_overview.jpg',output/'overview.jpg')
    shutil.copyfile(ROOT/'webapp_v2/assets/fonts/Areal.woff2',output/'Areal.woff2')
    raw=json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    rendered=page(data)
    for text in [raw,rendered]:
        for forbidden in ['/home/','/media/','capture_key','archive','raw_member','embedding_file','20261013','2026-10-13']:
            if forbidden in text:
                raise ValueError(f'Private field or date leaked into public output: {forbidden}')
    (output/'examples.json').write_text(raw)
    (output/'index.html').write_text(rendered)
    result=dict(complete=True,examples=len(data['examples']),captures=data['photographs']['distinct_captures'],
                views=data['photographs']['views'],files=len(list(output.rglob('*')))-1,
                bytes=sum(p.stat().st_size for p in output.rglob('*') if p.is_file()),
                html_sha256=sha(output/'index.html'),data_sha256=sha(output/'examples.json'))
    print(json.dumps(dict(output=str(output),**result)),flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=SOURCE)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    build(args.source,args.output)
