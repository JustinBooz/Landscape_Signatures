"""Build the current Discoveries essay from the frozen multilevel model.

All figures and photographic profiles identify the current model. Earlier
sparse-atom reports remain in their archival locations, never linked here as
current findings. No scientific model is fitted by this presentation builder.
"""
from pathlib import Path
import hashlib
import html
import json
import shutil
from findings_current_assets import package_findings_figures, MODEL

ALIASES={'character':'directions','geography':'geography','scale':'scale','resemblance':'resemblance'}


def atlas_link(layer='current-regions', centre=None, width=360, **settings):
    from urllib.parse import urlencode
    e,n=centre or (2660000,1190000)
    query={'layers':'imagery,'+layer,'e':e,'n':n,'width':width,'ce':e,'cn':n,'cw':width,
           'oi':70,'ocr':95,'m_cut':20,**settings}
    return '/#/atlas?'+urlencode(query)


def ranking_cards(rankings):
    cards=[]
    for row in rankings:
        link=atlas_link('current-axis',row['centre'],(row['width_m'] or 360000)/1000,m_axis=row['axes'][0]['axis'])
        bars=''.join(f'<li><a href="/atlas/direction-profiles/?axis={a["axis"]}" target="_blank" rel="noopener">Direction {a["axis"]}</a><span class="rank-track"><span style="width:{100*a["share"]/.2:.2f}%"></span></span><b>{100*a["share"]:.1f}%</b></li>' for a in row['axes'])
        cards.append(f'<article class="ranking-card"><h3>{html.escape(row["name"])}</h3><ol>{bars}</ol><a class="text-link" href="{html.escape(link)}" target="_top">Explore these directions ↗</a></article>')
    return ''.join(cards)


def scale_cards(receipt):
    scopes=receipt['scopes']
    maximum=1.1*max(scope['directions'][axis]['std'] for scope in scopes.values() for axis in ('3','4'))
    cards=[]
    for key in ('national','zurich15','zurich5'):
        scope=scopes[key]
        rows=[]
        for axis in ('3','4'):
            direction=scope['directions'][axis]
            spread=100*direction['std']/maximum
            share=100*direction['share_of_all_2112_directions']
            rows.append(f'<div class="spread-row spread-axis-{axis}" aria-label="Direction {axis}: {share:.1f}% of total variance; standard deviation {direction["std"]:.3f}"><span>Direction {axis}</span><span class="spread-track"><i class="spread-zero"></i><i class="spread-range" style="width:{spread:.2f}%"></i></span><strong>{share:.1f}%</strong></div>')
        ticks=f'<span>−{maximum:.3f}</span><span>0</span><span>+{maximum:.3f}</span>'
        cards.append(f'<article class="scale-card"><h3>{html.escape(scope["label"])}</h3><p>{scope["occupied_500m_areas"]:,} photographed areas</p>{"".join(rows)}<div class="spread-ticks"><span></span><span>{ticks}</span><span></span></div></article>')
    return ''.join(cards)


def leading_map_cards(receipt):
    cards=[]
    for key,place in [('national','Switzerland'),('zurich15','Zürich · 15 km'),('zurich5','Zürich · 5 km')]:
        item=receipt['maps'][key]
        axis=item['direction']
        path='/discoveries/assets/'+item['file']
        alt=f'Observed Direction {axis} scores at photographed locations in {place}'
        if key!='zurich5': alt+='; the light outline marks the next view'
        toggle=''
        if key=='zurich5':
            compare=receipt['same_footprint_comparison']
            assert compare['direction']==1 and compare['bounds_lv95']==item['bounds_lv95']
            compare_path='/discoveries/assets/'+compare['file']
            toggle=f'<button type="button" class="leading-map-toggle" data-leading-map-toggle data-comparison-src="{compare_path}?v={compare["sha256"][:12]}" data-comparison-href="{compare_path}" data-comparison-share="{100*compare["variance_share_500m"]:.1f}" aria-pressed="false">Show Direction 1 in this same 5 km view</button>'
        cards.append(f'<figure class="leading-map"><a class="leading-map-image" href="{path}" target="_blank" rel="noopener" aria-label="Open {html.escape(place)} Direction {axis} map at full size"><img src="{path}?v={item["sha256"][:12]}" alt="{html.escape(alt)}" width="1100" height="1100" loading="lazy"></a><figcaption><span class="leading-map-place">{html.escape(place)}</span><strong class="leading-map-direction">Direction {axis} leads</strong><span class="leading-map-share">{100*item["variance_share_500m"]:.1f}% of the variation here</span><span class="leading-map-key"><span>Lower score</span><i></i><span>Higher score</span></span>{toggle}<a class="leading-map-photos" href="/atlas/direction-profiles/?axis={axis}" target="_blank" rel="noopener">See photographs for Direction {axis} ↗</a></figcaption></figure>')
    return ''.join(cards)


def apply_findings_pages(stage: Path, base: Path, report: Path, *, figures=None):
    stage=Path(stage);source=Path(__file__).parent;out=stage/'discoveries';out.mkdir(exist_ok=True)
    if figures is None:
        figures=package_findings_figures(stage)
    scale_path=out/'assets/SCALE_SPREAD.json'
    scale=json.loads(scale_path.read_text())
    assert scale['model']==MODEL and scale['source_figures_sha256']==hashlib.sha256((out/'assets/FIGURES.json').read_bytes()).hexdigest()
    maps_path=out/'assets/LEADING_MAPS.json'
    maps=json.loads(maps_path.read_text())
    assert maps['model']==MODEL and maps['source_figures_sha256']==hashlib.sha256((out/'assets/FIGURES.json').read_bytes()).hexdigest()
    rankings=figures['rankings'];national=rankings[0];local=next(r for r in rankings if r['id']=='zurich5')
    middle=next(r for r in rankings if r['id']=='zurich15')
    leading_national=national['axes'][0]['axis'];leading_local=local['axes'][0]['axis']
    leading_middle=middle['axes'][0]['axis']
    assert [maps['maps'][key]['direction'] for key in ('national','zurich15','zurich5')]==[leading_national,leading_middle,leading_local]
    national_cut=figures['figures']['national']['cut']
    bern=next(r for r in rankings if r['id']=='bern5')['centre']
    links={
        'NATIONAL':atlas_link(m_region='national/gaussian_00001',m_cut=national_cut),
        'BERN5':atlas_link(centre=bern,width=5,m_region='city-bern/adaptive_00030'),
        'HOMOGENEITY':atlas_link('current-resemblance'),
        'DIRECTION':atlas_link('current-axis',m_axis=leading_national),
    }
    replacements={
        '{{RANKINGS}}':ranking_cards(rankings),
        '{{SCALE_CARDS}}':scale_cards(scale),
        '{{LEADING_MAPS}}':leading_map_cards(maps),
        '{{NATIONAL_REGIONS}}':str(national_cut),
        '{{NATIONAL_AXIS}}':str(leading_national),'{{LOCAL_AXIS}}':str(leading_local),
        '{{NATIONAL_SHARE}}':f'{100*national["axes"][0]["share"]:.1f}',
        '{{LOCAL_SHARE}}':f'{100*local["axes"][0]["share"]:.1f}',
        **{'{{'+key+'}}':html.escape(value,quote=True) for key,value in links.items()},
    }
    text=PAGE
    for key,value in replacements.items():text=text.replace(key,value)
    assert '{{' not in text
    for item in figures['figures'].values():
        path='/discoveries/assets/'+item['file']
        text=text.replace(path+'"',path+'?v='+item['sha256'][:12]+'"')
    illustrations=json.loads((out/'assets/REGION_ILLUSTRATIONS.json').read_text())
    for item in illustrations['figures'].values():
        path='/discoveries/assets/'+item['file']
        text=text.replace(path+'"',path+'?v='+item['sha256'][:12]+'"')
    photos=out/'photo_examples.json'
    assert photos.exists()
    photo_digest=hashlib.sha256(photos.read_bytes()).hexdigest()[:12]
    text=text.replace('/discoveries/photo_examples.json"','/discoveries/photo_examples.json?v='+photo_digest+'"')
    for filename in ['findings-current.css','findings-current.js']:
        shutil.copy2(source/filename,out/filename)
        digest=hashlib.sha256((source/filename).read_bytes()).hexdigest()[:12]
        text=text.replace('/discoveries/'+filename+'"','/discoveries/'+filename+'?v='+digest+'"')
    for name in ('direction-profiles.js','direction-profiles.css'):
        asset=stage/'atlas/direction-profiles'/name
        version=hashlib.sha256(asset.read_bytes()).hexdigest()[:12]
        text=text.replace('/atlas/direction-profiles/'+name+'"','/atlas/direction-profiles/'+name+'?v='+version+'"')
    (out/'index.html').write_text(text)
    for old,target in ALIASES.items():
        (out/f'{old}.html').write_text('<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0;url=/discoveries/#'+target+'"><title>Discoveries</title><p>Continue to <a href="/discoveries/#'+target+'">Discoveries</a>.</p>')
    (out/'evidence.json').write_text(json.dumps({'model':MODEL,'figures':'assets/FIGURES.json',
        'region_illustrations':'assets/REGION_ILLUSTRATIONS.json',
        'scale_spread':'assets/SCALE_SPREAD.json',
        'leading_maps':'assets/LEADING_MAPS.json',
        'photographs':'/atlas/direction-profiles/profiles.json',
        'featured_photo_selection':'photo_examples.json',
        'caption_preview':'The compact gallery omits measured phrases explicitly describing interiors or capture apparatus; the complete unfiltered lists remain in direction profiles.',
        'featured_directions':[leading_national,leading_local],
        'selection':'Leading frozen direction by current observed-area variance nationally and in centred 15 km and 5 km Zürich frames. The Discoveries panorama preview covers the national and 5 km leaders only: the high-support gallery did not contain Direction 1 examples near its national high pole. The full Direction 1 profile is linked from the map. Preview panoramas are score extremes among complete, high-support published captures; full direction profiles retain their original examples.',
        'scientific_payloads_changed':False},indent=2))
    return {'discoveries_landing':'/discoveries/','model':MODEL,'pictured_directions':[leading_national,leading_middle,leading_local],
            'national_hero_region_count':national_cut,
            'figure_provenance':'/discoveries/assets/FIGURES.json','scale_spread':'/discoveries/assets/SCALE_SPREAD.json','leading_maps':'/discoveries/assets/LEADING_MAPS.json','chapter_urls_redirect_to_integrated_sections':ALIASES,
            'content_generation':'current multilevel model only','scientific_payloads_changed':False}


PAGE='''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Discoveries · Landscape Signatures</title><link rel="stylesheet" href="/site.css"><link rel="stylesheet" href="/atlas/direction-profiles/direction-profiles.css"><link rel="stylesheet" href="/discoveries/findings-current.css"></head><body>
<main class="current-findings">
<nav class="findings-nav" aria-label="Discoveries"><a href="/#/finding" target="_top">← Overview</a><div><a href="#geography">Geographic structure</a><a href="#scale">Across scales</a><a href="#directions">Photographic evidence</a><a href="#resemblance">Resemblance</a></div></nav>
<header class="findings-intro"><p class="kicker">What the model reveals</p><h1>Visual character unfolds<br>across scales.</h1><p>Computer vision models let us follow visual differences from individual photographs to cities and across Switzerland. Broad territorial patterns coexist with finer distinctions within them. The same measurements also reveal resemblances between distant places.</p></header>

<section class="finding-current" id="geography"><div class="finding-current-head"><div><p class="kicker">01 / Geographic structure</p><h2>Visual differences organize<br>across geographic scales.</h2></div><p>The model compares the visible content and arrangement of exterior scenes. Bringing nearby observations together reveals how visual character is organized geographically. Broader regions summarize these differences; finer divisions expose structure within them.</p></div>
<figure class="national-figure"><a href="{{NATIONAL}}" target="_top"><img src="/discoveries/assets/national-aerial-k200.webp" alt="Swiss geographic regions at photographed capture positions, over darkened aerial imagery; areas outside Switzerland are masked" width="1500" height="975"></a><figcaption><span>Switzerland · 1 km surroundings · {{NATIONAL_REGIONS}} regions</span><a href="{{NATIONAL}}" target="_top">Explore this map ↗</a></figcaption></figure>
<div class="figure-reading"><p>Each coloured position is a photograph, placed over aerial imagery for orientation. Its colour follows the visual profile of the region to which it belongs. Unphotographed ground is not assigned a region in this image.</p><p>This is the finest saved cut of the national hierarchy. In the Atlas, changing the view or the number of divisions reveals different levels of detail rather than a definitive set of landscape types. Aerial imagery: SWISSIMAGE · © swisstopo.</p></div>
<details class="figure-details"><summary>What is shown in this figure?</summary><p>The national figure uses the saved 1 km surroundings estimate and the maximum available cut of {{NATIONAL_REGIONS}} regions. Regional estimates use all 2,112 current scene coordinates. Colour compresses that profile to three display coordinates and preserves only part of its variation. Membership is shown at actual capture positions; the underlying national estimator is evaluated at 500 m spacing. Fine dots do not imply independently resolved boundaries between individual photographs.</p><p>Changing the analytical grid from 500 m to 1 km changes region membership substantially. A finer grid alone does not establish more accurate physical boundaries. <a href="/atlas/region-evidence/" target="_blank" rel="noopener">Inspect the resolution comparison and available robustness checks ↗</a></p></details></section>

<section class="finding-current" id="scale"><div class="finding-current-head"><div><p class="kicker">02 / Across scales</p><h2>Different views reveal<br>different leading directions.</h2></div><p>Each map colours photographed locations by the direction that varies most among places in that view. Across Switzerland it is Direction 3; across the 15 km Zürich view it is Direction 1; and in the centred 5 km view it is Direction 4. The light outline locates the next, closer view.</p></div>
<div class="leading-map-grid" role="group" aria-label="Three nested maps with their own measured leading visual direction">{{LEADING_MAPS}}</div>
<p class="figure-caption">The maps show three different measured directions, not three crops of one colour field. A photograph’s scores do not change when the view narrows; the direction selected for display changes because the set of places being compared changes. Each map centres its colour range on that direction’s mean and spans two standard deviations in its own view. Colours therefore indicate lower or higher scores <em>within that map</em>; the same colour does not mean the same visual quality across maps. In the 5 km map, the comparison button holds the location fixed and shows Direction 1 using its 15 km colour scale. Coloured positions are photographed locations over SWISSIMAGE aerial imagery (© swisstopo); unphotographed ground retains the imagery.</p>
<details class="more-directions"><summary>See the measured rankings and score spread</summary><div class="scale-comparison" role="group" aria-label="Direction 3 and Direction 4 score spread across Switzerland and two centred Zürich views">{{SCALE_CARDS}}</div><p class="figure-caption">In the charts, each bar shows one standard deviation on either side of that direction’s mean. All bars use the same numerical score scale, while the percentages show each direction’s share of variation across all 2,112 directions.</p><div class="ranking-grid">{{RANKINGS}}</div></details>
<details class="figure-details"><summary>How the mapped directions were selected</summary><p>For each nested view, we ranked all 2,112 frozen directions by the variance of their observed scores across occupied 500 m areas, with each area weighted equally. The national view contains 112,698 areas; the centred 15 km Zürich view contains 850; the centred 5 km view contains 99. The leader changes from Direction 3 to 1 to 4. The maps then display each selected direction’s saved observed 50 m score at actual photographed locations. The aerial imagery is only an orientation layer.</p><p>Each percentage is the selected direction’s variance divided by total variance in that view. These are descriptive measurements with less support in the closer view, not confidence intervals or independently fitted local axes. <a href="/discoveries/assets/LEADING_MAPS.json" target="_blank" rel="noopener">Inspect map inputs and colour limits ↗</a> <a href="/discoveries/assets/SCALE_SPREAD.json" target="_blank" rel="noopener">Inspect the score-spread calculation ↗</a></p></details>
<div class="finding-actions"><a href="/#/cities" target="_top">Explore city-scale patterns ↗</a><a href="{{BERN5}}" target="_top">Compare Bern at 5 km ↗</a></div></section>

<section class="finding-current" id="directions"><div class="finding-current-head"><div><p class="kicker">03 / Photographic evidence</p><h2>Inspect what the directions<br>actually describe.</h2></div><p>A direction is useful only when its photographs make its meaning inspectable. These examples illustrate the national and 5 km leaders; the complete profile for the 15 km leader is linked beneath its map. Panoramas rank by measured score after a documented exterior-support screen; the words are caption associations, not direction names.</p></div>
<div class="direction-choice" role="group" aria-label="Choose photographic evidence"><button type="button" class="active" aria-pressed="true" data-direction="{{NATIONAL_AXIS}}">Switzerland <span>Direction {{NATIONAL_AXIS}}</span></button><button type="button" aria-pressed="false" data-direction="{{LOCAL_AXIS}}">Zürich · 5 km <span>Direction {{LOCAL_AXIS}}</span></button></div>
<div id="findings-direction-evidence" class="finding-direction-evidence" data-axis="{{NATIONAL_AXIS}}"><p>Loading the measured photographic evidence…</p></div>
<p class="figure-caption">Each panorama joins four original views of one capture. For this illustration, every view had to retain at least 50 of 64 exterior patches and the four-view average at least 55; then we took the three lowest and highest scores among eligible panoramas. This reduces obvious interior confounds in the illustrated set without changing the directions. Caption phrases are descriptive associations, not validated names; obvious interior phrases are hidden in this preview but remain in the full profile. <a href="/discoveries/photo_examples.json" target="_blank" rel="noopener">See the exact selection and image identities ↗</a></p>
<div class="finding-actions"><a href="{{DIRECTION}}" target="_top">Map the leading visual directions ↗</a></div></section>

<footer class="findings-boundary"><h2>A measured description, open to interpretation.</h2><p>These results concern the exterior environments visible in the available photographs. Cameras, seasons and coverage affect what is observed. The maps describe modelled visual relationships; photographs, independent geographic evidence and human judgments are distinct ways to examine their meaning. Human-perceived correspondence and change through time are not established by these maps alone.</p><div><a href="/#/methods" target="_top">How the measurements are made →</a><a href="/discoveries/evidence.json" target="_blank">Figure and photograph provenance →</a></div></footer>
</main><script src="/atlas/direction-profiles/direction-profiles.js"></script><script src="/discoveries/findings-current.js"></script></body></html>'''
