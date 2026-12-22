"""Completed national separation evidence with exact existing photographs.

Only completed scientific outputs enter this page. It does not launch inference,
revisit alternative instruments, build the full site, or publish a deployment.
"""
from __future__ import annotations

import hashlib
import html
import importlib.util
import json
import math
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd

if __package__:
    from .geographic_separation import MODEL, RADII, PROBS, ERRORS
    from .plonk_evidence import _evidence_facts
else:
    from geographic_separation import MODEL, RADII, PROBS, ERRORS
    from plonk_evidence import _evidence_facts

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path('/media/jubooz/DISK_4/geographic_separation_20261013')
FIT = Path('/media/jubooz/DISK_4/plonk_localizability_20261012')
OBSERVED_PLAN = Path('/media/jubooz/DISK_4/multilevel_axis_display_50m_20261011/observed/PLAN.json')
BASE = '/atlas/geographic_separation/evidence/'
SCHEMA = 'geographic-separation-public-evidence-v1'
SITE = 'https://landscape-signatures.com'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def readj(path):
    return json.loads(Path(path).read_text())


def writej(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def _gallery(source, fit, national):
    """Read only the exact national parts containing the existing gallery IDs."""
    catalog = readj(fit / 'gallery.json')['records']
    existing = readj(fit / 'gallery_metrics.json')
    ids = np.array([int(m['capture_id']) for m in existing], np.int64)
    if len(ids) != 23 or len(set(ids)) != 23:
        raise ValueError('Expected the 23 original in-country gallery captures')
    photos = {int(p['capture_id']): p for p in catalog}
    if len(photos) != 24 or not set(ids).issubset(photos):
        raise ValueError('Original gallery identities differ')
    plan = readj(source / 'PLAN.json')
    if sha(OBSERVED_PLAN) != plan['observed_plan_sha256']:
        raise ValueError('Observed score plan does not match the completed run')
    observed = readj(OBSERVED_PLAN)['binding']
    byfile = {r['file']: r for r in national['files']}
    wanted = {}
    for s, shard in enumerate(observed['shards']):
        with np.load(shard['shard']) as z:
            sid = z['capture_id'].astype(np.int64)
        if sha(shard['shard']) != shard['shard_sha256']:
            raise ValueError('Original source capture identities changed')
        pos = np.searchsorted(sid, ids)
        ok = (pos < len(sid)) & (sid[np.minimum(pos, len(sid)-1)] == ids)
        for ident, i in zip(ids[ok], pos[ok]):
            rel = f'parts/{s:03d}_{int(i)//plan["part_rows"]*plan["part_rows"]:06d}.parquet'
            wanted.setdefault(rel, []).append(int(ident))
    rows = []
    for rel, selected in wanted.items():
        path = source / rel
        if rel not in byfile or sha(path) != byfile[rel]['sha256']:
            raise ValueError('National gallery part failed checksum verification')
        part = pd.read_parquet(path, filters=[('capture_id', 'in', selected)])
        rows.extend(part.to_dict('records'))
    byid = {int(r['capture_id']): r for r in rows}
    if len(rows) != 23 or set(byid) != set(ids):
        raise ValueError('National scores do not match every original Swiss gallery ID')
    for ident, row in byid.items():
        photo = photos[ident]
        if not row['truth_inside_swiss_domain'] or not row['finite_in_domain_estimate']:
            raise ValueError('A national gallery score is missing')
        if np.hypot(photo['e'] - row['capture_e'], photo['n'] - row['capture_n']) > .01:
            raise ValueError('Photograph and scored capture coordinates disagree')
    return [byid[int(i)] for i in ids], photos


def _curve(row):
    probs = [float(row[p]) for p in PROBS]
    x = [44., 144., 244., 344., 444.]
    y = [150 - p * 120 for p in probs]
    guides = ''.join(f'<line x1="32" x2="466" y1="{150-120*p}" y2="{150-120*p}"/><text x="24" y="{154-120*p}" text-anchor="end">{round(100*p)}%</text>' for p in (0., .5, 1.))
    marks = ''.join(f'<circle cx="{xx}" cy="{yy}" r="4"/><text class="value" x="{xx}" y="{yy-10}" text-anchor="middle">{100*p:.1f}%{"†" if row[f"p_gt_{r}_km_endpoint_unresolved"] else ""}</text><text x="{xx}" y="175" text-anchor="middle">{r} km</text>' for xx, yy, p, r in zip(x, y, probs, RADII))
    line = ' '.join(f'{xx},{yy}' for xx, yy in zip(x, y))
    return f'<svg class="curve" viewBox="0 0 490 194" role="img" aria-label="Chance that two plausible locations are separated by more than each stated distance"><g class="guides">{guides}</g><polyline points="{line}"/>{marks}</svg>'


def package_geographic_separation_evidence(stage, source=SOURCE, fit_path=FIT):
    stage, source, fit = Path(stage), Path(source), Path(fit_path)
    national = readj(source / 'NATIONAL.json')
    if not (national.get('complete') and national.get('model') == MODEL and national.get('axes') == 2112
            and national.get('captures') == national.get('expected_captures') == 9570939):
        raise ValueError('Completed and fully accounted national separation scores are required')
    if national['radii_km'] != list(RADII):
        raise ValueError('Separation scale mismatch')
    frozen = readj(fit / 'FROZEN_CHOICES.json')
    if national['checkpoint']['frozen_sha256'] != sha(fit / 'FROZEN_CHOICES.json'):
        raise ValueError('National scores and existing probability maps use different frozen models')
    review = readj(source / 'review/FINAL_BUDGET_REVIEW.json')
    check = readj(source / 'review/INDEPENDENT_REVIEW.json')
    if not (review['complete'] and review['final_integrator_matches_numerically_reviewed_function']
            and review['reviewed_final_producer_sha256'] == national['validation']['producer_sha256']
            and review['count_per_scramble'] == national['settings']['count_per_scramble']
            and review['replicates'] == national['settings']['replicates']):
        raise ValueError('Final numerical review does not match the completed scorer')
    facts = _evidence_facts(readj(fit / 'SUMMARY.json'))
    rows, photos = _gallery(source, fit, national)
    byid = {int(r['capture_id']): r for r in rows}
    helper_path = ROOT / 'scripts/one_off/plonk_localizability_report_20261012.py'
    spec = importlib.util.spec_from_file_location('_geographic_separation_photo_render', helper_path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    target = stage / 'atlas/geographic_separation/evidence'
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and any(target.iterdir()):
        if not (target / 'EVIDENCE.json').exists() or readj(target / 'EVIDENCE.json').get('schema') != SCHEMA:
            raise ValueError('Refusing to replace unrecognized evidence directory')
    highlighted = {6002829: 'Tram street and residential buildings', 7504756: 'Village street below a steep hillside'}
    source_labels = ['Google', 'Mapillary panoramas', 'Mapillary Swiss panoramas', 'Apple', 'Wikimedia Commons', 'Flickr', 'Mapillary sequences', 'Mapillary expansion']
    public_rows, map_records = [], []
    with tempfile.TemporaryDirectory(prefix='.geographic-separation-evidence-', dir=target.parent) as temporary:
        work = Path(temporary)
        (work / 'maps').mkdir()

        def card(row, featured=False):
            ident = int(row['capture_id'])
            photo = photos[ident]
            rel = f'maps/{ident}.png'
            if not (work / rel).exists():
                original = fit / rel
                if not original.is_file():
                    raise ValueError(f'Exact frozen probability map is unavailable for capture {ident}')
                shutil.copyfile(original, work / rel)
                map_records.append(dict(capture_id=ident, file=rel, sha256=sha(original)))
            for kind in ('thumbnail', 'panorama'):
                if photo.get(kind):
                    url = photo[kind]['url']
                    if not url.startswith('/atlas/') or not (stage / url.lstrip('/')).is_file():
                        raise ValueError(f'Existing exact photo asset unavailable: {url}')
            source_label = source_labels[int(row['source_code'])]
            title = highlighted.get(ident) if featured else f'{source_label} · capture {ident}'
            photo_html = helper.photo_html(photo, SITE).replace(SITE + '/atlas/', '/atlas/')
            supported = int(photo.get('supported_views', 1))
            identity = ('The catalog links equivalent corrected imagery.' if photo.get('identity_status') == 'equivalent_not_identical'
                        else 'The image is linked to this exact capture.')
            view_note = (f'The score averages {supported} supported views; the picture shows one of them.' if supported > 1 and not photo.get('panorama')
                         else 'The displayed image can include context excluded from the analysis mask.')
            maplink = f"/#/atlas?e={row['capture_e']:.1f}&n={row['capture_n']:.1f}&width=15&layers=imagery,current-resemblance&g_radius=50&g_mode=homogeneity"
            table = ''.join(f'<tr><th>{r} km</th><td>{100*row[p]:.2f}%{" †" if row[p+"_endpoint_unresolved"] else ""}</td><td>{100*row[p+"_se"]:.2f} percentage points</td></tr>' for r, p in zip(RADII, PROBS))
            return f'''<article id="capture-{ident}" class="capture{' featured' if featured else ''}">
<header><h3>{html.escape(title)}</h3><a href="{maplink}">Explore this location ↗</a></header>
<div class="comparison"><figure><div class="visual photo-visual">{photo_html}</div><figcaption>{identity} {view_note}</figcaption></figure>
<figure><a href="{rel}"><img class="map" src="{rel}" loading="lazy" alt="Plausible Swiss locations for capture {ident}"></a><figcaption>Brighter areas are more probable; the cyan cross marks the recorded location. Each map retains its own density scale.</figcaption></figure></div>
<div class="result"><dl class="scores"><div><dt>Two plausible locations over 50 km apart</dt><dd>{100*row['p_gt_50_km']:.1f}%</dd></div><div><dt>Mean distance between plausible locations</dt><dd>{row['mean_pair_distance_km']:.1f} km</dd></div></dl><figure>{_curve(row)}<figcaption>Markers show the five evaluated separations. The percentage is a model probability, not the share of identical landscapes.</figcaption></figure></div>
<details><summary>Values, precision and photograph identity</summary><div class="table-wrap"><table><thead><tr><th>Separation exceeds</th><th>Probability</th><th>Numerical standard error</th></tr></thead><tbody>{table}</tbody></table></div>
<p>Mean-distance numerical standard error: {row['mean_pair_distance_se_km']:.2f} km. {int(row['accepted_pairs']):,} of {int(row['integration_pairs']):,} paired draws had both locations inside Switzerland. These numerical variations are not calibrated confidence intervals. † marks a sampled endpoint: no observed crossing, or every sampled pair crossing, does not establish an exact probability of zero or one.</p>
<p>{html.escape(source_label)}; {supported} supported view{'s' if supported != 1 else ''}. Capture {ident}; image identity <code>{html.escape(photo['image_uid'])}</code>. Swiss coordinates: E {row['capture_e']:,.1f}, N {row['capture_n']:,.1f}.</p></details></article>'''

        featured_cards = ''.join(card(byid[ident], True) for ident in highlighted)
        remaining_cards = ''.join(card(r) for r in rows if int(r['capture_id']) not in highlighted)
        for r in rows:
            ident = int(r['capture_id'])
            p = photos[ident]
            values = {key: (None if isinstance(value, float) and not math.isfinite(value) else value)
                      for key, value in r.items() if key in {'capture_id', 'capture_e', 'capture_n', 'source_code',
                          'mean_pair_distance_km', 'mean_pair_distance_se_km', 'pair_inside_probability',
                          'accepted_pairs', 'integration_pairs', 'probability_resolution', 'endpoint_unresolved_any',
                          'precision_target_met', 'status', *PROBS, *ERRORS,
                          *(p + '_endpoint_unresolved' for p in PROBS)}}
            values.update(image_uid=p['image_uid'], identity_status=p.get('identity_status'), source=p['source'],
                          supported_views=p.get('supported_views', 1), map=f'maps/{ident}.png')
            public_rows.append(values)
        numerical = review['in_domain_summary']
        e50 = numerical['p_gt_50_km']
        mean_error = numerical['mean_pair_distance_km']
        count = national['settings']['count_per_scramble'] * national['settings']['replicates']
        coverage = 100 * facts['all_capture_observed_coverage']
        text = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Where a view could belong · Swiss Landscape Signatures</title>
<style>@font-face{{font-family:Areal;src:url('/assets/fonts/Areal.woff2') format('woff2');font-display:swap}}:root{{color-scheme:dark;background:#000;color:#eee;font-family:Areal,Arial,sans-serif}}*{{box-sizing:border-box}}body{{margin:0}}main{{max-width:1380px;margin:auto;padding:32px 28px 70px}}a{{color:#dec791;text-underline-offset:3px}}nav{{display:flex;gap:24px;margin-bottom:58px;font-size:14px}}h1,h2,h3,p{{margin:0 0 18px}}h1{{font-size:clamp(34px,5vw,66px);font-weight:400;letter-spacing:-1.7px;max-width:900px}}h2{{font-size:30px;font-weight:400}}h3{{font-size:23px;font-weight:400}}p{{max-width:960px;line-height:1.55;color:#bbb}}.lead{{font-size:21px;max-width:870px}}section{{margin-top:62px}}.eyebrow{{font-size:12px;letter-spacing:1.6px;text-transform:uppercase;color:#c8bb9e}}.reading{{max-width:980px}}.capture{{border-top:1px solid #393939;padding-top:28px;margin-top:42px}}.capture header{{display:flex;justify-content:space-between;align-items:baseline;gap:20px}}.comparison{{display:grid;grid-template-columns:1fr 1fr;gap:24px}}figure{{margin:0;min-width:0}}.visual{{--visual-height:350px;min-height:260px;height:var(--visual-height);display:flex;align-items:center;justify-content:center;overflow:hidden;background:#080808}}.sprite{{position:relative;overflow:hidden;max-height:100%}}.sprite img{{position:absolute;max-width:none}}.panorama{{display:block;max-width:100%;max-height:350px;object-fit:contain}}.map{{display:block;width:100%;height:350px;object-fit:contain;background:#080808}}figcaption{{font-size:12px;color:#999;margin:10px 0;line-height:1.4}}.result{{display:grid;grid-template-columns:1fr 1fr;gap:24px;margin-top:18px;align-items:center}}.scores{{display:grid;grid-template-columns:1fr 1fr;gap:25px;margin:0}}dt{{font-size:13px;color:#aaa;max-width:210px}}dd{{font-size:35px;margin:12px 0}}.curve{{width:100%;max-width:490px;height:auto}}.curve .guides line{{stroke:#333}}.curve text{{fill:#aaa;font-size:11px;font-family:Areal,Arial,sans-serif}}.curve .value{{fill:#eedaaa}}.curve polyline{{fill:none;stroke:#a8956c;stroke-width:1;stroke-dasharray:4 4}}.curve circle{{fill:#eedaaa}}details{{margin-top:18px;padding-top:15px;border-top:1px solid #262626}}summary{{cursor:pointer;color:#cfc7b6;margin-bottom:16px}}details p{{font-size:13px}}.table-wrap{{overflow:auto}}table{{width:100%;border-collapse:collapse;font-size:13px;margin-bottom:18px}}td,th{{padding:9px 12px;text-align:left;border-bottom:1px solid #292929;font-weight:400}}th{{color:#aaa}}code{{font-size:11px;overflow-wrap:anywhere}}.note{{border-left:2px solid #776e57;padding-left:18px}}footer{{margin-top:65px;padding-top:22px;border-top:1px solid #333;color:#999;font-size:13px}}@media(max-width:760px){{main{{padding:25px 18px 50px}}.comparison,.result{{grid-template-columns:1fr}}.capture header{{display:block}}.visual,.map{{height:280px;--visual-height:280px}}.capture header a{{display:inline-block;margin-bottom:20px}}nav{{flex-wrap:wrap;gap:14px;margin-bottom:35px}}}}</style></head><body><main>
<nav><a href="/#/atlas?layers=imagery,current-resemblance&g_radius=50">Landscape Atlas</a><a href="/#/manifold?height=homogeneity&g_radius=50">3D Field</a><a href="/#/methods">How it works</a></nav>
<header><p class="eyebrow">Swiss Landscape Signatures</p><h1>Where a view could belong</h1><p class="lead">A visual profile can point to one part of Switzerland or to several places far apart. This map measures how widely the model spreads those plausible locations.</p></header>
<section class="reading"><h2>Read distance, not just uncertainty</h2><p>We draw two independent locations from the model’s possibilities and ask how often they are more than a chosen distance apart. At 50 km, a score of 60% means that six in ten pairs would be farther apart than 50 km. Both locations must be inside Switzerland.</p><p>Several small, distant possibilities can produce a high score even when their combined area is small. The mean distance and the complete five-point curve show more of this geographic pattern. This provides a way to investigate recurring visual character across places.</p><p class="note">These are probabilities from a computer vision model. They do not establish that people perceive two places as identical, or that landscapes have become more alike over time.</p></section>
<section><h2>Two illustrations</h2><p>These examples illustrate the calculation; they are not a representative sample. Every other available in-country gallery example follows below.</p>{featured_cards}</section>
<section class="reading"><h2>What supports the measurement</h2><p>The calculation is complete for the frozen national capture population. It preserves all 2,112 visual coordinates and the existing geographic model. Each capture uses {count:,} paired draws, distributed across {national['settings']['replicates']} independent randomized integrations. Every source capture ID and output checksum was checked.</p>
<p>Against a separate, much larger numerical calculation on the 23 gallery captures, the mean absolute difference at 50 km was {100*e50['mean_absolute_error']:.2f} percentage points; the largest difference was {100*e50['max_absolute_error']:.2f} points. Mean-distance error averaged {mean_error['mean_absolute_error']:.2f} km. Single-location, separated-location and boundary examples also checked the calculation.</p>
<p>The geographic model improved prediction on withheld captures, but its confidence remains imperfect: regions assigned 90% probability contained {coverage:.1f}% of recorded locations. Numerical error describes the calculation, not uncertainty in the model’s account of landscape. Season, photographic source, viewpoint and collection coverage can still matter.</p><details><summary>Computation, coverage and scope</summary><p>The run accounted for {national['captures']:,} recorded captures; {national['in_domain_captures']:,} lie inside the Swiss domain and {national['scored_captures']:,} have finite in-domain estimates. Finite estimates remain visible when numerical precision is flagged. Missing estimates are not filled in.</p><p>The probability model consumes visual coordinates, without the query’s location or image-source label. The country boundary conditions both members of each sampled pair. No geographic grid, winning mixture component or new image label defines the separation score. The five comparison distances are readable scales, not natural landscape boundaries.</p><p>Reported numerical standard errors summarize variation between randomized integrations; four repetitions do not establish calibrated confidence intervals. A sampled zero or one can hide a small unobserved tail. Clicked-area summaries average capture scores and do not create a new posterior for the area.</p><p><a href="EVIDENCE.json">Completed evidence and provenance</a> · <a href="gallery_scores.json">Exact gallery values</a></p></details></section>
<section><h2>All remaining gallery examples</h2><p>The full gallery contains 23 in-country captures from an existing image-availability selection. One additional original capture lies outside Switzerland. The gallery illustrates possible behavior, not national frequencies or human judgments.</p>{remaining_cards}</section>
<footer>Photographs retain their original capture identities and provider descriptions. Probability maps use the same frozen geographic model as the completed separation calculation. <a href="/#/atlas?layers=imagery,current-resemblance&g_radius=50">Return to the Atlas ↗</a></footer>
</main></body></html>'''
        (work / 'index.html').write_text(text)
        writej(work / 'gallery_scores.json', dict(schema='geographic-separation-gallery-v1', model=MODEL,
            radii_km=RADII, records=public_rows, source='Exact completed national score rows, not the earlier gallery sampling estimates.'))
        evidence = dict(schema=SCHEMA, complete=True, model=MODEL, captures=national['captures'],
            in_domain_captures=national['in_domain_captures'], scored_captures=national['scored_captures'],
            settings=national['settings'], radii_km=RADII, gallery_captures=23, highlighted_captures=list(highlighted),
            highlights_role='Illustrations selected to explain the separation calculation; not a representative or validation sample.',
            numerical_review=dict(independent_reference_pairs_per_query=review['reference_count_per_query'],
                                  in_domain_summary=numerical, known_answer_cases=[r['case'] for r in check['known_answer_checks']]),
            held_out_evidence=facts, maps=map_records,
            national_receipt_sha256=sha(source/'NATIONAL.json'), source_gallery_sha256=sha(fit/'gallery.json'),
            frozen_choices_sha256=sha(fit/'FROZEN_CHOICES.json'), numerical_review_sha256=sha(source/'review/FINAL_BUDGET_REVIEW.json'),
            packager_sha256=sha(__file__), meaning='Separation between two independent plausible Swiss locations under the frozen visual model.')
        writej(work / 'EVIDENCE.json', evidence)
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(work, target)
    return dict(path=str(target), schema=SCHEMA, gallery_captures=23, maps=len(map_records),
                national_receipt_sha256=sha(source/'NATIONAL.json'), index_sha256=sha(target/'index.html'))


package = package_geographic_separation_evidence
