#!/usr/bin/env python3
"""Refresh the internal Zug experiment snapshot from actual stage receipts."""
from pathlib import Path
from datetime import datetime, timezone
from html import escape
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'v2_data/zug_wsl_20261102'


def read(name):
    p = OUT / name
    return json.loads(p.read_text()) if p.exists() else None


def table(frame):
    return frame.to_html(index=False, border=0, escape=True, float_format=lambda v: f'{v:.3f}')


def fmt(value, digits=3):
    return '' if value is None else (f'{value:.{digits}f}' if isinstance(value, float) else str(value))


def direct_answer_sections():
    """Opening: the direct WSL-type alignment test in plain English (direct_alignment.py)."""
    d = read('direct_alignment/DIRECT_ALIGNMENT.json')
    if not d:
        return []
    co, names, verdicts = d['class_order'], d['class_names'], d['verdicts']
    fm = pd.read_parquet(OUT / 'direct_alignment/existing_fold_mean.parquet')
    pr = pd.read_parquet(OUT / 'direct_alignment/existing_paired_foldmean.parquet') if (OUT / 'direct_alignment/existing_paired_foldmean.parquet').exists() else pd.read_parquet(OUT / 'direct_alignment/existing_paired.parquet')
    ap = fm.pivot(index='code', columns='model', values='average_precision')
    support = fm[fm.model == 'national2112_centroid'].set_index('code')[['folds', 'test_positive']]
    def interval(code, better, than):
        p = pr[(pr.class_index == co.index(code)) & (pr.better == better) & (pr.than == than)]
        return f"{p.difference.iloc[0]:+.3f} [{p.ci_low.iloc[0]:+.3f}, {p.ci_high.iloc[0]:+.3f}]" if len(p) and pd.notna(p.ci_low.iloc[0]) else 'unsupported'
    pooled = pd.read_parquet(OUT / 'direct_alignment/existing_pooled.parquet')
    pooled['code'] = [co[i] for i in pooled.class_index]
    pooled = pooled.set_index('code')
    rows = []
    for code in co:
        r = {'type': code, 'name': names[code], 'held-out folds': int(support.folds.get(code, 0)), 'positive captures': int(support.test_positive.get(code, 0))}
        for m, label in (('national2112_centroid', 'fold-mean AP national'), ('raw_dino7b_centroid', 'fold-mean AP raw DINO'), ('coordinate_knn16', 'fold-mean AP location'), ('prevalence', 'fold-mean AP chance'), ('provider_family_frequency', 'fold-mean AP provider')):
            r[label] = fmt(float(ap.loc[code, m])) if code in ap.index and pd.notna(ap.loc[code, m]) else ''
        for m, label in (('national2112_centroid', 'pooled-OOF AP national'), ('raw_dino7b_centroid', 'pooled-OOF AP raw DINO'), ('coordinate_knn16', 'pooled-OOF AP location')):
            col = f'ap_pooled_{m}'
            r[label] = fmt(float(pooled.loc[code, col])) if code in pooled.index and col in pooled and pd.notna(pooled.loc[code, col]) else ''
        r['fold-mean national − location [95% paired]'] = interval(code, 'national2112_centroid', 'coordinate_knn16')
        r['fold-mean raw − location [95% paired]'] = interval(code, 'raw_dino7b_centroid', 'coordinate_knn16')
        r['reading'] = verdicts.get(code, '')
        rows.append(r)
    groups = {}
    for code, v in verdicts.items():
        groups.setdefault(v.split(':')[0].split(' (')[0], []).append(f"{code} {names[code]}")
    macro = d['existing']['macro']
    parts = ['<h2>Direct answer: do the frozen image features align with the WSL types?</h2>',
             '<p><strong>The test.</strong> For each of the 15 overlapping WSL POLY types separately, a fixed readout of the frozen image features (a positive-versus-negative centroid margin, nothing fitted beyond two means) predicts whether a capture\'s position carries that type. '
             f"Scoring is on held-out 1-km blocks (5 folds) with a 250-m camera separation between training and test captures and known capture/sequence groups purged; both feature spaces and all controls are scored on exactly the same {d['existing']['captures']:,} POLY-covered captures and the same folds. "
             'Controls: location only (membership frequency among the 16 nearest training captures), prevalence (chance) and provider family. The score is average precision (AP), a ranking score; it is not a share of the WSL map recovered. The paired interval resamples 1-km blocks and applies the same resample to every method.</p>',
             '<p><strong>Which types show evidence of alignment.</strong> ' + '; '.join(f"<em>{k}</em>: {', '.join(v)}" for k, v in groups.items()) + '. '
             'No type beats the location control with an interval that excludes zero: the visual features carry the WSL distinction for the settlement, forest and agricultural-pattern types (AP well above chance, point values above location), but on these data that advantage over geography is not established, and for the orchard, grassland-intensity, moor, scattered-settlement, mosaic, quarry and tourism types location predicts the WSL label better than the images do.</p>',
             f"<p><strong>Macro over the 14 supported types</strong> (equal weight per type): national {fmt(macro['national2112_centroid']['average_precision'])}, raw DINO {fmt(macro['raw_dino7b_centroid']['average_precision'])}, location {fmt(macro['coordinate_knn16']['average_precision'])}, provider {fmt(macro['provider_family_frequency']['average_precision'])}, chance {fmt(macro['prevalence']['average_precision'])}. "
             'These existing captures are training-exposed: the national model saw most of them in fitting (exposure counts in the receipt), so the national numbers are a diagnostic of accessible discrimination, not an untouched test; the raw backbone\'s pretraining exposure is unknown.</p>',
             '<p><strong>Two kinds of AP in the table.</strong> <em>Fold-mean AP</em> is the audited receipt value: AP within each held-out fold, averaged over the type\'s supported folds. <em>Pooled-OOF AP</em> ranks all out-of-fold predictions of the type together; the paired differences and their intervals use the <em>same fold-mean definition</em> as the displayed scores: 1-km blocks are resampled within each fold, AP is recomputed per fold with tied scores grouped at distinct thresholds exactly as scikit-learn does, averaged over the type\'s supported folds, and the same resample weights every method. The pooled-OOF columns are shown only for reference; they are a different ranking (all folds pooled) and are not what the intervals describe.</p>',
             '<div class="scroll">' + table(pd.DataFrame(rows)) + '</div>']
    if d.get('new'):
        n = d['new']; s = d['snapshot']
        nfm = pd.read_parquet(OUT / 'direct_alignment/new_fold_mean.parquet')
        npr = pd.read_parquet(OUT / 'direct_alignment/new_paired_foldmean.parquet') if (OUT / 'direct_alignment/new_paired_foldmean.parquet').exists() else pd.read_parquet(OUT / 'direct_alignment/new_paired.parquet')
        nap = nfm.pivot(index='code', columns='model', values='average_precision')
        nsup = nfm[nfm.model == 'national2112_centroid'].set_index('code')[['folds', 'test_positive']]
        npo = pd.read_parquet(OUT / 'direct_alignment/new_pooled.parquet')
        npo['code'] = [co[i] for i in npo.class_index]
        npo = npo.set_index('code')
        nrows = []
        for code in co:
            r = {'type': code, 'held-out folds': int(nsup.folds.get(code, 0)), 'positive new captures': int(nsup.test_positive.get(code, 0))}
            for m, label in (('national2112_centroid', 'fold-mean AP national'), ('raw_dino7b_centroid', 'fold-mean AP raw DINO'), ('coordinate_knn16', 'fold-mean AP location'), ('prevalence', 'fold-mean AP chance')):
                r[label] = fmt(float(nap.loc[code, m])) if code in nap.index and pd.notna(nap.loc[code, m]) else ''
            for m, label in (('national2112_centroid', 'pooled-OOF AP national'), ('raw_dino7b_centroid', 'pooled-OOF AP raw DINO'), ('coordinate_knn16', 'pooled-OOF AP location')):
                col = f'ap_pooled_{m}'
                r[label] = fmt(float(npo.loc[code, col])) if code in npo.index and col in npo and pd.notna(npo.loc[code, col]) else ''
            for m, label in (('national2112_centroid', 'fold-mean national − location [95% paired]'), ('raw_dino7b_centroid', 'fold-mean raw − location [95% paired]')):
                p = npr[(npr.class_index == co.index(code)) & (npr.better == m) & (npr.than == 'coordinate_knn16')]
                r[label] = f"{p.difference.iloc[0]:+.3f} [{p.ci_low.iloc[0]:+.3f}, {p.ci_high.iloc[0]:+.3f}]" if len(p) and pd.notna(p.ci_low.iloc[0]) else 'unsupported'
            nrows.append(r)
        parts += ['<h3>What the new images show</h3>',
                  (f"<p class=\"notice\">Full run at cutoff {escape(str(s.get('name')))}: the target population is every capture downloaded by the cutoff ({s.get('target_captures')} captures); the accounting table below says where each one stands.</p>" if s.get('target_restricted') else '<p class="notice">Interim result on a frozen snapshot of the features completed so far; the full run at a timestamp cutoff supersedes it.</p>'),
                  f"<p>Snapshot <code>{escape(s['name'])}</code>: {s['captures']:,} newly acquired captures / {s['views']:,} views with both encoders ({escape(json.dumps(s['by_provider']))}; {s['reused_development_views']} views reused from the development cohorts), frozen from the rolling store while {escape(json.dumps(s['pending_in_store']))} views were still pending. "
                  f"Scored with the audited development protocol: readouts fitted on existing captures only, same 1-km folds, existing captures within 250 m of any new query and release groups linked by Mapillary sequence removed (minimum new-query-to-training camera distance {fmt(n.get('min_new_query_to_training_camera_m'), 1)} m; {n.get('shared_groups_after_purge')} shared groups after purge). "
                  f"{n['evaluated']:,} labelled, supported new captures enter; {n['unlabelled']} are outside POLY coverage (unknown, not negative), {n['unsupported_profiles']} have no supported national profile, {n['outside_fold_grid']} lie outside the existing fold grid. These captures are new provider identities, not verified independent visits: near duplicates across providers and unrecorded repeat campaigns are not excluded, and Flickr photographs have unverified ground-level suitability.</p>",
                  '<div class="scroll">' + table(pd.DataFrame(nrows)) + '</div>']
    if d.get('accounting'):
        acc = pd.DataFrame(d['accounting'])
        parts += ['<h3>Accounting: every existing and new image and capture</h3>',
                  '<p>Count units are named per row (image rows, provider captures, views, captures). Captures outside POLY coverage are unknown, never negatives. The identical-observation paired comparison uses the captures supported by both representations; the single-model populations are listed beside it.</p>',
                  '<div class="scroll">' + table(acc) + '</div>']
    parts += ['<p>Receipt: <a href="direct_alignment/DIRECT_ALIGNMENT.json">direct_alignment/DIRECT_ALIGNMENT.json</a>; tables beside it. Limitations are listed in the receipt.</p>']
    return parts


def spatial_sections():
    """Place-level comparison (spatial_map.py): the unit is the cell, not the photograph."""
    widths = sorted(int(p.parent.name[1:]) for p in (OUT / 'spatial_map').glob('w*/SPATIAL_MAP.json')) if (OUT / 'spatial_map').exists() else []
    if not widths:
        return []
    parts = ['<h2>Place-level diagnostics (cell unit): held-out numbers void after audit</h2>',
             '<p class="notice"><strong>Audit 2026-11-03 (read-only, user):</strong> the cell-level held-out readings below (explained variation, map recovery, exposure strata) evaluated the 250-m buffer on cell centres and passed no capture groups: at 250 m no cell was removed, nearest train/test cameras were 0.4–0.9 m apart with 346–465 shared dependence groups per fold, and the national/raw block assignments disagreed for 666 of 1,566 shared cells. Those numbers are <strong>void</strong> and are not promoted anywhere. The direct per-capture test above is the result. The boundary-sharpness and clustering readings are descriptive diagnostics computed on per-space row sets and are kept only for inspection.</p>',
             '<p>The unit here is the <strong>cell</strong> (100, 250 and 500 m squares in EPSG:2056). Every capture\'s frozen features are averaged per cell; every overlapping POLY membership is an area fraction per cell (membership at fraction ≥ 0.5). '
             'Four place-level readings follow, each against spatial controls: <em>boundary sharpness</em> (visual distance of nearby cell pairs across a WSL type edge versus within the type, matched separation, block bootstrap, and a null of the same polygons displaced by ≥ 2 km); '
             '<em>held-out explained variation</em> of cell profiles by WSL membership versus a 500-m spatial smoother and jointly (1-km blocks, 250-m buffer); <em>held-out map recovery</em> by fixed centroid readouts with a coordinate baseline and a map overlap at a threshold chosen on training folds; '
             'and <em>label-free clustering</em> of cell profiles against the WSL map, with shifted-map and coordinate-only nulls. The per-image rankings above remain exploratory diagnostics; this section addresses the spatial question directly.</p>']
    rows, per_type, agree = [], [], []
    for w in widths:
        d = read(f'spatial_map/w{w}/SPATIAL_MAP.json')
        for space, r in d['spaces'].items():
            b, ev, m = r.get('boundary', {}).get('overall', {}), r.get('explained_variation', {}), r['recovery']['macro']['values']
            rows.append({'cell width (m)': w, 'space': space, 'cells': r['cells'], 'with WSL membership': r['known_cells'], '1-km blocks': r['blocks_1km'],
                         'boundary ratio': fmt(b.get('ratio')), 'bootstrap 95%': f"[{fmt(b.get('ci', [None, None])[0])}, {fmt(b.get('ci', [None, None])[1])}]" if b.get('ci') else '',
                         'shifted-map null mean [2.5, 97.5]': f"{fmt((b.get('null') or {}).get('mean'))} [{fmt((b.get('null') or {}).get('p2_5'))}, {fmt((b.get('null') or {}).get('p97_5'))}]",
                         'observed above null (share of shifts)': fmt(b.get('observed_above_null_fraction'), 2), 'count-matched ratio': fmt(b.get('count_matched_ratio')),
                         'R² WSL': fmt(ev.get('r2_reference_area')), 'R² spatial': fmt(ev.get('r2_spatial_area')), 'R² joint': fmt(ev.get('r2_joint_area')), 'increment over spatial': fmt(ev.get('increment_over_spatial_area')),
                         'macro AP visual': fmt(m.get('visual_centroid', {}).get('average_precision')), 'macro AP coordinates': fmt(m.get('coordinate_knn16', {}).get('average_precision')), 'macro AP prevalence': fmt(m.get('prevalence', {}).get('average_precision')),
                         'macro AUC visual': fmt(m.get('visual_centroid', {}).get('roc_auc')), 'shared types': len(r['recovery']['macro']['shared_types'])})
            for code, v in r['recovery']['per_type'].items():
                tb = r.get('boundary', {}).get(str(d['class_order'].index(code)), {})
                per_type.append({'cell width (m)': w, 'space': space, 'type': code, 'name': d['class_names'][code], 'positive cells': v['test_positive_cells'], 'folds': v['supported_folds'],
                                 'AP visual': fmt(v['average_precision']), 'AP coordinates': fmt(v['coordinate_average_precision']), 'AP prevalence': fmt(v['prevalence']), 'AUC visual': fmt(v['roc_auc']),
                                 'map IoU': fmt(v.get('iou')), 'map recall': fmt(v.get('recall')),
                                 'boundary ratio': fmt(tb.get('ratio')), 'boundary null mean': fmt((tb.get('null') or {}).get('mean')), 'above null (share)': fmt(tb.get('observed_above_null_fraction'), 2), 'pairs across / within': f"{tb.get('pairs_across', '')} / {tb.get('pairs_within', '')}"})
            for key, a in r['agreement'].items():
                agree.append({'cell width (m)': w, 'space': space, 'partition': key, 'groups': a.get('groups'), 'AMI with MAP label': fmt(a.get('ami_map_area')), 'AMI with POLY label set': fmt(a.get('ami_label_set_area')),
                              'AMI with coordinate-only k-means (15)': fmt(a.get('ami_with_coordinate_kmeans15')), 'shifted-map null AMI mean / 97.5%': f"{fmt((a.get('null_label_set_ami') or {}).get('mean'))} / {fmt((a.get('null_label_set_ami') or {}).get('p97_5'))}" if a.get('null_label_set_ami') else ''})
    parts += ['<h3>Summary per cell width and feature space</h3><div class="scroll">' + table(pd.DataFrame(rows)) + '</div>',
              '<p>Reading: a boundary ratio above 1 means WSL edges are visually sharper than type interiors at the same separation; the shifted-map null shows how much of that any boundary of the same geometry yields. R² values are held-out shares of cell-profile variance explained by WSL membership alone, by the spatial smoother alone, and jointly; the increment is what WSL adds beyond geographic smoothness. Macro AP averages supported folds within each type, then the types supported by every method; prevalence is the chance level. The exposure strata and all per-fold values are in the receipts.</p>',
              '<details><summary>Per type: recovery, map overlap and boundary sharpness</summary><div class="scroll">' + table(pd.DataFrame(per_type)) + '</div></details>',
              '<details><summary>Label-free clustering against the WSL map</summary><div class="scroll">' + table(pd.DataFrame(agree)) + '</div><p>AMI is adjusted mutual information on cells (area unit). The coordinate-only partition shows how much agreement any spatially compact partition shares with the map; the shifted-map null shows the agreement expected from the map\'s geometry alone.</p></details>']
    for w in widths:
        fig = OUT / f'spatial_map/w{w}/figures'
        if fig.exists():
            imgs = ''.join(f'<p><img src="spatial_map/w{w}/figures/{name}" alt="{name}"></p>' for name in ('reference_and_support.png', 'poly_fractions.png', 'clusters_national.png', 'clusters_raw.png', 'recovery_maps_national.png', 'recovery_maps_raw.png') if (fig / name).exists())
            parts += [f'<details><summary>Maps at {w} m: WSL reference, support, label-free clusters, held-out score maps</summary>{imgs}</details>']
    parts += ['<p>Receipts: ' + ', '.join(f'<a href="spatial_map/w{w}/SPATIAL_MAP.json">w{w}</a>' for w in widths) + '. Limitations are listed inside each receipt (membership threshold, unequal capture counts and providers per cell, fitting exposure of the national model, fixed readouts, block dependence).</p>']
    return parts


def feature_store_sections():
    latest = read('features/FEATURES_LATEST.json')
    prepares = sorted((OUT / 'features').glob('prepare_*.json')) if (OUT / 'features').exists() else []
    cert = read('features/certification/CERTIFICATION.json')
    cert_native = read('features/certification/native7b/CERTIFICATION.json')
    if not (latest or prepares):
        return []
    parts = ['<h2>Rolling frozen features over every eligible new capture</h2>',
             '<p>Every downloaded, unheld capture with complete source parts and no national identity receives both frozen encoders through the unchanged adapters: the national CPU encoder (2,112 coordinates) and the released native DINOv3-7B query (4,096). Development-cohort views are reused byte-for-byte. The store is append-only and resumable; tranches for prospective scoring are bound by ledger sha.</p>']
    if prepares:
        p = json.loads(prepares[-1].read_text())
        parts += ['<p>Latest registry extension ' + escape(p['created_utc'][:19]) + ' UTC: ' + escape(json.dumps(p['counts'])) + '. Refusals by reason: ' + escape(json.dumps(p['refusal_reasons'])) + '.</p>']
    if latest:
        parts += [f"<p>Latest ledger: {latest['complete_views']:,} views / {latest['complete_captures']:,} captures with both encoders ({latest['national_supported_views']:,} national-supported views); pending {escape(json.dumps(latest['pending']))}; by provider {escape(json.dumps(latest['by_provider']))}. Receipt <code>{escape(str(latest.get('receipt_name')))}</code>.</p>"]
    if cert:
        parts += [f"<p>CPU certification: {cert['views']} views encoded by two concurrent processes are identical (max abs difference {cert['max_abs_difference']}); {fmt(list(cert['national_seconds_per_view_concurrent2'].values())[0], 1)} s/view per process, {fmt(list(cert['concurrent_runs'].values())[0].get('max_rss_gib'), 1)} GiB RSS.</p>"]
    if cert_native:
        parts += [f"<p>GPU certification: the load-once batch path reproduces the released per-call worker on {cert_native['views']} development views exactly (max abs difference {cert_native['max_abs_difference']}), at {fmt(cert_native['batch'].get('seconds_per_view'), 3)} s/view against {fmt(cert_native.get('per_call_seconds_per_view'), 3)} s forward (5.9 s including weight load) per call.</p>"]
    return parts


def main():
    inv, acquisition = read('corpus_inventory.json'), read('acquisition_counts.json')
    prepared, probe = read('alignment/PREPARED.json'), read('alignment/PROBE.json')
    raw = read('alignment/RAW_DINO_COMPARISON.json')
    new_national = read('new_images/development001/NATIONAL_COMPLETE.json')
    new_raw = read('new_images/development001/NATIVE7B_COMPLETE.json')
    new_comparison = read('new_images/development001/comparison/DEVELOPMENT_COMPARISON.json')
    coverage_paths=sorted((OUT/'coverage_audit').glob('*/DOWNLOADED_COVERAGE.json'))
    coverage=json.loads(coverage_paths[-1].read_text()) if coverage_paths else None
    coverage_summaries=sorted((OUT/'coverage_audit').glob('*/COVERAGE_SUMMARY.json'))
    coverage_summary=json.loads(coverage_summaries[-1].read_text()) if coverage_summaries else None
    broader=read('new_images/development002/comparison/DEVELOPMENT_COMPARISON.json')
    broader_audit=read('new_images/development002/comparison/INDEPENDENT_AUDIT.json')
    counts = inv['counts']
    parts = [f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>Zug | WSL recovery experiment</title>
<meta name="viewport" content="width=device-width,initial-scale=1"><style>
body{{font:16px/1.5 system-ui,sans-serif;background:#f8f8f4;color:#17312e;max-width:1200px;margin:40px auto;padding:0 24px}}h1{{font-size:42px;line-height:1.1}}h2{{margin-top:42px}}.notice{{border-left:5px solid #a7683e;padding:12px 18px;background:#f3eee7}}.cards{{display:flex;gap:18px;flex-wrap:wrap}}.card{{padding:16px 22px;background:white;border:1px solid #d5dfdb;flex:1;min-width:180px}}.number{{font-size:34px;font-weight:700}}table{{border-collapse:collapse;width:100%;font-size:14px;background:white}}td,th{{padding:8px;text-align:left;border-bottom:1px solid #e0e5e0}}th{{background:#e9efeb}}.scroll{{overflow:auto}}img{{max-width:100%}}small{{color:#566962}}a{{color:#176f75}}code{{font-size:.9em}}footer{{margin:36px 0;color:#566962}}
</style><body><p>SWISS LANDSCAPE SIGNATURES · INTERNAL EXPERIMENT</p><h1>Zug: can photographs recover the WSL differentiation?</h1>
<p class="notice">Preliminary, non-public WSL reference. Overlapping research polygons are the primary target. The display map is a sensitivity reference; its unlabelled gaps are not negative examples. Camera positions indicate context, not which categories are visible.</p>
<p>Snapshot refreshed {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}. Running jobs may have advanced.</p>
<div class="cards"><div class="card"><div class="number">205.0 km²</div>exact supplied footprint</div><div class="card"><div class="number">{counts['exact_aoi_image_rows']:,}</div>existing image rows</div><div class="card"><div class="number">{counts['distinct_provider_captures']:,}</div>existing provider capture IDs</div></div>
<p>Existing counts use original metadata positions. The model comparison reassigns membership using the adopted canonical capture coordinates and includes supported boundary records omitted by the original-position census. Provider IDs are not independent visits.</p>
<img src="coverage_overview.png" alt="WSL polygon overlap, image coverage and category support maps">
<h2>Collection</h2><p>All outputs are on Data_2 at <code>/media/jubooz/Data_2/zug_wsl_20261102/</code>. The repository path is a stable link. Complete national capture identities, including unsupported captures, distinguish held IDs from newly discovered IDs; unseen IDs still need cross-provider and near-duplicate checks.</p>''']
    parts[0] = parts[0].replace('<h2>Collection</h2>', '\n'.join(direct_answer_sections()) + '\n<h2>Collection</h2>', 1)
    if acquisition:
        parts += [f"<p>Latest acquisition receipt: {escape(acquisition['written'])}. {acquisition['assets']:,} verified stored asset parts; {acquisition['asset_bytes']/2**30:.3f} GiB of asset bytes. Panorama face parts are not independent photographs. Candidate and downloaded counts stay separate.</p>",
                  '<div class="scroll">'+table(pd.DataFrame(acquisition['counts']))+'</div>',
                  '<h3>Discovery status</h3>'+table(pd.DataFrame(acquisition['tiles']))]
        if acquisition.get('discovery'):
            parts += ['<p>Bounded discovery batches report incomplete coverage explicitly. A successful batch exit does not mean that a whole provider has been enumerated.</p>',table(pd.DataFrame(acquisition['discovery'].values()))]
        if acquisition.get('cooldowns'):
            parts += ['<details><summary>Provider cooldowns</summary>'+table(pd.DataFrame.from_dict(acquisition['cooldowns'],orient='index').rename_axis('provider').reset_index())+'</details>']
    else:
        parts += ['<p>Acquisition receipt is not yet available.</p>']
    if coverage_summary:
        overview=pd.DataFrame(coverage_summary['providers'])[['provider','new_downloaded_captures','downloaded_500m_cells','unknown_poly_downloaded','new_pending_candidates']]
        relative=coverage_summaries[-1].relative_to(OUT).as_posix()
        parts += [f"<h3>Downloaded coverage audit</h3><p>{coverage_summary['downloaded_capture_count']:,} downloaded captures span {coverage_summary['downloaded_unique_500m_cells']} occupied 500-m cells. Street-level providers cover 13 of 15 POLY types. One Flickr photograph adds i1, but its ground-level suitability is unverified; a2 remains absent. Camera-cell coverage is descriptive geographic support, not independent sample size.</p>",table(overview),f'<p><a href="{escape(relative)}">Frozen coverage audit and source-specific qualifications</a>. The model comparison below uses its own fixed subset.</p>']
    elif coverage:
        overview=pd.DataFrame(coverage['providers'])[['provider','downloaded_captures','occupied_500m_cells','known_poly_captures','supported_types','national_id_overlap']]
        relative=coverage_paths[-1].relative_to(OUT).as_posix()
        parts += [f"<h3>Downloaded coverage audit</h3><p>Frozen snapshot: {escape(coverage['source_export'])}. Camera-cell coverage and overlapping WSL memberships describe geographic support; they do not establish independent landscape observations.</p>",table(overview),f'<p><a href="{escape(relative)}">Coverage, source-part and identity audit</a>.</p>']
    parts += ['<h2>Model and training-data alignment</h2>']
    if prepared:
        parts += [f"<p>The frozen national representation contributes all 2,112 coordinates for {prepared['supported_selected_views']:,} canonical views, aggregated within {prepared['capture_count']:,} complete provider captures. {prepared['poly_known_captures']:,} captures have a primary POLY target. Dictionary fitting and representation fitting are separate exposures.</p>",
                  table(pd.DataFrame([{'model exposure': k, 'captures': v} for k,v in prepared['model_fit_exposure_captures'].items()])),
                  '<p>Frozen model <code>'+escape(prepared['binding']['model'])+'</code>. Existing model exposure means these external-label folds do not establish an untouched representation-level test.</p>']
    else:
        parts += ['<p>The exact model-exposure and feature join is running. No model-recovery result is available in this snapshot.</p>']
    if probe:
        main_rows = [r for r in probe['primary_foldwise_summary'] if r['block_m']==1000 and r['buffer_m']==250]
        parts += ['<h3>Initial exploratory readout</h3><p>Primary setting: 1 km test blocks, 250 m separation from training cameras, purged known capture/sequence dependence groups. Each WSL type is a separate binary target. Scores average within folds before averaging supported classes. A simple visual centroid readout is compared with source, prevalence and coordinate controls. No confidence interval or final recovery verdict is claimed.</p>',
                  table(pd.DataFrame(main_rows).drop(columns=['block_m','buffer_m'])),
                  '<p>Average precision depends on class prevalence. Coordinate prediction uses location itself, which is closely related to the reference map; outperforming chance alone does not demonstrate visual recovery beyond geographic smoothness. Rare types can occupy only one landscape occurrence.</p>',
                  '<details><summary>Full block/buffer sensitivities</summary><div class="scroll">'+table(pd.DataFrame(probe['primary_foldwise_summary']))+'</div></details>']
        fm = pd.read_parquet(OUT/'alignment/fold_metrics.parquet')
        fm = fm[(fm.block_m==1000)&(fm.buffer_m==250)&fm.supported]
        detail=fm.groupby(['code','model']).agg(supported_folds=('fold','size'),average_precision=('average_precision','mean'),roc_auc=('roc_auc','mean')).reset_index()
        parts += ['<details><summary>Per-category primary comparison</summary><div class="scroll">'+table(detail)+'</div></details>']
    if raw:
        compared = pd.DataFrame([r for r in raw['summary'] if r['cohort']=='all']).drop(columns='cohort')
        compared['model'] = compared.model.replace({'coordinate_knn16':'Location only (16 neighbours)',
            'national2112_centroid':'Frozen national representation', 'native7b_centroid':'Raw DINOv3-7B',
            'raw7b_centroid':'Raw DINOv3-7B', 'raw_dino7b_centroid':'Raw DINOv3-7B',
            'provider_frequency':'Provider only', 'provider_family_frequency':'Provider only',
            'source_frequency':'Original source only', 'prevalence':'Training prevalence'})
        parts += ['<h3>Matched native DINO comparison</h3><p>Both visual models use exactly the same captures and the same primary spatial folds. These are simple centroid readouts of complete frozen features; their performance is not a ceiling on what the representations contain.</p>', table(compared),
                  '<p>Both visual descriptions show association with WSL membership beyond non-spatial controls. The location-only model has stronger average precision. This is an exploratory result, not an independently validated WSL recovery claim.</p>']
    parts += ['''<h2>New-capture comparison</h2><p>Downloading an image does not make it a model-ready observation. Source-image decoding, canonical panorama projection, exterior support and frozen feature production precede this comparison. Early scoring examples are development diagnostics. A final prospective cohort must have its identity, overlap exclusions and analysis frozen before its recovery scores are examined.</p>
<p>The new-image and existing-image producers must be matched or their numerical differences measured and reported. The existing model weights and production services remain unchanged.</p>
''']
    if new_national:
        parts += ['<h3>Initial 12-capture operational check</h3><p>National scoring of the frozen new-image development batch has finished: '+escape(str(new_national['counts']))+'. This checks actual unseen-provider-ID image inference; the small selected batch is not the final transfer test.</p>']
    if new_raw:
        parts += ['<p>Raw DINOv3-7B scoring of the same prepared development cohort has also finished. Exact worker, model-weight and input identities are retained.</p>']
    if new_comparison:
        parts += [f"<p><strong>Development support:</strong> {new_comparison['query_captures']} new captures scored; {new_comparison['evaluated_query_captures']} have POLY memberships and {new_comparison['unlabelled_queries']} are unlabelled. All nine labelled captures in this initial batch share a3, so the two supported class-fold contrasts do not establish new-image recovery accuracy. The existing-capture/sequence exclusions and per-query margins are retained for inspection.</p>"]
    if (OUT/'new_images/development002/pipeline.log').exists():
        stages=[('Canonical preparation','PREPARED.json'),('National representation','NATIONAL_COMPLETE.json'),('Raw DINOv3-7B','NATIVE7B_COMPLETE.json'),('Development comparison','comparison/DEVELOPMENT_COMPARISON.json')]
        state=[{'stage':label,'completion receipt present':(OUT/'new_images/development002'/name).exists()} for label,name in stages]
        parts += ['<h3>Broader fixed development cohort</h3><p>A persistent local pipeline has been launched for 256 Mapillary captures and 32 Apple panoramas, with 384 expected canonical views. It preserves the frozen identities, excludes the original 12 captures, and stops on input/projection failures without substituting images. The cohort spans 13 POLY types; 26 captures have unknown labels. This remains development, not an independent final recovery test.</p>',table(pd.DataFrame(state)),'<p><a href="new_images/development002/pipeline.log">Pipeline log</a> · <a href="coverage_audit/20261102T213000Z/COHORT_RECOMMENDATION.json">Frozen cohort support and limitations</a></p>']
    if broader and broader_audit and broader_audit.get('complete'):
        labels={'coordinate_knn16':'Location only','national2112_centroid':'National representation','raw_dino7b_centroid':'Raw DINOv3-7B','provider_family_frequency':'Provider only','prevalence':'Prevalence'}
        descriptive=pd.DataFrame(broader_audit['descriptive_macro'])[['model','average_precision','roc_auc']]
        descriptive['model']=descriptive.model.replace(labels)
        fm=pd.read_parquet(OUT/'new_images/development002/comparison/fold_metrics.parquet')
        supported=fm[fm.supported].groupby(['code','model']).agg(supported_folds=('fold','size'),positives=('test_positive','sum'),average_precision=('average_precision','mean')).reset_index()
        supported['model']=supported.model.replace(labels)
        parts += [f"<p><strong>Finished and independently checked:</strong> {broader['query_captures']} captures / 384 views processed; {broader['evaluated_query_captures']} labelled, supported captures enter the matched comparison. Twenty-six captures are unlabelled and one has no supported national profile. All five methods have the same 12 supported types and 53 type-fold comparisons. There are no shared recorded dependence groups, and the minimum new-query/training distance is 254.76 m.</p>",'<p>Both visual representations associate with WSL labels beyond provider/prevalence controls. Their descriptive average-precision scores are close to the location baseline; this does not establish superiority or independent recovery. Some types have only five positive queries; a2/i1 have none and i3 lacks a supported training readout. Cross-provider near duplicates, unrecorded capture campaigns and prior model exposure remain unresolved. No uncertainty intervals were calculated.</p>', '<details><summary>Descriptive development averages (not a final recovery score)</summary><p>Mean across supported folds within each type, then equal mean across the same 12 types. These values are not directly comparable with the larger existing-corpus experiment.</p>'+table(descriptive)+'</details>', '<details><summary>Per-type development support and average precision</summary>'+table(supported)+'</details>', '<p><a href="new_images/development002/comparison/INDEPENDENT_AUDIT.json">Independent identity, feature, metric and separation audit</a> · <a href="new_images/development002/comparison/DEVELOPMENT_COMPARISON.json">Comparison receipt and limitations</a></p>']
    parts += spatial_sections()
    parts += feature_store_sections()
    parts += ['<h2>Evidence</h2><ul><li><a href="reference_inventory.json">WSL source and geometry inventory</a></li><li><a href="corpus_inventory.json">Existing corpus inventory receipt</a></li><li><a href="acquisition_counts.json">Latest acquisition receipt</a></li><li><a href="held_national_provider_ids.json">National identity catalogue provenance</a></li>']
    if prepared: parts += ['<li><a href="alignment/PREPARED.json">Exact frozen-feature and exposure receipt</a></li>']
    if probe: parts += ['<li><a href="alignment/PROBE.json">Exploratory recovery probe and limits</a></li><li><a href="alignment/fold_audit.json">Spatial and dependence separation audit</a></li>']
    if raw: parts += ['<li><a href="alignment/RAW_DINO_COMPARISON.json">Matched native DINO comparison</a></li>']
    if new_national: parts += ['<li><a href="new_images/development001/NATIONAL_COMPLETE.json">New-image national scoring</a></li>']
    if new_raw: parts += ['<li><a href="new_images/development001/NATIVE7B_COMPLETE.json">New-image raw DINO scoring</a></li>']
    if new_comparison: parts += ['<li><a href="new_images/development001/comparison/DEVELOPMENT_COMPARISON.json">Bounded new-capture comparison and support limits</a></li>']
    parts += ['</ul><footer>Restricted internal research snapshot · EPSG:2056 · no public release of the WSL prototype.</footer></body></html>']
    (OUT/'report.html').write_text('\n'.join(parts))
    print(OUT/'report.html')


if __name__ == '__main__': main()
